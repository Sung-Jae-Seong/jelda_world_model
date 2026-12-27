"""Compare the diffusion model prediction with the game under the same actions."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from model import Denoiser, sample
from jelda_world import World


def load_model(checkpoint_path):
    """Restore the generative model from the saved config and EMA weights."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    model = Denoiser(config["channels"], config["sample_steps"]).to(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    model.load_state_dict(checkpoint["ema"])
    return model.eval(), config


def replay_context(frames, actions, episodes, seeds, start, context_length):
    """Replay the game state and build model context from the saved frames."""
    episode = episodes[start]
    episode_start = np.flatnonzero(episodes == episode)[0]
    world = World(int(seeds[episode]))
    for action in actions[episode_start:start + context_length - 1]:
        world.step(action)
    context = frames[start:start + context_length]
    context = torch.from_numpy(context).permute(0, 3, 1, 2)
    context = context.unsqueeze(0).to(device=("cuda" if torch.cuda.is_available() else "cpu"), dtype=torch.float32) / 127.5 - 1
    return world, context, actions[start:start + context_length - 1]


@torch.inference_mode()
def advance(model, context, history, action):
    """Generate the next frame for the current action and update frame and action context."""
    actions = np.concatenate((history, action[None]), axis=0)
    action_tensor = torch.as_tensor(actions, device=context.device).unsqueeze(0)
    frame = sample(model, context, action_tensor)
    context = torch.cat((context[:, 1:], frame[:, None]), dim=1)
    image = ((frame[0].permute(1, 2, 0) + 1) * 127.5).round().clamp(0, 255)
    return context, actions[1:], image.to(torch.uint8).cpu().numpy()


def compare(eval_dir, checkpoint_path, output_dir):
    """Replay the first evaluation action segment and save a real-versus-generated video."""
    torch.manual_seed(0)
    eval_dir = Path(eval_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frames = np.load(eval_dir / "frames.npy", mmap_mode="r")
    actions = np.load(eval_dir / "actions.npy", mmap_mode="r")
    episodes = np.load(eval_dir / "episodes.npy", mmap_mode="r")
    seeds = np.load(eval_dir / "seeds.npy")
    model, config = load_model(checkpoint_path)
    context_length = config["context"]
    steps = 8
    start = 0
    world, context, history = replay_context(
        frames, actions, episodes, seeds, start, context_length
    )
    height, width = frames.shape[1:3]
    video_path = output_dir / "comparison.mp4"
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (width * 2, height)
    )
    video_opened = writer.isOpened()
    for index in range(start + context_length - 1, start + context_length - 1 + steps):
        action = actions[index]
        context, history, generated = advance(model, context, history, action)
        world.step(action)
        actual = world.render()
        writer.write(cv2.cvtColor(np.concatenate((actual, generated), axis=1), cv2.COLOR_RGB2BGR))
    writer.release()

    reader = cv2.VideoCapture(str(video_path))
    decoded_frames = 0
    while True:
        success, frame = reader.read()
        if not success:
            break
        decoded_frames += 1
    reader.release()
    info = {"video_ok": video_opened and decoded_frames == steps}
    (output_dir / "comparison.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


class GameWindow:
    """Display the game or world model with Pygame and optionally record it."""

    def __init__(self, side, record):
        import imageio.v2 as imageio
        import pygame

        self.pygame = pygame
        self.side = side
        self.world = World(0)
        self.scale = 3
        self.paused = False
        self.writer = None
        if side:
            root = Path(__file__).resolve().parent.parent
            eval_dir = root / "data/eval"
            frames = np.load(eval_dir / "frames.npy", mmap_mode="r")
            actions = np.load(eval_dir / "actions.npy", mmap_mode="r")
            episodes = np.load(eval_dir / "episodes.npy", mmap_mode="r")
            seeds = np.load(eval_dir / "seeds.npy")
            torch.manual_seed(0)
            self.model, config = load_model(root / "artifacts/full/model.pt")
            self.world, self.context, self.history = replay_context(
                frames, actions, episodes, seeds, 0, config["context"]
            )

        pygame.init()
        width = self.world.width * self.scale * (2 if side else 1)
        height = self.world.height * self.scale
        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption("World model" if side else "Jelda World")
        if record:
            record.parent.mkdir(parents=True, exist_ok=True)
            self.writer = imageio.get_writer(
                record, fps=10, codec="libx264", pixelformat="yuv444p", macro_block_size=1
            )
            print(f"Recording: {record} (160x144)")

    def run(self):
        pygame = self.pygame
        clock = pygame.time.Clock()
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.close()
                    return
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        self.close()
                        return
                    if not self.side:
                        if event.key in (pygame.K_MINUS, pygame.K_EQUALS):
                            self.scale = max(1, self.scale + (-1 if event.key == pygame.K_MINUS else 1))
                            self.screen = pygame.display.set_mode((
                                self.world.width * self.scale,
                                self.world.height * self.scale,
                            ))
                        elif event.key == pygame.K_n:
                            self.world = World(self.world.seed + 1)
                        elif event.key == pygame.K_r:
                            self.world.player.x = self.world.player.y = 0
                        elif event.key == pygame.K_p:
                            self.paused = not self.paused

            keys = pygame.key.get_pressed()
            if not self.paused:
                action = np.array([
                    keys[pygame.K_UP] or keys[pygame.K_w],
                    keys[pygame.K_DOWN] or keys[pygame.K_s],
                    keys[pygame.K_LEFT] or keys[pygame.K_a],
                    keys[pygame.K_RIGHT] or keys[pygame.K_d],
                    keys[pygame.K_SPACE] or keys[pygame.K_j] or keys[pygame.K_z],
                ], dtype=np.uint8)
                if self.side:
                    self.context, self.history, generated = advance(
                        self.model, self.context, self.history, action
                    )
                self.world.step(action)

            frame = self.world.render()
            if self.writer and not self.paused:
                self.writer.append_data(frame)
            if self.side:
                frame = np.concatenate((frame, generated), axis=1)
            surface = pygame.surfarray.make_surface(frame.swapaxes(0, 1))
            self.screen.blit(pygame.transform.scale(surface, self.screen.get_size()), (0, 0))
            pygame.display.flip()
            clock.tick(10)

    def close(self):
        if self.writer:
            self.writer.close()
        self.pygame.quit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", action="store_true", help="Control the model with the keyboard and display it beside the real game")
    parser.add_argument("--game", action="store_true", help="Play the game at its fixed resolution with the keyboard")
    parser.add_argument("--record", type=Path, help="Path to the MP4 file for recording the game")
    options = parser.parse_args()
    if options.game or options.record or options.side:
        window = GameWindow(options.side and not options.game and not options.record, options.record)
        window.run()
