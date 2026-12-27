"""Train a diffusion model on collected frames and actions."""

import copy
import argparse
import shutil
from pathlib import Path

import numpy as np
import torch

from model import Denoiser, edm_loss


def load_data(directory):
    """Load memory-mapped arrays and five-frame starts within episodes."""
    directory = Path(directory)
    frames = np.load(directory / "frames.npy", mmap_mode="r")
    actions = np.load(directory / "actions.npy", mmap_mode="r")
    episodes = np.load(directory / "episodes.npy", mmap_mode="r")
    windows = np.lib.stride_tricks.sliding_window_view(episodes, 5)
    starts = np.flatnonzero((windows == windows[:, :1]).all(axis=1))
    return frames, actions, starts


def batch(data, rng, device, batch_size):
    """Sample a batch of frame contexts and actions."""
    frames, actions, starts = data
    rows = starts[rng.integers(len(starts), size=batch_size), None] + np.arange(5)
    raw = frames[rows]
    if device.type == "cpu":
        normalized = np.divide(raw, np.float32(127.5), dtype=np.float32)
        normalized -= np.float32(1)
        images = torch.from_numpy(normalized).permute(0, 1, 4, 2, 3)
    else:
        images = torch.from_numpy(raw).to(device).permute(0, 1, 4, 2, 3).float()
        images = images / 127.5 - 1
    moves = torch.from_numpy(actions[rows[:, :4]]).to(device)
    return images[:, :4], moves, images[:, 4]


def save_checkpoint(path, model, ema, optimizer, config, step, steps, batch_size, losses, rng):
    path = Path(path)
    torch.save(
        {
            "model": model.state_dict(),
            "ema": ema.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": config,
            "step": step,
            "steps": steps,
            "batch_size": batch_size,
            "losses": losses,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "numpy_rng": rng.bit_generator.state,
        },
        path,
    )


def train(train_dir, eval_dir, output_dir, steps=24000, batch_size=32,
          resume_checkpoint=None, save_checkpoints=True):
    """Train the model and save EMA weights and checkpoints."""
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    training = load_data(train_dir)
    evaluation = load_data(eval_dir)
    checkpoint = torch.load(resume_checkpoint, map_location="cpu", weights_only=True) if resume_checkpoint else None
    config = checkpoint["config"] if checkpoint else {
        "width": training[0].shape[2],
        "height": training[0].shape[1],
        "context": 4,
        "action_dim": 5,
        "channels": [32, 64, 128, 256],
        "sample_steps": 8,
        "palette_snap": False,
        "sigma_data": 0.5,
        "noise_mean": 0.4,
        "noise_std": 1.2,
        "sigma_min": 0.002,
        "sigma_max": 5.0,
        "rho": 7,
    }
    model = Denoiser(config["channels"], config["sample_steps"]).to(device)
    ema = copy.deepcopy(model).requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001, weight_decay=0.01, fused=True)
    losses = []
    pending_losses = []
    start_step = 0
    if checkpoint:
        model.load_state_dict(checkpoint["model"])
        ema.load_state_dict(checkpoint["ema"])
        for group in checkpoint["optimizer"]["param_groups"]:
            group["fused"] = True
            group["foreach"] = None
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = checkpoint["step"]
        steps = checkpoint["steps"]
        batch_size = checkpoint["batch_size"]
        losses = checkpoint["losses"]
        rng.bit_generator.state = checkpoint["numpy_rng"]
        torch.set_rng_state(checkpoint["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
    checkpoint_steps = {steps * index // 4 for index in range(1, 5)}
    output_dir = Path(output_dir)
    checkpoint_dir = output_dir / "checkpoints"
    if save_checkpoints:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    model_params = tuple(model.parameters())
    ema_params = tuple(ema.parameters())
    loss_function = torch.compile(edm_loss, mode="reduce-overhead")
    for step in range(start_step, steps):
        context, actions, target = batch(training, rng, device, batch_size)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            loss = loss_function(model, context, actions, target)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(ema_params, model_params, 1 - 0.999)
        pending_losses.append(loss.detach().clone())
        if (step + 1) % 100 == 0 or step + 1 == steps or (save_checkpoints and step + 1 in checkpoint_steps):
            losses.extend(torch.stack(pending_losses).cpu().tolist())
            pending_losses.clear()
            print(f"{step + 1}/{steps} loss={losses[-1]:.6f}", flush=True)
        if save_checkpoints and step + 1 in checkpoint_steps:
            path = checkpoint_dir / f"step_{step + 1:05}.pt"
            save_checkpoint(path, model, ema, optimizer, config, step + 1, steps,
                            batch_size, losses, rng)

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "model.pt"
    if save_checkpoints and start_step < steps:
        shutil.copyfile(checkpoint_dir / f"step_{steps:05}.pt", checkpoint_path)
    else:
        save_checkpoint(checkpoint_path, model, ema, optimizer, config, steps, steps,
                        batch_size, losses, rng)

    context, actions, target = batch(evaluation, rng, device, batch_size)
    with (
        torch.no_grad(),
        torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ),
    ):
        eval_loss = edm_loss(ema, context, actions, target).item()
    print(f"eval_loss={eval_loss:.6f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=Path, help="Path to the checkpoint to resume from")
    root = Path(__file__).resolve().parent.parent
    train(root / "data/train", root / "data/eval", root / "artifacts/full",
          resume_checkpoint=parser.parse_args().resume)
