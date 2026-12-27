"""Collect game frames and actions, then save previews and combat statistics."""

import json
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from jelda_world import World


def choose_action(world, rng, wander_direction, step, settings):
    """Choose a random action or a bot action that follows the nearest enemy."""
    enemies = world.visible_enemies()
    action = np.zeros(5, dtype=np.uint8)
    random_action = rng.random() < settings["random_action_probability"]
    if random_action:
        direction = rng.integers(5)
        if direction < 4:
            action[direction] = 1
        action[4] = rng.random() < settings["random_attack_probability"]
    elif enemies:
        x, y = min(enemies, key=lambda enemy: (enemy[0] - world.player.x) ** 2
                   + (enemy[1] - world.player.y) ** 2)
        dx, dy = x - world.player.x, y - world.player.y
        distance = max(abs(dx), abs(dy))
        contact_distance = rng.integers(36, 57)
        # Collect combat and hit data for each seed.
        if abs(dx) > abs(dy):
            action[3 if dx > 0 else 2] = 1
        else:
            action[1 if dy > 0 else 0] = 1
        if distance < contact_distance:
            action[4] = rng.random() < settings["near_attack_probability"]
        else:
            action[4] = distance <= settings["bot_attack_distance_pixels"]
    else:
        if step and step % settings["bot_wander_interval"] == 0:
            wander_direction = int(rng.integers(4))
        action[wander_direction] = 1
        action[4] = rng.random() < settings["bot_attack_without_enemy_probability"]
    return action, wander_direction, len(enemies)


def collect_shard(output_dir, seeds, episode_length):
    """Collect episodes for the given unique seeds into one shard."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    total_steps = len(seeds) * episode_length
    settings = {
        "action_seed_offset": 1000000,
        "random_action_probability": 0.10,
        "random_attack_probability": 0.50,
        "bot_attack_without_enemy_probability": 0.10,
        "bot_attack_distance_pixels": [48, 56],
        "near_attack_probability": 0.60,
        "bot_wander_interval": [20, 25],
    }
    frames = np.lib.format.open_memmap(output_dir / "frames.npy", mode="w+", dtype=np.uint8,
                                       shape=(total_steps, 144, 160, 3))
    actions = np.zeros((total_steps, 5), dtype=np.uint8)
    visible_enemies = np.zeros(total_steps, dtype=np.uint16)
    contact = np.zeros(total_steps, dtype=np.uint8)
    player_hits = np.zeros(total_steps, dtype=np.uint16)
    enemies_killed = np.zeros(total_steps, dtype=np.uint16)
    for episode, seed in enumerate(seeds):
        world = World(int(seed))
        rng = np.random.default_rng(int(seed) + settings["action_seed_offset"])
        episode_settings = {
            **settings,
            "bot_attack_distance_pixels": int(rng.integers(48, 57)),
            "bot_wander_interval": int(rng.integers(20, 26)),
        }
        wander_direction = int(rng.integers(4))
        for step in range(episode_length):
            index = episode * episode_length + step
            frames[index] = world.render()
            action, wander_direction, enemy_count = choose_action(
                world, rng, wander_direction, step, episode_settings
            )
            actions[index] = action
            visible_enemies[index] = enemy_count
            events = world.step(action)
            contact[index] = events["contact"]
            player_hits[index] = events["player_hits"]
            enemies_killed[index] = events["enemies_killed"]
            if (index + 1) % 10000 == 0:
                print(f"{output_dir.name}: {index + 1}/{total_steps}", flush=True)
    frames.flush()
    np.save(output_dir / "actions.npy", actions)
    np.save(output_dir / "episodes.npy", np.repeat(np.arange(len(seeds), dtype=np.int32), episode_length))
    np.save(output_dir / "seeds.npy", np.asarray(seeds, dtype=np.int64))
    np.save(output_dir / "visible_enemies.npy", visible_enemies)
    np.save(output_dir / "contact.npy", contact)
    np.save(output_dir / "player_hits.npy", player_hits)
    np.save(output_dir / "enemies_killed.npy", enemies_killed)


def collect(output_dir, total_steps, episode_length, workers):
    """Collect episodes for unique seeds in parallel across multiple processes."""
    episode_count = total_steps // episode_length
    shard_dirs = [Path(output_dir) / f"shard_{worker}" for worker in range(workers)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [
            pool.submit(
                collect_shard,
                shard_dirs[worker],
                range(episode_count * worker // workers, episode_count * (worker + 1) // workers),
                episode_length,
            )
            for worker in range(workers)
        ]
        for job in jobs:
            job.result()
    return shard_dirs


def split_shards(shard_dirs, train_dir, eval_dir, train_episodes, episode_length):
    """Merge shards into train/eval sets by episode, then remove the shards."""
    episode_counts = [len(np.load(Path(path) / "seeds.npy")) for path in shard_dirs]
    total_episodes = sum(episode_counts)
    outputs = []
    for output_dir, episode_count in (
        (Path(train_dir), train_episodes),
        (Path(eval_dir), total_episodes - train_episodes),
    ):
        output_dir.mkdir(parents=True, exist_ok=True)
        total_steps = episode_count * episode_length
        arrays = {
            "frames": np.lib.format.open_memmap(
                output_dir / "frames.npy", mode="w+", dtype=np.uint8,
                shape=(total_steps, 144, 160, 3),
            ),
            "actions": np.zeros((total_steps, 5), dtype=np.uint8),
            "episodes": np.repeat(np.arange(episode_count, dtype=np.int32), episode_length),
            "visible_enemies": np.zeros(total_steps, dtype=np.uint16),
            "contact": np.zeros(total_steps, dtype=np.uint8),
            "player_hits": np.zeros(total_steps, dtype=np.uint16),
            "enemies_killed": np.zeros(total_steps, dtype=np.uint16),
        }
        outputs.append((output_dir, arrays, []))
    global_episode = 0
    positions = [0, 0]
    for shard_dir, shard_count in zip(shard_dirs, episode_counts):
        shard_dir = Path(shard_dir)
        shard = {name: np.load(shard_dir / f"{name}.npy", mmap_mode="r")
                 for name in ("frames", "actions", "visible_enemies", "contact",
                              "player_hits", "enemies_killed")}
        shard_seeds = np.load(shard_dir / "seeds.npy")
        for episode in range(shard_count):
            split = int(global_episode >= train_episodes)
            output_dir, arrays, seeds = outputs[split]
            start = episode * episode_length
            end = start + episode_length
            position = positions[split]
            target_end = position + episode_length
            for name, shard_array in shard.items():
                arrays[name][position:target_end] = shard_array[start:end]
            seeds.append(int(shard_seeds[episode]))
            positions[split] = target_end
            global_episode += 1
    for output_dir, arrays, seeds in outputs:
        for name, array in arrays.items():
            if name == "frames":
                array.flush()
            else:
                np.save(output_dir / f"{name}.npy", array)
        np.save(output_dir / "seeds.npy", np.asarray(seeds, dtype=np.int64))
        frames = arrays["frames"]
        actions = arrays["actions"]
        visible_enemies = arrays["visible_enemies"]
        attacks = actions[:, 4] != 0
        enemy_visible = visible_enemies > 0
        moving = np.any(actions[:, :4], axis=1)
        preview = Image.new("RGB", (160, 160))
        draw = ImageDraw.Draw(preview)
        command = ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", "160x160", "-r", "10", "-i", "-", "-c:v", "libx264",
                   "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(output_dir / "preview.mp4")]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as video:
            for frame, action in zip(frames, actions):
                preview.paste(Image.fromarray(frame), (0, 0))
                draw.rectangle((0, 144, 159, 159), fill="black")
                draw.text((3, 145), " ".join(f"{key}:{value}" for key, value in zip("UDLRA", action)), fill="white")
                video.stdin.write(preview.tobytes())
            video.stdin.close()
        subprocess.CompletedProcess(video.args, video.returncode).check_returncode()
        stats = {"moving": int(moving.sum()),
                 "attack_with_enemy": int((attacks & enemy_visible).sum()),
                 "attack_without_enemy": int((attacks & ~enemy_visible).sum()),
                 "player_hits": int(arrays["player_hits"].sum()),
                 "enemies_killed": int(arrays["enemies_killed"].sum())}
        (output_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n",
                                                encoding="utf-8")
    shutil.rmtree(Path(shard_dirs[0]).parent)

if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parent.parent / "data"
    shard_dirs = collect(data_dir / "shards_tmp", 200000, 200, 4)
    split_shards(shard_dirs, data_dir / "train", data_dir / "eval", 950, 200)
