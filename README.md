# Jelda World Model

🌐 LinkedIn - 📚 Technical Blog - [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1F8bLf2ubfWf9IXubImaqqp3L5VxQsAtk)

[Watch the world model gameplay](assets/world_model_5s.mp4)

Jelda World Model combines a Zelda-style 2D game built with the Ninja Adventure asset pack and a world model trained from scratch to generate the next game screen from recent screens and player actions.

The game renders at 160×144 pixels and features procedurally generated terrain, enemies, and combat.

The EDM U-Net takes four consecutive RGB frames and four actions and generates the next frame. Each action is a binary vector of up, down, left, right, and attack inputs. During play, the model generates each frame with eight Euler sampling steps.

![World model inputs and output](assets/model_io.png)

## Collect and Train

Install Python 3, FFmpeg, and a CUDA-enabled PyTorch build suitable for your system using the [PyTorch installation instructions](https://pytorch.org/get-started/locally/). Install the remaining Python dependencies with:

```bash
python3 -m pip install numpy pillow pygame opencv-python imageio imageio-ffmpeg
```

Download the game assets before running the game or collecting data:

1. Open the [Ninja Adventure Asset Pack page](https://pixel-boy.itch.io/ninja-adventure-asset-pack) and click Download Now.
2. Download Ninja Adventure - Asset Pack.zip and extract it.
3. Place the extracted asset folder at `Ninja_Adventure_Asset_Pack/` in the project root. If the archive contains an extra enclosing folder, move the folder containing `Actor/` and `Backgrounds/` to that path.

For example, `Ninja_Adventure_Asset_Pack/Backgrounds/Tilesets/TilesetFloor.png` and `Ninja_Adventure_Asset_Pack/Actor/Character/NinjaGreen/SeparateAnim/Walk.png` must exist. The asset pack is licensed under CC0; see its included `LICENSE.txt`.

Collect the data and train the model from the project root:

```bash
python3 src/gen_world.py
python3 src/train.py
```

Data collection uses four processes to generate 1,000 episodes of 200 steps each. The episodes are split into 190,000 training frames in `data/train/` and 10,000 evaluation frames in `data/eval/`.

Training defaults to 24,000 steps with a batch size of 32. On completion, the final model is saved as `artifacts/full/model.pt`.

## Play and Explore

Control the world model alongside the game using the trained model and evaluation data in `artifacts/full/model.pt` and `data/eval/`:

```bash
python3 src/dream.py --side
```

Run the game:

```bash
python3 src/dream.py --game
```

Use the arrow keys or WASD to move and Space, J, or Z to attack. In the game window, press `P` to pause, `N` for the next seed, `R` to reset the player position, and `-` or `=` to adjust the window scale. Press `Esc` to exit.

To record gameplay, provide an output path:

```bash
python3 src/dream.py --record artifacts/gameplay.mp4
```

The source files follow the workflow from game simulation through data collection, training, and play:

```text
src/
├── jelda_world.py   Game state and rendering
├── gen_world.py     Data collection and previews
├── model.py         EDM U-Net, loss, and sampler
├── train.py         Training and checkpointing
└── dream.py         Comparison, model play, game, and recording
```

