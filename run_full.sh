#!/usr/bin/env bash
set -e

cd /home/sjs/jelda_world_model
python3 src/gen_world.py
python3 src/train.py