#!/usr/bin/env bash
set -euo pipefail

cd /home/lyj/walking_robot_ws/external/IsaacLab
source /home/lyj/venv/issac_env/bin/activate

./isaaclab.sh -p /home/lyj/walking_robot_ws/scripts/go2_policy_probe.py \
  --task Isaac-Velocity-Flat-Unitree-Go2-Play-v0 \
  --num_envs 16 \
  --steps 1000 \
  --sample_every 1 \
  --headless \
  --use_pretrained_checkpoint
