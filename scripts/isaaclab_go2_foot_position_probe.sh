#!/usr/bin/env bash
set -euo pipefail

output_dir="/home/lyj/walking_robot_ws/experiments/week04/isaac_rollout"
mkdir -p "${output_dir}"

cd /home/lyj/walking_robot_ws/external/IsaacLab
source /home/lyj/venv/issac_env/bin/activate

./isaaclab.sh -p /home/lyj/walking_robot_ws/scripts/go2_foot_position_probe.py \
  --task Isaac-Velocity-Flat-Unitree-Go2-Play-v0 \
  --num_envs 16 \
  --steps 1000 \
  --sample_every 1 \
  --headless \
  --use_pretrained_checkpoint \
  --output "${output_dir}/go2_foot_position_probe.csv" \
  --metadata "${output_dir}/go2_foot_position_probe_metadata.json"
