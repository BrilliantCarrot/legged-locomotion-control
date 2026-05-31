#!/usr/bin/env bash
set -euo pipefail

kp="${1:-25.0}"
kd="${2:-0.5}"
action_scale="${3:-0.25}"

kp_label="${kp//./p}"
kd_label="${kd//./p}"
scale_label="${action_scale//./p}"
output_dir="/home/lyj/walking_robot_ws/experiments/week03/closed_loop_gains/kp_${kp_label}_kd_${kd_label}_scale_${scale_label}"

mkdir -p "${output_dir}"

cd /home/lyj/walking_robot_ws/external/IsaacLab
source /home/lyj/venv/issac_env/bin/activate

./isaaclab.sh -p /home/lyj/walking_robot_ws/scripts/go2_policy_probe.py \
  --task Isaac-Velocity-Flat-Unitree-Go2-Play-v0 \
  --num_envs 16 \
  --steps 1000 \
  --sample_every 1 \
  --headless \
  --use_pretrained_checkpoint \
  --action_scale "${action_scale}" \
  --actuator_stiffness "${kp}" \
  --actuator_damping "${kd}" \
  --output "${output_dir}/go2_policy_probe.csv" \
  --metadata "${output_dir}/go2_policy_probe_metadata.json"
