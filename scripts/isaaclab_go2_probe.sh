#!/usr/bin/env bash
set -euo pipefail

ISAAC_ENV="/home/lyj/venv/issac_env"
ISAACLAB_DIR="/home/lyj/walking_robot_ws/external/IsaacLab"
PROBE_SCRIPT="/home/lyj/walking_robot_ws/scripts/go2_state_probe.py"

source "${ISAAC_ENV}/bin/activate"
cd "${ISAACLAB_DIR}"

./isaaclab.sh -p "${PROBE_SCRIPT}" \
  --task Isaac-Velocity-Flat-Unitree-Go2-Play-v0 \
  --num_envs 4 \
  --steps 200 \
  --sample_every 1 \
  --action_mode zero \
  --headless

