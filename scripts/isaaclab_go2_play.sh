#!/usr/bin/env bash
set -euo pipefail

ISAAC_ENV="/home/lyj/venv/issac_env"
ISAACLAB_DIR="/home/lyj/walking_robot_ws/external/IsaacLab"
TASK_NAME="${1:-Isaac-Velocity-Flat-Unitree-Go2-Play-v0}"
NUM_ENVS="${2:-16}"

source "${ISAAC_ENV}/bin/activate"
cd "${ISAACLAB_DIR}"

./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
  --task "${TASK_NAME}" \
  --num_envs "${NUM_ENVS}" \
  --use_pretrained_checkpoint

