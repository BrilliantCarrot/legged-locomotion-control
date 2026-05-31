#!/usr/bin/env bash
set -euo pipefail

action_scale="${1:-0.25}"

# Keep this sweep intentionally small. These are closed-loop Isaac Lab runs.
configs=(
  "15.0 0.5"
  "25.0 0.5"
  "40.0 0.5"
)

for config in "${configs[@]}"; do
  read -r kp kd <<< "${config}"
  echo "[INFO] Running Go2 closed-loop probe with Kp=${kp}, Kd=${kd}, action_scale=${action_scale}"
  /home/lyj/walking_robot_ws/scripts/isaaclab_go2_gain_probe.sh "${kp}" "${kd}" "${action_scale}"
done

python3 /home/lyj/walking_robot_ws/scripts/analyze_go2_gain_closed_loop.py
