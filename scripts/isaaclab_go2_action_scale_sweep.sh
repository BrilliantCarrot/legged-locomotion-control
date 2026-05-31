#!/usr/bin/env bash
set -euo pipefail

scales=("$@")
if [ "${#scales[@]}" -eq 0 ]; then
  scales=(0.20 0.25 0.35 0.50)
fi

for scale in "${scales[@]}"; do
  echo "[INFO] Running Go2 closed-loop probe with action_scale=${scale}"
  /home/lyj/walking_robot_ws/scripts/isaaclab_go2_action_scale_probe.sh "${scale}"
done

python3 /home/lyj/walking_robot_ws/scripts/analyze_go2_action_scale_closed_loop.py
