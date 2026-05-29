# Go2 Probe Analysis

## Purpose

Convert the raw signal probe CSV into plots and a small summary file.

## Run

```bash
cd /home/lyj/walking_robot_ws
python3 scripts/plot_go2_probe.py
```

Outputs:

```text
experiments/week01/plots/go2_probe_base.png
experiments/week01/plots/go2_probe_joint_positions.png
experiments/week01/plots/go2_probe_contact.png
experiments/week01/plots/go2_probe_summary.json
```

## Interpretation

The current probe uses `zero` actions. It confirms signal access, not learned
locomotion performance.

Expected behavior:

- base height drops at the beginning because the policy is not controlling the robot
- foot contact states become mostly active after ground contact
- joint positions stay near default values because action is zero

The next analysis target is policy-driven logging with the pretrained Go2
checkpoint.

