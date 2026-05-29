# Pretrained Go2 Policy Probe Run

Date: 2026-05-29

Command:

```bash
cd /home/lyj/walking_robot_ws
./scripts/isaaclab_go2_policy_probe.sh
python3 scripts/plot_go2_policy_probe.py
```

Status: completed.

Key log checks:

- Isaac Lab task: `Isaac-Velocity-Flat-Unitree-Go2-Play-v0`
- Device: `cuda:0`
- Checkpoint:
  `.pretrained_checkpoints/rsl_rl/Isaac-Velocity-Flat-Unitree-Go2-v0/checkpoint.pt`
- Samples: 1000
- Duration: 19.98 s
- Step dt: 0.02 s
- Foot contact bodies: `FL_foot`, `FR_foot`, `RL_foot`, `RR_foot`

Generated files:

- `go2_policy_probe.csv`
- `go2_policy_probe_metadata.json`
- `plots/go2_policy_tracking.png`
- `plots/go2_policy_tracking_error.png`
- `plots/go2_policy_actions.png`
- `plots/go2_policy_contact.png`
- `plots/go2_policy_summary.json`

Summary metrics:

- Mean XY velocity tracking error: 0.0453 m/s
- 95th percentile XY velocity tracking error: 0.0736 m/s
- Mean yaw-rate tracking error: 0.0468 rad/s
- 95th percentile yaw-rate tracking error: 0.1097 rad/s
- Mean base height: 0.2386 m
- Max absolute policy action: 2.7281

Interpretation:

The pretrained policy is tracking the sampled velocity command well in this
short run. The contact-state ratio is close to 1.0 for all feet, so this first
binary contact threshold is useful for verifying sensor wiring but is not yet a
strong gait metric. The next analysis step should derive gait timing from
contact force peaks, contact-time/air-time signals, or a stricter contact
threshold.
