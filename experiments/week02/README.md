# Week 02 Experiment Log

Week 02 focuses on MDP analysis and locomotion-control metrics.

## Starting Inputs

- `experiments/week01/go2_policy_probe.csv`
- `experiments/week01/go2_policy_probe_metadata.json`
- `docs/week01_report.md`
- `docs/week02_mdp_analysis.md`

## First Analysis Command

```bash
cd /home/lyj/walking_robot_ws
python3 scripts/analyze_go2_policy_probe.py
```

Expected outputs:

- `go2_policy_mdp_metrics.json`
- `go2_policy_contact_threshold_40n.png`
- `go2_policy_action_smoothness.png`

## Checklist

- [x] Derive action smoothness metrics.
- [x] Recompute contact sequence from force thresholds.
- [x] Compare diagonal contact support patterns.
- [ ] Identify baseline weaknesses for reward tuning.

## First Run Result

Status: completed on 2026-05-29 using the Week 01 pretrained policy probe CSV.

Force threshold: `40 N`

Key metrics:

- Mean XY velocity tracking error: `0.0453 m/s`
- 95th percentile XY velocity tracking error: `0.0736 m/s`
- Mean yaw-rate tracking error: `0.0468 rad/s`
- 95th percentile yaw-rate tracking error: `0.1097 rad/s`
- Mean absolute action delta: `0.2457`
- 95th percentile absolute action delta: `0.6991`
- Diagonal-only support ratio: `0.717`
- All-feet contact ratio: `0.0`

Interpretation:

At a stricter `40 N` foot-force threshold, the contact pattern is much more
useful than the original `>1 N` binary contact signal. The rollout shows a
strong diagonal-support pattern, which is consistent with trot-like quadruped
locomotion.
