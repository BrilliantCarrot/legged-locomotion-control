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

Reward/tracking analysis:

```bash
python3 scripts/analyze_go2_reward_tracking.py
```

Expected outputs:

- `go2_reward_tracking_timeseries.csv`
- `go2_reward_tracking_summary.json`
- `go2_reward_tracking_report.txt`
- `go2_reward_terms_approx.png`
- `go2_command_segment_tracking.png`

Joint-limit analysis:

```bash
./scripts/isaaclab_go2_policy_probe.sh
python3 scripts/analyze_go2_joint_limits.py
```

Expected outputs:

- `go2_joint_limit_metrics.json`
- `go2_joint_limit_report.txt`
- `go2_joint_limit_ranges.png`

## Checklist

- [x] Derive action smoothness metrics.
- [x] Recompute contact sequence from force thresholds.
- [x] Compare diagonal contact support patterns.
- [x] Approximate available reward terms from rollout CSV.
- [x] Compare tracking error before and after command resampling.
- [x] Identify baseline weaknesses for reward tuning.
- [ ] Check whether joint positions approach soft joint limits.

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

## Reward / Tracking Analysis

Status: completed on 2026-05-29.

Generated files:

- `go2_reward_tracking_timeseries.csv`
- `go2_reward_tracking_summary.json`
- `go2_reward_tracking_report.txt`
- `go2_reward_terms_approx.png`
- `go2_command_segment_tracking.png`

Weighted reward means from logged signals:

- `track_lin_vel_xy_exp`: `1.4779` out of max `1.5`
- `track_ang_vel_z_exp`: `0.7385` out of max `0.75`
- `lin_vel_z_l2`: `-0.0099`
- `ang_vel_xy_l2`: `-0.0044`
- `action_rate_l2`: `-0.0130`
- `dof_acc_l2`: `-0.0197` from the current `joint_acc`-enabled CSV

Command segment result:

- Segment 0, `0.00-9.96 s`: mean XY error `0.0468 m/s`, mean yaw error `0.0399 rad/s`
- Segment 0 after first `1 s`: mean XY error `0.0364 m/s`, mean yaw error `0.0350 rad/s`
- Segment 1, `9.98-19.96 s`: mean XY error `0.0426 m/s`, mean yaw error `0.0535 rad/s`
- Segment 1 after first `1 s`: mean XY error `0.0411 m/s`, mean yaw error `0.0518 rad/s`

Interpretation:

The pretrained policy receives near-max tracking reward on this rollout. The
policy probe has now been extended to log torque, projected gravity,
air/contact-time signals, and direct Isaac Lab reward terms. Re-run
`./scripts/isaaclab_go2_policy_probe.sh` and then
`python3 scripts/analyze_go2_reward_tracking.py` to refresh the full reward
breakdown.
