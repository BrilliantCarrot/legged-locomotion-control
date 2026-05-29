# Week 01 Experiment Log

Use this directory for environment setup notes, first Isaac Lab run commands,
screenshots, videos, and raw observations from the built-in quadruped example.

## Checklist

- [ ] Confirm NVIDIA driver and CUDA runtime.
- [ ] Locate or install Isaac Lab.
- [x] Run a built-in quadruped locomotion play script.
- [ ] Save inference video or screen recording.
- [x] Record robot model structure: floating base, 12 joints, foot bodies.
- [x] Record observable signals: joint state, base pose, contact force/state.
- [x] Record pretrained policy command tracking and gait/contact signals.
- [x] Summarize Week 01 baseline results.

## Signal Probe

Run:

```bash
cd /home/lyj/walking_robot_ws
./scripts/isaaclab_go2_probe.sh
```

Expected outputs:

- `go2_state_probe.csv`
- `go2_state_probe_metadata.json`

Status: completed on 2026-05-29. The probe recorded 200 samples at 50 Hz for
environment 0 with `zero` actions. Foot contact bodies were resolved as
`FL_foot`, `FR_foot`, `RL_foot`, and `RR_foot`.

## Pretrained Policy Probe

Run:

```bash
cd /home/lyj/walking_robot_ws
./scripts/isaaclab_go2_policy_probe.sh
```

Expected outputs:

- `go2_policy_probe.csv`
- `go2_policy_probe_metadata.json`

After it finishes:

```bash
python3 scripts/plot_go2_policy_probe.py
```

Status: completed on 2026-05-29. See `policy_probe_run.md`.
