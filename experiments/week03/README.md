# Week 03 - Actuator / PD Control

This folder stores analysis outputs for the Go2 action-to-actuator control path.

Run:

```bash
python3 scripts/analyze_go2_actuator_pd.py
```

Main outputs:

- `go2_pd_actuator_metrics.json`
- `go2_pd_actuator_report.txt`
- `go2_pd_actuator_timeseries.csv`
- `go2_pd_target_tracking.png`
- `go2_pd_actuator_summary.png`

Offline sensitivity analysis:

```bash
python3 scripts/analyze_go2_pd_sensitivity.py
```

Additional outputs:

- `go2_pd_sensitivity_grid.csv`
- `go2_pd_sensitivity_grid.json`
- `go2_pd_sensitivity_report.txt`
- `go2_pd_sensitivity_sweeps.png`

Closed-loop action-scale probes:

```bash
./scripts/isaaclab_go2_action_scale_probe.sh 0.25
./scripts/isaaclab_go2_action_scale_sweep.sh 0.20 0.25 0.35
```

Comparison outputs are written under `experiments/week03/closed_loop/`.

Closed-loop actuator-gain probes:

```bash
./scripts/isaaclab_go2_gain_probe.sh 25.0 0.5 0.25
./scripts/isaaclab_go2_gain_sweep.sh 0.25
```

Gain comparison outputs are written under `experiments/week03/closed_loop_gains/`.

Gait/contact comparison:

```bash
python3 scripts/analyze_go2_gait_contact.py
```

Gait/contact outputs are written under `experiments/week03/gait_contact/`.

Completion artifacts:

```bash
python3 scripts/plot_go2_action_target_torque.py
python3 scripts/simulate_1dof_pd.py
```

Additional outputs:

- `action_target_torque/`
- `one_dof_pd/`
