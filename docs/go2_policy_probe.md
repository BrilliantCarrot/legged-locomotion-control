# Go2 Pretrained Policy Probe

This step records the built-in pretrained Go2 velocity tracking policy instead
of zero actions.

The probe logs:

- sampled `base_velocity` command
- measured body-frame base velocity
- XY and yaw-rate tracking error
- policy action vector
- joint position and velocity
- foot contact state and contact force

Run:

```bash
cd /home/lyj/walking_robot_ws
./scripts/isaaclab_go2_policy_probe.sh
```

Expected outputs:

```text
experiments/week01/go2_policy_probe.csv
experiments/week01/go2_policy_probe_metadata.json
```

After the probe finishes, plot the data:

```bash
python3 scripts/plot_go2_policy_probe.py
```

Expected plots:

```text
experiments/week01/plots/go2_policy_tracking.png
experiments/week01/plots/go2_policy_tracking_error.png
experiments/week01/plots/go2_policy_actions.png
experiments/week01/plots/go2_policy_contact.png
experiments/week01/plots/go2_policy_summary.json
```

This is the first control-performance dataset for the project. The important
numbers are the mean and 95th percentile velocity-tracking errors, plus whether
the contact sequence shows a stable alternating gait instead of dragging all
feet.
