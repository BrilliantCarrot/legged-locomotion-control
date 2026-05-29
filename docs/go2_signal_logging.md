# Go2 Signal Logging

## Purpose

Log the first low-level signals needed for locomotion analysis:

- base pose and velocity
- joint position and velocity
- foot contact force/state/time

The first probe uses zero actions. It is a sensor/data access test, not a
performance evaluation of the policy.

## Run

Run from a normal terminal with GPU access:

```bash
cd /home/lyj/walking_robot_ws
./scripts/isaaclab_go2_probe.sh
```

Outputs:

```text
experiments/week01/go2_state_probe.csv
experiments/week01/go2_state_probe_metadata.json
```

## Script

The implementation is:

```text
scripts/go2_state_probe.py
```

It creates `Isaac-Velocity-Flat-Unitree-Go2-Play-v0`, steps the environment for
200 control steps, and records environment 0.

## CSV Groups

- `base_*`: root pose and velocity from `robot.data.root_state_w`
- `joint_pos/*`: joint positions from `robot.data.joint_pos`
- `joint_vel/*`: joint velocities from `robot.data.joint_vel`
- `contact_force_norm/*`: foot contact normal force norms from `contact_sensor.data.net_forces_w`
- `contact_state/*`: contact force norm greater than 1 N
- `contact_time/*`: current continuous contact time
- `air_time/*`: current continuous air time

## Next Extension

After this probe works, extend the logger to run the pretrained policy and save:

- commanded `vx`, `vy`, `yaw_rate`
- measured base velocity
- tracking error
- contact sequence plot
- foot duty factor

