# Week 02 Plan: MDP And Locomotion-Control Analysis

Week 02 moves from "the task runs" to "we understand what the controller is
optimizing and measuring."

## Objective

Build a control-oriented understanding of the Go2 velocity task:

- what the policy observes
- what the policy commands
- what the reward actually optimizes
- how failures are terminated
- which rollout metrics should be tracked before reward tuning

## Key MDP Facts

### Command

The command term is `base_velocity`.

It produces:

```text
[target_vx_body, target_vy_body, target_yaw_rate]
```

The tracking rewards compare this command against measured base velocity.

### Observation

The flat Go2 policy observation is 48D:

| Term | Shape | Control meaning |
| --- | ---: | --- |
| `base_lin_vel` | 3 | body-frame base linear velocity |
| `base_ang_vel` | 3 | body-frame base angular velocity |
| `projected_gravity` | 3 | orientation/tilt cue |
| `velocity_commands` | 3 | commanded body velocity |
| `joint_pos` | 12 | leg configuration |
| `joint_vel` | 12 | leg motion state |
| `actions` | 12 | previous policy output for action smoothness/context |

The policy does not directly observe global position. This is expected for a
locomotion controller: it is a local velocity-tracking policy, not a full
navigation policy.

### Action

The action is a 12D joint position target:

```text
action -> joint position target offset -> actuator PD/motor model -> torque
```

This means high-level learning controls foot placement and body motion through
joint target modulation, while the actuator model handles low-level motor
dynamics.

## Reward Equations To Inspect

### XY Velocity Tracking

Source:

```text
external/IsaacLab/source/isaaclab/isaaclab/envs/mdp/rewards.py
```

Equation:

```text
lin_vel_error = sum((command_xy - root_lin_vel_b_xy)^2)
reward = exp(-lin_vel_error / std^2)
```

Control meaning:

This is the main "follow the commanded planar velocity" objective.

### Yaw-Rate Tracking

Equation:

```text
ang_vel_error = (command_yaw_rate - root_ang_vel_b_z)^2
reward = exp(-ang_vel_error / std^2)
```

Control meaning:

This makes the robot turn at the commanded yaw rate.

### Stability Penalties

| Reward term | Control role |
| --- | --- |
| `lin_vel_z_l2` | discourage bouncing/falling motion |
| `ang_vel_xy_l2` | discourage roll/pitch angular instability |
| `flat_orientation_l2` | keep body upright |

### Effort And Smoothness Penalties

| Reward term | Control role |
| --- | --- |
| `dof_torques_l2` | reduce motor effort |
| `dof_acc_l2` | reduce aggressive joint acceleration |
| `action_rate_l2` | smooth policy output |
| `dof_pos_limits` | avoid joint limits, currently zero weight |

### Gait Encouragement

`feet_air_time` rewards useful swing phases when the velocity command is large
enough. This is one reason gait/contact analysis matters: the reward is not only
"move at the right speed", it also shapes how the legs step.

## Week 02 Metrics

The current policy probe already logs the inputs needed for the first metric
set:

| Metric | Source |
| --- | --- |
| XY velocity tracking error | command vs `root_lin_vel_b[:2]` |
| yaw-rate tracking error | command yaw vs `root_ang_vel_b[2]` |
| base height min/mean/max | root state |
| action magnitude | policy action |
| action smoothness | action difference over time |
| contact force peaks | foot contact force norm |
| contact transitions | thresholded foot contact force |
| diagonal gait timing | phase relation between FL/RR and FR/RL |

## Immediate Next Tasks

1. Add a gait/contact analysis script using configurable force thresholds.
2. Add action smoothness metrics from the policy probe CSV.
3. Compare tracking error before and after command resampling points.
4. Write a short MDP interpretation table that can be used later in the
   portfolio/report.

## Expected Output

By the end of Week 02, the project should have:

- a repeatable MDP analysis document
- a gait/contact plot with meaningful contact thresholds
- action smoothness and stability metrics
- a clear list of baseline weaknesses to target in reward tuning

## Reward Analysis Update

The first reward/tracking analysis is documented in
`docs/week02_reward_tracking_kr.txt`.

Run:

```bash
python3 scripts/analyze_go2_reward_tracking.py
```

This computes approximate reward terms available from the policy probe CSV:

- `track_lin_vel_xy_exp`
- `track_ang_vel_z_exp`
- `lin_vel_z_l2`
- `ang_vel_xy_l2`
- `action_rate_l2`
- approximate `dof_acc_l2`

The policy probe has been extended to include torque, projected gravity,
air/contact-time signals, and direct Isaac Lab reward terms. Re-run the policy
probe before expecting `dof_torques_l2`, `flat_orientation_l2`, and
`feet_air_time` to appear in the refreshed CSV analysis.
