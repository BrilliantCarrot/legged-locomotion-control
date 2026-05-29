# Unitree Go2 Model and Velocity Task

## Source Files

- Robot asset config:
  `external/IsaacLab/source/isaaclab_assets/isaaclab_assets/robots/unitree.py`
- Common velocity task:
  `external/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/velocity_env_cfg.py`
- Go2 rough override:
  `external/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/go2/rough_env_cfg.py`
- Go2 flat override:
  `external/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/go2/flat_env_cfg.py`
- RSL-RL PPO config:
  `external/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/go2/agents/rsl_rl_ppo_cfg.py`

## Robot Model

The project baseline robot is Unitree Go2.

| Item | Value |
| --- | --- |
| Asset | `Robots/Unitree/Go2/go2.usd` |
| Base | floating base |
| Actuated joints | 12 |
| Joint groups | hip, thigh, calf for each leg |
| Initial base height | `z = 0.4 m` |
| Contact sensors | enabled in USD spawn config |
| Actuator model | DC motor |
| Effort limit | `23.5` |
| Saturation effort | `23.5` |
| Velocity limit | `30.0` |
| PD stiffness | `25.0` |
| PD damping | `0.5` |

Initial joint pose pattern:

| Joint pattern | Initial position |
| --- | ---: |
| `.*L_hip_joint` | `0.1` |
| `.*R_hip_joint` | `-0.1` |
| `F[L,R]_thigh_joint` | `0.8` |
| `R[L,R]_thigh_joint` | `1.0` |
| `.*_calf_joint` | `-1.5` |

## First Task

| Item | Value |
| --- | --- |
| Play task | `Isaac-Velocity-Flat-Unitree-Go2-Play-v0` |
| Train task | `Isaac-Velocity-Flat-Unitree-Go2-v0` |
| Command term | `base_velocity` |
| Command type | uniform velocity command |
| Command dimensions | `vx`, `vy`, `yaw_rate` plus heading logic |
| Action term | `joint_pos` |
| Action dimension | 12 |
| Policy observation shape in play run | 48 |
| Episode length | 20 s |
| Physics dt | 0.005 s |
| Decimation | 4 |
| Policy/control step | 0.02 s, 50 Hz |

## Command Ranges

From the common velocity task config:

| Command | Range |
| --- | --- |
| `lin_vel_x` | `[-1.0, 1.0] m/s` |
| `lin_vel_y` | `[-1.0, 1.0] m/s` |
| `ang_vel_z` | `[-1.0, 1.0] rad/s` |
| `heading` | `[-pi, pi] rad` |
| Resampling time | `10.0 s` |

## Observation Terms

The flat play task disables height scan, so the first successful play run used
48 policy observations:

| Term | Shape | Notes |
| --- | ---: | --- |
| `base_lin_vel` | 3 | base linear velocity |
| `base_ang_vel` | 3 | base angular velocity |
| `projected_gravity` | 3 | body orientation cue |
| `velocity_commands` | 3 | generated command |
| `joint_pos` | 12 | relative joint positions |
| `joint_vel` | 12 | relative joint velocities |
| `actions` | 12 | previous actions |

In rough terrain configs, `height_scan` is additionally available unless
disabled by the flat override.

## Action

The policy outputs a 12-dimensional joint position target:

```text
joint_pos = JointPositionActionCfg(
    asset_name="robot",
    joint_names=[".*"],
    scale=0.25 for Go2,
    use_default_offset=True,
)
```

This means the neural policy is not directly outputting torques. It outputs
joint position offsets/targets, and the robot actuator model handles the lower
level PD/motor behavior.

## Rewards

Confirmed in the first flat Go2 play run:

| Reward term | Weight | Meaning |
| --- | ---: | --- |
| `track_lin_vel_xy_exp` | `1.5` | track commanded planar velocity |
| `track_ang_vel_z_exp` | `0.75` | track commanded yaw rate |
| `lin_vel_z_l2` | `-2.0` | penalize vertical base velocity |
| `ang_vel_xy_l2` | `-0.05` | penalize roll/pitch angular velocity |
| `dof_torques_l2` | `-0.0002` | penalize torque effort |
| `dof_acc_l2` | `-2.5e-7` | penalize joint acceleration |
| `action_rate_l2` | `-0.01` | penalize action changes |
| `feet_air_time` | `0.25` | encourage stepping behavior |
| `flat_orientation_l2` | `-2.5` | penalize body tilt |
| `dof_pos_limits` | `0.0` | configured but disabled by zero weight |

## Termination

| Term | Meaning |
| --- | --- |
| `time_out` | episode reaches time limit |
| `base_contact` | base contacts the ground or other geometry above threshold |

## PPO Baseline

Flat Go2 RSL-RL PPO config:

| Item | Value |
| --- | --- |
| Max iterations | 300 |
| Steps per env | 24 |
| Save interval | 50 |
| Experiment name | `unitree_go2_flat` |
| Actor hidden dims | `[128, 128, 128]` |
| Critic hidden dims | `[128, 128, 128]` |
| Activation | ELU |
| Learning rate | `1e-3` |
| Gamma | `0.99` |
| Lambda | `0.95` |
| PPO clip | `0.2` |
| Entropy coefficient | `0.01` |
| Desired KL | `0.01` |

## First Run Result

The first successful run loaded:

```text
/home/lyj/walking_robot_ws/external/IsaacLab/.pretrained_checkpoints/rsl_rl/Isaac-Velocity-Flat-Unitree-Go2-v0/checkpoint.pt
```

Go2 robots were visible and moving in Isaac Sim 5.1.0.

