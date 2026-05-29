# Week 01 Report: Isaac Lab Go2 Baseline

Date: 2026-05-29

## Goal

Week 01 focused on making the quadruped locomotion stack runnable and
inspectable before modifying rewards, training, or ROS 2 integration.

The target was:

- confirm GPU/PyTorch/Isaac Sim/Isaac Lab environment
- run a built-in Unitree Go2 locomotion task
- identify the robot model, action, observation, reward, and termination terms
- log base, joint, command, policy action, and contact signals
- produce the first control-performance baseline

## Environment

| Item | Result |
| --- | --- |
| OS | Ubuntu 22.04.5 LTS |
| ROS 2 | Humble |
| GPU | NVIDIA GeForce RTX 5070, 12 GB |
| PyTorch CUDA | `torch.cuda.is_available() == True` in user terminal |
| Isaac Sim | 5.1.0 |
| Isaac Lab | `/home/lyj/walking_robot_ws/external/IsaacLab`, tag `v2.3.0` |
| Isaac venv | `/home/lyj/venv/issac_env` |

Important note: the Isaac virtual environment path is spelled `issac_env`.
Project scripts use that exact path.

## Robot And Task

| Item | Result |
| --- | --- |
| Robot | Unitree Go2 |
| Asset | `Robots/Unitree/Go2/go2.usd` |
| Task | `Isaac-Velocity-Flat-Unitree-Go2-Play-v0` |
| Train task | `Isaac-Velocity-Flat-Unitree-Go2-v0` |
| Command | `base_velocity`: `vx`, `vy`, `yaw_rate` |
| Action | 12D joint position target |
| Policy rate | 50 Hz |
| Physics dt | 0.005 s |
| Policy observation shape | 48 |
| Checkpoint | `.pretrained_checkpoints/rsl_rl/Isaac-Velocity-Flat-Unitree-Go2-v0/checkpoint.pt` |

The policy outputs joint position targets, not raw torques. The lower-level
actuator model applies the PD/motor behavior.

## MDP Summary

Observation terms:

| Term | Shape |
| --- | ---: |
| `base_lin_vel` | 3 |
| `base_ang_vel` | 3 |
| `projected_gravity` | 3 |
| `velocity_commands` | 3 |
| `joint_pos` | 12 |
| `joint_vel` | 12 |
| `actions` | 12 |

Reward terms:

| Term | Weight |
| --- | ---: |
| `track_lin_vel_xy_exp` | 1.5 |
| `track_ang_vel_z_exp` | 0.75 |
| `lin_vel_z_l2` | -2.0 |
| `ang_vel_xy_l2` | -0.05 |
| `dof_torques_l2` | -0.0002 |
| `dof_acc_l2` | -2.5e-07 |
| `action_rate_l2` | -0.01 |
| `feet_air_time` | 0.25 |
| `flat_orientation_l2` | -2.5 |
| `dof_pos_limits` | 0.0 |

Termination terms:

| Term | Meaning |
| --- | --- |
| `time_out` | episode reaches time limit |
| `base_contact` | base contact failure |

## Experiments

### First Play Run

Command:

```bash
cd /home/lyj/walking_robot_ws
./scripts/isaaclab_go2_play.sh
```

Result:

- Isaac Sim launched successfully.
- 16 Go2 robots moved in the flat velocity tracking task.
- The pretrained checkpoint loaded successfully.
- The run used `cuda:0`.

### Zero-Action Signal Probe

Command:

```bash
cd /home/lyj/walking_robot_ws
./scripts/isaaclab_go2_probe.sh
python3 scripts/plot_go2_probe.py
```

Purpose:

- verify signal access for base state, joints, and foot contacts
- confirm foot body names
- validate CSV and plotting workflow

Outputs:

- `experiments/week01/go2_state_probe.csv`
- `experiments/week01/go2_state_probe_metadata.json`
- `experiments/week01/plots/go2_probe_base.png`
- `experiments/week01/plots/go2_probe_joint_positions.png`
- `experiments/week01/plots/go2_probe_contact.png`

### Pretrained Policy Probe

Command:

```bash
cd /home/lyj/walking_robot_ws
./scripts/isaaclab_go2_policy_probe.sh
python3 scripts/plot_go2_policy_probe.py
```

Purpose:

- measure command tracking under the pretrained policy
- log policy actions, joint signals, and foot contact forces
- create the first control-performance baseline

Outputs:

- `experiments/week01/go2_policy_probe.csv`
- `experiments/week01/go2_policy_probe_metadata.json`
- `experiments/week01/plots/go2_policy_tracking.png`
- `experiments/week01/plots/go2_policy_tracking_error.png`
- `experiments/week01/plots/go2_policy_actions.png`
- `experiments/week01/plots/go2_policy_contact.png`
- `experiments/week01/plots/go2_policy_summary.json`

## Baseline Metrics

From the 20 s pretrained policy probe:

| Metric | Value |
| --- | ---: |
| Samples | 1000 |
| Duration | 19.98 s |
| Mean XY velocity tracking error | 0.0453 m/s |
| 95th percentile XY velocity tracking error | 0.0736 m/s |
| Mean yaw-rate tracking error | 0.0468 rad/s |
| 95th percentile yaw-rate tracking error | 0.1097 rad/s |
| Mean base height | 0.2386 m |
| Max absolute policy action | 2.7281 |

Interpretation:

The pretrained Go2 policy tracks the sampled velocity command well in this
short flat-ground run. This gives a stable baseline before training a custom
policy or modifying rewards.

The binary contact ratio is close to 1.0 for all feet. That means the first
contact-state threshold is enough to verify sensor wiring, but it is not a
strong gait metric yet. Gait analysis should use stricter force thresholds,
contact-time/air-time signals, phase offsets, or contact force peaks.

## Week 01 Outcome

Completed:

- Isaac Lab and Go2 task are runnable.
- The workspace has reproducible scripts for play, probing, and plotting.
- The Unitree Go2 MDP has been inspected.
- The first control-performance baseline exists.
- Generated data and plots are stored under `experiments/week01/`.

Remaining manual artifact:

- Save one representative Isaac Sim screenshot or short screen recording for
  portfolio documentation.

## Week 02 Entry Point

Week 02 should move from environment setup into MDP and locomotion-control
analysis:

- break down each observation term and why it matters for locomotion control
- inspect reward equations in source code, not only reward names
- compute per-step tracking reward/error signals from rollout data
- improve gait/contact analysis using phase and contact timing
- decide the first custom metric set for future training comparisons
