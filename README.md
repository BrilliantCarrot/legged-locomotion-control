![Example Image](images/example_scene.png)

# Isaac Lab Quadruped Locomotion Control & Navigation

This workspace is for a quadruped locomotion project based on Isaac Lab, PPO
training, gait/contact analysis, terrain/domain randomization, disturbance
testing, and ROS 2 navigation command integration.

## Language Split

- Python: Isaac Lab tasks, PPO training/evaluation, reward tuning, logging,
  plotting, gait/contact analysis, and ROS 2 command-interface nodes.
- C++: optional later-stage ROS 2 components where deterministic runtime,
  planner reuse, or integration with existing AMR code is useful.

The main implementation starts in Python because Isaac Lab and RL experiment
workflows are Python-first.

## Initial ROS 2 Package

- `src/quadruped_nav`: `ament_python` package for high-level navigation command
  generation.

The first node is `goal_to_cmd_vel_node`, which converts a goal pose and current
odometry into a velocity command:

```text
Goal Pose -> Command Generator -> desired vx, vy, yaw_rate
          -> RL Locomotion Policy -> Joint Command
```

## Build

```bash
colcon build --symlink-install
source install/setup.bash
```

## Run

```bash
ros2 launch quadruped_nav goal_to_cmd_vel.launch.py
```

The node subscribes to:

- `/odom` (`nav_msgs/Odometry`)
- `/goal_pose` (`geometry_msgs/PoseStamped`)

The node publishes:

- `/cmd_vel` (`geometry_msgs/Twist`)

## First Isaac Lab Run

From a normal terminal with GPU access:

```bash
cd /home/lyj/walking_robot_ws
./scripts/isaaclab_go2_play.sh
```

This runs the built-in Unitree Go2 flat velocity tracking play task with a
pretrained checkpoint when available.

## Current Baseline

- Robot: Unitree Go2
- First task: `Isaac-Velocity-Flat-Unitree-Go2-Play-v0`
- Notes: [docs/go2_model_and_task.md](docs/go2_model_and_task.md)
- Week 01 report: [docs/week01_report.md](docs/week01_report.md)
- Week 01 Korean summary: [docs/week01_summary_kr.txt](docs/week01_summary_kr.txt)
- Week 02 plan: [docs/week02_mdp_analysis.md](docs/week02_mdp_analysis.md)
- Week 02 Korean summary: [docs/week02_summary_kr.txt](docs/week02_summary_kr.txt)

## Signal Probe

```bash
cd /home/lyj/walking_robot_ws
./scripts/isaaclab_go2_probe.sh
```

This writes base, joint, and contact signals to `experiments/week01/`.

Plot the probe output:

```bash
python3 scripts/plot_go2_probe.py
```

## Pretrained Policy Probe

Record command tracking, policy actions, and foot contacts from the pretrained
Go2 policy:

```bash
./scripts/isaaclab_go2_policy_probe.sh
python3 scripts/plot_go2_policy_probe.py
```

Notes: [docs/go2_policy_probe.md](docs/go2_policy_probe.md)

Analyze the policy rollout for Week 02 MDP metrics:

```bash
python3 scripts/analyze_go2_policy_probe.py
python3 scripts/analyze_go2_reward_tracking.py
python3 scripts/analyze_go2_joint_limits.py
```

Analyze the Week 03 actuator and PD-control path:

```bash
python3 scripts/analyze_go2_actuator_pd.py
python3 scripts/analyze_go2_pd_sensitivity.py
```

Run closed-loop action-scale probes from a normal GPU terminal:

```bash
./scripts/isaaclab_go2_action_scale_sweep.sh 0.20 0.25 0.35
```

Run closed-loop actuator-gain probes:

```bash
./scripts/isaaclab_go2_gain_sweep.sh 0.25
```

Analyze contact/gait patterns from the closed-loop runs:

```bash
python3 scripts/analyze_go2_gait_contact.py
```

Generate Week 03 completion artifacts:

```bash
python3 scripts/plot_go2_action_target_torque.py
python3 scripts/simulate_1dof_pd.py
```

Notes: [docs/week03_actuator_pd_control_kr.txt](docs/week03_actuator_pd_control_kr.txt)

Generate Week 04 leg kinematics artifacts:

```bash
python3 scripts/analyze_go2_leg_kinematics.py
python3 scripts/analyze_go2_leg_kinematics_3d.py
python3 scripts/analyze_go2_four_leg_kinematics.py
python3 scripts/analyze_go2_trot_gait_ik.py
```

Log Isaac Lab rollout foot positions for comparison with FK/IK results:

```bash
./scripts/isaaclab_go2_foot_position_probe.sh
python3 scripts/compare_go2_trot_vs_isaac_rollout.py
```

Notes: [docs/week04_leg_kinematics_kr.txt](docs/week04_leg_kinematics_kr.txt)
