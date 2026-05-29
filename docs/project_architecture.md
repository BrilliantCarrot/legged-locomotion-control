# Project Architecture

## Core Direction

The project should keep Isaac Lab training and evaluation independent from ROS 2
where possible. ROS 2 is used at the interface layer, especially for navigation
commands, visualization, logging, and later integration with existing AMR-style
planning modules.

## Package Boundary

### Isaac Lab Python Code

Use for:

- locomotion task configuration
- observation/action/reward/termination analysis
- PPO training and checkpoint management
- inference and video recording
- contact/gait logging
- terrain and domain randomization experiments

### ROS 2 Python Code

Use for:

- goal-to-velocity command generation
- command smoothing and saturation
- evaluation orchestration
- publishing policy commands in a ROS-compatible interface

### ROS 2 C++ Code

Use later if needed for:

- A* or waypoint planner reuse
- navigation logic shared with previous AMR work
- low-latency command bridges
- heavier runtime components that benefit from static typing and CMake builds

## First Milestone

1. Verify Isaac Lab and quadruped example execution.
2. Record baseline inference output.
3. Log base pose, joint state, and foot contact data.
4. Keep ROS 2 package ready for week 9 navigation command integration.

