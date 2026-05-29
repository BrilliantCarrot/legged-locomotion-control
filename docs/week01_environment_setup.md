# Week 01 Environment Setup

## Goal

Prepare the local machine and workspace for Isaac Lab quadruped locomotion
experiments.

Week 01 is complete only when the following are true:

- Isaac Lab can be launched from a known local path.
- A built-in quadruped locomotion task can run in play/inference mode.
- Base pose, joint state, and contact-related signals can be inspected or logged.
- A short baseline inference video or screen recording is saved.

## Current Local Audit

Checked from `/home/lyj/walking_robot_ws` on 2026-05-29.

| Item | Current result |
| --- | --- |
| OS | Ubuntu 22.04.5 LTS |
| Kernel | 6.8.0-111-generic |
| ROS 2 | Humble |
| Python | 3.10.12 |
| PyTorch | 2.9.1+cu130 in user's VS Code/terminal Python |
| `torch.cuda.is_available()` | `True` in user's VS Code/terminal Python |
| GPU | NVIDIA GeForce RTX 5070, 12 GB |
| `nvidia-smi` | Works in user's terminal |
| NVIDIA PCI device | Present: `01:00.0 NVIDIA Corporation Device 2f04` |
| Installed NVIDIA driver | `nvidia-driver-580-open` |
| `ubuntu-drivers` recommendation | `nvidia-driver-595-open` |
| Isaac Lab | Installed at `/home/lyj/walking_robot_ws/external/IsaacLab`, tag `v2.3.0` |

The main blocker is no longer GPU availability. The user's terminal confirms
CUDA works with PyTorch on the RTX 5070. Isaac Lab is now installed. The next
gate is running the first Go2 velocity tracking play task from the user's normal
terminal.

Note: Codex's sandboxed command environment previously reported `nvidia-smi`
failure and `torch.cuda.is_available() == False`. Treat that as an execution
environment mismatch, not the machine's actual GPU state.

## Recheck Command

Run:

```bash
./scripts/check_environment.sh
```

Expected before training:

- `nvidia-smi` prints GPU information.
- `torch_cuda_available: True`
- `/home/lyj/walking_robot_ws/external/IsaacLab/isaaclab.sh` exists.

## First Isaac Lab Run Gate

Before locomotion experiments, verify a built-in task from the user's normal
terminal:

```bash
cd /home/lyj/walking_robot_ws/external/IsaacLab
source /home/lyj/venv/issac_env/bin/activate
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
  --task Isaac-Velocity-Flat-Unitree-Go2-Play-v0 \
  --num_envs 16
```

## Workspace Policy

This workspace keeps three layers separate:

- ROS 2 interface code: `src/`
- project documentation: `docs/`
- experiment outputs and notes: `experiments/`

Isaac Lab task code should be added after the local Isaac Lab installation path
is confirmed. We should avoid copying large Isaac Lab source trees into this
workspace unless we intentionally vendor a small custom extension.

## First Execution Target

Once Isaac Lab is available, the first target is a built-in velocity tracking
task for a quadruped robot, preferably Unitree Go2/Go1 or ANYmal depending on
the installed Isaac Lab task registry.

The first successful run should record:

- task name
- robot asset
- action type
- observation terms
- command terms
- reward terms
- termination conditions
- inference video path
