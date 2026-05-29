# First Go2 Isaac Lab Run

## Objective

Run the built-in Unitree Go2 flat velocity tracking task before modifying any
task or reward code.

## Environment

- Isaac Sim env: `/home/lyj/venv/issac_env`
- Isaac Lab: `/home/lyj/walking_robot_ws/external/IsaacLab`
- First task: `Isaac-Velocity-Flat-Unitree-Go2-Play-v0`

## Play Command

Run from the user's normal terminal:

```bash
cd /home/lyj/walking_robot_ws
./scripts/isaaclab_go2_play.sh
```

Equivalent explicit command:

```bash
cd /home/lyj/walking_robot_ws/external/IsaacLab
source /home/lyj/venv/issac_env/bin/activate
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
  --task Isaac-Velocity-Flat-Unitree-Go2-Play-v0 \
  --num_envs 16 \
  --use_pretrained_checkpoint
```

## Smoke Training Command

Use only after play mode works:

```bash
cd /home/lyj/walking_robot_ws
./scripts/isaaclab_go2_train_smoke.sh
```

This runs a short 5-iteration training smoke test, not a real baseline.

## Result Log

Fill this after running:

| Item | Result |
| --- | --- |
| Date/time | 2026-05-29 10:47 KST |
| Command | `./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py --task Isaac-Velocity-Flat-Unitree-Go2-Play-v0 --num_envs 16 --use_pretrained_checkpoint` |
| Task | `Isaac-Velocity-Flat-Unitree-Go2-Play-v0` |
| Robot visible | Yes, 16 Unitree Go2 environments visible |
| Simulation runs | Yes |
| Policy moves robot | Yes |
| Error message, if any | No fatal error in `/home/lyj/result.txt`; non-fatal mesh/fabric warnings observed |
| Screenshot/video path | Screenshot provided in chat; terminal output saved at `/home/lyj/result.txt` |

## Confirmed Runtime Details

- Isaac Lab selected `cuda:0`.
- GPU: NVIDIA GeForce RTX 5070.
- Pretrained checkpoint loaded from:
  `/home/lyj/walking_robot_ws/external/IsaacLab/.pretrained_checkpoints/rsl_rl/Isaac-Velocity-Flat-Unitree-Go2-v0/checkpoint.pt`
- Action space: `joint_pos`, shape 12.
- Policy observation shape: 48.
- Active command: `base_velocity`.
- Active termination terms: `time_out`, `base_contact`.
- Active reward terms: 10 total.

## Notes

- Run these commands in the user's normal terminal, not Codex's sandboxed
  command environment.
- If the pretrained checkpoint is unavailable for Go2, use the smoke training
  command first and then replay the generated checkpoint.
