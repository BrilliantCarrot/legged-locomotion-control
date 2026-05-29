# Isaac Lab Installation Plan

## Local Isaac Sim State

The machine already has Isaac Sim installed in:

```text
/home/lyj/venv/issac_env
```

Be careful with the spelling: the actual local directory is `issac_env`, not
`isaac_env`.

Current detected version:

```text
isaacsim 5.1.0.0
Python 3.11.15
```

The executable is available as:

```bash
/home/lyj/venv/issac_env/bin/isaacsim
```

## Recommended Isaac Lab Version

Use Isaac Lab `v2.3.0` for compatibility with Isaac Sim 5.1.0.

Install it as source under:

```text
/home/lyj/walking_robot_ws/external/IsaacLab
```

`external/` is ignored by git because Isaac Lab is an upstream dependency, not
this project's own source.

## Install Steps

From `/home/lyj/walking_robot_ws`:

```bash
mkdir -p external
git clone --branch v2.3.0 https://github.com/isaac-sim/IsaacLab.git external/IsaacLab
cd external/IsaacLab
./isaaclab.sh --install
```

Installed state:

```text
/home/lyj/walking_robot_ws/external/IsaacLab
tag: v2.3.0
```

Installed editable packages:

- `isaaclab==0.47.2`
- `isaaclab_tasks==0.11.6`
- `isaaclab_rl==0.4.4`
- `rsl-rl-lib==3.0.1`

Manual fix applied during installation:

```bash
python -m pip install --no-build-isolation flatdict==4.0.1
python -m pip install -e source/isaaclab
```

Then verify:

```bash
./isaaclab.sh --help
./isaaclab.sh -p -c "import isaaclab; print('isaaclab import ok')"
```

For modules that touch Omniverse/PhysX APIs, create the Isaac Sim app first.
Plain Python imports can fail with `No module named 'omni.physics'` if the
Isaac Sim runtime has not been initialized.

Known warnings:

- Codex's sandboxed command environment cannot access the GPU, so Isaac Sim
  reports CUDA/NVML errors there.
- The user's normal terminal reports `nvidia-smi` and PyTorch CUDA correctly.
  Run actual simulation commands from the user's normal terminal.
- `pip check` reports conflicts around `click`, `psutil`, and missing
  `torchaudio`. Do not tune these blindly until the first Isaac Lab run is
  tested from the user's normal terminal.

## First Quadruped Target

After installation, find available locomotion tasks:

```bash
cd /home/lyj/walking_robot_ws/external/IsaacLab
./isaaclab.sh -p scripts/environments/list_envs.py | grep -Ei 'anymal|go1|go2|quadruped|velocity'
```

The first run should be a built-in quadruped velocity tracking task in play or
inference mode before any custom reward changes.

Confirmed candidates:

- `Isaac-Velocity-Flat-Unitree-Go2-v0`
- `Isaac-Velocity-Flat-Unitree-Go2-Play-v0`
- `Isaac-Velocity-Rough-Unitree-Go2-v0`
- `Isaac-Velocity-Rough-Unitree-Go2-Play-v0`
- `Isaac-Velocity-Flat-Unitree-Go1-v0`
- `Isaac-Velocity-Flat-Anymal-C-v0`
- `Isaac-Navigation-Flat-Anymal-C-v0`

Recommended first target:

```text
Robot: Unitree Go2
Task: Isaac-Velocity-Flat-Unitree-Go2-Play-v0
```

Run from the user's normal terminal:

```bash
cd /home/lyj/walking_robot_ws/external/IsaacLab
source /home/lyj/venv/issac_env/bin/activate
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
  --task Isaac-Velocity-Flat-Unitree-Go2-Play-v0 \
  --num_envs 16
```

## Virtual Environment Rules

Always activate the Isaac Sim virtual environment before running Isaac Sim or
Isaac Lab:

```bash
source /home/lyj/venv/issac_env/bin/activate
```

Do not mix the system Python, ROS 2 Python, and Isaac Sim Python when running
Isaac Lab. The ROS 2 workspace can still be built with the normal ROS 2
environment, but Isaac Lab scripts should run inside the Isaac Sim virtual
environment.

Recommended split:

- ROS 2 package build/test: normal ROS 2 terminal in `/home/lyj/walking_robot_ws`
- Isaac Lab simulation/training: Isaac Sim virtual environment, then
  `external/IsaacLab/isaaclab.sh`

When adding helper scripts, make the Python path explicit instead of assuming
whatever `python` happens to be active.
