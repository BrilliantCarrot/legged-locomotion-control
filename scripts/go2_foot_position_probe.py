#!/usr/bin/env python3

"""Log Isaac Lab Go2 foot positions in world and body frames during policy rollout."""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher


REPO_ROOT = Path(__file__).resolve().parents[1]
RSL_RL_SCRIPT_DIR = REPO_ROOT / "external" / "IsaacLab" / "scripts" / "reinforcement_learning" / "rsl_rl"
if RSL_RL_SCRIPT_DIR.exists():
    sys.path.append(str(RSL_RL_SCRIPT_DIR))

import cli_args  # noqa: E402


parser = argparse.ArgumentParser(description="Probe Go2 foot positions from an Isaac Lab pretrained policy rollout.")
parser.add_argument("--task", type=str, default="Isaac-Velocity-Flat-Unitree-Go2-Play-v0")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=1000)
parser.add_argument("--sample_every", type=int, default=1)
parser.add_argument("--env_index", type=int, default=0)
parser.add_argument("--command_name", type=str, default="base_velocity")
parser.add_argument("--output", type=str, default="/home/lyj/walking_robot_ws/experiments/week04/go2_foot_position_probe.csv")
parser.add_argument(
    "--metadata", type=str, default="/home/lyj/walking_robot_ws/experiments/week04/go2_foot_position_probe_metadata.json"
)
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use Isaac Lab's published pretrained checkpoint for the non-Play task.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real time if possible.")
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from rsl_rl.runners import DistillationRunner, OnPolicyRunner  # noqa: E402

from isaaclab.envs import DirectMARLEnv, DirectMARLEnvCfg, DirectRLEnvCfg, ManagerBasedRLEnvCfg  # noqa: E402
from isaaclab.envs import multi_agent_to_single_agent  # noqa: E402
from isaaclab.utils.assets import retrieve_file_path  # noqa: E402
from isaaclab.utils.math import quat_apply_inverse  # noqa: E402
from isaaclab.utils.pretrained_checkpoint import get_published_pretrained_checkpoint  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils import get_checkpoint_path  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402


FOOT_ORDER = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]


def _as_float_list(tensor) -> list[float]:
    return [float(x) for x in tensor.detach().cpu().tolist()]


def _resolve_checkpoint(agent_cfg: RslRlBaseRunnerCfg) -> str | None:
    task_name = args_cli.task.split(":")[-1]
    train_task_name = task_name.replace("-Play", "")

    if args_cli.use_pretrained_checkpoint:
        return get_published_pretrained_checkpoint("rsl_rl", train_task_name)
    if args_cli.checkpoint:
        return retrieve_file_path(args_cli.checkpoint)

    log_root_path = Path("logs") / "rsl_rl" / agent_cfg.experiment_name
    return get_checkpoint_path(str(log_root_path.resolve()), agent_cfg.load_run, agent_cfg.load_checkpoint)


def _select_body_indices(body_names: list[str], desired_names: list[str]) -> tuple[list[int], list[str]]:
    indices = []
    names = []
    for desired_name in desired_names:
        if desired_name in body_names:
            indices.append(body_names.index(desired_name))
            names.append(desired_name)
    if len(indices) == len(desired_names):
        return indices, names

    fallback_indices = [idx for idx, name in enumerate(body_names) if "foot" in name.lower()]
    if fallback_indices:
        return fallback_indices, [body_names[idx] for idx in fallback_indices]

    fallback_indices = [idx for idx, name in enumerate(body_names) if "calf" in name.lower()]
    return fallback_indices, [body_names[idx] for idx in fallback_indices]


def _select_contact_indices(contact_body_names: list[str], foot_body_names: list[str]) -> tuple[list[int], list[str]]:
    indices = []
    names = []
    for foot_name in foot_body_names:
        if foot_name in contact_body_names:
            indices.append(contact_body_names.index(foot_name))
            names.append(foot_name)
    if indices:
        return indices, names

    fallback_indices = [idx for idx, name in enumerate(contact_body_names) if "foot" in name.lower()]
    return fallback_indices, [contact_body_names[idx] for idx in fallback_indices]


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg) -> None:
    output_path = Path(args_cli.output)
    metadata_path = Path(args_cli.metadata)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    env_cfg.sim.use_fabric = not args_cli.disable_fabric

    resume_path = _resolve_checkpoint(agent_cfg)
    if not resume_path:
        raise RuntimeError(f"No pretrained checkpoint is available for task: {args_cli.task}")
    env_cfg.log_dir = str(Path(resume_path).parent)

    gym_env = gym.make(args_cli.task, cfg=env_cfg)
    if isinstance(gym_env.unwrapped, DirectMARLEnv):
        gym_env = multi_agent_to_single_agent(gym_env)

    raw_env = gym_env.unwrapped
    robot = raw_env.scene["robot"]
    contact_sensor = raw_env.scene["contact_forces"]

    env = RslRlVecEnvWrapper(gym_env, clip_actions=agent_cfg.clip_actions)
    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    env_index = min(max(args_cli.env_index, 0), args_cli.num_envs - 1)
    body_names = list(robot.data.body_names)
    contact_body_names = list(contact_sensor.body_names)
    foot_body_indices, foot_body_names = _select_body_indices(body_names, FOOT_ORDER)
    foot_contact_indices, foot_contact_names = _select_contact_indices(contact_body_names, foot_body_names)

    if not foot_body_indices:
        raise RuntimeError(f"Could not find foot bodies from robot body names: {body_names}")

    metadata = {
        "task": args_cli.task,
        "num_envs": args_cli.num_envs,
        "env_index": env_index,
        "steps": args_cli.steps,
        "sample_every": args_cli.sample_every,
        "command_name": args_cli.command_name,
        "device": str(raw_env.device),
        "step_dt": float(raw_env.step_dt),
        "checkpoint": str(resume_path),
        "body_frame_convention": {
            "x": "forward",
            "y": "left",
            "z": "up in Isaac body frame",
            "z_down": "-z_body, added for consistency with this project's FK/IK notes",
        },
        "body_names": body_names,
        "foot_body_names": foot_body_names,
        "foot_body_indices": foot_body_indices,
        "contact_body_names": contact_body_names,
        "foot_contact_names": foot_contact_names,
        "foot_contact_indices": foot_contact_indices,
        "joint_names": list(robot.data.joint_names),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    columns = [
        "step",
        "time_s",
        "command_lin_vel_x",
        "command_lin_vel_y",
        "command_ang_vel_z",
        "base_pos_w_x",
        "base_pos_w_y",
        "base_pos_w_z",
        "base_quat_w_w",
        "base_quat_w_x",
        "base_quat_w_y",
        "base_quat_w_z",
    ]
    for foot_name in foot_body_names:
        columns += [
            f"foot_pos_w/{foot_name}/x",
            f"foot_pos_w/{foot_name}/y",
            f"foot_pos_w/{foot_name}/z",
            f"foot_pos_b/{foot_name}/x",
            f"foot_pos_b/{foot_name}/y",
            f"foot_pos_b/{foot_name}/z_up",
            f"foot_pos_b/{foot_name}/z_down",
        ]
    columns += [f"contact_force_norm/{name}" for name in foot_contact_names]
    columns += [f"contact_state/{name}" for name in foot_contact_names]

    obs = env.get_observations()
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(columns)

        for step in range(args_cli.steps):
            start_time = time.time()
            with torch.inference_mode():
                actions = policy(obs)
                obs, _, _, _ = env.step(actions)

            if step % args_cli.sample_every == 0:
                command = raw_env.command_manager.get_command(args_cli.command_name)[env_index]
                root_pos_w = robot.data.root_pos_w[env_index]
                root_quat_w = robot.data.root_quat_w[env_index]
                foot_pos_w = robot.data.body_pos_w[env_index, foot_body_indices, :]
                foot_rel_w = foot_pos_w - root_pos_w.unsqueeze(0)
                repeated_root_quat = root_quat_w.unsqueeze(0).repeat(len(foot_body_indices), 1)
                foot_pos_b = quat_apply_inverse(repeated_root_quat, foot_rel_w)

                row = [
                    step,
                    step * float(raw_env.step_dt),
                    *_as_float_list(command[:3]),
                    *_as_float_list(root_pos_w),
                    *_as_float_list(root_quat_w),
                ]
                for foot_idx in range(len(foot_body_indices)):
                    body_pos = foot_pos_b[foot_idx]
                    row += [
                        *_as_float_list(foot_pos_w[foot_idx]),
                        float(body_pos[0].detach().cpu()),
                        float(body_pos[1].detach().cpu()),
                        float(body_pos[2].detach().cpu()),
                        float((-body_pos[2]).detach().cpu()),
                    ]

                if foot_contact_indices:
                    contact_forces = contact_sensor.data.net_forces_w[env_index, foot_contact_indices, :]
                    contact_force_norms = torch.norm(contact_forces, dim=-1)
                    contact_states = contact_force_norms > 1.0
                    row += _as_float_list(contact_force_norms)
                    row += [int(x) for x in contact_states.detach().cpu().tolist()]
                writer.writerow(row)

            sleep_time = float(raw_env.step_dt) - (time.time() - start_time)
            if args_cli.real_time and sleep_time > 0:
                time.sleep(sleep_time)

    print(f"[INFO] Wrote CSV log: {output_path}")
    print(f"[INFO] Wrote metadata: {metadata_path}")
    print(f"[INFO] Loaded checkpoint: {resume_path}")
    print(f"[INFO] Foot body names: {foot_body_names}")
    print(f"[INFO] Foot contact names: {foot_contact_names}")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
