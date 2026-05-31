#!/usr/bin/env python3

"""Log command tracking and contact signals from a pretrained Go2 policy."""

import argparse
import csv
import json
import sys
from pathlib import Path

from isaaclab.app import AppLauncher


REPO_ROOT = Path(__file__).resolve().parents[1]
RSL_RL_SCRIPT_DIR = REPO_ROOT / "external" / "IsaacLab" / "scripts" / "reinforcement_learning" / "rsl_rl"
if RSL_RL_SCRIPT_DIR.exists():
    sys.path.append(str(RSL_RL_SCRIPT_DIR))

import cli_args  # noqa: E402


parser = argparse.ArgumentParser(description="Probe a pretrained Go2 velocity tracking policy in Isaac Lab.")
parser.add_argument("--task", type=str, default="Isaac-Velocity-Flat-Unitree-Go2-Play-v0")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=1000)
parser.add_argument("--sample_every", type=int, default=1)
parser.add_argument("--env_index", type=int, default=0)
parser.add_argument("--command_name", type=str, default="base_velocity")
parser.add_argument(
    "--action_scale",
    type=float,
    default=None,
    help="Override env_cfg.actions.joint_pos.scale before creating the Isaac Lab environment.",
)
parser.add_argument(
    "--actuator_stiffness",
    type=float,
    default=None,
    help="Override Go2 base_legs actuator stiffness before creating the Isaac Lab environment.",
)
parser.add_argument(
    "--actuator_damping",
    type=float,
    default=None,
    help="Override Go2 base_legs actuator damping before creating the Isaac Lab environment.",
)
parser.add_argument("--output", type=str, default="/home/lyj/walking_robot_ws/experiments/week01/go2_policy_probe.csv")
parser.add_argument(
    "--metadata", type=str, default="/home/lyj/walking_robot_ws/experiments/week01/go2_policy_probe_metadata.json"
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
import time  # noqa: E402
import torch  # noqa: E402

from rsl_rl.runners import DistillationRunner, OnPolicyRunner  # noqa: E402

from isaaclab.envs import DirectMARLEnv, DirectMARLEnvCfg, DirectRLEnvCfg, ManagerBasedRLEnvCfg  # noqa: E402
from isaaclab.envs import multi_agent_to_single_agent  # noqa: E402
from isaaclab.utils.assets import retrieve_file_path  # noqa: E402
from isaaclab.utils.pretrained_checkpoint import get_published_pretrained_checkpoint  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils import get_checkpoint_path  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402


def _as_float_list(tensor) -> list[float]:
    return [float(x) for x in tensor.detach().cpu().tolist()]


def _as_nested_float_list(tensor) -> list:
    return tensor.detach().cpu().tolist()


def _select_foot_indices(body_names: list[str]) -> list[int]:
    foot_indices = [idx for idx, name in enumerate(body_names) if "foot" in name.lower()]
    if foot_indices:
        return foot_indices
    return [idx for idx, name in enumerate(body_names) if "calf" in name.lower()]


def _resolve_checkpoint(agent_cfg: RslRlBaseRunnerCfg) -> str | None:
    task_name = args_cli.task.split(":")[-1]
    train_task_name = task_name.replace("-Play", "")

    if args_cli.use_pretrained_checkpoint:
        return get_published_pretrained_checkpoint("rsl_rl", train_task_name)
    if args_cli.checkpoint:
        return retrieve_file_path(args_cli.checkpoint)

    log_root_path = Path("logs") / "rsl_rl" / agent_cfg.experiment_name
    return get_checkpoint_path(str(log_root_path.resolve()), agent_cfg.load_run, agent_cfg.load_checkpoint)


def _get_leg_actuator_cfg(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg):
    actuators = env_cfg.scene.robot.actuators
    if "base_legs" in actuators:
        return actuators["base_legs"]
    if len(actuators) == 1:
        return next(iter(actuators.values()))
    raise KeyError(f"Could not select leg actuator from actuator keys: {list(actuators.keys())}")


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
    if args_cli.action_scale is not None:
        env_cfg.actions.joint_pos.scale = args_cli.action_scale
    leg_actuator_cfg = _get_leg_actuator_cfg(env_cfg)
    if args_cli.actuator_stiffness is not None:
        leg_actuator_cfg.stiffness = args_cli.actuator_stiffness
    if args_cli.actuator_damping is not None:
        leg_actuator_cfg.damping = args_cli.actuator_damping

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
    joint_names = list(robot.data.joint_names)
    contact_body_names = list(contact_sensor.body_names)
    foot_contact_indices = _select_foot_indices(contact_body_names)
    foot_contact_names = [contact_body_names[idx] for idx in foot_contact_indices]
    reward_term_names = [name for name, _ in raw_env.reward_manager.get_active_iterable_terms(env_index)]

    metadata = {
        "task": args_cli.task,
        "num_envs": args_cli.num_envs,
        "env_index": env_index,
        "steps": args_cli.steps,
        "sample_every": args_cli.sample_every,
        "command_name": args_cli.command_name,
        "action_scale": float(env_cfg.actions.joint_pos.scale),
        "action_scale_override": args_cli.action_scale is not None,
        "actuator_stiffness": float(leg_actuator_cfg.stiffness),
        "actuator_stiffness_override": args_cli.actuator_stiffness is not None,
        "actuator_damping": float(leg_actuator_cfg.damping),
        "actuator_damping_override": args_cli.actuator_damping is not None,
        "device": str(raw_env.device),
        "step_dt": float(raw_env.step_dt),
        "checkpoint": str(resume_path),
        "joint_names": joint_names,
        "default_joint_pos": _as_float_list(robot.data.default_joint_pos[env_index]),
        "joint_pos_limits": _as_nested_float_list(robot.data.joint_pos_limits[env_index]),
        "soft_joint_pos_limits": _as_nested_float_list(robot.data.soft_joint_pos_limits[env_index]),
        "contact_body_names": contact_body_names,
        "foot_contact_names": foot_contact_names,
        "reward_term_names": reward_term_names,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    columns = [
        "step",
        "time_s",
        "command_lin_vel_x",
        "command_lin_vel_y",
        "command_ang_vel_z",
        "base_pos_z",
        "base_lin_vel_b_x",
        "base_lin_vel_b_y",
        "base_lin_vel_b_z",
        "base_ang_vel_b_x",
        "base_ang_vel_b_y",
        "base_ang_vel_b_z",
        "projected_gravity_b_x",
        "projected_gravity_b_y",
        "projected_gravity_b_z",
        "tracking_error_lin_vel_xy",
        "tracking_error_ang_vel_z",
    ]
    columns += [f"action/{name}" for name in joint_names]
    columns += [f"joint_pos/{name}" for name in joint_names]
    columns += [f"joint_vel/{name}" for name in joint_names]
    columns += [f"joint_acc/{name}" for name in joint_names]
    columns += [f"applied_torque/{name}" for name in joint_names]
    columns += [f"contact_force_norm/{name}" for name in foot_contact_names]
    columns += [f"contact_state/{name}" for name in foot_contact_names]
    columns += [f"contact_time/{name}" for name in foot_contact_names]
    columns += [f"air_time/{name}" for name in foot_contact_names]
    columns += [f"last_air_time/{name}" for name in foot_contact_names]
    columns += [f"reward_direct/{name}" for name in reward_term_names]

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
                lin_vel_b = robot.data.root_lin_vel_b[env_index]
                ang_vel_b = robot.data.root_ang_vel_b[env_index]
                projected_gravity_b = robot.data.projected_gravity_b[env_index]
                root_state = robot.data.root_state_w[env_index]
                joint_pos = robot.data.joint_pos[env_index]
                joint_vel = robot.data.joint_vel[env_index]
                joint_acc = robot.data.joint_acc[env_index]
                applied_torque = robot.data.applied_torque[env_index]
                action = actions[env_index]

                contact_forces = contact_sensor.data.net_forces_w[env_index, foot_contact_indices, :]
                contact_force_norms = torch.norm(contact_forces, dim=-1)
                contact_states = contact_force_norms > 1.0
                contact_time = contact_sensor.data.current_contact_time[env_index, foot_contact_indices]
                air_time = contact_sensor.data.current_air_time[env_index, foot_contact_indices]
                last_air_time = contact_sensor.data.last_air_time[env_index, foot_contact_indices]
                reward_values = [value[0] for _, value in raw_env.reward_manager.get_active_iterable_terms(env_index)]
                lin_error = torch.norm(command[:2] - lin_vel_b[:2])
                yaw_error = torch.abs(command[2] - ang_vel_b[2])

                row = [
                    step,
                    step * float(raw_env.step_dt),
                    *_as_float_list(command[:3]),
                    float(root_state[2].detach().cpu()),
                    *_as_float_list(lin_vel_b),
                    *_as_float_list(ang_vel_b),
                    *_as_float_list(projected_gravity_b),
                    float(lin_error.detach().cpu()),
                    float(yaw_error.detach().cpu()),
                    *_as_float_list(action),
                    *_as_float_list(joint_pos),
                    *_as_float_list(joint_vel),
                    *_as_float_list(joint_acc),
                    *_as_float_list(applied_torque),
                    *_as_float_list(contact_force_norms),
                    *[int(x) for x in contact_states.detach().cpu().tolist()],
                    *_as_float_list(contact_time),
                    *_as_float_list(air_time),
                    *_as_float_list(last_air_time),
                    *reward_values,
                ]
                writer.writerow(row)

            sleep_time = float(raw_env.step_dt) - (time.time() - start_time)
            if args_cli.real_time and sleep_time > 0:
                time.sleep(sleep_time)

    print(f"[INFO] Wrote CSV log: {output_path}")
    print(f"[INFO] Wrote metadata: {metadata_path}")
    print(f"[INFO] Loaded checkpoint: {resume_path}")
    print(f"[INFO] Foot contact bodies: {foot_contact_names}")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
