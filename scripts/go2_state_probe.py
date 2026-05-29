#!/usr/bin/env python3

"""Log Unitree Go2 base, joint, and contact signals from an Isaac Lab task."""

import argparse
import csv
import json
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Probe Go2 state and contact signals in Isaac Lab.")
parser.add_argument("--task", type=str, default="Isaac-Velocity-Flat-Unitree-Go2-Play-v0")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=200)
parser.add_argument("--sample_every", type=int, default=1)
parser.add_argument("--env_index", type=int, default=0)
parser.add_argument("--action_mode", choices=["zero", "random"], default="zero")
parser.add_argument("--output", type=str, default="/home/lyj/walking_robot_ws/experiments/week01/go2_state_probe.csv")
parser.add_argument("--metadata", type=str, default="/home/lyj/walking_robot_ws/experiments/week01/go2_state_probe_metadata.json")
parser.add_argument("--disable_fabric", action="store_true", default=False)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402


def _as_float_list(tensor) -> list[float]:
    return [float(x) for x in tensor.detach().cpu().tolist()]


def _select_foot_indices(body_names: list[str]) -> list[int]:
    foot_indices = [idx for idx, name in enumerate(body_names) if "foot" in name.lower()]
    if foot_indices:
        return foot_indices
    return [idx for idx, name in enumerate(body_names) if "calf" in name.lower()]


def main() -> None:
    output_path = Path(args_cli.output)
    metadata_path = Path(args_cli.metadata)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
    )
    env = gym.make(args_cli.task, cfg=env_cfg)
    env.reset()

    raw_env = env.unwrapped
    robot = raw_env.scene["robot"]
    contact_sensor = raw_env.scene["contact_forces"]

    env_index = min(max(args_cli.env_index, 0), args_cli.num_envs - 1)
    joint_names = list(robot.data.joint_names)
    body_names = list(robot.data.body_names)
    contact_body_names = list(contact_sensor.body_names)
    foot_contact_indices = _select_foot_indices(contact_body_names)
    foot_contact_names = [contact_body_names[idx] for idx in foot_contact_indices]

    metadata = {
        "task": args_cli.task,
        "num_envs": args_cli.num_envs,
        "env_index": env_index,
        "steps": args_cli.steps,
        "sample_every": args_cli.sample_every,
        "action_mode": args_cli.action_mode,
        "device": str(raw_env.device),
        "step_dt": float(raw_env.step_dt),
        "joint_names": joint_names,
        "body_names": body_names,
        "contact_body_names": contact_body_names,
        "foot_contact_names": foot_contact_names,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    columns = [
        "step",
        "time_s",
        "base_pos_x",
        "base_pos_y",
        "base_pos_z",
        "base_quat_w",
        "base_quat_x",
        "base_quat_y",
        "base_quat_z",
        "base_lin_vel_x",
        "base_lin_vel_y",
        "base_lin_vel_z",
        "base_ang_vel_x",
        "base_ang_vel_y",
        "base_ang_vel_z",
    ]
    columns += [f"joint_pos/{name}" for name in joint_names]
    columns += [f"joint_vel/{name}" for name in joint_names]
    columns += [f"contact_force_norm/{name}" for name in foot_contact_names]
    columns += [f"contact_state/{name}" for name in foot_contact_names]
    columns += [f"contact_time/{name}" for name in foot_contact_names]
    columns += [f"air_time/{name}" for name in foot_contact_names]

    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(columns)

        for step in range(args_cli.steps):
            with torch.inference_mode():
                if args_cli.action_mode == "random":
                    actions = 2.0 * torch.rand(env.action_space.shape, device=raw_env.device) - 1.0
                else:
                    actions = torch.zeros(env.action_space.shape, device=raw_env.device)
                env.step(actions)

            if step % args_cli.sample_every != 0:
                continue

            root_state = robot.data.root_state_w[env_index]
            joint_pos = robot.data.joint_pos[env_index]
            joint_vel = robot.data.joint_vel[env_index]
            contact_forces = contact_sensor.data.net_forces_w[env_index, foot_contact_indices, :]
            contact_force_norms = torch.norm(contact_forces, dim=-1)
            contact_states = contact_force_norms > 1.0
            contact_time = contact_sensor.data.current_contact_time[env_index, foot_contact_indices]
            air_time = contact_sensor.data.current_air_time[env_index, foot_contact_indices]

            row = [
                step,
                step * float(raw_env.step_dt),
                *_as_float_list(root_state[:3]),
                *_as_float_list(root_state[3:7]),
                *_as_float_list(root_state[7:10]),
                *_as_float_list(root_state[10:13]),
                *_as_float_list(joint_pos),
                *_as_float_list(joint_vel),
                *_as_float_list(contact_force_norms),
                *[int(x) for x in contact_states.detach().cpu().tolist()],
                *_as_float_list(contact_time),
                *_as_float_list(air_time),
            ]
            writer.writerow(row)

    print(f"[INFO] Wrote CSV log: {output_path}")
    print(f"[INFO] Wrote metadata: {metadata_path}")
    print(f"[INFO] Foot contact bodies: {foot_contact_names}")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()

