#!/usr/bin/env python3

"""Analyze Go2 action-to-PD-control behavior from policy probe data."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _require_columns(df: pd.DataFrame, columns: list[str]) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")


def _dc_motor_limits(
    joint_vel: pd.Series,
    effort_limit: float,
    saturation_effort: float,
    velocity_limit: float,
) -> tuple[pd.Series, pd.Series]:
    vel_at_effort_limit = velocity_limit * (1.0 + effort_limit / saturation_effort)
    clipped_vel = joint_vel.clip(lower=-vel_at_effort_limit, upper=vel_at_effort_limit)
    torque_speed_top = saturation_effort * (1.0 - clipped_vel / velocity_limit)
    torque_speed_bottom = saturation_effort * (-1.0 - clipped_vel / velocity_limit)
    max_effort = torque_speed_top.clip(upper=effort_limit)
    min_effort = torque_speed_bottom.clip(lower=-effort_limit)
    return min_effort, max_effort


def compute_pd_metrics(
    df: pd.DataFrame,
    metadata: dict,
    action_scale: float,
    stiffness: float,
    damping: float,
    effort_limit: float,
    saturation_effort: float,
    velocity_limit: float,
    saturation_tolerance: float,
) -> tuple[dict, pd.DataFrame]:
    joint_names = metadata.get("joint_names", [])
    default_joint_pos = metadata.get("default_joint_pos", [])
    if not joint_names or not default_joint_pos:
        raise ValueError(
            "metadata does not contain joint_names and default_joint_pos. "
            "Re-run ./scripts/isaaclab_go2_policy_probe.sh with the updated probe first."
        )
    if len(joint_names) != len(default_joint_pos):
        raise ValueError("joint_names and default_joint_pos have different lengths.")

    required = []
    for joint in joint_names:
        required.extend(
            [
                f"action/{joint}",
                f"joint_pos/{joint}",
                f"joint_vel/{joint}",
                f"applied_torque/{joint}",
            ]
        )
    _require_columns(df, required)

    timeseries = pd.DataFrame({"step": df["step"], "time_s": df["time_s"]})
    joints = []

    all_error = []
    all_torque_usage = []
    all_saturation = []
    all_logged_model_error = []

    for joint, default_pos in zip(joint_names, default_joint_pos):
        action = df[f"action/{joint}"]
        joint_pos = df[f"joint_pos/{joint}"]
        joint_vel = df[f"joint_vel/{joint}"]
        logged_applied_torque = df[f"applied_torque/{joint}"]

        target_pos = float(default_pos) + action_scale * action
        pos_error = target_pos - joint_pos
        pd_computed_torque = stiffness * pos_error - damping * joint_vel
        min_effort, max_effort = _dc_motor_limits(joint_vel, effort_limit, saturation_effort, velocity_limit)
        estimated_applied_torque = pd_computed_torque.clip(lower=min_effort, upper=max_effort)
        saturation_mask = (pd_computed_torque < min_effort - saturation_tolerance) | (
            pd_computed_torque > max_effort + saturation_tolerance
        )
        logged_model_error = estimated_applied_torque - logged_applied_torque

        timeseries[f"target_pos/{joint}"] = target_pos
        timeseries[f"pos_error/{joint}"] = pos_error
        timeseries[f"pd_computed_torque/{joint}"] = pd_computed_torque
        timeseries[f"estimated_applied_torque/{joint}"] = estimated_applied_torque
        timeseries[f"torque_model_error/{joint}"] = logged_model_error
        timeseries[f"saturation/{joint}"] = saturation_mask.astype(int)

        all_error.append(pos_error.to_numpy())
        all_torque_usage.append((estimated_applied_torque.abs() / effort_limit).to_numpy())
        all_saturation.append(saturation_mask.to_numpy())
        all_logged_model_error.append(logged_model_error.to_numpy())

        joints.append(
            {
                "joint": joint,
                "target_min_rad": float(target_pos.min()),
                "target_mean_rad": float(target_pos.mean()),
                "target_max_rad": float(target_pos.max()),
                "actual_min_rad": float(joint_pos.min()),
                "actual_mean_rad": float(joint_pos.mean()),
                "actual_max_rad": float(joint_pos.max()),
                "position_error_mean_rad": float(pos_error.mean()),
                "position_error_rms_rad": float(np.sqrt(np.mean(np.square(pos_error)))),
                "position_error_max_abs_rad": float(pos_error.abs().max()),
                "action_mean_abs": float(action.abs().mean()),
                "action_max_abs": float(action.abs().max()),
                "joint_velocity_rms_rad_s": float(np.sqrt(np.mean(np.square(joint_vel)))),
                "joint_velocity_max_abs_rad_s": float(joint_vel.abs().max()),
                "pd_computed_torque_mean_abs_nm": float(pd_computed_torque.abs().mean()),
                "pd_computed_torque_max_abs_nm": float(pd_computed_torque.abs().max()),
                "applied_torque_mean_abs_nm": float(estimated_applied_torque.abs().mean()),
                "applied_torque_max_abs_nm": float(estimated_applied_torque.abs().max()),
                "effort_limit_usage_max": float((estimated_applied_torque.abs() / effort_limit).max()),
                "saturation_count": int(saturation_mask.sum()),
                "saturation_ratio": float(saturation_mask.mean()),
                "logged_torque_model_error_rms_nm": float(np.sqrt(np.mean(np.square(logged_model_error)))),
                "logged_torque_model_error_max_abs_nm": float(logged_model_error.abs().max()),
            }
        )

    error_values = np.concatenate(all_error)
    torque_usage_values = np.concatenate(all_torque_usage)
    saturation_values = np.concatenate(all_saturation)
    model_error_values = np.concatenate(all_logged_model_error)

    metrics = {
        "samples": int(len(df)),
        "joint_count": int(len(joint_names)),
        "action_scale": float(action_scale),
        "stiffness": float(stiffness),
        "damping": float(damping),
        "effort_limit_nm": float(effort_limit),
        "saturation_effort_nm": float(saturation_effort),
        "velocity_limit_rad_s": float(velocity_limit),
        "global_position_error_rms_rad": float(np.sqrt(np.mean(np.square(error_values)))),
        "global_position_error_max_abs_rad": float(np.max(np.abs(error_values))),
        "global_effort_limit_usage_max": float(np.max(torque_usage_values)),
        "global_saturation_ratio": float(np.mean(saturation_values)),
        "global_logged_torque_model_error_rms_nm": float(np.sqrt(np.mean(np.square(model_error_values)))),
        "global_logged_torque_model_error_max_abs_nm": float(np.max(np.abs(model_error_values))),
        "joints": joints,
    }
    return metrics, timeseries


def plot_tracking(df: pd.DataFrame, timeseries: pd.DataFrame, metadata: dict, output_dir: Path) -> None:
    joint_names = metadata["joint_names"]
    selected_joints = ["FL_hip_joint", "FL_thigh_joint", "FL_calf_joint"]
    selected_joints = [joint for joint in selected_joints if joint in joint_names]

    fig, axes = plt.subplots(len(selected_joints), 1, figsize=(11, 7), sharex=True)
    if len(selected_joints) == 1:
        axes = [axes]
    for axis, joint in zip(axes, selected_joints):
        axis.plot(df["time_s"], df[f"joint_pos/{joint}"], label="actual", linewidth=1.4)
        axis.plot(df["time_s"], timeseries[f"target_pos/{joint}"], label="target", linewidth=1.1, alpha=0.8)
        axis.set_ylabel(f"{joint}\nrad")
        axis.grid(True, alpha=0.25)
    axes[0].legend(loc="upper right")
    axes[-1].set_xlabel("time [s]")
    fig.suptitle("Go2 Joint Position Target Tracking")
    fig.tight_layout()
    fig.savefig(output_dir / "go2_pd_target_tracking.png", dpi=160)
    plt.close(fig)


def plot_summary(metrics: dict, output_dir: Path) -> None:
    joints = metrics["joints"]
    names = [joint["joint"] for joint in joints]
    error_rms = [joint["position_error_rms_rad"] for joint in joints]
    saturation_ratio = [joint["saturation_ratio"] for joint in joints]
    effort_usage = [joint["effort_limit_usage_max"] for joint in joints]

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    axes[0].bar(names, error_rms, color="tab:blue")
    axes[0].set_ylabel("RMS pos error [rad]")
    axes[0].grid(True, axis="y", alpha=0.25)

    axes[1].bar(names, effort_usage, color="tab:orange")
    axes[1].axhline(1.0, color="black", linewidth=1.0, linestyle="--")
    axes[1].set_ylabel("max |torque| / limit")
    axes[1].grid(True, axis="y", alpha=0.25)

    axes[2].bar(names, saturation_ratio, color="tab:red")
    axes[2].set_ylabel("saturation ratio")
    axes[2].set_xticks(range(len(names)))
    axes[2].set_xticklabels(names, rotation=45, ha="right")
    axes[2].grid(True, axis="y", alpha=0.25)

    fig.suptitle("Go2 PD Actuator Summary")
    fig.tight_layout()
    fig.savefig(output_dir / "go2_pd_actuator_summary.png", dpi=160)
    plt.close(fig)


def write_report(metrics: dict, output_dir: Path) -> None:
    lines = [
        "Go2 actuator / PD control analysis",
        "",
        "Control path:",
        "raw policy action -> default joint position + action_scale * action -> joint position target",
        "PD torque estimate = stiffness * (target_pos - joint_pos) - damping * joint_vel",
        "DC motor model clips the torque using effort and velocity limits.",
        "",
        f"Samples: {metrics['samples']}",
        f"Joints: {metrics['joint_count']}",
        f"Action scale: {metrics['action_scale']:.3f} rad/action",
        f"Stiffness: {metrics['stiffness']:.3f} Nm/rad",
        f"Damping: {metrics['damping']:.3f} Nms/rad",
        f"Effort limit: {metrics['effort_limit_nm']:.3f} Nm",
        f"Saturation effort: {metrics['saturation_effort_nm']:.3f} Nm",
        f"Velocity limit: {metrics['velocity_limit_rad_s']:.3f} rad/s",
        "",
        "Overall:",
        f"- Global RMS position tracking error: {metrics['global_position_error_rms_rad']:.4f} rad",
        f"- Global max abs position tracking error: {metrics['global_position_error_max_abs_rad']:.4f} rad",
        f"- Global max effort usage: {metrics['global_effort_limit_usage_max']:.4f}",
        f"- Global saturation ratio: {metrics['global_saturation_ratio']:.4f}",
        f"- Logged torque model RMS error: {metrics['global_logged_torque_model_error_rms_nm']:.4f} Nm",
        "",
        "Per-joint summary:",
    ]
    for joint in metrics["joints"]:
        lines.append(
            "- {joint}: RMS pos error {err:.4f} rad, max effort usage {eff:.3f}, "
            "saturation ratio {sat:.4f}, max |action| {act:.3f}".format(
                joint=joint["joint"],
                err=joint["position_error_rms_rad"],
                eff=joint["effort_limit_usage_max"],
                sat=joint["saturation_ratio"],
                act=joint["action_max_abs"],
            )
        )
    (output_dir / "go2_pd_actuator_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze Unitree Go2 policy actions as joint-position PD commands.")
    parser.add_argument("--csv", default="/home/lyj/walking_robot_ws/experiments/week01/go2_policy_probe.csv")
    parser.add_argument(
        "--metadata", default="/home/lyj/walking_robot_ws/experiments/week01/go2_policy_probe_metadata.json"
    )
    parser.add_argument("--output_dir", default="/home/lyj/walking_robot_ws/experiments/week03")
    parser.add_argument("--action_scale", type=float, default=0.25)
    parser.add_argument("--stiffness", type=float, default=25.0)
    parser.add_argument("--damping", type=float, default=0.5)
    parser.add_argument("--effort_limit", type=float, default=23.5)
    parser.add_argument("--saturation_effort", type=float, default=23.5)
    parser.add_argument("--velocity_limit", type=float, default=30.0)
    parser.add_argument("--saturation_tolerance", type=float, default=1e-5)
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    metadata = json.loads(Path(args.metadata).read_text(encoding="utf-8"))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics, timeseries = compute_pd_metrics(
        df=df,
        metadata=metadata,
        action_scale=args.action_scale,
        stiffness=args.stiffness,
        damping=args.damping,
        effort_limit=args.effort_limit,
        saturation_effort=args.saturation_effort,
        velocity_limit=args.velocity_limit,
        saturation_tolerance=args.saturation_tolerance,
    )

    (output_dir / "go2_pd_actuator_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    timeseries.to_csv(output_dir / "go2_pd_actuator_timeseries.csv", index=False)
    plot_tracking(df, timeseries, metadata, output_dir)
    plot_summary(metrics, output_dir)
    write_report(metrics, output_dir)

    print(f"[INFO] Wrote actuator/PD analysis to: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
