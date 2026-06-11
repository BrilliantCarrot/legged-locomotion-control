#!/usr/bin/env python3

"""Week 04 Go2 3-DOF leg FK/IK analysis."""

import argparse
import json
import math
import os
import sys
import types
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")


def _prefer_user_mpl_toolkits() -> None:
    """Avoid mixing user-installed matplotlib with Ubuntu's old mpl_toolkits.

    On this machine, /usr/bin/python3 loads matplotlib from ~/.local but may
    resolve mpl_toolkits from /usr/lib first. That version mismatch breaks
    Axes3D. Pre-registering the matching user-site mpl_toolkits namespace keeps
    true Matplotlib 3D plotting available without changing system packages.
    """
    py_version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    candidates = [
        Path.home() / ".local" / "lib" / py_version / "site-packages" / "mpl_toolkits",
        Path(sys.prefix) / "lib" / py_version / "site-packages" / "mpl_toolkits",
    ]
    for toolkit_path in candidates:
        if toolkit_path.is_dir():
            module = types.ModuleType("mpl_toolkits")
            module.__path__ = [str(toolkit_path)]
            module.__package__ = "mpl_toolkits"
            sys.modules["mpl_toolkits"] = module
            return


_prefer_user_mpl_toolkits()

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


THIGH_LENGTH_M = 0.213
CALF_LENGTH_M = 0.213
HIP_OFFSET_M = 0.0955

HIP_LIMIT = (-1.0471998453140259, 1.0471998453140259)
FRONT_THIGH_LIMIT = (-1.5707999467849731, 3.4906997680664062)
CALF_LIMIT = (-2.7227001190185547, -0.8377599120140076)

HIP_SOFT_LIMIT = (-0.9424798488616943, 0.9424798488616943)
FRONT_THIGH_SOFT_LIMIT = (-1.3177247047424316, 3.2376246452331543)
CALF_SOFT_LIMIT = (-2.628453016281128, -0.9320070147514343)


def fk_planar(q_thigh: np.ndarray, q_calf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sagittal-plane FK used before adding hip ab/adduction."""
    x = THIGH_LENGTH_M * np.sin(q_thigh) + CALF_LENGTH_M * np.sin(q_thigh + q_calf)
    z_plane = THIGH_LENGTH_M * np.cos(q_thigh) + CALF_LENGTH_M * np.cos(q_thigh + q_calf)
    return x, z_plane


def ik_planar(x: np.ndarray, z_plane: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """2-link planar IK with the Go2-like negative calf-angle branch."""
    r2 = np.square(x) + np.square(z_plane)
    cos_q_calf = (r2 - THIGH_LENGTH_M**2 - CALF_LENGTH_M**2) / (2.0 * THIGH_LENGTH_M * CALF_LENGTH_M)
    reachable = (cos_q_calf >= -1.0) & (cos_q_calf <= 1.0)

    q_thigh = np.full_like(cos_q_calf, np.nan, dtype=float)
    q_calf = np.full_like(cos_q_calf, np.nan, dtype=float)

    q2 = -np.arccos(np.clip(cos_q_calf, -1.0, 1.0))
    phi = np.arctan2(x, z_plane)
    correction = np.arctan2(CALF_LENGTH_M * np.sin(q2), THIGH_LENGTH_M + CALF_LENGTH_M * np.cos(q2))
    q1 = phi - correction

    q_thigh[reachable] = q1[reachable]
    q_calf[reachable] = q2[reachable]
    return q_thigh, q_calf, reachable


def fk_3d(
    q_hip: np.ndarray,
    q_thigh: np.ndarray,
    q_calf: np.ndarray,
    side_sign: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simplified 3-DOF leg FK.

    Coordinate convention:
    - x: forward
    - y: left
    - z_down: downward
    - side_sign: +1 for left legs, -1 for right legs

    The thigh/calf links form a sagittal plane first. The hip joint rotates the
    lateral hip offset and sagittal leg extension in the y-z_down plane.
    """
    x, z_plane = fk_planar(q_thigh, q_calf)
    lateral_offset = side_sign * HIP_OFFSET_M
    y = lateral_offset * np.cos(q_hip) - z_plane * np.sin(q_hip)
    z_down = lateral_offset * np.sin(q_hip) + z_plane * np.cos(q_hip)
    return x, y, z_down


def ik_3d(
    x: np.ndarray,
    y: np.ndarray,
    z_down: np.ndarray,
    side_sign: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Analytic IK for the simplified Go2 3-DOF leg model."""
    lateral_offset = side_sign * HIP_OFFSET_M
    yz_radius_sq = np.square(y) + np.square(z_down)
    z_plane_sq = yz_radius_sq - HIP_OFFSET_M**2
    hip_reachable = z_plane_sq >= 0.0
    z_plane = np.sqrt(np.maximum(z_plane_sq, 0.0))

    base_angle = np.arctan2(z_plane, lateral_offset)
    target_angle = np.arctan2(z_down, y)
    q_hip = target_angle - base_angle
    q_hip = np.arctan2(np.sin(q_hip), np.cos(q_hip))
    q_hip = np.where(hip_reachable, q_hip, np.nan)

    q_thigh, q_calf, planar_reachable = ik_planar(x, z_plane)
    reachable = hip_reachable & planar_reachable
    q_thigh = np.where(reachable, q_thigh, np.nan)
    q_calf = np.where(reachable, q_calf, np.nan)
    return q_hip, q_thigh, q_calf, reachable


def within_limits(q: np.ndarray, limits: tuple[float, float]) -> np.ndarray:
    return (q >= limits[0]) & (q <= limits[1])


def make_3d_foot_trajectory(
    samples: int,
    center: tuple[float, float, float],
    stride: float,
    lift: float,
    lateral_sway: float,
) -> pd.DataFrame:
    phase = np.linspace(0.0, 1.0, samples, endpoint=False)
    swing = np.maximum(0.0, np.sin(2.0 * math.pi * phase))
    x = center[0] + 0.5 * stride * np.sin(2.0 * math.pi * phase)
    y = center[1] + lateral_sway * np.sin(4.0 * math.pi * phase)
    z_down = center[2] - lift * swing
    return pd.DataFrame({"phase": phase, "x_cmd_m": x, "y_cmd_m": y, "z_cmd_down_m": z_down})


def analyze_trajectory_3d(trajectory: pd.DataFrame, side_sign: float) -> tuple[dict, pd.DataFrame]:
    x_cmd = trajectory["x_cmd_m"].to_numpy()
    y_cmd = trajectory["y_cmd_m"].to_numpy()
    z_cmd = trajectory["z_cmd_down_m"].to_numpy()

    q_hip, q_thigh, q_calf, reachable = ik_3d(x_cmd, y_cmd, z_cmd, side_sign)
    x_fk, y_fk, z_fk = fk_3d(q_hip, q_thigh, q_calf, side_sign)
    position_error = np.sqrt(np.square(x_fk - x_cmd) + np.square(y_fk - y_cmd) + np.square(z_fk - z_cmd))

    hard_limit_ok = (
        within_limits(q_hip, HIP_LIMIT)
        & within_limits(q_thigh, FRONT_THIGH_LIMIT)
        & within_limits(q_calf, CALF_LIMIT)
    )
    soft_limit_ok = (
        within_limits(q_hip, HIP_SOFT_LIMIT)
        & within_limits(q_thigh, FRONT_THIGH_SOFT_LIMIT)
        & within_limits(q_calf, CALF_SOFT_LIMIT)
    )
    valid = reachable & hard_limit_ok

    out = trajectory.copy()
    out["q_hip_rad"] = q_hip
    out["q_thigh_rad"] = q_thigh
    out["q_calf_rad"] = q_calf
    out["x_fk_m"] = x_fk
    out["y_fk_m"] = y_fk
    out["z_fk_down_m"] = z_fk
    out["fk_ik_error_m"] = position_error
    out["reachable"] = reachable.astype(int)
    out["hard_limit_ok"] = hard_limit_ok.astype(int)
    out["soft_limit_ok"] = soft_limit_ok.astype(int)

    valid_q = out.loc[valid, ["q_hip_rad", "q_thigh_rad", "q_calf_rad"]]
    dq = valid_q.diff().dropna()
    if len(dq) == 0:
        mean_joint_step = float("nan")
        max_joint_step = float("nan")
    else:
        joint_step_norm = np.sqrt(
            np.square(dq["q_hip_rad"]) + np.square(dq["q_thigh_rad"]) + np.square(dq["q_calf_rad"])
        )
        mean_joint_step = float(joint_step_norm.mean())
        max_joint_step = float(joint_step_norm.max())

    metrics = {
        "trajectory_samples": int(len(out)),
        "reachable_ratio": float(reachable.mean()),
        "hard_joint_limit_violation_ratio": float((~hard_limit_ok).mean()),
        "soft_joint_limit_violation_ratio": float((~soft_limit_ok).mean()),
        "max_fk_ik_position_error_m": float(np.nanmax(position_error)),
        "mean_fk_ik_position_error_m": float(np.nanmean(position_error)),
        "q_hip_min_rad": float(np.nanmin(q_hip)),
        "q_hip_max_rad": float(np.nanmax(q_hip)),
        "q_thigh_min_rad": float(np.nanmin(q_thigh)),
        "q_thigh_max_rad": float(np.nanmax(q_thigh)),
        "q_calf_min_rad": float(np.nanmin(q_calf)),
        "q_calf_max_rad": float(np.nanmax(q_calf)),
        "mean_joint_step_rad": mean_joint_step,
        "max_joint_step_rad": max_joint_step,
    }
    return metrics, out


def make_workspace_samples(side_sign: float) -> pd.DataFrame:
    q_hip_values = np.linspace(HIP_SOFT_LIMIT[0], HIP_SOFT_LIMIT[1], 44)
    q_thigh_values = np.linspace(FRONT_THIGH_SOFT_LIMIT[0], FRONT_THIGH_SOFT_LIMIT[1], 70)
    q_calf_values = np.linspace(CALF_SOFT_LIMIT[0], CALF_SOFT_LIMIT[1], 50)
    q_hip_grid, q_thigh_grid, q_calf_grid = np.meshgrid(q_hip_values, q_thigh_values, q_calf_values)
    x, y, z_down = fk_3d(q_hip_grid, q_thigh_grid, q_calf_grid, side_sign)
    return pd.DataFrame(
        {
            "x_m": x.ravel(),
            "y_m": y.ravel(),
            "z_down_m": z_down.ravel(),
            "q_hip_rad": q_hip_grid.ravel(),
            "q_thigh_rad": q_thigh_grid.ravel(),
            "q_calf_rad": q_calf_grid.ravel(),
        }
    )


def plot_3d_workspace(workspace: pd.DataFrame, trajectory: pd.DataFrame, default_point: dict, output_dir: Path) -> None:
    sample = workspace.sample(n=min(18000, len(workspace)), random_state=7)
    fig = plt.figure(figsize=(9, 7))
    axis = fig.add_subplot(111, projection="3d")
    axis.scatter(sample["x_m"], sample["y_m"], sample["z_down_m"], s=1, alpha=0.04, label="soft-limit workspace")
    axis.plot(
        trajectory["x_cmd_m"],
        trajectory["y_cmd_m"],
        trajectory["z_cmd_down_m"],
        color="tab:red",
        linewidth=2.2,
        label="3D foot trajectory",
    )
    axis.scatter(
        [default_point["x_m"]],
        [default_point["y_m"]],
        [default_point["z_down_m"]],
        color="black",
        s=45,
        label="FL default pose",
    )
    axis.set_title("Go2 Simplified 3D Leg Workspace")
    axis.set_xlabel("x forward [m]")
    axis.set_ylabel("y left [m]")
    axis.set_zlabel("z down [m]")
    axis.view_init(elev=24, azim=-58)
    axis.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_dir / "go2_3d_leg_workspace.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    projections = [
        ("x_m", "y_m", "XY projection", "x forward [m]", "y left [m]"),
        ("x_m", "z_down_m", "XZ projection", "x forward [m]", "z down [m]"),
        ("y_m", "z_down_m", "YZ projection", "y left [m]", "z down [m]"),
    ]
    trajectory_columns = {"x_m": "x_cmd_m", "y_m": "y_cmd_m", "z_down_m": "z_cmd_down_m"}
    for axis, (x_col, y_col, title, xlabel, ylabel) in zip(axes, projections):
        axis.scatter(sample[x_col], sample[y_col], s=1, alpha=0.05, label="soft-limit workspace")
        axis.plot(trajectory[trajectory_columns[x_col]], trajectory[trajectory_columns[y_col]], color="tab:red", linewidth=2)
        axis.scatter([default_point[x_col]], [default_point[y_col]], color="black", s=35, zorder=4)
        axis.set_title(title)
        axis.set_xlabel(xlabel)
        axis.set_ylabel(ylabel)
        axis.grid(True, alpha=0.3)
        axis.axis("equal")
    axes[0].legend(loc="best")
    fig.suptitle("Go2 Simplified 3D Leg Workspace Projections")
    fig.tight_layout()
    fig.savefig(output_dir / "go2_3d_leg_workspace_projections.png", dpi=160)
    plt.close(fig)


def plot_3d_trajectory_solution(solution: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)

    axes[0].plot(solution["phase"], solution["x_cmd_m"], label="x command")
    axes[0].plot(solution["phase"], solution["y_cmd_m"], label="y command")
    axes[0].plot(solution["phase"], solution["z_cmd_down_m"], label="z command")
    axes[0].set_ylabel("foot pos [m]")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(solution["phase"], solution["q_hip_rad"], label="q_hip")
    axes[1].plot(solution["phase"], solution["q_thigh_rad"], label="q_thigh")
    axes[1].plot(solution["phase"], solution["q_calf_rad"], label="q_calf")
    axes[1].set_ylabel("joint angle [rad]")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    axes[2].plot(solution["phase"], solution["fk_ik_error_m"] * 1000.0, label="FK/IK error")
    axes[2].set_ylabel("error [mm]")
    axes[2].set_xlabel("gait phase")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()

    fig.suptitle("3D IK-Based Foot Trajectory")
    fig.tight_layout()
    fig.savefig(output_dir / "go2_3d_ik_foot_trajectory.png", dpi=160)
    plt.close(fig)


def write_report(metrics: dict, default_point: dict, output_dir: Path) -> None:
    lines = [
        "Go2 3D leg kinematics analysis",
        "",
        "Model scope:",
        "- This is still a simplified analytic model, not a full USD-derived kinematic tree.",
        "- It extends the Week 04 planar model by adding hip ab/adduction.",
        "- The hip joint rotates the planar thigh/calf leg in the y-z_down plane.",
        "",
        "Coordinate convention:",
        "- x: forward",
        "- y: left",
        "- z_down: downward",
        "- side_sign = +1 for left legs and -1 for right legs",
        "",
        "FK structure:",
        "x_plane = L1 * sin(q_thigh) + L2 * sin(q_thigh + q_calf)",
        "z_plane = L1 * cos(q_thigh) + L2 * cos(q_thigh + q_calf)",
        "y = side * hip_offset * cos(q_hip) - z_plane * sin(q_hip)",
        "z_down = side * hip_offset * sin(q_hip) + z_plane * cos(q_hip)",
        "",
        "FL default pose:",
        f"- q_hip: {default_point['q_hip_rad']:.4f} rad",
        f"- q_thigh: {default_point['q_thigh_rad']:.4f} rad",
        f"- q_calf: {default_point['q_calf_rad']:.4f} rad",
        f"- foot x: {default_point['x_m']:.4f} m",
        f"- foot y: {default_point['y_m']:.4f} m",
        f"- foot z_down: {default_point['z_down_m']:.4f} m",
        "",
        "3D IK trajectory result:",
        f"- samples: {metrics['trajectory_samples']}",
        f"- reachable ratio: {metrics['reachable_ratio']:.4f}",
        f"- hard joint limit violation ratio: {metrics['hard_joint_limit_violation_ratio']:.4f}",
        f"- soft joint limit violation ratio: {metrics['soft_joint_limit_violation_ratio']:.4f}",
        f"- max FK/IK position error: {metrics['max_fk_ik_position_error_m'] * 1000.0:.6f} mm",
        f"- mean FK/IK position error: {metrics['mean_fk_ik_position_error_m'] * 1000.0:.6f} mm",
        f"- q_hip range: [{metrics['q_hip_min_rad']:.4f}, {metrics['q_hip_max_rad']:.4f}] rad",
        f"- q_thigh range: [{metrics['q_thigh_min_rad']:.4f}, {metrics['q_thigh_max_rad']:.4f}] rad",
        f"- q_calf range: [{metrics['q_calf_min_rad']:.4f}, {metrics['q_calf_max_rad']:.4f}] rad",
        f"- mean joint step: {metrics['mean_joint_step_rad']:.6f} rad/sample",
        f"- max joint step: {metrics['max_joint_step_rad']:.6f} rad/sample",
        "",
        "Interpretation:",
        "- The 2D model controlled only forward/down foot motion.",
        "- The 3D model adds lateral foot motion through q_hip.",
        "- go2_3d_leg_workspace.png uses Matplotlib Axes3D.",
        "- This is the bridge toward body-frame four-leg kinematics and trot foot trajectories.",
    ]
    (output_dir / "go2_3d_leg_kinematics_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze simplified Go2 3-DOF leg FK/IK.")
    parser.add_argument("--output_dir", default="/home/lyj/walking_robot_ws/experiments/week04")
    parser.add_argument("--trajectory_samples", type=int, default=240)
    parser.add_argument("--stride", type=float, default=0.10)
    parser.add_argument("--lift", type=float, default=0.045)
    parser.add_argument("--lateral_sway", type=float, default=0.018)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    side_sign = 1.0
    default_q_hip = 0.10000000149011612
    default_q_thigh = 0.800000011920929
    default_q_calf = -1.5
    default_x, default_y, default_z = fk_3d(
        np.array(default_q_hip),
        np.array(default_q_thigh),
        np.array(default_q_calf),
        side_sign,
    )
    default_point = {
        "q_hip_rad": float(default_q_hip),
        "q_thigh_rad": float(default_q_thigh),
        "q_calf_rad": float(default_q_calf),
        "x_m": float(default_x),
        "y_m": float(default_y),
        "z_down_m": float(default_z),
    }

    trajectory = make_3d_foot_trajectory(
        args.trajectory_samples,
        (default_point["x_m"], default_point["y_m"], default_point["z_down_m"]),
        args.stride,
        args.lift,
        args.lateral_sway,
    )
    metrics, trajectory_solution = analyze_trajectory_3d(trajectory, side_sign)
    workspace = make_workspace_samples(side_sign)

    metrics.update(
        {
            "model": "simplified_3d_3dof_go2_leg",
            "side": "FL",
            "side_sign": side_sign,
            "thigh_length_m": THIGH_LENGTH_M,
            "calf_length_m": CALF_LENGTH_M,
            "hip_offset_m": HIP_OFFSET_M,
            "hip_limit_rad": list(HIP_LIMIT),
            "hip_soft_limit_rad": list(HIP_SOFT_LIMIT),
            "front_thigh_limit_rad": list(FRONT_THIGH_LIMIT),
            "front_thigh_soft_limit_rad": list(FRONT_THIGH_SOFT_LIMIT),
            "calf_limit_rad": list(CALF_LIMIT),
            "calf_soft_limit_rad": list(CALF_SOFT_LIMIT),
            "default_fl_pose": default_point,
            "trajectory_command": {
                "stride_m": args.stride,
                "lift_m": args.lift,
                "lateral_sway_m": args.lateral_sway,
            },
        }
    )

    workspace.to_csv(output_dir / "go2_3d_leg_workspace.csv", index=False)
    trajectory_solution.to_csv(output_dir / "go2_3d_ik_foot_trajectory.csv", index=False)
    (output_dir / "go2_3d_leg_kinematics_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    write_report(metrics, default_point, output_dir)
    plot_3d_workspace(workspace, trajectory_solution, default_point, output_dir)
    plot_3d_trajectory_solution(trajectory_solution, output_dir)

    print(f"[INFO] Wrote Go2 3D leg kinematics analysis to: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
