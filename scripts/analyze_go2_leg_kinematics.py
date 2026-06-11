#!/usr/bin/env python3

"""Week 04 Go2 planar leg FK/IK analysis."""

import argparse
import json
import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


THIGH_LENGTH_M = 0.213
CALF_LENGTH_M = 0.213
HIP_OFFSET_M = 0.0955

FRONT_THIGH_LIMIT = (-1.5707999467849731, 3.4906997680664062)
REAR_THIGH_LIMIT = (-0.5235999226570129, 4.537899494171143)
CALF_LIMIT = (-2.7227001190185547, -0.8377599120140076)

FRONT_THIGH_SOFT_LIMIT = (-1.3177247047424316, 3.2376246452331543)
REAR_THIGH_SOFT_LIMIT = (-0.2705249786376953, 4.284824371337891)
CALF_SOFT_LIMIT = (-2.628453016281128, -0.9320070147514343)


def fk_planar(q_thigh: np.ndarray, q_calf: np.ndarray, l1: float, l2: float) -> tuple[np.ndarray, np.ndarray]:
    """Forward kinematics in the sagittal leg plane.

    Coordinate convention:
    - x: forward
    - z: downward from the hip/thigh pitch joint
    - q_thigh = 0, q_calf = 0 means a fully straight leg pointing downward.
    """
    x = l1 * np.sin(q_thigh) + l2 * np.sin(q_thigh + q_calf)
    z = l1 * np.cos(q_thigh) + l2 * np.cos(q_thigh + q_calf)
    return x, z


def ik_planar(
    x: np.ndarray,
    z: np.ndarray,
    l1: float,
    l2: float,
    knee_direction: str = "bent_back",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Inverse kinematics for the two-link sagittal leg model."""
    r2 = np.square(x) + np.square(z)
    cos_q2 = (r2 - l1**2 - l2**2) / (2.0 * l1 * l2)
    reachable = (cos_q2 >= -1.0) & (cos_q2 <= 1.0)

    q_calf = np.full_like(cos_q2, np.nan, dtype=float)
    q_thigh = np.full_like(cos_q2, np.nan, dtype=float)

    clipped_cos = np.clip(cos_q2, -1.0, 1.0)
    knee_angle = np.arccos(clipped_cos)
    if knee_direction == "bent_back":
        q2 = -knee_angle
    elif knee_direction == "bent_forward":
        q2 = knee_angle
    else:
        raise ValueError(f"unknown knee_direction: {knee_direction}")

    phi = np.arctan2(x, z)
    correction = np.arctan2(l2 * np.sin(q2), l1 + l2 * np.cos(q2))
    q1 = phi - correction

    q_thigh[reachable] = q1[reachable]
    q_calf[reachable] = q2[reachable]
    return q_thigh, q_calf, reachable


def within_limits(q: np.ndarray, limits: tuple[float, float]) -> np.ndarray:
    return (q >= limits[0]) & (q <= limits[1])


def make_workspace(l1: float, l2: float, thigh_limits: tuple[float, float], calf_limits: tuple[float, float]) -> pd.DataFrame:
    q_thigh_values = np.linspace(thigh_limits[0], thigh_limits[1], 160)
    q_calf_values = np.linspace(calf_limits[0], calf_limits[1], 160)
    q_thigh_grid, q_calf_grid = np.meshgrid(q_thigh_values, q_calf_values)
    x, z = fk_planar(q_thigh_grid, q_calf_grid, l1, l2)
    return pd.DataFrame(
        {
            "x_m": x.ravel(),
            "z_down_m": z.ravel(),
            "q_thigh_rad": q_thigh_grid.ravel(),
            "q_calf_rad": q_calf_grid.ravel(),
        }
    )


def make_foot_trajectory(samples: int, center_x: float, center_z: float, stride: float, lift: float) -> pd.DataFrame:
    phase = np.linspace(0.0, 1.0, samples, endpoint=False)
    x = center_x + 0.5 * stride * np.sin(2.0 * math.pi * phase)
    swing = np.maximum(0.0, np.sin(2.0 * math.pi * phase))
    z = center_z - lift * swing
    return pd.DataFrame({"phase": phase, "x_cmd_m": x, "z_cmd_down_m": z})


def analyze_trajectory(
    trajectory: pd.DataFrame,
    l1: float,
    l2: float,
    thigh_limits: tuple[float, float],
    calf_limits: tuple[float, float],
    soft_thigh_limits: tuple[float, float],
    soft_calf_limits: tuple[float, float],
) -> tuple[dict, pd.DataFrame]:
    x_cmd = trajectory["x_cmd_m"].to_numpy()
    z_cmd = trajectory["z_cmd_down_m"].to_numpy()
    q_thigh, q_calf, reachable = ik_planar(x_cmd, z_cmd, l1, l2)
    x_fk, z_fk = fk_planar(q_thigh, q_calf, l1, l2)
    position_error = np.sqrt(np.square(x_fk - x_cmd) + np.square(z_fk - z_cmd))

    hard_limit_ok = within_limits(q_thigh, thigh_limits) & within_limits(q_calf, calf_limits)
    soft_limit_ok = within_limits(q_thigh, soft_thigh_limits) & within_limits(q_calf, soft_calf_limits)
    valid = reachable & hard_limit_ok

    out = trajectory.copy()
    out["q_thigh_rad"] = q_thigh
    out["q_calf_rad"] = q_calf
    out["x_fk_m"] = x_fk
    out["z_fk_down_m"] = z_fk
    out["fk_ik_error_m"] = position_error
    out["reachable"] = reachable.astype(int)
    out["hard_limit_ok"] = hard_limit_ok.astype(int)
    out["soft_limit_ok"] = soft_limit_ok.astype(int)

    valid_q = out.loc[valid, ["q_thigh_rad", "q_calf_rad"]]
    dq = valid_q.diff().dropna()
    if len(dq) == 0:
        mean_joint_step = float("nan")
        max_joint_step = float("nan")
    else:
        joint_step_norm = np.sqrt(np.square(dq["q_thigh_rad"]) + np.square(dq["q_calf_rad"]))
        mean_joint_step = float(joint_step_norm.mean())
        max_joint_step = float(joint_step_norm.max())

    metrics = {
        "trajectory_samples": int(len(out)),
        "reachable_ratio": float(reachable.mean()),
        "hard_joint_limit_violation_ratio": float((~hard_limit_ok).mean()),
        "soft_joint_limit_violation_ratio": float((~soft_limit_ok).mean()),
        "max_fk_ik_position_error_m": float(np.nanmax(position_error)),
        "mean_fk_ik_position_error_m": float(np.nanmean(position_error)),
        "q_thigh_min_rad": float(np.nanmin(q_thigh)),
        "q_thigh_max_rad": float(np.nanmax(q_thigh)),
        "q_calf_min_rad": float(np.nanmin(q_calf)),
        "q_calf_max_rad": float(np.nanmax(q_calf)),
        "mean_joint_step_rad": mean_joint_step,
        "max_joint_step_rad": max_joint_step,
    }
    return metrics, out


def plot_workspace(workspace: pd.DataFrame, default_point: dict, trajectory: pd.DataFrame, output_dir: Path) -> None:
    fig, axis = plt.subplots(figsize=(8, 7))
    axis.scatter(workspace["x_m"], workspace["z_down_m"], s=1, alpha=0.12, label="soft-limit workspace")
    axis.plot(trajectory["x_cmd_m"], trajectory["z_cmd_down_m"], color="tab:red", linewidth=2, label="foot trajectory")
    axis.scatter(
        [default_point["x_m"]],
        [default_point["z_down_m"]],
        color="black",
        s=45,
        label="front default pose",
        zorder=4,
    )
    axis.set_title("Go2 Simplified Planar Leg Workspace")
    axis.set_xlabel("x forward [m]")
    axis.set_ylabel("z down [m]")
    axis.grid(True, alpha=0.3)
    axis.axis("equal")
    axis.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_dir / "go2_planar_leg_workspace.png", dpi=160)
    plt.close(fig)


def plot_trajectory_solution(solution: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)

    axes[0].plot(solution["phase"], solution["x_cmd_m"], label="x command")
    axes[0].plot(solution["phase"], solution["z_cmd_down_m"], label="z command")
    axes[0].set_ylabel("foot pos [m]")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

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

    fig.suptitle("IK-Based Foot Trajectory")
    fig.tight_layout()
    fig.savefig(output_dir / "go2_ik_foot_trajectory.png", dpi=160)
    plt.close(fig)


def write_report(metrics: dict, default_point: dict, output_dir: Path) -> None:
    lines = [
        "Go2 leg kinematics analysis",
        "",
        "Model scope:",
        "- This is a simplified 2D sagittal-plane leg model.",
        "- The Go2 hip ab/adduction joint is held fixed in this first FK/IK step.",
        "- The thigh and calf joints are modeled as a two-link serial chain.",
        "",
        "Coordinate convention:",
        "- x: forward from the hip/thigh joint",
        "- z_down: downward from the hip/thigh joint",
        "- q_thigh = 0, q_calf = 0 means the leg is straight downward.",
        "",
        "Link lengths used:",
        f"- hip lateral offset, documented but not used in 2D FK: {HIP_OFFSET_M:.4f} m",
        f"- thigh length: {THIGH_LENGTH_M:.4f} m",
        f"- calf length: {CALF_LENGTH_M:.4f} m",
        "",
        "FK equations:",
        "x = L1 * sin(q_thigh) + L2 * sin(q_thigh + q_calf)",
        "z_down = L1 * cos(q_thigh) + L2 * cos(q_thigh + q_calf)",
        "",
        "Front-leg default pose:",
        f"- q_thigh: {default_point['q_thigh_rad']:.4f} rad",
        f"- q_calf: {default_point['q_calf_rad']:.4f} rad",
        f"- foot x: {default_point['x_m']:.4f} m",
        f"- foot z_down: {default_point['z_down_m']:.4f} m",
        "",
        "IK trajectory result:",
        f"- samples: {metrics['trajectory_samples']}",
        f"- reachable ratio: {metrics['reachable_ratio']:.4f}",
        f"- hard joint limit violation ratio: {metrics['hard_joint_limit_violation_ratio']:.4f}",
        f"- soft joint limit violation ratio: {metrics['soft_joint_limit_violation_ratio']:.4f}",
        f"- max FK/IK position error: {metrics['max_fk_ik_position_error_m'] * 1000.0:.6f} mm",
        f"- mean FK/IK position error: {metrics['mean_fk_ik_position_error_m'] * 1000.0:.6f} mm",
        f"- q_thigh range: [{metrics['q_thigh_min_rad']:.4f}, {metrics['q_thigh_max_rad']:.4f}] rad",
        f"- q_calf range: [{metrics['q_calf_min_rad']:.4f}, {metrics['q_calf_max_rad']:.4f}] rad",
        f"- mean joint step: {metrics['mean_joint_step_rad']:.6f} rad/sample",
        f"- max joint step: {metrics['max_joint_step_rad']:.6f} rad/sample",
        "",
        "Interpretation:",
        "- FK answers: if the joint angles are known, where is the foot?",
        "- IK answers: if the desired foot position is known, what joint angles are needed?",
        "- This connects joint-space control from Week 03 to task-space foot control for gait generation.",
    ]
    (output_dir / "go2_leg_kinematics_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze simplified Go2 planar leg FK/IK.")
    parser.add_argument("--output_dir", default="/home/lyj/walking_robot_ws/experiments/week04")
    parser.add_argument("--trajectory_samples", type=int, default=200)
    parser.add_argument("--center_x", type=float, default=0.02)
    parser.add_argument("--center_z", type=float, default=0.31)
    parser.add_argument("--stride", type=float, default=0.10)
    parser.add_argument("--lift", type=float, default=0.045)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    default_q_thigh = 0.800000011920929
    default_q_calf = -1.5
    default_x, default_z = fk_planar(
        np.array(default_q_thigh),
        np.array(default_q_calf),
        THIGH_LENGTH_M,
        CALF_LENGTH_M,
    )
    default_point = {
        "q_thigh_rad": float(default_q_thigh),
        "q_calf_rad": float(default_q_calf),
        "x_m": float(default_x),
        "z_down_m": float(default_z),
    }

    workspace = make_workspace(THIGH_LENGTH_M, CALF_LENGTH_M, FRONT_THIGH_SOFT_LIMIT, CALF_SOFT_LIMIT)
    trajectory = make_foot_trajectory(args.trajectory_samples, args.center_x, args.center_z, args.stride, args.lift)
    metrics, trajectory_solution = analyze_trajectory(
        trajectory,
        THIGH_LENGTH_M,
        CALF_LENGTH_M,
        FRONT_THIGH_LIMIT,
        CALF_LIMIT,
        FRONT_THIGH_SOFT_LIMIT,
        CALF_SOFT_LIMIT,
    )

    metrics.update(
        {
            "model": "simplified_planar_2link_go2_leg",
            "thigh_length_m": THIGH_LENGTH_M,
            "calf_length_m": CALF_LENGTH_M,
            "hip_offset_m": HIP_OFFSET_M,
            "front_thigh_limit_rad": list(FRONT_THIGH_LIMIT),
            "front_thigh_soft_limit_rad": list(FRONT_THIGH_SOFT_LIMIT),
            "calf_limit_rad": list(CALF_LIMIT),
            "calf_soft_limit_rad": list(CALF_SOFT_LIMIT),
            "default_front_pose": default_point,
            "trajectory_command": {
                "center_x_m": args.center_x,
                "center_z_down_m": args.center_z,
                "stride_m": args.stride,
                "lift_m": args.lift,
            },
        }
    )

    workspace.to_csv(output_dir / "go2_planar_leg_workspace.csv", index=False)
    trajectory_solution.to_csv(output_dir / "go2_ik_foot_trajectory.csv", index=False)
    (output_dir / "go2_leg_kinematics_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_report(metrics, default_point, output_dir)
    plot_workspace(workspace, default_point, trajectory_solution, output_dir)
    plot_trajectory_solution(trajectory_solution, output_dir)

    print(f"[INFO] Wrote Go2 leg kinematics analysis to: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
