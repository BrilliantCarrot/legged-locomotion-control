#!/usr/bin/env python3

"""Plot base, joint, and contact signals from the Go2 probe CSV."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import pandas as pd


def _columns_with_prefix(df: pd.DataFrame, prefix: str) -> list[str]:
    return [col for col in df.columns if col.startswith(prefix)]


def plot_base(df: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    t = df["time_s"]

    axes[0].plot(t, df["base_pos_z"], color="tab:blue")
    axes[0].set_ylabel("height [m]")
    axes[0].set_title("Base Height")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t, df["base_lin_vel_x"], label="vx")
    axes[1].plot(t, df["base_lin_vel_y"], label="vy")
    axes[1].plot(t, df["base_lin_vel_z"], label="vz")
    axes[1].set_ylabel("linear vel [m/s]")
    axes[1].set_title("Base Linear Velocity")
    axes[1].legend(ncol=3)
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(t, df["base_ang_vel_x"], label="wx")
    axes[2].plot(t, df["base_ang_vel_y"], label="wy")
    axes[2].plot(t, df["base_ang_vel_z"], label="wz")
    axes[2].set_ylabel("angular vel [rad/s]")
    axes[2].set_xlabel("time [s]")
    axes[2].set_title("Base Angular Velocity")
    axes[2].legend(ncol=3)
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_dir / "go2_probe_base.png", dpi=160)
    plt.close(fig)


def plot_joint_positions(df: pd.DataFrame, output_dir: Path) -> None:
    t = df["time_s"]
    joint_cols = _columns_with_prefix(df, "joint_pos/")

    groups = {
        "hip": [col for col in joint_cols if "hip" in col],
        "thigh": [col for col in joint_cols if "thigh" in col],
        "calf": [col for col in joint_cols if "calf" in col],
    }

    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    for axis, (group_name, cols) in zip(axes, groups.items()):
        for col in cols:
            axis.plot(t, df[col], label=col.removeprefix("joint_pos/"))
        axis.set_ylabel("rad")
        axis.set_title(f"Joint Position: {group_name}")
        axis.legend(ncol=4, fontsize=8)
        axis.grid(True, alpha=0.3)

    axes[-1].set_xlabel("time [s]")
    fig.tight_layout()
    fig.savefig(output_dir / "go2_probe_joint_positions.png", dpi=160)
    plt.close(fig)


def plot_contact(df: pd.DataFrame, output_dir: Path) -> None:
    t = df["time_s"]
    state_cols = _columns_with_prefix(df, "contact_state/")
    force_cols = _columns_with_prefix(df, "contact_force_norm/")

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    for idx, col in enumerate(state_cols):
        state = df[col].astype(float)
        foot_name = col.removeprefix("contact_state/")
        axes[0].fill_between(t, idx, idx + 0.8, where=state > 0.5, step="post", alpha=0.8, label=foot_name)
    axes[0].set_yticks([idx + 0.4 for idx in range(len(state_cols))])
    axes[0].set_yticklabels([col.removeprefix("contact_state/") for col in state_cols])
    axes[0].set_title("Foot Contact Sequence")
    axes[0].set_ylabel("foot")
    axes[0].grid(True, axis="x", alpha=0.3)

    for col in force_cols:
        axes[1].plot(t, df[col], label=col.removeprefix("contact_force_norm/"))
    axes[1].set_title("Foot Contact Force Norm")
    axes[1].set_ylabel("force [N]")
    axes[1].set_xlabel("time [s]")
    axes[1].legend(ncol=4, fontsize=8)
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_dir / "go2_probe_contact.png", dpi=160)
    plt.close(fig)


def write_summary(df: pd.DataFrame, metadata: dict, output_dir: Path) -> None:
    contact_cols = _columns_with_prefix(df, "contact_state/")
    force_cols = _columns_with_prefix(df, "contact_force_norm/")
    joint_pos_cols = _columns_with_prefix(df, "joint_pos/")
    joint_vel_cols = _columns_with_prefix(df, "joint_vel/")

    summary = {
        "task": metadata.get("task"),
        "action_mode": metadata.get("action_mode"),
        "samples": int(len(df)),
        "duration_s": float(df["time_s"].iloc[-1] - df["time_s"].iloc[0]) if len(df) > 1 else 0.0,
        "base_height": {
            "min": float(df["base_pos_z"].min()),
            "mean": float(df["base_pos_z"].mean()),
            "max": float(df["base_pos_z"].max()),
        },
        "joint_position_abs_max_rad": float(df[joint_pos_cols].abs().max().max()),
        "joint_velocity_abs_max_rad_s": float(df[joint_vel_cols].abs().max().max()),
        "contact_ratio": {col.removeprefix("contact_state/"): float(df[col].mean()) for col in contact_cols},
        "contact_force_max_n": {col.removeprefix("contact_force_norm/"): float(df[col].max()) for col in force_cols},
    }

    output_path = output_dir / "go2_probe_summary.json"
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Go2 probe CSV.")
    parser.add_argument("--csv", default="/home/lyj/walking_robot_ws/experiments/week01/go2_state_probe.csv")
    parser.add_argument(
        "--metadata", default="/home/lyj/walking_robot_ws/experiments/week01/go2_state_probe_metadata.json"
    )
    parser.add_argument("--output_dir", default="/home/lyj/walking_robot_ws/experiments/week01/plots")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    metadata_path = Path(args.metadata)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    plot_base(df, output_dir)
    plot_joint_positions(df, output_dir)
    plot_contact(df, output_dir)
    write_summary(df, metadata, output_dir)

    print(f"[INFO] Wrote plots and summary to: {output_dir}")


if __name__ == "__main__":
    main()
