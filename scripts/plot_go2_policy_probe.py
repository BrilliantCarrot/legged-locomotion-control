#!/usr/bin/env python3

"""Plot velocity tracking, actions, and contacts from the Go2 policy probe."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import pandas as pd


def _columns_with_prefix(df: pd.DataFrame, prefix: str) -> list[str]:
    return [col for col in df.columns if col.startswith(prefix)]


def plot_tracking(df: pd.DataFrame, output_dir: Path) -> None:
    t = df["time_s"]
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)

    axes[0].plot(t, df["command_lin_vel_x"], label="cmd vx", color="black", linewidth=1.6)
    axes[0].plot(t, df["base_lin_vel_b_x"], label="measured vx", color="tab:blue")
    axes[0].set_ylabel("m/s")
    axes[0].set_title("Forward Velocity Tracking")
    axes[0].legend(ncol=2)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t, df["command_lin_vel_y"], label="cmd vy", color="black", linewidth=1.6)
    axes[1].plot(t, df["base_lin_vel_b_y"], label="measured vy", color="tab:orange")
    axes[1].set_ylabel("m/s")
    axes[1].set_title("Lateral Velocity Tracking")
    axes[1].legend(ncol=2)
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(t, df["command_ang_vel_z"], label="cmd yaw rate", color="black", linewidth=1.6)
    axes[2].plot(t, df["base_ang_vel_b_z"], label="measured yaw rate", color="tab:green")
    axes[2].set_ylabel("rad/s")
    axes[2].set_xlabel("time [s]")
    axes[2].set_title("Yaw Rate Tracking")
    axes[2].legend(ncol=2)
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_dir / "go2_policy_tracking.png", dpi=160)
    plt.close(fig)


def plot_error(df: pd.DataFrame, output_dir: Path) -> None:
    t = df["time_s"]
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)

    axes[0].plot(t, df["tracking_error_lin_vel_xy"], color="tab:red")
    axes[0].set_ylabel("m/s")
    axes[0].set_title("XY Velocity Tracking Error")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t, df["tracking_error_ang_vel_z"], color="tab:purple")
    axes[1].set_ylabel("rad/s")
    axes[1].set_xlabel("time [s]")
    axes[1].set_title("Yaw Rate Tracking Error")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_dir / "go2_policy_tracking_error.png", dpi=160)
    plt.close(fig)


def plot_actions(df: pd.DataFrame, output_dir: Path) -> None:
    t = df["time_s"]
    action_cols = _columns_with_prefix(df, "action/")
    groups = {
        "hip": [col for col in action_cols if "hip" in col],
        "thigh": [col for col in action_cols if "thigh" in col],
        "calf": [col for col in action_cols if "calf" in col],
    }

    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    for axis, (group_name, cols) in zip(axes, groups.items()):
        for col in cols:
            axis.plot(t, df[col], label=col.removeprefix("action/"))
        axis.set_ylabel("policy action")
        axis.set_title(f"Policy Action: {group_name}")
        axis.legend(ncol=4, fontsize=8)
        axis.grid(True, alpha=0.3)

    axes[-1].set_xlabel("time [s]")
    fig.tight_layout()
    fig.savefig(output_dir / "go2_policy_actions.png", dpi=160)
    plt.close(fig)


def plot_contact(df: pd.DataFrame, output_dir: Path) -> None:
    t = df["time_s"]
    state_cols = _columns_with_prefix(df, "contact_state/")
    force_cols = _columns_with_prefix(df, "contact_force_norm/")

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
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
    fig.savefig(output_dir / "go2_policy_contact.png", dpi=160)
    plt.close(fig)


def write_summary(df: pd.DataFrame, metadata: dict, output_dir: Path) -> None:
    contact_cols = _columns_with_prefix(df, "contact_state/")
    force_cols = _columns_with_prefix(df, "contact_force_norm/")
    action_cols = _columns_with_prefix(df, "action/")

    summary = {
        "task": metadata.get("task"),
        "checkpoint": metadata.get("checkpoint"),
        "samples": int(len(df)),
        "duration_s": float(df["time_s"].iloc[-1] - df["time_s"].iloc[0]) if len(df) > 1 else 0.0,
        "command_abs_max": {
            "lin_vel_x_m_s": float(df["command_lin_vel_x"].abs().max()),
            "lin_vel_y_m_s": float(df["command_lin_vel_y"].abs().max()),
            "ang_vel_z_rad_s": float(df["command_ang_vel_z"].abs().max()),
        },
        "tracking_error": {
            "lin_vel_xy_mean_m_s": float(df["tracking_error_lin_vel_xy"].mean()),
            "lin_vel_xy_p95_m_s": float(df["tracking_error_lin_vel_xy"].quantile(0.95)),
            "ang_vel_z_mean_rad_s": float(df["tracking_error_ang_vel_z"].mean()),
            "ang_vel_z_p95_rad_s": float(df["tracking_error_ang_vel_z"].quantile(0.95)),
        },
        "base_height": {
            "min_m": float(df["base_pos_z"].min()),
            "mean_m": float(df["base_pos_z"].mean()),
            "max_m": float(df["base_pos_z"].max()),
        },
        "action_abs_max": float(df[action_cols].abs().max().max()),
        "contact_ratio": {col.removeprefix("contact_state/"): float(df[col].mean()) for col in contact_cols},
        "contact_force_max_n": {col.removeprefix("contact_force_norm/"): float(df[col].max()) for col in force_cols},
    }
    (output_dir / "go2_policy_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Go2 pretrained policy probe CSV.")
    parser.add_argument("--csv", default="/home/lyj/walking_robot_ws/experiments/week01/go2_policy_probe.csv")
    parser.add_argument(
        "--metadata", default="/home/lyj/walking_robot_ws/experiments/week01/go2_policy_probe_metadata.json"
    )
    parser.add_argument("--output_dir", default="/home/lyj/walking_robot_ws/experiments/week01/plots")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.csv)
    metadata = json.loads(Path(args.metadata).read_text(encoding="utf-8"))

    plot_tracking(df, output_dir)
    plot_error(df, output_dir)
    plot_actions(df, output_dir)
    plot_contact(df, output_dir)
    write_summary(df, metadata, output_dir)
    print(f"[INFO] Wrote policy plots and summary to: {output_dir}")


if __name__ == "__main__":
    main()
