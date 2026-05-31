#!/usr/bin/env python3

"""Plot Go2 policy action, joint target, joint position, and torque together."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import pandas as pd


def plot_joint(df: pd.DataFrame, metadata: dict, joint: str, output_dir: Path) -> dict:
    joint_names = metadata["joint_names"]
    default_joint_pos = metadata["default_joint_pos"]
    action_scale = float(metadata.get("action_scale", 0.25))
    default_pos = float(default_joint_pos[joint_names.index(joint)])
    target = default_pos + action_scale * df[f"action/{joint}"]
    position = df[f"joint_pos/{joint}"]
    torque = df[f"applied_torque/{joint}"]
    error = target - position

    fig, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
    axes[0].plot(df["time_s"], df[f"action/{joint}"], color="tab:purple")
    axes[0].set_ylabel("policy action")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(df["time_s"], target, label="target", linestyle="--")
    axes[1].plot(df["time_s"], position, label="actual")
    axes[1].set_ylabel("joint pos [rad]")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(df["time_s"], error, color="tab:red")
    axes[2].set_ylabel("target - actual [rad]")
    axes[2].grid(True, alpha=0.3)

    axes[3].plot(df["time_s"], torque, color="tab:orange")
    axes[3].set_ylabel("torque [Nm]")
    axes[3].set_xlabel("time [s]")
    axes[3].grid(True, alpha=0.3)

    fig.suptitle(f"Action -> Joint Target -> Applied Torque: {joint}")
    fig.tight_layout()
    fig.savefig(output_dir / f"go2_action_target_torque_{joint}.png", dpi=160)
    plt.close(fig)

    return {
        "joint": joint,
        "target_min_rad": float(target.min()),
        "target_max_rad": float(target.max()),
        "position_error_rms_rad": float((error.pow(2).mean()) ** 0.5),
        "max_abs_position_error_rad": float(error.abs().max()),
        "mean_abs_torque_nm": float(torque.abs().mean()),
        "max_abs_torque_nm": float(torque.abs().max()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot Go2 action/target/position/torque relationship.")
    parser.add_argument("--csv", default="/home/lyj/walking_robot_ws/experiments/week01/go2_policy_probe.csv")
    parser.add_argument(
        "--metadata", default="/home/lyj/walking_robot_ws/experiments/week01/go2_policy_probe_metadata.json"
    )
    parser.add_argument("--output_dir", default="/home/lyj/walking_robot_ws/experiments/week03/action_target_torque")
    parser.add_argument("--joints", nargs="+", default=["FL_hip_joint", "FL_thigh_joint", "FL_calf_joint"])
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    metadata = json.loads(Path(args.metadata).read_text(encoding="utf-8"))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics = [plot_joint(df, metadata, joint, output_dir) for joint in args.joints]
    (output_dir / "go2_action_target_torque_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    lines = ["Go2 action-target-torque plots", ""]
    for item in metrics:
        lines.append(
            "- {joint}: target range [{lo:.3f}, {hi:.3f}] rad, RMS error {err:.4f} rad, "
            "max |torque| {torque:.3f} Nm".format(
                joint=item["joint"],
                lo=item["target_min_rad"],
                hi=item["target_max_rad"],
                err=item["position_error_rms_rad"],
                torque=item["max_abs_torque_nm"],
            )
        )
    (output_dir / "go2_action_target_torque_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[INFO] Wrote action-target-torque plots to: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
