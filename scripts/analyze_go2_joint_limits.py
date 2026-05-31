#!/usr/bin/env python3

"""Analyze how close Go2 joint positions get to soft joint limits."""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import pandas as pd


def _columns_with_prefix(df: pd.DataFrame, prefix: str) -> list[str]:
    return [col for col in df.columns if col.startswith(prefix)]


def _load_limits(metadata: dict) -> tuple[list[str], list[list[float]]]:
    joint_names = metadata.get("joint_names", [])
    limits = metadata.get("soft_joint_pos_limits")
    if not joint_names or limits is None:
        raise ValueError(
            "metadata does not contain joint_names and soft_joint_pos_limits. "
            "Re-run ./scripts/isaaclab_go2_policy_probe.sh with the updated probe first."
        )
    if len(joint_names) != len(limits):
        raise ValueError("joint_names and soft_joint_pos_limits have different lengths.")
    return joint_names, limits


def compute_limit_metrics(df: pd.DataFrame, metadata: dict, warning_margin_rad: float) -> dict:
    joint_names, limits = _load_limits(metadata)
    joint_cols = [f"joint_pos/{name}" for name in joint_names]
    missing_cols = [col for col in joint_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"CSV is missing joint position columns: {missing_cols}")

    joints = []
    global_min_margin = float("inf")
    global_closest_joint = None

    for name, limits_pair, col in zip(joint_names, limits, joint_cols):
        lower = float(limits_pair[0])
        upper = float(limits_pair[1])
        pos = df[col]
        lower_margin = pos - lower
        upper_margin = upper - pos
        min_margin_series = pd.concat([lower_margin, upper_margin], axis=1).min(axis=1)
        min_margin = float(min_margin_series.min())
        violation_count = int(((pos < lower) | (pos > upper)).sum())
        near_limit_count = int((min_margin_series < warning_margin_rad).sum())
        range_width = upper - lower
        used_range = float(pos.max() - pos.min())
        range_usage = used_range / range_width if range_width > 0.0 else 0.0

        if min_margin < global_min_margin:
            global_min_margin = min_margin
            global_closest_joint = name

        joints.append(
            {
                "joint": name,
                "soft_lower_rad": lower,
                "soft_upper_rad": upper,
                "observed_min_rad": float(pos.min()),
                "observed_mean_rad": float(pos.mean()),
                "observed_max_rad": float(pos.max()),
                "observed_range_rad": used_range,
                "soft_range_usage": float(range_usage),
                "min_margin_to_soft_limit_rad": min_margin,
                "near_limit_count": near_limit_count,
                "near_limit_ratio": float(near_limit_count / len(df)),
                "violation_count": violation_count,
                "violation_ratio": float(violation_count / len(df)),
            }
        )

    return {
        "samples": int(len(df)),
        "warning_margin_rad": float(warning_margin_rad),
        "closest_joint": global_closest_joint,
        "global_min_margin_to_soft_limit_rad": float(global_min_margin),
        "any_soft_limit_violation": any(joint["violation_count"] > 0 for joint in joints),
        "max_near_limit_ratio": max(joint["near_limit_ratio"] for joint in joints),
        "joints": joints,
    }


def plot_joint_limit_ranges(df: pd.DataFrame, metadata: dict, output_dir: Path) -> None:
    joint_names, limits = _load_limits(metadata)
    joint_cols = [f"joint_pos/{name}" for name in joint_names]

    observed_min = [float(df[col].min()) for col in joint_cols]
    observed_max = [float(df[col].max()) for col in joint_cols]
    lower = [float(pair[0]) for pair in limits]
    upper = [float(pair[1]) for pair in limits]
    y_pos = list(range(len(joint_names)))

    fig, axis = plt.subplots(1, 1, figsize=(11, 7))
    for idx, name in enumerate(joint_names):
        axis.plot([lower[idx], upper[idx]], [idx, idx], color="lightgray", linewidth=5, solid_capstyle="round")
        axis.plot(
            [observed_min[idx], observed_max[idx]],
            [idx, idx],
            color="tab:blue",
            linewidth=3,
            solid_capstyle="round",
        )
        axis.scatter([observed_min[idx], observed_max[idx]], [idx, idx], color="tab:blue", s=18)
    axis.set_yticks(y_pos)
    axis.set_yticklabels(joint_names)
    axis.set_xlabel("joint position [rad]")
    axis.set_title("Observed Joint Position Range vs Soft Joint Limits")
    axis.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "go2_joint_limit_ranges.png", dpi=160)
    plt.close(fig)


def write_text_report(metrics: dict, output_dir: Path) -> None:
    lines = [
        "Go2 joint limit analysis",
        "",
        f"Samples: {metrics['samples']}",
        f"Warning margin: {metrics['warning_margin_rad']:.3f} rad",
        f"Closest joint: {metrics['closest_joint']}",
        f"Global min margin to soft limit: {metrics['global_min_margin_to_soft_limit_rad']:.4f} rad",
        f"Any soft limit violation: {metrics['any_soft_limit_violation']}",
        f"Max near-limit ratio: {metrics['max_near_limit_ratio']:.4f}",
        "",
        "Per-joint summary:",
    ]
    for joint in metrics["joints"]:
        lines.append(
            "- {joint}: observed [{mn:.3f}, {mx:.3f}] rad, soft [{lo:.3f}, {hi:.3f}] rad, "
            "min margin {margin:.3f} rad, violation ratio {vr:.4f}".format(
                joint=joint["joint"],
                mn=joint["observed_min_rad"],
                mx=joint["observed_max_rad"],
                lo=joint["soft_lower_rad"],
                hi=joint["soft_upper_rad"],
                margin=joint["min_margin_to_soft_limit_rad"],
                vr=joint["violation_ratio"],
            )
        )
    (output_dir / "go2_joint_limit_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Go2 joint position limits from policy probe data.")
    parser.add_argument("--csv", default="/home/lyj/walking_robot_ws/experiments/week01/go2_policy_probe.csv")
    parser.add_argument(
        "--metadata", default="/home/lyj/walking_robot_ws/experiments/week01/go2_policy_probe_metadata.json"
    )
    parser.add_argument("--output_dir", default="/home/lyj/walking_robot_ws/experiments/week02")
    parser.add_argument("--warning_margin_rad", type=float, default=0.10)
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    metadata = json.loads(Path(args.metadata).read_text(encoding="utf-8"))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        metrics = compute_limit_metrics(df, metadata, args.warning_margin_rad)
    except ValueError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2
    (output_dir / "go2_joint_limit_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    plot_joint_limit_ranges(df, metadata, output_dir)
    write_text_report(metrics, output_dir)

    print(f"[INFO] Wrote joint limit analysis to: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
