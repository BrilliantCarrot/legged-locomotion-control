#!/usr/bin/env python3

"""Approximate Go2 velocity-task reward terms from a policy probe CSV."""

import argparse
import json
import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import pandas as pd


WEIGHTS = {
    "track_lin_vel_xy_exp": 1.5,
    "track_ang_vel_z_exp": 0.75,
    "lin_vel_z_l2": -2.0,
    "ang_vel_xy_l2": -0.05,
    "dof_torques_l2": -0.0002,
    "dof_acc_l2": -2.5e-7,
    "action_rate_l2": -0.01,
    "feet_air_time": 0.25,
    "flat_orientation_l2": -2.5,
    "dof_pos_limits": 0.0,
}

TRACKING_STD = math.sqrt(0.25)


def _columns_with_prefix(df: pd.DataFrame, prefix: str) -> list[str]:
    return [col for col in df.columns if col.startswith(prefix)]


def add_reward_columns(df: pd.DataFrame, dt: float) -> pd.DataFrame:
    result = df.copy()
    action_cols = _columns_with_prefix(result, "action/")
    joint_acc_cols = _columns_with_prefix(result, "joint_acc/")
    joint_vel_cols = _columns_with_prefix(result, "joint_vel/")
    torque_cols = _columns_with_prefix(result, "applied_torque/")

    lin_sq_error = result["tracking_error_lin_vel_xy"] ** 2
    yaw_sq_error = result["tracking_error_ang_vel_z"] ** 2

    result["reward_raw/track_lin_vel_xy_exp"] = (-lin_sq_error / TRACKING_STD**2).map(math.exp)
    result["reward_raw/track_ang_vel_z_exp"] = (-yaw_sq_error / TRACKING_STD**2).map(math.exp)
    result["reward_raw/lin_vel_z_l2"] = result["base_lin_vel_b_z"] ** 2
    result["reward_raw/ang_vel_xy_l2"] = result["base_ang_vel_b_x"] ** 2 + result["base_ang_vel_b_y"] ** 2
    if {"projected_gravity_b_x", "projected_gravity_b_y"}.issubset(result.columns):
        result["reward_raw/flat_orientation_l2"] = (
            result["projected_gravity_b_x"] ** 2 + result["projected_gravity_b_y"] ** 2
        )

    action_delta = result[action_cols].diff().fillna(0.0)
    result["reward_raw/action_rate_l2"] = (action_delta**2).sum(axis=1)
    if torque_cols:
        result["reward_raw/dof_torques_l2"] = (result[torque_cols] ** 2).sum(axis=1)

    if joint_acc_cols:
        dof_acc_column = "dof_acc_l2"
        result["reward_raw/dof_acc_l2"] = (result[joint_acc_cols] ** 2).sum(axis=1)
    else:
        dof_acc_column = "dof_acc_l2_approx"
        joint_acc = result[joint_vel_cols].diff().fillna(0.0) / dt
        result["reward_raw/dof_acc_l2_approx"] = (joint_acc**2).sum(axis=1)

    result["reward_weighted/track_lin_vel_xy_exp"] = (
        WEIGHTS["track_lin_vel_xy_exp"] * result["reward_raw/track_lin_vel_xy_exp"]
    )
    result["reward_weighted/track_ang_vel_z_exp"] = (
        WEIGHTS["track_ang_vel_z_exp"] * result["reward_raw/track_ang_vel_z_exp"]
    )
    result["reward_weighted/lin_vel_z_l2"] = WEIGHTS["lin_vel_z_l2"] * result["reward_raw/lin_vel_z_l2"]
    result["reward_weighted/ang_vel_xy_l2"] = WEIGHTS["ang_vel_xy_l2"] * result["reward_raw/ang_vel_xy_l2"]
    result["reward_weighted/action_rate_l2"] = WEIGHTS["action_rate_l2"] * result["reward_raw/action_rate_l2"]
    result[f"reward_weighted/{dof_acc_column}"] = WEIGHTS["dof_acc_l2"] * result[f"reward_raw/{dof_acc_column}"]
    if "reward_raw/dof_torques_l2" in result:
        result["reward_weighted/dof_torques_l2"] = WEIGHTS["dof_torques_l2"] * result["reward_raw/dof_torques_l2"]
    if "reward_raw/flat_orientation_l2" in result:
        result["reward_weighted/flat_orientation_l2"] = (
            WEIGHTS["flat_orientation_l2"] * result["reward_raw/flat_orientation_l2"]
        )

    weighted_cols = _columns_with_prefix(result, "reward_weighted/")
    result["reward_weighted/available_total_approx"] = result[weighted_cols].sum(axis=1)
    result.attrs["dof_acc_source"] = "logged_joint_acc" if joint_acc_cols else "finite_difference_joint_vel"
    result.attrs["has_direct_reward_terms"] = bool(_columns_with_prefix(result, "reward_direct/"))
    return result


def command_change_indices(df: pd.DataFrame, threshold: float) -> list[int]:
    command_cols = ["command_lin_vel_x", "command_lin_vel_y", "command_ang_vel_z"]
    delta = df[command_cols].diff().abs().max(axis=1).fillna(0.0)
    return [int(idx) for idx in delta[delta > threshold].index.tolist()]


def segment_metrics(df: pd.DataFrame, change_indices: list[int], transient_s: float) -> list[dict]:
    boundaries = [0, *change_indices, len(df)]
    segments = []
    dt = float(df["time_s"].diff().median())
    transient_steps = max(int(round(transient_s / dt)), 0)

    for segment_id, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        segment = df.iloc[start:end]
        if segment.empty:
            continue
        steady = df.iloc[min(start + transient_steps, end) : end]
        if steady.empty:
            steady = segment

        segments.append(
            {
                "segment": segment_id,
                "start_step": int(segment["step"].iloc[0]),
                "end_step": int(segment["step"].iloc[-1]),
                "start_time_s": float(segment["time_s"].iloc[0]),
                "end_time_s": float(segment["time_s"].iloc[-1]),
                "command_mean": {
                    "vx_m_s": float(segment["command_lin_vel_x"].mean()),
                    "vy_m_s": float(segment["command_lin_vel_y"].mean()),
                    "yaw_rate_rad_s": float(segment["command_ang_vel_z"].mean()),
                },
                "all_samples": {
                    "lin_vel_xy_error_mean_m_s": float(segment["tracking_error_lin_vel_xy"].mean()),
                    "lin_vel_xy_error_p95_m_s": float(segment["tracking_error_lin_vel_xy"].quantile(0.95)),
                    "yaw_rate_error_mean_rad_s": float(segment["tracking_error_ang_vel_z"].mean()),
                    "yaw_rate_error_p95_rad_s": float(segment["tracking_error_ang_vel_z"].quantile(0.95)),
                    "available_total_reward_mean": float(segment["reward_weighted/available_total_approx"].mean()),
                },
                "after_transient": {
                    "ignored_initial_seconds": float(transient_s),
                    "lin_vel_xy_error_mean_m_s": float(steady["tracking_error_lin_vel_xy"].mean()),
                    "lin_vel_xy_error_p95_m_s": float(steady["tracking_error_lin_vel_xy"].quantile(0.95)),
                    "yaw_rate_error_mean_rad_s": float(steady["tracking_error_ang_vel_z"].mean()),
                    "yaw_rate_error_p95_rad_s": float(steady["tracking_error_ang_vel_z"].quantile(0.95)),
                    "available_total_reward_mean": float(steady["reward_weighted/available_total_approx"].mean()),
                },
            }
        )
    return segments


def summarize(df: pd.DataFrame, change_indices: list[int], transient_s: float) -> dict:
    reward_cols = _columns_with_prefix(df, "reward_weighted/")
    reward_cols = [col for col in reward_cols if col != "reward_weighted/available_total_approx"]
    direct_reward_cols = _columns_with_prefix(df, "reward_direct/")

    unavailable_reward_terms = {
        "dof_pos_limits": "current weight is 0.0, so direct reward contribution is expected to be zero",
    }
    if "reward_weighted/dof_torques_l2" not in df:
        unavailable_reward_terms["dof_torques_l2"] = "applied_torque columns are not available in this CSV"
    if "reward_direct/feet_air_time" not in df:
        unavailable_reward_terms["feet_air_time"] = "direct reward column is not available in this CSV"
    if "reward_weighted/flat_orientation_l2" not in df:
        unavailable_reward_terms["flat_orientation_l2"] = "projected_gravity columns are not available in this CSV"

    summary = {
        "samples": int(len(df)),
        "duration_s": float(df["time_s"].iloc[-1] - df["time_s"].iloc[0]) if len(df) > 1 else 0.0,
        "tracking_std": TRACKING_STD,
        "weights": WEIGHTS,
        "dof_acc_source": df.attrs.get("dof_acc_source", "unknown"),
        "has_direct_reward_terms": df.attrs.get("has_direct_reward_terms", False),
        "command_change_indices": change_indices,
        "command_change_times_s": [float(df["time_s"].iloc[idx]) for idx in change_indices],
        "overall": {
            "lin_vel_xy_error_mean_m_s": float(df["tracking_error_lin_vel_xy"].mean()),
            "lin_vel_xy_error_p95_m_s": float(df["tracking_error_lin_vel_xy"].quantile(0.95)),
            "yaw_rate_error_mean_rad_s": float(df["tracking_error_ang_vel_z"].mean()),
            "yaw_rate_error_p95_rad_s": float(df["tracking_error_ang_vel_z"].quantile(0.95)),
            "available_total_reward_mean": float(df["reward_weighted/available_total_approx"].mean()),
            "available_total_reward_p05": float(df["reward_weighted/available_total_approx"].quantile(0.05)),
        },
        "weighted_reward_means": {
            col.removeprefix("reward_weighted/"): float(df[col].mean()) for col in reward_cols
        },
        "direct_reward_means": {
            col.removeprefix("reward_direct/"): float(df[col].mean()) for col in direct_reward_cols
        },
        "segments": segment_metrics(df, change_indices, transient_s),
        "unavailable_reward_terms": unavailable_reward_terms,
    }
    return summary


def plot_reward_terms(df: pd.DataFrame, output_dir: Path) -> None:
    t = df["time_s"]
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)

    axes[0].plot(t, df["reward_weighted/track_lin_vel_xy_exp"], label="track xy")
    axes[0].plot(t, df["reward_weighted/track_ang_vel_z_exp"], label="track yaw")
    axes[0].set_title("Weighted Tracking Rewards")
    axes[0].set_ylabel("reward")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t, df["reward_weighted/lin_vel_z_l2"], label="vertical velocity")
    axes[1].plot(t, df["reward_weighted/ang_vel_xy_l2"], label="roll/pitch angular velocity")
    axes[1].plot(t, df["reward_weighted/action_rate_l2"], label="action rate")
    if "reward_weighted/dof_torques_l2" in df:
        axes[1].plot(t, df["reward_weighted/dof_torques_l2"], label="joint torque")
    if "reward_weighted/flat_orientation_l2" in df:
        axes[1].plot(t, df["reward_weighted/flat_orientation_l2"], label="flat orientation")
    dof_acc_cols = [
        col for col in ["reward_weighted/dof_acc_l2", "reward_weighted/dof_acc_l2_approx"] if col in df.columns
    ]
    if dof_acc_cols:
        label = "joint acceleration" if dof_acc_cols[0].endswith("dof_acc_l2") else "joint acceleration approx"
        axes[1].plot(t, df[dof_acc_cols[0]], label=label)
    axes[1].set_title("Weighted Penalty Terms Available From CSV")
    axes[1].set_ylabel("reward")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(t, df["reward_weighted/available_total_approx"], color="black")
    axes[2].set_title("Approximate Available Weighted Reward Sum")
    axes[2].set_ylabel("reward")
    axes[2].set_xlabel("time [s]")
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_dir / "go2_reward_terms_approx.png", dpi=160)
    plt.close(fig)


def plot_command_segments(df: pd.DataFrame, change_indices: list[int], output_dir: Path) -> None:
    t = df["time_s"]
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)

    axes[0].plot(t, df["tracking_error_lin_vel_xy"], label="XY velocity error")
    axes[0].plot(t, df["tracking_error_ang_vel_z"], label="yaw-rate error")
    axes[0].set_title("Tracking Error Around Command Segments")
    axes[0].set_ylabel("error")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t, df["command_lin_vel_x"], label="cmd vx")
    axes[1].plot(t, df["command_lin_vel_y"], label="cmd vy")
    axes[1].plot(t, df["command_ang_vel_z"], label="cmd yaw")
    axes[1].set_title("Velocity Commands")
    axes[1].set_ylabel("command")
    axes[1].set_xlabel("time [s]")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    for axis in axes:
        for idx in change_indices:
            axis.axvline(float(df["time_s"].iloc[idx]), color="tab:red", linestyle="--", alpha=0.7)

    fig.tight_layout()
    fig.savefig(output_dir / "go2_command_segment_tracking.png", dpi=160)
    plt.close(fig)


def write_text_report(summary: dict, output_dir: Path) -> None:
    overall = summary["overall"]
    lines = [
        "Go2 reward/tracking analysis",
        "",
        f"Samples: {summary['samples']}",
        f"Duration: {summary['duration_s']:.2f} s",
        f"Command changes: {summary['command_change_times_s']}",
        "",
        "Overall tracking:",
        f"- Mean XY velocity error: {overall['lin_vel_xy_error_mean_m_s']:.4f} m/s",
        f"- P95 XY velocity error: {overall['lin_vel_xy_error_p95_m_s']:.4f} m/s",
        f"- Mean yaw-rate error: {overall['yaw_rate_error_mean_rad_s']:.4f} rad/s",
        f"- P95 yaw-rate error: {overall['yaw_rate_error_p95_rad_s']:.4f} rad/s",
        f"- Mean available approximate reward: {overall['available_total_reward_mean']:.4f}",
        "",
        "Weighted reward means from logged signals:",
    ]
    for name, value in summary["weighted_reward_means"].items():
        lines.append(f"- {name}: {value:.4f}")

    if summary["direct_reward_means"]:
        lines += [
            "",
            "Direct Isaac Lab reward means:",
        ]
        for name, value in summary["direct_reward_means"].items():
            lines.append(f"- {name}: {value:.4f}")

    lines += [
        "",
        "Unavailable reward terms:",
    ]
    for name, reason in summary["unavailable_reward_terms"].items():
        lines.append(f"- {name}: {reason}")

    lines += [
        "",
        "Segment metrics:",
    ]
    for segment in summary["segments"]:
        lines.append(
            "- segment {segment}: {start_time_s:.2f}s to {end_time_s:.2f}s, "
            "mean XY error {xy:.4f} m/s, mean yaw error {yaw:.4f} rad/s".format(
                segment=segment["segment"],
                start_time_s=segment["start_time_s"],
                end_time_s=segment["end_time_s"],
                xy=segment["all_samples"]["lin_vel_xy_error_mean_m_s"],
                yaw=segment["all_samples"]["yaw_rate_error_mean_rad_s"],
            )
        )

    (output_dir / "go2_reward_tracking_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Approximate Go2 reward terms from policy probe CSV.")
    parser.add_argument("--csv", default="/home/lyj/walking_robot_ws/experiments/week01/go2_policy_probe.csv")
    parser.add_argument("--output_dir", default="/home/lyj/walking_robot_ws/experiments/week02")
    parser.add_argument("--command_change_threshold", type=float, default=0.05)
    parser.add_argument("--transient_s", type=float, default=1.0)
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    dt = float(df["time_s"].diff().median())
    reward_df = add_reward_columns(df, dt)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    change_indices = command_change_indices(reward_df, args.command_change_threshold)
    summary = summarize(reward_df, change_indices, args.transient_s)

    reward_df.to_csv(output_dir / "go2_reward_tracking_timeseries.csv", index=False)
    (output_dir / "go2_reward_tracking_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_text_report(summary, output_dir)
    plot_reward_terms(reward_df, output_dir)
    plot_command_segments(reward_df, change_indices, output_dir)

    print(f"[INFO] Wrote reward/tracking analysis to: {output_dir}")


if __name__ == "__main__":
    main()
