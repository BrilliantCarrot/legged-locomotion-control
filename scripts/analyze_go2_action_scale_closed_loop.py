#!/usr/bin/env python3

"""Compare closed-loop Go2 policy probes run with different action scales."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import pandas as pd

from analyze_go2_actuator_pd import compute_pd_metrics


def _columns_with_prefix(df: pd.DataFrame, prefix: str) -> list[str]:
    return [col for col in df.columns if col.startswith(prefix)]


def _read_probe_dirs(root: Path) -> list[Path]:
    return sorted(path for path in root.glob("action_scale_*") if (path / "go2_policy_probe.csv").exists())


def _reward_means(df: pd.DataFrame) -> dict[str, float]:
    return {col.removeprefix("reward_direct/"): float(df[col].mean()) for col in _columns_with_prefix(df, "reward_direct/")}


def compute_summary(probe_dir: Path, effort_limit: float) -> dict:
    csv_path = probe_dir / "go2_policy_probe.csv"
    metadata_path = probe_dir / "go2_policy_probe_metadata.json"
    df = pd.read_csv(csv_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    action_scale = float(metadata.get("action_scale", "nan"))

    action_cols = _columns_with_prefix(df, "action/")
    action_delta = df[action_cols].diff().abs().dropna()
    torque_cols = _columns_with_prefix(df, "applied_torque/")
    reward_means = _reward_means(df)
    pd_metrics, _ = compute_pd_metrics(
        df=df,
        metadata=metadata,
        action_scale=action_scale,
        stiffness=25.0,
        damping=0.5,
        effort_limit=effort_limit,
        saturation_effort=effort_limit,
        velocity_limit=30.0,
        saturation_tolerance=1e-5,
    )

    return {
        "probe_dir": str(probe_dir),
        "action_scale": action_scale,
        "samples": int(len(df)),
        "duration_s": float(df["time_s"].iloc[-1] - df["time_s"].iloc[0]) if len(df) > 1 else 0.0,
        "mean_xy_error_m_s": float(df["tracking_error_lin_vel_xy"].mean()),
        "p95_xy_error_m_s": float(df["tracking_error_lin_vel_xy"].quantile(0.95)),
        "mean_yaw_error_rad_s": float(df["tracking_error_ang_vel_z"].mean()),
        "p95_yaw_error_rad_s": float(df["tracking_error_ang_vel_z"].quantile(0.95)),
        "mean_abs_action": float(df[action_cols].abs().mean().mean()) if action_cols else 0.0,
        "p95_abs_action": float(df[action_cols].abs().stack().quantile(0.95)) if action_cols else 0.0,
        "mean_abs_action_delta": float(action_delta.mean().mean()) if not action_delta.empty else 0.0,
        "p95_abs_action_delta": float(action_delta.stack().quantile(0.95)) if not action_delta.empty else 0.0,
        "mean_abs_applied_torque_nm": float(df[torque_cols].abs().mean().mean()) if torque_cols else 0.0,
        "max_abs_applied_torque_nm": float(df[torque_cols].abs().max().max()) if torque_cols else 0.0,
        "max_applied_torque_usage": float(df[torque_cols].abs().max().max() / effort_limit) if torque_cols else 0.0,
        "pd_estimated_saturation_ratio": pd_metrics["global_saturation_ratio"],
        "pd_estimated_max_effort_usage": pd_metrics["global_effort_limit_usage_max"],
        "reward_track_lin_vel_xy_exp": reward_means.get("track_lin_vel_xy_exp"),
        "reward_track_ang_vel_z_exp": reward_means.get("track_ang_vel_z_exp"),
        "reward_dof_torques_l2": reward_means.get("dof_torques_l2"),
        "reward_action_rate_l2": reward_means.get("action_rate_l2"),
        "reward_dof_acc_l2": reward_means.get("dof_acc_l2"),
    }


def plot_summary(summary: pd.DataFrame, output_dir: Path) -> None:
    summary = summary.sort_values("action_scale")
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)

    axes[0].plot(summary["action_scale"], summary["mean_xy_error_m_s"], marker="o", label="mean XY error")
    axes[0].plot(summary["action_scale"], summary["mean_yaw_error_rad_s"], marker="s", label="mean yaw error")
    axes[0].set_ylabel("tracking error")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(summary["action_scale"], summary["mean_abs_action_delta"], marker="o", label="mean abs action delta")
    axes[1].plot(summary["action_scale"], summary["p95_abs_action_delta"], marker="s", label="p95 abs action delta")
    axes[1].set_ylabel("action delta")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(summary["action_scale"], summary["max_applied_torque_usage"], marker="o", label="logged torque usage")
    axes[2].plot(summary["action_scale"], summary["pd_estimated_saturation_ratio"], marker="s", label="PD saturation ratio")
    axes[2].axhline(1.0, color="black", linestyle="--", linewidth=1.0)
    axes[2].set_xlabel("action scale")
    axes[2].set_ylabel("torque / saturation")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    fig.suptitle("Closed-loop Go2 Action Scale Comparison")
    fig.tight_layout()
    fig.savefig(output_dir / "go2_action_scale_closed_loop_comparison.png", dpi=160)
    plt.close(fig)


def write_report(summary: pd.DataFrame, output_dir: Path) -> None:
    lines = [
        "Go2 closed-loop action scale comparison",
        "",
        f"Runs: {len(summary)}",
        "",
        "Per-run summary:",
    ]
    for _, row in summary.sort_values("action_scale").iterrows():
        lines.append(
            "- scale {scale:.3f}: mean XY error {xy:.4f} m/s, mean yaw error {yaw:.4f} rad/s, "
            "mean action delta {delta:.4f}, max torque usage {torque:.4f}, PD saturation {sat:.4f}".format(
                scale=row["action_scale"],
                xy=row["mean_xy_error_m_s"],
                yaw=row["mean_yaw_error_rad_s"],
                delta=row["mean_abs_action_delta"],
                torque=row["max_applied_torque_usage"],
                sat=row["pd_estimated_saturation_ratio"],
            )
        )
    lines.extend(
        [
            "",
            "Interpretation:",
            "- Lower tracking error is better.",
            "- Lower action delta generally means smoother policy output.",
            "- Torque usage near 1.0 means the actuator is near its effort limit.",
            "- PD saturation above 0 means the estimated PD torque exceeded the DC motor limit on some samples.",
        ]
    )
    (output_dir / "go2_action_scale_closed_loop_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare Go2 closed-loop probes with different action scales.")
    parser.add_argument("--root", default="/home/lyj/walking_robot_ws/experiments/week03/closed_loop")
    parser.add_argument("--output_dir", default="/home/lyj/walking_robot_ws/experiments/week03/closed_loop")
    parser.add_argument("--effort_limit", type=float, default=23.5)
    args = parser.parse_args()

    root = Path(args.root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    probe_dirs = _read_probe_dirs(root)
    if not probe_dirs:
        raise FileNotFoundError(f"No action_scale_* probe outputs found under: {root}")

    rows = [compute_summary(probe_dir, args.effort_limit) for probe_dir in probe_dirs]
    summary = pd.DataFrame(rows).sort_values("action_scale")
    summary.to_csv(output_dir / "go2_action_scale_closed_loop_summary.csv", index=False)
    (output_dir / "go2_action_scale_closed_loop_summary.json").write_text(
        summary.to_json(orient="records", indent=2), encoding="utf-8"
    )
    plot_summary(summary, output_dir)
    write_report(summary, output_dir)

    print(f"[INFO] Wrote closed-loop action scale comparison to: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
