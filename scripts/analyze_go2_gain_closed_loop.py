#!/usr/bin/env python3

"""Compare closed-loop Go2 policy probes run with different actuator gains."""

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
    return sorted(path for path in root.glob("kp_*_kd_*_scale_*") if (path / "go2_policy_probe.csv").exists())


def _reward_means(df: pd.DataFrame) -> dict[str, float]:
    return {col.removeprefix("reward_direct/"): float(df[col].mean()) for col in _columns_with_prefix(df, "reward_direct/")}


def compute_summary(probe_dir: Path, effort_limit: float, velocity_limit: float) -> dict:
    csv_path = probe_dir / "go2_policy_probe.csv"
    metadata_path = probe_dir / "go2_policy_probe_metadata.json"
    df = pd.read_csv(csv_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    action_scale = float(metadata.get("action_scale", 0.25))
    stiffness = float(metadata.get("actuator_stiffness", 25.0))
    damping = float(metadata.get("actuator_damping", 0.5))

    action_cols = _columns_with_prefix(df, "action/")
    action_delta = df[action_cols].diff().abs().dropna()
    torque_cols = _columns_with_prefix(df, "applied_torque/")
    reward_means = _reward_means(df)
    pd_metrics, _ = compute_pd_metrics(
        df=df,
        metadata=metadata,
        action_scale=action_scale,
        stiffness=stiffness,
        damping=damping,
        effort_limit=effort_limit,
        saturation_effort=effort_limit,
        velocity_limit=velocity_limit,
        saturation_tolerance=1e-5,
    )

    return {
        "probe_dir": str(probe_dir),
        "action_scale": action_scale,
        "actuator_stiffness": stiffness,
        "actuator_damping": damping,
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
    summary = summary.sort_values(["actuator_damping", "actuator_stiffness"])
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)

    for damping, group in summary.groupby("actuator_damping"):
        group = group.sort_values("actuator_stiffness")
        label = f"Kd={damping:g}"
        axes[0].plot(group["actuator_stiffness"], group["mean_xy_error_m_s"], marker="o", label=label)
        axes[0].plot(
            group["actuator_stiffness"],
            group["mean_yaw_error_rad_s"],
            marker="s",
            linestyle="--",
            label=f"{label} yaw",
        )
        axes[1].plot(group["actuator_stiffness"], group["mean_abs_action_delta"], marker="o", label=label)
        axes[2].plot(group["actuator_stiffness"], group["max_applied_torque_usage"], marker="o", label=label)
        axes[2].plot(
            group["actuator_stiffness"],
            group["pd_estimated_saturation_ratio"],
            marker="s",
            linestyle="--",
            label=f"{label} saturation",
        )

    axes[0].set_ylabel("tracking error")
    axes[0].set_title("Kp/Kd Closed-loop Tracking")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].set_ylabel("mean action delta")
    axes[1].set_title("Policy Output Smoothness")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    axes[2].axhline(1.0, color="black", linestyle="--", linewidth=1.0)
    axes[2].set_xlabel("Kp / stiffness [Nm/rad]")
    axes[2].set_ylabel("torque / saturation")
    axes[2].set_title("Actuator Load")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_dir / "go2_gain_closed_loop_comparison.png", dpi=160)
    plt.close(fig)


def write_report(summary: pd.DataFrame, output_dir: Path) -> None:
    lines = [
        "Go2 closed-loop actuator gain comparison",
        "",
        f"Runs: {len(summary)}",
        "",
        "Per-run summary:",
    ]
    for _, row in summary.sort_values(["actuator_damping", "actuator_stiffness"]).iterrows():
        lines.append(
            "- Kp {kp:.1f}, Kd {kd:.2f}, scale {scale:.2f}: mean XY error {xy:.4f} m/s, "
            "mean yaw error {yaw:.4f} rad/s, action delta {delta:.4f}, max torque usage {torque:.4f}, "
            "PD saturation {sat:.4f}".format(
                kp=row["actuator_stiffness"],
                kd=row["actuator_damping"],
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
            "- Kp controls how strongly position error becomes torque.",
            "- Kd controls damping against joint velocity.",
            "- The pretrained policy was trained around Kp=25.0, Kd=0.5, action_scale=0.25.",
            "- Large gain changes are robustness tests, not guaranteed performance improvements.",
        ]
    )
    (output_dir / "go2_gain_closed_loop_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare Go2 closed-loop probes with different actuator gains.")
    parser.add_argument("--root", default="/home/lyj/walking_robot_ws/experiments/week03/closed_loop_gains")
    parser.add_argument("--output_dir", default="/home/lyj/walking_robot_ws/experiments/week03/closed_loop_gains")
    parser.add_argument("--effort_limit", type=float, default=23.5)
    parser.add_argument("--velocity_limit", type=float, default=30.0)
    args = parser.parse_args()

    root = Path(args.root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    probe_dirs = _read_probe_dirs(root)
    if not probe_dirs:
        raise FileNotFoundError(f"No kp_*_kd_*_scale_* probe outputs found under: {root}")

    rows = [compute_summary(probe_dir, args.effort_limit, args.velocity_limit) for probe_dir in probe_dirs]
    summary = pd.DataFrame(rows).sort_values(["actuator_damping", "actuator_stiffness"])
    summary.to_csv(output_dir / "go2_gain_closed_loop_summary.csv", index=False)
    (output_dir / "go2_gain_closed_loop_summary.json").write_text(
        summary.to_json(orient="records", indent=2), encoding="utf-8"
    )
    plot_summary(summary, output_dir)
    write_report(summary, output_dir)

    print(f"[INFO] Wrote closed-loop gain comparison to: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
