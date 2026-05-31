#!/usr/bin/env python3

"""Offline sensitivity analysis for Go2 action scale and PD gains."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import pandas as pd

from analyze_go2_actuator_pd import compute_pd_metrics


def _parse_float_list(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def _scenario_name(action_scale: float, stiffness: float, damping: float) -> str:
    return f"scale_{action_scale:.3f}_kp_{stiffness:.1f}_kd_{damping:.2f}"


def run_grid(
    df: pd.DataFrame,
    metadata: dict,
    action_scales: list[float],
    stiffness_values: list[float],
    damping_values: list[float],
    effort_limit: float,
    saturation_effort: float,
    velocity_limit: float,
    saturation_tolerance: float,
) -> pd.DataFrame:
    rows = []
    for action_scale in action_scales:
        for stiffness in stiffness_values:
            for damping in damping_values:
                metrics, _ = compute_pd_metrics(
                    df=df,
                    metadata=metadata,
                    action_scale=action_scale,
                    stiffness=stiffness,
                    damping=damping,
                    effort_limit=effort_limit,
                    saturation_effort=saturation_effort,
                    velocity_limit=velocity_limit,
                    saturation_tolerance=saturation_tolerance,
                )
                rows.append(
                    {
                        "scenario": _scenario_name(action_scale, stiffness, damping),
                        "action_scale": action_scale,
                        "stiffness": stiffness,
                        "damping": damping,
                        "global_position_error_rms_rad": metrics["global_position_error_rms_rad"],
                        "global_position_error_max_abs_rad": metrics["global_position_error_max_abs_rad"],
                        "global_effort_limit_usage_max": metrics["global_effort_limit_usage_max"],
                        "global_saturation_ratio": metrics["global_saturation_ratio"],
                        "global_logged_torque_model_error_rms_nm": metrics["global_logged_torque_model_error_rms_nm"],
                    }
                )
    return pd.DataFrame(rows)


def plot_sweeps(
    results: pd.DataFrame,
    output_dir: Path,
    nominal_action_scale: float,
    nominal_stiffness: float,
    nominal_damping: float,
) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=False)

    scale_sweep = results[
        (results["stiffness"] == nominal_stiffness) & (results["damping"] == nominal_damping)
    ].sort_values("action_scale")
    axes[0].plot(scale_sweep["action_scale"], scale_sweep["global_position_error_rms_rad"], marker="o")
    axes[0].set_xlabel("action scale [rad/action]")
    axes[0].set_ylabel("RMS position error [rad]")
    axes[0].set_title("Action Scale vs Target Position Error")
    axes[0].grid(True, alpha=0.3)

    kp_sweep = results[
        (results["action_scale"] == nominal_action_scale) & (results["damping"] == nominal_damping)
    ].sort_values("stiffness")
    axes[1].plot(kp_sweep["stiffness"], kp_sweep["global_effort_limit_usage_max"], marker="o", label="max effort usage")
    axes[1].plot(kp_sweep["stiffness"], kp_sweep["global_saturation_ratio"], marker="s", label="saturation ratio")
    axes[1].axhline(1.0, color="black", linestyle="--", linewidth=1.0)
    axes[1].set_xlabel("Kp / stiffness [Nm/rad]")
    axes[1].set_ylabel("ratio")
    axes[1].set_title("Stiffness vs Torque Demand")
    axes[1].legend(loc="upper left")
    axes[1].grid(True, alpha=0.3)

    kd_sweep = results[
        (results["action_scale"] == nominal_action_scale) & (results["stiffness"] == nominal_stiffness)
    ].sort_values("damping")
    axes[2].plot(kd_sweep["damping"], kd_sweep["global_effort_limit_usage_max"], marker="o", label="max effort usage")
    axes[2].plot(kd_sweep["damping"], kd_sweep["global_saturation_ratio"], marker="s", label="saturation ratio")
    axes[2].axhline(1.0, color="black", linestyle="--", linewidth=1.0)
    axes[2].set_xlabel("Kd / damping [Nms/rad]")
    axes[2].set_ylabel("ratio")
    axes[2].set_title("Damping vs Torque Demand")
    axes[2].legend(loc="upper left")
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_dir / "go2_pd_sensitivity_sweeps.png", dpi=160)
    plt.close(fig)


def write_report(
    results: pd.DataFrame,
    output_dir: Path,
    nominal_action_scale: float,
    nominal_stiffness: float,
    nominal_damping: float,
) -> None:
    baseline = results[
        (results["action_scale"] == nominal_action_scale)
        & (results["stiffness"] == nominal_stiffness)
        & (results["damping"] == nominal_damping)
    ]
    highest_effort = results.sort_values("global_effort_limit_usage_max", ascending=False).head(5)
    saturated = results[results["global_saturation_ratio"] > 0.0].sort_values(
        "global_saturation_ratio", ascending=False
    )

    lines = [
        "Go2 offline PD sensitivity analysis",
        "",
        "Important limitation:",
        "This is an offline analysis on a fixed rollout CSV. It does not replace a closed-loop Isaac Lab rerun.",
        "Use it to understand command/torque-demand trends before changing the simulator config.",
        "",
        f"Scenarios: {len(results)}",
        f"Nominal action_scale: {nominal_action_scale:.3f}",
        f"Nominal stiffness Kp: {nominal_stiffness:.3f}",
        f"Nominal damping Kd: {nominal_damping:.3f}",
        "",
        "Nominal baseline:",
    ]
    if not baseline.empty:
        row = baseline.iloc[0]
        lines.extend(
            [
                f"- RMS position error: {row['global_position_error_rms_rad']:.4f} rad",
                f"- Max abs position error: {row['global_position_error_max_abs_rad']:.4f} rad",
                f"- Max effort usage: {row['global_effort_limit_usage_max']:.4f}",
                f"- Saturation ratio: {row['global_saturation_ratio']:.4f}",
            ]
        )

    lines.extend(["", "Top torque-demand scenarios:"])
    for _, row in highest_effort.iterrows():
        lines.append(
            "- {scenario}: effort usage {usage:.4f}, saturation {sat:.4f}, RMS error {err:.4f} rad".format(
                scenario=row["scenario"],
                usage=row["global_effort_limit_usage_max"],
                sat=row["global_saturation_ratio"],
                err=row["global_position_error_rms_rad"],
            )
        )

    lines.append("")
    if saturated.empty:
        lines.append("No scenario in this offline grid produced torque saturation.")
    else:
        lines.append("Scenarios with torque saturation:")
        for _, row in saturated.head(10).iterrows():
            lines.append(
                "- {scenario}: saturation {sat:.4f}, effort usage {usage:.4f}".format(
                    scenario=row["scenario"],
                    sat=row["global_saturation_ratio"],
                    usage=row["global_effort_limit_usage_max"],
                )
            )

    lines.extend(
        [
            "",
            "Interpretation guide:",
            "- Higher action_scale moves q_target farther from q_default and usually increases target aggressiveness.",
            "- Higher Kp converts the same position error into larger torque demand.",
            "- Higher Kd increases velocity damping torque and can raise torque demand during fast joint motion.",
            "- If saturation appears, the controller is asking for torque beyond the motor model's allowed range.",
        ]
    )

    (output_dir / "go2_pd_sensitivity_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Sweep Go2 action scale and PD gains on a fixed policy rollout.")
    parser.add_argument("--csv", default="/home/lyj/walking_robot_ws/experiments/week01/go2_policy_probe.csv")
    parser.add_argument(
        "--metadata", default="/home/lyj/walking_robot_ws/experiments/week01/go2_policy_probe_metadata.json"
    )
    parser.add_argument("--output_dir", default="/home/lyj/walking_robot_ws/experiments/week03")
    parser.add_argument("--action_scales", default="0.10,0.20,0.25,0.35,0.50")
    parser.add_argument("--stiffness_values", default="15.0,25.0,40.0,60.0")
    parser.add_argument("--damping_values", default="0.20,0.50,1.00")
    parser.add_argument("--nominal_action_scale", type=float, default=0.25)
    parser.add_argument("--nominal_stiffness", type=float, default=25.0)
    parser.add_argument("--nominal_damping", type=float, default=0.5)
    parser.add_argument("--effort_limit", type=float, default=23.5)
    parser.add_argument("--saturation_effort", type=float, default=23.5)
    parser.add_argument("--velocity_limit", type=float, default=30.0)
    parser.add_argument("--saturation_tolerance", type=float, default=1e-5)
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    metadata = json.loads(Path(args.metadata).read_text(encoding="utf-8"))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = run_grid(
        df=df,
        metadata=metadata,
        action_scales=_parse_float_list(args.action_scales),
        stiffness_values=_parse_float_list(args.stiffness_values),
        damping_values=_parse_float_list(args.damping_values),
        effort_limit=args.effort_limit,
        saturation_effort=args.saturation_effort,
        velocity_limit=args.velocity_limit,
        saturation_tolerance=args.saturation_tolerance,
    )

    results.to_csv(output_dir / "go2_pd_sensitivity_grid.csv", index=False)
    (output_dir / "go2_pd_sensitivity_grid.json").write_text(
        results.to_json(orient="records", indent=2), encoding="utf-8"
    )
    plot_sweeps(
        results=results,
        output_dir=output_dir,
        nominal_action_scale=args.nominal_action_scale,
        nominal_stiffness=args.nominal_stiffness,
        nominal_damping=args.nominal_damping,
    )
    write_report(
        results=results,
        output_dir=output_dir,
        nominal_action_scale=args.nominal_action_scale,
        nominal_stiffness=args.nominal_stiffness,
        nominal_damping=args.nominal_damping,
    )

    print(f"[INFO] Wrote offline PD sensitivity analysis to: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
