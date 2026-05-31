#!/usr/bin/env python3

"""Analyze Go2 gait/contact patterns across closed-loop probe runs."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import pandas as pd


FOOT_ORDER = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]


def _columns_with_prefix(df: pd.DataFrame, prefix: str) -> list[str]:
    return [col for col in df.columns if col.startswith(prefix)]


def _foot_name(col: str) -> str:
    return col.split("/", 1)[1]


def _run_label(metadata: dict, path: Path) -> str:
    if metadata.get("actuator_stiffness_override"):
        return (
            f"kp={metadata.get('actuator_stiffness'):.1f},"
            f"kd={metadata.get('actuator_damping'):.2f},"
            f"scale={metadata.get('action_scale'):.2f}"
        )
    if metadata.get("action_scale_override"):
        return f"scale={metadata.get('action_scale'):.2f}"
    return path.name


def _read_probe_dirs(roots: list[Path]) -> list[Path]:
    probe_dirs = []
    for root in roots:
        if not root.exists():
            continue
        for csv_path in root.glob("**/go2_policy_probe.csv"):
            probe_dirs.append(csv_path.parent)
    return sorted(set(probe_dirs))


def _contact_table(df: pd.DataFrame, force_threshold: float) -> pd.DataFrame:
    contact = pd.DataFrame(index=df.index)
    for col in _columns_with_prefix(df, "contact_force_norm/"):
        contact[_foot_name(col)] = df[col] > force_threshold
    for foot in FOOT_ORDER:
        if foot not in contact:
            contact[foot] = False
    return contact[FOOT_ORDER]


def _transition_count(series: pd.Series) -> int:
    return int((series.astype(int).diff().fillna(0) != 0).sum())


def _segment_durations(series: pd.Series, dt: float, value: bool) -> list[float]:
    durations = []
    count = 0
    for item in series.astype(bool).to_list():
        if item == value:
            count += 1
        elif count:
            durations.append(count * dt)
            count = 0
    if count:
        durations.append(count * dt)
    return durations


def _mean_or_zero(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def compute_gait_metrics(probe_dir: Path, force_threshold: float) -> dict:
    df = pd.read_csv(probe_dir / "go2_policy_probe.csv")
    metadata = json.loads((probe_dir / "go2_policy_probe_metadata.json").read_text(encoding="utf-8"))
    dt = float(metadata.get("step_dt", df["time_s"].diff().median()))
    contact = _contact_table(df, force_threshold)
    feet_in_contact = contact.sum(axis=1)

    fl = contact["FL_foot"]
    fr = contact["FR_foot"]
    rl = contact["RL_foot"]
    rr = contact["RR_foot"]

    fl_rr_only = fl & rr & ~fr & ~rl
    fr_rl_only = fr & rl & ~fl & ~rr
    diagonal_only = fl_rr_only | fr_rl_only
    fl_rr_pair = fl & rr
    fr_rl_pair = fr & rl
    front_pair_only = fl & fr & ~rl & ~rr
    hind_pair_only = rl & rr & ~fl & ~fr
    left_pair_only = fl & rl & ~fr & ~rr
    right_pair_only = fr & rr & ~fl & ~rl
    four_feet = feet_in_contact == 4
    no_feet = feet_in_contact == 0

    force_cols = _columns_with_prefix(df, "contact_force_norm/")
    reward_feet_air_time = (
        float(df["reward_direct/feet_air_time"].mean()) if "reward_direct/feet_air_time" in df.columns else None
    )

    foot_metrics = {}
    for foot in FOOT_ORDER:
        stance_durations = _segment_durations(contact[foot], dt, True)
        swing_durations = _segment_durations(contact[foot], dt, False)
        force_col = f"contact_force_norm/{foot}"
        foot_metrics[foot] = {
            "stance_ratio": float(contact[foot].mean()),
            "transition_count": _transition_count(contact[foot]),
            "mean_stance_duration_s": _mean_or_zero(stance_durations),
            "mean_swing_duration_s": _mean_or_zero(swing_durations),
            "mean_force_n": float(df[force_col].mean()) if force_col in df else 0.0,
            "max_force_n": float(df[force_col].max()) if force_col in df else 0.0,
        }

    return {
        "probe_dir": str(probe_dir),
        "label": _run_label(metadata, probe_dir),
        "action_scale": float(metadata.get("action_scale", 0.0)),
        "actuator_stiffness": float(metadata.get("actuator_stiffness", 25.0)),
        "actuator_damping": float(metadata.get("actuator_damping", 0.5)),
        "samples": int(len(df)),
        "duration_s": float(df["time_s"].iloc[-1] - df["time_s"].iloc[0]) if len(df) > 1 else 0.0,
        "force_threshold_n": float(force_threshold),
        "mean_xy_error_m_s": float(df["tracking_error_lin_vel_xy"].mean()),
        "mean_yaw_error_rad_s": float(df["tracking_error_ang_vel_z"].mean()),
        "mean_contact_force_n": float(df[force_cols].mean().mean()) if force_cols else 0.0,
        "max_contact_force_n": float(df[force_cols].max().max()) if force_cols else 0.0,
        "feet_air_time_reward_mean": reward_feet_air_time,
        "feet_in_contact_mean": float(feet_in_contact.mean()),
        "zero_feet_ratio": float(no_feet.mean()),
        "four_feet_ratio": float(four_feet.mean()),
        "diagonal_only_support_ratio": float(diagonal_only.mean()),
        "fl_rr_only_support_ratio": float(fl_rr_only.mean()),
        "fr_rl_only_support_ratio": float(fr_rl_only.mean()),
        "diagonal_pair_contact_ratio": float((fl_rr_pair | fr_rl_pair).mean()),
        "fl_rr_pair_contact_ratio": float(fl_rr_pair.mean()),
        "fr_rl_pair_contact_ratio": float(fr_rl_pair.mean()),
        "diagonal_only_balance_abs": float(abs(fl_rr_only.mean() - fr_rl_only.mean())),
        "front_pair_only_ratio": float(front_pair_only.mean()),
        "hind_pair_only_ratio": float(hind_pair_only.mean()),
        "left_pair_only_ratio": float(left_pair_only.mean()),
        "right_pair_only_ratio": float(right_pair_only.mean()),
        "foot_metrics": foot_metrics,
    }


def _flatten_metrics(metrics: dict) -> dict:
    row = {key: value for key, value in metrics.items() if key != "foot_metrics"}
    for foot, foot_metrics in metrics["foot_metrics"].items():
        for key, value in foot_metrics.items():
            row[f"{foot}/{key}"] = value
    return row


def plot_summary(summary: pd.DataFrame, output_dir: Path) -> None:
    summary = summary.copy()
    x = range(len(summary))

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    axes[0].bar(x, summary["diagonal_only_support_ratio"], label="diagonal only")
    axes[0].bar(x, summary["four_feet_ratio"], bottom=summary["diagonal_only_support_ratio"], label="four feet")
    axes[0].set_ylabel("support ratio")
    axes[0].set_title("Support Pattern Ratios, force threshold based")
    axes[0].legend()
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].bar(x, summary["mean_xy_error_m_s"], label="XY error")
    axes[1].bar(x, summary["mean_yaw_error_rad_s"], bottom=summary["mean_xy_error_m_s"], label="yaw error")
    axes[1].set_ylabel("tracking error")
    axes[1].set_title("Tracking Errors")
    axes[1].legend()
    axes[1].grid(True, axis="y", alpha=0.3)

    axes[2].bar(x, summary["mean_contact_force_n"], label="mean force")
    axes[2].plot(list(x), summary["max_contact_force_n"], marker="o", color="black", label="max force")
    axes[2].set_ylabel("force [N]")
    axes[2].set_title("Foot Contact Forces")
    axes[2].legend()
    axes[2].grid(True, axis="y", alpha=0.3)
    axes[2].set_xticks(list(x))
    axes[2].set_xticklabels(summary["label"], rotation=35, ha="right")

    fig.tight_layout()
    fig.savefig(output_dir / "go2_gait_contact_summary.png", dpi=160)
    plt.close(fig)


def plot_contact_sequences(probe_dirs: list[Path], output_dir: Path, force_threshold: float, max_time_s: float) -> None:
    for probe_dir in probe_dirs:
        df = pd.read_csv(probe_dir / "go2_policy_probe.csv")
        metadata = json.loads((probe_dir / "go2_policy_probe_metadata.json").read_text(encoding="utf-8"))
        contact = _contact_table(df, force_threshold)
        df = df[df["time_s"] <= max_time_s]
        contact = contact.loc[df.index]
        label = _run_label(metadata, probe_dir)
        file_label = label.replace("=", "_").replace(",", "_").replace(".", "p")

        fig, axis = plt.subplots(1, 1, figsize=(12, 3.2))
        for idx, foot in enumerate(FOOT_ORDER):
            state = contact[foot].astype(float)
            axis.fill_between(df["time_s"], idx, idx + 0.8, where=state > 0.5, step="post", alpha=0.85)
        axis.set_yticks([idx + 0.4 for idx in range(len(FOOT_ORDER))])
        axis.set_yticklabels(FOOT_ORDER)
        axis.set_xlabel("time [s]")
        axis.set_title(f"Contact Sequence: {label}")
        axis.grid(True, axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(output_dir / f"go2_contact_sequence_{file_label}.png", dpi=160)
        plt.close(fig)


def write_report(metrics: list[dict], output_dir: Path) -> None:
    lines = [
        "Go2 gait/contact analysis",
        "",
        f"Runs: {len(metrics)}",
        f"Force threshold: {metrics[0]['force_threshold_n']:.1f} N" if metrics else "Force threshold: n/a",
        "",
        "Per-run summary:",
    ]
    for item in metrics:
        lines.append(
            "- {label}: XY error {xy:.4f} m/s, yaw error {yaw:.4f} rad/s, "
            "diagonal-only {diag:.4f}, four-feet {four:.4f}, mean feet {feet:.2f}, "
            "max force {force:.1f} N".format(
                label=item["label"],
                xy=item["mean_xy_error_m_s"],
                yaw=item["mean_yaw_error_rad_s"],
                diag=item["diagonal_only_support_ratio"],
                four=item["four_feet_ratio"],
                feet=item["feet_in_contact_mean"],
                force=item["max_contact_force_n"],
            )
        )
    lines.extend(
        [
            "",
            "Interpretation guide:",
            "- diagonal-only support means only FL/RR or FR/RL are above the force threshold.",
            "- high four-feet ratio can indicate a more planted, less dynamic support pattern.",
            "- high transition count means the foot contact state is switching frequently.",
            "- compare these metrics with tracking error and torque usage before changing gains.",
        ]
    )
    (output_dir / "go2_gait_contact_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze Go2 contact/gait metrics from closed-loop probes.")
    parser.add_argument(
        "--roots",
        nargs="+",
        default=[
            "/home/lyj/walking_robot_ws/experiments/week03/closed_loop",
            "/home/lyj/walking_robot_ws/experiments/week03/closed_loop_gains",
        ],
    )
    parser.add_argument("--output_dir", default="/home/lyj/walking_robot_ws/experiments/week03/gait_contact")
    parser.add_argument("--force_threshold", type=float, default=40.0)
    parser.add_argument("--sequence_max_time", type=float, default=6.0)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    probe_dirs = _read_probe_dirs([Path(root) for root in args.roots])
    if not probe_dirs:
        raise FileNotFoundError(f"No go2_policy_probe.csv files found under roots: {args.roots}")

    metrics = [compute_gait_metrics(probe_dir, args.force_threshold) for probe_dir in probe_dirs]
    summary = pd.DataFrame([_flatten_metrics(item) for item in metrics])
    summary.to_csv(output_dir / "go2_gait_contact_summary.csv", index=False)
    (output_dir / "go2_gait_contact_summary.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    plot_summary(summary, output_dir)
    plot_contact_sequences(probe_dirs, output_dir, args.force_threshold, args.sequence_max_time)
    write_report(metrics, output_dir)

    print(f"[INFO] Wrote gait/contact analysis to: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
