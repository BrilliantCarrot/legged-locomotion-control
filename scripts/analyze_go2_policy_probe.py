#!/usr/bin/env python3

"""Analyze Go2 policy rollout metrics from the policy probe CSV."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import pandas as pd


def _columns_with_prefix(df: pd.DataFrame, prefix: str) -> list[str]:
    return [col for col in df.columns if col.startswith(prefix)]


def _foot_name(col: str) -> str:
    return col.split("/", 1)[1]


def _contact_table(df: pd.DataFrame, force_threshold: float) -> pd.DataFrame:
    force_cols = _columns_with_prefix(df, "contact_force_norm/")
    contact = pd.DataFrame(index=df.index)
    for col in force_cols:
        contact[_foot_name(col)] = df[col] > force_threshold
    return contact


def _transition_count(series: pd.Series) -> int:
    return int((series.astype(int).diff().fillna(0) != 0).sum())


def _safe_col(contact: pd.DataFrame, name: str) -> pd.Series:
    if name in contact:
        return contact[name]
    return pd.Series(False, index=contact.index)


def compute_metrics(df: pd.DataFrame, force_threshold: float) -> dict:
    action_cols = _columns_with_prefix(df, "action/")
    force_cols = _columns_with_prefix(df, "contact_force_norm/")
    contact = _contact_table(df, force_threshold)

    action_delta = df[action_cols].diff().abs().dropna()
    feet_in_contact = contact.sum(axis=1)

    fl = _safe_col(contact, "FL_foot")
    fr = _safe_col(contact, "FR_foot")
    rl = _safe_col(contact, "RL_foot")
    rr = _safe_col(contact, "RR_foot")

    fl_rr_only = fl & rr & ~fr & ~rl
    fr_rl_only = fr & rl & ~fl & ~rr
    diagonal_only = fl_rr_only | fr_rl_only

    metrics = {
        "samples": int(len(df)),
        "duration_s": float(df["time_s"].iloc[-1] - df["time_s"].iloc[0]) if len(df) > 1 else 0.0,
        "force_threshold_n": float(force_threshold),
        "tracking_error": {
            "lin_vel_xy_mean_m_s": float(df["tracking_error_lin_vel_xy"].mean()),
            "lin_vel_xy_p95_m_s": float(df["tracking_error_lin_vel_xy"].quantile(0.95)),
            "ang_vel_z_mean_rad_s": float(df["tracking_error_ang_vel_z"].mean()),
            "ang_vel_z_p95_rad_s": float(df["tracking_error_ang_vel_z"].quantile(0.95)),
        },
        "action_smoothness": {
            "mean_abs_delta": float(action_delta.mean().mean()) if not action_delta.empty else 0.0,
            "p95_abs_delta": float(action_delta.stack().quantile(0.95)) if not action_delta.empty else 0.0,
            "max_abs_delta": float(action_delta.max().max()) if not action_delta.empty else 0.0,
        },
        "contact": {
            "contact_ratio": {foot: float(contact[foot].mean()) for foot in contact.columns},
            "transition_count": {foot: _transition_count(contact[foot]) for foot in contact.columns},
            "mean_force_n": {col.removeprefix("contact_force_norm/"): float(df[col].mean()) for col in force_cols},
            "max_force_n": {col.removeprefix("contact_force_norm/"): float(df[col].max()) for col in force_cols},
            "all_feet_contact_ratio": float((feet_in_contact == len(contact.columns)).mean()),
            "no_feet_contact_ratio": float((feet_in_contact == 0).mean()),
            "diagonal_only_support_ratio": float(diagonal_only.mean()),
            "fl_rr_only_support_ratio": float(fl_rr_only.mean()),
            "fr_rl_only_support_ratio": float(fr_rl_only.mean()),
        },
    }
    return metrics


def plot_threshold_contacts(df: pd.DataFrame, force_threshold: float, output_dir: Path) -> None:
    contact = _contact_table(df, force_threshold)
    t = df["time_s"]

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)

    for idx, foot in enumerate(contact.columns):
        state = contact[foot].astype(float)
        axes[0].fill_between(t, idx, idx + 0.8, where=state > 0.5, step="post", alpha=0.85, label=foot)
    axes[0].set_yticks([idx + 0.4 for idx in range(len(contact.columns))])
    axes[0].set_yticklabels(list(contact.columns))
    axes[0].set_ylabel("foot")
    axes[0].set_title(f"Contact Sequence, Force Threshold = {force_threshold:g} N")
    axes[0].grid(True, axis="x", alpha=0.3)

    feet_in_contact = contact.sum(axis=1)
    axes[1].step(t, feet_in_contact, where="post", color="black")
    axes[1].set_ylim(-0.1, len(contact.columns) + 0.3)
    axes[1].set_ylabel("feet in contact")
    axes[1].set_xlabel("time [s]")
    axes[1].set_title("Number Of Feet Above Threshold")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_dir / f"go2_policy_contact_threshold_{int(force_threshold)}n.png", dpi=160)
    plt.close(fig)


def plot_action_delta(df: pd.DataFrame, output_dir: Path) -> None:
    action_cols = _columns_with_prefix(df, "action/")
    action_delta = df[action_cols].diff().abs()
    t = df["time_s"]

    fig, axis = plt.subplots(1, 1, figsize=(11, 4))
    axis.plot(t, action_delta.mean(axis=1), label="mean abs action delta")
    axis.plot(t, action_delta.max(axis=1), label="max abs action delta", alpha=0.75)
    axis.set_title("Policy Action Smoothness")
    axis.set_ylabel("abs delta")
    axis.set_xlabel("time [s]")
    axis.legend()
    axis.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "go2_policy_action_smoothness.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Go2 policy probe metrics.")
    parser.add_argument("--csv", default="/home/lyj/walking_robot_ws/experiments/week01/go2_policy_probe.csv")
    parser.add_argument("--output_dir", default="/home/lyj/walking_robot_ws/experiments/week02")
    parser.add_argument("--force_threshold", type=float, default=40.0)
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics = compute_metrics(df, args.force_threshold)
    (output_dir / "go2_policy_mdp_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    plot_threshold_contacts(df, args.force_threshold, output_dir)
    plot_action_delta(df, output_dir)

    print(f"[INFO] Wrote MDP metrics and plots to: {output_dir}")


if __name__ == "__main__":
    main()
