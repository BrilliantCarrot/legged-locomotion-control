#!/usr/bin/env python3

"""Compare designed trot gait targets with Isaac Lab rollout foot motion.

이 파일은 4주차 마지막 비교 분석 단계다.

비교 대상:

1. 우리가 직접 만든 trot gait generator + IK 결과
   - desired foot target
   - desired contact schedule

2. Isaac Lab PPO pretrained policy rollout에서 측정한 실제 결과
   - measured body-frame foot position
   - measured contact state

주의:
    이 비교는 아직 같은 controller를 돌린 1:1 tracking error 비교가 아니다.
    우리가 만든 trot gait는 "설계 기준선"이고,
    Isaac rollout은 "RL policy가 실제로 만든 보행 결과"다.

따라서 현재 단계에서는 phase를 강제로 맞추지 않고,
foot workspace, contact ratio, support pattern 같은 보행 특성을 비교한다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# analyze_go2_four_leg_kinematics import가 matplotlib 3D 경로 보정을 먼저 수행한다.
from analyze_go2_four_leg_kinematics import _prefer_user_mpl_toolkits

_prefer_user_mpl_toolkits()

import matplotlib.pyplot as plt


LEGS = ["FL", "FR", "RL", "RR"]
FOOT_NAMES = {leg: f"{leg}_foot" for leg in LEGS}


def support_metrics(contact: np.ndarray) -> dict:
    """contact matrix에서 support pattern 지표를 계산한다.

    contact shape:
        [samples, 4]

    leg order:
        FL, FR, RL, RR

    중요한 지표:
        diagonal-only support ratio:
            FL/RR만 지지하거나 FR/RL만 지지하는 비율이다.
            trot-like gait에서는 이 값이 높게 나온다.
    """
    contact_bool = contact.astype(bool)
    feet_in_contact = contact_bool.sum(axis=1)
    fl, fr, rl, rr = [contact_bool[:, i] for i in range(4)]

    fl_rr_only = fl & rr & ~fr & ~rl
    fr_rl_only = fr & rl & ~fl & ~rr
    diagonal_only = fl_rr_only | fr_rl_only

    return {
        "mean_feet_in_contact": float(feet_in_contact.mean()),
        "diagonal_only_support_ratio": float(diagonal_only.mean()),
        "fl_rr_only_support_ratio": float(fl_rr_only.mean()),
        "fr_rl_only_support_ratio": float(fr_rl_only.mean()),
        "four_feet_support_ratio": float((feet_in_contact == 4).mean()),
        "three_feet_support_ratio": float((feet_in_contact == 3).mean()),
        "two_feet_support_ratio": float((feet_in_contact == 2).mean()),
        "one_foot_support_ratio": float((feet_in_contact == 1).mean()),
        "no_feet_support_ratio": float((feet_in_contact == 0).mean()),
        "per_leg_stance_ratio": {
            leg: float(contact_bool[:, i].mean()) for i, leg in enumerate(LEGS)
        },
        "per_leg_contact_transition_count": {
            leg: int(np.count_nonzero(np.diff(contact_bool[:, i].astype(int))))
            for i, leg in enumerate(LEGS)
        },
    }


def foot_motion_metrics(df: pd.DataFrame, source: str) -> dict:
    """발 위치의 범위와 평균을 계산한다."""
    metrics = {}
    for leg in LEGS:
        if source == "desired":
            x = df[f"{leg}/x_cmd_m"].to_numpy()
            y = df[f"{leg}/y_cmd_m"].to_numpy()
            z = df[f"{leg}/z_cmd_down_m"].to_numpy()
        else:
            foot = FOOT_NAMES[leg]
            x = df[f"foot_pos_b/{foot}/x"].to_numpy()
            y = df[f"foot_pos_b/{foot}/y"].to_numpy()
            z = df[f"foot_pos_b/{foot}/z_down"].to_numpy()

        metrics[leg] = {
            "x_min_m": float(np.nanmin(x)),
            "x_max_m": float(np.nanmax(x)),
            "x_range_m": float(np.nanmax(x) - np.nanmin(x)),
            "y_min_m": float(np.nanmin(y)),
            "y_max_m": float(np.nanmax(y)),
            "y_range_m": float(np.nanmax(y) - np.nanmin(y)),
            "z_down_min_m": float(np.nanmin(z)),
            "z_down_max_m": float(np.nanmax(z)),
            "z_down_range_m": float(np.nanmax(z) - np.nanmin(z)),
            "z_down_mean_m": float(np.nanmean(z)),
        }
    return metrics


def contact_matrix_desired(df: pd.DataFrame) -> np.ndarray:
    return df[[f"{leg}/desired_contact" for leg in LEGS]].to_numpy(dtype=int)


def contact_matrix_actual_logged(df: pd.DataFrame) -> np.ndarray:
    """probe CSV에 저장된 contact_state를 그대로 읽는다.

    현재 probe는 contact force norm > 1N을 contact_state로 저장한다.
    이 기준은 발이 가볍게 닿은 상태까지 stance로 볼 수 있어서,
    실제 load-bearing support pattern을 보기에는 너무 낮을 수 있다.
    """
    return df[[f"contact_state/{FOOT_NAMES[leg]}" for leg in LEGS]].to_numpy(dtype=int)


def contact_matrix_actual_force_threshold(df: pd.DataFrame, threshold_n: float) -> np.ndarray:
    """contact force threshold로 actual contact matrix를 다시 계산한다."""
    return np.column_stack(
        [(df[f"contact_force_norm/{FOOT_NAMES[leg]}"].to_numpy() > threshold_n).astype(int) for leg in LEGS]
    )


def estimate_contact_periods(actual: pd.DataFrame, contact: np.ndarray) -> dict:
    """actual contact rising edge 간격으로 대략적인 gait period를 추정한다."""
    time = actual["time_s"].to_numpy()
    out = {}
    for leg_index, leg in enumerate(LEGS):
        state = contact[:, leg_index].astype(int)
        rising = np.flatnonzero((state[1:] == 1) & (state[:-1] == 0)) + 1
        if len(rising) >= 2:
            periods = np.diff(time[rising])
            out[leg] = {
                "rising_edge_count": int(len(rising)),
                "mean_period_s": float(np.mean(periods)),
                "median_period_s": float(np.median(periods)),
            }
        else:
            out[leg] = {
                "rising_edge_count": int(len(rising)),
                "mean_period_s": None,
                "median_period_s": None,
            }
    return out


def contact_threshold_sensitivity(actual: pd.DataFrame, thresholds: list[float]) -> pd.DataFrame:
    """contact force threshold 변화에 따른 support metric 변화를 계산한다."""
    rows = []
    for threshold in thresholds:
        metrics = support_metrics(contact_matrix_actual_force_threshold(actual, threshold))
        rows.append(
            {
                "threshold_n": threshold,
                "mean_feet_in_contact": metrics["mean_feet_in_contact"],
                "diagonal_only_support_ratio": metrics["diagonal_only_support_ratio"],
                "four_feet_support_ratio": metrics["four_feet_support_ratio"],
                "two_feet_support_ratio": metrics["two_feet_support_ratio"],
                "no_feet_support_ratio": metrics["no_feet_support_ratio"],
            }
        )
    return pd.DataFrame(rows)


def build_comparison_table(desired_metrics: dict, actual_metrics: dict) -> pd.DataFrame:
    """desired와 actual support metric을 한 테이블로 만든다."""
    keys = [
        "mean_feet_in_contact",
        "diagonal_only_support_ratio",
        "fl_rr_only_support_ratio",
        "fr_rl_only_support_ratio",
        "four_feet_support_ratio",
        "three_feet_support_ratio",
        "two_feet_support_ratio",
        "one_foot_support_ratio",
        "no_feet_support_ratio",
    ]
    rows = []
    for key in keys:
        d = desired_metrics[key]
        a = actual_metrics[key]
        rows.append({"metric": key, "desired": d, "actual_isaac": a, "actual_minus_desired": a - d})
    return pd.DataFrame(rows)


def plot_contact_comparison(
    desired: pd.DataFrame,
    actual: pd.DataFrame,
    actual_contact: np.ndarray,
    output_dir: Path,
    threshold_n: float,
) -> None:
    """desired contact와 actual contact를 같은 그림에 저장한다."""
    desired_contact = contact_matrix_desired(desired).T
    actual_contact = actual_contact.T

    fig, axes = plt.subplots(2, 1, figsize=(13, 7.2), sharey=True)

    im0 = axes[0].imshow(
        desired_contact,
        aspect="auto",
        interpolation="nearest",
        cmap="Greens",
        extent=[desired["phase"].min(), desired["phase"].max(), len(LEGS) - 0.5, -0.5],
    )
    axes[0].set_title("Designed Trot Desired Contact")
    axes[0].set_yticks(range(len(LEGS)))
    axes[0].set_yticklabels(LEGS)

    im1 = axes[1].imshow(
        actual_contact,
        aspect="auto",
        interpolation="nearest",
        cmap="Greens",
        extent=[actual["time_s"].min(), actual["time_s"].max(), len(LEGS) - 0.5, -0.5],
    )
    axes[1].set_title(f"Isaac Lab PPO Rollout Load-Bearing Contact (> {threshold_n:.1f} N)")
    axes[1].set_xlabel("time [s]")
    axes[1].set_yticks(range(len(LEGS)))
    axes[1].set_yticklabels(LEGS)

    colorbar = fig.colorbar(im1, ax=axes, ticks=[0, 1], fraction=0.025, pad=0.02)
    colorbar.ax.set_yticklabels(["swing", "stance"])
    fig.subplots_adjust(hspace=0.32, right=0.88)
    fig.savefig(output_dir / "go2_trot_vs_isaac_contact_comparison.png", dpi=160)
    plt.close(fig)


def plot_support_metric_comparison(table: pd.DataFrame, output_dir: Path) -> None:
    """support pattern metric을 bar plot으로 비교한다."""
    labels = table["metric"].tolist()
    x = np.arange(len(labels))
    width = 0.38

    fig, axis = plt.subplots(figsize=(13, 5.5))
    axis.bar(x - width / 2.0, table["desired"], width, label="designed trot")
    axis.bar(x + width / 2.0, table["actual_isaac"], width, label="Isaac PPO rollout")
    axis.set_xticks(x)
    axis.set_xticklabels(labels, rotation=35, ha="right")
    axis.set_ylabel("ratio or count")
    axis.set_title("Support Pattern Metrics: Designed Trot vs Isaac Rollout")
    axis.grid(True, axis="y", alpha=0.3)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "go2_trot_vs_isaac_support_metrics.png", dpi=160)
    plt.close(fig)


def plot_foot_workspace_comparison(desired: pd.DataFrame, actual: pd.DataFrame, output_dir: Path) -> None:
    """body-frame foot position을 3D로 비교한다."""
    fig = plt.figure(figsize=(13, 10))
    colors = {"FL": "tab:blue", "FR": "tab:orange", "RL": "tab:green", "RR": "tab:red"}

    for index, leg in enumerate(LEGS, start=1):
        axis = fig.add_subplot(2, 2, index, projection="3d")
        foot = FOOT_NAMES[leg]
        axis.plot(
            desired[f"{leg}/x_cmd_m"],
            desired[f"{leg}/y_cmd_m"],
            desired[f"{leg}/z_cmd_down_m"],
            color=colors[leg],
            linewidth=2.0,
            label="designed target",
        )
        axis.scatter(
            actual[f"foot_pos_b/{foot}/x"],
            actual[f"foot_pos_b/{foot}/y"],
            actual[f"foot_pos_b/{foot}/z_down"],
            color="black",
            s=3,
            alpha=0.25,
            label="Isaac measured",
        )
        axis.set_title(leg)
        axis.set_xlabel("x forward [m]")
        axis.set_ylabel("y left [m]")
        axis.set_zlabel("z down [m]")
        axis.view_init(elev=23, azim=-58)
        axis.legend(fontsize=8)

    fig.suptitle("Body-Frame Foot Workspace: Designed Trot vs Isaac Rollout")
    fig.tight_layout()
    fig.savefig(output_dir / "go2_trot_vs_isaac_foot_workspace_3d.png", dpi=160)
    plt.close(fig)


def plot_foot_range_comparison(desired_motion: dict, actual_motion: dict, output_dir: Path) -> None:
    """각 발의 x/y/z_down range를 비교한다."""
    range_names = ["x_range_m", "y_range_m", "z_down_range_m"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=False)
    x = np.arange(len(LEGS))
    width = 0.38

    for axis, range_name in zip(axes, range_names):
        desired_values = [desired_motion[leg][range_name] for leg in LEGS]
        actual_values = [actual_motion[leg][range_name] for leg in LEGS]
        axis.bar(x - width / 2.0, desired_values, width, label="designed")
        axis.bar(x + width / 2.0, actual_values, width, label="Isaac")
        axis.set_xticks(x)
        axis.set_xticklabels(LEGS)
        axis.set_title(range_name)
        axis.set_ylabel("[m]")
        axis.grid(True, axis="y", alpha=0.3)
    axes[0].legend()
    fig.suptitle("Foot Motion Range Comparison")
    fig.tight_layout()
    fig.savefig(output_dir / "go2_trot_vs_isaac_foot_ranges.png", dpi=160)
    plt.close(fig)


def plot_threshold_sensitivity(threshold_table: pd.DataFrame, output_dir: Path) -> None:
    """contact force threshold sensitivity를 plot한다."""
    fig, axis = plt.subplots(figsize=(10, 5))
    for column in [
        "diagonal_only_support_ratio",
        "four_feet_support_ratio",
        "two_feet_support_ratio",
        "mean_feet_in_contact",
    ]:
        axis.plot(threshold_table["threshold_n"], threshold_table[column], marker="o", label=column)
    axis.set_xlabel("contact force threshold [N]")
    axis.set_ylabel("ratio or count")
    axis.set_title("Actual Contact Metric Sensitivity to Force Threshold")
    axis.grid(True, alpha=0.3)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "go2_trot_vs_isaac_contact_threshold_sensitivity.png", dpi=160)
    plt.close(fig)


def write_report(metrics: dict, support_table: pd.DataFrame, output_dir: Path) -> None:
    """사람이 읽기 쉬운 비교 report를 저장한다."""
    lines = [
        "Go2 designed trot gait vs Isaac Lab PPO rollout comparison",
        "",
        "Scope:",
        "- Designed trot: one-cycle body-frame foot targets and desired contact schedule.",
        "- Isaac rollout: measured foot positions and contacts from the pretrained PPO policy.",
        "- This is a gait-pattern comparison, not a same-controller tracking-error test.",
        "",
        "Support pattern comparison:",
        f"- Actual support below is recomputed from foot contact force > {metrics['actual_isaac']['contact_force_threshold_n']:.1f} N.",
        "- The raw logged contact_state used > 1N and is reported separately because it marks almost all feet as contact.",
        "",
    ]
    for _, row in support_table.iterrows():
        lines.append(
            "- {metric}: designed {desired:.4f}, actual {actual:.4f}, delta {delta:+.4f}".format(
                metric=row["metric"],
                desired=row["desired"],
                actual=row["actual_isaac"],
                delta=row["actual_minus_desired"],
            )
        )

    lines.extend(["", "Desired per-leg stance ratio:"])
    for leg, value in metrics["desired"]["support"]["per_leg_stance_ratio"].items():
        lines.append(f"- {leg}: {value:.4f}")

    lines.extend(["", "Actual per-leg stance ratio:"])
    for leg, value in metrics["actual_isaac"]["support"]["per_leg_stance_ratio"].items():
        lines.append(f"- {leg}: {value:.4f}")

    lines.extend(["", "Raw logged contact_state per-leg stance ratio (> 1N in probe):"])
    for leg, value in metrics["actual_isaac"]["logged_contact_state_support"]["per_leg_stance_ratio"].items():
        lines.append(f"- {leg}: {value:.4f}")

    lines.extend(["", "Actual contact transition count:"])
    for leg, value in metrics["actual_isaac"]["support"]["per_leg_contact_transition_count"].items():
        lines.append(f"- {leg}: {value}")

    lines.extend(["", "Estimated actual contact period from rising edges:"])
    for leg, value in metrics["actual_isaac"]["estimated_contact_period_s"].items():
        mean_period = value["mean_period_s"]
        if mean_period is None:
            lines.append(f"- {leg}: not enough rising edges")
        else:
            lines.append(
                f"- {leg}: rising edges {value['rising_edge_count']}, mean period {mean_period:.4f} s"
            )

    lines.extend(
        [
            "",
            "Interpretation:",
            "- The designed gait intentionally creates a clean trot pattern with high diagonal-only support.",
            "- With a low 1N contact threshold, Isaac contact_state is almost always four-feet contact.",
            "- With a load-bearing threshold around 30N, the PPO rollout shows a clear trot-like diagonal support pattern.",
            "- Differences are still expected because the PPO policy was not commanded to track this exact gait generator.",
            "",
            "Next control step:",
            "- Use this comparison to tune stride, lift, and duty factor toward the Isaac rollout pattern.",
            "- Later, feed IK joint targets into a low-level actuator path and compare actual tracking in simulation.",
        ]
    )
    (output_dir / "go2_trot_vs_isaac_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare designed Go2 trot gait with Isaac rollout foot data.")
    parser.add_argument(
        "--desired_csv",
        default="/home/lyj/walking_robot_ws/experiments/week04/trot_gait/go2_trot_gait_ik_timeseries.csv",
    )
    parser.add_argument(
        "--actual_csv",
        default="/home/lyj/walking_robot_ws/experiments/week04/isaac_rollout/go2_foot_position_probe.csv",
    )
    parser.add_argument(
        "--output_dir",
        default="/home/lyj/walking_robot_ws/experiments/week04/trot_vs_isaac",
    )
    parser.add_argument(
        "--actual_contact_force_threshold",
        type=float,
        default=30.0,
        help="Force threshold [N] used to classify actual load-bearing contact.",
    )
    args = parser.parse_args()

    desired = pd.read_csv(args.desired_csv)
    actual = pd.read_csv(args.actual_csv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    desired_contact = contact_matrix_desired(desired)
    actual_contact = contact_matrix_actual_force_threshold(actual, args.actual_contact_force_threshold)
    logged_actual_contact = contact_matrix_actual_logged(actual)

    desired_support = support_metrics(desired_contact)
    actual_support = support_metrics(actual_contact)
    logged_actual_support = support_metrics(logged_actual_contact)
    desired_motion = foot_motion_metrics(desired, "desired")
    actual_motion = foot_motion_metrics(actual, "actual")
    support_table = build_comparison_table(desired_support, actual_support)
    threshold_table = contact_threshold_sensitivity(actual, [1, 5, 10, 20, 30, 40, 50, 60, 70])

    metrics = {
        "desired": {
            "source_csv": args.desired_csv,
            "samples": int(len(desired)),
            "support": desired_support,
            "foot_motion": desired_motion,
        },
        "actual_isaac": {
            "source_csv": args.actual_csv,
            "samples": int(len(actual)),
            "duration_s": float(actual["time_s"].iloc[-1] - actual["time_s"].iloc[0]),
            "contact_force_threshold_n": args.actual_contact_force_threshold,
            "support": actual_support,
            "logged_contact_state_support": logged_actual_support,
            "foot_motion": actual_motion,
            "estimated_contact_period_s": estimate_contact_periods(actual, actual_contact),
        },
    }

    support_table.to_csv(output_dir / "go2_trot_vs_isaac_support_metrics.csv", index=False)
    threshold_table.to_csv(output_dir / "go2_trot_vs_isaac_contact_threshold_sensitivity.csv", index=False)
    (output_dir / "go2_trot_vs_isaac_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    write_report(metrics, support_table, output_dir)

    plot_contact_comparison(desired, actual, actual_contact, output_dir, args.actual_contact_force_threshold)
    plot_support_metric_comparison(support_table, output_dir)
    plot_foot_workspace_comparison(desired, actual, output_dir)
    plot_foot_range_comparison(desired_motion, actual_motion, output_dir)
    plot_threshold_sensitivity(threshold_table, output_dir)

    print(f"[INFO] Wrote trot-vs-Isaac comparison to: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
