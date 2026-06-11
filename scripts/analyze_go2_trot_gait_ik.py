#!/usr/bin/env python3

"""Week 04 trot gait generator connected to Go2 four-leg IK.

이 파일은 4주차 네 번째 단계다.

이전 단계에서는 다음을 만들었다.

    body-frame foot target 4개 -> per-leg IK -> 12D joint target

이번 단계에서는 그 앞에 gait generator를 붙인다.

    trot phase
    -> stance/swing foot target 4개
    -> per-leg IK
    -> Isaac Lab joint order의 12D joint target

아직 Isaac Sim에 이 joint target을 직접 넣는 단계는 아니다.
현재 목표는 "보행 패턴을 수학적으로 만들고, 그것을 관절 목표값으로 변환할 수 있는가"를
검증하는 것이다.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_go2_four_leg_kinematics import (
    CALF_LIMIT,
    CALF_SOFT_LIMIT,
    HIP_LIMIT,
    HIP_SOFT_LIMIT,
    JOINT_ORDER,
    LEGS,
    fk_body_frame,
    ik_body_frame,
    within_limits,
)

import matplotlib.pyplot as plt


LEG_ORDER = ["FL", "FR", "RL", "RR"]


def default_body_feet() -> dict[str, tuple[float, float, float]]:
    """각 다리 기본 자세의 body-frame foot position을 계산한다.

    trot trajectory는 이 기본 발 위치 주변에서 생성한다.
    즉 발이 전혀 엉뚱한 위치에서 움직이는 것이 아니라,
    Go2 standing pose 주변에서 앞뒤로 움직이고, swing 구간에서 위로 들어올린다.
    """
    feet = {}
    for leg_name, cfg in LEGS.items():
        q_hip, q_thigh, q_calf = cfg["default_q"]
        x, y, z_down = fk_body_frame(leg_name, np.array(q_hip), np.array(q_thigh), np.array(q_calf))
        feet[leg_name] = (float(x), float(y), float(z_down))
    return feet


def smoothstep(progress: np.ndarray) -> np.ndarray:
    """0에서 1까지 부드럽게 증가하는 보간 함수다.

    swing 중 발을 뒤에서 앞으로 보낼 때 직선적으로 움직이면 속도가 갑자기 바뀐다.
    smoothstep을 쓰면 시작과 끝에서 속도가 0에 가까워져 foot trajectory가 더 부드러워진다.
    """
    return progress * progress * (3.0 - 2.0 * progress)


def make_trot_foot_targets(
    samples: int,
    stride: float,
    lift: float,
    duty_factor: float,
    lateral_sway: float,
) -> pd.DataFrame:
    """trot gait의 body-frame foot target을 만든다.

    phase:
        한 보행 주기를 0.0~1.0으로 정규화한 값이다.

    duty_factor:
        한 다리가 한 주기 중 지면을 지지하는 비율이다.
        예를 들어 0.55면 전체 주기의 55%는 stance, 45%는 swing이다.

    trot phase relation:
        FL/RR은 같은 위상, FR/RL은 반대 위상이다.
        그래서 대각선 다리쌍이 번갈아 지지하는 패턴이 만들어진다.

    body-frame foot motion:
        stance 구간에서는 발이 몸 기준 뒤로 미끄러지는 형태로 움직인다.
        실제 세계 기준으로는 발이 지면에 붙어 있고, 몸이 앞으로 지나가기 때문에
        body frame에서는 발 x가 앞쪽에서 뒤쪽으로 이동하는 것처럼 보인다.

        swing 구간에서는 발을 들어올리고, 뒤쪽에서 앞쪽으로 가져와 다음 착지 위치를 만든다.
    """
    if not (0.0 < duty_factor < 1.0):
        raise ValueError("duty_factor must be between 0 and 1")

    base_feet = default_body_feet()
    phases = np.linspace(0.0, 1.0, samples, endpoint=False)
    rows = []

    for sample, phase in enumerate(phases):
        row = {"sample": sample, "phase": float(phase)}

        for leg_name in LEG_ORDER:
            cfg = LEGS[leg_name]
            leg_phase = (phase + cfg["phase_offset"]) % 1.0
            base_x, base_y, base_z = base_feet[leg_name]

            in_stance = leg_phase < duty_factor
            if in_stance:
                # stance: 앞쪽(+stride/2)에서 뒤쪽(-stride/2)으로 이동한다.
                stance_progress = leg_phase / duty_factor
                x_offset = 0.5 * stride - stride * stance_progress
                z_offset = 0.0
            else:
                # swing: 뒤쪽(-stride/2)에서 앞쪽(+stride/2)으로 복귀한다.
                swing_progress = (leg_phase - duty_factor) / (1.0 - duty_factor)
                x_offset = -0.5 * stride + stride * smoothstep(np.array(swing_progress))

                # z_down 좌표에서는 발을 위로 들수록 값이 작아진다.
                z_offset = -lift * math.sin(math.pi * swing_progress)

            # y 방향 움직임은 필수는 아니지만, 3D IK에서 hip joint가 함께 움직이는지 보기 위해
            # 작은 좌우 sway를 옵션으로 둔다. 기본값은 매우 작다.
            y_offset = lateral_sway * math.sin(2.0 * math.pi * leg_phase)

            row[f"{leg_name}/leg_phase"] = float(leg_phase)
            row[f"{leg_name}/desired_contact"] = int(in_stance)
            row[f"{leg_name}/x_cmd_m"] = base_x + float(x_offset)
            row[f"{leg_name}/y_cmd_m"] = base_y + float(y_offset)
            row[f"{leg_name}/z_cmd_down_m"] = base_z + float(z_offset)

        rows.append(row)

    return pd.DataFrame(rows)


def solve_trot_ik(foot_targets: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """trot foot targets를 12D joint target으로 변환하고 검증한다."""
    out = foot_targets.copy()
    joint_columns: dict[str, np.ndarray] = {}

    all_errors = []
    all_reachable = []
    all_hard_limit_ok = []
    all_soft_limit_ok = []
    per_leg = {}

    for leg_name in LEG_ORDER:
        cfg = LEGS[leg_name]
        foot_x = out[f"{leg_name}/x_cmd_m"].to_numpy()
        foot_y = out[f"{leg_name}/y_cmd_m"].to_numpy()
        foot_z = out[f"{leg_name}/z_cmd_down_m"].to_numpy()

        q_hip, q_thigh, q_calf, reachable = ik_body_frame(leg_name, foot_x, foot_y, foot_z)
        fk_x, fk_y, fk_z = fk_body_frame(leg_name, q_hip, q_thigh, q_calf)
        error = np.sqrt(np.square(fk_x - foot_x) + np.square(fk_y - foot_y) + np.square(fk_z - foot_z))

        hard_limit_ok = (
            within_limits(q_hip, HIP_LIMIT)
            & within_limits(q_thigh, cfg["thigh_limits"])
            & within_limits(q_calf, CALF_LIMIT)
        )
        soft_limit_ok = (
            within_limits(q_hip, HIP_SOFT_LIMIT)
            & within_limits(q_thigh, cfg["thigh_soft_limits"])
            & within_limits(q_calf, CALF_SOFT_LIMIT)
        )

        out[f"{leg_name}/q_hip_rad"] = q_hip
        out[f"{leg_name}/q_thigh_rad"] = q_thigh
        out[f"{leg_name}/q_calf_rad"] = q_calf
        out[f"{leg_name}/x_fk_m"] = fk_x
        out[f"{leg_name}/y_fk_m"] = fk_y
        out[f"{leg_name}/z_fk_down_m"] = fk_z
        out[f"{leg_name}/fk_ik_error_m"] = error
        out[f"{leg_name}/reachable"] = reachable.astype(int)
        out[f"{leg_name}/hard_limit_ok"] = hard_limit_ok.astype(int)
        out[f"{leg_name}/soft_limit_ok"] = soft_limit_ok.astype(int)

        joint_columns[f"{leg_name}_hip_joint"] = q_hip
        joint_columns[f"{leg_name}_thigh_joint"] = q_thigh
        joint_columns[f"{leg_name}_calf_joint"] = q_calf

        all_errors.append(error)
        all_reachable.append(reachable)
        all_hard_limit_ok.append(hard_limit_ok)
        all_soft_limit_ok.append(soft_limit_ok)

        per_leg[leg_name] = {
            "desired_stance_ratio": float(out[f"{leg_name}/desired_contact"].mean()),
            "reachable_ratio": float(reachable.mean()),
            "hard_joint_limit_violation_ratio": float((~hard_limit_ok).mean()),
            "soft_joint_limit_violation_ratio": float((~soft_limit_ok).mean()),
            "max_fk_ik_position_error_m": float(np.nanmax(error)),
            "q_hip_min_rad": float(np.nanmin(q_hip)),
            "q_hip_max_rad": float(np.nanmax(q_hip)),
            "q_thigh_min_rad": float(np.nanmin(q_thigh)),
            "q_thigh_max_rad": float(np.nanmax(q_thigh)),
            "q_calf_min_rad": float(np.nanmin(q_calf)),
            "q_calf_max_rad": float(np.nanmax(q_calf)),
        }

    for joint in JOINT_ORDER:
        out[f"joint_target/{joint}"] = joint_columns[joint]

    contact = out[[f"{leg}/desired_contact" for leg in LEG_ORDER]].to_numpy(dtype=int)
    feet_in_contact = contact.sum(axis=1)
    fl, fr, rl, rr = [contact[:, index].astype(bool) for index in range(4)]
    diagonal_fl_rr_only = fl & rr & ~fr & ~rl
    diagonal_fr_rl_only = fr & rl & ~fl & ~rr

    joint_matrix = out[[f"joint_target/{joint}" for joint in JOINT_ORDER]].to_numpy()
    joint_steps = np.linalg.norm(np.diff(joint_matrix, axis=0), axis=1)
    error_values = np.concatenate(all_errors)
    reachable_values = np.concatenate(all_reachable)
    hard_limit_values = np.concatenate(all_hard_limit_ok)
    soft_limit_values = np.concatenate(all_soft_limit_ok)

    metrics = {
        "model": "simplified_go2_trot_gait_generator_plus_ik",
        "samples": int(len(out)),
        "joint_target_dimension": 12,
        "joint_order": JOINT_ORDER,
        "phase_offsets": {leg: LEGS[leg]["phase_offset"] for leg in LEG_ORDER},
        "global_reachable_ratio": float(reachable_values.mean()),
        "global_hard_joint_limit_violation_ratio": float((~hard_limit_values).mean()),
        "global_soft_joint_limit_violation_ratio": float((~soft_limit_values).mean()),
        "global_max_fk_ik_position_error_m": float(np.nanmax(error_values)),
        "global_mean_fk_ik_position_error_m": float(np.nanmean(error_values)),
        "mean_12d_joint_step_rad": float(np.nanmean(joint_steps)),
        "max_12d_joint_step_rad": float(np.nanmax(joint_steps)),
        "desired_mean_feet_in_contact": float(feet_in_contact.mean()),
        "desired_diagonal_only_support_ratio": float((diagonal_fl_rr_only | diagonal_fr_rl_only).mean()),
        "desired_fl_rr_only_support_ratio": float(diagonal_fl_rr_only.mean()),
        "desired_fr_rl_only_support_ratio": float(diagonal_fr_rl_only.mean()),
        "desired_four_feet_support_ratio": float((feet_in_contact == 4).mean()),
        "desired_no_feet_support_ratio": float((feet_in_contact == 0).mean()),
        "per_leg": per_leg,
    }
    return metrics, out


def plot_foot_targets_3d(solution: pd.DataFrame, output_dir: Path) -> None:
    """네 발의 trot foot target을 body frame 3D plot으로 저장한다."""
    fig = plt.figure(figsize=(9, 7))
    axis = fig.add_subplot(111, projection="3d")
    colors = {"FL": "tab:blue", "FR": "tab:orange", "RL": "tab:green", "RR": "tab:red"}

    for leg_name in LEG_ORDER:
        axis.plot(
            solution[f"{leg_name}/x_cmd_m"],
            solution[f"{leg_name}/y_cmd_m"],
            solution[f"{leg_name}/z_cmd_down_m"],
            color=colors[leg_name],
            linewidth=2.0,
            label=f"{leg_name} target",
        )

        stance = solution[f"{leg_name}/desired_contact"].to_numpy(dtype=bool)
        axis.scatter(
            solution.loc[stance, f"{leg_name}/x_cmd_m"],
            solution.loc[stance, f"{leg_name}/y_cmd_m"],
            solution.loc[stance, f"{leg_name}/z_cmd_down_m"],
            color=colors[leg_name],
            s=10,
            alpha=0.25,
        )

    axis.set_title("Go2 Trot Foot Targets in Body Frame")
    axis.set_xlabel("body x forward [m]")
    axis.set_ylabel("body y left [m]")
    axis.set_zlabel("body z down [m]")
    axis.view_init(elev=24, azim=-58)
    axis.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_dir / "go2_trot_foot_targets_3d.png", dpi=160)
    plt.close(fig)


def plot_contact_schedule(solution: pd.DataFrame, output_dir: Path) -> None:
    """desired contact schedule을 그림으로 저장한다."""
    contact = solution[[f"{leg}/desired_contact" for leg in LEG_ORDER]].to_numpy(dtype=int).T

    fig, axis = plt.subplots(figsize=(12, 3.8))
    image = axis.imshow(
        contact,
        aspect="auto",
        interpolation="nearest",
        cmap="Greens",
        extent=[solution["phase"].min(), solution["phase"].max(), len(LEG_ORDER) - 0.5, -0.5],
    )
    axis.set_yticks(range(len(LEG_ORDER)))
    axis.set_yticklabels(LEG_ORDER)
    axis.set_xlabel("normalized gait phase")
    axis.set_title("Trot Desired Contact Schedule")
    colorbar = fig.colorbar(image, ax=axis, ticks=[0, 1])
    colorbar.ax.set_yticklabels(["swing", "stance"])
    fig.tight_layout()
    fig.savefig(output_dir / "go2_trot_contact_schedule.png", dpi=160)
    plt.close(fig)


def plot_joint_targets(solution: pd.DataFrame, output_dir: Path) -> None:
    """IK 결과로 나온 12D joint target을 관절 그룹별로 plot한다."""
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    groups = [
        ("hip", ["FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint"]),
        ("thigh", ["FL_thigh_joint", "FR_thigh_joint", "RL_thigh_joint", "RR_thigh_joint"]),
        ("calf", ["FL_calf_joint", "FR_calf_joint", "RL_calf_joint", "RR_calf_joint"]),
    ]
    for axis, (name, joints) in zip(axes, groups):
        for joint in joints:
            axis.plot(solution["phase"], solution[f"joint_target/{joint}"], label=joint)
        axis.set_ylabel(f"{name} [rad]")
        axis.grid(True, alpha=0.3)
        axis.legend(ncol=2, fontsize=8)
    axes[-1].set_xlabel("normalized gait phase")
    fig.suptitle("Trot IK 12D Joint Targets")
    fig.tight_layout()
    fig.savefig(output_dir / "go2_trot_12d_joint_targets.png", dpi=160)
    plt.close(fig)


def plot_foot_height_and_contact(solution: pd.DataFrame, output_dir: Path) -> None:
    """foot height와 contact 상태를 함께 보여주는 plot을 저장한다."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

    for leg_name in LEG_ORDER:
        axes[0].plot(solution["phase"], solution[f"{leg_name}/z_cmd_down_m"], label=f"{leg_name} z_down")
        axes[1].step(
            solution["phase"],
            solution[f"{leg_name}/desired_contact"],
            where="post",
            label=f"{leg_name} contact",
        )

    axes[0].set_ylabel("foot z_down [m]")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(ncol=2, fontsize=8)
    axes[1].set_ylabel("desired contact")
    axes[1].set_xlabel("normalized gait phase")
    axes[1].set_yticks([0, 1])
    axes[1].set_yticklabels(["swing", "stance"])
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(ncol=2, fontsize=8)
    fig.suptitle("Trot Foot Height and Desired Contact")
    fig.tight_layout()
    fig.savefig(output_dir / "go2_trot_foot_height_contact.png", dpi=160)
    plt.close(fig)


def write_report(metrics: dict, output_dir: Path) -> None:
    """분석 결과를 txt report로 저장한다."""
    command = metrics["gait_command"]
    lines = [
        "Go2 trot gait generator + IK analysis",
        "",
        "Pipeline:",
        "trot phase -> stance/swing body-frame foot targets -> per-leg IK -> 12D joint target",
        "",
        "Gait command:",
        f"- samples: {metrics['samples']}",
        f"- stride: {command['stride_m']:.4f} m",
        f"- lift: {command['lift_m']:.4f} m",
        f"- duty factor: {command['duty_factor']:.4f}",
        f"- lateral sway: {command['lateral_sway_m']:.4f} m",
        "",
        "Trot phase offsets:",
        "- FL/RR: 0.0",
        "- FR/RL: 0.5",
        "",
        "Desired support pattern:",
        f"- mean feet in contact: {metrics['desired_mean_feet_in_contact']:.4f}",
        f"- diagonal-only support ratio: {metrics['desired_diagonal_only_support_ratio']:.4f}",
        f"- FL/RR only support ratio: {metrics['desired_fl_rr_only_support_ratio']:.4f}",
        f"- FR/RL only support ratio: {metrics['desired_fr_rl_only_support_ratio']:.4f}",
        f"- four-feet support ratio: {metrics['desired_four_feet_support_ratio']:.4f}",
        f"- no-feet support ratio: {metrics['desired_no_feet_support_ratio']:.4f}",
        "",
        "IK validation:",
        f"- global reachable ratio: {metrics['global_reachable_ratio']:.4f}",
        f"- global hard joint limit violation ratio: {metrics['global_hard_joint_limit_violation_ratio']:.4f}",
        f"- global soft joint limit violation ratio: {metrics['global_soft_joint_limit_violation_ratio']:.4f}",
        f"- global max FK/IK position error: {metrics['global_max_fk_ik_position_error_m'] * 1000.0:.6f} mm",
        f"- global mean FK/IK position error: {metrics['global_mean_fk_ik_position_error_m'] * 1000.0:.6f} mm",
        f"- mean 12D joint step: {metrics['mean_12d_joint_step_rad']:.6f} rad/sample",
        f"- max 12D joint step: {metrics['max_12d_joint_step_rad']:.6f} rad/sample",
        "",
        "Per-leg summary:",
    ]

    for leg_name, leg_metrics in metrics["per_leg"].items():
        lines.append(
            "- {leg}: stance {stance:.4f}, reachable {reach:.4f}, hard violation {hard:.4f}, "
            "soft violation {soft:.4f}, max error {err:.6f} mm".format(
                leg=leg_name,
                stance=leg_metrics["desired_stance_ratio"],
                reach=leg_metrics["reachable_ratio"],
                hard=leg_metrics["hard_joint_limit_violation_ratio"],
                soft=leg_metrics["soft_joint_limit_violation_ratio"],
                err=leg_metrics["max_fk_ik_position_error_m"] * 1000.0,
            )
        )

    lines.extend(
        [
            "",
            "Interpretation:",
            "- This is the first explicit gait-generator layer in the project.",
            "- The diagonal phase relation creates a trot-like desired support pattern.",
            "- IK converts each desired foot position into q_hip, q_thigh, and q_calf.",
            "- The 12D joint target is ordered to match the Isaac Lab Go2 joint order.",
            "- This result can later be compared against Isaac Lab rollout foot positions and contacts.",
        ]
    )
    (output_dir / "go2_trot_gait_ik_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Go2 trot gait foot targets and solve IK.")
    parser.add_argument("--output_dir", default="/home/lyj/walking_robot_ws/experiments/week04/trot_gait")
    parser.add_argument("--samples", type=int, default=240)
    parser.add_argument("--stride", type=float, default=0.08)
    parser.add_argument("--lift", type=float, default=0.035)
    parser.add_argument("--duty_factor", type=float, default=0.55)
    parser.add_argument("--lateral_sway", type=float, default=0.004)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    foot_targets = make_trot_foot_targets(
        samples=args.samples,
        stride=args.stride,
        lift=args.lift,
        duty_factor=args.duty_factor,
        lateral_sway=args.lateral_sway,
    )
    metrics, solution = solve_trot_ik(foot_targets)
    metrics["gait_command"] = {
        "stride_m": args.stride,
        "lift_m": args.lift,
        "duty_factor": args.duty_factor,
        "lateral_sway_m": args.lateral_sway,
    }

    solution.to_csv(output_dir / "go2_trot_gait_ik_timeseries.csv", index=False)
    (output_dir / "go2_trot_gait_ik_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    write_report(metrics, output_dir)
    plot_foot_targets_3d(solution, output_dir)
    plot_contact_schedule(solution, output_dir)
    plot_joint_targets(solution, output_dir)
    plot_foot_height_and_contact(solution, output_dir)

    print(f"[INFO] Wrote Go2 trot gait + IK analysis to: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
