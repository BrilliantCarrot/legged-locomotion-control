#!/usr/bin/env python3

"""Simple 1-DOF PD actuator simulation for Week 03 control study."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import pandas as pd


def simulate(
    kp: float,
    kd: float,
    q_target: float,
    q0: float,
    qd0: float,
    inertia: float,
    effort_limit: float,
    dt: float,
    duration: float,
) -> pd.DataFrame:
    q = q0
    qd = qd0
    rows = []
    steps = int(duration / dt)
    for step in range(steps + 1):
        t = step * dt
        error = q_target - q
        torque_raw = kp * error - kd * qd
        torque = max(-effort_limit, min(effort_limit, torque_raw))
        qdd = torque / inertia
        rows.append(
            {
                "step": step,
                "time_s": t,
                "q_target_rad": q_target,
                "q_rad": q,
                "qdot_rad_s": qd,
                "position_error_rad": error,
                "torque_raw_nm": torque_raw,
                "torque_applied_nm": torque,
                "torque_saturated": int(abs(torque_raw) > effort_limit),
            }
        )
        qd += qdd * dt
        q += qd * dt
    return pd.DataFrame(rows)


def plot_result(df: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    axes[0].plot(df["time_s"], df["q_target_rad"], label="target", linestyle="--")
    axes[0].plot(df["time_s"], df["q_rad"], label="actual")
    axes[0].set_ylabel("position [rad]")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(df["time_s"], df["qdot_rad_s"], color="tab:green")
    axes[1].set_ylabel("velocity [rad/s]")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(df["time_s"], df["torque_raw_nm"], label="raw")
    axes[2].plot(df["time_s"], df["torque_applied_nm"], label="applied", alpha=0.8)
    axes[2].set_ylabel("torque [Nm]")
    axes[2].set_xlabel("time [s]")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    fig.suptitle("1-DOF PD Control Example")
    fig.tight_layout()
    fig.savefig(output_dir / "one_dof_pd_response.png", dpi=160)
    plt.close(fig)


def write_report(df: pd.DataFrame, args: argparse.Namespace, output_dir: Path) -> None:
    metrics = {
        "kp": args.kp,
        "kd": args.kd,
        "q_target_rad": args.q_target,
        "q0_rad": args.q0,
        "inertia": args.inertia,
        "effort_limit_nm": args.effort_limit,
        "dt": args.dt,
        "duration_s": args.duration,
        "final_position_error_rad": float(df["position_error_rad"].iloc[-1]),
        "max_abs_position_error_rad": float(df["position_error_rad"].abs().max()),
        "max_abs_raw_torque_nm": float(df["torque_raw_nm"].abs().max()),
        "max_abs_applied_torque_nm": float(df["torque_applied_nm"].abs().max()),
        "saturation_ratio": float(df["torque_saturated"].mean()),
    }
    (output_dir / "one_dof_pd_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    lines = [
        "1-DOF PD control example",
        "",
        "Equation:",
        "torque = Kp * (q_target - q) - Kd * qdot",
        "",
        f"Kp: {args.kp}",
        f"Kd: {args.kd}",
        f"Target position: {args.q_target} rad",
        f"Effort limit: {args.effort_limit} Nm",
        "",
        f"Final position error: {metrics['final_position_error_rad']:.4f} rad",
        f"Max abs position error: {metrics['max_abs_position_error_rad']:.4f} rad",
        f"Max abs raw torque: {metrics['max_abs_raw_torque_nm']:.4f} Nm",
        f"Saturation ratio: {metrics['saturation_ratio']:.4f}",
    ]
    (output_dir / "one_dof_pd_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Simulate a simple one-joint PD controller.")
    parser.add_argument("--output_dir", default="/home/lyj/walking_robot_ws/experiments/week03/one_dof_pd")
    parser.add_argument("--kp", type=float, default=25.0)
    parser.add_argument("--kd", type=float, default=0.5)
    parser.add_argument("--q_target", type=float, default=0.5)
    parser.add_argument("--q0", type=float, default=0.0)
    parser.add_argument("--qd0", type=float, default=0.0)
    parser.add_argument("--inertia", type=float, default=1.0)
    parser.add_argument("--effort_limit", type=float, default=23.5)
    parser.add_argument("--dt", type=float, default=0.002)
    parser.add_argument("--duration", type=float, default=2.0)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = simulate(
        kp=args.kp,
        kd=args.kd,
        q_target=args.q_target,
        q0=args.q0,
        qd0=args.qd0,
        inertia=args.inertia,
        effort_limit=args.effort_limit,
        dt=args.dt,
        duration=args.duration,
    )
    df.to_csv(output_dir / "one_dof_pd_timeseries.csv", index=False)
    plot_result(df, output_dir)
    write_report(df, args, output_dir)
    print(f"[INFO] Wrote 1-DOF PD example to: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
