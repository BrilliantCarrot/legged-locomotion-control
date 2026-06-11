#!/usr/bin/env python3

"""Week 04 four-leg body-frame kinematics for the simplified Go2 model.

이 파일은 4주차 운동학 학습의 세 번째 단계다.

이전 단계에서는 한쪽 다리만 보았다.

    한 다리 foot target -> q_hip, q_thigh, q_calf

이번 파일에서는 그 구조를 네 다리 전체로 확장한다.

    네 다리 body-frame foot target
    -> 각 다리별 leg-frame target으로 변환
    -> 각 다리 IK
    -> Isaac Lab joint order에 맞춘 12D joint target

핵심 공부 포인트:

1. body frame과 leg frame을 구분한다.
2. 각 다리의 hip mount 위치를 body frame에 배치한다.
3. body-frame foot target에서 hip 위치를 빼서 leg-frame target을 만든다.
4. 각 다리에 같은 3D IK를 적용한다.
5. 네 다리 결과를 합쳐 12차원 joint target vector를 만든다.

아직 실제 Isaac Sim에 joint target을 넣는 단계는 아니다.
현재는 "수학적으로 foot trajectory를 joint trajectory로 바꾸는 단계"다.
"""

import argparse
import json
import math
import os
import sys
import types
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")


def _prefer_user_mpl_toolkits() -> None:
    """Matplotlib 3D plot이 깨지지 않게 mpl_toolkits 경로를 보정한다.

    이 프로젝트 환경에서는 matplotlib 본체는 ~/.local에서 import되는데,
    mpl_toolkits는 /usr/lib의 오래된 패키지가 먼저 잡힐 수 있다.
    그러면 Axes3D가 깨진다.

    이 함수는 matplotlib 본체와 같은 user-site의 mpl_toolkits를 먼저 쓰게 해서
    아래의 3D plot 코드가 정상 동작하도록 만든다.
    운동학 자체와는 관계없는, 로컬 Python 환경 보정 코드다.
    """
    py_version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    candidates = [
        Path.home() / ".local" / "lib" / py_version / "site-packages" / "mpl_toolkits",
        Path(sys.prefix) / "lib" / py_version / "site-packages" / "mpl_toolkits",
    ]
    for toolkit_path in candidates:
        if toolkit_path.is_dir():
            module = types.ModuleType("mpl_toolkits")
            module.__path__ = [str(toolkit_path)]
            module.__package__ = "mpl_toolkits"
            sys.modules["mpl_toolkits"] = module
            return


_prefer_user_mpl_toolkits()

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# -----------------------------
# 1. Go2 단순화 모델 파라미터
# -----------------------------
#
# 이 값들은 이번 운동학 실습에서 사용하는 단순화 모델의 길이 파라미터다.
# L1 = thigh link 길이, L2 = calf link 길이로 생각하면 된다.
# HIP_OFFSET_M은 hip joint 축에서 thigh/calf 평면까지의 좌우 offset이다.
THIGH_LENGTH_M = 0.213
CALF_LENGTH_M = 0.213
HIP_OFFSET_M = 0.0955

# body frame 기준 hip mount 위치를 만들기 위한 반쪽 길이/반쪽 폭이다.
# body frame 원점은 로봇 몸통 중심이라고 생각한다.
# x 양수는 전방, y 양수는 왼쪽, z_down 양수는 아래 방향이다.
BODY_HALF_LENGTH_M = 0.1934
BODY_HALF_HIP_WIDTH_M = 0.0465

# Isaac Lab metadata에서 확인한 hard joint limit이다.
# IK가 수학적으로 풀려도 이 범위를 벗어나면 실제 로봇에서는 사용할 수 없다.
HIP_LIMIT = (-1.0471998453140259, 1.0471998453140259)
FRONT_THIGH_LIMIT = (-1.5707999467849731, 3.4906997680664062)
REAR_THIGH_LIMIT = (-0.5235999226570129, 4.537899494171143)
CALF_LIMIT = (-2.7227001190185547, -0.8377599120140076)

# soft limit은 hard limit보다 약간 안쪽의 안전 영역이다.
# 실제 보행 제어에서는 hard limit 끝까지 쓰는 것보다 soft limit 안쪽에서 움직이는 편이 안전하다.
HIP_SOFT_LIMIT = (-0.9424798488616943, 0.9424798488616943)
FRONT_THIGH_SOFT_LIMIT = (-1.3177247047424316, 3.2376246452331543)
REAR_THIGH_SOFT_LIMIT = (-0.2705249786376953, 4.284824371337891)
CALF_SOFT_LIMIT = (-2.628453016281128, -0.9320070147514343)


# -----------------------------
# 2. 네 다리 설정
# -----------------------------
#
# FL: Front Left, FR: Front Right, RL: Rear Left, RR: Rear Right
#
# side_sign:
#   왼쪽 다리는 +1, 오른쪽 다리는 -1이다.
#   hip lateral offset의 부호를 결정한다.
#
# hip_body_pos:
#   body frame 기준 hip mount 위치다.
#   예를 들어 FL은 몸통 중심보다 앞쪽(+x), 왼쪽(+y)에 있다.
#
# default_q:
#   Isaac Lab Go2 기본 자세의 joint angle이다.
#   순서는 (q_hip, q_thigh, q_calf)이다.
#
# phase_offset:
#   여기서는 간단한 trot-like foot trajectory를 만들기 위해 넣었다.
#   FL/RR은 같은 phase, FR/RL은 0.5만큼 반대 phase로 둔다.
LEGS = {
    "FL": {
        "side_sign": 1.0,
        "hip_body_pos": (BODY_HALF_LENGTH_M, BODY_HALF_HIP_WIDTH_M, 0.0),
        "default_q": (0.10000000149011612, 0.800000011920929, -1.5),
        "thigh_limits": FRONT_THIGH_LIMIT,
        "thigh_soft_limits": FRONT_THIGH_SOFT_LIMIT,
        "phase_offset": 0.0,
    },
    "FR": {
        "side_sign": -1.0,
        "hip_body_pos": (BODY_HALF_LENGTH_M, -BODY_HALF_HIP_WIDTH_M, 0.0),
        "default_q": (-0.10000000149011612, 0.800000011920929, -1.5),
        "thigh_limits": FRONT_THIGH_LIMIT,
        "thigh_soft_limits": FRONT_THIGH_SOFT_LIMIT,
        "phase_offset": 0.5,
    },
    "RL": {
        "side_sign": 1.0,
        "hip_body_pos": (-BODY_HALF_LENGTH_M, BODY_HALF_HIP_WIDTH_M, 0.0),
        "default_q": (0.10000000149011612, 1.0, -1.5),
        "thigh_limits": REAR_THIGH_LIMIT,
        "thigh_soft_limits": REAR_THIGH_SOFT_LIMIT,
        "phase_offset": 0.5,
    },
    "RR": {
        "side_sign": -1.0,
        "hip_body_pos": (-BODY_HALF_LENGTH_M, -BODY_HALF_HIP_WIDTH_M, 0.0),
        "default_q": (-0.10000000149011612, 1.0, -1.5),
        "thigh_limits": REAR_THIGH_LIMIT,
        "thigh_soft_limits": REAR_THIGH_SOFT_LIMIT,
        "phase_offset": 0.0,
    },
}

# Isaac Lab Go2 policy/action에서 쓰는 joint order와 맞춘다.
# 이 순서를 맞추는 이유:
#   나중에 IK 결과를 실제 action 또는 joint target으로 넘길 때
#   joint 순서가 틀리면 엉뚱한 관절이 움직인다.
#
# 현재 순서:
#   hip 4개 -> thigh 4개 -> calf 4개
JOINT_ORDER = [
    "FL_hip_joint",
    "FR_hip_joint",
    "RL_hip_joint",
    "RR_hip_joint",
    "FL_thigh_joint",
    "FR_thigh_joint",
    "RL_thigh_joint",
    "RR_thigh_joint",
    "FL_calf_joint",
    "FR_calf_joint",
    "RL_calf_joint",
    "RR_calf_joint",
]


def fk_planar(q_thigh: np.ndarray, q_calf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """2D thigh/calf forward kinematics.

    입력:
        q_thigh: 허벅지 관절각
        q_calf: 종아리/무릎 관절각

    출력:
        x: 전방 방향 foot 위치
        z_plane: hip 회전 전, sagittal plane에서 아래 방향으로 뻗은 길이

    수식:
        x = L1 sin(q_thigh) + L2 sin(q_thigh + q_calf)
        z = L1 cos(q_thigh) + L2 cos(q_thigh + q_calf)

    이 함수는 아직 hip 좌우 관절을 고려하지 않는다.
    thigh/calf 두 링크만 있는 2D 다리라고 생각하면 된다.
    """
    x = THIGH_LENGTH_M * np.sin(q_thigh) + CALF_LENGTH_M * np.sin(q_thigh + q_calf)
    z_plane = THIGH_LENGTH_M * np.cos(q_thigh) + CALF_LENGTH_M * np.cos(q_thigh + q_calf)
    return x, z_plane


def ik_planar(x: np.ndarray, z_plane: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """2D thigh/calf inverse kinematics.

    입력:
        x: 원하는 전방 foot 위치
        z_plane: 원하는 아래 방향 foot 위치

    출력:
        q_thigh, q_calf, reachable

    핵심 아이디어:
        hip-thigh joint, knee/calf joint, foot이 삼각형을 만든다.
        이 삼각형에서 cosine law를 사용해 q_calf를 먼저 구한다.
        그 다음 foot 방향각과 보정각을 사용해 q_thigh를 구한다.

    reachable:
        cos(q_calf)가 [-1, 1] 안에 있으면 실제 각도가 존재한다.
        이 범위를 벗어나면 다리 길이로 닿을 수 없는 foot target이다.
    """
    r2 = np.square(x) + np.square(z_plane)

    # cosine law:
    # cos(q_calf) = (r^2 - L1^2 - L2^2) / (2 L1 L2)
    cos_q_calf = (r2 - THIGH_LENGTH_M**2 - CALF_LENGTH_M**2) / (2.0 * THIGH_LENGTH_M * CALF_LENGTH_M)
    reachable = (cos_q_calf >= -1.0) & (cos_q_calf <= 1.0)

    # Go2 기본 자세는 calf joint가 음수 방향으로 접힌 형태다.
    # 그래서 q_calf branch를 -acos(...)로 선택한다.
    q_calf = -np.arccos(np.clip(cos_q_calf, -1.0, 1.0))

    # phi는 hip에서 foot target을 바라보는 방향각이다.
    phi = np.arctan2(x, z_plane)

    # correction은 두 번째 링크(calf)가 접혀 있기 때문에 생기는 보정각이다.
    # q_thigh = 전체 foot 방향각 - 링크 접힘 보정각
    correction = np.arctan2(CALF_LENGTH_M * np.sin(q_calf), THIGH_LENGTH_M + CALF_LENGTH_M * np.cos(q_calf))
    q_thigh = phi - correction

    # 도달 불가능한 target은 NaN으로 표시한다.
    # 이렇게 해두면 뒤에서 평균/최댓값 계산이나 plot을 볼 때 실패 지점을 구분할 수 있다.
    q_thigh = np.where(reachable, q_thigh, np.nan)
    q_calf = np.where(reachable, q_calf, np.nan)
    return q_thigh, q_calf, reachable


def fk_leg_frame(
    q_hip: np.ndarray,
    q_thigh: np.ndarray,
    q_calf: np.ndarray,
    side_sign: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """한 다리의 leg frame 기준 3D FK.

    이 함수는 한쪽 다리만 본다.
    아직 body frame의 hip mount 위치는 더하지 않는다.

    흐름:
        1. thigh/calf로 2D 평면에서 x, z_plane을 계산한다.
        2. hip joint가 z_plane과 hip lateral offset을 y-z_down 평면에서 회전시킨다.

    side_sign:
        왼쪽 다리 +1, 오른쪽 다리 -1.
        같은 q_hip이라도 왼쪽/오른쪽 다리의 lateral offset 부호가 다르기 때문이다.
    """
    x, z_plane = fk_planar(q_thigh, q_calf)

    # lateral_offset은 hip joint에서 다리 평면까지의 좌우 거리다.
    # 왼쪽 다리는 +, 오른쪽 다리는 -로 둔다.
    lateral_offset = side_sign * HIP_OFFSET_M

    # hip joint는 y-z_down 평면에서 회전한다고 볼 수 있다.
    # 이 두 줄이 2D leg를 3D leg로 확장하는 핵심이다.
    y = lateral_offset * np.cos(q_hip) - z_plane * np.sin(q_hip)
    z_down = lateral_offset * np.sin(q_hip) + z_plane * np.cos(q_hip)
    return x, y, z_down


def ik_leg_frame(
    x: np.ndarray,
    y: np.ndarray,
    z_down: np.ndarray,
    side_sign: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """한 다리의 leg frame 기준 3D IK.

    입력은 leg frame 기준 foot target이다.
    즉 이미 body-frame foot target에서 hip mount position을 뺀 상태여야 한다.

    풀이 순서:
        1. y-z_down 평면에서 hip 회전에 해당하는 q_hip을 계산한다.
        2. hip 회전을 제거하면 남는 것은 x-z_plane 2D IK 문제다.
        3. ik_planar()로 q_thigh, q_calf를 계산한다.
    """
    lateral_offset = side_sign * HIP_OFFSET_M

    # y-z_down 평면에서 foot target까지의 거리 제곱이다.
    # 이 거리에는 hip lateral offset과 z_plane 성분이 함께 들어 있다.
    yz_radius_sq = np.square(y) + np.square(z_down)

    # hip lateral offset d를 제외하면 thigh/calf 평면의 z_plane 길이가 남는다.
    # z_plane^2 = rho^2 - d^2
    z_plane_sq = yz_radius_sq - HIP_OFFSET_M**2
    hip_reachable = z_plane_sq >= 0.0
    z_plane = np.sqrt(np.maximum(z_plane_sq, 0.0))

    # target_angle: y-z_down 평면에서 실제 foot target의 방향각
    # base_angle: lateral offset과 z_plane으로 만들어지는 기준 방향각
    # 두 각의 차이가 q_hip이다.
    target_angle = np.arctan2(z_down, y)
    base_angle = np.arctan2(z_plane, lateral_offset)
    q_hip = target_angle - base_angle

    # atan2(sin, cos)는 각도를 [-pi, pi] 범위로 정규화하는 관용적 방법이다.
    q_hip = np.arctan2(np.sin(q_hip), np.cos(q_hip))
    q_hip = np.where(hip_reachable, q_hip, np.nan)

    # q_hip을 분리하고 나면 남는 문제는 x-z_plane 2D IK다.
    q_thigh, q_calf, planar_reachable = ik_planar(x, z_plane)
    reachable = hip_reachable & planar_reachable
    q_hip = np.where(reachable, q_hip, np.nan)
    q_thigh = np.where(reachable, q_thigh, np.nan)
    q_calf = np.where(reachable, q_calf, np.nan)
    return q_hip, q_thigh, q_calf, reachable


def fk_body_frame(
    leg_name: str,
    q_hip: np.ndarray,
    q_thigh: np.ndarray,
    q_calf: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """body frame 기준 FK.

    fk_leg_frame()은 hip mount를 원점으로 보는 leg frame 결과를 낸다.
    body frame에서의 foot position을 얻으려면 여기에 hip mount position을 더해야 한다.

    공식:
        p_foot_body = p_hip_body + p_foot_leg
    """
    cfg = LEGS[leg_name]
    leg_x, leg_y, leg_z = fk_leg_frame(q_hip, q_thigh, q_calf, cfg["side_sign"])
    hip_x, hip_y, hip_z = cfg["hip_body_pos"]
    return hip_x + leg_x, hip_y + leg_y, hip_z + leg_z


def ik_body_frame(
    leg_name: str,
    foot_x: np.ndarray,
    foot_y: np.ndarray,
    foot_z_down: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """body frame 기준 foot target을 해당 다리의 IK로 푼다.

    IK는 leg frame 기준으로 풀어야 한다.
    그래서 먼저 body-frame foot target에서 body-frame hip position을 뺀다.

    공식:
        p_foot_leg = p_foot_body - p_hip_body

    그 다음 ik_leg_frame()을 호출한다.
    """
    cfg = LEGS[leg_name]
    hip_x, hip_y, hip_z = cfg["hip_body_pos"]
    return ik_leg_frame(foot_x - hip_x, foot_y - hip_y, foot_z_down - hip_z, cfg["side_sign"])


def within_limits(q: np.ndarray, limits: tuple[float, float]) -> np.ndarray:
    """관절각 q가 limits 안에 있는지 True/False로 반환한다."""
    return (q >= limits[0]) & (q <= limits[1])


def default_body_feet() -> dict[str, tuple[float, float, float]]:
    """각 다리의 기본 관절각에서 body-frame foot position을 계산한다.

    이 값은 foot trajectory의 중심점으로 사용된다.
    즉 발을 완전히 새로운 위치에서 움직이는 것이 아니라,
    Go2 기본 standing pose 주변에서 작은 swing trajectory를 만든다.
    """
    feet = {}
    for leg_name, cfg in LEGS.items():
        q_hip, q_thigh, q_calf = cfg["default_q"]
        x, y, z = fk_body_frame(leg_name, np.array(q_hip), np.array(q_thigh), np.array(q_calf))
        feet[leg_name] = (float(x), float(y), float(z))
    return feet


def make_four_leg_trajectory(samples: int, stride: float, lift: float, lateral_sway: float) -> pd.DataFrame:
    """네 다리의 body-frame foot target trajectory를 만든다.

    이 함수는 아직 동역학이나 접촉을 고려하지 않는다.
    순수하게 "각 발을 어디로 보내고 싶은가"라는 geometric target만 만든다.

    phase_offset으로 간단한 trot-like 패턴을 만든다.

        FL, RR: phase_offset = 0.0
        FR, RL: phase_offset = 0.5

    따라서 FL/RR이 같은 위상, FR/RL이 반대 위상이다.
    이것이 trot gait의 대각선 다리쌍 개념과 연결된다.

    stride:
        x 방향 앞뒤 움직임 크기

    lift:
        swing 중 발을 들어올리는 높이
        z_down 좌표에서는 위로 올릴수록 값이 작아진다.

    lateral_sway:
        y 방향 작은 좌우 움직임
    """
    default_feet = default_body_feet()
    base_phase = np.linspace(0.0, 1.0, samples, endpoint=False)
    rows = []
    for index, phase in enumerate(base_phase):
        row = {"sample": index, "phase": phase}
        for leg_name, cfg in LEGS.items():
            # 각 다리 phase를 따로 만든다.
            # 0.5 offset은 한 주기의 절반만큼 늦게/빠르게 움직인다는 뜻이다.
            leg_phase = (phase + cfg["phase_offset"]) % 1.0

            # sin이 양수인 구간만 swing으로 보고 발을 들어올린다.
            # sin이 음수인 구간은 stance처럼 발 높이를 기본값으로 유지한다.
            swing = max(0.0, math.sin(2.0 * math.pi * leg_phase))
            foot_x, foot_y, foot_z = default_feet[leg_name]

            # x는 앞뒤 이동, y는 작은 좌우 흔들림, z_down은 swing 중 위로 들어올림.
            row[f"{leg_name}/x_cmd_m"] = foot_x + 0.5 * stride * math.sin(2.0 * math.pi * leg_phase)
            row[f"{leg_name}/y_cmd_m"] = foot_y + lateral_sway * math.sin(4.0 * math.pi * leg_phase)
            row[f"{leg_name}/z_cmd_down_m"] = foot_z - lift * swing
        rows.append(row)
    return pd.DataFrame(rows)


def analyze_four_leg_trajectory(trajectory: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """네 다리 foot trajectory를 IK로 12D joint trajectory로 변환하고 검증한다.

    이 함수가 이 파일의 핵심이다.

    수행하는 일:
        1. 각 다리의 body-frame foot target을 읽는다.
        2. ik_body_frame()으로 q_hip, q_thigh, q_calf를 계산한다.
        3. 계산된 q를 다시 fk_body_frame()에 넣어 foot 위치가 복원되는지 확인한다.
        4. joint limit 위반 여부를 확인한다.
        5. 네 다리 결과를 Isaac Lab joint order에 맞춰 12D vector로 정렬한다.

    결과:
        metrics: 요약 수치
        out: 시간별 foot target, IK 결과, FK 검증 결과, 12D joint target이 담긴 DataFrame
    """
    out = trajectory.copy()

    # joint_columns에는 나중에 12D joint target을 만들기 위한 각 joint별 배열을 저장한다.
    joint_columns: dict[str, np.ndarray] = {}

    # 전체 지표를 계산하기 위해 각 다리의 error/reachable/limit 결과를 모은다.
    all_errors = []
    all_reachable = []
    all_hard_limit_ok = []
    all_soft_limit_ok = []
    per_leg = {}

    for leg_name, cfg in LEGS.items():
        # 1. body-frame foot target을 읽는다.
        foot_x = out[f"{leg_name}/x_cmd_m"].to_numpy()
        foot_y = out[f"{leg_name}/y_cmd_m"].to_numpy()
        foot_z = out[f"{leg_name}/z_cmd_down_m"].to_numpy()

        # 2. body-frame target을 해당 다리 IK로 풀어 joint angle을 얻는다.
        q_hip, q_thigh, q_calf, reachable = ik_body_frame(leg_name, foot_x, foot_y, foot_z)

        # 3. IK 결과를 다시 FK에 넣어서 원래 foot target이 복원되는지 확인한다.
        # 이것이 FK/IK round-trip 검증이다.
        fk_x, fk_y, fk_z = fk_body_frame(leg_name, q_hip, q_thigh, q_calf)
        error = np.sqrt(np.square(fk_x - foot_x) + np.square(fk_y - foot_y) + np.square(fk_z - foot_z))

        # 4. hard limit과 soft limit을 각각 확인한다.
        # front leg와 rear leg는 thigh limit이 다르므로 cfg에서 다리별 limit을 가져온다.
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

        # DataFrame에 다리별 IK 결과와 FK 검증 결과를 저장한다.
        # 나중에 CSV를 열어보면 각 phase에서 어떤 관절각이 나왔는지 확인할 수 있다.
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

        # 5. 12D joint target을 만들기 위해 joint 이름별로 저장한다.
        joint_columns[f"{leg_name}_hip_joint"] = q_hip
        joint_columns[f"{leg_name}_thigh_joint"] = q_thigh
        joint_columns[f"{leg_name}_calf_joint"] = q_calf

        # 전체 통계를 위해 모은다.
        all_errors.append(error)
        all_reachable.append(reachable)
        all_hard_limit_ok.append(hard_limit_ok)
        all_soft_limit_ok.append(soft_limit_ok)

        # 다리별 요약 지표.
        # 면접/포트폴리오에서는 reachable ratio, limit violation, FK/IK error를 설명하면 좋다.
        per_leg[leg_name] = {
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

    # Isaac Lab joint order에 맞춰 12D joint target column을 만든다.
    # 이 순서가 실제 제어 명령과 맞아야 한다.
    for joint in JOINT_ORDER:
        out[f"joint_target/{joint}"] = joint_columns[joint]

    # 전체 지표 계산.
    error_values = np.concatenate(all_errors)
    reachable_values = np.concatenate(all_reachable)
    hard_limit_values = np.concatenate(all_hard_limit_ok)
    soft_limit_values = np.concatenate(all_soft_limit_ok)

    # joint_matrix shape:
    #   [samples, 12]
    # 각 row가 한 시점의 12D joint target이다.
    joint_matrix = out[[f"joint_target/{joint}" for joint in JOINT_ORDER]].to_numpy()

    # 인접 sample 사이의 12D joint target 변화량이다.
    # 값이 너무 크면 joint trajectory가 거칠다는 뜻이다.
    joint_steps = np.linalg.norm(np.diff(joint_matrix, axis=0), axis=1)

    default_feet = {
        leg_name: {"x_m": pos[0], "y_m": pos[1], "z_down_m": pos[2]}
        for leg_name, pos in default_body_feet().items()
    }
    metrics = {
        "model": "simplified_body_frame_four_leg_go2_kinematics",
        "samples": int(len(out)),
        "joint_target_dimension": 12,
        "joint_order": JOINT_ORDER,
        "hip_body_positions_m": {leg: list(cfg["hip_body_pos"]) for leg, cfg in LEGS.items()},
        "default_body_foot_positions_m": default_feet,
        "global_reachable_ratio": float(reachable_values.mean()),
        "global_hard_joint_limit_violation_ratio": float((~hard_limit_values).mean()),
        "global_soft_joint_limit_violation_ratio": float((~soft_limit_values).mean()),
        "global_max_fk_ik_position_error_m": float(np.nanmax(error_values)),
        "global_mean_fk_ik_position_error_m": float(np.nanmean(error_values)),
        "mean_12d_joint_step_rad": float(np.nanmean(joint_steps)),
        "max_12d_joint_step_rad": float(np.nanmax(joint_steps)),
        "per_leg": per_leg,
    }
    return metrics, out


def plot_body_frame_feet(solution: pd.DataFrame, metrics: dict, output_dir: Path) -> None:
    """네 다리 body-frame foot target을 3D로 시각화한다.

    plot에서 볼 것:
        - 각 색 선: 각 발의 target trajectory
        - 색 점: 각 발의 default foot position
        - 검은 x: body frame 기준 hip mount 위치

    이 그림을 보면 네 발이 몸통 기준 어디에서 움직이는지 직관적으로 볼 수 있다.
    """
    fig = plt.figure(figsize=(9, 7))
    axis = fig.add_subplot(111, projection="3d")
    colors = {"FL": "tab:blue", "FR": "tab:orange", "RL": "tab:green", "RR": "tab:red"}
    for leg_name, color in colors.items():
        axis.plot(
            solution[f"{leg_name}/x_cmd_m"],
            solution[f"{leg_name}/y_cmd_m"],
            solution[f"{leg_name}/z_cmd_down_m"],
            color=color,
            linewidth=2.0,
            label=f"{leg_name} foot target",
        )
        default_pos = metrics["default_body_foot_positions_m"][leg_name]
        axis.scatter(
            [default_pos["x_m"]],
            [default_pos["y_m"]],
            [default_pos["z_down_m"]],
            color=color,
            s=45,
            marker="o",
        )

    hip_positions = metrics["hip_body_positions_m"]
    axis.scatter(
        [pos[0] for pos in hip_positions.values()],
        [pos[1] for pos in hip_positions.values()],
        [pos[2] for pos in hip_positions.values()],
        color="black",
        s=50,
        marker="x",
        label="hip mounts",
    )
    axis.set_title("Go2 Four-Leg Body-Frame Foot Targets")
    axis.set_xlabel("body x forward [m]")
    axis.set_ylabel("body y left [m]")
    axis.set_zlabel("body z down [m]")
    axis.view_init(elev=24, azim=-58)
    axis.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_dir / "go2_four_leg_body_frame_targets.png", dpi=160)
    plt.close(fig)


def plot_12d_joint_targets(solution: pd.DataFrame, output_dir: Path) -> None:
    """IK 결과로 만들어진 12D joint target을 관절 그룹별로 plot한다.

    위에서부터:
        hip 4개
        thigh 4개
        calf 4개

    이 그림을 보면 foot trajectory가 실제로 어떤 joint trajectory로 변환됐는지 알 수 있다.
    """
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
    fig.suptitle("Four-Leg IK 12D Joint Targets")
    fig.tight_layout()
    fig.savefig(output_dir / "go2_four_leg_12d_joint_targets.png", dpi=160)
    plt.close(fig)


def write_report(metrics: dict, output_dir: Path) -> None:
    """분석 결과를 사람이 읽기 쉬운 txt report로 저장한다."""
    lines = [
        "Go2 four-leg body-frame kinematics analysis",
        "",
        "Model scope:",
        "- This is a simplified body-frame kinematics model.",
        "- It places FL/FR/RL/RR hip mount positions in the body frame.",
        "- Each leg uses the 3-DOF hip/thigh/calf IK model from the previous step.",
        "- The output is a 12D joint target vector in Isaac Lab joint order.",
        "",
        "Hip body positions [m]:",
    ]
    for leg, pos in metrics["hip_body_positions_m"].items():
        lines.append(f"- {leg}: x={pos[0]:.4f}, y={pos[1]:.4f}, z_down={pos[2]:.4f}")

    lines.extend(
        [
            "",
            "Default body-frame foot positions [m]:",
        ]
    )
    for leg, pos in metrics["default_body_foot_positions_m"].items():
        lines.append(f"- {leg}: x={pos['x_m']:.4f}, y={pos['y_m']:.4f}, z_down={pos['z_down_m']:.4f}")

    lines.extend(
        [
            "",
            "Overall:",
            f"- samples: {metrics['samples']}",
            f"- joint target dimension: {metrics['joint_target_dimension']}",
            f"- global reachable ratio: {metrics['global_reachable_ratio']:.4f}",
            f"- global hard joint limit violation ratio: {metrics['global_hard_joint_limit_violation_ratio']:.4f}",
            f"- global soft joint limit violation ratio: {metrics['global_soft_joint_limit_violation_ratio']:.4f}",
            f"- global max FK/IK position error: {metrics['global_max_fk_ik_position_error_m'] * 1000.0:.6f} mm",
            f"- global mean FK/IK position error: {metrics['global_mean_fk_ik_position_error_m'] * 1000.0:.6f} mm",
            f"- mean 12D joint step: {metrics['mean_12d_joint_step_rad']:.6f} rad/sample",
            f"- max 12D joint step: {metrics['max_12d_joint_step_rad']:.6f} rad/sample",
            "",
            "Joint order:",
            ", ".join(metrics["joint_order"]),
            "",
            "Per-leg summary:",
        ]
    )
    for leg, leg_metrics in metrics["per_leg"].items():
        lines.append(
            "- {leg}: reachable {reach:.4f}, hard violation {hard:.4f}, soft violation {soft:.4f}, "
            "max error {err:.6f} mm".format(
                leg=leg,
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
            "- This step connects single-leg IK to a full quadruped joint target vector.",
            "- A body-frame foot target for each leg can now be converted into 12 joint targets.",
            "- This is the direct preparation step for a trot gait generator plus IK controller.",
        ]
    )
    (output_dir / "go2_four_leg_kinematics_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    """CLI entry point.

    실행 예:
        python3 scripts/analyze_go2_four_leg_kinematics.py

    옵션으로 stride/lift/lateral_sway를 바꾸면 foot trajectory가 달라지고,
    그에 따라 IK로 생성되는 12D joint target도 달라진다.
    """
    parser = argparse.ArgumentParser(description="Analyze simplified Go2 four-leg body-frame kinematics.")
    parser.add_argument("--output_dir", default="/home/lyj/walking_robot_ws/experiments/week04")
    parser.add_argument("--samples", type=int, default=240)
    parser.add_argument("--stride", type=float, default=0.08)
    parser.add_argument("--lift", type=float, default=0.035)
    parser.add_argument("--lateral_sway", type=float, default=0.010)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    trajectory = make_four_leg_trajectory(args.samples, args.stride, args.lift, args.lateral_sway)
    metrics, solution = analyze_four_leg_trajectory(trajectory)
    metrics["trajectory_command"] = {
        "stride_m": args.stride,
        "lift_m": args.lift,
        "lateral_sway_m": args.lateral_sway,
        "phase_offsets": {leg: cfg["phase_offset"] for leg, cfg in LEGS.items()},
    }

    solution.to_csv(output_dir / "go2_four_leg_kinematics_timeseries.csv", index=False)
    (output_dir / "go2_four_leg_kinematics_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    write_report(metrics, output_dir)
    plot_body_frame_feet(solution, metrics, output_dir)
    plot_12d_joint_targets(solution, output_dir)

    print(f"[INFO] Wrote Go2 four-leg kinematics analysis to: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
