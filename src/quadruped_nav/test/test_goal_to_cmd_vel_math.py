import math

from quadruped_nav.goal_to_cmd_vel_node import clamp, wrap_pi


def test_clamp_limits_value():
    assert clamp(2.0, -1.0, 1.0) == 1.0
    assert clamp(-2.0, -1.0, 1.0) == -1.0
    assert clamp(0.5, -1.0, 1.0) == 0.5


def test_wrap_pi_normalizes_angle():
    assert math.isclose(wrap_pi(0.0), 0.0)
    assert math.isclose(wrap_pi(3.0 * math.pi), math.pi)
    assert math.isclose(wrap_pi(-3.0 * math.pi), -math.pi)

