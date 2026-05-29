import math
from typing import Optional

import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def yaw_from_quaternion(x: float, y: float, z: float, w: float) -> float:
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def wrap_pi(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


class GoalToCmdVelNode(Node):
    def __init__(self) -> None:
        super().__init__("goal_to_cmd_vel_node")

        self.declare_parameter("odom_topic", "/odom")
        self.declare_parameter("goal_topic", "/goal_pose")
        self.declare_parameter("cmd_vel_topic", "/cmd_vel")
        self.declare_parameter("control_rate_hz", 20.0)
        self.declare_parameter("goal_tolerance_m", 0.15)
        self.declare_parameter("yaw_tolerance_rad", 0.15)
        self.declare_parameter("max_linear_speed", 0.6)
        self.declare_parameter("max_lateral_speed", 0.3)
        self.declare_parameter("max_yaw_rate", 0.8)
        self.declare_parameter("linear_gain", 0.8)
        self.declare_parameter("lateral_gain", 0.8)
        self.declare_parameter("yaw_gain", 1.5)
        self.declare_parameter("smoothing_alpha", 0.25)

        odom_topic = self.get_parameter("odom_topic").value
        goal_topic = self.get_parameter("goal_topic").value
        cmd_vel_topic = self.get_parameter("cmd_vel_topic").value
        control_rate_hz = float(self.get_parameter("control_rate_hz").value)

        self._odom: Optional[Odometry] = None
        self._goal: Optional[PoseStamped] = None
        self._last_cmd = Twist()

        self._cmd_pub = self.create_publisher(Twist, cmd_vel_topic, 10)
        self.create_subscription(Odometry, odom_topic, self._on_odom, 10)
        self.create_subscription(PoseStamped, goal_topic, self._on_goal, 10)
        self.create_timer(1.0 / control_rate_hz, self._on_timer)

        self.get_logger().info(
            f"goal_to_cmd_vel_node started: odom={odom_topic}, goal={goal_topic}, cmd={cmd_vel_topic}"
        )

    def _on_odom(self, msg: Odometry) -> None:
        self._odom = msg

    def _on_goal(self, msg: PoseStamped) -> None:
        self._goal = msg

    def _on_timer(self) -> None:
        cmd = Twist()
        if self._odom is not None and self._goal is not None:
            cmd = self._compute_command(self._odom, self._goal)

        smoothed = self._smooth_command(cmd)
        self._last_cmd = smoothed
        self._cmd_pub.publish(smoothed)

    def _compute_command(self, odom: Odometry, goal: PoseStamped) -> Twist:
        pose = odom.pose.pose
        dx_world = goal.pose.position.x - pose.position.x
        dy_world = goal.pose.position.y - pose.position.y

        yaw = yaw_from_quaternion(
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w,
        )
        goal_yaw = yaw_from_quaternion(
            goal.pose.orientation.x,
            goal.pose.orientation.y,
            goal.pose.orientation.z,
            goal.pose.orientation.w,
        )

        cos_yaw = math.cos(yaw)
        sin_yaw = math.sin(yaw)
        dx_body = cos_yaw * dx_world + sin_yaw * dy_world
        dy_body = -sin_yaw * dx_world + cos_yaw * dy_world
        distance = math.hypot(dx_world, dy_world)
        yaw_error = wrap_pi(goal_yaw - yaw)

        cmd = Twist()
        if distance <= float(self.get_parameter("goal_tolerance_m").value):
            if abs(yaw_error) <= float(self.get_parameter("yaw_tolerance_rad").value):
                return cmd
            dx_body = 0.0
            dy_body = 0.0

        cmd.linear.x = clamp(
            float(self.get_parameter("linear_gain").value) * dx_body,
            -float(self.get_parameter("max_linear_speed").value),
            float(self.get_parameter("max_linear_speed").value),
        )
        cmd.linear.y = clamp(
            float(self.get_parameter("lateral_gain").value) * dy_body,
            -float(self.get_parameter("max_lateral_speed").value),
            float(self.get_parameter("max_lateral_speed").value),
        )
        cmd.angular.z = clamp(
            float(self.get_parameter("yaw_gain").value) * yaw_error,
            -float(self.get_parameter("max_yaw_rate").value),
            float(self.get_parameter("max_yaw_rate").value),
        )
        return cmd

    def _smooth_command(self, cmd: Twist) -> Twist:
        alpha = clamp(float(self.get_parameter("smoothing_alpha").value), 0.0, 1.0)
        smoothed = Twist()
        smoothed.linear.x = alpha * cmd.linear.x + (1.0 - alpha) * self._last_cmd.linear.x
        smoothed.linear.y = alpha * cmd.linear.y + (1.0 - alpha) * self._last_cmd.linear.y
        smoothed.angular.z = alpha * cmd.angular.z + (1.0 - alpha) * self._last_cmd.angular.z
        return smoothed


def main(args=None) -> None:
    rclpy.init(args=args)
    node = GoalToCmdVelNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()

