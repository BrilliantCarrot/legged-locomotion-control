#!/usr/bin/env python3

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory("quadruped_nav")
    config_path = os.path.join(pkg_share, "config", "goal_to_cmd_vel.yaml")

    return LaunchDescription(
        [
            Node(
                package="quadruped_nav",
                executable="goal_to_cmd_vel_node",
                name="goal_to_cmd_vel_node",
                output="screen",
                parameters=[config_path],
            ),
        ]
    )

