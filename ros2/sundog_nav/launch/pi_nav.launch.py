"""Launch file for SunDog's Raspberry Pi 5 autonomous RL navigation node.

Usage:
    ros2 launch sundog_nav pi_nav.launch.py
    ros2 launch sundog_nav pi_nav.launch.py model_path:=/custom/path/policy_3d.onnx
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    default_params = os.path.join(
        get_package_share_directory("sundog_nav"),
        "config",
        "farm_layout.yaml",
    )

    model_path_arg = DeclareLaunchArgument(
        "model_path",
        default_value="",
        description="Optional override path to policy_3d.onnx (blank = package default)",
    )

    mission_node = Node(
        package="sundog_nav",
        executable="mission_rl_node",
        name="mission_rl_node",
        output="screen",
        parameters=[
            default_params,
            {"model_path": LaunchConfiguration("model_path")},
        ],
    )

    return LaunchDescription([model_path_arg, mission_node])