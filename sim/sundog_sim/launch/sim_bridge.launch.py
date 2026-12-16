"""
launch file for lap side files.

how to run for dummies:
    ros2 launch sundog_sim sim_bridge.launch.py
    ros2 launch sundog_sim sim_bridge.launch.py camera:=rover_chase
    ros2 launch sundog_sim sim_bridge.launch.py use_viewer:=false
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    use_viewer_arg = DeclareLaunchArgument(
        "use_viewer",
        default_value="true",
        description="Open interactive 3D MuJoCo viewer window (true/false)",
    )
    camera_arg = DeclareLaunchArgument(
        "camera",
        default_value="overview",
        description="Initial MuJoCo camera (overview or rover_chase)",
    )
    cmd_timeout_arg = DeclareLaunchArgument(
        "cmd_timeout",
        default_value="0.5",
        description="Watchdog timeout in seconds before zeroing wheel velocities",
    )

    sim_node = Node(
        package="sundog_sim",
        executable="mujoco_sim_node",
        name="mujoco_sim_node",
        output="screen",
        parameters=[
            {
                "use_viewer": ParameterValue(LaunchConfiguration("use_viewer"), value_type=bool),
                "camera": LaunchConfiguration("camera"),
                "cmd_timeout": ParameterValue(LaunchConfiguration("cmd_timeout"), value_type=float),
            }
        ],
    )

    return LaunchDescription([use_viewer_arg, camera_arg, cmd_timeout_arg, sim_node])