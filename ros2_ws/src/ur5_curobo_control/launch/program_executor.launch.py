import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def _resolve_programs_directory() -> str:
    """Prefer the live source tree when running from the lerobot_ur5 repo."""
    share_dir = Path(get_package_share_directory("ur5_curobo_control")).resolve()
    candidates = [
        # Docker / repo-root layout: /workspace/ros2_ws/install/share/<pkg>
        share_dir.parents[3] / "ros2_ws" / "src" / "ur5_curobo_control" / "programs",
        # Plain colcon workspace layout: <ws>/install/share/<pkg>
        share_dir.parents[2] / "src" / "ur5_curobo_control" / "programs",
        # Installed share fallback
        share_dir / "programs",
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return str(candidate)
    return str(candidates[-1])


def generate_launch_description():
    pkg_share = FindPackageShare("ur5_curobo_control")

    robot_config_file = LaunchConfiguration("robot_config_file")
    world_config_file = LaunchConfiguration("world_config_file")
    programs_directory = LaunchConfiguration("programs_directory")
    program_file = LaunchConfiguration("program_file")
    default_speed = LaunchConfiguration("default_speed")
    trajectory_dt = LaunchConfiguration("trajectory_dt")
    min_joint_move_duration = LaunchConfiguration("min_joint_move_duration")
    auto_execute = LaunchConfiguration("auto_execute")
    use_fake_hardware = LaunchConfiguration("use_fake_hardware")
    presenter_control = LaunchConfiguration("presenter_control")

    declare_robot_config = DeclareLaunchArgument(
        "robot_config_file",
        default_value=PathJoinSubstitution([pkg_share, "config", "ur5_existing.yml"]),
        description="Path to cuRobo robot config YAML",
    )

    declare_world_config = DeclareLaunchArgument(
        "world_config_file",
        default_value=PathJoinSubstitution([pkg_share, "config", "collision_base.yml"]),
        description="Path to cuRobo world config YAML",
    )

    declare_programs_dir = DeclareLaunchArgument(
        "programs_directory",
        default_value=_resolve_programs_directory(),
        description="Directory containing robot program files",
    )

    declare_program_file = DeclareLaunchArgument(
        "program_file",
        default_value="",
        description="Program file to load (relative to programs_directory or absolute path)",
    )

    declare_default_speed = DeclareLaunchArgument(
        "default_speed",
        default_value="0.3",
        description="Default speed factor (0.0-1.0)",
    )

    declare_min_joint_move_duration = DeclareLaunchArgument(
        "min_joint_move_duration",
        default_value="1.0",
        description="Minimum duration in seconds for a single joint move.",
    )

    declare_trajectory_dt = DeclareLaunchArgument(
        "trajectory_dt",
        default_value="0.05",
        description="Trajectory interpolation timestep in seconds",
    )

    declare_auto_execute = DeclareLaunchArgument(
        "auto_execute",
        default_value="false",
        description="Auto-execute program after loading",
    )

    declare_use_fake_hardware = DeclareLaunchArgument(
        "use_fake_hardware",
        default_value="false",
        description="Use fake hardware (sim) or real robot for gripper",
    )

    declare_presenter_control = DeclareLaunchArgument(
        "presenter_control",
        default_value="true",
        description="Enable Logitech presenter control (Next=start/restart, Prev=pause)",
    )

    program_executor_node = Node(
        package="ur5_curobo_control",
        executable="program_executor_node",
        name="ur5_program_executor",
        output="screen",
        parameters=[{
            "robot_config_file": robot_config_file,
            "world_config_file": world_config_file,
            "programs_directory": programs_directory,
            "program_file": program_file,
            "default_speed": default_speed,
            "trajectory_dt": trajectory_dt,
            "min_joint_move_duration": min_joint_move_duration,
            "auto_execute": auto_execute,
            "use_fake_hardware": use_fake_hardware,
            "presenter_control": presenter_control,
        }]
    )

    return LaunchDescription([
        declare_robot_config,
        declare_world_config,
        declare_programs_dir,
        declare_program_file,
        declare_default_speed,
        declare_min_joint_move_duration,
        declare_trajectory_dt,
        declare_auto_execute,
        declare_use_fake_hardware,
        declare_presenter_control,
        program_executor_node
    ])
