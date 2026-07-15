from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    robot_ip_arg = DeclareLaunchArgument("robot_ip", default_value="192.168.56.101")
    ur_type_arg = DeclareLaunchArgument("ur_type", default_value="ur5")
    initial_joint_controller_arg = DeclareLaunchArgument(
        "initial_joint_controller",
        default_value="scaled_joint_trajectory_controller",
    )
    headless_mode_arg = DeclareLaunchArgument(
        "headless_mode",
        default_value="true",
    )
    launch_dashboard_client_arg = DeclareLaunchArgument(
        "launch_dashboard_client",
        default_value="true",
    )
    launch_gripper_adapter_arg = DeclareLaunchArgument(
        "launch_gripper_adapter",
        default_value="false",
    )

    driver_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            [
                PathJoinSubstitution(
                    [FindPackageShare("lerobot_smolvla_bridge"), "launch", "ur_driver.launch.py"]
                )
            ]
        ),
        launch_arguments={
            "robot_ip": LaunchConfiguration("robot_ip"),
            "ur_type": LaunchConfiguration("ur_type"),
            "use_fake_hardware": "false",
            "headless_mode": LaunchConfiguration("headless_mode"),
            "initial_joint_controller": LaunchConfiguration("initial_joint_controller"),
            "launch_rviz": "false",
            "launch_dashboard_client": LaunchConfiguration("launch_dashboard_client"),
            "launch_gripper_adapter": LaunchConfiguration("launch_gripper_adapter"),
        }.items(),
    )

    return LaunchDescription(
        [
            robot_ip_arg,
            ur_type_arg,
            initial_joint_controller_arg,
            headless_mode_arg,
            launch_dashboard_client_arg,
            launch_gripper_adapter_arg,
            driver_launch,
        ]
    )
