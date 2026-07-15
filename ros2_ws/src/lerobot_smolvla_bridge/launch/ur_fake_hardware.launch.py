from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    return LaunchDescription(
        [
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    [
                        PathJoinSubstitution(
                            [FindPackageShare("lerobot_smolvla_bridge"), "launch", "ur_driver.launch.py"]
                        )
                    ]
                ),
                launch_arguments={
                    "robot_ip": "192.168.56.101",
                    "use_fake_hardware": "true",
                    "fake_sensor_commands": "true",
                    "initial_joint_controller": "joint_trajectory_controller",
                    "launch_rviz": "false",
                    "launch_dashboard_client": "false",
                    "launch_gripper_adapter": "false",
                }.items(),
            )
        ]
    )
