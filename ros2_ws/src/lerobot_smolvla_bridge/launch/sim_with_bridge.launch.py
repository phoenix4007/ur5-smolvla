from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    gui_arg = DeclareLaunchArgument("gui", default_value="true")
    headless_arg = DeclareLaunchArgument("headless", default_value="false")

    sim_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            [
                PathJoinSubstitution(
                    [FindPackageShare("lerobot_ur5_sim"), "launch", "ur5_tabletop.launch.py"]
                )
            ]
        )
        ,
        launch_arguments={
            "gui": LaunchConfiguration("gui"),
            "headless": LaunchConfiguration("headless"),
        }.items(),
    )

    bridge_node = Node(
        package="lerobot_smolvla_bridge",
        executable="smolvla_bridge",
        output="screen",
        parameters=[
            {
                "policy_path": "HuggingFaceVLA/smolvla_libero",
                "device": "cuda",
                "use_amp": True,
                "task_text": "put the red cube in the bin",
            }
        ],
    )

    return LaunchDescription([gui_arg, headless_arg, sim_launch, bridge_node])
