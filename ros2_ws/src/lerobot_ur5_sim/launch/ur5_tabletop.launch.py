import os
import re

import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.actions import SetEnvironmentVariable
from launch.actions import IncludeLaunchDescription, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import EnvironmentVariable, FindExecutable, PathJoinSubstitution, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    model_path_lerobot = PathJoinSubstitution([FindPackageShare("lerobot_ur5_sim"), "models"])
    model_path_ros2srrc = PathJoinSubstitution([FindPackageShare("ros2srrc_ur5_gazebo"), "models"])

    set_gazebo_model_path = SetEnvironmentVariable(
        name="GAZEBO_MODEL_PATH",
        value=[
            model_path_lerobot,
            ":",
            model_path_ros2srrc,
            ":",
            EnvironmentVariable("GAZEBO_MODEL_PATH", default_value=""),
        ],
    )

    # Ensure gazebo_ros2_control plugin can be found
    set_gazebo_plugin_path = SetEnvironmentVariable(
        name="GAZEBO_PLUGIN_PATH",
        value=[
            "/workspace/ros2_ws/install/lib",
            ":",
            "/workspace/install/lib",
            ":",
            "/opt/ros/humble/lib",
            ":",
            "/usr/lib/x86_64-linux-gnu/gazebo-11/plugins",
            ":",
            EnvironmentVariable("GAZEBO_PLUGIN_PATH", default_value=""),
        ],
    )
    headless_env_libgl = SetEnvironmentVariable(
        name="LIBGL_ALWAYS_SOFTWARE",
        value="1",
        condition=IfCondition(LaunchConfiguration("headless")),
    )
    headless_env_driver = SetEnvironmentVariable(
        name="MESA_LOADER_DRIVER_OVERRIDE",
        value="llvmpipe",
        condition=IfCondition(LaunchConfiguration("headless")),
    )
    headless_env_dri3 = SetEnvironmentVariable(
        name="LIBGL_DRI3_DISABLE",
        value="1",
        condition=IfCondition(LaunchConfiguration("headless")),
    )
    headless_env_qt = SetEnvironmentVariable(
        name="QT_QPA_PLATFORM",
        value="offscreen",
        condition=IfCondition(LaunchConfiguration("headless")),
    )
    headless_env_display = SetEnvironmentVariable(
        name="DISPLAY",
        value="",
        condition=IfCondition(LaunchConfiguration("headless")),
    )
    default_world_path = PathJoinSubstitution(
        [FindPackageShare("lerobot_ur5_sim"), "worlds", "ur5_tabletop.world"]
    )

    gui_arg = DeclareLaunchArgument("gui", default_value="true")
    headless_arg = DeclareLaunchArgument("headless", default_value="false")
    world_arg = DeclareLaunchArgument("world", default_value=default_world_path)

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            [PathJoinSubstitution([FindPackageShare("gazebo_ros"), "launch", "gazebo.launch.py"])]
        ),
        launch_arguments={
            "world": LaunchConfiguration("world"),
            "gui": LaunchConfiguration("gui"),
            "headless": LaunchConfiguration("headless"),
        }.items(),
    )

    xacro_path = os.path.join(
        get_package_share_directory("ros2srrc_ur5_gazebo"),
        "urdf",
        "ur5_robotiq_2f85_with_cams.urdf.xacro",
    )
    doc = xacro.process_file(
        xacro_path,
        mappings={
            "bringup": "false",
            "EE": "true",
            "EE_name": "robotiq_2f85",
        },
    )
    # Strip XML comments to avoid '--' sequences that can break rcl param parsing
    robot_description = re.sub(r"<!--.*?-->", "", doc.toxml(), flags=re.DOTALL)

    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        output="screen",
        parameters=[
            {
                "use_sim_time": True,
                "robot_description": ParameterValue(robot_description, value_type=str),
            }
        ],
    )

    spawn_robot = Node(
        package="gazebo_ros",
        executable="spawn_entity.py",
        arguments=["-topic", "robot_description", "-entity", "ur5"],
        output="screen",
    )

    load_joint_state_broadcaster = Node(
        package="controller_manager",
        executable="spawner",
        arguments=[
            "joint_state_broadcaster",
            "--controller-manager",
            "/controller_manager",
            "--controller-manager-timeout",
            "120",
        ],
        output="screen",
    )

    load_joint_trajectory_controller = Node(
        package="controller_manager",
        executable="spawner",
        arguments=[
            "joint_trajectory_controller",
            "--controller-manager",
            "/controller_manager",
            "--controller-manager-timeout",
            "120",
        ],
        output="screen",
    )

    load_gripper_left_controller = Node(
        package="controller_manager",
        executable="spawner",
        arguments=[
            "robotiq_controller_LKJ",
            "--controller-manager",
            "/controller_manager",
            "--controller-manager-timeout",
            "120",
        ],
        output="screen",
    )






    return LaunchDescription(
        [
            gui_arg,
            headless_arg,
            world_arg,
            set_gazebo_model_path,
            set_gazebo_plugin_path,
            headless_env_libgl,
            headless_env_driver,
            headless_env_dri3,
            headless_env_qt,
            headless_env_display,
            gazebo,
            robot_state_publisher,
            spawn_robot,
            RegisterEventHandler(
                OnProcessExit(
                    target_action=spawn_robot, on_exit=[load_joint_state_broadcaster]
                )
            ),
            RegisterEventHandler(
                OnProcessExit(
                    target_action=load_joint_state_broadcaster,
                    on_exit=[load_joint_trajectory_controller],
                )
            ),
            RegisterEventHandler(
                OnProcessExit(
                    target_action=load_joint_trajectory_controller,
                    on_exit=[load_gripper_left_controller],
                )
            ),
        ]
    )
