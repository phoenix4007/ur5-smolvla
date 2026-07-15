from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    robot_ip_arg = DeclareLaunchArgument("robot_ip", default_value="192.168.0.105")
    ur_type_arg = DeclareLaunchArgument("ur_type", default_value="ur5")
    use_fake_hardware_arg = DeclareLaunchArgument("use_fake_hardware", default_value="false")
    fake_sensor_commands_arg = DeclareLaunchArgument("fake_sensor_commands", default_value="false")
    headless_mode_arg = DeclareLaunchArgument("headless_mode", default_value="false")
    launch_rviz_arg = DeclareLaunchArgument("launch_rviz", default_value="false")
    launch_dashboard_client_arg = DeclareLaunchArgument("launch_dashboard_client", default_value="false")
    initial_joint_controller_arg = DeclareLaunchArgument(
        "initial_joint_controller",
        default_value="scaled_joint_trajectory_controller",
    )
    activate_joint_controller_arg = DeclareLaunchArgument(
        "activate_joint_controller",
        default_value="true",
    )
    controller_spawner_timeout_arg = DeclareLaunchArgument(
        "controller_spawner_timeout",
        default_value="30",
    )
    kinematics_params_file_arg = DeclareLaunchArgument(
        "kinematics_params_file",
        default_value=PathJoinSubstitution(
            [
                FindPackageShare("ur_description"),
                "config",
                LaunchConfiguration("ur_type"),
                "default_kinematics.yaml",
            ]
        ),
    )
    launch_gripper_adapter_arg = DeclareLaunchArgument(
        "launch_gripper_adapter",
        default_value="false",
    )
    gripper_robot_port_arg = DeclareLaunchArgument("gripper_robot_port", default_value="63352")
    gripper_max_width_arg = DeclareLaunchArgument("gripper_max_width", default_value="0.085")
    gripper_min_width_arg = DeclareLaunchArgument("gripper_min_width", default_value="0.0")
    gripper_max_speed_arg = DeclareLaunchArgument("gripper_max_speed", default_value="0.15")
    gripper_min_speed_arg = DeclareLaunchArgument("gripper_min_speed", default_value="0.02")
    gripper_max_force_arg = DeclareLaunchArgument("gripper_max_force", default_value="235.0")
    gripper_min_force_arg = DeclareLaunchArgument("gripper_min_force", default_value="20.0")

    driver_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            [
                PathJoinSubstitution(
                    [FindPackageShare("ur_robot_driver"), "launch", "ur_control.launch.py"]
                )
            ]
        ),
        launch_arguments={
            "ur_type": LaunchConfiguration("ur_type"),
            "robot_ip": LaunchConfiguration("robot_ip"),
            "use_fake_hardware": LaunchConfiguration("use_fake_hardware"),
            "fake_sensor_commands": LaunchConfiguration("fake_sensor_commands"),
            "headless_mode": LaunchConfiguration("headless_mode"),
            "launch_rviz": LaunchConfiguration("launch_rviz"),
            "launch_dashboard_client": LaunchConfiguration("launch_dashboard_client"),
            "initial_joint_controller": LaunchConfiguration("initial_joint_controller"),
            "activate_joint_controller": LaunchConfiguration("activate_joint_controller"),
            "controller_spawner_timeout": LaunchConfiguration("controller_spawner_timeout"),
            "kinematics_params_file": LaunchConfiguration("kinematics_params_file"),
        }.items(),
    )

    gripper_adapter = Node(
        package="robotiq_2f_urcap_adapter",
        executable="robotiq_2f_adapter_node.py",
        name="robotiq_2f_urcap_adapter",
        output="screen",
        condition=IfCondition(LaunchConfiguration("launch_gripper_adapter")),
        parameters=[
            {
                "robot_ip": LaunchConfiguration("robot_ip"),
                "robot_port": LaunchConfiguration("gripper_robot_port"),
                "max_gripper_width": LaunchConfiguration("gripper_max_width"),
                "min_gripper_width": LaunchConfiguration("gripper_min_width"),
                "max_gripper_speed": LaunchConfiguration("gripper_max_speed"),
                "min_gripper_speed": LaunchConfiguration("gripper_min_speed"),
                "max_gripper_force": LaunchConfiguration("gripper_max_force"),
                "min_gripper_force": LaunchConfiguration("gripper_min_force"),
            }
        ],
    )

    return LaunchDescription(
        [
            robot_ip_arg,
            ur_type_arg,
            use_fake_hardware_arg,
            fake_sensor_commands_arg,
            headless_mode_arg,
            launch_rviz_arg,
            launch_dashboard_client_arg,
            initial_joint_controller_arg,
            activate_joint_controller_arg,
            controller_spawner_timeout_arg,
            kinematics_params_file_arg,
            launch_gripper_adapter_arg,
            gripper_robot_port_arg,
            gripper_max_width_arg,
            gripper_min_width_arg,
            gripper_max_speed_arg,
            gripper_min_speed_arg,
            gripper_max_force_arg,
            gripper_min_force_arg,
            driver_launch,
            gripper_adapter,
        ]
    )
