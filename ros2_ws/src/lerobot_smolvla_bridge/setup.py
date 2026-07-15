from glob import glob

from setuptools import setup

package_name = "lerobot_smolvla_bridge"

setup(
    name=package_name,
    version="0.0.1",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (
            "share/ament_index/resource_index/ament_environment_hooks",
            [f"env/{package_name}_venv_pythonpath.sh"],
        ),
        ("share/" + package_name + "/hook", ["hook/venv_pythonpath.dsv"]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
        ("share/" + package_name + "/environment", [f"env/{package_name}_venv_pythonpath.sh"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="user",
    maintainer_email="user@example.com",
    description="ROS2 bridge between SmolVLA (LeRobot) and UR5 Gazebo sim.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "smolvla_bridge = lerobot_smolvla_bridge.bridge_node:main",
            "replay_policy_actions = lerobot_smolvla_bridge.replay_action_trace:main",
            "export_policy_program = lerobot_smolvla_bridge.export_policy_program:main",
        ],
    },
)
