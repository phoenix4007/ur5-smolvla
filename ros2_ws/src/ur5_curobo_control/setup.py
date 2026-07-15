from glob import glob
from setuptools import setup

package_name = "ur5_curobo_control"

setup(
    name=package_name,
    version="0.0.1",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", glob("launch/*.launch.py")),
        (f"share/{package_name}/config", glob("config/*")),
        (f"share/{package_name}/programs", glob("programs/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Ahad",
    maintainer_email="user@example.com",
    description="cuRobo-backed UR5 program executor and UI helpers for lerobot_ur5 real-robot execution.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "program_executor_node = ur5_curobo_control.program_executor_node:main",
            "program_cli = ur5_curobo_control.program_cli:main",
        ],
    },
)
