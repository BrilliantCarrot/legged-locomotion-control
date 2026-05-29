from glob import glob
import os

from setuptools import find_packages, setup

package_name = "quadruped_nav"

setup(
    name=package_name,
    version="0.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="lyj",
    maintainer_email="leeyj950322@gmail.com",
    description="ROS 2 navigation command interfaces for quadruped locomotion policies.",
    license="MIT",
    extras_require={"test": ["pytest"]},
    entry_points={
        "console_scripts": [
            "goal_to_cmd_vel_node = quadruped_nav.goal_to_cmd_vel_node:main",
        ],
    },
)

