# ==========================================================
# balance_robot.launch.py
# ----------------------------------------------------------
# The simplest possible ROS2 launch file for this project:
# it just starts both of our nodes together, so we do not
# have to open two separate terminals and run them manually.
#
# Run with:  ros2 launch launch/balance_robot.launch.py
# ==========================================================

from launch import LaunchDescription
from launch.actions import ExecuteProcess


def generate_launch_description():
    """
    Why it exists: ROS2's launch system requires a function
    named exactly "generate_launch_description" that returns
    a LaunchDescription object listing everything to start.

    Input: none (called automatically by "ros2 launch")

    Output: a LaunchDescription containing our two nodes
    """
    # We use ExecuteProcess with a plain python3 command instead
    # of a full ROS2 package + Node() setup, since this project
    # intentionally has no package.xml/setup.py build system --
    # keeping the launch file itself as simple as possible.
    imu_publisher_process = ExecuteProcess(
        cmd=["python3", "ros2/imu_publisher.py"],
        output="screen",
    )

    joint_state_publisher_process = ExecuteProcess(
        cmd=["python3", "ros2/joint_state_publisher.py"],
        output="screen",
    )

    return LaunchDescription([
        imu_publisher_process,
        joint_state_publisher_process,
    ])
