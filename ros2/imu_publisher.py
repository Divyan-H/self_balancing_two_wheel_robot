#!/usr/bin/env python3
# ==========================================================
# imu_publisher.py
# ----------------------------------------------------------
# A minimal ROS2 node that publishes simulated IMU data
# (orientation + angular velocity) from our MuJoCo robot to
# the "/imu" topic.
#
# Why this node exists:
#   In a real robot, an IMU sensor chip would publish this
#   data. Here, we step our MuJoCo simulation ourselves and
#   publish its sensor readings in the same standard ROS2
#   message format (sensor_msgs/Imu), so the rest of a ROS2
#   system could use it exactly like a real sensor.
#
# Run with: ros2 run <package> imu_publisher
# (or directly: python3 imu_publisher.py, for testing)
# ==========================================================

import os
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu
import mujoco

# Path to the MJCF robot file used to run the simulation this
# node publishes data from.
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "mjcf", "robot.xml")

# How often (in seconds) to step the simulation and publish a
# new IMU reading. 0.02s = 50 Hz, a typical IMU publish rate.
PUBLISH_PERIOD_SECONDS = 0.02


class ImuPublisher(Node):
    """
    Why it exists:
        Wraps a MuJoCo simulation and periodically publishes
        its orientation/angular-velocity sensor data as a
        standard sensor_msgs/Imu message on "/imu".

    Publishes:
        /imu (sensor_msgs/Imu) - orientation (quaternion) and
        angular velocity (rad/s) of the robot's torso.
    """

    def __init__(self):
        # Registers this node with ROS2 under the name "imu_publisher".
        super().__init__("imu_publisher")

        # Creates the publisher: topic name "/imu", message type
        # Imu, and a queue size of 10 (how many messages to buffer
        # if a subscriber is temporarily slow to receive them).
        self.imu_publisher = self.create_publisher(Imu, "/imu", 10)

        # Loads the same MJCF model used for training, so this
        # node's simulated sensor readings are physically
        # consistent with the rest of the project.
        self.model = mujoco.MjModel.from_xml_path(MODEL_PATH)
        self.data = mujoco.MjData(self.model)

        # A ROS2 timer calls self.publish_imu_reading() automatically
        # every PUBLISH_PERIOD_SECONDS, without us writing our own
        # while-loop or thread.
        self.timer = self.create_timer(PUBLISH_PERIOD_SECONDS, self.publish_imu_reading)

    def publish_imu_reading(self):
        """
        Why it exists: called automatically by the ROS2 timer.
        Advances the physics simulation one step and publishes
        the resulting orientation/angular-velocity as an Imu
        message.

        Input: none (called by the timer, reads self.data)

        Output: none (publishes a message as a side effect)
        """
        # Advance the simulated robot by one physics step. Torques
        # are left at zero here since this node's only job is to
        # demonstrate sensor publishing, not control the robot.
        mujoco.mj_step(self.model, self.data)

        # sensordata layout (declared in robot.xml's <sensor> block):
        #   [0:4] torso_orientation quaternion (w, x, y, z)
        #   [4:7] torso_gyro angular velocity (x, y, z), rad/s
        orientation_wxyz = self.data.sensordata[0:4]
        angular_velocity_xyz = self.data.sensordata[4:7]

        imu_message = Imu()

        # ROS2 header: stamps the message with the current time,
        # so subscribers know exactly when this reading was taken.
        imu_message.header.stamp = self.get_clock().now().to_msg()
        imu_message.header.frame_id = "torso"

        # geometry_msgs/Quaternion expects (x, y, z, w) order, while
        # MuJoCo's sensordata gives us (w, x, y, z), so we reorder here.
        imu_message.orientation.w = float(orientation_wxyz[0])
        imu_message.orientation.x = float(orientation_wxyz[1])
        imu_message.orientation.y = float(orientation_wxyz[2])
        imu_message.orientation.z = float(orientation_wxyz[3])

        imu_message.angular_velocity.x = float(angular_velocity_xyz[0])
        imu_message.angular_velocity.y = float(angular_velocity_xyz[1])
        imu_message.angular_velocity.z = float(angular_velocity_xyz[2])

        self.imu_publisher.publish(imu_message)


def main(args=None):
    """
    Why it exists: standard ROS2 Python node entry point.

    Input: args - command line arguments passed through by ROS2
                  (usually None when run normally)

    Output: none. Blocks and keeps the node alive (via
    rclpy.spin) until the process is stopped (e.g. Ctrl+C).
    """
    rclpy.init(args=args)
    node = ImuPublisher()
    rclpy.spin(node)

    # Runs only after spin() returns (e.g. on shutdown), to
    # release ROS2 resources cleanly.
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
