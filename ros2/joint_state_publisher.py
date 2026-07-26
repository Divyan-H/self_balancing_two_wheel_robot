#!/usr/bin/env python3
# ==========================================================
# joint_state_publisher.py
# ----------------------------------------------------------
# A minimal ROS2 node that publishes the two wheel joints'
# positions and velocities from our MuJoCo robot to the
# "/joint_states" topic.
#
# Why this node exists:
#   Tools like RViz and robot_state_publisher use
#   sensor_msgs/JointState messages to know the current angle
#   of every joint, so they can correctly draw/animate the
#   robot. This node is our stand-in for that real hardware
#   feedback, driven by the MuJoCo simulation instead.
#
# Run with: ros2 run <package> joint_state_publisher
# ==========================================================

import os
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
import mujoco

# Path to the MJCF robot file used to run the simulation this
# node publishes data from.
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "mjcf", "robot.xml")

# How often (in seconds) to step the simulation and publish new
# joint states. 0.02s = 50 Hz.
PUBLISH_PERIOD_SECONDS = 0.02


class JointStatePublisher(Node):
    """
    Why it exists:
        Wraps a MuJoCo simulation and periodically publishes
        the two wheel joints' angle and angular velocity as a
        standard sensor_msgs/JointState message on
        "/joint_states".

    Publishes:
        /joint_states (sensor_msgs/JointState) - position (rad)
        and velocity (rad/s) of "left_wheel_joint" and
        "right_wheel_joint".
    """

    def __init__(self):
        # Registers this node with ROS2 under the name
        # "joint_state_publisher".
        super().__init__("joint_state_publisher")

        # Creates the publisher: topic name "/joint_states",
        # message type JointState, queue size 10.
        self.joint_state_publisher = self.create_publisher(JointState, "/joint_states", 10)

        # Loads the same MJCF model used elsewhere in the project,
        # so joint names/order match robot.xml exactly.
        self.model = mujoco.MjModel.from_xml_path(MODEL_PATH)
        self.data = mujoco.MjData(self.model)

        # ROS2 timer: automatically calls publish_joint_states()
        # every PUBLISH_PERIOD_SECONDS.
        self.timer = self.create_timer(PUBLISH_PERIOD_SECONDS, self.publish_joint_states)

    def publish_joint_states(self):
        """
        Why it exists: called automatically by the ROS2 timer.
        Advances the physics simulation one step and publishes
        the resulting wheel joint angles/velocities.

        Input: none (called by the timer, reads self.data)

        Output: none (publishes a message as a side effect)
        """
        # Advance the simulated robot by one physics step. As in
        # imu_publisher.py, torques are left at zero: this node's
        # job is only to demonstrate publishing joint feedback.
        mujoco.mj_step(self.model, self.data)

        # qpos/qvel indices for the two hinge joints. The free
        # joint (torso) takes up the first 7 qpos slots (3 position
        # + 4 quaternion) and 6 qvel slots (3 linear + 3 angular),
        # so the wheel joints come immediately after those.
        left_wheel_position = self.data.qpos[7]
        right_wheel_position = self.data.qpos[8]
        left_wheel_velocity = self.data.qvel[6]
        right_wheel_velocity = self.data.qvel[7]

        joint_state_message = JointState()
        joint_state_message.header.stamp = self.get_clock().now().to_msg()

        # name/position/velocity arrays must all be in matching
        # order: name[i] describes position[i] and velocity[i].
        joint_state_message.name = ["left_wheel_joint", "right_wheel_joint"]
        joint_state_message.position = [float(left_wheel_position), float(right_wheel_position)]
        joint_state_message.velocity = [float(left_wheel_velocity), float(right_wheel_velocity)]

        self.joint_state_publisher.publish(joint_state_message)


def main(args=None):
    """
    Why it exists: standard ROS2 Python node entry point.

    Input: args - command line arguments passed through by ROS2
                  (usually None when run normally)

    Output: none. Blocks and keeps the node alive (via
    rclpy.spin) until the process is stopped (e.g. Ctrl+C).
    """
    rclpy.init(args=args)
    node = JointStatePublisher()
    rclpy.spin(node)

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
