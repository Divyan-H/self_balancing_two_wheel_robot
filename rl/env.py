# ==========================================================
# env.py
# ----------------------------------------------------------
# This file defines BalanceEnv: a Gymnasium environment that
# wraps our MuJoCo two-wheel robot model.
#
# A Gymnasium environment has two core methods that Stable-
# Baselines3 (and any RL algorithm) expects:
#   reset(): puts the simulation back to a starting state
#   step(action): applies an action, advances physics one
#                 step, and returns (observation, reward,
#                 terminated, truncated, info)
#
# This is the ONLY file where the "balancing problem" itself
# is defined: what the robot can sense, what it can do, and
# what makes a good/bad outcome (the reward).
# ==========================================================

import os
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces

# Path to our MJCF robot file, relative to this file's location.
# This makes the environment work no matter where train.py is
# run from.
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "mjcf", "robot.xml")

# Maximum tilt angle (in radians) the robot is allowed to reach
# before we consider it "fallen over". 45 degrees, as required.
MAX_TILT_RADIANS = np.deg2rad(45)

# Episode ends after this many simulation steps even if the
# robot never falls, so episodes cannot run forever.
MAX_EPISODE_STEPS = 500


class BalanceEnv(gym.Env):
    """
    Custom Gymnasium environment for a two-wheel self-balancing
    robot simulated in MuJoCo.

    Why it exists:
        Stable-Baselines3's PPO needs a standard Gym-style
        interface (reset/step/observation_space/action_space).
        This class provides that interface on top of raw MuJoCo.

    Observation (what the agent can "see", shape (4,)):
        [0] body tilt angle (radians, 0 = perfectly upright)
        [1] body angular velocity magnitude (rad/s)
        [2] left wheel angular velocity (rad/s)
        [3] right wheel angular velocity (rad/s)

    Action (what the agent can "do", shape (2,)):
        [0] torque applied to left wheel motor
        [1] torque applied to right wheel motor
    """

    def __init__(self):
        # gym.Env has no required constructor arguments, but we
        # call super().__init__() for correctness / good practice.
        super().__init__()

        # Load the MuJoCo model (the static robot description)
        # and create MjData (the object that holds the current,
        # changing simulation state: positions, velocities, etc).
        self.model = mujoco.MjModel.from_xml_path(MODEL_PATH)
        self.data = mujoco.MjData(self.model)

        # Observation space: 4 continuous values. We use a wide
        # range ([-10, 10]) since PPO only uses this for scaling
        # information, not for hard clipping.
        self.observation_space = spaces.Box(
            low=-10.0, high=10.0, shape=(4,), dtype=np.float32
        )

        # Action space: 2 continuous torques, one per wheel.
        # Matches the ctrlrange="-3 3" defined in the MJCF motors.
        self.action_space = spaces.Box(
            low=-3.0, high=3.0, shape=(2,), dtype=np.float32
        )

        # Counts how many steps have passed in the current episode.
        # Used to enforce the 500-step time limit.
        self.current_step = 0

    def _get_tilt_angle(self):
        """
        Why: we need a single number describing "how far from
        upright" the robot currently is, for both the reward and
        the termination check.

        Input: none (reads self.data, the current sim state)

        Output: tilt angle in radians (always >= 0). 0 means the
        torso's "up" direction points exactly along world-up.
        We compute it by taking the torso's local Z axis (its own
        up direction) expressed in world coordinates, and finding
        the angle between that vector and the world's Z axis using
        the dot product formula: cos(angle) = a . b (for unit vectors).
        """
        # data.xmat holds each body's 3x3 rotation matrix, flattened
        # into 9 numbers, in the order the bodies were defined.
        # Body index 1 is "torso" (index 0 is always the world body).
        torso_rotation_matrix = self.data.xmat[1].reshape(3, 3)

        # The third column of a rotation matrix is where the body's
        # own Z axis (its "up") points to in world coordinates.
        torso_up_vector = torso_rotation_matrix[:, 2]

        # World's own "up" direction is simply (0, 0, 1).
        world_up_vector = np.array([0.0, 0.0, 1.0])

        # Dot product of two unit vectors = cosine of angle between them.
        cosine_of_tilt = np.dot(torso_up_vector, world_up_vector)

        # Clip to [-1, 1] to guard against tiny floating point errors
        # that could otherwise make arccos() return NaN.
        cosine_of_tilt = np.clip(cosine_of_tilt, -1.0, 1.0)

        tilt_angle_radians = np.arccos(cosine_of_tilt)
        return tilt_angle_radians

    def _get_observation(self):
        """
        Why: converts raw MuJoCo sensor data into the 4-value
        observation vector our RL agent expects.

        Input: none (reads self.data.sensordata, filled in
        automatically by mujoco.mj_step() based on the <sensor>
        section of robot.xml)

        Output: numpy array of shape (4,), float32
        """
        # sensordata layout, in the order sensors were declared in
        # robot.xml:
        #   [0:4] torso_orientation (quaternion, w x y z) - unused
        #         directly here since we compute tilt via xmat instead
        #   [4:7] torso_gyro (angular velocity, x y z, rad/s)
        #   [7]   left_wheel_vel  (rad/s)
        #   [8]   right_wheel_vel (rad/s)
        gyro_xyz = self.data.sensordata[4:7]
        left_wheel_velocity = self.data.sensordata[7]
        right_wheel_velocity = self.data.sensordata[8]

        tilt_angle = self._get_tilt_angle()

        # We reduce the 3D gyro reading to a single scalar (its
        # magnitude/norm) to keep the observation simple, since our
        # robot mainly rotates around one axis (tipping forward/back).
        angular_velocity_magnitude = np.linalg.norm(gyro_xyz)

        observation = np.array(
            [tilt_angle, angular_velocity_magnitude,
             left_wheel_velocity, right_wheel_velocity],
            dtype=np.float32,
        )
        return observation

    def reset(self, seed=None, options=None):
        """
        Why: Gymnasium calls this at the start of every episode to
        put the simulation back into a fresh starting state.

        Input:
            seed (optional) - for reproducible randomness
            options (optional) - unused, required by Gym API

        Output: (observation, info)
            observation - the first observation of the new episode
            info - empty dict, required by Gym API
        """
        # Lets the parent class handle seeding self.np_random.
        super().reset(seed=seed)

        # Resets all positions, velocities, and sensor data in the
        # model back to the defaults defined in robot.xml.
        mujoco.mj_resetData(self.model, self.data)

        # Add a small random tilt to the torso's starting orientation.
        # This forces the RL agent to learn balancing from slightly
        # different starting tilts, rather than only ever starting
        # perfectly upright (which would be too easy / less general).
        small_random_tilt = self.np_random.uniform(low=-0.05, high=0.05)
        # qpos indices 3:7 are the torso's orientation quaternion
        # (w, x, y, z). We nudge the "x" component slightly to tilt
        # it a small random amount forward/backward.
        self.data.qpos[4] = small_random_tilt

        # Recompute all derived quantities (like sensor data) after
        # manually changing qpos, so the very first observation is
        # accurate.
        mujoco.mj_forward(self.model, self.data)

        self.current_step = 0

        observation = self._get_observation()
        info = {}
        return observation, info

    def step(self, action):
        """
        Why: this is the core RL loop function. Given an action,
        it applies it to the robot, advances physics by one step,
        and reports back what happened.

        Input:
            action - numpy array of shape (2,): [left_torque, right_torque]

        Output: (observation, reward, terminated, truncated, info)
            observation - the new state after this step
            reward - a scalar score for this step (see comments below)
            terminated - True if the robot fell over (episode ends "badly")
            truncated - True if we hit the max step count (episode ends
                        because time ran out, not because of failure)
            info - empty dict, required by Gym API
        """
        # Send the agent's chosen torques to the two wheel motors.
        # data.ctrl holds the control signal for each actuator, in
        # the same order they were declared in robot.xml.
        self.data.ctrl[0] = action[0]
        self.data.ctrl[1] = action[1]

        # Advance the physics simulation by exactly one timestep
        # (defined in robot.xml as 0.01 seconds).
        mujoco.mj_step(self.model, self.data)

        self.current_step += 1

        observation = self._get_observation()
        tilt_angle = observation[0]

        # ----- REWARD FUNCTION (kept intentionally simple) -----
        # Term 1: "alive bonus". The agent gets +1 for every step
        # it survives while roughly upright. This encourages it to
        # simply keep going rather than ending the episode early.
        alive_bonus = 1.0

        # Term 2: angle penalty. The further the robot tilts from
        # perfectly upright, the more reward it loses. This is what
        # actually teaches "stand up straight".
        angle_penalty_weight = 1.0
        angle_penalty = angle_penalty_weight * abs(tilt_angle)

        # Term 3: small action penalty. Penalizing large torques
        # slightly discourages wasteful, jerky motor commands, and
        # encourages smoother control once the robot is stable.
        action_penalty_weight = 0.001
        action_penalty = action_penalty_weight * float(np.sum(np.square(action)))

        reward = alive_bonus - angle_penalty - action_penalty

        # ----- TERMINATION CONDITIONS -----
        has_fallen = tilt_angle > MAX_TILT_RADIANS
        terminated = bool(has_fallen)

        if has_fallen:
            # Term 4: large penalty specifically for falling, on
            # top of the per-step penalties above. This makes
            # "falling over" clearly the worst possible outcome,
            # separate from just "being slightly tilted".
            reward -= 10.0

        # Truncated: episode ends because we hit the step limit,
        # not because the robot did anything wrong.
        truncated = bool(self.current_step >= MAX_EPISODE_STEPS)

        info = {}
        return observation, reward, terminated, truncated, info

    def render(self):
        """
        Why: Gymnasium's API expects a render() method to exist.
        Actual visualization is handled separately in evaluate.py
        using mujoco.viewer, so this is intentionally left empty.
        """
        pass

    def close(self):
        """
        Why: Gymnasium's API expects a close() method for cleanup.
        MuJoCo's Python bindings do not require explicit cleanup,
        so there is nothing to do here.
        """
        pass
