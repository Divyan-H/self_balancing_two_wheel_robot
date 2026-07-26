# ==========================================================
# evaluate.py
# ----------------------------------------------------------
# This script loads a trained PPO model and runs it in the
# MuJoCo environment so we can watch the robot balance (or
# fail to) and see printed reward statistics.
#
# Run with:  python3 rl/evaluate.py
# ==========================================================

import os
import time
import mujoco
import mujoco.viewer
from stable_baselines3 import PPO
from env import BalanceEnv

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "ppo_balance_robot")

# How many full episodes to run for evaluation.
NUMBER_OF_EPISODES = 5


def run_episode(env, model, render_viewer):
    """
    Why it exists: runs exactly one episode using the trained
    policy (instead of random actions), so we can measure how
    well it balances.

    Input:
        env - the BalanceEnv instance to run in
        model - the trained PPO model used to choose actions
        render_viewer - a mujoco.viewer handle used to visually
                        display the simulation as it runs

    Output:
        total_reward - the sum of all rewards collected during
                        this episode (higher = balanced longer
                        and straighter)
        steps_survived - how many simulation steps passed before
                          the episode ended
    """
    observation, info = env.reset()
    total_reward = 0.0
    steps_survived = 0
    episode_done = False

    while not episode_done:
        # model.predict() runs the trained neural network on the
        # current observation and returns the best action it knows.
        # deterministic=True means "always pick the best known
        # action" instead of sampling randomly, which is what we
        # want when evaluating (not training).
        action, _ = model.predict(observation, deterministic=True)

        observation, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        steps_survived += 1
        episode_done = terminated or truncated

        if render_viewer is not None:
            # Pushes the latest simulation state to the on-screen
            # viewer window so we can watch it live.
            render_viewer.sync()
            # Small delay so playback happens at roughly real-time
            # speed instead of as fast as the CPU can compute it.
            time.sleep(env.model.opt.timestep)

    return total_reward, steps_survived


def main():
    """
    Why it exists: entry point that loads the trained model and
    runs several evaluation episodes, printing results so we can
    judge how well training worked.

    Input: none

    Output: none (prints results to the console, and opens a
    viewer window showing the robot if a display is available)
    """
    env = BalanceEnv()
    model = PPO.load(MODEL_PATH)

    # Attempt to open an interactive 3D viewer window. This will
    # fail gracefully (falls back to no rendering) on machines
    # without a display, such as a headless server.
    try:
        viewer = mujoco.viewer.launch_passive(env.model, env.data)
    except Exception as viewer_error:
        print(f"No display available, running without viewer: {viewer_error}")
        viewer = None

    for episode_number in range(1, NUMBER_OF_EPISODES + 1):
        total_reward, steps_survived = run_episode(env, model, viewer)
        print(f"Episode {episode_number}: "
              f"reward={total_reward:.2f}, steps_survived={steps_survived}")

    if viewer is not None:
        viewer.close()


if __name__ == "__main__":
    main()
