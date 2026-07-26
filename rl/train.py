# ==========================================================
# train.py
# ----------------------------------------------------------
# This script trains a PPO agent to balance our two-wheel
# robot, using Stable-Baselines3.
#
# Why PPO?
#   PPO (Proximal Policy Optimization) is a stable, widely
#   used RL algorithm that works well with continuous action
#   spaces like our two wheel torques. Stable-Baselines3
#   provides a tested, production-quality implementation, so
#   we do not need to implement PPO's math ourselves.
#
# Run with:  python3 rl/train.py
# ==========================================================

import os
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from env import BalanceEnv

# Folder where the trained model (.zip) will be saved.
MODEL_SAVE_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "ppo_balance_robot")

# Folder where TensorBoard training logs (reward curves, etc.)
# will be written, so we can visualize training progress.
TENSORBOARD_LOG_PATH = os.path.join(os.path.dirname(__file__), "..", "logs")

# Total number of simulation steps to train for. More steps
# generally means a better-trained agent, at the cost of time.
TOTAL_TIMESTEPS = 200_000

# How many steps of experience to collect before each learning
# update. Kept small since our observation/action space is tiny.
BATCH_SIZE = 64

# Step size for the optimizer that updates the policy network.
# 3e-4 is a well-known, safe default for PPO.
LEARNING_RATE = 3e-4

# Discount factor: how much the agent values future reward vs
# immediate reward. 0.99 means it cares a lot about staying
# upright for a long time, not just the next single step.
GAMMA = 0.99


def main():
    """
    Why it exists: entry point that wires together the
    environment and the PPO algorithm, then runs training.

    Input: none (reads the constants defined above)

    Output: none (saves a trained model .zip file to disk as
    a side effect, and writes TensorBoard logs to logs/)
    """
    # Monitor wraps our environment to automatically track and
    # log episode rewards/lengths, which TensorBoard then plots.
    env = Monitor(BalanceEnv())

    # "MlpPolicy" means the agent's brain is a simple fully
    # connected neural network (appropriate since our
    # observation is just 4 numbers, not an image).
    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=LEARNING_RATE,
        gamma=GAMMA,
        batch_size=BATCH_SIZE,
        tensorboard_log=TENSORBOARD_LOG_PATH,
        verbose=0,
    )

    # Runs the actual training loop: collect experience by
    # interacting with the environment, then update the policy
    # network, repeated until TOTAL_TIMESTEPS is reached.
    model.learn(total_timesteps=TOTAL_TIMESTEPS)

    # Save the trained policy so evaluate.py can load it later
    # without needing to retrain from scratch.
    model.save(MODEL_SAVE_PATH)
    print(f"Training complete. Model saved to {MODEL_SAVE_PATH}.zip")


if __name__ == "__main__":
    main()
