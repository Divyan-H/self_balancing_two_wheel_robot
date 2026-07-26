# Self-Balancing Two-Wheel Robot (MuJoCo + PPO + ROS2)

A small, intentionally simple robotics project: a two-wheel robot
learns, through reinforcement learning, to keep itself upright.
Nothing else — no navigation, no mapping, no path planning.

---

## 1. Project Goal

Train a two-wheel robot to **balance** (stay upright) using
reinforcement learning, and demonstrate how a trained RL policy
can be connected to a ROS2 system through standard sensor topics.

The scope is deliberately narrow:

- ✅ Balancing
- ❌ Navigation
- ❌ SLAM / mapping
- ❌ Path planning
- ❌ Object detection

This keeps the project small enough to fully understand and
explain end-to-end.

---

## 2. Architecture

```
                 ┌─────────────────────┐
                 │     robot.xml       │   <- MJCF physics model
                 │  (torso + 2 wheels) │      (torso, wheels, ground,
                 └─────────┬───────────┘       actuators, sensors)
                           │
                 ┌─────────▼───────────┐
                 │      env.py         │   <- Gymnasium environment
                 │ (obs / action /     │      (wraps MuJoCo, defines
                 │  reward / done)     │       reward + termination)
                 └─────────┬───────────┘
                           │
                 ┌─────────▼───────────┐
                 │     train.py        │   <- Stable-Baselines3 PPO
                 │   (PPO training)    │      training loop
                 └─────────┬───────────┘
                           │
                 ┌─────────▼───────────┐
                 │   evaluate.py       │   <- loads trained model,
                 │ (watch the policy)  │      runs it, shows results
                 └──────────────────────┘

  (separate, independent of RL training)
                 ┌──────────────────────┐
                 │  imu_publisher.py    │ -> publishes /imu
                 │  joint_state_        │ -> publishes /joint_states
                 │  publisher.py        │
                 └──────────────────────┘
```

**Key design decision:** the RL training pipeline (env.py,
train.py, evaluate.py) and the ROS2 nodes are kept completely
separate. RL training is about *learning* a balancing policy.
ROS2 nodes are about *publishing sensor data* in a standard
format. Combining them isn't necessary to demonstrate either
concept, so we don't force them together.

---

## 3. Installation

**Python / RL dependencies:**

```bash
cd self-balancing-robot
pip install -r requirements.txt
```

**ROS2 Humble (system-level, installed separately):**

Follow the official ROS2 Humble installation guide for your OS:
https://docs.ros.org/en/humble/Installation.html

After installing ROS2 Humble, make sure `rclpy` and
`sensor_msgs` are available (they come bundled with a standard
ROS2 Humble desktop install).

---

## 4. Training

```bash
cd self-balancing-robot/rl
python3 train.py
```

This will:
1. Create a `BalanceEnv` (our custom Gymnasium environment)
2. Train a PPO agent for `TOTAL_TIMESTEPS` steps
3. Save the trained model to `models/ppo_balance_robot.zip`
4. Write TensorBoard logs to `logs/`

**Watch training progress with TensorBoard:**

```bash
tensorboard --logdir logs
```

Then open the printed local URL in a browser to see the reward
curve rise as the robot learns to balance.

---

## 5. Reward Design

The reward function (in `env.py`) is intentionally simple, with
four terms:

```python
reward = alive_bonus - angle_penalty - action_penalty - fall_penalty
```

| Term | Value | Purpose |
|---|---|---|
| `alive_bonus` | `+1.0` per step | Encourages surviving as long as possible |
| `angle_penalty` | `-1.0 * |tilt_angle|` | Encourages staying close to perfectly upright |
| `action_penalty` | `-0.001 * sum(action²)` | Discourages wasteful, jerky torque commands |
| `fall_penalty` | `-10.0` (only if fallen) | Strongly discourages falling over entirely |

---

## 6. Episode Termination

An episode ends when **any** of these are true:

- The robot's tilt exceeds **45 degrees** (`terminated = True`)
- The robot has survived **500 simulation steps** (`truncated = True`)

---

## 7. ROS2 Topics

Two independent nodes, each stepping their own MuJoCo simulation
and publishing standard ROS2 messages at 50 Hz:

| Node | Topic | Message Type | Contents |
|---|---|---|---|
| `imu_publisher.py` | `/imu` | `sensor_msgs/Imu` | orientation (quaternion), angular velocity |
| `joint_state_publisher.py` | `/joint_states` | `sensor_msgs/JointState` | left/right wheel position & velocity |

---

## 8. How to Run

**1. Train the agent:**
```bash
cd rl
python3 train.py
```

**2. Evaluate / visualize the trained agent:**
```bash
python3 evaluate.py
```

**3. Run the ROS2 nodes (in a ROS2 Humble environment):**
```bash
cd ..
ros2 launch launch/balance_robot.launch.py
```

**4. Inspect topics manually (optional):**
```bash
ros2 topic echo /imu
ros2 topic echo /joint_states
```

---

## 9. Screenshots

*(Add screenshots here after training/evaluation, e.g. a
TensorBoard reward curve and a MuJoCo viewer screenshot of the
robot balancing.)*

- `docs/tensorboard_reward_curve.png`
- `docs/mujoco_balancing_screenshot.png`

---

## 10. Future Improvements

Deliberately out of scope for this project, but natural next
steps if extended:

- Domain randomization (varying mass, friction) for sim-to-real transfer
- Adding a real IMU driver instead of a simulated one
- Deploying the trained policy onto real hardware via ROS2 control
- Adding velocity/position control on top of balancing (driving around)
- Comparing PPO against a classical PID/LQR balancing controller

---

## Project Structure

```
self-balancing-robot/
├── mjcf/robot.xml                     # MuJoCo robot definition
├── rl/
│   ├── env.py                         # Gymnasium environment
│   ├── train.py                       # PPO training script
│   └── evaluate.py                    # Load & visualize trained model
├── ros2/
│   ├── imu_publisher.py               # Publishes /imu
│   └── joint_state_publisher.py       # Publishes /joint_states
├── launch/balance_robot.launch.py     # Launches both ROS2 nodes
├── models/                            # Trained PPO models (.zip)
├── logs/                              # TensorBoard logs
├── requirements.txt
└── README.md
```
