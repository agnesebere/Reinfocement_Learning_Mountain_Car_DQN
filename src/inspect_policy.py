
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import DQN

# Load trained model
model = DQN.load("models/dqn_mountaincar_exp1")

# Create environment
env = gym.make("MountainCar-v0")

# Different positions and velocities
positions = [-1.0, -0.8, -0.6, -0.4, -0.2, 0.0]
velocities = [-0.05, 0.0, 0.05]

print("\n========== POLICY INSPECTION ==========")

for position in positions:

    for velocity in velocities:

        state = np.array(
            [position, velocity],
            dtype=np.float32
        )

        observation = model.policy.obs_to_tensor(state)[0]

        with torch.no_grad():
            q_values = model.q_net(observation).cpu().numpy()[0]

        best_action = int(np.argmax(q_values))

        print(
            f"Position: {position:5.2f} | "
            f"Velocity: {velocity:5.2f} | "
            f"Q-values: {q_values.round(3)} | "
            f"Action: {best_action}"
        )

env.close()
