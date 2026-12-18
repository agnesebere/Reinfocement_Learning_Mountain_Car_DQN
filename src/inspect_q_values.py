
import gymnasium as gym
import numpy as np
from stable_baselines3 import DQN

# Load the trained model
model = DQN.load("models/dqn_mountaincar_exp1")

# Create the environment
env = gym.make("MountainCar-v0")

# Test different states
test_states = [
    np.array([-0.5, 0.0], dtype=np.float32),
    np.array([-0.4, 0.02], dtype=np.float32),
    np.array([-0.4, -0.02], dtype=np.float32),
    np.array([-0.3, 0.03], dtype=np.float32),
    np.array([-0.3, -0.03], dtype=np.float32),
]

print("\n========== Q-VALUE INSPECTION ==========")

for state in test_states:

    # Convert state into a PyTorch tensor
    observation = model.policy.obs_to_tensor(state)[0]

    # Get predicted Q-values
    with __import__("torch").no_grad():
        q_values = model.q_net(observation).cpu().numpy()[0]

    best_action = int(np.argmax(q_values))

    print(f"\nState: {state}")
    print(f"Q-values: {q_values}")
    print(f"Best action: {best_action}")

env.close()
