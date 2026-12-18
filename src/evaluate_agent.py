
import gymnasium as gym
from stable_baselines3 import DQN

# 1. Create the MountainCar environment
env = gym.make("MountainCar-v0", render_mode="human")

# 2. Load the trained Experiment 1 model
model = DQN.load("models/dqn_mountaincar_exp1")

# 3. Run one evaluation episode
observation, info = env.reset(seed=42)

terminated = False
truncated = False
total_reward = 0
steps = 0

while not (terminated or truncated):

    # Predict the best action
    action, _ = model.predict(observation, deterministic=True)

    # Execute the action
    observation, reward, terminated, truncated, info = env.step(action)

    total_reward += reward
    steps += 1

print("\n========== AGENT PERFORMANCE ==========")
print(f"Total Reward: {total_reward}")
print(f"Total Steps: {steps}")
print(f"Reached Goal: {terminated}")

env.close()
