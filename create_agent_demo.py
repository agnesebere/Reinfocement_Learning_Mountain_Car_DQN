
import os
import gymnasium as gym
import imageio.v2 as imageio
from stable_baselines3 import DQN

MODEL_PATH = "models/dqn_mountaincar_uphill_retrain.zip"
OUTPUT_PATH = "results/uphill_agent_demo.gif"

os.makedirs("results", exist_ok=True)

# Load the trained Uphill model
model = DQN.load(MODEL_PATH)

# Create a rendered MountainCar environment
env = gym.make(
    "MountainCar-v0",
    render_mode="rgb_array"
)

obs, info = env.reset(seed=1000)

frames = []
terminated = False
truncated = False
total_reward = 0
steps = 0

print("Recording Uphill agent demonstration...")

while not (terminated or truncated):

    # Capture the current environment frame
    frame = env.render()
    frames.append(frame)

    # Predict the next action
    action, _ = model.predict(
        obs,
        deterministic=True
    )

    obs, reward, terminated, truncated, info = env.step(
        int(action)
    )

    total_reward += reward
    steps += 1

    if steps % 25 == 0:
        print(f"Recorded {steps} steps...")

# Capture the final frame
frames.append(env.render())

env.close()

# Save the animation
imageio.mimsave(
    OUTPUT_PATH,
    frames,
    duration=60,
    loop=0
)

success = terminated

print("\nDemonstration completed!")
print(f"Steps: {steps}")
print(f"Total reward: {total_reward}")
print(f"Reached goal: {success}")
print(f"GIF saved to: {OUTPUT_PATH}")
