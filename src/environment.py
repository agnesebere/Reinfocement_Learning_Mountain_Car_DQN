
import gymnasium as gym

# Initialise the MountainCar environment
env = gym.make("MountainCar-v0")

# Reset the environment
state, info = env.reset(seed=42)

# Examine the environment
print("Initial State:", state)
print("Observation Space:", env.observation_space)
print("Action Space:", env.action_space)

# Run 5 random actions
for step in range(5):
    action = env.action_space.sample()

    next_state, reward, terminated, truncated, info = env.step(action)

    print(f"\nStep: {step + 1}")
    print("Action:", action)
    print("Next State:", next_state)
    print("Reward:", reward)
    print("Terminated:", terminated)
    print("Truncated:", truncated)

    if terminated or truncated:
        break

env.close()
