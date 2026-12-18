
import gymnasium as gym
import numpy as np

from reward_wrapper import MountainCarRewardWrapper

# Create the wrapped environment
base_env = gym.make("MountainCar-v0")
env = MountainCarRewardWrapper(base_env)

# Reset environment
observation, info = env.reset(seed=42)

print("========== TEST 1: INITIAL PHASE ==========")
print("Initial observation:", observation)
print("Initial phase:", int(observation[2]))

assert env.phase == 0
print("PASSED: Episode starts in Phase 0.")


# TEST 2: Trigger the actual phase transition
print("\n========== TEST 2: PHASE TRANSITION ==========")

# Set a controlled position and positive velocity
env.unwrapped.state = np.array(
    [-0.39, 0.01],
    dtype=np.float64
)

# Take an action and let the actual environment step
observation, reward, terminated, truncated, info = env.step(2)

print("New observation:", observation)
print("Phase transition detected:", info["phase_transition"])
print("Current phase:", int(observation[2]))

assert env.phase == 1
assert info["phase_transition"] is True

print("PASSED: Wrapper switched to Phase 1.")


# TEST 3: Verify Phase 1 persists
print("\n========== TEST 3: PHASE PERSISTENCE ==========")

# Force negative velocity while remaining in Phase 1
env.unwrapped.state = np.array(
    [-0.39, -0.01],
    dtype=np.float64
)

observation, reward, terminated, truncated, info = env.step(0)

print("New observation:", observation)
print("Velocity:", observation[1])
print("Current phase:", int(observation[2]))

assert observation[1] < 0
assert env.phase == 1

print("PASSED: Phase 1 remains active despite negative velocity.")


# TEST 4: Verify reset
print("\n========== TEST 4: EPISODE RESET ==========")

observation, info = env.reset(seed=123)

print("Reset observation:", observation)
print("Reset phase:", int(observation[2]))

assert env.phase == 0
assert int(observation[2]) == 0

print("PASSED: New episode starts in Phase 0.")

env.close()

print("\nALL FOUR TESTS PASSED SUCCESSFULLY!")
