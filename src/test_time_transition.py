
import gymnasium as gym

from reward_wrapper import MountainCarRewardWrapper


# Create the time-based reward wrapper
base_env = gym.make("MountainCar-v0")

env = MountainCarRewardWrapper(
    base_env,
    alpha=3.0,
    beta=3.0,
    gamma=0.99,
    transition_step=100
)


# TEST 1: Initial observation
print("\n========== TEST 1: INITIAL STATE ==========")

observation, info = env.reset(seed=42)

print("Initial observation:", observation)
print("Observation dimensions:", len(observation))
print("Initial phase:", int(observation[2]))
print("Elapsed time:", observation[3])

assert len(observation) == 4
assert env.phase == 0
assert env.elapsed_steps == 0

print("PASSED: Episode starts in Phase 0 with four observations.")


# TEST 2: Verify Phase 0 lasts through step 99
print("\n========== TEST 2: FIRST 99 STEPS ==========")

for step in range(99):

    observation, reward, terminated, truncated, info = env.step(1)

    if terminated or truncated:
        raise RuntimeError("Episode ended unexpectedly before step 100.")

print("Elapsed steps:", env.elapsed_steps)
print("Current phase:", int(observation[2]))
print("Elapsed time:", observation[3])

assert env.elapsed_steps == 99
assert env.phase == 0
assert info["phase_transition"] is False

print("PASSED: Agent remains in Phase 0 through step 99.")


# TEST 3: Verify transition at step 100
print("\n========== TEST 3: TRANSITION AT STEP 100 ==========")

observation, reward, terminated, truncated, info = env.step(1)

print("Elapsed steps:", env.elapsed_steps)
print("Current phase:", int(observation[2]))
print("Elapsed time:", observation[3])
print("Transition detected:", info["phase_transition"])

assert env.elapsed_steps == 100
assert env.phase == 1
assert info["phase_transition"] is True

print("PASSED: Agent switches to Phase 1 at step 100.")


# TEST 4: Verify Phase 1 persists
print("\n========== TEST 4: PHASE PERSISTENCE ==========")

for step in range(10):

    observation, reward, terminated, truncated, info = env.step(1)

    if terminated or truncated:
        raise RuntimeError("Episode ended unexpectedly during persistence test.")

print("Elapsed steps:", env.elapsed_steps)
print("Current phase:", int(observation[2]))

assert env.phase == 1
assert info["phase_transition"] is False

print("PASSED: Agent remains in Phase 1.")


# TEST 5: Verify episode reset
print("\n========== TEST 5: EPISODE RESET ==========")

observation, info = env.reset(seed=123)

print("New observation:", observation)
print("Elapsed steps:", env.elapsed_steps)
print("Current phase:", int(observation[2]))
print("Elapsed time:", observation[3])

assert env.phase == 0
assert env.elapsed_steps == 0
assert observation[2] == 0
assert observation[3] == 0

print("PASSED: New episode resets to Phase 0 and step 0.")

env.close()

print("\nALL FIVE TESTS PASSED SUCCESSFULLY!")
