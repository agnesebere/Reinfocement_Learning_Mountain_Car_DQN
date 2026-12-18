
import os
import numpy as np
import gymnasium as gym
from stable_baselines3 import DQN

# Model directory
MODEL_DIR = "models"

# Four retrained models
STRATEGIES = [
    "velocity",
    "uphill",
    "forward",
    "adaptive"
]

# Evaluation settings
N_EVAL_EPISODES = 20
EVAL_SEED = 1000

results = {}

print("\n" + "=" * 65)
print("EVALUATION OF RETRAINED MOUNTAIN CAR MODELS")
print("=" * 65)

for strategy in STRATEGIES:

    model_path = os.path.join(
        MODEL_DIR,
        f"dqn_mountaincar_{strategy}_retrain.zip"
    )

    print(f"\nEvaluating: {strategy.upper()}")

    if not os.path.exists(model_path):
        print(f"ERROR: Model not found: {model_path}")
        continue

    # Load the saved model
    model = DQN.load(model_path)

    # Original MountainCar environment
    env = gym.make("MountainCar-v0")

    episode_rewards = []
    episode_lengths = []
    successes = 0

    for episode in range(N_EVAL_EPISODES):

        obs, info = env.reset(seed=EVAL_SEED + episode)

        total_reward = 0
        steps = 0
        terminated = False
        truncated = False

        while not (terminated or truncated):

            action, _ = model.predict(
                obs,
                deterministic=True
            )

            obs, reward, terminated, truncated, info = env.step(
                int(action)
            )

            total_reward += reward
            steps += 1

        episode_rewards.append(total_reward)
        episode_lengths.append(steps)

        if terminated:
            successes += 1

        print(
            f"Episode {episode + 1:02d}: "
            f"Reward = {total_reward:7.2f}, "
            f"Steps = {steps:3d}, "
            f"Success = {'Yes' if terminated else 'No'}"
        )

    env.close()

    mean_reward = np.mean(episode_rewards)
    std_reward = np.std(episode_rewards)
    mean_steps = np.mean(episode_lengths)
    success_rate = (successes / N_EVAL_EPISODES) * 100

    results[strategy] = {
        "mean_reward": mean_reward,
        "std_reward": std_reward,
        "mean_steps": mean_steps,
        "successes": successes,
        "success_rate": success_rate
    }

    print(f"\n{strategy.upper()} RESULTS")
    print(f"Mean Reward: {mean_reward:.2f}")
    print(f"Reward Std: {std_reward:.2f}")
    print(f"Mean Steps: {mean_steps:.2f}")
    print(f"Successes: {successes}/{N_EVAL_EPISODES}")
    print(f"Success Rate: {success_rate:.1f}%")

# Final comparison
print("\n" + "=" * 85)
print("FINAL COMPARISON — RETRAINED MODELS")
print("=" * 85)

print(
    f"{'Strategy':<12}"
    f"{'Mean Reward':>15}"
    f"{'Mean Steps':>15}"
    f"{'Successes':>15}"
    f"{'Success Rate':>17}"
)

print("-" * 85)

for strategy, result in results.items():

    print(
        f"{strategy:<12}"
        f"{result['mean_reward']:>15.2f}"
        f"{result['mean_steps']:>15.2f}"
        f"{result['successes']:>15}/20"
        f"{result['success_rate']:>16.1f}%"
    )

if results:
    best_strategy = max(
        results,
        key=lambda x: results[x]["success_rate"]
    )

    print("\nBest strategy by success rate:", best_strategy.upper())
    print(
        "Success rate:",
        f"{results[best_strategy]['success_rate']:.1f}%"
    )

print("\nEvaluation completed.")
