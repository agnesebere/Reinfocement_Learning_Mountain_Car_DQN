
import os
import gymnasium as gym
import numpy as np

from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor


# ============================================================
# 1. CONFIGURATION
# ============================================================

TOTAL_TIMESTEPS = 300_000
N_EVAL_EPISODES = 20
SEED = 42

MODEL_DIR = "models"

os.makedirs(MODEL_DIR, exist_ok=True)


# ============================================================
# 2. MANUALLY DEFINED REWARD SHAPING
# ============================================================

class RewardShapingWrapper(gym.Wrapper):

    def __init__(self, env, reward_strategy):

        super().__init__(env)

        self.reward_strategy = reward_strategy
        self.previous_position = None

        valid_strategies = [
            "velocity",
            "progress",
            "combined"
        ]

        if reward_strategy not in valid_strategies:
            raise ValueError(
                f"Unknown reward strategy: {reward_strategy}"
            )

    def reset(self, **kwargs):

        observation, info = self.env.reset(**kwargs)

        self.previous_position = observation[0]

        return observation, info

    def step(self, action):

        observation, reward, terminated, truncated, info = (
            self.env.step(action)
        )

        position = observation[0]
        velocity = observation[1]

        position_change = (
            position - self.previous_position
        )

        # ----------------------------------------
        # STRATEGY 1: VELOCITY-BASED REWARD
        # ----------------------------------------

        if self.reward_strategy == "velocity":

            shaping_reward = 5.0 * abs(velocity)

        # ----------------------------------------
        # STRATEGY 2: POSITION-PROGRESS REWARD
        # ----------------------------------------

        elif self.reward_strategy == "progress":

            shaping_reward = 20.0 * position_change

        # ----------------------------------------
        # STRATEGY 3: COMBINED REWARD
        # ----------------------------------------

        elif self.reward_strategy == "combined":

            shaping_reward = (
                5.0 * abs(velocity)
                + 20.0 * position_change
            )

        # Add the shaping reward to the original reward

        final_reward = reward + shaping_reward

        # Update the previous position

        self.previous_position = position

        # Store useful diagnostic information

        info["original_reward"] = reward
        info["shaping_reward"] = shaping_reward

        return (
            observation,
            final_reward,
            terminated,
            truncated,
            info
        )


# ============================================================
# 3. EVALUATION FUNCTION
# ============================================================

def evaluate_agent(model, strategy):

    env = gym.make("MountainCar-v0")

    rewards = []
    episode_lengths = []
    successes = 0

    print("\nEvaluating using ORIGINAL MountainCar rewards...")

    for episode in range(N_EVAL_EPISODES):

        observation, info = env.reset(
            seed=1000 + episode
        )

        total_reward = 0
        steps = 0

        while True:

            action, _ = model.predict(
                observation,
                deterministic=True
            )

            observation, reward, terminated, truncated, info = (
                env.step(action)
            )

            total_reward += reward
            steps += 1

            if terminated or truncated:
                break

        rewards.append(total_reward)
        episode_lengths.append(steps)

        if terminated:
            successes += 1

        print(
            f"Episode {episode + 1}: "
            f"Reward = {total_reward:.0f}, "
            f"Steps = {steps}, "
            f"Success = {terminated}"
        )

    env.close()

    results = {
        "strategy": strategy,
        "mean_reward": np.mean(rewards),
        "std_reward": np.std(rewards),
        "mean_steps": np.mean(episode_lengths),
        "successes": successes,
        "success_rate": (
            successes / N_EVAL_EPISODES
        ) * 100
    }

    return results


# ============================================================
# 4. TRAINING FUNCTION
# ============================================================

def train_agent(strategy):

    print("\n" + "=" * 60)
    print(f"TRAINING: {strategy.upper()} REWARD SHAPING")
    print("=" * 60)

    # Create the original MountainCar environment

    base_env = gym.make("MountainCar-v0")

    # Apply the selected reward shaping

    shaped_env = RewardShapingWrapper(
        base_env,
        reward_strategy=strategy
    )

    train_env = Monitor(shaped_env)

    # Initialise DQN

    model = DQN(
        policy="MlpPolicy",
        env=train_env,

        learning_rate=0.0001,
        buffer_size=100_000,
        learning_starts=100,
        batch_size=32,
        gamma=0.99,

        exploration_fraction=0.3,
        exploration_initial_eps=1.0,
        exploration_final_eps=0.05,

        target_update_interval=10_000,

        verbose=1,
        tensorboard_log="./logs/",

        seed=SEED
    )

    # Train the agent

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        tb_log_name=f"DQN_{strategy}"
    )

    # Save the trained model

    model_path = os.path.join(
        MODEL_DIR,
        f"dqn_mountaincar_{strategy}"
    )

    model.save(model_path)

    print(f"\nModel saved: {model_path}.zip")

    train_env.close()

    # Evaluate using original rewards

    results = evaluate_agent(
        model,
        strategy
    )

    return results


# ============================================================
# 5. RUN ALL THREE EXPERIMENTS
# ============================================================

def main():

    strategies = [
        "velocity",
        "progress",
        "combined"
    ]

    all_results = []

    for strategy in strategies:

        results = train_agent(strategy)

        all_results.append(results)

    # ========================================================
    # 6. FINAL COMPARISON
    # ========================================================

    print("\n\n")
    print("=" * 75)
    print("FINAL COMPARISON OF REWARD SHAPING STRATEGIES")
    print("=" * 75)

    print(
        f"{'Strategy':<15}"
        f"{'Mean Reward':<15}"
        f"{'Mean Steps':<15}"
        f"{'Successes':<15}"
        f"{'Success Rate':<15}"
    )

    print("-" * 75)

    for result in all_results:

        print(
            f"{result['strategy']:<15}"
            f"{result['mean_reward']:<15.2f}"
            f"{result['mean_steps']:<15.2f}"
            f"{result['successes']}/"
            f"{N_EVAL_EPISODES:<13}"
            f"{result['success_rate']:.2f}%"
        )

    print("=" * 75)

    # Identify the strategy with the highest success rate

    best_strategy = max(
        all_results,
        key=lambda result: (
            result["success_rate"],
            result["mean_reward"]
        )
    )

    print("\nBEST PERFORMING STRATEGY:")
    print(best_strategy["strategy"].upper())

    print(
        f"Success rate: "
        f"{best_strategy['success_rate']:.2f}%"
    )

    print("\nALL EXPERIMENTS COMPLETED!")


# ============================================================
# 7. PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
