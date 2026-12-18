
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

# Reward coefficients
MOMENTUM_COEFFICIENT = 5.0
UPHILL_COEFFICIENT = 5.0
FORWARD_COEFFICIENT = 20.0

# Minimum speed before forward reward is activated
MOMENTUM_THRESHOLD = 0.03

os.makedirs(MODEL_DIR, exist_ok=True)


# ============================================================
# 2. REWARD SHAPING WRAPPER
# ============================================================

class RewardShapingWrapper(gym.Wrapper):

    def __init__(self, env, reward_strategy):

        super().__init__(env)

        self.reward_strategy = reward_strategy
        self.previous_position = None

        valid_strategies = [
            "velocity",
            "uphill",
            "forward",
            "adaptive"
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

        position = float(observation[0])
        velocity = float(observation[1])

        position_change = (
            position - self.previous_position
        )

        # Positive progress only.
        # Backward movement is not directly penalised.
        forward_progress = max(position_change, 0.0)

        # ----------------------------------------------------
        # Determine whether the car is moving uphill.
        #
        # MountainCar terrain:
        # height = 0.45 * sin(3 * position) + 0.55
        #
        # Its slope is proportional to cos(3 * position).
        # velocity * slope > 0 means movement uphill.
        # ----------------------------------------------------

        terrain_slope = np.cos(3.0 * position)

        moving_uphill = (
            velocity * terrain_slope > 0
        )

        momentum_reward = (
            MOMENTUM_COEFFICIENT * abs(velocity)
        )

        uphill_reward = 0.0

        if moving_uphill:
            uphill_reward = (
                UPHILL_COEFFICIENT * abs(velocity)
            )

        forward_reward = (
            FORWARD_COEFFICIENT * forward_progress
        )

        # ----------------------------------------------------
        # STRATEGY 1: BIDIRECTIONAL MOMENTUM
        # ----------------------------------------------------

        if self.reward_strategy == "velocity":

            shaping_reward = momentum_reward

        # ----------------------------------------------------
        # STRATEGY 2: UPWARD MOMENTUM
        # ----------------------------------------------------

        elif self.reward_strategy == "uphill":

            shaping_reward = (
                momentum_reward
                + uphill_reward
            )

        # ----------------------------------------------------
        # STRATEGY 3: FORWARD MOVEMENT
        # ----------------------------------------------------

        elif self.reward_strategy == "forward":

            shaping_reward = forward_reward

        # ----------------------------------------------------
        # STRATEGY 4: COMBINED ADAPTIVE REWARD
        # ----------------------------------------------------

        elif self.reward_strategy == "adaptive":

            shaping_reward = (
                momentum_reward
                + uphill_reward
            )

            # Activate forward reward only after
            # sufficient momentum has been developed.

            if abs(velocity) >= MOMENTUM_THRESHOLD:

                shaping_reward += forward_reward

        # Combine original reward with shaping reward

        final_reward = reward + shaping_reward

        self.previous_position = position

        # Diagnostic information

        info["original_reward"] = reward
        info["shaping_reward"] = shaping_reward
        info["momentum_reward"] = momentum_reward
        info["uphill_reward"] = uphill_reward
        info["forward_reward"] = forward_reward
        info["moving_uphill"] = moving_uphill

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

    print("\n" + "=" * 65)
    print(f"TRAINING: {strategy.upper()} REWARD STRATEGY")
    print("=" * 65)

    base_env = gym.make("MountainCar-v0")

    shaped_env = RewardShapingWrapper(
        base_env,
        reward_strategy=strategy
    )

    train_env = Monitor(shaped_env)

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

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        tb_log_name=f"DQN_{strategy}_retrain",
        progress_bar=True
    )

    model_path = os.path.join(
        MODEL_DIR,
        f"dqn_mountaincar_{strategy}_retrain"
    )

    model.save(model_path)

    print(f"\nModel saved: {model_path}.zip")

    train_env.close()

    results = evaluate_agent(
        model,
        strategy
    )

    return results


# ============================================================
# 5. RUN ALL FOUR EXPERIMENTS
# ============================================================

def main():

    strategies = [
        "velocity",
        "uphill",
        "forward",
        "adaptive"
    ]

    all_results = []

    for strategy in strategies:

        results = train_agent(strategy)

        all_results.append(results)

    # ========================================================
    # 6. FINAL COMPARISON
    # ========================================================

    print("\n\n")
    print("=" * 85)
    print("FINAL COMPARISON OF REWARD SHAPING STRATEGIES")
    print("=" * 85)

    print(
        f"{'Strategy':<15}"
        f"{'Mean Reward':<15}"
        f"{'Mean Steps':<15}"
        f"{'Successes':<15}"
        f"{'Success Rate':<15}"
    )

    print("-" * 85)

    for result in all_results:

        print(
            f"{result['strategy']:<15}"
            f"{result['mean_reward']:<15.2f}"
            f"{result['mean_steps']:<15.2f}"
            f"{result['successes']}/"
            f"{N_EVAL_EPISODES:<13}"
            f"{result['success_rate']:.2f}%"
        )

    print("=" * 85)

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
