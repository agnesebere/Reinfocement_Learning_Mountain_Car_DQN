
import gymnasium as gym

from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.evaluation import evaluate_policy

from reward_wrapper import MountainCarRewardWrapper


# 1. Create the original MountainCar environment
base_env = gym.make("MountainCar-v0")


# 2. Apply the two-phase potential-based reward wrapper
shaped_env = MountainCarRewardWrapper(
    base_env,
    alpha=3.0,
    beta=3.0,
    gamma=0.99,
    position_threshold=-0.4
)


# 3. Monitor the training environment
env = Monitor(shaped_env)


# 4. Initialise DQN
model = DQN(
    policy="MlpPolicy",
    env=env,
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
    seed=42
)


# 5. Train the model
print("\nStarting Experiment 3 training...")

model.learn(
    total_timesteps=300_000,
    tb_log_name="DQN_Experiment_3"
)


# 6. Save the model
model.save("models/dqn_mountaincar_exp3")

print("\nExperiment 3 training completed!")
print("Model saved successfully.")


# 7. Create a separate evaluation environment
eval_base_env = gym.make("MountainCar-v0")

eval_shaped_env = MountainCarRewardWrapper(
    eval_base_env,
    alpha=3.0,
    beta=3.0,
    gamma=0.99,
    position_threshold=-0.4
)

eval_env = Monitor(eval_shaped_env)


# 8. Evaluate the model
mean_reward, std_reward = evaluate_policy(
    model,
    eval_env,
    n_eval_episodes=20,
    deterministic=True
)


# 9. Calculate success rate
successes = 0
evaluation_episodes = 20

for episode in range(evaluation_episodes):

    obs, info = eval_env.reset()

    terminated = False
    truncated = False

    while not (terminated or truncated):

        action, _ = model.predict(
            obs,
            deterministic=True
        )

        obs, reward, terminated, truncated, info = (
            eval_env.step(action)
        )

    if terminated:
        successes += 1


success_rate = (
    successes / evaluation_episodes
) * 100


# 10. Display results
print("\n========== EXPERIMENT 3 RESULTS ==========")

print(f"Mean Reward (shaped): {mean_reward:.2f}")
print(f"Reward Std (shaped): {std_reward:.2f}")

print(
    f"Successful Episodes: "
    f"{successes}/{evaluation_episodes}"
)

print(f"Success Rate: {success_rate:.2f}%")


eval_env.close()
env.close()
