
import gymnasium as gym
from stable_baselines3 import DQN
from stable_baselines3.common.evaluation import evaluate_policy

# ==========================================
# 1. Create the training environment
# ==========================================

env = gym.make("MountainCar-v0")

# ==========================================
# 2. Initialise DQN
# ==========================================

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

# ==========================================
# 3. Train the agent
# ==========================================

print("\nStarting Experiment 1...")
print("Training for 300,000 timesteps.")

model.learn(
    total_timesteps=300_000,
    tb_log_name="DQN_Experiment_1"
)

# ==========================================
# 4. Save the model
# ==========================================

model.save("models/dqn_mountaincar_exp1")

print("\nExperiment 1 training completed!")
print("Model saved successfully.")

# ==========================================
# 5. Evaluate the trained agent
# ==========================================

from stable_baselines3.common.monitor import Monitor

eval_env = Monitor(gym.make("MountainCar-v0"))

mean_reward, std_reward = evaluate_policy(
    model,
    eval_env,
    n_eval_episodes=20,
    deterministic=True
)

# ==========================================
# 6. Calculate success rate
# ==========================================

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

success_rate = (successes / evaluation_episodes) * 100

# ==========================================
# 7. Display results
# ==========================================

print("\n========== EXPERIMENT 1 RESULTS ==========")

print(f"Mean Reward: {mean_reward:.2f}")
print(f"Reward Std: {std_reward:.2f}")
print(f"Successful Episodes: {successes}/{evaluation_episodes}")
print(f"Success Rate: {success_rate:.2f}%")

eval_env.close()
env.close()
