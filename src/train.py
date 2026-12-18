
import gymnasium as gym
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.evaluation import evaluate_policy

# ==================================
# 1. Create the environment
# ==================================

env = gym.make("MountainCar-v0")
env = Monitor(env)

# ==================================
# 2. Initialise the DQN agent
# ==================================

model = DQN(
    policy="MlpPolicy",
    env=env,
    verbose=1,
    tensorboard_log="./logs/",
    seed=42
)

# ==================================
# 3. Train the agent
# ==================================

print("\nStarting DQN training...")

model.learn(
    total_timesteps=100_000,
    tb_log_name="DQN_Baseline"
)

# ==================================
# 4. Save the trained model
# ==================================

model.save("models/dqn_mountaincar_baseline")

print("\nTraining completed!")
print("Model saved successfully.")

# ==================================
# 5. Evaluate the agent
# ==================================

mean_reward, std_reward = evaluate_policy(
    model,
    env,
    n_eval_episodes=20,
    deterministic=True
)

print("\n========== EVALUATION RESULTS ==========")
print(f"Mean Reward: {mean_reward:.2f}")
print(f"Standard Deviation: {std_reward:.2f}")

env.close()
