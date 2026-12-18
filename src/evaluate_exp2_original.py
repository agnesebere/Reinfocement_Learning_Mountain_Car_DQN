
import gymnasium as gym

from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.evaluation import evaluate_policy

# Load Experiment 2 model
model = DQN.load("models/dqn_mountaincar_exp2")

# Use the ORIGINAL MountainCar environment
eval_env = Monitor(gym.make("MountainCar-v0"))

# Evaluate using the original reward
mean_reward, std_reward = evaluate_policy(
    model,
    eval_env,
    n_eval_episodes=20,
    deterministic=True
)

# Calculate success rate
successes = 0
episodes = 20

for episode in range(episodes):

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

success_rate = (successes / episodes) * 100

print("\n========== ORIGINAL REWARD EVALUATION ==========")
print(f"Mean Reward: {mean_reward:.2f}")
print(f"Reward Std: {std_reward:.2f}")
print(f"Successful Episodes: {successes}/{episodes}")
print(f"Success Rate: {success_rate:.2f}%")

eval_env.close()
