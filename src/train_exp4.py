
import gymnasium as gym
import numpy as np

from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor

from reward_wrapper import MountainCarRewardWrapper


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

TOTAL_TIMESTEPS = 300_000
SEED = 42
N_EVAL_EPISODES = 20

ALPHA = 3.0
BETA = 3.0
GAMMA = 0.99
TRANSITION_STEP = 100

MODEL_PATH = "models/dqn_mountaincar_exp4"


# --------------------------------------------------
# 2. EVALUATION WRAPPER
# --------------------------------------------------

class OriginalRewardEvaluationWrapper(MountainCarRewardWrapper):

    """
    Maintains the four-dimensional observation but returns
    the original MountainCar reward instead of shaped reward.
    """

    def step(self, action):

        observation, reward, terminated, truncated, info = (
            self.env.step(action)
        )

        self.elapsed_steps += 1

        if (
            self.phase == 0
            and self.elapsed_steps >= self.transition_step
        ):
            self.phase = 1
            info["phase_transition"] = True
        else:
            info["phase_transition"] = False

        observation = self.add_extra_observations(observation)

        return (
            observation,
            reward,
            terminated,
            truncated,
            info
        )


# --------------------------------------------------
# 3. CREATE TRAINING ENVIRONMENT
# --------------------------------------------------

base_env = gym.make("MountainCar-v0")

train_env = MountainCarRewardWrapper(
    base_env,
    alpha=ALPHA,
    beta=BETA,
    gamma=GAMMA,
    transition_step=TRANSITION_STEP
)

train_env = Monitor(train_env)


# --------------------------------------------------
# 4. INITIALISE DQN MODEL
# --------------------------------------------------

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


# --------------------------------------------------
# 5. TRAIN THE AGENT
# --------------------------------------------------

print("\n========================================")
print("EXPERIMENT 4: TIME-BASED REWARD SHAPING")
print("========================================")

print(f"Total timesteps: {TOTAL_TIMESTEPS}")
print(f"Phase transition: Step {TRANSITION_STEP}")
print(f"Alpha: {ALPHA}")
print(f"Beta: {BETA}")

model.learn(
    total_timesteps=TOTAL_TIMESTEPS,
    tb_log_name="DQN_Experiment_4"
)


# --------------------------------------------------
# 6. SAVE TRAINED MODEL
# --------------------------------------------------

model.save(MODEL_PATH)

print("\nModel saved successfully:")
print(MODEL_PATH)


# --------------------------------------------------
# 7. EVALUATE USING ORIGINAL REWARDS
# --------------------------------------------------

print("\n========================================")
print("EVALUATION ON ORIGINAL MOUNTAINCAR REWARD")
print("========================================")

eval_base_env = gym.make("MountainCar-v0")

eval_env = OriginalRewardEvaluationWrapper(
    eval_base_env,
    alpha=ALPHA,
    beta=BETA,
    gamma=GAMMA,
    transition_step=TRANSITION_STEP
)

episode_rewards = []
episode_lengths = []
successful_episodes = 0

for episode in range(N_EVAL_EPISODES):

    observation, info = eval_env.reset(seed=1000 + episode)

    total_reward = 0
    episode_length = 0

    while True:

        action, _ = model.predict(
            observation,
            deterministic=True
        )

        observation, reward, terminated, truncated, info = (
            eval_env.step(action)
        )

        total_reward += reward
        episode_length += 1

        if terminated or truncated:
            break

    episode_rewards.append(total_reward)
    episode_lengths.append(episode_length)

    if terminated:
        successful_episodes += 1

    print(
        f"Episode {episode + 1}: "
        f"Reward = {total_reward:.0f}, "
        f"Steps = {episode_length}, "
        f"Success = {terminated}"
    )


# --------------------------------------------------
# 8. CALCULATE FINAL RESULTS
# --------------------------------------------------

mean_reward = np.mean(episode_rewards)
std_reward = np.std(episode_rewards)

mean_episode_length = np.mean(episode_lengths)

success_rate = (
    successful_episodes / N_EVAL_EPISODES
) * 100


print("\n========================================")
print("EXPERIMENT 4 FINAL RESULTS")
print("========================================")

print(f"Training timesteps: {TOTAL_TIMESTEPS}")

print(f"Mean original reward: {mean_reward:.2f}")
print(f"Reward standard deviation: {std_reward:.2f}")

print(f"Mean episode length: {mean_episode_length:.2f}")

print(
    f"Successful episodes: "
    f"{successful_episodes}/{N_EVAL_EPISODES}"
)

print(f"Success rate: {success_rate:.2f}%")

print("========================================")


# --------------------------------------------------
# 9. CLOSE ENVIRONMENTS
# --------------------------------------------------

train_env.close()
eval_env.close()

print("\nExperiment 4 completed successfully!")
