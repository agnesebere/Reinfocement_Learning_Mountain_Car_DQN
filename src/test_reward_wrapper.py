
import gymnasium as gym
import numpy as np


class MountainCarRewardWrapper(gym.Wrapper):

    def __init__(
        self,
        env,
        alpha=3.0,
        beta=3.0,
        gamma=0.99,
        transition_step=100
    ):

        super().__init__(env)

        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.transition_step = transition_step

        # MountainCar-v0 has a maximum of 200 steps
        self.max_episode_steps = 200

        # Episode tracking
        self.phase = 0
        self.elapsed_steps = 0

        self.previous_potential = None

        # Extend observation space:
        # [position, velocity, phase, elapsed_time]

        original_space = env.observation_space

        low = np.append(
            original_space.low,
            np.array([0.0, 0.0], dtype=np.float32)
        ).astype(np.float32)

        high = np.append(
            original_space.high,
            np.array([1.0, 1.0], dtype=np.float32)
        ).astype(np.float32)

        self.observation_space = gym.spaces.Box(
            low=low,
            high=high,
            dtype=np.float32
        )

    def add_extra_observations(self, observation):

        elapsed_fraction = (
            self.elapsed_steps / self.max_episode_steps
        )

        return np.append(
            observation,
            np.array(
                [self.phase, elapsed_fraction],
                dtype=np.float32
            )
        ).astype(np.float32)

    def potential(self, observation):

        position = observation[0]
        velocity = observation[1]
        phase = observation[2]

        if phase == 0:

            return position + self.alpha * abs(velocity)

        else:

            return position + self.beta * velocity

    def reset(self, **kwargs):

        observation, info = self.env.reset(**kwargs)

        self.phase = 0
        self.elapsed_steps = 0

        observation = self.add_extra_observations(
            observation
        )

        self.previous_potential = self.potential(
            observation
        )

        return observation, info

    def step(self, action):

        observation, reward, terminated, truncated, info = (
            self.env.step(action)
        )

        # Count the current episode step
        self.elapsed_steps += 1

        # Switch to Phase 1 after 100 steps
        if (
            self.phase == 0
            and self.elapsed_steps >= self.transition_step
        ):

            self.phase = 1
            info["phase_transition"] = True

        else:

            info["phase_transition"] = False

        # Add phase and elapsed time to observation
        observation = self.add_extra_observations(
            observation
        )

        # Set terminal potential to zero
        if terminated:

            current_potential = 0.0

        else:

            current_potential = self.potential(
                observation
            )

        # Potential-based reward shaping
        shaped_reward = (
            reward
            + self.gamma * current_potential
            - self.previous_potential
        )

        self.previous_potential = current_potential

        return (
            observation,
            shaped_reward,
            terminated,
            truncated,
            info
        )
