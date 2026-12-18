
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

        # Get the maximum episode length from the environment
        self.max_episode_steps = env.spec.max_episode_steps

        if not 0 < transition_step < self.max_episode_steps:
            raise ValueError(
                "transition_step must be between 1 and the "
                "maximum episode length."
            )

        # Episode tracking
        # Phase 0: Build momentum
        # Phase 1: Encourage forward momentum
        self.phase = 0
        self.elapsed_steps = 0

        self.previous_potential = None

        # Extend the original observation space
        # New observation: [position, velocity, phase, elapsed_time]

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

        # Normalise elapsed time between 0 and 1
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

            # Phase 0: Reward momentum in either direction
            return position + self.alpha * abs(velocity)

        else:

            # Phase 1: Reward forward velocity
            return position + self.beta * velocity

    def reset(self, **kwargs):

        observation, info = self.env.reset(**kwargs)

        # Every new episode starts at Phase 0 and step 0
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

        # Increment the episode step counter
        self.elapsed_steps += 1

        # Switch to Phase 1 after the specified number of steps
        if (
            self.phase == 0
            and self.elapsed_steps >= self.transition_step
        ):

            self.phase = 1
            info["phase_transition"] = True

        else:

            info["phase_transition"] = False

        # Add phase and elapsed time to the observation
        observation = self.add_extra_observations(
            observation
        )

        # True terminal states have zero potential.
        # Time-limit truncations retain their potential.
        if terminated:

            current_potential = 0.0

        else:

            current_potential = self.potential(
                observation
            )

        # Calculate potential-based shaped reward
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
