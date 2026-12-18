# MountainCar-v0: Deep Q-Network (DQN) and Reward Shaping Experiments

## 1. Project Overview

This project investigates how different reward-shaping strategies influence the learning performance of a Deep Q-Network (DQN) agent in the **MountainCar-v0** reinforcement learning environment.

The MountainCar problem involves controlling an underpowered car positioned in a valley. The car does not have sufficient engine power to drive directly to the goal. Instead, it must learn to move backwards and forwards to build momentum before reaching the target.

The main objective of this project is to investigate how reward engineering can help a DQN agent learn effective movement strategies and successfully reach the goal.

Four manually designed reward-shaping strategies were implemented and compared:

1. Velocity-based reward
2. Uphill movement reward
3. Forward progress reward
4. Adaptive combined reward

The agents were evaluated using the original MountainCar environment to assess their actual task performance.

## 2. Project Objectives

The objectives of this project are to:

- Implement a DQN agent using Stable-Baselines3.
- Establish a baseline model using the original MountainCar reward.
- Investigate different reward-shaping approaches.
- Examine the importance of momentum and backward movement.
- Compare the performance of four manually designed reward strategies.
- Evaluate trained agents using success rate, mean reward and episode length.
- Identify which reward strategy produces the strongest observed performance.

## 3. Environment: MountainCar-v0

The project uses the MountainCar-v0 environment from Gymnasium.

### State Space

The agent receives two observations:

| State variable | Description |
|---|---|
| Position | Horizontal position of the car |
| Velocity | Current velocity of the car |

### Action Space

The agent can choose from three discrete actions:

| Action | Description |
|---|---|
| 0 | Push left |
| 1 | Do nothing |
| 2 | Push right |

### Reward Function

The original environment provides a reward of -1 for every timestep until the goal is reached or the episode reaches its time limit.

The maximum episode duration is 200 timesteps.

Consequently, the agent must learn a policy that reaches the goal in as few steps as possible.

## 4. Methodology

### Deep Q-Network (DQN)

Deep Q-Network is a value-based reinforcement learning algorithm that uses a neural network to estimate the expected future rewards associated with available actions.

The agent learns a policy by estimating Q-values for the possible actions in each observed state.

This project uses Stable-Baselines3 to implement DQN, with PyTorch providing the underlying neural network framework.

### Reward Shaping

Reward shaping introduces additional reward signals to guide an agent towards useful behaviours.

The original environment reward is combined with manually designed shaping rewards.

The four strategies investigated in this project are described below.

## 5. Reward-Shaping Experiments

### Experiment 1: Velocity-Based Reward

This strategy rewards the magnitude of the car's velocity, regardless of its direction.

**Reward component:**

`5.0 × abs(velocity)`

The intention is to encourage the agent to develop momentum in either direction.

This is important because moving backwards can help the car build sufficient momentum to climb the opposite slope.

### Experiment 2: Uphill Movement Reward

This strategy combines bidirectional momentum rewards with an additional reward for moving uphill.

The terrain height is:

`h(x) = 0.45 × sin(3x) + 0.55`

Its slope is proportional to:

`cos(3x)`

The uphill movement condition is:

`velocity × cos(3 × position) > 0`

When the condition is satisfied, the agent receives an additional uphill reward.

**Reward components:**

- Momentum coefficient: 5.0
- Uphill coefficient: 5.0

The shaping reward is:

`Momentum Reward + Uphill Reward`

This strategy encourages momentum while providing additional feedback when the car moves in the direction of increasing terrain height.

### Experiment 3: Forward Progress Reward

This strategy rewards positive changes in the car's position.

**Reward component:**

`20.0 × max(position_change, 0)`

Backward movement is not directly penalised.

The objective is to encourage forward progress towards the goal without explicitly rewarding velocity or uphill movement.

### Experiment 4: Adaptive Combined Reward

The adaptive strategy combines:

- Bidirectional momentum reward.
- Uphill movement reward.
- Conditional forward progress reward.

The forward progress reward is activated only when the absolute velocity reaches the minimum threshold of 0.03.

**Reward components:**

- Momentum coefficient: 5.0
- Uphill coefficient: 5.0
- Forward progress coefficient: 20.0
- Momentum threshold: 0.03

The intention is to encourage the agent to develop sufficient momentum before receiving additional rewards for forward progress.

## 6. Training Configuration

The four reward strategies were trained using the following DQN configuration:

| Parameter | Value |
|---|---:|
| Algorithm | DQN |
| Learning rate | 0.0001 |
| Buffer size | 100,000 |
| Learning starts | 100 |
| Batch size | 32 |
| Discount factor (Gamma) | 0.99 |
| Exploration fraction | 0.30 |
| Initial exploration rate | 1.00 |
| Final exploration rate | 0.05 |
| Target network update interval | 10,000 |
| Training timesteps | 300,000 |
| Training seed | 42 |

The models were trained using Stable-Baselines3.

TensorBoard was used to record training metrics, including:

- Episode reward mean.
- Episode length mean.
- Exploration rate.
- Learning rate.
- Training loss.
- Training speed.

## 7. Evaluation Methodology

All four reward strategies were evaluated using the original, unmodified `MountainCar-v0` environment.

This ensures that the comparison measures actual task performance rather than improvements in artificially shaped rewards.

### Evaluation Configuration

| Parameter | Value |
|---|---|
| Evaluation episodes | 20 per strategy |
| Evaluation seeds | 1000–1019 |
| Prediction mode | Deterministic |
| Environment | Original MountainCar-v0 |
| Success condition | Goal reached (`terminated=True`) |

### Evaluation Metrics

**Mean Reward:** Average cumulative original environment reward across evaluation episodes.

**Mean Episode Length:** Average number of timesteps required to complete an episode.

**Success Rate:** Percentage of evaluation episodes in which the agent successfully reached the goal.

The success rate is calculated as:

`(Successful Episodes / Total Evaluation Episodes) × 100`

## 8. Experimental Results

### Final Performance Comparison

The following results were obtained from the evaluation of the four retrained models.

| Strategy | Mean Reward | Mean Steps | Successes | Success Rate |
|---|---:|---:|---:|---:|
| Velocity | -171.20 | 171.20 | 15/20 | 75% |
| **Uphill** | **-144.35** | **144.35** | **20/20** | **100%** |
| Forward | -200.00 | 200.00 | 0/20 | 0% |
| Adaptive | -166.35 | 166.35 | 15/20 | 75% |

### Training Performance

The following TensorBoard curves compare the learning progress of the four reward strategies over approximately 300,000 training timesteps.

![MountainCar DQN Training Curves](results/tensorboard_training_curves.png)

The charts show the progression of:

- **Mean Episode Reward:** How the average training reward changed during learning.
- **Mean Episode Length:** How the average number of timesteps per episode changed during learning.

The Adaptive strategy achieved the highest final recorded training episode reward, while the Uphill strategy achieved the best evaluation success rate.

This illustrates why training reward alone should not determine which policy performs best. Evaluation using the original environment provides a more direct measure of task performance.

### Training Metrics

The final recorded TensorBoard metrics for the retrained models were:

| Strategy | Episode Length Mean | Episode Reward Mean | Training Loss |
|---|---:|---:|---:|
| Velocity | 143.09 | -123.62 | 0.003266 |
| Uphill | 135.83 | -105.71 | 0.006891 |
| Forward | 199.58 | -177.30 | 0.000514 |
| Adaptive | 143.53 | -79.06 | 0.009894 |

These are training metrics and should not be confused with the original-environment evaluation results.

### Trained Agent Demonstration

The following animation demonstrates the best-performing Uphill DQN agent navigating the MountainCar environment and successfully reaching the goal.

![Uphill DQN Agent Demonstration](results/uphill_agent_demo.gif)

**Demonstration results:**

| Metric | Result |
|---|---|
| Reward strategy | Uphill |
| Evaluation seed | 1000 |
| Steps to goal | 143 |
| Total original environment reward | -143 |
| Goal reached | Yes |

## 9. Results Analysis and Discussion

### Best Performing Strategy: Uphill

The uphill strategy achieved the strongest observed performance, successfully completing all 20 evaluation episodes.

It also achieved the best mean reward (-144.35) and mean episode length (144.35).

This suggests that combining bidirectional momentum rewards with additional feedback for uphill movement was particularly effective in this experiment.

### Velocity-Based Strategy

The velocity strategy achieved a 75% success rate.

Rewarding velocity magnitude in both directions appears useful because the MountainCar problem requires the agent to build momentum rather than simply move towards the goal.

### Forward Progress Strategy

The forward strategy achieved a 0% success rate.

The agent did not reach the goal in any of the 20 evaluation episodes.

This highlights a limitation of relying on positive positional progress alone in an environment where backward movement is an important part of the solution.

### Adaptive Strategy

The adaptive strategy achieved a 75% success rate.

Although it combined momentum, uphill movement and conditional forward progress, it did not outperform the simpler uphill strategy.

This suggests that adding more reward components does not necessarily improve learning performance.

### Overall Observation

The experimental results indicate that the design of the reward signal can substantially influence the behaviour learned by a DQN agent.

In particular, rewarding uphill movement in addition to bidirectional momentum produced the strongest observed result in this comparison.

However, the evaluation involved 20 episodes per strategy and one training seed. Further experiments using multiple training seeds and larger evaluation sets would be required to establish the robustness of these findings.

## 10. Project Structure

```text
Reinfocement_Learning_Mountain_Car_DQN/
│
├── models/
│   ├── dqn_mountaincar_baseline.zip
│   ├── dqn_mountaincar_exp1.zip
│   ├── dqn_mountaincar_exp2.zip
│   ├── dqn_mountaincar_exp3.zip
│   ├── dqn_mountaincar_exp4.zip
│   ├── dqn_mountaincar_progress.zip
│   ├── dqn_mountaincar_combined.zip
│   ├── dqn_mountaincar_velocity.zip
│   ├── dqn_mountaincar_uphill.zip
│   ├── dqn_mountaincar_forward.zip
│   ├── dqn_mountaincar_adaptive.zip
│   └── ... retrained model files
│
├── src/
│   ├── environment.py
│   ├── evaluate_agent.py
│   ├── evaluate_exp2_original.py
│   ├── inspect_policy.py
│   ├── inspect_q_values.py
│   ├── reward_wrapper.py
│   ├── test_phase_transition.py
│   ├── test_reward_wrapper.py
│   ├── test_time_transition.py
│   ├── train.py
│   ├── train_exp1.py
│   ├── train_exp2.py
│   ├── train_exp3.py
│   └── train_exp4.py
│
├── results/
│   ├── tensorboard_training_curves.png
│   └── uphill_agent_demo.gif
│
├── mountain_car_experiments.py
├── mountain_car_experiments2.py
├── evaluate_retrained_models.py
├── create_training_curves.py
├── create_agent_demo.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 11. Technologies Used

- **Python:** Main programming language.
- **Gymnasium:** Reinforcement learning environment.
- **Stable-Baselines3:** DQN implementation.
- **PyTorch:** Deep learning framework.
- **NumPy:** Numerical computations.
- **Pandas:** Data handling.
- **Matplotlib:** Data visualisation.
- **TensorBoard:** Training metrics and monitoring.
- **ImageIO:** GIF generation.
- **Git and GitHub:** Version control and project hosting.

## 12. Installation and Usage

### Step 1: Clone the repository

```bash
git clone https://github.com/agnesebere/Reinfocement_Learning_Mountain_Car_DQN.git
cd Reinfocement_Learning_Mountain_Car_DQN
```

### Step 2: Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Train the models

The project contains scripts for the baseline, initial experiments and reward-strategy experiments.

For the four reward strategies, run:

```bash
python mountain_car_experiments2.py
```

### Step 5: Evaluate the retrained models

```bash
python evaluate_retrained_models.py
```

### Step 6: Generate training curves

After training and retaining the corresponding TensorBoard event logs, run:

```bash
python create_training_curves.py
```

The generated chart will be saved to:

```text
results/tensorboard_training_curves.png
```

### Step 7: Generate the agent demonstration

```bash
python create_agent_demo.py
```

The generated GIF will be saved to:

```text
results/uphill_agent_demo.gif
```

### Step 8: Monitor training with TensorBoard

```bash
tensorboard --logdir=logs
```

Open the local TensorBoard address displayed in your terminal to inspect the training metrics.

## 13. Future Improvements

Potential future improvements include:

- Evaluating models across multiple independent training seeds.
- Increasing the number of evaluation episodes.
- Conducting systematic reward coefficient tuning.
- Comparing DQN with other reinforcement learning algorithms such as PPO and A2C.
- Investigating alternative reward-shaping techniques.
- Analysing learned policies and Q-values.
- Comparing training stability and sample efficiency across reward strategies.

## 14. Conclusion

This project investigated the effect of manually designed reward-shaping strategies on DQN performance in the MountainCar-v0 environment.

Four strategies were implemented and evaluated using the original environment.

The uphill reward strategy achieved the strongest observed performance, reaching a 100% success rate across 20 evaluation episodes.

The forward-only strategy failed to reach the goal, highlighting the importance of backward movement and momentum in solving the MountainCar problem.

The TensorBoard training curves provide additional insight into how the different reward strategies influenced learning, while the animated demonstration shows the successful behaviour of the trained Uphill agent.

Overall, the experiments demonstrate that reward engineering is an important consideration in reinforcement learning and that a carefully designed reward signal can encourage more effective agent behaviour.

---

**Project:** MountainCar-v0 DQN and Reward Shaping Experiments  
**Algorithm:** Deep Q-Network (DQN)  
**Environment:** Gymnasium MountainCar-v0  
**Best observed strategy:** Uphill Reward Shaping  
**Best observed evaluation success rate:** 100% (20/20 episodes)