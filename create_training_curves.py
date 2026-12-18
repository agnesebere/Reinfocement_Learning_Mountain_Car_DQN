
import os
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing import event_accumulator

LOG_DIR = "logs"
OUTPUT_DIR = "results"

STRATEGIES = {
    "Velocity": "DQN_velocity_retrain_4",
    "Uphill": "DQN_uphill_retrain_1",
    "Forward": "DQN_forward_retrain_1",
    "Adaptive": "DQN_adaptive_retrain_1",
}

METRICS = [
    ("rollout/ep_rew_mean", "Mean Episode Reward"),
    ("rollout/ep_len_mean", "Mean Episode Length"),
]

os.makedirs(OUTPUT_DIR, exist_ok=True)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

fig.suptitle(
    "MountainCar DQN: Training Performance",
    fontsize=17,
    fontweight="bold"
)

for ax, (tag, title) in zip(axes, METRICS):

    for strategy, folder in STRATEGIES.items():

        path = os.path.join(LOG_DIR, folder)

        ea = event_accumulator.EventAccumulator(
            path,
            size_guidance={"scalars": 0}
        )
        ea.Reload()

        if tag not in ea.Tags()["scalars"]:
            print(f"Missing {tag} in {folder}")
            continue

        events = ea.Scalars(tag)

        steps = [event.step for event in events]
        values = [event.value for event in events]

        ax.plot(steps, values, label=strategy)

    ax.set_title(title)
    ax.set_xlabel("Training Timesteps")
    ax.set_ylabel(title)
    ax.grid(True, alpha=0.3)
    ax.legend()

plt.tight_layout()

output_path = os.path.join(
    OUTPUT_DIR,
    "tensorboard_training_curves.png"
)

plt.savefig(output_path, dpi=200, bbox_inches="tight")
plt.close()

print(f"Training curves saved to: {output_path}")
