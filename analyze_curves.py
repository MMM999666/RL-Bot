"""
Analyseert TensorBoard logs en maakt een samenvatting van de training curves.

Gebruik:
1. Zorg dat de training heeft gedraaid (map ./tensorboard bestaat)
2. Run: python analyze_curves.py
"""

import os
import glob
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import matplotlib.pyplot as plt
import numpy as np

def find_latest_log():
    """Vindt de meest recente TensorBoard log map."""
    log_dirs = glob.glob("./tensorboard/PPO_*")
    if not log_dirs:
        log_dirs = glob.glob("./tensorboard/*")
    if not log_dirs:
        return None
    return max(log_dirs, key=os.path.getmtime)

def load_scalars(log_dir):
    """Laadt de belangrijkste scalar metrics."""
    ea = EventAccumulator(log_dir)
    ea.Reload()

    tags = ea.Tags().get("scalars", [])
    data = {}

    for tag in ["rollout/ep_rew_mean", "rollout/ep_len_mean",
                "train/approx_kl", "train/clip_fraction",
                "train/explained_variance", "train/entropy_loss"]:
        if tag in tags:
            events = ea.Scalars(tag)
            steps = [e.step for e in events]
            values = [e.value for e in events]
            data[tag] = (steps, values)

    return data

def plot_curves(data, output_path="training_curves.png"):
    """Maakt een overzichtsgrafiek."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle("RL-Bot Training Curves", fontsize=16)

    metrics = [
        ("rollout/ep_rew_mean", "Episode Reward Mean", "Beloning"),
        ("rollout/ep_len_mean", "Episode Length Mean", "Lengte"),
        ("train/approx_kl", "Approx KL", "KL Divergence"),
        ("train/clip_fraction", "Clip Fraction", "Clip Fraction"),
        ("train/explained_variance", "Explained Variance", "Variance"),
        ("train/entropy_loss", "Entropy Loss", "Entropy"),
    ]

    for ax, (tag, title, ylabel) in zip(axes.flat, metrics):
        if tag in data:
            steps, values = data[tag]
            ax.plot(steps, values, linewidth=1.5)
            ax.set_title(title)
            ax.set_xlabel("Steps")
            ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.3)
        else:
            ax.set_title(f"{title} (geen data)")
            ax.text(0.5, 0.5, "Geen data", ha="center", va="center")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"Grafiek opgeslagen: {output_path}")
    return output_path

def print_summary(data):
    """Print een tekstuele samenvatting."""
    print("\n" + "="*50)
    print("TRAINING CURVE SAMENVATTING")
    print("="*50)

    if "rollout/ep_rew_mean" in data:
        steps, values = data["rollout/ep_rew_mean"]
        print(f"Episode Reward: {values[0]:.2f} → {values[-1]:.2f} (stijging: {values[-1]-values[0]:+.2f})")
        print(f"Beste beloning: {max(values):.2f} bij stap {steps[values.index(max(values))]}")

    if "train/approx_kl" in data:
        _, kl = data["train/approx_kl"]
        avg_kl = np.mean(kl[-50:]) if len(kl) > 50 else np.mean(kl)
        print(f"Gemiddelde KL (laatste 50): {avg_kl:.4f} {'(OK)' if avg_kl < 0.03 else '(hoog!)'}")

    if "train/explained_variance" in data:
        _, var = data["train/explained_variance"]
        print(f"Explained Variance (laatste): {var[-1]:.3f}")

    print("="*50 + "\n")

def main():
    log_dir = find_latest_log()
    if not log_dir:
        print("Geen TensorBoard logs gevonden in ./tensorboard/")
        print("Run eerst de training: python train.py")
        return

    print(f"Log map gevonden: {log_dir}")
    data = load_scalars(log_dir)

    if not data:
        print("Geen bruikbare scalar data gevonden.")
        return

    print_summary(data)
    plot_curves(data)

if __name__ == "__main__":
    main()
