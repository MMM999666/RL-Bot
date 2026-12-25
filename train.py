"""
Training skeleton voor RL-Bot met RLGym + Stable-Baselines3.

Vereisten:
- Rocket League + BakkesMod
- pip install rlgym stable-baselines3

Dit is een basisvoorbeeld. Pas de reward function en hyperparameters aan naar wens.
"""

from rlgym.api import RLGym
from rlgym.envs import Match
from rlgym_tools.sb3_utils import SB3MultipleInstanceEnv
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
import os

def get_match():
    """
    Maak een Match configuratie.
    Pas team size, tick skip, etc. aan indien nodig.
    """
    return Match(
        reward_function=None,  # Vervang door je eigen reward (bijv. CombinedReward)
        terminal_conditions=[],
        obs_builder=None,      # Standaard of custom ObsBuilder
        action_parser=None,    # Standaard of custom ActionParser
        state_setter=None,
        team_size=1,
        tick_skip=8,
    )

def main():
    print("Starting RLGym training...")
    print("Zorg dat Rocket League + BakkesMod draaien en dat de RLBot / RLGym plugin actief is.")

    # Maak meerdere environment instances voor snellere training
    env = SB3MultipleInstanceEnv(
        match_func_or_matches=get_match,
        num_instances=1,  # Verhoog voor meer parallelle matches (meer RAM/CPU)
        wait_time=60,
    )

    # Checkpoint callback
    checkpoint_callback = CheckpointCallback(
        save_freq=100_000,
        save_path="./checkpoints/",
        name_prefix="rlbot_model",
    )

    # PPO model
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        tensorboard_log="./tensorboard/",
    )

    # Train
    model.learn(
        total_timesteps=5_000_000,
        callback=checkpoint_callback,
        progress_bar=True,
    )

    # Sla het model op
    model.save("rocket_league_bot")
    print("Training klaar. Model opgeslagen als rocket_league_bot.zip")

    env.close()

if __name__ == "__main__":
    main()
