"""
Training script voor RL-Bot met RLGym + Stable-Baselines3.

Vereisten:
- Rocket League + BakkesMod
- pip install rlgym stable-baselines3 rlgym-tools
"""

from rlgym.api import RLGym
from rlgym.envs import Match
from rlgym.utils.reward_functions import CombinedReward
from rlgym.utils.reward_functions.common_rewards import (
    VelocityPlayerToBallReward,
    VelocityBallToGoalReward,
    EventReward,
    FaceBallReward,
    TouchBallReward,
)
from rlgym_tools.sb3_utils import SB3MultipleInstanceEnv
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
import os

def get_reward_function():
    """
    Concrete beloningsfunctie voor een basis Rocket League bot.
    
    Beloningen:
    - Snelheid richting de bal
    - Bal richting het doel van de tegenstander
    - Bal aanraken
    - Naar de bal kijken
    - Goal / save / demo events
    """
    return CombinedReward(
        (
            VelocityPlayerToBallReward(),
            VelocityBallToGoalReward(),
            TouchBallReward(),
            FaceBallReward(),
            EventReward(
                goal=1.0,
                team_goal=1.0,
                concede=-1.0,
                touch=0.1,
                shot=0.5,
                save=0.5,
                demo=0.1,
            ),
        ),
        (0.1, 0.2, 0.5, 0.05, 1.0),  # gewichten
    )

def get_match():
    """Maak een Match configuratie met de beloningsfunctie."""
    return Match(
        reward_function=get_reward_function(),
        terminal_conditions=[],
        obs_builder=None,
        action_parser=None,
        state_setter=None,
        team_size=1,
        tick_skip=8,
    )

def main():
    print("Starting RLGym training...")
    print("Zorg dat Rocket League + BakkesMod draaien en dat de RLGym plugin actief is.")

    os.makedirs("./checkpoints", exist_ok=True)
    os.makedirs("./tensorboard", exist_ok=True)

    env = SB3MultipleInstanceEnv(
        match_func_or_matches=get_match,
        num_instances=1,
        wait_time=60,
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=100_000,
        save_path="./checkpoints/",
        name_prefix="rlbot_model",
    )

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

    model.learn(
        total_timesteps=5_000_000,
        callback=checkpoint_callback,
        progress_bar=True,
    )

    model.save("rocket_league_bot")
    print("Training klaar. Model opgeslagen als rocket_league_bot.zip")

    env.close()

if __name__ == "__main__":
    main()
