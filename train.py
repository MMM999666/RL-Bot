"""
Volledige training script voor RL-Bot met RLGym.

Vereisten:
- Rocket League + BakkesMod + RLGym plugin
- pip install rlgym stable-baselines3 rlgym-tools
"""

from rlgym.envs import Match
from rlgym.utils.reward_functions import CombinedReward
from rlgym.utils.reward_functions.common_rewards import (
    VelocityPlayerToBallReward,
    VelocityBallToGoalReward,
    EventReward,
    FaceBallReward,
    TouchBallReward,
    LiuDistanceBallToGoalReward,
    LiuDistancePlayerToBallReward,
    VelocityReward,
    SaveBoostReward,
)
from rlgym_tools.sb3_utils import SB3MultipleInstanceEnv
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
import os

def get_reward_function():
    """
    Uitgebreide beloningsfunctie met alles wat praktisch nuttig is.
    """
    return CombinedReward(
        (
            # Basis
            VelocityPlayerToBallReward(),
            VelocityBallToGoalReward(),
            TouchBallReward(),
            FaceBallReward(),
            # Afstand
            LiuDistancePlayerToBallReward(),
            LiuDistanceBallToGoalReward(),
            # Boost & snelheid
            SaveBoostReward(),
            VelocityReward(),
            # Events
            EventReward(
                goal=1.0,
                team_goal=1.0,
                concede=-1.0,
                touch=0.05,
                shot=0.3,
                save=0.4,
                demo=0.1,
            ),
        ),
        (
            0.05,   # VelocityPlayerToBall
            0.15,   # VelocityBallToGoal
            0.3,    # TouchBall
            0.02,   # FaceBall
            0.1,    # DistancePlayerToBall
            0.15,   # DistanceBallToGoal
            0.02,   # SaveBoost
            0.01,   # Velocity
            1.0,    # EventReward
        ),
    )

def get_match():
    return Match(
        reward_function=get_reward_function(),
        terminal_conditions=[],
        obs_builder=None,          # Default AdvancedObsBuilder
        action_parser=None,        # Default ContinuousAction
        state_setter=None,         # Default
        team_size=1,
        tick_skip=8,
    )

def main():
    print("Starting full RLGym training...")
    print("Zorg dat Rocket League + BakkesMod + RLGym plugin draaien.")

    os.makedirs("./checkpoints", exist_ok=True)
    os.makedirs("./tensorboard", exist_ok=True)

    env = SB3MultipleInstanceEnv(
        match_func_or_matches=get_match,
        num_instances=1,
        wait_time=90,
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=50_000,
        save_path="./checkpoints/",
        name_prefix="rlbot_model",
    )

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        tensorboard_log="./tensorboard/",
    )

    model.learn(
        total_timesteps=10_000_000,
        callback=checkpoint_callback,
        progress_bar=True,
    )

    model.save("rocket_league_bot")
    print("Training klaar → rocket_league_bot.zip")

    env.close()

if __name__ == "__main__":
    main()
