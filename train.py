"""
Volledige training script voor RL-Bot met RLGym (multi-agent + aerial).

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
import numpy as np

class AerialReward:
    """
    Beloning voor aerials: hoogte + snelheid in de lucht + bal aanraken in de lucht.
    """
    def __init__(self, min_height=200):
        self.min_height = min_height

    def reset(self, initial_state):
        pass

    def get_reward(self, player, state, previous_action):
        car = player.car_data
        height = car.position[2]
        if height < self.min_height or player.on_ground:
            return 0.0

        # Beloning voor hoogte
        height_reward = (height - self.min_height) / 1000.0

        # Beloning voor verticale snelheid
        vel_z = car.linear_velocity[2]
        vel_reward = max(0, vel_z / 1000.0)

        # Extra als de bal ook hoog is en dichtbij
        ball_height = state.ball.position[2]
        dist = np.linalg.norm(car.position - state.ball.position)
        ball_reward = 0.0
        if ball_height > self.min_height and dist < 300:
            ball_reward = 0.5

        return height_reward + vel_reward + ball_reward

def get_reward_function():
    """
    Uitgebreide beloningsfunctie met aerial support.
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
            # Aerial
            AerialReward(min_height=250),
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
            0.25,   # TouchBall
            0.02,   # FaceBall
            0.08,   # DistancePlayerToBall
            0.12,   # DistanceBallToGoal
            0.02,   # SaveBoost
            0.01,   # Velocity
            0.15,   # AerialReward
            1.0,    # EventReward
        ),
    )

def get_match(team_size=1):
    """
    Match configuratie. Zet team_size=2 of 3 voor multi-agent.
    """
    return Match(
        reward_function=get_reward_function(),
        terminal_conditions=[],
        obs_builder=None,
        action_parser=None,
        state_setter=None,
        team_size=team_size,
        tick_skip=8,
    )

def main():
    print("Starting full RLGym training (multi + aerial)...")
    print("Zorg dat Rocket League + BakkesMod + RLGym plugin draaien.")

    # Kies team size: 1 = 1v1, 2 = 2v2, 3 = 3v3
    TEAM_SIZE = 1
    NUM_INSTANCES = 1  # Verhoog voor meer parallelle matches (meer RAM)

    os.makedirs("./checkpoints", exist_ok=True)
    os.makedirs("./tensorboard", exist_ok=True)

    def match_func():
        return get_match(team_size=TEAM_SIZE)

    env = SB3MultipleInstanceEnv(
        match_func_or_matches=match_func,
        num_instances=NUM_INSTANCES,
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
