"""
Geoptimaliseerde training voor de sterkste mogelijke RL-Bot.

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

class StrongAerialReward:
    """
    Sterke aerial beloning: beloont alleen nuttige aerials (dicht bij de bal, hoge snelheid).
    """
    def __init__(self, min_height=300):
        self.min_height = min_height

    def reset(self, initial_state):
        pass

    def get_reward(self, player, state, previous_action):
        if player.on_ground:
            return 0.0

        car = player.car_data
        height = car.position[2]
        if height < self.min_height:
            return 0.0

        dist = np.linalg.norm(car.position - state.ball.position)
        ball_height = state.ball.position[2]

        # Alleen belonen als de bal ook hoog is of dichtbij
        if ball_height < 200 and dist > 400:
            return 0.0

        # Hoogte + snelheid richting bal
        height_reward = min(height / 1500.0, 1.0)
        vel = car.linear_velocity
        speed = np.linalg.norm(vel)
        speed_reward = min(speed / 2000.0, 1.0)

        # Extra als dicht bij de bal in de lucht
        proximity = max(0, 1.0 - dist / 500.0)

        return (height_reward * 0.3 + speed_reward * 0.4 + proximity * 0.8)

def get_reward_function():
    """
    Geoptimaliseerde beloningsfunctie gericht op competitief spelen.
    """
    return CombinedReward(
        (
            # Kern: bal en doel
            VelocityPlayerToBallReward(),
            VelocityBallToGoalReward(),
            TouchBallReward(),
            # Positionering
            LiuDistancePlayerToBallReward(),
            LiuDistanceBallToGoalReward(),
            FaceBallReward(),
            # Resources
            SaveBoostReward(),
            VelocityReward(),
            # Aerials
            StrongAerialReward(min_height=300),
            # Events (hoogste gewicht)
            EventReward(
                goal=1.0,
                team_goal=1.0,
                concede=-1.5,
                touch=0.02,
                shot=0.5,
                save=0.6,
                demo=0.15,
            ),
        ),
        (
            0.03,   # VelocityPlayerToBall
            0.20,   # VelocityBallToGoal
            0.15,   # TouchBall
            0.05,   # DistancePlayerToBall
            0.10,   # DistanceBallToGoal
            0.01,   # FaceBall
            0.03,   # SaveBoost
            0.01,   # Velocity
            0.20,   # StrongAerialReward
            1.5,    # EventReward (hoogste)
        ),
    )

def get_match(team_size=1):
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
    print("Starting optimized RLGym training (best possible)...")
    print("Zorg dat Rocket League + BakkesMod + RLGym plugin draaien.")

    # Aanbevolen: start met 1v1, later 2v2
    TEAM_SIZE = 1
    NUM_INSTANCES = 2  # Verhoog als je genoeg RAM hebt

    os.makedirs("./checkpoints", exist_ok=True)
    os.makedirs("./tensorboard", exist_ok=True)

    def match_func():
        return get_match(team_size=TEAM_SIZE)

    env = SB3MultipleInstanceEnv(
        match_func_or_matches=match_func,
        num_instances=NUM_INSTANCES,
        wait_time=120,
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=25_000,
        save_path="./checkpoints/",
        name_prefix="rlbot_best",
    )

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=1e-4,
        n_steps=4096,
        batch_size=512,
        n_epochs=10,
        gamma=0.995,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.005,
        vf_coef=0.5,
        max_grad_norm=0.5,
        tensorboard_log="./tensorboard/",
    )

    model.learn(
        total_timesteps=20_000_000,
        callback=checkpoint_callback,
        progress_bar=True,
    )

    model.save("rocket_league_bot")
    print("Training klaar → rocket_league_bot.zip")

    env.close()

if __name__ == "__main__":
    main()
