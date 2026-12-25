"""
Geoptimaliseerde training voor de sterkste mogelijke RL-Bot.
Met Advanced Observation Builder en Advanced Rewards.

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

from advanced_obs import AdvancedObsBuilder
from advanced_rewards import KickoffReward, BoostPickupReward
from fast_obs import FastStackedAttentionObs

class StrongAerialReward:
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

        if ball_height < 200 and dist > 400:
            return 0.0

        height_reward = min(height / 1500.0, 1.0)
        vel = car.linear_velocity
        speed = np.linalg.norm(vel)
        speed_reward = min(speed / 2000.0, 1.0)
        proximity = max(0, 1.0 - dist / 500.0)

        return (height_reward * 0.3 + speed_reward * 0.4 + proximity * 0.8)

def get_reward_function():
    return CombinedReward(
        (
            VelocityPlayerToBallReward(),
            VelocityBallToGoalReward(),
            TouchBallReward(),
            LiuDistancePlayerToBallReward(),
            LiuDistanceBallToGoalReward(),
            FaceBallReward(),
            SaveBoostReward(),
            VelocityReward(),
            StrongAerialReward(min_height=300),
            KickoffReward(),
            BoostPickupReward(),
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
            0.12,   # TouchBall
            0.04,   # DistancePlayerToBall
            0.08,   # DistanceBallToGoal
            0.01,   # FaceBall
            0.02,   # SaveBoost
            0.01,   # Velocity
            0.15,   # StrongAerialReward
            0.05,   # KickoffReward
            0.03,   # BoostPickupReward
            1.5,    # EventReward
        ),
    )

def get_match(team_size=1, use_fast_obs=True):
    if use_fast_obs:
        obs_builder = FastStackedAttentionObs(stack_size=2)
    else:
        obs_builder = AdvancedObsBuilder()

    return Match(
        reward_function=get_reward_function(),
        terminal_conditions=[],
        obs_builder=obs_builder,
        action_parser=None,
        state_setter=None,
        team_size=team_size,
        tick_skip=8,
    )

def main():
    print("Starting optimized RLGym training...")
    print("Zorg dat Rocket League + BakkesMod + RLGym plugin draaien.")

    TEAM_SIZE = 1
    NUM_INSTANCES = 2
    USE_FAST_OBS = True

    os.makedirs("./checkpoints", exist_ok=True)
    os.makedirs("./tensorboard", exist_ok=True)

    def match_func():
        return get_match(team_size=TEAM_SIZE, use_fast_obs=USE_FAST_OBS)

    env = SB3MultipleInstanceEnv(
        match_func_or_matches=match_func,
        num_instances=NUM_INSTANCES,
        wait_time=120,
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=50_000,
        save_path="./checkpoints/",
        name_prefix="rlbot_best",
    )

    # Geoptimaliseerde hyperparameters voor Rocket League
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=3e-4,          # iets hoger voor snellere progressie
        n_steps=2048,                # kortere rollouts voor stabielere updates
        batch_size=256,              # kleinere batches voor betere gradient
        n_epochs=10,
        gamma=0.99,                  # standaard discount
        gae_lambda=0.95,
        clip_range=0.2,
        clip_range_vf=0.2,
        ent_coef=0.01,               # iets meer exploratie
        vf_coef=0.5,
        max_grad_norm=0.5,
        target_kl=0.03,              # vroegtijdig stoppen bij te grote updates
        tensorboard_log="./tensorboard/",
    )

    model.learn(
        total_timesteps=15_000_000,  # iets minder, maar efficiënter
        callback=checkpoint_callback,
        progress_bar=True,
    )

    model.save("rocket_league_bot")
    print("Training klaar → rocket_league_bot.zip")

    env.close()

if __name__ == "__main__":
    main()
