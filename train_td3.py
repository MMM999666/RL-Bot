"""
TD3 training voor RL-Bot (vergelijking met SAC).

TD3 is ook off-policy, maar deterministisch (geen entropy).
"""

from rlgym.envs import Match
from rlgym_tools.sb3_utils import SB3MultipleInstanceEnv
from stable_baselines3 import TD3
from stable_baselines3.common.callbacks import CheckpointCallback
import os

from train import get_match

def main():
    print("Starting TD3 training (vergelijking met SAC)...")
    print("Zorg dat Rocket League + BakkesMod + RLGym plugin draaien.")

    TEAM_SIZE = 1
    NUM_INSTANCES = 2

    os.makedirs("./checkpoints", exist_ok=True)
    os.makedirs("./tensorboard_td3", exist_ok=True)

    def match_func():
        return get_match(team_size=TEAM_SIZE, use_fast_obs=True)

    env = SB3MultipleInstanceEnv(
        match_func_or_matches=match_func,
        num_instances=NUM_INSTANCES,
        wait_time=120,
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=50_000,
        save_path="./checkpoints/",
        name_prefix="rlbot_td3",
    )

    model = TD3(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=3e-4,
        buffer_size=1_000_000,
        learning_starts=10_000,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        train_freq=1,
        gradient_steps=1,
        policy_delay=2,
        target_policy_noise=0.2,
        target_noise_clip=0.5,
        tensorboard_log="./tensorboard_td3/",
    )

    model.learn(
        total_timesteps=5_000_000,
        callback=checkpoint_callback,
        progress_bar=True,
    )

    model.save("rocket_league_bot_td3")
    print("TD3 training klaar → rocket_league_bot_td3.zip")

    env.close()

if __name__ == "__main__":
    main()
