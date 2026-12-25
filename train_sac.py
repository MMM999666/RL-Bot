"""
SAC training voor RL-Bot (vergelijking met PPO).

SAC is off-policy en vaak sample-efficienter, maar kan trager zijn per update.
"""

from rlgym.envs import Match
from rlgym_tools.sb3_utils import SB3MultipleInstanceEnv
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback
import os

from train import get_match  # hergebruik reward + obs

def main():
    print("Starting SAC training (vergelijking met PPO)...")
    print("Zorg dat Rocket League + BakkesMod + RLGym plugin draaien.")

    TEAM_SIZE = 1
    NUM_INSTANCES = 2

    os.makedirs("./checkpoints", exist_ok=True)
    os.makedirs("./tensorboard_sac", exist_ok=True)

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
        name_prefix="rlbot_sac",
    )

    model = SAC(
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
        ent_coef="auto",
        tensorboard_log="./tensorboard_sac/",
    )

    model.learn(
        total_timesteps=5_000_000,  # SAC is vaak efficiënter, dus minder stappen
        callback=checkpoint_callback,
        progress_bar=True,
    )

    model.save("rocket_league_bot_sac")
    print("SAC training klaar → rocket_league_bot_sac.zip")

    env.close()

if __name__ == "__main__":
    main()
