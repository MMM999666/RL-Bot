"""
RLBot bot die een getraind model kan laden.
"""

from rlbot.agents.base_agent import BaseAgent, SimpleControllerState
from rlbot.utils.structures.game_data_struct import GameTickPacket
import numpy as np
import os
from decision_network import model, make_decision, load_model

class NexusRLBot(BaseAgent):
    def initialize_agent(self):
        model_path = os.path.join(os.path.dirname(__file__), "rocket_league_bot.zip")
        if os.path.exists(model_path):
            try:
                # Probeer getraind model te laden (Stable-Baselines3 formaat)
                from stable_baselines3 import PPO
                self.sb3_model = PPO.load(model_path)
                self.use_sb3 = True
                print("Getraind SB3 model geladen")
            except Exception as e:
                print(f"Kon SB3 model niet laden: {e}")
                self.use_sb3 = False
        else:
            self.use_sb3 = False
            print("Geen getraind model gevonden → gebruik basis netwerk")

        self.model = model
        self.model.eval()

    def get_output(self, packet: GameTickPacket) -> SimpleControllerState:
        car = packet.game_cars[self.index]
        ball = packet.game_ball

        # Uitgebreide observatie
        obs = np.array([
            car.physics.location.x / 4096.0,
            car.physics.location.y / 5120.0,
            car.physics.location.z / 2044.0,
            car.physics.velocity.x / 2300.0,
            car.physics.velocity.y / 2300.0,
            car.physics.velocity.z / 2300.0,
            car.physics.rotation.pitch / 3.14159,
            car.physics.rotation.yaw / 3.14159,
            car.physics.rotation.roll / 3.14159,
            ball.physics.location.x / 4096.0,
            ball.physics.location.y / 5120.0,
            ball.physics.location.z / 2044.0,
            ball.physics.velocity.x / 6000.0,
            ball.physics.velocity.y / 6000.0,
            ball.physics.velocity.z / 6000.0,
            car.boost / 100.0,
            float(car.has_wheel_contact),
            float(car.jumped),
            float(car.double_jumped),
            float(car.is_super_sonic),
        ], dtype=np.float32)

        if len(obs) < 20:
            obs = np.pad(obs, (0, 20 - len(obs)))

        if self.use_sb3:
            action, _ = self.sb3_model.predict(obs, deterministic=True)
            # SB3 continuous action is meestal al in [-1, 1]
            controls = SimpleControllerState()
            controls.throttle = float(action[0])
            controls.steer = float(action[1])
            controls.pitch = float(action[2])
            controls.yaw = float(action[3])
            controls.roll = float(action[4])
            controls.jump = bool(action[5] > 0)
            controls.boost = bool(action[6] > 0)
            controls.handbrake = bool(action[7] > 0)
            return controls
        else:
            actions = make_decision(obs)
            controls = SimpleControllerState()
            controls.throttle = actions["throttle"]
            controls.steer = actions["steer"]
            controls.pitch = actions["pitch"]
            controls.yaw = actions["yaw"]
            controls.roll = actions["roll"]
            controls.jump = actions["jump"]
            controls.boost = actions["boost"]
            controls.handbrake = actions["handbrake"]
            return controls
