"""
RLBot bot die het lokale neurale netwerk gebruikt om beslissingen te nemen.
"""

from rlbot.agents.base_agent import BaseAgent, SimpleControllerState
from rlbot.utils.structures.game_data_struct import GameTickPacket
import numpy as np
from decision_network import model, make_decision

class NexusRLBot(BaseAgent):
    def initialize_agent(self):
        self.model = model
        self.model.eval()
        print("NexusRLBot initialized with local neural network")

    def get_output(self, packet: GameTickPacket) -> SimpleControllerState:
        # Bouw observatie uit het packet
        car = packet.game_cars[self.index]
        ball = packet.game_ball
        
        obs = np.array([
            car.physics.location.x / 4096.0,
            car.physics.location.y / 5120.0,
            car.physics.location.z / 2044.0,
            car.physics.velocity.x / 2300.0,
            car.physics.velocity.y / 2300.0,
            car.physics.velocity.z / 2300.0,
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
        ], dtype=np.float32)
        
        # Pad naar input size 20
        if len(obs) < 20:
            obs = np.pad(obs, (0, 20 - len(obs)))
        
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
