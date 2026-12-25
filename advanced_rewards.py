"""
Advanced Rewards voor RL-Bot.
"""

import numpy as np
from rlgym.utils import RewardFunction
from rlgym.utils.gamestates import PlayerData, GameState

class KickoffReward(RewardFunction):
    """Beloning voor goede kickoff."""
    def reset(self, initial_state: GameState):
        self.prev_dist = None

    def get_reward(self, player: PlayerData, state: GameState, previous_action: np.ndarray) -> float:
        if state.ball.position[0] != 0 or abs(state.ball.position[1]) > 100:
            return 0.0

        car = player.car_data
        dist = np.linalg.norm(car.position - state.ball.position)
        reward = 0.0

        if self.prev_dist is not None and dist < self.prev_dist:
            reward += 0.1

        # Extra als je boost gebruikt richting de bal
        if player.boost_amount < 0.9 and dist < 1500:
            reward += 0.05

        self.prev_dist = dist
        return reward

class GoalSpeedReward(RewardFunction):
    """Extra beloning voor snelle goals."""
    def reset(self, initial_state: GameState):
        pass

    def get_reward(self, player: PlayerData, state: GameState, previous_action: np.ndarray) -> float:
        # Wordt alleen getriggerd via EventReward, hier een placeholder
        return 0.0

class BoostPickupReward(RewardFunction):
    """Beloning voor het pakken van boost."""
    def reset(self, initial_state: GameState):
        self.prev_boost = None

    def get_reward(self, player: PlayerData, state: GameState, previous_action: np.ndarray) -> float:
        if self.prev_boost is None:
            self.prev_boost = player.boost_amount
            return 0.0

        delta = player.boost_amount - self.prev_boost
        self.prev_boost = player.boost_amount

        if delta > 0.1:
            return 0.1 * delta
        return 0.0
