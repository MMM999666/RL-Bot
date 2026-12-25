"""
Advanced Observation Builder voor RL-Bot.
Geeft de bot meer context: relatieve posities, boost pads, tegenstanders, etc.
"""

import numpy as np
from rlgym.utils.obs_builders import ObsBuilder
from rlgym.utils.gamestates import PlayerData, GameState

class AdvancedObsBuilder(ObsBuilder):
    def __init__(self, pos_coef=1/2300, ang_coef=1/5.5, lin_vel_coef=1/2300, ang_vel_coef=1/5.5):
        super().__init__()
        self.POS_COEF = pos_coef
        self.ANG_COEF = ang_coef
        self.LIN_VEL_COEF = lin_vel_coef
        self.ANG_VEL_COEF = ang_vel_coef

    def reset(self, initial_state: GameState):
        pass

    def build_obs(self, player: PlayerData, state: GameState, previous_action: np.ndarray) -> np.ndarray:
        if player.team_num == 1:
            inverted = True
            ball = state.inverted_ball
            pads = state.inverted_boost_pads
        else:
            inverted = False
            ball = state.ball
            pads = state.boost_pads

        obs = [
            ball.position * self.POS_COEF,
            ball.linear_velocity * self.LIN_VEL_COEF,
            ball.angular_velocity * self.ANG_VEL_COEF,
            previous_action,
            pads,
        ]

        player_car = self._add_player_to_obs(obs, player, ball, inverted)

        allies = []
        enemies = []

        for other in state.players:
            if other.car_id == player.car_id:
                continue

            if other.team_num == player.team_num:
                team_obs = allies
            else:
                team_obs = enemies

            other_car = self._add_player_to_obs(team_obs, other, ball, inverted)

        while len(allies) < 2:
            allies.append(np.zeros(len(player_car)))
        while len(enemies) < 3:
            enemies.append(np.zeros(len(player_car)))

        obs.extend(allies)
        obs.extend(enemies)

        return np.concatenate(obs)

    def _add_player_to_obs(self, obs: list, player: PlayerData, ball, inverted: bool):
        if inverted:
            player_car = player.inverted_car_data
        else:
            player_car = player.car_data

        rel_pos = ball.position - player_car.position
        rel_vel = ball.linear_velocity - player_car.linear_velocity

        obs.extend([
            rel_pos * self.POS_COEF,
            rel_vel * self.LIN_VEL_COEF,
            player_car.position * self.POS_COEF,
            player_car.forward(),
            player_car.up(),
            player_car.linear_velocity * self.LIN_VEL_COEF,
            player_car.angular_velocity * self.ANG_VEL_COEF,
            [player.boost_amount,
             int(player.on_ground),
             int(player.has_flip),
             int(player.is_demoed)],
        ])

        return player_car
