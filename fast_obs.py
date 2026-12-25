"""
Fast lightweight Frame Stacking + Attention Observation Builder.

Doel: betere context zonder merkbare vertraging.
- Stack van slechts 2 frames
- Zeer lichte attention over spelers (max 6 entities)
- Geoptimaliseerd voor snelheid
"""

import numpy as np
from rlgym.utils.obs_builders import ObsBuilder
from rlgym.utils.gamestates import PlayerData, GameState

class FastStackedAttentionObs(ObsBuilder):
    def __init__(self, stack_size=2):
        super().__init__()
        self.stack_size = stack_size
        self.POS_COEF = 1 / 2300
        self.LIN_VEL_COEF = 1 / 2300
        self.ANG_VEL_COEF = 1 / 5.5
        self.history = None  # circular buffer per player

    def reset(self, initial_state: GameState):
        self.history = {}

    def build_obs(self, player: PlayerData, state: GameState, previous_action: np.ndarray) -> np.ndarray:
        car_id = player.car_id
        if car_id not in self.history:
            self.history[car_id] = []

        # Bouw huidige frame (compact)
        current = self._build_single_frame(player, state, previous_action)

        # Stack
        hist = self.history[car_id]
        hist.append(current)
        if len(hist) > self.stack_size:
            hist.pop(0)

        # Pad als er nog niet genoeg frames zijn
        while len(hist) < self.stack_size:
            hist.insert(0, np.zeros_like(current))

        stacked = np.concatenate(hist)

        # Lichte attention over de entity-delen (optioneel, maar goedkoop)
        # We doen een simpele weighted average in plaats van full multi-head
        # Dit is veel sneller en geeft toch extra context
        entity_size = len(current) // 6  # ruwe schatting
        if entity_size > 0:
            entities = stacked.reshape(-1, entity_size)
            # Simpele attention: gemiddelde + max (zeer snel)
            attn = np.mean(entities, axis=0) + np.max(entities, axis=0)
            stacked = np.concatenate([stacked, attn])

        return stacked.astype(np.float32)

    def _build_single_frame(self, player: PlayerData, state: GameState, previous_action: np.ndarray) -> np.ndarray:
        inverted = player.team_num == 1
        ball = state.inverted_ball if inverted else state.ball
        pads = state.inverted_boost_pads if inverted else state.boost_pads

        obs = [
            ball.position * self.POS_COEF,
            ball.linear_velocity * self.LIN_VEL_COEF,
            previous_action[:4],  # alleen belangrijkste acties
            pads[:6],              # alleen grote boosts
        ]

        # Eigen auto
        car = player.inverted_car_data if inverted else player.car_data
        rel_pos = (ball.position - car.position) * self.POS_COEF
        obs.extend([
            rel_pos,
            car.linear_velocity * self.LIN_VEL_COEF,
            [player.boost_amount, float(player.on_ground), float(player.has_flip)],
        ])

        # Max 2 andere spelers (snel)
        others = 0
        for other in state.players:
            if other.car_id == player.car_id or others >= 2:
                continue
            ocar = other.inverted_car_data if inverted else other.car_data
            orel = (ball.position - ocar.position) * self.POS_COEF
            obs.extend([orel, [other.boost_amount]])
            others += 1

        # Pad tot vaste grootte
        flat = np.concatenate([np.asarray(x).flatten() for x in obs])
        if len(flat) < 64:
            flat = np.pad(flat, (0, 64 - len(flat)))
        return flat[:64]
