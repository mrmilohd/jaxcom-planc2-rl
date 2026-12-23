"""Prioritized Level Replay (PLR / PACE) Unsupervised Environment Design for OpenXcom Skirmish.

Adapts procedural OpenXcom map parameters (wall_density, cover_density, close_start_prob,
world_shade) using regret / episode-outcome variance so RL agents train across a curriculum
of increasingly challenging tactical arenas without hand-tuned schedules.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List
import numpy as np
from jaxcom.state import EnvParams


@dataclass
class ArenaLevel:
    level_id: int
    name: str
    wall_density: float
    cover_density: float
    close_start_prob: float
    world_shade: int
    score: float = 1.0          # PLR priority score (TD-regret / win-rate uncertainty)
    staleness: int = 0
    plays: int = 0


class PLRCurriculum:
    """Prioritized Level Replay (Jiang et al. 2021; PACE 2026) over OpenXcom Skirmish arenas."""

    def __init__(self, temp: float = 0.5, rho: float = 0.25, seed: int = 0):
        self.temp = temp
        self.rho = rho
        self.rng = np.random.default_rng(seed)
        self.levels: List[ArenaLevel] = [
            ArenaLevel(0, "Day_Open_Contact",   0.10, 0.14, 0.35, 0),
            ArenaLevel(1, "Day_Standard",       0.14, 0.16, 0.00, 0),
            ArenaLevel(2, "Day_Dense_Urban",    0.20, 0.22, 0.15, 0),
            ArenaLevel(3, "Dusk_Tactical",      0.14, 0.18, 0.10, 10),
            ArenaLevel(4, "Midnight_Ambush",    0.16, 0.16, 0.00, 15),
            ArenaLevel(5, "Midnight_CloseCQC",  0.18, 0.20, 0.40, 15),
        ]

    def sample_level(self) -> ArenaLevel:
        scores = np.array([lv.score for lv in self.levels], dtype=np.float64)
        stales = np.array([lv.staleness + 1 for lv in self.levels], dtype=np.float64)
        p_score = np.exp(scores / max(self.temp, 1e-3))
        p_score /= np.sum(p_score)
        p_stale = stales / np.sum(stales)
        probs = (1.0 - self.rho) * p_score + self.rho * p_stale
        idx = int(self.rng.choice(len(self.levels), p=probs))
        for i, lv in enumerate(self.levels):
            lv.staleness = 0 if i == idx else lv.staleness + 1
        self.levels[idx].plays += 1
        return self.levels[idx]

    def update_score(self, level_id: int, win_rate: float, vf_loss: float) -> None:
        """High priority when win_rate is near 0.5 (balanced/uncertain) or value-function regret is high."""
        uncertainty = 1.0 - 2.0 * abs(float(win_rate) - 0.5)
        regret = float(np.clip(vf_loss, 0.0, 2.0)) * 0.5
        self.levels[level_id].score = 0.7 * self.levels[level_id].score + 0.3 * (uncertainty + regret)

    def apply_to_params(self, base: EnvParams, level: ArenaLevel) -> EnvParams:
        return base.replace(
            wall_density=level.wall_density,
            cover_density=level.cover_density,
            close_start_prob=level.close_start_prob,
            world_shade=level.world_shade,
        )
