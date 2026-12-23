"""Core v4 Brutal AI pieces from Xilmi's Brutal-OXCE (EnvParams.core_brutal_v4, default OFF).

1. No turn-20 reveal: SavedBattleGame::isCheating is read only by the vanilla AI (AIModule.cpp:601/817/2019), never by
   brutalThink, whose own cheat switch (Options::aiCheatMode) defaults to 0.
2. AIModule.cpp:5121-5401 brutalScoreFiringMode picks target and fire mode:
     score = damage * accuracy * shots * (TU left / TU cost), (shots without a line of fire are not in the action mask).
     damage = (2 * power - armor) / 2;  accuracy = acc + (1 - acc) / distance, after range dropoff.
3. brutalThink attacks before it moves. Core compares all actions in one argmax, so every shot with a positive
   score gets SHOT_BASE on top (tuned constant, not a C++ value) to rank it above ordinary repositioning.
4. AIModule.cpp:3960 attack positions need a line of fire. When no reachable tile has one, the unit closes in on
   the enemy instead of holding its weapon's preferred distance behind a wall.
Not ported: brutalThink's whole-turn tile search (attack / peek / cover positions) and per-unit turn order.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from jaxcom.state import MODE_AIMED, MODE_AUTO, MODE_SNAP

SHOT_BASE = 30.0


def xilmi_mode_scores(p_snap, p_aimed, p_auto, power, armor, dist, tu, tu_costs, auto_shots):
    """p_*: accuracy (0..1) before dropoff, one per enemy. Returns (snap, aimed, auto) scores per enemy."""
    dmg = jnp.maximum(0.0, (2.0 * power - armor) * 0.5)
    dist1 = jnp.maximum(dist, 1.0)

    def one(p, limit, shots, cost):
        p = jnp.maximum(0.0, p - 0.02 * jnp.maximum(0.0, dist - limit))
        acc = jnp.where(p > 0.0, jnp.minimum(1.0, p + jnp.maximum(1.0 - p, 0.0) / dist1), 0.0)
        n = shots * tu.astype(jnp.float32) / jnp.maximum(cost.astype(jnp.float32), 1.0)
        sc = jnp.where(n >= 1.0, dmg * acc * n, 0.0)
        return jnp.where(sc > 0.0, sc + SHOT_BASE, -5.0)

    snap_tu, aimed_tu, auto_tu = tu_costs
    return one(p_snap, 15.0, 1.0, snap_tu), one(p_aimed, 200.0, 1.0, aimed_tu), one(p_auto, 7.0, auto_shots, auto_tu)


def advance_without_lof(class_pos_sc, progress, sees_in_range, reach, any_known, shot_blocked, center):
    """sees_in_range: (tiles, enemies). Same approach weight as Core's scouting (11 per tile of progress)."""
    sees = sees_in_range.at[center].set(sees_in_range[center] & ~shot_blocked)
    can_engage = jnp.any(sees & reach[:, None])
    return jnp.where(any_known & ~can_engage, progress * 11.0, class_pos_sc)


def pose_for_shot(state, uid, enemy_ids, kneel, legal, kneel_sc, best_shot_sc, shot_sc, blocked, dist, neg_inf):
    """Kneel only where the kneeling muzzle still has a line on the target; stand up when kneeling blocks every shot."""
    from jaxcom.mechanics.core_fire_v4 import core_lof_clear

    near_blocked = jnp.argmin(jnp.where(blocked, dist, 1e6))
    e = jnp.where(kneel, near_blocked, jnp.argmax(shot_sc))
    other_pose_ok = core_lof_clear(state, uid, enemy_ids[e], s_kneel=~kneel)
    stand = kneel & legal & jnp.any(blocked) & (best_shot_sc < 0.0) & other_pose_ok
    return jnp.where(kneel, jnp.where(stand, SHOT_BASE + 5.0, neg_inf), jnp.where(other_pose_ok, kneel_sc, neg_inf))
