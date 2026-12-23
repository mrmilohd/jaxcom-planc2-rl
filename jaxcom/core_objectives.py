"""JaxCom-Core v4 mission objectives (flag `EnvParams.core_objective`, default 0 = eliminate, OFF).

Objectives (team 0 = attacker; elimination still wins for either side in every mode):
  0 eliminate : default, no extra state.
  1 extract : team 0 wins with >= core_obj_n alive units in the zone, placed at the reachable tile
              with the longest walk from team 0's spawn.
  2 defend  : team 0 wins after core_obj_turns consecutive full rounds ending with an own unit in the
              zone and no enemy in it; zone at the reachable open tile nearest the map centre.
  3 capture : team 0 wins by stunning an alien (stun >= hp > 0). Killing them all is a draw.

Fixed shapes: zone is a (H, W) bool, counters a (2,) int32 [held_turns, last_turn].
Obs: one extra spatial channel "objective_zone" appended after the last Core channel.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp

from jaxcom.state import EnvParams, TILE_OPEN

OBJ_ELIMINATE = 0
OBJ_EXTRACT = 1
OBJ_DEFEND = 2
OBJ_CAPTURE = 3
OBJ_NAMES = ("eliminate", "extract", "defend", "capture")

OBJ_CHANNEL_NAME = "objective_zone"


def objectives_on(params) -> bool:
    return bool(getattr(params, "core_objective", 0))


def _bfs_dist(walk_adj: jnp.ndarray, seed: jnp.ndarray) -> jnp.ndarray:
    """8-dir hop distance from `seed` over core_walk_adj (bit d = direction d, N=0 clockwise); 9999 = unreachable.
    Moves are symmetric, so this is also the distance to the seed. (Adapted from branch core_objectives.)"""
    h, w = seed.shape
    inf = jnp.int32(9999)
    wa = walk_adj.astype(jnp.int32)
    # a tile nobody can step out of is a wall or sealed: it never receives a finite distance
    offs = ((0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0), (0, 0))

    def relax(c):
        d, _ = c
        p = jnp.pad(d, 1, constant_values=9999)
        best = d
        for k, (oy, ox) in enumerate(offs):
            best = jnp.where(((wa >> k) & 1) != 0, jnp.minimum(best, p[oy:oy + h, ox:ox + w] + 1), best)
        best = jnp.minimum(best, inf)
        return best, jnp.any(best != d)

    d0 = jnp.where(seed, jnp.int32(0), inf)
    return jax.lax.while_loop(lambda c: c[1], relax, (d0, jnp.bool_(True)))[0]


def make_zone(terrain, walk_adj, unit_pos, unit_alive, n: int, params) -> jnp.ndarray:
    """(H, W) bool objective zone: open tiles team 0 can walk to, never empty (capture has no zone)."""
    h, w = terrain.shape
    mode = int(params.core_objective)
    if mode == OBJ_CAPTURE:
        return jnp.zeros((h, w), dtype=jnp.bool_)
    ys = jnp.arange(h, dtype=jnp.int32)[:, None]
    xs = jnp.arange(w, dtype=jnp.int32)[None, :]
    seed = jnp.zeros((h, w), dtype=jnp.bool_).at[unit_pos[:n, 0], unit_pos[:n, 1]].max(unit_alive[:n])
    dist = _bfs_dist(walk_adj, seed)
    reach = (terrain == TILE_OPEN) & (dist < 9999)
    if mode == OBJ_EXTRACT:
        score = jnp.where(reach, dist, jnp.int32(-1))
    else:
        d2 = (2 * ys - (h - 1)) ** 2 + (2 * xs - (w - 1)) ** 2
        score = jnp.where(reach, -d2, jnp.int32(-(10 ** 8)))
    flat = jnp.argmax(score.reshape(-1))
    r = int(params.core_obj_radius)
    return reach & (jnp.abs(ys - flat // w) <= r) & (jnp.abs(xs - flat % w) <= r)


def init_state(state, params, n: int):
    """Reset hook: attach zone + counters (only called when objectives_on)."""
    zone = make_zone(state.terrain, state.core_walk_adj, state.unit_pos, state.unit_alive, n, params)
    return state.replace(core_obj_zone=zone, core_obj_ctr=jnp.array([0, 0], dtype=jnp.int32))


def _units_in_zone(state, team_mask):
    in_z = state.core_obj_zone[state.unit_pos[:, 0], state.unit_pos[:, 1]]
    return state.unit_alive & team_mask & in_z


def objective_outcome(next_state, params, n: int, t1_alive, timeout):
    """Terminal hook -> (next_state, team-0 objective win, t1_alive, timeout)."""
    mode = int(params.core_objective)
    win = jnp.bool_(False)
    if mode == OBJ_CAPTURE:
        hp, stun = next_state.unit_hp[n:], next_state.unit_stun[n:]
        win = jnp.any((~next_state.unit_alive[n:]) & (hp > 0) & (stun >= hp))
        # every alien killed and none captured: mission failed, scored as a draw
        timeout = timeout | ((~t1_alive) & (~win))
        return next_state, win, jnp.bool_(True), timeout
    is_t0 = jnp.arange(next_state.unit_alive.shape[0]) < n
    if mode == OBJ_EXTRACT:
        win = jnp.sum(_units_in_zone(next_state, is_t0)) >= int(params.core_obj_n)
    if mode == OBJ_DEFEND:
        held = jnp.any(_units_in_zone(next_state, is_t0)) & (~jnp.any(_units_in_zone(next_state, ~is_t0)))
        ctr = next_state.core_obj_ctr
        turn = next_state.turn_count.astype(jnp.int32)
        # turn_count counts team turns; a full round ends when it becomes even (team 1 finished)
        round_end = (turn != ctr[1]) & (turn % 2 == 0)
        held_n = jnp.where(round_end, jnp.where(held, ctr[0] + 1, 0), ctr[0])
        next_state = next_state.replace(core_obj_ctr=jnp.stack([held_n, turn]).astype(jnp.int32))
        win = held_n >= int(params.core_obj_turns)
    return next_state, win, t1_alive, timeout


def append_obs_channel(spatial: jnp.ndarray, state, params) -> jnp.ndarray:
    """Obs hook: last channel = zone, valued 0.5 .. 1.0 with hold progress (public info, no FoW leak).
    An incremental buffer that already carries the channel gets it refreshed."""
    from jaxcom.core_config import CORE_SPATIAL_CHANNELS

    prog = jnp.clip(state.core_obj_ctr[0] / max(1, int(params.core_obj_turns)), 0.0, 1.0)
    z = state.core_obj_zone.astype(spatial.dtype) * (0.5 + 0.5 * prog).astype(spatial.dtype)
    if spatial.shape[-1] > CORE_SPATIAL_CHANNELS:
        return spatial.at[..., -1].set(z)
    return jnp.concatenate([spatial, z[..., None]], axis=-1)


def ai_scout_seed(seed, state):
    """Brutal AI hook: with no known enemy, both teams head for the zone instead of scouting."""
    return jnp.where(jnp.any(state.core_obj_zone), state.core_obj_zone, seed)


# Presets (appended to CORE_PRESETS by the V4 HOOK in core_config). Capture needs a stun weapon, so it
# turns on Core v4 melee wherever that feature is merged.
_HAS_MELEE = any(f.name == "core_melee" for f in dataclasses.fields(EnvParams))
V4_OBJECTIVE_PRESETS = {
    "core_v4_extract": dict(core_objective=OBJ_EXTRACT, core_obj_n=2),
    "core_v4_defend": dict(core_objective=OBJ_DEFEND, core_obj_turns=4),
    "core_v4_capture": dict(core_objective=OBJ_CAPTURE, **(dict(core_melee=True, enable_melee=True) if _HAS_MELEE else {})),
}
