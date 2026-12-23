"""JaxCom-Core v4 Proximity Mines (flag `EnvParams.core_prox`, default False = OFF).

Exact port of OpenXcom proximity grenade rules from SupSuper_OpenXcom:
  - Item rules (`STR_PROXIMITY_GRENADE`):
      SupSuper_OpenXcom/bin/standard/xcom1/items.rul:562-572
        `power: 70`, `damageType: 3` (`DT_HE`), `battleType: 5` (`BT_PROXIMITYGRENADE`),
        `blastRadius: 5`.
  - Placement / throw TU cost:
      SupSuper_OpenXcom/src/Savegame/BattleUnit.cpp:1333-1365
        Throw costs 25% of `max_tu`; if `enable_grenade_prime_tu` is set, priming adds
        50% of `max_tu` (75% total). Places an armed mine (`fuseTimer = 0`) on the tile
        directly in front of the acting unit (`pos + DIR_DELTAS[facing]`) if in-bounds,
        open (`TILE_OPEN`), unoccupied (`unit_grid < 0`), and free of another mine
        (`prox_mine < 0`). Reuses Core's existing static prox slot `15 + 4 * N`.
  - Movement trigger (3x3 neighborhood, friendly or enemy):
      SupSuper_OpenXcom/src/Battlescape/BattlescapeGame.cpp:2134-2169 (`checkForProximityGrenades`)
      SupSuper_OpenXcom/src/Battlescape/UnitWalkBState.cpp:204-219
        Checked immediately after stepping onto a new tile (before spot-stop and before
        reaction fire). Any armed proximity mine in the 3x3 neighborhood (`[-1..+1, -1..+1]`)
        triggers for ANY moving unit (friendly or enemy), is removed from the tile, and
        detonates an HE explosion at the mine's tile.
  - Blast propagation, damage & armor:
      SupSuper_OpenXcom/src/Battlescape/TileEngine.cpp:1222-1225,1305-1437
      SupSuper_OpenXcom/src/Savegame/BattleUnit.cpp:1138
        Linear distance decay `max(0, power - 10 * dist)` within `blastRadius = 5`, minus
        wall/door/cover HEBlock along strictly intermediate tiles (90 for full wall / closed
        door, 20 for half cover) when `enable_wall_blast_block` is True. `DT_HE` damage roll
        is uniform `[0.5, 1.5]` (50..150%), multiplied by `damageModifier[DT_HE]` when
        `enable_exact_damage_types` is True. Ground blast checks `SIDE_UNDER` when
        `enable_under_armor` is True, else directional facing armor (`compute_hit_side`) or
        front armor. Armor wears by `net_dmg // 10` per penetrating hit.

Core scope / approximation notes:
  - Uses existing `EnvState.prox_mine` (`int8 (H, W)`) and `EnvState.unit_prox_mines`
    (`int32 (MAX_UNITS,)`) — zero new `EnvState` leaves.
  - Blast attenuation is evaluated only at unit tiles `(2N, 8)` instead of all `(H, W)` tiles
    (bit-identical to `explosives.compute_linear_blast_map` at every unit tile, ~100x cheaper).
  - Placement targets the adjacent tile in front of the unit (`pos + DIR_DELTAS[facing]`)
    rather than arbitrary throw coordinates, matching Core's fixed single-slot action space
    (`15 + 4 * N`).
"""

from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

from jaxcom.mechanics.batching import add_at, clear_grid_at, gwhen, set_at
from jaxcom.mechanics.combat import (
    apply_core_casualty_morale,
    compute_hit_side,
    get_action_tu_cost,
    get_damage_modifier,
)
from jaxcom.mechanics.los import DIR_DX, DIR_DY
from jaxcom.rules import DT_HE
from jaxcom.state import (
    EnvParams,
    EnvState,
    TILE_DOOR_CLOSED,
    TILE_FULL_WALL,
    TILE_HALF_COVER,
    TILE_OPEN,
)


PROX_BLAST_RADIUS = 5.0
PROX_THROW_TU_PCT = 25
PROX_PRIME_TU_PCT = 50


def prox_slot(n: int) -> int:
    """Static Core action slot for placing a proximity mine (`_dropped_6[3]`)."""
    return 15 + 4 * n


def prox_tu_cost(params: EnvParams, max_tu: jnp.ndarray) -> jnp.ndarray:
    """TU cost to place/throw a proximity grenade (BattleUnit.cpp:1333-1365)."""
    tu = get_action_tu_cost(max_tu, jnp.int32(PROX_THROW_TU_PCT))
    if params.enable_grenade_prime_tu:
        tu = tu + get_action_tu_cost(max_tu, jnp.int32(PROX_PRIME_TU_PCT))
    return tu


def init_core_prox(state: EnvState, params: EnvParams) -> EnvState:
    """Reset hook: give every Core unit `core_starting_prox` proximity mines."""
    n_u = state.unit_alive.shape[0]
    cnt = jnp.int32(max(0, int(params.core_starting_prox)))
    return state.replace(unit_prox_mines=jnp.full((n_u,), cnt, dtype=jnp.int32))


def _front_tile(pos: jnp.ndarray, facing: jnp.ndarray, h: int, w: int):
    f = jnp.clip(facing, 0, 7)
    ty = pos[0] + DIR_DY[f]
    tx = pos[1] + DIR_DX[f]
    inb = (ty >= 0) & (ty < h) & (tx >= 0) & (tx < w)
    cy = jnp.clip(ty, 0, h - 1)
    cx = jnp.clip(tx, 0, w - 1)
    return cy, cx, inb


def wrap_mask(base_fn, state: EnvState, params: EnvParams, ally_ids: jnp.ndarray, n: int):
    """Mask hook: fill Core's static proximity mine slot `15 + 4 * N`."""
    slot = prox_slot(n)
    h, w = state.terrain.shape

    def fn(local_u):
        row = base_fn(local_u)
        uid = ally_ids[local_u]
        alive = state.unit_alive[uid] & (~state.done)
        has_mine = state.unit_prox_mines[uid] > jnp.int32(0)
        has_tu = state.unit_tu[uid] >= prox_tu_cost(params, state.unit_max_tu[uid])
        cy, cx, inb = _front_tile(state.unit_pos[uid], state.unit_facing[uid], h, w)
        tile_ok = (
            inb
            & (state.terrain[cy, cx] == TILE_OPEN)
            & (state.unit_grid[cy, cx] < jnp.int8(0))
            & (state.prox_mine[cy, cx] < jnp.int8(0))
        )
        return row.at[slot].set(alive & has_mine & has_tu & tile_ok)

    return fn


def _unit_blast_eff_power(
    terrain: jnp.ndarray,
    mine_y: jnp.ndarray,
    mine_x: jnp.ndarray,
    unit_pos: jnp.ndarray,
    power: jnp.ndarray,
    wall_block: bool,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Compute `(dist_u, eff_pow_u)` at each unit's tile using OpenXcom's linear -10/tile
    decay and 8-sample intermediate wall/cover HEBlock (matching `compute_linear_blast_map`).
    """
    h, w = terrain.shape
    uy = unit_pos[:, 0]
    ux = unit_pos[:, 1]
    dist = jnp.sqrt(((uy - mine_y) ** 2 + (ux - mine_x) ** 2).astype(jnp.float32))
    base_p = jnp.maximum(jnp.float32(0.0), power - jnp.float32(10.0) * dist)
    if not wall_block:
        return dist, base_p
    ts = jnp.arange(1, 9, dtype=jnp.float32)[None, :] / jnp.float32(9.0)  # (1, 8)
    cy = mine_y.astype(jnp.float32)
    cx = mine_x.astype(jnp.float32)
    sy = jnp.clip(jnp.round(cy + ts * (uy[:, None].astype(jnp.float32) - cy)).astype(jnp.int32), 0, h - 1)
    sx = jnp.clip(jnp.round(cx + ts * (ux[:, None].astype(jnp.float32) - cx)).astype(jnp.int32), 0, w - 1)
    is_inter = ~(((sy == mine_y) & (sx == mine_x)) | ((sy == uy[:, None]) & (sx == ux[:, None])))
    t_samp = terrain[sy, sx]
    hit_wall = jnp.any(is_inter & ((t_samp == TILE_FULL_WALL) | (t_samp == TILE_DOOR_CLOSED)), axis=1)
    hit_cov = jnp.any(is_inter & (t_samp == TILE_HALF_COVER), axis=1)
    penalty = jnp.where(hit_wall, jnp.float32(90.0), jnp.where(hit_cov, jnp.float32(20.0), jnp.float32(0.0)))
    return dist, jnp.maximum(jnp.float32(0.0), base_p - penalty)


def _detonate_core_prox(
    st: EnvState,
    params: EnvParams,
    my: jnp.ndarray,
    mx: jnp.ndarray,
    acting_team: jnp.ndarray,
) -> tuple[EnvState, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Detonate armed proximity mine at `(my, mx)` (items.rul:562-572, TileEngine.cpp:1305-1437)."""
    h, w = st.terrain.shape
    n_u = st.unit_alive.shape[0]
    mine_owner = jnp.clip(st.prox_mine[my, mx].astype(jnp.int32), 0, 1)
    new_prox = set_at(st.prox_mine, (my, mx), jnp.int8(-1))

    rng, k_u, k_s = jax.random.split(st.rng, 3)
    power = jnp.float32(params.rules.prox_grenade_power)
    dist_u, eff_pow = _unit_blast_eff_power(
        st.terrain, my, mx, st.unit_pos, power, bool(params.enable_wall_blast_block)
    )
    in_blast = st.unit_alive & (dist_u <= jnp.float32(PROX_BLAST_RADIUS)) & (eff_pow > jnp.float32(0.0))

    roll = jax.random.uniform(k_u, (n_u,), minval=0.5, maxval=1.5)
    dmod = (
        get_damage_modifier(params, st.unit_armor_id, jnp.int32(DT_HE))
        if params.enable_exact_damage_types
        else jnp.ones((n_u,), dtype=jnp.float32)
    )
    raw_dmg = jnp.where(in_blast, (eff_pow * roll * dmod).astype(jnp.int32), jnp.int32(0))

    new_under = st.unit_under_armor
    new_arm = st.unit_armor
    if params.enable_under_armor and st.unit_under_armor is not None:
        arm_val = st.unit_under_armor.astype(jnp.int32)
        net_dmg = jnp.where(in_blast, jnp.maximum(jnp.int32(0), raw_dmg - arm_val), jnp.int32(0))
        wear = net_dmg // jnp.int32(10)
        new_under = jnp.maximum(jnp.int32(0), arm_val - wear).astype(st.unit_under_armor.dtype)
    elif params.enable_directional_armor:
        mine_pos = jnp.array([my, mx], dtype=jnp.int32)
        ks = jax.random.split(k_s, n_u)
        hit_sides = jax.vmap(lambda ku, up, uf: compute_hit_side(ku, mine_pos, up, uf))(ks, st.unit_pos, st.unit_facing)
        arm_val = st.unit_armor[jnp.arange(n_u), hit_sides].astype(jnp.int32)
        net_dmg = jnp.where(in_blast, jnp.maximum(jnp.int32(0), raw_dmg - arm_val), jnp.int32(0))
        wear = net_dmg // jnp.int32(10)
        side_oh = jnp.arange(4, dtype=jnp.int32)[None, :] == hit_sides[:, None]
        new_arm = jnp.where(
            side_oh,
            jnp.maximum(jnp.int32(0), st.unit_armor.astype(jnp.int32) - wear[:, None]),
            st.unit_armor.astype(jnp.int32),
        ).astype(st.unit_armor.dtype)
    else:
        arm_val = st.unit_armor[:, 0].astype(jnp.int32)
        net_dmg = jnp.where(in_blast, jnp.maximum(jnp.int32(0), raw_dmg - arm_val), jnp.int32(0))
        wear = net_dmg // jnp.int32(10)
        new_arm = jnp.concatenate(
            [jnp.maximum(jnp.int32(0), arm_val - wear)[:, None], st.unit_armor[:, 1:].astype(jnp.int32)],
            axis=1,
        ).astype(st.unit_armor.dtype)

    new_hp = jnp.maximum(jnp.int32(0), st.unit_hp.astype(jnp.int32) - net_dmg).astype(st.unit_hp.dtype)
    new_alive = st.unit_alive & (new_hp > jnp.int32(0))
    killed = st.unit_alive & (~new_alive)
    new_grid = clear_grid_at(st.unit_grid, st.unit_pos, killed)

    is_enemy = st.unit_team != acting_team
    is_self = ~is_enemy
    ed = jnp.sum(jnp.where(is_enemy, net_dmg, jnp.int32(0)))
    sd = jnp.sum(jnp.where(is_self, net_dmg, jnp.int32(0)))
    ek = jnp.sum(jnp.where(is_enemy & killed, jnp.int32(1), jnp.int32(0)))
    sk = jnp.sum(jnp.where(is_self & killed, jnp.int32(1), jnp.int32(0)))

    new_morale = st.unit_morale
    if params.enable_morale:
        new_morale = apply_core_casualty_morale(
            st.unit_morale, st.unit_alive, st.unit_team, st.unit_pos,
            st.core_unit_vis_bits, killed, mine_owner, w,
        ).astype(st.unit_morale.dtype)

    # --- V4 HOOK morale begin ---
    if params.core_exact_morale and params.enable_morale:
        from jaxcom.mechanics import core_morale as _v4_mor
        # The mine stores only its team, so the killer's own +20 / -20 is not applied.
        new_morale = _v4_mor.casualty_morale(st.unit_morale, st, killed, jnp.int32(-1))
    # --- V4 HOOK morale end ---
    new_stats = st.stats.replace(
        prox_mine_triggers=add_at(st.stats.prox_mine_triggers, mine_owner, jnp.int32(1)),
        damage_dealt=add_at(st.stats.damage_dealt, mine_owner, jnp.sum(jnp.where(st.unit_team != mine_owner, net_dmg, jnp.int32(0)))),
        kills=add_at(st.stats.kills, mine_owner, jnp.sum(jnp.where((st.unit_team != mine_owner) & killed, jnp.int32(1), jnp.int32(0)))),
    )
    upd = dict(
        rng=rng,
        prox_mine=new_prox,
        unit_hp=new_hp,
        unit_alive=new_alive,
        unit_grid=new_grid,
        unit_armor=new_arm,
        unit_morale=new_morale,
        stats=new_stats,
    )
    if new_under is not None:
        upd["unit_under_armor"] = new_under
    if st.core_unit_vis_bits is not None:
        upd["core_unit_vis_bits"] = jnp.where(new_alive[:, None], st.core_unit_vis_bits, jnp.uint32(0))
    return st.replace(**upd), ed, ek, sd, sk


def step_prox(
    s_pre: EnvState,
    s_mid: EnvState,
    dmg: jnp.ndarray,
    kills: jnp.ndarray,
    self_dmg: jnp.ndarray,
    self_kills: jnp.ndarray,
    params: EnvParams,
    uid: jnp.ndarray,
    local_a: jnp.ndarray,
    n: int,
    do_act: jnp.ndarray,
) -> tuple[EnvState, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Step hook for Core proximity mines:
      1. Placement when `local_a == 15 + 4 * n`.
      2. 3x3 neighborhood trigger check after a walk step (`local_a < 8`), before spot-stop & RF.
    """
    h, w = s_pre.terrain.shape
    team = s_pre.unit_team[uid]

    # 1. Placement action (slot 15 + 4 * n)
    is_place = do_act & (local_a == jnp.int32(prox_slot(n)))
    cy, cx, _ = _front_tile(s_pre.unit_pos[uid], s_pre.unit_facing[uid], h, w)
    tu_cost = prox_tu_cost(params, s_pre.unit_max_tu[uid])
    s_placed = s_pre.replace(
        prox_mine=set_at(s_pre.prox_mine, (cy, cx), team.astype(jnp.int8)),
        unit_prox_mines=set_at(s_pre.unit_prox_mines, uid, jnp.maximum(jnp.int32(0), s_pre.unit_prox_mines[uid] - jnp.int32(1))),
        unit_tu=set_at(s_pre.unit_tu, uid, jnp.maximum(jnp.int32(0), s_pre.unit_tu[uid] - tu_cost)),
        stats=s_pre.stats.replace(prox_mines_placed=add_at(s_pre.stats.prox_mines_placed, team, jnp.int32(1))),
    )
    pick = lambda a, b: jnp.where(is_place, a, b) if (a is not None and b is not None) else b
    s_cur = jax.tree_util.tree_map(pick, s_placed, s_mid)
    d_cur = jnp.where(is_place, jnp.int32(0), jnp.asarray(dmg, jnp.int32))
    k_cur = jnp.where(is_place, jnp.int32(0), jnp.asarray(kills, jnp.int32))
    sd_cur = jnp.where(is_place, jnp.int32(0), jnp.asarray(self_dmg, jnp.int32))
    sk_cur = jnp.where(is_place, jnp.int32(0), jnp.asarray(self_kills, jnp.int32))

    # 2. 3x3 trigger check on walk step (BattlescapeGame.cpp:2134-2169, UnitWalkBState.cpp:204)
    is_move = do_act & (local_a < jnp.int32(8)) & s_cur.unit_alive[uid]
    pos = s_cur.unit_pos[uid]
    _dy = jnp.array([-1, -1, -1, 0, 0, 0, 1, 1, 1], dtype=jnp.int32)
    _dx = jnp.array([-1, 0, 1, -1, 0, 1, -1, 0, 1], dtype=jnp.int32)
    ny_w = pos[0] + _dy
    nx_w = pos[1] + _dx
    inb_w = (ny_w >= 0) & (ny_w < h) & (nx_w >= 0) & (nx_w < w)
    cy_w = jnp.clip(ny_w, 0, h - 1)
    cx_w = jnp.clip(nx_w, 0, w - 1)
    cand_w = inb_w & (s_cur.prox_mine[cy_w, cx_w] >= jnp.int8(0))
    triggered = is_move & jnp.any(cand_w)

    def _run_trig(carry):
        # BattlescapeGame.cpp:3300-3343: detonate EVERY armed proximity mine in the 3x3 neighborhood.
        def _body(k, c):
            st_in, d_in, k_in, sd_in, sk_in = c
            has_m = inb_w[k] & (st_in.prox_mine[cy_w[k], cx_w[k]] >= jnp.int8(0))

            def _det(c2):
                s2, d2, k2, sd2, sk2 = c2
                s_o, ed, ek, sd, sk = _detonate_core_prox(s2, params, cy_w[k], cx_w[k], team)
                return s_o, d2 + ed, k2 + ek, sd2 + sd, sk2 + sk

            return gwhen(has_m, _det, c)

        return jax.lax.fori_loop(0, 9, _body, carry)

    s_out, d_out, k_out, sd_out, sk_out = gwhen(
        triggered, _run_trig, (s_cur, d_cur, k_cur, sd_cur, sk_cur)
    )
    return (
        s_out,
        d_out.astype(jnp.asarray(dmg).dtype),
        k_out.astype(jnp.asarray(kills).dtype),
        sd_out.astype(jnp.asarray(self_dmg).dtype),
        sk_out.astype(jnp.asarray(self_kills).dtype),
    )


def append_prox_entity_obs(feat: jnp.ndarray, state: EnvState, uid: jnp.ndarray, params: EnvParams) -> jnp.ndarray:
    """Obs hook (append-only): append normalized `prox_mines_frac` after the last entity channel."""
    denom = float(max(1, int(params.core_starting_prox)))
    val = state.unit_prox_mines[uid].astype(jnp.float32) / jnp.float32(denom)
    return jnp.concatenate([feat, jnp.array([val], dtype=jnp.float32)], axis=0)


def append_prox_spatial_obs(spatial: jnp.ndarray, state: EnvState, team: jnp.ndarray) -> jnp.ndarray:
    """Obs hook (append-only): append FoW-safe `prox_mine_visible` channel to spatial obs.
    Own team always sees own placed mines; enemy mines are visible only inside team FoW.
    """
    vis = state.visible[team]
    mine_vis = ((state.prox_mine == team.astype(jnp.int8)) | (vis & (state.prox_mine >= jnp.int8(0)))).astype(jnp.float32)
    return jnp.concatenate([spatial, mine_vis[:, :, None]], axis=-1)


# ---------------------------------------------------------------------------
# Pure-NumPy reference oracle (for unit tests)
# ---------------------------------------------------------------------------
def check_prox_trigger_np(
    prox_mine: np.ndarray,
    terrain: np.ndarray,
    unit_pos: np.ndarray,
    unit_alive: np.ndarray,
    mover_idx: int,
    power: float = 70.0,
    wall_block: bool = True,
) -> tuple[bool, tuple[int, int] | None, np.ndarray]:
    """Pure-NumPy oracle for 3x3 proximity mine trigger & per-unit effective blast power."""
    h, w = prox_mine.shape
    if not bool(unit_alive[mover_idx]):
        return False, None, np.zeros((unit_pos.shape[0],), dtype=np.float32)
    py, px = int(unit_pos[mover_idx, 0]), int(unit_pos[mover_idx, 1])
    found = None
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            ny, nx = py + dy, px + dx
            if 0 <= ny < h and 0 <= nx < w and int(prox_mine[ny, nx]) >= 0:
                found = (ny, nx)
                break
        if found is not None:
            break
    if found is None:
        return False, None, np.zeros((unit_pos.shape[0],), dtype=np.float32)
    my, mx = found
    n_u = unit_pos.shape[0]
    eff = np.zeros((n_u,), dtype=np.float32)
    for u in range(n_u):
        if not bool(unit_alive[u]):
            continue
        uy, ux = int(unit_pos[u, 0]), int(unit_pos[u, 1])
        dist = float(np.sqrt((uy - my) ** 2 + (ux - mx) ** 2))
        if dist > PROX_BLAST_RADIUS:
            continue
        base_p = max(0.0, float(power) - 10.0 * dist)
        pen = 0.0
        if wall_block:
            hit_wall = False
            hit_cov = False
            for k in range(1, 9):
                t = k / 9.0
                sy = int(np.clip(np.round(my + t * (uy - my)), 0, h - 1))
                sx = int(np.clip(np.round(mx + t * (ux - mx)), 0, w - 1))
                if (sy == my and sx == mx) or (sy == uy and sx == ux):
                    continue
                tv = int(terrain[sy, sx])
                if tv == int(TILE_FULL_WALL) or tv == int(TILE_DOOR_CLOSED):
                    hit_wall = True
                elif tv == int(TILE_HALF_COVER):
                    hit_cov = True
            pen = 90.0 if hit_wall else (20.0 if hit_cov else 0.0)
        eff[u] = max(0.0, base_p - pen)
    return True, found, eff


V4_PROX_PRESETS = {
    "core_v4_prox": dict(core_prox=True, enable_proximity_mines=True),
}
