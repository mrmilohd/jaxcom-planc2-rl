"""Ported OpenXcom Battlescape tactical equipment & guided weapons.

Covers:
  - Motion Scanner (`enable_motion_scanner`):
    OpenXcom BattleUnit.cpp:710-723 (`_motionPoints`), ScannerView.cpp:57-76 (`19x19` all-Z blips),
    xcom1/items.rul:586-593 (`STR_MOTION_SCANNER`, `tuUse: 25`).
  - Blaster Launcher Guided Waypoints (`enable_blaster_waypoints`):
    OpenXcom ProjectileFlyBState.cpp:535-562, Projectile.cpp:190-201, xcom1/items.rul:801-840,
    Xilmi AIModule.cpp:2382-2435 (`wayPointAction`).
  - Ground Weapon Drops & Looting (`enable_ground_loot`):
    OpenXcom UnitDieBState.cpp:256-334, Inventory.cpp, Xilmi AIModule.cpp:4135, 6828 (`getItemPickUpScore`).
"""

from __future__ import annotations

import os
import jax
import jax.numpy as jnp

_GATE_RARE_POST = lambda: os.environ.get("JAXCOM_GATE_RARE_POST", "1") != "0"

from jaxcom.mechanics import edge_walls as _EW
from jaxcom.state import EnvParams, EnvState, TILE_FULL_WALL, TILE_DOOR_CLOSED, TILE_HALF_COVER, TILE_OPEN
from jaxcom.rules import SPECIES_SECTOID, SPECIES_ZOMBIE, SPECIES_HWP, SPECIES_HOVERTANK, WEAPON_BLASTER_LAUNCHER, DT_HE, DT_STUN
from jaxcom.mechanics.combat import (
    get_action_tu_cost,
    get_damage_modifier,
    hatch_dead_zombies,
    apply_casualty_morale,
    apply_blast_wounds_and_morale,
    get_carried_body_mask,
    trigger_chained_terrain_explosions,
    clear_blasted_ground_items,
    apply_civilian_kill_morale,
)
from jaxcom.mechanics.los import direction_from_delta
from jaxcom.mechanics.explosives import compute_blast_attenuation_map, blast_armor_for_tiles, get_grenade_tu_cost, validate_throw_arc
from jaxcom.mechanics.batching import gwhen, set_at, add_at, stamp_grid_unit, clear_grid_footprint, clear_grid_at, scatter_last_writer, last_writer_map, any_at_2d

MOTION_SCANNER_TU_PCT = 25   # xcom1/items.rul:591 (STR_MOTION_SCANNER tuUse: 25)
SCANNER_RADIUS = 9           # ScannerView.cpp:57-76 (19x19 area: -9..+9 in Y and X across all Z)
BLASTER_BLAST_RADIUS = 4.0   # Scaled OpenXcom blaster bomb mega-blast radius (power=200, items.rul:801-840)
BLASTER_WAYPOINT_MAX_STEPS = 28
MIND_PROBE_TU_PCT = 50       # xcom1/items.rul:600 (STR_MIND_PROBE tuUse: 50, no LOS required)
C4_POWER = 110               # xcom1/items.rul:477 (STR_HIGH_EXPLOSIVE power: 110)
C4_BLAST_RADIUS = 3.5        # Scaled blast radius for High Explosive C4 (breaches heavy UFO hulls)
C4_WEIGHT = 6                # xcom1/items.rul:474 (weight: 6)


def _wall_clear(terrain, a, b, n=24):
    """Straight segment a->b crosses no TILE_FULL_WALL / TILE_DOOR_CLOSED interior tile (TileEngine::calculateLine on the missile path)."""
    h, w = terrain.shape
    t = (jnp.arange(1, n, dtype=jnp.float32) / n)[:, None]
    pts = jnp.floor(a[None, :].astype(jnp.float32) + 0.5 + t * (b - a)[None, :].astype(jnp.float32)).astype(jnp.int32)
    pts = jnp.clip(pts, 0, jnp.array([h - 1, w - 1]))
    tv = terrain[pts[:, 0], pts[:, 1]]
    interior = jnp.any(pts != a[None, :], axis=1) & jnp.any(pts != b[None, :], axis=1)
    return ~jnp.any(interior & ((tv == TILE_FULL_WALL) | (tv == TILE_DOOR_CLOSED)))


def blaster_waypoint_count(terrain, dist, start_pos, target_pos, max_len: int = BLASTER_WAYPOINT_MAX_STEPS):
    """Xilmi AIModule.cpp:2419-2462 (wayPointAction): walk the BAM_MISSILE path (here: steepest descent of
    the missile distance field from target back to shooter, reversed); whenever the line from the last
    waypoint to the next path tile collides with terrain, drop a waypoint on the previous tile; finally add
    the target. Returns the number of waypoints (int32); 99 if the target is unreachable."""
    h, w = terrain.shape
    offs = jnp.array([[-1, 0], [1, 0], [0, -1], [0, 1], [-1, -1], [-1, 1], [1, -1], [1, 1]], dtype=jnp.int32)

    def _back(p, _):
        nb = jnp.clip(p[None, :] + offs, 0, jnp.array([h - 1, w - 1]))
        d = dist[nb[:, 0], nb[:, 1]]
        nxt = nb[jnp.argmin(d)]
        nxt = jnp.where(dist[p[0], p[1]] <= 0.0, p, nxt)
        return nxt, p

    _, rev = jax.lax.scan(_back, target_pos.astype(jnp.int32), None, length=max_len)
    path = rev[::-1]  # last entry = target; leading entries repeat start

    def _fwd(carry, i):
        last, prev, cnt = carry
        cur = path[i]
        moved = jnp.any(cur != prev)
        blocked = moved & ~_wall_clear(terrain, last, cur)
        new_last = jnp.where(blocked, prev, last)
        return (new_last, cur, cnt + blocked.astype(jnp.int32)), None

    s = start_pos.astype(jnp.int32)
    (_, _, cnt), _ = jax.lax.scan(_fwd, (s, s, jnp.int32(0)), jnp.arange(max_len))
    reach = dist[target_pos[0], target_pos[1]] < 60.0
    return jnp.where(reach, cnt + 1, jnp.int32(99))


def blaster_missile_distance_field(
    terrain: jnp.ndarray,
    start_pos: jnp.ndarray,
    iters: int = 20,
) -> jnp.ndarray:
    """OpenXcom AIModule.cpp:2398 (BAM_MISSILE pathfinding):
    Pure-JAX 8-neighbor BFS over tiles passable to a guided Blaster Bomb (open & half-cover tiles;
    blocked ONLY by solid TILE_FULL_WALL & TILE_DOOR_CLOSED).
    Returns float32 (H, W) shortest missile distance from start_pos (64.0 if unreachable).
    """
    h, w = terrain.shape
    passable = (terrain != TILE_FULL_WALL) & (terrain != TILE_DOOR_CLOSED)
    from jaxcom.mechanics import pallas_kernels as _PK
    if _PK.pallas_enabled():
        # All sweeps in one Triton kernel launch (bit-exact, ptools/t_bfs.py)
        return _PK.blaster_bfs_pallas(passable, start_pos, iters)
    inf = jnp.float32(64.0)
    dist = set_at(jnp.full((h, w), inf, dtype=jnp.float32), (start_pos[0], start_pos[1]), jnp.float32(0.0))

    def _relax(_, d):
        p = jnp.pad(d, 1, mode="constant", constant_values=inf)
        orth = jnp.minimum(
            jnp.minimum(p[:-2, 1:-1], p[2:, 1:-1]),
            jnp.minimum(p[1:-1, :-2], p[1:-1, 2:]),
        ) + 1.0
        diag = jnp.minimum(
            jnp.minimum(p[:-2, :-2], p[:-2, 2:]),
            jnp.minimum(p[2:, :-2], p[2:, 2:]),
        ) + 1.4
        return jnp.where(passable, jnp.minimum(d, jnp.minimum(orth, diag)), inf)

    return jax.lax.fori_loop(0, iters, _relax, dist)


def pack_passable_words(terrain: jnp.ndarray) -> tuple[jnp.ndarray, ...]:
    """Pack `(terrain != WALL) & (terrain != DOOR_CLOSED)` into `(H,)` uint32 bitmask words (one word per 32 cols)."""
    h, w = terrain.shape
    nwd = (w + 31) // 32
    passable = (terrain != TILE_FULL_WALL) & (terrain != TILE_DOOR_CLOSED)
    sh = jnp.arange(32, dtype=jnp.uint32)
    words = []
    for k in range(nwd):
        seg = passable[:, 32 * k: min(w, 32 * k + 32)]
        words.append(jnp.sum(jnp.where(seg, jnp.uint32(1) << sh[: seg.shape[1]], jnp.uint32(0)), axis=1, dtype=jnp.uint32))
    return tuple(words)


def blaster_missile_reach_packed(
    pw: tuple[jnp.ndarray, ...],
    start_pos: jnp.ndarray,
    h: int,
    w: int,
    iters: int = 20,
) -> jnp.ndarray:
    """Bit-packed `(H, nwd)` uint32 form of `blaster_missile_reach`: avoids unpacking `(H, W)` bool/uint32 grids."""
    assert iters <= 20, "exactness argument only holds for iters <= 20"
    nwd = len(pw)
    sy = jnp.clip(jnp.where(start_pos[0] < 0, start_pos[0] + h, start_pos[0]), 0, h - 1)
    sx = jnp.clip(jnp.where(start_pos[1] < 0, start_pos[1] + w, start_pos[1]), 0, w - 1)
    row_eq = jnp.arange(h, dtype=jnp.int32) == sy
    bit = jnp.uint32(1) << (sx.astype(jnp.uint32) & jnp.uint32(31))
    word_idx = sx >> 5
    rw_arr = jnp.stack(
        [jnp.where(row_eq & (word_idx == k), bit, jnp.uint32(0)) for k in range(nwd)],
        axis=1,
    )
    pw_arr = jnp.stack(pw, axis=1)
    last_mask = jnp.uint32((1 << (w - 32 * (nwd - 1))) - 1) if (w % 32) else jnp.uint32(0xFFFFFFFF)
    zl = jnp.zeros((1, nwd), dtype=jnp.uint32)

    def _bfs_step(_, cur):
        hw = cur | (cur << jnp.uint32(1)) | (cur >> jnp.uint32(1))
        if nwd > 1:
            cols = []
            for k in range(nwd):
                xk = hw[:, k]
                if k + 1 < nwd:
                    xk = xk | (cur[:, k + 1] << jnp.uint32(31))
                if k > 0:
                    xk = xk | (cur[:, k - 1] >> jnp.uint32(31))
                if k == nwd - 1:
                    xk = xk & last_mask
                cols.append(xk)
            hw = jnp.stack(cols, axis=1)
        else:
            hw = hw & last_mask
        return (hw | jnp.concatenate([zl, hw[:-1]], axis=0) | jnp.concatenate([hw[1:], zl], axis=0)) & pw_arr

    return jax.lax.fori_loop(0, iters, _bfs_step, rw_arr)


def blaster_missile_reach(terrain: jnp.ndarray, start_pos: jnp.ndarray, iters: int = 20) -> jnp.ndarray:
    """Bit-exact fast form of `blaster_missile_distance_field(terrain, start_pos, iters) <= 28.0` for iters <= 20.
    The float field after k relaxations is the min over <=k-edge walks of the float32-accumulated cost (+1.0 orth,
    +1.4 diag); the most expensive 20-edge walk (all diagonal) accumulates to 27.999994 <= 28, so for iters <= 20
    "dist <= 28" is exactly "reached by the 8-neighbour boolean BFS within iters steps" (64.0 = unreached).
    Rows are bit-packed into uint32 words, so each relaxation is a few shifts/ORs per row."""
    assert iters <= 20, "exactness argument only holds for iters <= 20"
    h, w = terrain.shape
    nwd = (w + 31) // 32
    sh = jnp.arange(32, dtype=jnp.uint32)
    pw = pack_passable_words(terrain)
    rw_arr = blaster_missile_reach_packed(pw, start_pos, h, w, iters=iters)
    cols = [((rw_arr[:, k:k + 1] >> sh[: min(w, 32 * k + 32) - 32 * k]) & jnp.uint32(1)) for k in range(nwd)]
    return jnp.concatenate(cols, axis=1).astype(jnp.bool_)


def resolve_blaster_launch(
    state: EnvState,
    params: EnvParams,
    shooter_idx: jnp.ndarray,
    target_pos: jnp.ndarray,
) -> tuple[EnvState, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """OpenXcom ProjectileFlyBState.cpp:535-562 & items.rul:801-840:
    Fires a guided Blaster Bomb along an obstacle-free waypoint route to `target_pos`.
    Spends aimed TU (66% max_tu) + 1 ammo and detonates a 200-power DT_HE blast at `target_pos`!
    Returns (new_state, enemy_dmg, enemy_kills, self_dmg, self_kills).
    """
    rng, k_u, k_t = jax.random.split(state.rng, 3)
    h, w = state.terrain.shape
    t_team = state.unit_team[shooter_idx]
    wid_raw = state.unit_weapon_id[shooter_idx]
    wid = jnp.maximum(jnp.int32(0), wid_raw)
    tu_aim_tbl = params.rules.weapon_tu_aimed_exact if params.enable_exact_xcom1_rules_and_cqc else params.rules.weapon_tu_aimed
    tu_cost = get_action_tu_cost(state.unit_max_tu[shooter_idx], tu_aim_tbl[wid])
    new_tu = jnp.maximum(0, state.unit_tu[shooter_idx] - tu_cost)
    new_ammo = jnp.maximum(0, state.unit_ammo[shooter_idx] - 1)
    pow_tbl = params.rules.weapon_power_exact if params.enable_exact_species_abilities else params.rules.weapon_power
    power = pow_tbl[wid].astype(jnp.float32)  # 200.0 for STR_BLASTER_BOMB

    dy2_b = (jnp.arange(h, dtype=jnp.int32) - target_pos[0]) ** 2
    dx2_b = (jnp.arange(w, dtype=jnp.int32) - target_pos[1]) ** 2
    dist = jnp.sqrt((dy2_b[:, None] + dx2_b[None, :]).astype(jnp.float32))
    if params.enable_exact_zombify_psi_and_blast:
        # xcom1/items.rul:840 & TileEngine.cpp:1222: Blaster Bomb blastRadius=10, linear -10/tile falloff!
        from jaxcom.mechanics.explosives import compute_linear_blast_map
        bl_rad = jnp.float32(10.0)
        in_blast = dist <= bl_rad
        terr_p = compute_linear_blast_map(state.terrain, target_pos, power, dist, wall_block=params.enable_wall_blast_block)
        unit_p_map = terr_p
    else:
        bl_rad = jnp.float32(BLASTER_BLAST_RADIUS)
        in_blast = dist <= bl_rad
        if params.enable_wall_blast_block:
            terr_p = compute_blast_attenuation_map(state.terrain, target_pos, power, dist, falloff_rate=0.22)
            unit_p_map = compute_blast_attenuation_map(state.terrain, target_pos, power, dist, falloff_rate=0.20)
        else:
            terr_p = power * jnp.maximum(0.0, 1.0 - 0.22 * dist)
            unit_p_map = power * jnp.maximum(0.0, 1.0 - 0.20 * dist)
    use_edges_b = params.enable_edge_walls and state.edge_w is not None
    if use_edges_b:
        # edge walls: HE_Block per crossed W/N wall part + detonate on the parts (TileEngine.cpp:1430-1437, 1491-1610)
        terr_p, unit_p_map, ew_bl, en_bl, nd_bl = _EW.blast_with_edges(state.edge_w, state.edge_n, target_pos, terr_p, unit_p_map, in_blast)

    is_wall = state.terrain == TILE_FULL_WALL
    is_cov = state.terrain == TILE_HALF_COVER
    is_door = state.terrain == TILE_DOOR_CLOSED
    dest = is_wall | is_cov | is_door
    if params.enable_exact_terrain_armor:
        # TileEngine.cpp:1509: single-hit >= 2 * tile_armor threshold
        broken = in_blast & dest & (terr_p >= 2.0 * state.terrain_hp.astype(jnp.float32))
        new_thp = jnp.where(broken, jnp.where(is_wall, jnp.int16(25), jnp.int16(0)), state.terrain_hp)
    else:
        terr_dmg = jnp.where(in_blast, (terr_p * jax.random.uniform(k_t, (h, w), minval=0.5, maxval=1.5)).astype(jnp.int32), 0)
        rem_hp = state.terrain_hp.astype(jnp.int32) - jnp.where(dest, terr_dmg, 0)
        broken = in_blast & dest & (rem_hp <= 0)
        new_thp = jnp.where(broken, jnp.where(is_wall, jnp.int16(25), jnp.int16(0)), jnp.maximum(0, rem_hp).astype(jnp.int16))
    n_cov_dest = jnp.sum(broken).astype(jnp.int32)
    new_terrain = jnp.where(broken, jnp.where(is_wall, jnp.uint8(TILE_HALF_COVER), jnp.uint8(TILE_OPEN)), state.terrain)
    new_terrain_hp = new_thp

    n_u = state.unit_alive.shape[0]
    he_dmod = get_damage_modifier(params, state.unit_armor_id, jnp.int32(DT_HE))
    new_under_b = state.unit_under_armor
    new_side_b = state.unit_armor
    if params.enable_large_unit_footprint:
        # OpenXcom TileEngine.cpp:1279-1345: roll blast independently per occupied tile of 2x2 units (up to 4x hits!)
        offs = jnp.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=jnp.int32)
        u_tiles = state.unit_pos[:, None, :] + offs[None, :, :]
        cy4 = jnp.clip(u_tiles[:, :, 0], 0, h - 1)
        cx4 = jnp.clip(u_tiles[:, :, 1], 0, w - 1)
        t_act = jnp.array([True, False, False, False], dtype=jnp.bool_)[None, :] | state.unit_is_large[:, None]
        ud4 = jnp.sqrt(jnp.sum((u_tiles - target_pos[None, None, :]) ** 2, axis=-1).astype(jnp.float32))
        ep4 = unit_p_map[cy4, cx4]
        u_in4 = state.unit_alive[:, None] & t_act & (ud4 <= bl_rad) & (ep4 > 0.0)
        raw4 = (ep4 * jax.random.uniform(k_u, (n_u, 4), minval=0.5, maxval=1.5) * he_dmod[:, None]).astype(jnp.int32)
        if params.enable_under_armor:
            arm4, is_u4, sides4 = blast_armor_for_tiles(k_u, state, params, target_pos, u_tiles)
            net4 = jnp.where(u_in4, jnp.maximum(0, raw4 - arm4), jnp.int32(0))
            wear4 = jnp.where(net4 > 0, (net4 // 10) + 1, jnp.int32(0))
            if new_under_b is not None:
                new_under_b = jnp.maximum(0, new_under_b - jnp.sum(jnp.where(is_u4, wear4, jnp.int32(0)), axis=-1))
            lat_w4 = jnp.where(~is_u4, wear4, jnp.int32(0))
            _s4 = jnp.arange(4, dtype=jnp.int32)
            new_side_b = jnp.maximum(0, new_side_b - jnp.sum(jnp.where(sides4[:, :, None] == _s4[None, None, :], lat_w4[:, :, None], jnp.int32(0)), axis=1))
        else:
            net4 = jnp.where(u_in4, jnp.maximum(0, raw4 - state.unit_armor[:, 1:2]), jnp.int32(0))
        net_d = jnp.sum(net4, axis=-1)
        u_in = jnp.any(u_in4, axis=-1)
    else:
        u_dist = jnp.sqrt(jnp.sum((state.unit_pos - target_pos[None, :]) ** 2, axis=-1).astype(jnp.float32))
        eff_pu = unit_p_map[state.unit_pos[:, 0], state.unit_pos[:, 1]]
        u_in = state.unit_alive & (u_dist <= bl_rad) & (eff_pu > 0.0)
        raw_d = (eff_pu * jax.random.uniform(k_u, (n_u,), minval=0.5, maxval=1.5) * he_dmod).astype(jnp.int32)
        if params.enable_under_armor:
            arm_u, is_u_b, sides_b = blast_armor_for_tiles(k_u, state, params, target_pos, state.unit_pos)
            net_d = jnp.where(u_in, jnp.maximum(0, raw_d - arm_u), jnp.int32(0))
            wear_b = jnp.where(net_d > 0, (net_d // 10) + 1, jnp.int32(0))
            if new_under_b is not None:
                new_under_b = jnp.maximum(0, new_under_b - jnp.where(is_u_b, wear_b, jnp.int32(0)))
            lat_wb = jnp.where(~is_u_b, wear_b, jnp.int32(0))
            _s4 = jnp.arange(4, dtype=jnp.int32)
            new_side_b = jnp.maximum(0, new_side_b - jnp.where(sides_b[:, None] == _s4[None, :], lat_wb[:, None], jnp.int32(0)))
        else:
            arm_u = state.unit_armor[:, 1]
            net_d = jnp.where(u_in, jnp.maximum(0, raw_d - arm_u), jnp.int32(0))
    new_hp = jnp.maximum(0, state.unit_hp - net_d)
    killed = u_in & (new_hp <= 0)
    new_alive = state.unit_alive & (~killed)
    new_stun_b = state.unit_stun
    new_unconc = state.unit_unconscious
    if params.enable_exact_damage_types:
        k_cs_b = jax.random.fold_in(k_u, 77)
        smod_b = get_damage_modifier(params, state.unit_armor_id, jnp.int32(DT_STUN))
        mcs_b = jnp.maximum(jnp.int32(0), net_d // 4)
        rcs_b = jnp.floor(jax.random.uniform(k_cs_b, (n_u,)) * (mcs_b + 1).astype(jnp.float32)).astype(jnp.int32)
        new_stun_b = state.unit_stun + jnp.where(u_in & new_alive & (net_d > 0) & (smod_b > 0.0), rcs_b, jnp.int32(0))
        ko_b = new_alive & (new_stun_b >= new_hp)
        if params.enable_exact_unconscious:
            nc_b = state.unit_is_large | (state.unit_species == SPECIES_ZOMBIE)
            new_hp = jnp.where(ko_b & nc_b, jnp.int32(0), new_hp)
            killed = killed | (ko_b & nc_b)
            ko_b = ko_b & (~nc_b)
        new_alive = new_alive & (~ko_b)
        new_unconc = jnp.where(jnp.asarray(params.enable_unconscious_wakeup, dtype=jnp.bool_) & ko_b, jnp.bool_(True), new_unconc)
        killed = killed | ko_b
    if params.enable_exact_unconscious:
        unc_p = unit_p_map[state.unit_pos[:, 0], state.unit_pos[:, 1]]
        unc_d = jnp.sqrt(jnp.sum((state.unit_pos - target_pos[None, :]) ** 2, axis=-1).astype(jnp.float32))
        carried_b = get_carried_body_mask(state, params)
        unc_thr_b = jnp.float32(26.0) if params.enable_exact_zombify_psi_and_blast else jnp.float32(20.0)
        unc_k = state.unit_unconscious & (~state.unit_alive) & (~carried_b) & (unc_d <= bl_rad) & (unc_p > unc_thr_b)
        new_hp = jnp.where(unc_k, jnp.int32(0), new_hp)
        new_unconc = new_unconc & (~unc_k)

    if params.enable_large_unit_footprint:
        new_grid = clear_grid_footprint(state.unit_grid, state.unit_pos, state.unit_is_large, killed)
    else:
        new_grid = clear_grid_at(state.unit_grid, state.unit_pos, killed)
    is_e = state.unit_team != t_team
    enemy_dmg = jnp.sum(jnp.where(is_e, net_d, 0)).astype(jnp.int32)
    enemy_kills = jnp.sum(killed & is_e).astype(jnp.int32)
    self_dmg = jnp.sum(jnp.where(~is_e, net_d, 0)).astype(jnp.int32)
    self_kills = jnp.sum(killed & (~is_e)).astype(jnp.int32)

    civ_dist_b = jnp.sqrt(jnp.sum((state.civ_pos - target_pos[None, :]) ** 2, axis=-1).astype(jnp.float32))
    civ_k_b = jnp.asarray(params.enable_civilians, dtype=jnp.bool_) & state.civ_alive & (civ_dist_b <= bl_rad) & (unit_p_map[state.civ_pos[:, 0], state.civ_pos[:, 1]] > 0.0)
    new_civ_alive_b = state.civ_alive & (~civ_k_b)
    n_civ_k_b = jnp.sum(civ_k_b).astype(jnp.int32)

    stats = state.stats.replace(
        shots_fired=add_at(state.stats.shots_fired, t_team, 1),
        aimed_shots=add_at(state.stats.aimed_shots, t_team, 1),
        cover_destroyed=add_at(state.stats.cover_destroyed, t_team, n_cov_dest + (nd_bl if use_edges_b else 0)),
        damage_dealt=add_at(state.stats.damage_dealt, t_team, enemy_dmg),
        kills=add_at(state.stats.kills, t_team, enemy_kills),
        civilians_killed=add_at(state.stats.civilians_killed, t_team, n_civ_k_b),
    )
    dest_it_b = in_blast & (unit_p_map > 20.0)
    kw = dict(
        rng=rng,
        terrain=new_terrain,
        terrain_hp=new_terrain_hp,
        unit_grid=new_grid,
        unit_alive=new_alive,
        unit_unconscious=new_unconc,
        unit_hp=new_hp,
        unit_stun=new_stun_b,
        unit_armor=new_side_b,
        unit_tu=set_at(state.unit_tu, shooter_idx, new_tu),
        unit_ammo=set_at(state.unit_ammo, shooter_idx, new_ammo),
        unit_got_hit=state.unit_got_hit | (net_d > 0),
        unit_damaged_this_turn=state.unit_damaged_this_turn | (net_d > 0),
        civ_alive=new_civ_alive_b,
        stats=stats,
    )
    if use_edges_b:
        kw["edge_w"] = ew_bl
        kw["edge_n"] = en_bl
    if params.enable_under_armor and new_under_b is not None:
        kw["unit_under_armor"] = new_under_b
    if params.enable_exact_throw_facing_and_blast_cleanup:
        sp_bl = state.unit_pos[shooter_idx]
        dy_bl, dx_bl = target_pos[0] - sp_bl[0], target_pos[1] - sp_bl[1]
        nf_bl = jnp.where((dy_bl != 0) | (dx_bl != 0), direction_from_delta(dy_bl, dx_bl), state.unit_facing[shooter_idx])
        if params.enable_hwp_turret and state.unit_turret_facing is not None:
            is_hwp_bl = (state.unit_species[shooter_idx] == SPECIES_HWP) | (state.unit_species[shooter_idx] == SPECIES_HOVERTANK)
            kw["unit_facing"] = set_at(state.unit_facing, shooter_idx, jnp.where(is_hwp_bl, state.unit_facing[shooter_idx], nf_bl))
            kw["unit_turret_facing"] = set_at(state.unit_turret_facing, shooter_idx, nf_bl.astype(jnp.int8))
        else:
            kw["unit_facing"] = set_at(state.unit_facing, shooter_idx, nf_bl)
    if params.enable_exact_unconscious and params.enable_ground_loot and state.ground_weapon_id is not None and state.ground_weapon_ammo is not None:
        kw["ground_weapon_id"] = jnp.where(dest_it_b, jnp.int8(-1), state.ground_weapon_id)
        kw["ground_weapon_ammo"] = jnp.where(dest_it_b, jnp.int16(0), state.ground_weapon_ammo)
    if params.enable_terrain_tu_costs and state.terrain_tu_cost is not None:
        rubble_b = broken & (is_wall | is_cov)
        kw["terrain_tu_cost"] = jnp.where(rubble_b, jnp.maximum(state.terrain_tu_cost, jnp.uint8(6)), state.terrain_tu_cost)
    if params.enable_static_lamps_and_oxce_hand_detonation and state.static_light_map is not None:
        kw["static_light_map"] = jnp.where(broken, jnp.uint8(0), state.static_light_map)
    out_st = state.replace(**kw)
    out_st = apply_blast_wounds_and_morale(
        jax.random.fold_in(k_u, 91), out_st, params, net_d, u_in, new_alive
    )
    out_st = clear_blasted_ground_items(out_st, params, dest_it_b)
    if params.enable_exact_zombification:
        out_st = hatch_dead_zombies(out_st, params, killed)
    new_morale_b = out_st.unit_morale
    morale_changed = False
    if params.enable_exact_morale_panic or params.enable_officer_morale_and_full_panic:
        cas_bl = (killed & (new_hp <= 0)) if params.enable_exact_throw_facing_and_blast_cleanup else killed
        new_morale_b = apply_casualty_morale(
            new_morale_b, state.unit_alive, state.unit_orig_team, state.unit_team,
            state.unit_bravery, state.unit_is_large, params, cas_bl, killer_idx=shooter_idx,
            unit_rank=state.unit_rank,
        )
        morale_changed = True
    if params.enable_exact_civilians:
        new_morale_b = apply_civilian_kill_morale(
            new_morale_b, out_st.unit_alive, state.unit_orig_team, state.unit_team,
            state.unit_bravery, state.unit_is_large, params, t_team, n_civ_k_b,
            killer_idx=shooter_idx, unit_rank=state.unit_rank,
        )
        morale_changed = True
    if morale_changed:
        out_st = out_st.replace(unit_morale=new_morale_b)
    if params.enable_exact_terrain_armor and out_st.explosive_terrain is not None:
        out_st = trigger_chained_terrain_explosions(out_st, params, broken)
    return out_st, enemy_dmg, enemy_kills, self_dmg, self_kills


def motion_points_for_step(is_large: jnp.ndarray, species: jnp.ndarray) -> jnp.ndarray:
    """OpenXcom BattleUnit.cpp:710-723:
    Large (2x2) units add +30 motion points per step; standard tall units (>16 height) add +4;
    short units (Sectoids) add +3.
    """
    return jnp.where(
        is_large,
        jnp.int16(30),
        jnp.where(species == SPECIES_SECTOID, jnp.int16(3), jnp.int16(4)),
    )


def use_motion_scanner(
    state: EnvState,
    params: EnvParams,
    uid: jnp.ndarray,
) -> EnvState:
    """OpenXcom ScannerView.cpp:57-76 & items.rul:591:
    Spends floor(max_tu * 25 / 100) TU and scans a 19x19 all-Z window centered on `uid`.
    Every alive unit with `unit_motion_points > 0` inside Chebyshev <= 9 produces a blip in
    `scanner_ping_map[team]` and marks enemy blips into `last_seen_enemy[team] = 1.0`.
    """
    h, w = state.terrain.shape
    team = state.unit_team[uid]
    up = state.unit_pos[uid]
    tu_cost = get_action_tu_cost(state.unit_max_tu[uid], jnp.int32(MOTION_SCANNER_TU_PCT))
    new_tu = jnp.maximum(0, state.unit_tu[uid] - tu_cost)

    mp = (
        state.unit_motion_points
        if state.unit_motion_points is not None
        else jnp.zeros((state.unit_alive.shape[0],), dtype=jnp.int16)
    )
    cheb = jnp.maximum(jnp.abs(state.unit_pos[:, 0] - up[0]), jnp.abs(state.unit_pos[:, 1] - up[1]))
    detected = state.unit_alive & (mp > 0) & (cheb <= SCANNER_RADIUS)
    detected_enemy = detected & (state.unit_team != team)

    pos = state.unit_pos
    mp_v = jnp.where(detected, jnp.minimum(mp.astype(jnp.int32), 255), jnp.int32(0))
    if pos.shape[0] <= 32:
        py = jnp.where(pos[:, 0] < 0, pos[:, 0] + h, pos[:, 0])
        px = jnp.where(pos[:, 1] < 0, pos[:, 1] + w, pos[:, 1])
        at_u = (py[:, None, None] == jnp.arange(h, dtype=jnp.int32)[None, :, None]) & (
            px[:, None, None] == jnp.arange(w, dtype=jnp.int32)[None, None, :]
        )
        blip_val = jnp.max(jnp.where(at_u, mp_v[:, None, None], jnp.int32(0)), axis=0).astype(jnp.uint8)
        enemy_blip = any_at_2d((h, w), pos, detected_enemy)
    else:
        blip_val = jnp.zeros((h, w), jnp.int32).at[pos[:, 0], pos[:, 1]].max(mp_v).astype(jnp.uint8)
        enemy_blip = jnp.zeros((h, w), jnp.int8).at[pos[:, 0], pos[:, 1]].max(
            detected_enemy.astype(jnp.int8)
        ) > 0

    new_lse = set_at(
        state.last_seen_enemy, team,
        jnp.where(enemy_blip, jnp.float32(1.0), state.last_seen_enemy[team]),
    )
    new_ping = (
        set_at(state.scanner_ping_map, team, jnp.maximum(state.scanner_ping_map[team], blip_val))
        if state.scanner_ping_map is not None
        else None
    )
    return state.replace(
        unit_tu=set_at(state.unit_tu, uid, new_tu),
        last_seen_enemy=new_lse,
        scanner_ping_map=new_ping,
    )


PICKUP_TU_COST = 8  # OpenXcom Inventory.cpp / inventories.rul: 8 TU ground-to-hand item pickup
SWAP_WEAPON_TU_COST = 4  # OpenXcom xcom1/inventories.rul: 4 TU belt/holster-to-hand weapon swap
UNLOAD_TU_COST = 8  # OpenXcom Inventory.cpp:833: 8 TU unload clip from held weapon
DROP_WEAPON_TU_COST = 2  # OpenXcom xcom1/inventories.rul:22: 2 TU STR_RIGHT_HAND -> STR_GROUND
BELT_DRAW_TU_COST = 4  # OpenXcom xcom1/inventories.rul:54: 4 TU STR_BELT -> STR_LEFT_HAND
RF_ACCURACY_THRESHOLD = 25  # OXCE TileEngine.cpp:2617-2645: oxceReactionFireThreshold = 25%
CARRY_BODY_TU_COST = 8  # OpenXcom Inventory.cpp:323-336: 8 TU pick up / drop unconscious body
CARRIED_BODY_WEIGHT = 25  # OpenXcom xcom1/items.rul: corpse/unconscious body carried weight (~25)
GRENADE_PRIME_TU_PCT = 50  # OpenXcom BattleUnit.cpp:1333-1365: 50% max_tu to prime grenade in hand


def swap_secondary_weapon(
    state: EnvState,
    params: EnvParams,
    uid: jnp.ndarray,
) -> EnvState:
    """OpenXcom Inventory.cpp & xcom1/inventories.rul:
    Swap primary weapon (unit_weapon_id, unit_ammo) with holstered secondary weapon
    (unit_sec_weapon_id, unit_sec_ammo) for 4 TU. No-op if unit_sec_weapon_id[uid] < 0 or large.
    """
    if state.unit_sec_weapon_id is None or state.unit_sec_ammo is None:
        return state
    sec_w = state.unit_sec_weapon_id[uid].astype(jnp.int32)
    sec_a = state.unit_sec_ammo[uid].astype(jnp.int32)
    valid = (sec_w >= 0) & (~state.unit_is_large[uid]) & (state.unit_tu[uid] >= SWAP_WEAPON_TU_COST)
    cur_w = state.unit_weapon_id[uid]
    cur_a = state.unit_ammo[uid]
    new_w = jnp.where(valid, sec_w, cur_w)
    new_a = jnp.where(valid, sec_a, cur_a)
    new_sw = jnp.where(valid, cur_w.astype(jnp.int8), state.unit_sec_weapon_id[uid])
    new_sa = jnp.where(valid, cur_a.astype(jnp.int16), state.unit_sec_ammo[uid])
    new_tu = jnp.where(valid, jnp.maximum(0, state.unit_tu[uid] - SWAP_WEAPON_TU_COST), state.unit_tu[uid])
    return state.replace(
        unit_weapon_id=set_at(state.unit_weapon_id, uid, new_w),
        unit_ammo=set_at(state.unit_ammo, uid, new_a),
        unit_sec_weapon_id=set_at(state.unit_sec_weapon_id, uid, new_sw),
        unit_sec_ammo=set_at(state.unit_sec_ammo, uid, new_sa),
        unit_tu=set_at(state.unit_tu, uid, new_tu),
    )


def item_pickup_score(
    weapon_id: jnp.ndarray,
    ammo: jnp.ndarray,
    rules,
    use_exact_power: bool = False,
) -> jnp.ndarray:
    """Xilmi AIModule.cpp:4135, 6828 (getItemPickUpScore):
    Scores a ground/held weapon by weapon_power if loaded (or infinite ammo), else 0.0.
    Returns 0.0 if weapon_id < 0.
    """
    valid = weapon_id >= 0
    wid_c = jnp.maximum(0, weapon_id.astype(jnp.int32))
    clip = rules.weapon_clip_size[wid_c]
    loaded = (clip < 0) | (ammo > 0)
    pw_tbl = rules.weapon_power_exact if use_exact_power else rules.weapon_power
    return jnp.where(valid & loaded, pw_tbl[wid_c].astype(jnp.float32), jnp.float32(0.0))


def _scatter_last_writer(grids, pos: jnp.ndarray, mask: jnp.ndarray, values):
    """Vectorised ``for i in range(N): if mask[i]: g[pos[i]] = values[i]`` for each (g, values) pair.

    Sequential writes to one tile leave the value of the highest writing index, so every grid takes
    ``values[win]`` with ``win = last_writer_map(...)``. Index semantics match ``.at[].set`` / ``set_at``
    (negative indices wrap once, out-of-range writes are dropped); values are cast to the grid dtype.
    """
    shape = grids[0].shape
    win = last_writer_map(shape, pos, mask)
    has = win >= 0
    wi = jnp.maximum(win, 0)
    return tuple(jnp.where(has, jnp.asarray(v).astype(g.dtype)[wi], g) for g, v in zip(grids, values))


def drop_dead_unit_weapons(
    state: EnvState,
    prev_alive: jnp.ndarray,
    params: EnvParams,
) -> EnvState:
    """OpenXcom UnitDieBState.cpp:256-334:
    Any non-large unit that transitioned from alive -> dead/KO drops its held weapon & ammo onto its tile.
    When `enable_exact_unconscious=True`, knocked-out units also clear their carried finite ammo so
    reviving them later does NOT duplicate a loaded weapon (they must pick it back up or swap sidearms)!
    """
    if state.ground_weapon_id is None or state.ground_weapon_ammo is None:
        return state
    newly_down = prev_alive & (~state.unit_alive) & (~state.unit_is_large)

    def _do_drop(s: EnvState) -> EnvState:
        # Vectorised sequential per-unit drop loop (later unit index wins a shared tile).
        clip_d = params.rules.weapon_clip_size[jnp.maximum(0, s.unit_weapon_id)]
        has_shot_d = (s.unit_weapon_id >= 0) & ((clip_d < 0) | (s.unit_ammo > 0))
        nw, na = scatter_last_writer(
            (s.ground_weapon_id, s.ground_weapon_ammo), s.unit_pos, newly_down & has_shot_d,
            (s.unit_weapon_id.astype(jnp.int8), s.unit_ammo.astype(jnp.int16)),
        )
        kw = dict(ground_weapon_id=nw, ground_weapon_ammo=na)
        if params.enable_exact_throw_facing_and_blast_cleanup:
            # UnitDieBState.cpp:256-334: newly unconscious/downed unit that dropped its weapon becomes truly unarmed (-1)
            # so infinite-ammo lasers are NEVER duplicated on wakeup and weight is cleanly shed!
            dropped_any = newly_down & s.unit_unconscious & has_shot_d
            kw["unit_weapon_id"] = jnp.where(dropped_any, jnp.int32(-1), s.unit_weapon_id)
            kw["unit_ammo"] = jnp.where(dropped_any, jnp.int32(0), s.unit_ammo)
        elif params.enable_exact_unconscious:
            # Clear carried finite ammo on newly unconscious units that dropped their weapon (no duplication on wakeup!)
            dropped_unc = newly_down & s.unit_unconscious & (clip_d > 0) & (s.unit_ammo > 0)
            kw["unit_ammo"] = jnp.where(dropped_unc, jnp.int32(0), s.unit_ammo)
        return s.replace(**kw)

    if _GATE_RARE_POST():
        return gwhen(jnp.any(newly_down), _do_drop, state)
    return _do_drop(state)


def pickup_ground_weapon(
    state: EnvState,
    params: EnvParams,
    uid: jnp.ndarray,
) -> EnvState:
    """OpenXcom Inventory.cpp: swap `uid`'s held weapon with the dropped weapon at `unit_pos[uid]` for 8 TU."""
    if state.ground_weapon_id is None or state.ground_weapon_ammo is None:
        return state
    pos = state.unit_pos[uid]
    g_wid = state.ground_weapon_id[pos[0], pos[1]].astype(jnp.int32)
    g_ammo = state.ground_weapon_ammo[pos[0], pos[1]].astype(jnp.int32)
    old_wid = state.unit_weapon_id[uid]
    old_ammo = state.unit_ammo[uid]
    old_clip = params.rules.weapon_clip_size[jnp.maximum(0, old_wid)]
    keep_old = (old_wid >= 0) & ((old_clip < 0) | (old_ammo > 0))

    new_g_wid = set_at(state.ground_weapon_id, (pos[0], pos[1]), jnp.where(keep_old, old_wid.astype(jnp.int8), jnp.int8(-1)))
    new_g_ammo = set_at(state.ground_weapon_ammo, (pos[0], pos[1]), jnp.where(keep_old, old_ammo.astype(jnp.int16), jnp.int16(0)))
    new_tu = jnp.maximum(0, state.unit_tu[uid] - jnp.int32(PICKUP_TU_COST))
    return state.replace(
        unit_weapon_id=set_at(state.unit_weapon_id, uid, g_wid),
        unit_ammo=set_at(state.unit_ammo, uid, g_ammo),
        unit_tu=set_at(state.unit_tu, uid, new_tu),
        ground_weapon_id=new_g_wid,
        ground_weapon_ammo=new_g_ammo,
    )


def compute_carried_weight(state: EnvState, params: EnvParams) -> jnp.ndarray:
    """OpenXcom BattleUnit.cpp:2744-2754 (getCarriedWeight) & xcom1/items.rul weights:
    weapon_weight + spare_clips * 3 + (HE + Smoke + Flares + ProxMines) * 3 + (medikit > 0) * 5.
    Large 2x2 vehicles/fixed-weapon mechanical units carry 0 encumbrance weight.
    Returns int32 (MAX_UNITS,).
    """
    w_wpn_raw = params.rules.weapon_weight[jnp.clip(state.unit_weapon_id, 0, params.rules.weapon_weight.shape[0] - 1)]
    w_wpn = jnp.where(state.unit_weapon_id >= 0, w_wpn_raw, jnp.int32(0))
    w_clips = jnp.maximum(0, state.unit_spare_clips.astype(jnp.int32)) * jnp.int32(3)
    w_gren = (
        jnp.maximum(0, state.unit_he_grenades.astype(jnp.int32))
        + jnp.maximum(0, state.unit_smoke_grenades.astype(jnp.int32))
        + jnp.maximum(0, state.unit_flares.astype(jnp.int32))
        + jnp.maximum(0, state.unit_prox_mines.astype(jnp.int32))
    ) * jnp.int32(3)
    w_med = jnp.where(state.unit_medikit > 0, jnp.int32(5), jnp.int32(0))
    w_sec = jnp.zeros_like(w_wpn)
    if state.unit_sec_weapon_id is not None:
        sw_c = jnp.clip(state.unit_sec_weapon_id.astype(jnp.int32), 0, params.rules.weapon_weight.shape[0] - 1)
        w_sec = jnp.where(state.unit_sec_weapon_id >= 0, params.rules.weapon_weight[sw_c], jnp.int32(0))
    w_c4 = jnp.zeros_like(w_wpn)
    if state.unit_c4_count is not None:
        w_c4 = jnp.maximum(jnp.int32(0), state.unit_c4_count.astype(jnp.int32)) * jnp.int32(C4_WEIGHT)
    w_body = jnp.zeros_like(w_wpn)
    if state.unit_carrying_body is not None:
        w_body = jnp.where(state.unit_carrying_body >= 0, jnp.int32(CARRIED_BODY_WEIGHT), jnp.int32(0))
    w_util = jnp.zeros_like(w_wpn)
    if params.enable_exact_xcom1_rules_and_cqc:
        # OpenXcom xcom1/items.rul: STR_STUN_ROD=6, STR_PSI_AMP=10, STR_MIND_PROBE=5, STR_MOTION_SCANNER=3 (human soldiers)
        is_hum_u = (state.unit_orig_team == 0) & (~state.unit_is_large)
        w_util = (
            jnp.where(jnp.asarray(params.enable_melee, dtype=jnp.bool_) & is_hum_u, jnp.int32(6), jnp.int32(0))
            + jnp.where(jnp.asarray(params.enable_psionics, dtype=jnp.bool_) & is_hum_u & (state.unit_psi_skill > 0), jnp.int32(10), jnp.int32(0))
            + jnp.where(jnp.asarray(params.enable_mind_probe_and_c4, dtype=jnp.bool_) & is_hum_u, jnp.int32(5), jnp.int32(0))
            + jnp.where(jnp.asarray(params.enable_motion_scanner, dtype=jnp.bool_) & is_hum_u, jnp.int32(3), jnp.int32(0))
        )
    tot = w_wpn + w_sec + w_clips + w_gren + w_med + w_c4 + w_body + w_util
    return jnp.where(state.unit_is_large, jnp.int32(0), tot)


def compute_carried_weight_single(state: EnvState, params: EnvParams, uid: jnp.ndarray) -> jnp.ndarray:
    """Scalar version of `compute_carried_weight` for a single unit `uid`
    (bit-identical to `compute_carried_weight(state, params)[uid]`).
    """
    max_w_idx = params.rules.weapon_weight.shape[0] - 1
    wid = state.unit_weapon_id[uid]
    w_wpn = jnp.where(wid >= 0, params.rules.weapon_weight[jnp.clip(wid, 0, max_w_idx)], jnp.int32(0))
    w_clips = jnp.maximum(jnp.int32(0), state.unit_spare_clips[uid].astype(jnp.int32)) * jnp.int32(3)
    w_gren = (
        jnp.maximum(jnp.int32(0), state.unit_he_grenades[uid].astype(jnp.int32))
        + jnp.maximum(jnp.int32(0), state.unit_smoke_grenades[uid].astype(jnp.int32))
        + jnp.maximum(jnp.int32(0), state.unit_flares[uid].astype(jnp.int32))
        + jnp.maximum(jnp.int32(0), state.unit_prox_mines[uid].astype(jnp.int32))
    ) * jnp.int32(3)
    w_med = jnp.where(state.unit_medikit[uid] > 0, jnp.int32(5), jnp.int32(0))
    w_sec = jnp.int32(0)
    if state.unit_sec_weapon_id is not None:
        sw = state.unit_sec_weapon_id[uid]
        w_sec = jnp.where(sw >= 0, params.rules.weapon_weight[jnp.clip(sw.astype(jnp.int32), 0, max_w_idx)], jnp.int32(0))
    w_c4 = jnp.int32(0)
    if state.unit_c4_count is not None:
        w_c4 = jnp.maximum(jnp.int32(0), state.unit_c4_count[uid].astype(jnp.int32)) * jnp.int32(C4_WEIGHT)
    w_body = jnp.int32(0)
    if state.unit_carrying_body is not None:
        w_body = jnp.where(state.unit_carrying_body[uid] >= 0, jnp.int32(CARRIED_BODY_WEIGHT), jnp.int32(0))
    w_util = jnp.int32(0)
    is_large = state.unit_is_large[uid]
    if params.enable_exact_xcom1_rules_and_cqc:
        is_hum_u = (state.unit_orig_team[uid] == 0) & (~is_large)
        w_util = (
            jnp.where(jnp.asarray(params.enable_melee, dtype=jnp.bool_) & is_hum_u, jnp.int32(6), jnp.int32(0))
            + jnp.where(jnp.asarray(params.enable_psionics, dtype=jnp.bool_) & is_hum_u & (state.unit_psi_skill[uid] > 0), jnp.int32(10), jnp.int32(0))
            + jnp.where(jnp.asarray(params.enable_mind_probe_and_c4, dtype=jnp.bool_) & is_hum_u, jnp.int32(5), jnp.int32(0))
            + jnp.where(jnp.asarray(params.enable_motion_scanner, dtype=jnp.bool_) & is_hum_u, jnp.int32(3), jnp.int32(0))
        )
    tot = w_wpn + w_sec + w_clips + w_gren + w_med + w_c4 + w_body + w_util
    return jnp.where(is_large, jnp.int32(0), tot)


# R5.16 name for the same single-unit helper (merged already had compute_carried_weight_single)
compute_unit_carried_weight = compute_carried_weight_single


def apply_encumbrance_tu(
    max_tu: jnp.ndarray,
    strength: jnp.ndarray,
    carried_weight: jnp.ndarray,
) -> jnp.ndarray:
    """OpenXcom BattleUnit.cpp:3125-3130 (recoverTimeUnits):
    float encumbrance = (float)strength / (float)carriedWeight;
    if (encumbrance < 1.0f) TURecovery = int(encumbrance * TURecovery);
    """
    cw = jnp.maximum(carried_weight, jnp.int32(1))
    enc = strength.astype(jnp.float32) / cw.astype(jnp.float32)
    return jnp.where(
        (carried_weight > strength) & (carried_weight > 0),
        jnp.floor(enc * max_tu.astype(jnp.float32)).astype(jnp.int32),
        max_tu,
    )


def update_unit_spotting_memory(
    unit_visible: jnp.ndarray,
    unit_pos: jnp.ndarray,
    unit_team: jnp.ndarray,
    unit_alive: jnp.ndarray,
    unit_species: jnp.ndarray,
    unit_is_large: jnp.ndarray,
    cur_pos: jnp.ndarray,
    cur_turns: jnp.ndarray,
    params: EnvParams,
    decay_team: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """OpenXcom AIModule.cpp:273-579, 1499 & xcom1/units.rul (intelligence):
    Each alive unit `u` that directly spots an alive hostile unit records the closest spotted enemy's
    `(y, x)` into `unit_known_enemy_pos[u]` and resets `unit_known_enemy_turns[u] = species_intelligence[sp]`.
    When `decay_team` is provided (turn start), units on `decay_team` that don't spot an enemy decrement
    their remaining memory turns by 1 (forgetting once it reaches 0).
    """
    n_u = unit_alive.shape[0]
    h, w = unit_visible.shape[1], unit_visible.shape[2]
    # Pairwise (N, N): does unit i see enemy j?
    hostile = unit_alive[:, None] & unit_alive[None, :] & (unit_team[:, None] != unit_team[None, :])
    if params.enable_large_unit_footprint:
        offs = jnp.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=jnp.int32)
        ep4 = jnp.clip(unit_pos[:, None, :] + offs[None, :, :], 0, jnp.array([h - 1, w - 1], dtype=jnp.int32))
        t_act = jnp.array([True, False, False, False], dtype=jnp.bool_)[None, :] | unit_is_large[:, None]
        # unit_visible[i, ep4[j, k, 0], ep4[j, k, 1]] -> (N, N, 4)
        vis4 = unit_visible[:, ep4[:, :, 0], ep4[:, :, 1]] & t_act[None, :, :]
        sees = hostile & jnp.any(vis4, axis=-1)
    else:
        sees = hostile & unit_visible[:, unit_pos[:, 0], unit_pos[:, 1]]
    d2 = jnp.sum((unit_pos[:, None, :] - unit_pos[None, :, :]) ** 2, axis=-1)
    closest_j = jnp.argmin(jnp.where(sees, d2, jnp.int32(999999)), axis=-1)
    any_seen = jnp.any(sees, axis=-1)
    intel_tbl = params.rules.species_intelligence_exact if params.enable_exact_xcom1_rules_and_cqc else params.rules.species_intelligence
    intel = intel_tbl[
        jnp.clip(unit_species.astype(jnp.int32), 0, intel_tbl.shape[0] - 1)
    ].astype(jnp.int8)
    base_turns = cur_turns
    if decay_team is not None:
        on_dt = unit_team == decay_team
        base_turns = jnp.where(on_dt, jnp.maximum(jnp.int8(0), cur_turns - jnp.int8(1)), cur_turns)
    new_turns = jnp.where(any_seen, intel, base_turns)
    new_pos = jnp.where(any_seen[:, None], unit_pos[closest_j].astype(jnp.int16), cur_pos)
    return new_pos, new_turns


def compute_strafe_run_costs(
    base_move_tu: jnp.ndarray,
    facing: jnp.ndarray,
    direction: jnp.ndarray,
    is_large: jnp.ndarray,
    run: jnp.ndarray,
    strafe: jnp.ndarray,
    enable_stamina: bool | jnp.ndarray,
    free_walk_turn: bool = True,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """OpenXcom Pathfinding.cpp:507-526 (Options::strafe) & UnitWalkBState.cpp:296-305 (_action.run):
    - Strafe: allowed only for 1x1 non-large units when min angular diff(facing, direction) <= 2 (+-90 deg).
      Adds +1 TU if direction != facing, and preserves `facing` unchanged!
    - Run: tu = int(tu * 0.75), energy = int(base_tu * 1.5) when stamina is enabled (normal walk eu = base_tu // 2).
    Returns (tu_cost, eu_cost, new_facing).
    """
    diff = jnp.minimum((direction - facing) % 8, (facing - direction) % 8)
    valid_strafe = jnp.asarray(strafe, dtype=jnp.bool_) & (~is_large) & (diff <= 2)
    strafe_extra = jnp.where(valid_strafe & (direction != facing), jnp.int32(1), jnp.int32(0))
    turn_extra = jnp.int32(0) if free_walk_turn else jnp.where(valid_strafe, jnp.int32(0), diff)
    raw_tu = base_move_tu + strafe_extra + turn_extra
    is_run = jnp.asarray(run, dtype=jnp.bool_)
    tu_cost = jnp.where(is_run, (raw_tu * 3) // 4, raw_tu)
    walk_eu = base_move_tu // 2
    # UnitWalkBState.cpp:304 (energy *= 1.5) + BattleUnit.cpp:1396 (spendEnergy: eu = energy / 2)
    run_eu = ((base_move_tu * 3) // 2) // 2
    eu_cost = jnp.where(
        jnp.asarray(enable_stamina, dtype=jnp.bool_),
        jnp.where(is_run, run_eu, walk_eu),
        jnp.int32(0),
    )
    new_facing = jnp.where(valid_strafe, facing, direction)
    return tu_cost, eu_cost, new_facing


def resolve_c4_throw(
    state: EnvState,
    params: EnvParams,
    thrower_idx: jnp.ndarray,
    target_pos: jnp.ndarray,
    fuse_turns: jnp.ndarray,
) -> tuple[EnvState, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """OpenXcom xcom1/items.rul:469-489 (STR_HIGH_EXPLOSIVE: power=110, weight=6, prime 50% + throw 25%):
    Throws or drops a High Explosive C4 charge with `fuse_turns` (0 = immediate end-of-action blast,
    >0 = armed delayed timer in ground_grenade_timer).
    Breaches heavy UFO walls (armor 40 -> 110 >= 2*40) when enable_exact_terrain_armor=True!
    Returns (new_state, enemy_dmg, enemy_kills, self_dmg, self_kills).
    """
    rng, k_u, k_t = jax.random.split(state.rng, 3)
    h, w = state.terrain.shape
    t_team = state.unit_team[thrower_idx]
    tu_cost = get_grenade_tu_cost(state.unit_max_tu[thrower_idx], params)
    has_c4 = (
        (state.unit_c4_count[thrower_idx] > 0)
        if state.unit_c4_count is not None
        else jnp.bool_(False)
    )
    from jaxcom.mechanics.combat import get_effective_alien_strength
    u_str = (
        get_effective_alien_strength(state.unit_species[thrower_idx], state.unit_orig_team[thrower_idx], params)
        if params.enable_exact_xcom1_rules_and_cqc
        else params.rules.species_strength[state.unit_species[thrower_idx]]
    )
    arc_ok = (
        validate_throw_arc(state.terrain, state.unit_pos[thrower_idx], target_pos, u_str, weight=C4_WEIGHT)
        if params.enable_throw_arc_block
        else (jnp.sum((target_pos - state.unit_pos[thrower_idx]) ** 2) <= 64)
    )
    can_use = state.unit_alive[thrower_idx] & has_c4 & (state.unit_tu[thrower_idx] >= tu_cost) & arc_ok

    new_tu = jnp.where(can_use, jnp.maximum(0, state.unit_tu[thrower_idx] - tu_cost), state.unit_tu[thrower_idx])
    new_c4 = (
        set_at(state.unit_c4_count, thrower_idx, jnp.where(can_use, jnp.maximum(jnp.int8(0), state.unit_c4_count[thrower_idx] - jnp.int8(1)), state.unit_c4_count[thrower_idx]))
        if state.unit_c4_count is not None
        else None
    )
    is_delayed = can_use & (fuse_turns > 0)
    is_instant = can_use & (fuse_turns <= 0)

    # Delayed fuse: arm ground_grenade_timer at target_pos (encode C4 as owner = t_team + 2 -> 110 power, r=3.5!)
    new_gt = jnp.where(is_delayed, set_at(state.ground_grenade_timer, (target_pos[0], target_pos[1]), jnp.clip(fuse_turns, 1, 23).astype(jnp.int8)), state.ground_grenade_timer)
    new_go = jnp.where(is_delayed, set_at(state.ground_grenade_owner, (target_pos[0], target_pos[1]), (t_team + jnp.int32(2)).astype(jnp.int8)), state.ground_grenade_owner)

    # Instant 0-turn C4 blast (power=110, radius=3.5)
    power = jnp.float32(C4_POWER)
    dy2_c = (jnp.arange(h, dtype=jnp.int32) - target_pos[0]) ** 2
    dx2_c = (jnp.arange(w, dtype=jnp.int32) - target_pos[1]) ** 2
    dist = jnp.sqrt((dy2_c[:, None] + dx2_c[None, :]).astype(jnp.float32))
    if params.enable_exact_zombify_psi_and_blast:
        # xcom1/items.rul:479 & TileEngine.cpp:1222: C4 High Explosive blastRadius=5, linear -10/tile!
        from jaxcom.mechanics.explosives import compute_linear_blast_map
        c4_rad = jnp.float32(5.0)
        in_blast = is_instant & (dist <= c4_rad)
        terr_p = compute_linear_blast_map(state.terrain, target_pos, power, dist, wall_block=params.enable_wall_blast_block)
        unit_p_map = terr_p
    else:
        c4_rad = jnp.float32(C4_BLAST_RADIUS)
        in_blast = is_instant & (dist <= c4_rad)
        if params.enable_wall_blast_block:
            terr_p = compute_blast_attenuation_map(state.terrain, target_pos, power, dist, falloff_rate=0.22)
            unit_p_map = terr_p
        else:
            terr_p = power * jnp.maximum(0.0, 1.0 - 0.22 * dist)
            unit_p_map = terr_p
    use_edges_c = params.enable_edge_walls and state.edge_w is not None
    if use_edges_c:
        terr_p, unit_p_map, ew_c4, en_c4, nd_c4 = _EW.blast_with_edges(state.edge_w, state.edge_n, target_pos, terr_p, unit_p_map, in_blast)
    is_wall = state.terrain == TILE_FULL_WALL
    is_cov = state.terrain == TILE_HALF_COVER
    is_door = state.terrain == TILE_DOOR_CLOSED
    dest = is_wall | is_cov | is_door
    if params.enable_exact_terrain_armor:
        # TileEngine.cpp:1509: single-hit >= 2*armor (110 >= 2*40 breaches heavy UFO wall!)
        broken = in_blast & dest & (terr_p >= 2.0 * state.terrain_hp.astype(jnp.float32))
        new_thp = jnp.where(broken, jnp.where(is_wall, jnp.int16(25), jnp.int16(0)), state.terrain_hp)
    else:
        terr_dmg = jnp.where(in_blast, (terr_p * jax.random.uniform(k_t, (h, w), minval=0.5, maxval=1.5)).astype(jnp.int32), 0)
        rem_hp = state.terrain_hp.astype(jnp.int32) - jnp.where(dest, terr_dmg, 0)
        broken = in_blast & dest & (rem_hp <= 0)
        new_thp = jnp.where(broken, jnp.where(is_wall, jnp.int16(25), jnp.int16(0)), jnp.maximum(0, rem_hp).astype(jnp.int16))
    new_terrain = jnp.where(broken, jnp.where(is_wall, jnp.uint8(TILE_HALF_COVER), jnp.uint8(TILE_OPEN)), state.terrain)

    n_u = state.unit_alive.shape[0]
    he_dmod = get_damage_modifier(params, state.unit_armor_id, jnp.int32(DT_HE))
    new_under_c = state.unit_under_armor
    new_side_c = state.unit_armor
    if params.enable_large_unit_footprint:
        offs = jnp.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=jnp.int32)
        u_tiles = state.unit_pos[:, None, :] + offs[None, :, :]
        cy4 = jnp.clip(u_tiles[:, :, 0], 0, h - 1)
        cx4 = jnp.clip(u_tiles[:, :, 1], 0, w - 1)
        t_act = jnp.array([True, False, False, False], dtype=jnp.bool_)[None, :] | state.unit_is_large[:, None]
        ud4 = jnp.sqrt(jnp.sum((u_tiles - target_pos[None, None, :]) ** 2, axis=-1).astype(jnp.float32))
        ep4 = unit_p_map[cy4, cx4]
        u_in4 = is_instant & state.unit_alive[:, None] & t_act & (ud4 <= c4_rad) & (ep4 > 0.0)
        raw4 = (ep4 * jax.random.uniform(k_u, (n_u, 4), minval=0.5, maxval=1.5) * he_dmod[:, None]).astype(jnp.int32)
        if params.enable_under_armor:
            arm4, is_u4c, sides4c = blast_armor_for_tiles(k_u, state, params, target_pos, u_tiles)
            net4 = jnp.where(u_in4, jnp.maximum(0, raw4 - arm4), jnp.int32(0))
            wear4c = jnp.where(net4 > 0, (net4 // 10) + 1, jnp.int32(0))
            if new_under_c is not None:
                new_under_c = jnp.maximum(0, new_under_c - jnp.sum(jnp.where(is_u4c, wear4c, jnp.int32(0)), axis=-1))
            lat_w4c = jnp.where(~is_u4c, wear4c, jnp.int32(0))
            _s4c = jnp.arange(4, dtype=jnp.int32)
            new_side_c = jnp.maximum(0, new_side_c - jnp.sum(jnp.where(sides4c[:, :, None] == _s4c[None, None, :], lat_w4c[:, :, None], jnp.int32(0)), axis=1))
        else:
            net4 = jnp.where(u_in4, jnp.maximum(0, raw4 - state.unit_armor[:, 1:2]), jnp.int32(0))
        net_d = jnp.sum(net4, axis=-1)
        u_in = jnp.any(u_in4, axis=-1)
    else:
        u_dist = jnp.sqrt(jnp.sum((state.unit_pos - target_pos[None, :]) ** 2, axis=-1).astype(jnp.float32))
        eff_pu = unit_p_map[state.unit_pos[:, 0], state.unit_pos[:, 1]]
        u_in = is_instant & state.unit_alive & (u_dist <= c4_rad) & (eff_pu > 0.0)
        raw_d = (eff_pu * jax.random.uniform(k_u, (n_u,), minval=0.5, maxval=1.5) * he_dmod).astype(jnp.int32)
        if params.enable_under_armor:
            arm_u, is_uc, sides_c = blast_armor_for_tiles(k_u, state, params, target_pos, state.unit_pos)
            net_d = jnp.where(u_in, jnp.maximum(0, raw_d - arm_u), jnp.int32(0))
            wear_c = jnp.where(net_d > 0, (net_d // 10) + 1, jnp.int32(0))
            if new_under_c is not None:
                new_under_c = jnp.maximum(0, new_under_c - jnp.where(is_uc, wear_c, jnp.int32(0)))
            lat_wc = jnp.where(~is_uc, wear_c, jnp.int32(0))
            _s4c = jnp.arange(4, dtype=jnp.int32)
            new_side_c = jnp.maximum(0, new_side_c - jnp.where(sides_c[:, None] == _s4c[None, :], lat_wc[:, None], jnp.int32(0)))
        else:
            arm_u = state.unit_armor[:, 1]
            net_d = jnp.where(u_in, jnp.maximum(0, raw_d - arm_u), jnp.int32(0))
    new_hp = jnp.maximum(0, state.unit_hp - net_d)
    killed = u_in & (new_hp <= 0)
    new_alive = state.unit_alive & (~killed)
    new_stun_c = state.unit_stun
    new_unconc = state.unit_unconscious
    if params.enable_exact_damage_types:
        k_cs_c = jax.random.fold_in(k_u, 77)
        smod_c = get_damage_modifier(params, state.unit_armor_id, jnp.int32(DT_STUN))
        mcs_c = jnp.maximum(jnp.int32(0), net_d // 4)
        rcs_c = jnp.floor(jax.random.uniform(k_cs_c, (n_u,)) * (mcs_c + 1).astype(jnp.float32)).astype(jnp.int32)
        new_stun_c = state.unit_stun + jnp.where(u_in & new_alive & (net_d > 0) & (smod_c > 0.0), rcs_c, jnp.int32(0))
        ko_c = new_alive & (new_stun_c >= new_hp)
        if params.enable_exact_unconscious:
            nc_c = state.unit_is_large | (state.unit_species == SPECIES_ZOMBIE)
            new_hp = jnp.where(ko_c & nc_c, jnp.int32(0), new_hp)
            killed = killed | (ko_c & nc_c)
            ko_c = ko_c & (~nc_c)
        new_alive = new_alive & (~ko_c)
        new_unconc = jnp.where(jnp.asarray(params.enable_unconscious_wakeup, dtype=jnp.bool_) & ko_c, jnp.bool_(True), new_unconc)
        killed = killed | ko_c
    if params.enable_exact_unconscious:
        unc_p = unit_p_map[state.unit_pos[:, 0], state.unit_pos[:, 1]]
        unc_d = jnp.sqrt(jnp.sum((state.unit_pos - target_pos[None, :]) ** 2, axis=-1).astype(jnp.float32))
        carried_c = get_carried_body_mask(state, params)
        unc_thr_c = jnp.float32(26.0) if params.enable_exact_zombify_psi_and_blast else jnp.float32(20.0)
        unc_k = is_instant & state.unit_unconscious & (~state.unit_alive) & (~carried_c) & (unc_d <= c4_rad) & (unc_p > unc_thr_c)
        new_hp = jnp.where(unc_k, jnp.int32(0), new_hp)
        new_unconc = new_unconc & (~unc_k)
    if params.enable_large_unit_footprint:
        new_grid = clear_grid_footprint(state.unit_grid, state.unit_pos, state.unit_is_large, killed)
    else:
        new_grid = clear_grid_at(state.unit_grid, state.unit_pos, killed)
    is_e = state.unit_team != t_team
    enemy_dmg = jnp.sum(jnp.where(is_e, net_d, 0)).astype(jnp.int32)
    enemy_kills = jnp.sum(killed & is_e).astype(jnp.int32)
    self_dmg = jnp.sum(jnp.where(~is_e, net_d, 0)).astype(jnp.int32)
    self_kills = jnp.sum(killed & (~is_e)).astype(jnp.int32)

    civ_dist_c = jnp.sqrt(jnp.sum((state.civ_pos - target_pos[None, :]) ** 2, axis=-1).astype(jnp.float32))
    civ_k_c = is_instant & jnp.asarray(params.enable_civilians, dtype=jnp.bool_) & state.civ_alive & (civ_dist_c <= jnp.float32(C4_BLAST_RADIUS)) & (unit_p_map[state.civ_pos[:, 0], state.civ_pos[:, 1]] > 0.0)
    new_civ_alive_c = state.civ_alive & (~civ_k_c)
    n_civ_k_c = jnp.sum(civ_k_c).astype(jnp.int32)

    dest_it_c = in_blast & (unit_p_map > 20.0)
    kw = dict(
        rng=rng,
        terrain=new_terrain,
        terrain_hp=new_thp,
        ground_grenade_timer=new_gt,
        ground_grenade_owner=new_go,
        unit_grid=new_grid,
        unit_alive=new_alive,
        unit_unconscious=new_unconc,
        unit_hp=new_hp,
        unit_stun=new_stun_c,
        unit_armor=new_side_c,
        unit_tu=set_at(state.unit_tu, thrower_idx, new_tu),
        unit_got_hit=state.unit_got_hit | (net_d > 0),
        unit_damaged_this_turn=state.unit_damaged_this_turn | (net_d > 0),
        civ_alive=new_civ_alive_c,
        stats=state.stats.replace(
            he_grenades_thrown=add_at(state.stats.he_grenades_thrown, t_team, can_use.astype(jnp.int32)),
            cover_destroyed=add_at(state.stats.cover_destroyed, t_team, jnp.sum(broken).astype(jnp.int32) + (nd_c4 if use_edges_c else 0)),
            damage_dealt=add_at(state.stats.damage_dealt, t_team, enemy_dmg),
            kills=add_at(state.stats.kills, t_team, enemy_kills),
            civilians_killed=add_at(state.stats.civilians_killed, t_team, n_civ_k_c),
        ),
    )
    if use_edges_c:
        kw["edge_w"] = ew_c4
        kw["edge_n"] = en_c4
    if new_c4 is not None:
        kw["unit_c4_count"] = new_c4
    if params.enable_under_armor and new_under_c is not None:
        kw["unit_under_armor"] = new_under_c
    if params.enable_exact_throw_facing_and_blast_cleanup:
        tp_c4 = state.unit_pos[thrower_idx]
        dy_c4, dx_c4 = target_pos[0] - tp_c4[0], target_pos[1] - tp_c4[1]
        nf_c4 = jnp.where((dy_c4 != 0) | (dx_c4 != 0), direction_from_delta(dy_c4, dx_c4), state.unit_facing[thrower_idx])
        kw["unit_facing"] = set_at(state.unit_facing, thrower_idx, nf_c4)
    if params.enable_exact_unconscious and params.enable_ground_loot and state.ground_weapon_id is not None and state.ground_weapon_ammo is not None:
        kw["ground_weapon_id"] = jnp.where(dest_it_c, jnp.int8(-1), state.ground_weapon_id)
        kw["ground_weapon_ammo"] = jnp.where(dest_it_c, jnp.int16(0), state.ground_weapon_ammo)
    if params.enable_terrain_tu_costs and state.terrain_tu_cost is not None:
        rubble_c = broken & (is_wall | is_cov)
        kw["terrain_tu_cost"] = jnp.where(rubble_c, jnp.maximum(state.terrain_tu_cost, jnp.uint8(6)), state.terrain_tu_cost)
    if params.enable_static_lamps_and_oxce_hand_detonation and state.static_light_map is not None:
        kw["static_light_map"] = jnp.where(broken, jnp.uint8(0), state.static_light_map)
    out_st = state.replace(**kw)
    out_st = apply_blast_wounds_and_morale(
        jax.random.fold_in(k_u, 91), out_st, params, net_d, u_in, new_alive
    )
    out_st = clear_blasted_ground_items(out_st, params, dest_it_c)
    if params.enable_exact_zombification:
        out_st = hatch_dead_zombies(out_st, params, killed)
    new_morale_c = out_st.unit_morale
    morale_changed = False
    if params.enable_exact_morale_panic or params.enable_officer_morale_and_full_panic:
        cas_c4 = (killed & (new_hp <= 0)) if params.enable_exact_throw_facing_and_blast_cleanup else killed
        new_morale_c = apply_casualty_morale(
            new_morale_c, state.unit_alive, state.unit_orig_team, state.unit_team,
            state.unit_bravery, state.unit_is_large, params, cas_c4, killer_idx=thrower_idx,
            unit_rank=state.unit_rank,
        )
        morale_changed = True
    if params.enable_exact_civilians:
        new_morale_c = apply_civilian_kill_morale(
            new_morale_c, out_st.unit_alive, state.unit_orig_team, state.unit_team,
            state.unit_bravery, state.unit_is_large, params, t_team, n_civ_k_c,
            killer_idx=thrower_idx, unit_rank=state.unit_rank,
        )
        morale_changed = True
    if morale_changed:
        out_st = out_st.replace(unit_morale=new_morale_c)
    if params.enable_exact_terrain_armor and out_st.explosive_terrain is not None:
        out_st = trigger_chained_terrain_explosions(out_st, params, broken)
    return out_st, enemy_dmg, enemy_kills, self_dmg, self_kills


def update_ai_danger_map(
    danger_map: jnp.ndarray,
    prev_alive: jnp.ndarray,
    new_alive: jnp.ndarray,
    unit_pos: jnp.ndarray,
    unit_team: jnp.ndarray,
    decay: float = 1.0,
) -> jnp.ndarray:
    """OpenXcom Node::TYPE_DANGEROUS / Xilmi AIModule.cpp:3189 death-zone tracking:
    Marks a 3x3 danger zone (+1.0) in `danger_map[dead_team]` whenever a unit dies so
    subsequent squadmates flank around active kill-zones instead of conga-lining!
    """
    from jaxcom.mechanics.batching import gcond, gwhen
    died = prev_alive & (~new_alive)
    any_died = jnp.any(died)

    def _apply_deaths(dm):
        h, w = dm.shape[1], dm.shape[2]
        dmap = dm * jnp.float32(decay)
        n_u = unit_pos.shape[0]
        if n_u <= 32:
            # R2.9: bitmask + popcount count of dead units per team within the 3x3 window (exact integer count)
            bits = jnp.uint32(1) << jnp.arange(n_u, dtype=jnp.uint32)
            in_y = jnp.abs(jnp.arange(h, dtype=jnp.int32)[None, :] - unit_pos[:, 0:1]) <= 1
            in_x = jnp.abs(jnp.arange(w, dtype=jnp.int32)[None, :] - unit_pos[:, 1:2]) <= 1
            b0 = jnp.where(died & (unit_team == 0), bits, jnp.uint32(0))[:, None]
            b1 = jnp.where(died & (unit_team == 1), bits, jnp.uint32(0))[:, None]
            row0 = jax.lax.reduce(jnp.where(in_y, b0, jnp.uint32(0)), jnp.uint32(0), jax.lax.bitwise_or, (0,))
            row1 = jax.lax.reduce(jnp.where(in_y, b1, jnp.uint32(0)), jnp.uint32(0), jax.lax.bitwise_or, (0,))
            col = jax.lax.reduce(jnp.where(in_x, bits[:, None], jnp.uint32(0)), jnp.uint32(0), jax.lax.bitwise_or, (0,))
            rows = jnp.stack([row0, row1], axis=0)
            add = jax.lax.population_count(rows[:, :, None] & col[None, None, :]).astype(jnp.float32)
            return jnp.clip(dmap + add, 0.0, 3.0)
        ys = jnp.arange(h, dtype=jnp.int32)[None, :, None]
        xs = jnp.arange(w, dtype=jnp.int32)[None, None, :]
        in3 = (jnp.abs(ys - unit_pos[:, 0:1, None]) <= 1) & (jnp.abs(xs - unit_pos[:, 1:2, None]) <= 1)
        add0 = jnp.sum((died & (unit_team == 0))[:, None, None] & in3, axis=0).astype(jnp.float32)
        add1 = jnp.sum((died & (unit_team == 1))[:, None, None] & in3, axis=0).astype(jnp.float32)
        return jnp.clip(dmap + jnp.stack([add0, add1], axis=0), 0.0, 3.0)

    if decay == 1.0:
        return gwhen(any_died, _apply_deaths, danger_map)
    return gcond(any_died, _apply_deaths, lambda dm: jnp.clip(dm * jnp.float32(decay), 0.0, 3.0), danger_map)



def toggle_carry_unconscious_body(
    state: EnvState,
    params: EnvParams,
    uid: jnp.ndarray,
) -> tuple[EnvState, jnp.ndarray]:
    """OpenXcom Inventory.cpp:323-336 (pick up / drop unconscious body item, 8 TU):
    - If `unit_carrying_body[uid] >= 0`: drop carried body onto `unit_pos[uid]` for 8 TU.
    - Else if an unconscious non-large unit (not already carried) lies within Chebyshev <= 1:
      pick it up into `unit_carrying_body[uid]` for 8 TU and move its position with carrier!
    Returns (new_state, action_performed_bool).
    """
    if state.unit_carrying_body is None:
        return state, jnp.bool_(False)
    n_u = state.unit_alive.shape[0]
    cur_b = state.unit_carrying_body[uid].astype(jnp.int32)
    is_carrying = cur_b >= 0
    can_act = state.unit_alive[uid] & (~state.unit_is_large[uid]) & (~state.unit_panicked[uid]) & (state.unit_tu[uid] >= CARRY_BODY_TU_COST)
    has_primed_g = (state.unit_primed_grenade[uid] >= 0) if state.unit_primed_grenade is not None else jnp.bool_(False)

    # Drop path
    do_drop = can_act & is_carrying
    cur_b_c = jnp.clip(cur_b, 0, n_u - 1)
    pos_after_drop = jnp.where(do_drop, set_at(state.unit_pos, cur_b_c, state.unit_pos[uid]), state.unit_pos)

    # Pickup path: find nearest uncarried unconscious non-large unit within Chebyshev <= 1
    already_carried = jnp.any(state.unit_carrying_body[:, None] == jnp.arange(n_u, dtype=jnp.int8)[None, :], axis=0)
    cheb = jnp.maximum(jnp.abs(state.unit_pos[:, 0] - state.unit_pos[uid, 0]), jnp.abs(state.unit_pos[:, 1] - state.unit_pos[uid, 1]))
    elig = (
        state.unit_unconscious
        & (~state.unit_alive)
        & (~state.unit_is_large)
        & (~already_carried)
        & (jnp.arange(n_u, dtype=jnp.int32) != uid)
        & (cheb <= 1)
    )
    has_elig = jnp.any(elig)
    # Prefer own team first, then closest
    prio = jnp.where(elig, jnp.where(state.unit_orig_team == state.unit_team[uid], 10 - cheb, 5 - cheb), jnp.int32(-1))
    pick_id = jnp.argmax(prio).astype(jnp.int32)
    do_pick = can_act & (~is_carrying) & (~has_primed_g) & has_elig
    pos_after_pick = jnp.where(do_pick, set_at(state.unit_pos, pick_id, state.unit_pos[uid]), state.unit_pos)

    did = do_drop | do_pick
    new_pos = jnp.where(do_drop, pos_after_drop, pos_after_pick)
    new_cb_u = jnp.where(do_drop, jnp.int8(-1), jnp.where(do_pick, pick_id.astype(jnp.int8), state.unit_carrying_body[uid]))
    new_tu = jnp.where(did, jnp.maximum(0, state.unit_tu[uid] - CARRY_BODY_TU_COST), state.unit_tu[uid])
    kw = dict(
        unit_pos=new_pos,
        unit_carrying_body=set_at(state.unit_carrying_body, uid, new_cb_u),
        unit_tu=set_at(state.unit_tu, uid, new_tu),
    )
    if state.unit_offhand_occupied is not None:
        kw["unit_offhand_occupied"] = set_at(
            state.unit_offhand_occupied,
            uid,
            jnp.where(do_pick, jnp.bool_(True), jnp.where(do_drop & (~has_primed_g), jnp.bool_(False), state.unit_offhand_occupied[uid])),
        )
    return state.replace(**kw), did


def sync_carried_body_positions(state: EnvState, params: EnvParams) -> EnvState:
    """Keep carried unconscious bodies synced to their carrier's tile; auto-drop if carrier died/KO'd or body died/woke."""
    if state.unit_carrying_body is None:
        return state
    any_cb = jnp.any(state.unit_carrying_body != jnp.int8(-1))

    def _do_sync(s: EnvState) -> EnvState:
        n_u = s.unit_alive.shape[0]
        cb = s.unit_carrying_body.astype(jnp.int32)
        has_cb = cb >= 0
        cb_c = jnp.clip(cb, 0, n_u - 1)
        still_valid = has_cb & s.unit_alive & s.unit_unconscious[cb_c] & (~s.unit_alive[cb_c])

        # Vectorised sequential loop: body cb_c[i] takes the position of the LAST valid carrier i (gather-max, no scatter).
        u_ids = jnp.arange(n_u, dtype=jnp.int32)
        win_b = jnp.max(
            jnp.where(still_valid[:, None] & (cb_c[:, None] == u_ids[None, :]), u_ids[:, None], jnp.int32(-1)),
            axis=0,
        )
        new_pos = jnp.where((win_b >= 0)[:, None], s.unit_pos[jnp.maximum(win_b, 0)], s.unit_pos)
        dropped_cb = has_cb & (~still_valid)
        new_cb = jnp.where(still_valid, s.unit_carrying_body, jnp.int8(-1))
        kw = dict(unit_pos=new_pos, unit_carrying_body=new_cb)
        if s.unit_offhand_occupied is not None:
            # Inventory.cpp:323: dropping a carried body frees the off-hand unless still holding a primed grenade!
            holding_pg = (s.unit_primed_grenade >= 0) if s.unit_primed_grenade is not None else jnp.zeros((n_u,), dtype=jnp.bool_)
            kw["unit_offhand_occupied"] = jnp.where(dropped_cb & (~holding_pg), jnp.bool_(False), s.unit_offhand_occupied)
        return s.replace(**kw)

    if _GATE_RARE_POST():
        return gwhen(any_cb, _do_sync, state)
    return _do_sync(state)


def unload_held_weapon(
    state: EnvState,
    params: EnvParams,
    uid: jnp.ndarray,
) -> tuple[EnvState, jnp.ndarray]:
    """OpenXcom Inventory.cpp:805-849 (Inventory::unload):
    Spend 8 TU to unload a loaded finite-clip weapon (both hands free -> off-hand not occupied),
    converting the current clip into +1 spare clip and setting unit_ammo[uid] = 0!
    """
    wid_raw = state.unit_weapon_id[uid]
    wid = jnp.maximum(jnp.int32(0), wid_raw)
    clip_sz = params.rules.weapon_clip_size[wid]
    off_free = (~state.unit_offhand_occupied[uid]) if state.unit_offhand_occupied is not None else jnp.bool_(True)
    legal = (
        state.unit_alive[uid]
        & (~state.unit_is_large[uid])
        & (~state.unit_panicked[uid])
        & (wid_raw >= 0)
        & (clip_sz > 0)
        & (state.unit_ammo[uid] > 0)
        & (state.unit_tu[uid] >= UNLOAD_TU_COST)
        & off_free
    )
    new_ammo = jnp.where(legal, jnp.int32(0), state.unit_ammo[uid])
    new_clips = jnp.where(legal, state.unit_spare_clips[uid] + jnp.int32(1), state.unit_spare_clips[uid])
    new_tu = jnp.where(legal, jnp.maximum(0, state.unit_tu[uid] - UNLOAD_TU_COST), state.unit_tu[uid])
    out = state.replace(
        unit_ammo=set_at(state.unit_ammo, uid, new_ammo),
        unit_spare_clips=set_at(state.unit_spare_clips, uid, new_clips),
        unit_tu=set_at(state.unit_tu, uid, new_tu),
    )
    return out, legal


def prime_held_grenade(
    state: EnvState,
    params: EnvParams,
    uid: jnp.ndarray,
    fuse_turns: jnp.ndarray,
) -> tuple[EnvState, jnp.ndarray]:
    """OpenXcom PrimeGrenadeState.cpp:54-169 & Inventory.cpp:766-774:
    - If `fuse_turns < 0` and unit holds a primed grenade: unprime it (0 TU, Inventory.cpp:774).
    - Else prime an HE grenade in hand for `floor(max_tu * 50 / 100)` TU with `fuse_turns` (0..23).
    """
    if state.unit_primed_grenade is None:
        return state, jnp.bool_(False)
    cur_f = state.unit_primed_grenade[uid]
    tu_prime = get_action_tu_cost(state.unit_max_tu[uid], jnp.int32(GRENADE_PRIME_TU_PCT))
    base_ok = state.unit_alive[uid] & (~state.unit_is_large[uid]) & (~state.unit_panicked[uid])
    do_unprime = base_ok & (fuse_turns < 0) & (cur_f >= 0)
    do_prime = base_ok & (fuse_turns >= 0) & (cur_f < 0) & (state.unit_he_grenades[uid] > 0) & (state.unit_tu[uid] >= tu_prime)
    new_f = jnp.where(do_unprime, jnp.int8(-1), jnp.where(do_prime, jnp.clip(fuse_turns, 0, 23).astype(jnp.int8), cur_f))
    new_tu = jnp.where(do_prime, jnp.maximum(0, state.unit_tu[uid] - tu_prime), state.unit_tu[uid])
    kw = dict(
        unit_primed_grenade=set_at(state.unit_primed_grenade, uid, new_f),
        unit_tu=set_at(state.unit_tu, uid, new_tu),
    )
    if state.unit_offhand_occupied is not None:
        # BattleUnit.cpp:1532: holding a primed grenade in off-hand triggers the -20% two-handed accuracy penalty!
        carrying = (state.unit_carrying_body[uid] >= 0) if state.unit_carrying_body is not None else jnp.bool_(False)
        new_off = jnp.where(do_prime, jnp.bool_(True), jnp.where(do_unprime & (~carrying), jnp.bool_(False), state.unit_offhand_occupied[uid]))
        kw["unit_offhand_occupied"] = set_at(state.unit_offhand_occupied, uid, new_off)
    return state.replace(**kw), (do_unprime | do_prime)


def drop_dead_man_primed_grenades(
    state: EnvState,
    prev_alive: jnp.ndarray,
    params: EnvParams,
) -> EnvState:
    """OpenXcom UnitDieBState.cpp:278-295:
    If a unit holding a live primed grenade (`unit_primed_grenade >= 0`) dies or falls unconscious,
    drop the live grenade onto `ground_grenade_timer` at their tile (dead-man's switch)!
    """
    if state.unit_primed_grenade is None:
        return state
    newly_down = prev_alive & (~state.unit_alive) & (state.unit_primed_grenade >= 0)

    def _do_drop_pg(s: EnvState) -> EnvState:
        n_u = s.unit_alive.shape[0]
        ngt, ngo = scatter_last_writer(
            (s.ground_grenade_timer, s.ground_grenade_owner), s.unit_pos, newly_down,
            (s.unit_primed_grenade, s.unit_team.astype(jnp.int8)),
        )
        new_pg = jnp.where(newly_down, jnp.int8(-1), s.unit_primed_grenade)
        new_he = jnp.where(newly_down, jnp.maximum(jnp.int32(0), s.unit_he_grenades - jnp.int32(1)), s.unit_he_grenades)
        kw = dict(
            ground_grenade_timer=ngt,
            ground_grenade_owner=ngo,
            unit_primed_grenade=new_pg,
            unit_he_grenades=new_he,
        )
        if s.unit_offhand_occupied is not None:
            carrying_now = (s.unit_carrying_body >= 0) if s.unit_carrying_body is not None else jnp.zeros((n_u,), dtype=jnp.bool_)
            kw["unit_offhand_occupied"] = jnp.where(newly_down & (~carrying_now), jnp.bool_(False), s.unit_offhand_occupied)
        return s.replace(**kw)

    if _GATE_RARE_POST():
        return gwhen(jnp.any(newly_down), _do_drop_pg, state)
    return _do_drop_pg(state)


def pickup_live_grenade(
    state: EnvState,
    params: EnvParams,
    uid: jnp.ndarray,
) -> tuple[EnvState, jnp.ndarray]:
    """OpenXcom Inventory.cpp / BattlescapeGame::takeItemFromGround & Xilmi AIModule.cpp:6330-6343 (tryToPickUpGrenade):
    An alive 1x1 unit standing on or adjacent (Chebyshev <= 1) to a live primed ground grenade
    (`ground_grenade_timer >= 0`) spends 8 TU (`PICKUP_TU_COST`) to scoop it up into hand (`unit_primed_grenade`),
    clearing the ground timer and adding +1 HE grenade so it can immediately throw it back for 25% TU!
    Returns (new_state, picked_bool).
    """
    if (not params.enable_grenade_throwback) or (state.unit_primed_grenade is None):
        return state, jnp.bool_(False)
    h, w = state.terrain.shape
    uid_i = jnp.asarray(uid, dtype=jnp.int32)
    pos = state.unit_pos[uid_i]
    # O(1) 3x3 direct gather in exact row-major order (matches full-grid argmax tie-breaking bit-for-bit!)
    d9_y = jnp.array([-1, -1, -1, 0, 0, 0, 1, 1, 1], dtype=jnp.int32)
    d9_x = jnp.array([-1, 0, 1, -1, 0, 1, -1, 0, 1], dtype=jnp.int32)
    is_ctr9 = jnp.array([False, False, False, False, True, False, False, False, False], dtype=jnp.bool_)
    wy = pos[0] + d9_y
    wx = pos[1] + d9_x
    in_b9 = (wy >= 0) & (wy < h) & (wx >= 0) & (wx < w)
    cy9 = jnp.clip(wy, 0, h - 1)
    cx9 = jnp.clip(wx, 0, w - 1)
    gt9 = state.ground_grenade_timer[cy9, cx9]
    go9 = state.ground_grenade_owner[cy9, cx9]
    t9 = state.terrain[cy9, cx9]
    cand9 = (
        in_b9
        & (gt9 >= 0)
        & (go9 < 2)
        & (t9 != TILE_FULL_WALL)
        & (t9 != TILE_DOOR_CLOSED)
    )
    has_cand = jnp.any(cand9)
    prio9 = jnp.where(
        cand9,
        jnp.where(is_ctr9, jnp.int32(100), jnp.int32(50)) - gt9.astype(jnp.int32),
        jnp.int32(-1000),
    )
    best_k = jnp.argmax(prio9)
    gy = cy9[best_k]
    gx = cx9[best_k]
    fuse_val = gt9[best_k]

    legal = (
        state.unit_alive[uid_i]
        & (~state.unit_is_large[uid_i])
        & (~state.unit_panicked[uid_i])
        & (state.unit_primed_grenade[uid_i] < 0)
        & (state.unit_tu[uid_i] >= jnp.int32(PICKUP_TU_COST))
        & has_cand
    )
    new_gt = jnp.where(legal, set_at(state.ground_grenade_timer, (gy, gx), jnp.int8(-1)), state.ground_grenade_timer)
    new_go = jnp.where(legal, set_at(state.ground_grenade_owner, (gy, gx), jnp.int8(-1)), state.ground_grenade_owner)
    new_pg = set_at(state.unit_primed_grenade, uid_i, jnp.where(legal, fuse_val, state.unit_primed_grenade[uid_i]))
    new_he = set_at(state.unit_he_grenades, uid_i, jnp.where(legal, state.unit_he_grenades[uid_i] + jnp.int32(1), state.unit_he_grenades[uid_i]))
    new_tu = set_at(state.unit_tu, uid_i, jnp.where(legal, jnp.maximum(0, state.unit_tu[uid_i] - jnp.int32(PICKUP_TU_COST)), state.unit_tu[uid_i]))
    kw = dict(
        ground_grenade_timer=new_gt,
        ground_grenade_owner=new_go,
        unit_primed_grenade=new_pg,
        unit_he_grenades=new_he,
        unit_tu=new_tu,
    )
    if state.unit_offhand_occupied is not None:
        kw["unit_offhand_occupied"] = set_at(state.unit_offhand_occupied, uid_i, state.unit_offhand_occupied[uid_i] | legal)
    return state.replace(**kw), legal


def apply_killer_reveal(
    state: EnvState,
    params: EnvParams,
    prev_alive: jnp.ndarray,
    killer_idx: jnp.ndarray,
) -> EnvState:
    """OpenXcom BattlescapeGame.cpp:717-720 (checkForCasualties):
    `if (victim->getFaction() == FACTION_HOSTILE && murderer) { murderer->setTurnsSinceSpotted(0); }`
    Whenever a hostile Team 1 alien is killed by a live Team 0 unit, the alien hive mind immediately
    learns the killer's tile (updating `last_seen_enemy[1]` and surviving aliens' `unit_known_enemy_pos/turns`)!
    """
    if not params.enable_oxce_rf_threshold_and_killer_reveal:
        return state
    k_i = jnp.asarray(killer_idx, dtype=jnp.int32)
    alien_killed = jnp.any(prev_alive & (~state.unit_alive) & (state.unit_team == 1))
    valid_k = (k_i >= 0) & state.unit_alive[jnp.maximum(0, k_i)] & (state.unit_team[jnp.maximum(0, k_i)] == 0)
    do_rev = alien_killed & valid_k

    def _do_rev(s: EnvState) -> EnvState:
        k_pos = s.unit_pos[jnp.maximum(0, k_i)]
        new_lse = jnp.where(
            do_rev,
            set_at(s.last_seen_enemy, (jnp.int32(1), k_pos[0], k_pos[1]), jnp.float32(1.0)),
            s.last_seen_enemy,
        )
        kw = dict(last_seen_enemy=new_lse)
        if params.enable_exact_spotting_memory and s.unit_known_enemy_pos is not None and s.unit_known_enemy_turns is not None:
            al_surv = do_rev & s.unit_alive & (s.unit_team == 1)
            intel_tbl_k = params.rules.species_intelligence_exact if params.enable_exact_xcom1_rules_and_cqc else params.rules.species_intelligence
            al_intel = intel_tbl_k[s.unit_species].astype(jnp.int8)
            kw["unit_known_enemy_pos"] = jnp.where(al_surv[:, None], k_pos[None, :].astype(jnp.int16), s.unit_known_enemy_pos)
            kw["unit_known_enemy_turns"] = jnp.where(al_surv, jnp.maximum(s.unit_known_enemy_turns, al_intel), s.unit_known_enemy_turns)
        return s.replace(**kw)

    if _GATE_RARE_POST():
        return gwhen(do_rev, _do_rev, state)
    return _do_rev(state)


def drop_held_weapon(
    state: EnvState,
    params: EnvParams,
    uid: jnp.ndarray,
) -> tuple[EnvState, jnp.ndarray]:
    """OpenXcom xcom1/inventories.rul:22 & Inventory.cpp:323 (STR_RIGHT_HAND -> STR_GROUND = 2 TU):
    Drop held weapon onto ground_weapon_id/ammo at unit's feet for 2 TU (shedding encumbrance weight
    or passing a weapon to a teammate). If the unit holds a holstered secondary weapon under
    `enable_secondary_inventory`, automatically draws the secondary weapon into the primary slot!
    Returns (new_state, dropped_bool).
    """
    if not params.enable_oxce_rf_threshold_and_killer_reveal:
        return state, jnp.bool_(False)
    uid_i = jnp.asarray(uid, dtype=jnp.int32)
    wid = state.unit_weapon_id[uid_i]
    ammo = state.unit_ammo[uid_i]
    clip_sz = params.rules.weapon_clip_size[jnp.maximum(0, wid)]
    has_sec = (
        (state.unit_sec_weapon_id[uid_i] >= 0)
        if (params.enable_secondary_inventory and state.unit_sec_weapon_id is not None)
        else jnp.bool_(False)
    )
    has_drop_val = (wid >= 0) & ((ammo > 0) | (clip_sz < 0) | has_sec)
    legal = (
        state.unit_alive[uid_i]
        & (~state.unit_is_large[uid_i])
        & (~state.unit_panicked[uid_i])
        & (state.unit_tu[uid_i] >= jnp.int32(DROP_WEAPON_TU_COST))
        & has_drop_val
    )
    pos = state.unit_pos[uid_i]
    new_tu = set_at(state.unit_tu, uid_i, jnp.where(legal, jnp.maximum(0, state.unit_tu[uid_i] - jnp.int32(DROP_WEAPON_TU_COST)), state.unit_tu[uid_i]))
    kw = dict(unit_tu=new_tu)
    if state.ground_weapon_id is not None and state.ground_weapon_ammo is not None:
        kw["ground_weapon_id"] = jnp.where(legal, set_at(state.ground_weapon_id, (pos[0], pos[1]), wid.astype(jnp.int8)), state.ground_weapon_id)
        kw["ground_weapon_ammo"] = jnp.where(legal, set_at(state.ground_weapon_ammo, (pos[0], pos[1]), ammo.astype(jnp.int16)), state.ground_weapon_ammo)
    dropped_unarmed = jnp.int32(-1) if params.enable_exact_throw_facing_and_blast_cleanup else wid
    if params.enable_secondary_inventory and state.unit_sec_weapon_id is not None and state.unit_sec_ammo is not None:
        sec_w = state.unit_sec_weapon_id[uid_i].astype(jnp.int32)
        sec_a = state.unit_sec_ammo[uid_i].astype(jnp.int32)
        draw_sec = legal & has_sec
        new_wid = jnp.where(draw_sec, sec_w, jnp.where(legal, dropped_unarmed, wid))
        new_ammo = jnp.where(draw_sec, sec_a, jnp.where(legal, jnp.int32(0), ammo))
        new_sw = jnp.where(draw_sec, jnp.int8(-1), state.unit_sec_weapon_id[uid_i])
        new_sa = jnp.where(draw_sec, jnp.int16(0), state.unit_sec_ammo[uid_i])
        kw["unit_weapon_id"] = set_at(state.unit_weapon_id, uid_i, new_wid)
        kw["unit_ammo"] = set_at(state.unit_ammo, uid_i, new_ammo)
        kw["unit_sec_weapon_id"] = set_at(state.unit_sec_weapon_id, uid_i, new_sw)
        kw["unit_sec_ammo"] = set_at(state.unit_sec_ammo, uid_i, new_sa)
    else:
        kw["unit_weapon_id"] = set_at(state.unit_weapon_id, uid_i, jnp.where(legal, dropped_unarmed, wid))
        kw["unit_ammo"] = set_at(state.unit_ammo, uid_i, jnp.where(legal, jnp.int32(0), ammo))
    return state.replace(**kw), legal
