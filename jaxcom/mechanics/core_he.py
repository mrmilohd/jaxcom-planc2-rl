"""JaxCom-Core v4 exact HE grenade mechanics ported from OpenXcom C++.

OpenXcom C++ sources cited (``~/autoresearch/jxaudit/SupSuper_OpenXcom``):
- ``bin/standard/xcom1/items.rul:540-550``:
    ``STR_GRENADE``: ``power: 50``, ``damageType: 3`` (``DT_HE``), ``blastRadius: 5``, ``weight: 3``.
- ``bin/standard/xcom1/armors.rul:12-26``:
    ``STR_NONE_UC``: ``frontArmor: 12``, ``sideArmor: 8``, ``rearArmor: 5``, ``underArmor: 2``,
    ``damageModifier[DT_HE=3] = 1.0``.
- ``src/Battlescape/TileEngine.cpp:1211-1284,1322-1359,1410-1437`` (``TileEngine::explode``):
    * ``maxRadius = blastRadius`` (5 tiles for ``STR_GRENADE``).
    * Linear distance falloff: ``power_ -= 10`` per tile step (``TileEngine.cpp:1422``).
    * Wall/cover blockage: ``power_ -= (verticalBlockage + horizontalBlockage) * 2``
      (``TileEngine.cpp:1435-1436``; approximated on the Core flat tile grid by
      ``ray_blast_attenuation``: ``-90`` for full wall / closed door, ``-20`` for half cover).
    * Explosive damage range: ``Mod::EXPLOSIVE_DAMAGE_RANGE = 50`` ->
      ``min = power_ * 50 / 100``, ``max = power_ * 150 / 100``, rolled via
      ``RNG::generate(min, max)`` (``TileEngine.cpp:1229,1282-1283,1337``).
    * Ground-zero under-armor: when ``abs(x - centerX) < 2 && abs(y - centerY) < 2``
      (same tile or 8-neighbor, Chebyshev distance <= 1), calls
      ``bu->damage(Position(0, 0, 0), ...)`` -> ``SIDE_UNDER`` (``TileEngine.cpp:1327-1338``).
    * Beyond 1 tile Chebyshev: directional hit side relative to blast center
      (``TileEngine.cpp:1340-1344``).
- ``src/Savegame/BattleUnit.cpp:1106-1179,1213,1333-1335`` (``BattleUnit::damage``):
    * ``power = (int)floor(power * _armor->getDamageModifier(DT_HE))`` (``:1106``).
    * ``relative == (0,0,0)`` -> ``SIDE_UNDER`` (``:1112-1115``); otherwise directional
      ``[FRONT, RIGHT, REAR, LEFT]`` (``:1118-1153``).
    * Armor wear on penetrating hit (``net_dmg > 0``):
      ``setArmor(getArmor(side) - (power / 10) - 1, side)`` (``:1213``).
    * Grenade TU costs: ``BA_PRIME = 50%`` TU + ``BA_THROW = 25%`` TU (``:1333-1335``).
- ``src/Battlescape/Projectile.cpp:216-310,371-396`` & ``TileEngine.cpp:3035``:
    * Throwing accuracy scatter (``applyAccuracy``) and wall bounce (``clamp_throw_to_wall``).
    * No invented minimum throw distance of 2 tiles (any target tile ``d2 >= 1`` within
      throw range is legal).

Gated behind default-OFF ``EnvParams.core_exact_he`` and enabled in ``core_v4_he``.
"""

from __future__ import annotations

import math
import numpy as np
import jax
import jax.numpy as jnp

from jaxcom.state import (
    EnvState,
    EnvParams,
    TILE_FULL_WALL,
    TILE_HALF_COVER,
    TILE_DOOR_CLOSED,
)
from jaxcom.rules import DT_HE
from jaxcom.mechanics.batching import clear_grid_at, set_at, add_at, compact_gwhen
from jaxcom.mechanics.los import direction_from_delta, turn_towards_with_tu
from jaxcom.mechanics.combat import (
    compute_hit_side,
    get_action_tu_cost,
    get_damage_modifier,
    apply_core_casualty_morale,
)
from jaxcom.mechanics.explosives import (
    GRENADE_THROW_TU_PCT,
    get_grenade_tu_cost,
    get_throwing_accuracy_exact,
    scatter_throw_target,
    ray_blast_attenuation,
)


CORE_HE_BLAST_RADIUS = 5.0   # xcom1/items.rul:550 (STR_GRENADE blastRadius: 5)
CORE_HE_DECAY_PER_TILE = 10.0  # TileEngine.cpp:1422 (power_ -= 10 per tile)

# Precomputed verbatim 2D TileEngine::explode ray tables (TileEngine.cpp:3828-3963)
# Pure NumPy arrays (never module-level jnp!) to avoid JAX tracer leaks.
_EXPLODE_MAX_R = 5
_EXPLODE_WIN = 2 * _EXPLODE_MAX_R + 1  # 11


def _build_explode_ray_tables_np() -> dict[str, np.ndarray]:
    angles = list(range(0, 361, 3))  # 121 angles: 0, 3, ..., 360
    n_rays = len(angles)
    n_steps = _EXPLODE_MAX_R + 1  # l = 0..5

    dy = np.zeros((n_rays, n_steps), dtype=np.int32)
    dx = np.zeros((n_rays, n_steps), dtype=np.int32)
    orig_dy = np.zeros((n_rays, _EXPLODE_MAX_R), dtype=np.int32)
    orig_dx = np.zeros((n_rays, _EXPLODE_MAX_R), dtype=np.int32)
    c1_dy = np.zeros((n_rays, _EXPLODE_MAX_R), dtype=np.int32)
    c1_dx = np.zeros((n_rays, _EXPLODE_MAX_R), dtype=np.int32)
    c2_dy = np.zeros((n_rays, _EXPLODE_MAX_R), dtype=np.int32)
    c2_dx = np.zeros((n_rays, _EXPLODE_MAX_R), dtype=np.int32)
    has_corner = np.zeros((n_rays, _EXPLODE_MAX_R), dtype=np.bool_)
    has_orig = np.zeros((n_rays, _EXPLODE_MAX_R), dtype=np.bool_)

    # Pathfinding::vectorToDirection (Pathfinding.cpp:424-439): (dx, dy) -> dir
    dir_map = {
        (0, -1): 0,   # N
        (1, -1): 1,   # NE
        (1, 0): 2,    # E
        (1, 1): 3,    # SE
        (0, 1): 4,    # S
        (-1, 1): 5,   # SW
        (-1, 0): 6,   # W
        (-1, -1): 7,  # NW
    }
    # Diagonal corner offsets (dy, dx) from origin (TileEngine.cpp:4240-4335)
    # Note dir==1 (NE) uses origin+N twice (verbatim OpenXcom quirk).
    diag_corners = {
        1: ((-1, 0), (-1, 0)),  # NE
        3: ((1, 0), (0, 1)),    # SE
        5: ((1, 0), (0, -1)),   # SW
        7: ((-1, 0), (0, -1)),  # NW
    }

    for ri, te in enumerate(angles):
        rad = te * math.pi / 180.0
        sin_te = math.sin(rad)
        cos_te = math.cos(rad)
        for l in range(1, n_steps):
            dx[ri, l] = int(math.floor(10.5 + l * sin_te)) - 10
            dy[ri, l] = int(math.floor(10.5 + l * cos_te)) - 10
            oy, ox = int(dy[ri, l - 1]), int(dx[ri, l - 1])
            ny, nx = int(dy[ri, l]), int(dx[ri, l])
            orig_dy[ri, l - 1] = oy
            orig_dx[ri, l - 1] = ox
            d = dir_map.get((nx - ox, ny - oy), -1)
            if d != -1:
                if l >= 2:
                    has_orig[ri, l - 1] = True
                if d in diag_corners:
                    has_corner[ri, l - 1] = True
                    (d1y, d1x), (d2y, d2x) = diag_corners[d]
                    c1_dy[ri, l - 1] = oy + d1y
                    c1_dx[ri, l - 1] = ox + d1x
                    c2_dy[ri, l - 1] = oy + d2y
                    c2_dx[ri, l - 1] = ox + d2x

    tile_flat = ((dy + _EXPLODE_MAX_R) * _EXPLODE_WIN + (dx + _EXPLODE_MAX_R)).reshape(-1).astype(np.int32)
    step_l = np.broadcast_to(np.arange(n_steps, dtype=np.int32)[None, :], (n_rays, n_steps)).copy()
    return {
        "dy": dy,
        "dx": dx,
        "orig_dy": orig_dy,
        "orig_dx": orig_dx,
        "c1_dy": c1_dy,
        "c1_dx": c1_dx,
        "c2_dy": c2_dy,
        "c2_dx": c2_dx,
        "has_corner": has_corner,
        "has_orig": has_orig,
        "tile_flat": tile_flat,
        "step_l": step_l,
    }


_EXPLODE_TABS_NP = _build_explode_ray_tables_np()


def explode_2d_window(
    terrain: jnp.ndarray,
    center: jnp.ndarray,
    power: jnp.ndarray,
    max_radius: jnp.ndarray,
    wall_block: bool = True,
) -> jnp.ndarray:
    """Verbatim 2D OpenXcom TileEngine::explode (TileEngine.cpp:3784-3965) on an 11x11 window
    around ``center``, returning int32 (11, 11) first-visit blast power per tile."""
    h, w = terrain.shape
    cy, cx = center[0], center[1]
    dy = jnp.asarray(_EXPLODE_TABS_NP["dy"])
    dx = jnp.asarray(_EXPLODE_TABS_NP["dx"])
    ty = cy + dy
    tx = cx + dx
    in_b = (ty >= 0) & (ty < h) & (tx >= 0) & (tx < w)
    # Ray stops as soon as any step goes out of bounds
    in_b_cum = jnp.cumprod(in_b.astype(jnp.int32), axis=1).astype(jnp.bool_)

    n_rays, n_steps = dy.shape
    if wall_block:
        def _he_block_at(y_arr: jnp.ndarray, x_arr: jnp.ndarray) -> jnp.ndarray:
            ok = (y_arr >= 0) & (y_arr < h) & (x_arr >= 0) & (x_arr < w)
            t = terrain[jnp.clip(y_arr, 0, h - 1), jnp.clip(x_arr, 0, w - 1)]
            b = jnp.where(
                (t == TILE_FULL_WALL) | (t == TILE_DOOR_CLOSED),
                jnp.int32(255),  # TileEngine.cpp:4379: full-height walls/doors block 255 HE; half cover (6 layers) blocks 0
                jnp.int32(0),
            )
            return jnp.where(ok, b, jnp.int32(0))

        b_orig = _he_block_at(cy + jnp.asarray(_EXPLODE_TABS_NP["orig_dy"]), cx + jnp.asarray(_EXPLODE_TABS_NP["orig_dx"]))
        b_c1 = _he_block_at(cy + jnp.asarray(_EXPLODE_TABS_NP["c1_dy"]), cx + jnp.asarray(_EXPLODE_TABS_NP["c1_dx"]))
        b_c2 = _he_block_at(cy + jnp.asarray(_EXPLODE_TABS_NP["c2_dy"]), cx + jnp.asarray(_EXPLODE_TABS_NP["c2_dx"]))
        corner_b = jnp.where(jnp.asarray(_EXPLODE_TABS_NP["has_corner"]), (b_c1 + b_c2) // jnp.int32(2), jnp.int32(0))
        orig_b = jnp.where(jnp.asarray(_EXPLODE_TABS_NP["has_orig"]), b_orig, jnp.int32(0))
        step_loss = jnp.int32(10) + jnp.int32(2) * (corner_b + orig_b)
    else:
        step_loss = jnp.full((n_rays, _EXPLODE_MAX_R), jnp.int32(10), dtype=jnp.int32)

    cum_loss = jnp.concatenate(
        [jnp.zeros((n_rays, 1), dtype=jnp.int32), jnp.cumsum(step_loss, axis=1)],
        axis=1,
    )
    p0 = power.astype(jnp.int32)
    p_ray = p0 - cum_loss
    step_l = jnp.asarray(_EXPLODE_TABS_NP["step_l"])
    valid = in_b_cum & (p_ray > jnp.int32(0)) & (step_l <= max_radius.astype(jnp.int32))

    tile_flat = jnp.asarray(_EXPLODE_TABS_NP["tile_flat"])
    valid_flat = valid.reshape(-1)
    p_flat = p_ray.reshape(-1)
    # TileEngine.cpp:3846-3850: tilesAffected keeps the maximum power across all rays reaching the tile
    max_p = jnp.zeros((_EXPLODE_WIN * _EXPLODE_WIN,), dtype=jnp.int32).at[tile_flat].max(
        jnp.where(valid_flat, p_flat, jnp.int32(0))
    )
    return max_p.reshape(_EXPLODE_WIN, _EXPLODE_WIN)

V4_HE_PRESETS: dict[str, dict] = {
    "core_v4_he": {
        "core_exact_he": True,
        "enable_grenade_prime_tu": True,
        "enable_wall_blast_block": True,
    },
}


CORE_MAX_GROUND_GRENADES = 16  # fixed-size slots for primed fuse-0 grenades lying on the ground (core_cpp_rules)


def init_core_he(state: EnvState, params: EnvParams) -> EnvState:
    """Allocate ``unit_under_armor`` (and, under core_cpp_rules, the ground-grenade slots) for Core exact HE."""
    if state.unit_under_armor is None:
        under_arm = params.rules.armor_under[state.unit_armor_id].astype(jnp.int32)
        state = state.replace(unit_under_armor=under_arm)
    if params.core_cpp_rules and state.core_gren_fuse is None:
        k = CORE_MAX_GROUND_GRENADES
        state = state.replace(
            core_gren_pos=jnp.zeros((k, 2), dtype=jnp.int32),
            core_gren_fuse=jnp.full((k,), -1, dtype=jnp.int32),
            core_gren_team=jnp.zeros((k,), dtype=jnp.int32),
            core_gren_unit=jnp.full((k,), -1, dtype=jnp.int32),
        )
    return state


def _store_core_ground_grenade(state: EnvState, t_team: jnp.ndarray, land_pos: jnp.ndarray, thrower_idx: jnp.ndarray) -> EnvState:
    """ProjectileFlyBState.cpp:698-712: a fuse-0 primed grenade that does not explode on throw
    (fuseThrowEvent false: Options::battleInstantGrenade off, BFT_SET fuse) is dropped on the landing tile
    (BattlescapeGame::dropItem -> TileEngine::itemDrop) and waits for BattlescapeGame::endTurn."""
    free = state.core_gren_fuse < 0
    slot = jnp.argmax(free).astype(jnp.int32)
    return state.replace(
        core_gren_pos=set_at(state.core_gren_pos, slot, land_pos.astype(jnp.int32)),
        core_gren_fuse=set_at(state.core_gren_fuse, slot, jnp.int32(0)),
        core_gren_team=set_at(state.core_gren_team, slot, jnp.asarray(t_team, dtype=jnp.int32)),
        core_gren_unit=set_at(state.core_gren_unit, slot, jnp.asarray(thrower_idx, dtype=jnp.int32)),
    )


def detonate_core_ground_grenades(
    state: EnvState,
    params: EnvParams,
    act: jnp.ndarray | bool = True,
) -> tuple[EnvState, jnp.ndarray]:
    """BattlescapeGame.cpp:585-641 (endTurn, _triggerProcessed): every grenade with fuseTimer==0 and an enabled fuse
    explodes (BattleItem.cpp:291-325 fuseTimeEvent) at the end of every non-neutral side's turn, BEFORE
    fuseEndTurnUpdate (BattlescapeGame.cpp:661-670) and SavedBattleGame::endTurn (side switch, prepareNewTurn:
    bleeding, morale/panic, stun recovery). The blast attack is GetBeforeShoot(BA_TRIGGER_TIMED_GRENADE,
    item->getOwner() == nullptr, item) (ProjectileFlyBState.cpp:497 moveToOwner(nullptr)), and UpdateAttacker
    (RuleItem.cpp:48-62) then sets the attacker to the item's previous owner: the thrower is the killer for
    casualty morale, as for an immediate blast.

    Returns (state, rewards[2]) where rewards are the per-team shaping terms for the blast damage / kills,
    attributed to the throwing team. Slots are processed in landing order."""
    k = state.core_gren_fuse.shape[0]
    act = jnp.asarray(act, dtype=jnp.bool_)
    hot = (state.core_gren_fuse == 0) & act
    n_hot = jnp.where(jnp.any(hot), jnp.int32(k) - jnp.argmax(hot[::-1]).astype(jnp.int32), jnp.int32(0))

    def _body(carry):
        i, st, r = carry
        g_team = st.core_gren_team[i]
        g_pos = st.core_gren_pos[i]
        g_unit = st.core_gren_unit[i]
        is_hot = hot[i]

        def _det(s_in):
            s_o, e_dmg, e_k, s_dmg, s_k = detonate_core_he_at(s_in, params, g_team, g_pos, act=is_hot, thrower_idx=g_unit)
            a = params.alpha_shaping
            r_own = a * (params.dmg_weight * e_dmg.astype(jnp.float32) + params.kill_weight * e_k.astype(jnp.float32)
                         - params.dmg_weight * s_dmg.astype(jnp.float32) - params.death_weight * s_k.astype(jnp.float32))
            r_opp = a * (params.dmg_weight * s_dmg.astype(jnp.float32) + params.kill_weight * s_k.astype(jnp.float32)
                         - params.dmg_weight * e_dmg.astype(jnp.float32) - params.death_weight * e_k.astype(jnp.float32))
            rr = jnp.where(g_team == 0, jnp.array([r_own, r_opp]), jnp.array([r_opp, r_own])).astype(jnp.float32)
            return s_o, rr

        s_new, rr = jax.lax.cond(is_hot, _det, lambda s_in: (s_in, jnp.zeros((2,), jnp.float32)), st)
        s_new = s_new.replace(core_gren_fuse=set_at(s_new.core_gren_fuse, i, jnp.where(is_hot, jnp.int32(-1), s_new.core_gren_fuse[i])))
        return i + jnp.int32(1), s_new, r + rr

    _, st_out, r_out = jax.lax.while_loop(
        lambda c: c[0] < n_hot, _body, (jnp.int32(0), state, jnp.zeros((2,), jnp.float32))
    )
    if params.core_cpp_rules and st_out.core_unit_vis_bits is not None:
        # TileEngine.cpp:3982: explode() ends with calculateFOV around the blast (dead units stop blocking sight).
        from jaxcom.mechanics import core_sight as _f0_sight
        st_out = compact_gwhen(n_hot > jnp.int32(0), lambda s: _f0_sight.refresh_state_vis_3d(s, params), st_out)
    return st_out, r_out


def core_he_mask(
    alive: jnp.ndarray,
    has_he: jnp.ndarray,
    e_vis_alive: jnp.ndarray,
    los_all: jnp.ndarray,
    d2_all: jnp.ndarray,
    he_max_r_sq: jnp.ndarray,
    terrain: jnp.ndarray | None = None,
    origin_pos: jnp.ndarray | None = None,
    target_pos: jnp.ndarray | None = None,
    cpp_rules: bool = False,
    kneeling: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """OpenXcom-faithful Core HE throw legality mask: removes invented min-dist-2 restriction
    and aligns throw-arc legality with `clamp_throw_to_wall` (0% stop-short invariant).
    Under `cpp_rules=True`, drops flat 2D LOS/wall blocks and uses C++ `validThrowRange`
    so 3D parabolic throws over walls are legal (TileEngine.cpp:6230-6310, ProjectileFlyBState.cpp:901-966)."""
    if cpp_rules:
        # validThrowRange(strength=30, weight=3): max_d = 12.633 (standing, oz=19) or 11.733 (kneeling, oz=11)
        # Keep >= he_max_r_sq so no recorded tight-range case is masked into END_TURN.
        from jaxcom.mechanics.explosives import get_max_throw_range
        lvl = jnp.where(kneeling, jnp.float32(9.0), jnp.float32(17.0)) if kneeling is not None else jnp.float32(17.0)
        max_r = get_max_throw_range(jnp.int32(30), jnp.int32(3), level_voxels=lvl)
        max_r_sq = jnp.maximum(he_max_r_sq.astype(jnp.float32), max_r * max_r)
        return alive & has_he & e_vis_alive & (d2_all >= 1) & (d2_all.astype(jnp.float32) <= max_r_sq) & (d2_all <= jnp.int32(400))
    ok = alive & has_he & e_vis_alive & los_all & (d2_all >= 1) & (d2_all <= he_max_r_sq)
    if terrain is not None and origin_pos is not None and target_pos is not None:
        from jaxcom.mechanics.explosives import clamp_throw_to_wall
        land = jax.vmap(lambda tp: clamp_throw_to_wall(terrain, origin_pos, tp))(target_pos)
        arc_ok = jnp.all(land == target_pos, axis=-1)
        ok = ok & arc_ok
    return ok


def detonate_core_he_at(
    state: EnvState,
    params: EnvParams,
    t_team: jnp.ndarray,
    target_pos: jnp.ndarray,
    power_override: jnp.ndarray | None = None,
    radius_override: jnp.ndarray | None = None,
    act: jnp.ndarray | bool = True,
    thrower_idx: jnp.ndarray | None = None,  # V4 HOOK morale
) -> tuple[EnvState, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """OpenXcom TileEngine.cpp:1211-1437 & BattleUnit.cpp:1106-1213 exact Core HE blast."""
    rng, k_dmg, k_side = jax.random.split(state.rng, 3)
    he_power = (
        power_override
        if power_override is not None
        else jnp.float32(params.rules.he_grenade_power)
    )
    eff_rad = (
        radius_override
        if radius_override is not None
        else jnp.float32(CORE_HE_BLAST_RADIUS)
    )
    n_units = state.unit_alive.shape[0]

    dy = state.unit_pos[:, 0] - target_pos[0]
    dx = state.unit_pos[:, 1] - target_pos[1]

    # Verbatim 2D OpenXcom TileEngine::explode (TileEngine.cpp:3784-3965):
    # integer step decay (-10/step), accumulating horizontalBlockage*2, corner averaging, 3-deg rays.
    win_power = explode_2d_window(
        state.terrain,
        target_pos,
        he_power,
        eff_rad,
        wall_block=bool(params.enable_wall_blast_block),
    )
    wy = dy + jnp.int32(_EXPLODE_MAX_R)
    wx = dx + jnp.int32(_EXPLODE_MAX_R)
    in_win = (wy >= 0) & (wy < jnp.int32(_EXPLODE_WIN)) & (wx >= 0) & (wx < jnp.int32(_EXPLODE_WIN))
    if params.core_cpp_rules:
        # TileEngine.cpp:3896-3898: unconscious units in tile inventory take SIDE_UNDER blast damage.
        is_unconc = state.unit_unconscious & (~state.unit_alive)
        hit_elig = state.unit_alive | is_unconc
        # TileEngine.cpp:3934-3960,4339-4354: l==1 horizontalBlockage checks center TILE_FULL_WALL (O_OBJECT=255), stopping all rays.
        is_wall_center = state.terrain[target_pos[0], target_pos[1]] == jnp.uint8(TILE_FULL_WALL)
        eff_pu = jnp.where(
            hit_elig & in_win & (~is_wall_center),
            win_power[jnp.clip(wy, 0, _EXPLODE_WIN - 1), jnp.clip(wx, 0, _EXPLODE_WIN - 1)],
            jnp.int32(0),
        )
    else:
        is_unconc = jnp.zeros_like(state.unit_alive)
        hit_elig = state.unit_alive
        eff_pu = jnp.where(
            hit_elig & in_win,
            win_power[jnp.clip(wy, 0, _EXPLODE_WIN - 1), jnp.clip(wx, 0, _EXPLODE_WIN - 1)],
            jnp.int32(0),
        )
    u_in_blast = hit_elig & (eff_pu > jnp.int32(0))

    # TileEngine.cpp:1229,1282-1283,1337: integer RNG::generate(power*50/100, power*150/100)
    p_int = eff_pu.astype(jnp.int32)
    lo = (p_int * jnp.int32(50)) // jnp.int32(100)
    hi = (p_int * jnp.int32(150)) // jnp.int32(100)
    span = jnp.maximum(jnp.int32(1), hi - lo + jnp.int32(1))
    bits = jax.random.bits(k_dmg, (n_units,), dtype=jnp.uint32)
    raw_roll = lo + (bits % span.astype(jnp.uint32)).astype(jnp.int32)

    # BattleUnit.cpp:1106: armor damageModifier[DT_HE]
    dmg_mod = get_damage_modifier(params, state.unit_armor_id, jnp.int32(DT_HE))
    mod_dmg = jnp.floor(raw_roll.astype(jnp.float32) * dmg_mod).astype(jnp.int32)

    # TileEngine.cpp:1327-1344 & BattleUnit.cpp:1112-1153:
    # |dy| < 2 & |dx| < 2 -> SIDE_UNDER; unconscious units always hit with Position(0,0,0) -> SIDE_UNDER (TileEngine.cpp:3898)
    is_under = ((jnp.abs(dy) < jnp.int32(2)) & (jnp.abs(dx) < jnp.int32(2))) | is_unconc
    side_keys = jax.random.split(k_side, n_units)
    sides = jax.vmap(lambda k, up, f: compute_hit_side(k, target_pos, up, f))(
        side_keys, state.unit_pos, state.unit_facing
    )
    side_arm = state.unit_armor[jnp.arange(n_units, dtype=jnp.int32), sides]
    if state.unit_under_armor is not None:
        under_arm = state.unit_under_armor
    else:
        under_arm = params.rules.armor_under[state.unit_armor_id].astype(jnp.int32)
    eff_armor = jnp.where(is_under, under_arm, side_arm)

    net_u_dmg = jnp.where(u_in_blast, jnp.maximum(jnp.int32(0), mod_dmg - eff_armor), jnp.int32(0))

    # Xilmi OXCE RuleDamageType.cpp:35,234,263 & BattleUnit.cpp:2021,2054: std::round(net_dmg * 0.1f)
    pen = u_in_blast & (net_u_dmg > jnp.int32(0))
    wear = jnp.where(pen, (net_u_dmg + jnp.int32(5)) // jnp.int32(10), jnp.int32(0))
    side_mask = (jnp.arange(4, dtype=jnp.int32)[None, :] == sides[:, None]) & (pen & (~is_under))[:, None]
    new_unit_armor = jnp.where(
        side_mask,
        jnp.maximum(jnp.int32(0), state.unit_armor - wear[:, None]),
        state.unit_armor,
    )
    new_under_armor = state.unit_under_armor
    if new_under_armor is not None:
        new_under_armor = jnp.where(
            pen & is_under,
            jnp.maximum(jnp.int32(0), new_under_armor - wear),
            new_under_armor,
        )

    new_hp = jnp.maximum(jnp.int32(0), state.unit_hp - net_u_dmg)
    killed = u_in_blast & (new_hp <= jnp.int32(0))
    new_alive = state.unit_alive & (~killed)
    new_unconc = (state.unit_unconscious & (~killed)) if params.core_cpp_rules else state.unit_unconscious
    new_grid = clear_grid_at(state.unit_grid, state.unit_pos, killed & state.unit_alive)

    # Core morale on HE damage and kills
    new_morale = state.unit_morale
    if params.enable_morale:
        from jaxcom.core_config import CORE_MORALE_HE_HIT_DROP

        he_drop = jnp.where(net_u_dmg > jnp.int32(0), jnp.int32(CORE_MORALE_HE_HIT_DROP), jnp.int32(0))
        new_morale = jnp.maximum(
            jnp.int32(0), state.unit_morale.astype(jnp.int32) - he_drop
        ).astype(state.unit_morale.dtype)
        new_morale = apply_core_casualty_morale(
            new_morale, state.unit_alive, state.unit_team, state.unit_pos,
            state.core_unit_vis_bits, killed, t_team, state.terrain.shape[1],
        )

    # --- V4 HOOK morale begin ---
    if params.core_exact_morale and params.enable_morale:
        from jaxcom.mechanics import core_morale as _v4_mor
        m_hit = _v4_mor.blast_hit_morale(state.unit_morale, state, net_u_dmg, include_unconc=bool(params.core_cpp_rules))
        new_morale = _v4_mor.casualty_morale(m_hit, state, killed, jnp.int32(-1) if thrower_idx is None else thrower_idx)
    # --- V4 HOOK morale end ---
    new_core_uvis = state.core_unit_vis_bits
    if new_core_uvis is not None:
        new_core_uvis = jnp.where(killed[:, None], jnp.uint32(0), new_core_uvis)

    is_enemy = state.unit_team != t_team
    is_ally = state.unit_team == t_team
    enemy_dmg = jnp.sum(jnp.where(is_enemy, net_u_dmg, jnp.int32(0))).astype(jnp.int32)
    enemy_kills = jnp.sum(killed & is_enemy).astype(jnp.int32)
    self_dmg = jnp.sum(jnp.where(is_ally, net_u_dmg, jnp.int32(0))).astype(jnp.int32)
    self_kills = jnp.sum(killed & is_ally).astype(jnp.int32)
    stats = state.stats.replace(
        grenade_kills=add_at(state.stats.grenade_kills, t_team, enemy_kills),
        damage_dealt=add_at(state.stats.damage_dealt, t_team, enemy_dmg),
        kills=add_at(state.stats.kills, t_team, enemy_kills),
    )
    new_state = state.replace(
        rng=rng,
        unit_grid=new_grid,
        unit_alive=new_alive,
        unit_unconscious=new_unconc,
        unit_hp=new_hp,
        unit_armor=new_unit_armor,
        unit_under_armor=new_under_armor,
        unit_morale=new_morale,
        unit_got_hit=state.unit_got_hit | (net_u_dmg > jnp.int32(0)),
        core_unit_vis_bits=new_core_uvis,
        stats=stats,
    )
    if params.core_wounds:
        from jaxcom.mechanics.core_wounds import apply_blast_wounds as _v4_wounds_blast
        new_state = _v4_wounds_blast(new_state, params, net_u_dmg, u_in_blast, include_unconc=bool(params.core_cpp_rules))
    if params.core_stun:
        from jaxcom.mechanics.core_stun import apply_blast_stun as _v4_stun_blast
        new_state = _v4_stun_blast(new_state, params, net_u_dmg, u_in_blast, t_team, include_unconc=bool(params.core_cpp_rules))
    return new_state, enemy_dmg, enemy_kills, self_dmg, self_kills


def _cpp_trace_parabola_3d(
    ox_v: jnp.ndarray,
    oy_v: jnp.ndarray,
    oz_v: jnp.ndarray,
    tx_v: jnp.ndarray,
    ty_v: jnp.ndarray,
    tz_v: jnp.ndarray,
    curv: jnp.ndarray,
    dx_d: jnp.ndarray,
    dy_d: jnp.ndarray,
    dz_d: jnp.ndarray,
    ter: jnp.ndarray,
    ug: jnp.ndarray,
    uh: jnp.ndarray,
    is_w_door: jnp.ndarray,
    my_uid: jnp.ndarray,
    max_vz: int = 96,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Exact 3D TileEngine::calculateParabolaVoxel + calculateLineVoxel (TileEngine.cpp:162-197, 4894-4934).

    Uses 4 z-levels (vz < 96, z=1..3 open sky per grules_oracle.cpp:330).
    Returns (hit, land_y, land_x, oob).
    """
    h, w = ter.shape
    ro = jnp.sqrt(((tx_v - ox_v) ** 2 + (ty_v - oy_v) ** 2 + (tz_v - oz_v) ** 2).astype(jnp.float32))
    fi0 = jnp.arccos(jnp.clip((tz_v - oz_v).astype(jnp.float32) / jnp.maximum(ro, jnp.float32(1e-6)), jnp.float32(-1.0), jnp.float32(1.0)))
    te0 = jnp.arctan2((ty_v - oy_v).astype(jnp.float32), (tx_v - ox_v).astype(jnp.float32))
    te = te0 + (dx_d.astype(jnp.float32) / jnp.maximum(ro, jnp.float32(1e-6))) * jnp.float32(0.5 * math.pi)
    fi = fi0 + ((dz_d + dy_d).astype(jnp.float32) / jnp.maximum(ro, jnp.float32(1e-6))) * jnp.float32(math.pi / 14.0) * curv
    cf = jnp.cos(te) * jnp.sin(fi)
    sf = jnp.sin(te) * jnp.sin(fi)
    cfz = jnp.cos(fi)
    zA = jnp.sqrt(ro) * curv
    zK = jnp.float32(4.0) * zA / jnp.maximum(ro * ro, jnp.float32(1e-6))

    def _chk(vx, vy, vz):
        oob = (vz < 0) | (vz >= max_vz) | (vx < 0) | (vx >= w * 16) | (vy < 0) | (vy >= h * 16)
        in_ground_z = (~oob) & (vz < 24)
        tx_ = jnp.clip(vx >> 4, 0, w - 1)
        ty_ = jnp.clip(vy >> 4, 0, h - 1)
        lx = vx & 15
        ly = vy & 15
        lz = jnp.clip(vz, 0, 23) >> 1
        tv = ter[ty_, tx_]
        thit = in_ground_z & (
            (lz == 0)
            | (tv == jnp.uint8(TILE_FULL_WALL))
            | ((tv == jnp.uint8(1)) & (lz < 6))
            | ((tv == jnp.uint8(TILE_DOOR_CLOSED)) & jnp.where(is_w_door[ty_, tx_], (15 - lx) < 2, ly < 2))
        )
        u = ug[ty_, tx_].astype(jnp.int32)
        uhit = (
            in_ground_z
            & (~thit)
            & (u >= 0)
            & (u != my_uid)
            & (vz > 0)
            & (vz <= uh[jnp.clip(u, 0, uh.shape[0] - 1)])
            & (((2 * lx - 15) ** 2 + (2 * ly - 15) ** 2) <= 36)
        )
        return oob | thit | uhit, oob

    def _line_vox(ox0, oy0, oz0, ox1, oy1, oz1, v0, v1, v2, cnt):
        sxy = jnp.abs(oy1 - oy0) > jnp.abs(ox1 - ox0)
        x0a = jnp.where(sxy, oy0, ox0)
        y0a = jnp.where(sxy, ox0, oy0)
        x1a = jnp.where(sxy, oy1, ox1)
        y1a = jnp.where(sxy, ox1, oy1)
        sxz = jnp.abs(oz1 - oz0) > jnp.abs(x1a - x0a)
        x0 = jnp.where(sxz, oz0, x0a)
        z0 = jnp.where(sxz, x0a, oz0)
        x1 = jnp.where(sxz, oz1, x1a)
        z1 = jnp.where(sxz, x1a, oz1)
        y0, y1 = y0a, y1a
        adx = jnp.abs(x1 - x0)
        ady = jnp.abs(y1 - y0)
        adz = jnp.abs(z1 - z0)
        sx = jnp.where(x0 > x1, jnp.int32(-1), jnp.int32(1))
        sy = jnp.where(y0 > y1, jnp.int32(-1), jnp.int32(1))
        sz = jnp.where(z0 > z1, jnp.int32(-1), jnp.int32(1))

        def _lc(st):
            return st[14]

        def _unsw(xa, ya, za):
            cx1 = jnp.where(sxz, za, xa)
            cz1 = jnp.where(sxz, xa, za)
            cx2 = jnp.where(sxy, ya, cx1)
            cy2 = jnp.where(sxy, cx1, ya)
            return cx2, cy2, cz1

        def _pv(cond, u0, u1, u2, c, px, py, pz):
            return (
                tuple(jnp.where(cond, a, b) for a, b in zip(u1, u0)),
                tuple(jnp.where(cond, a, b) for a, b in zip(u2, u1)),
                (jnp.where(cond, px, u2[0]), jnp.where(cond, py, u2[1]), jnp.where(cond, pz, u2[2])),
                c + jnp.where(cond, jnp.int32(1), jnp.int32(0)),
            )

        def _lb(st):
            x, y, z, dxy, dxz, u0x, u0y, u0z, u1x, u1y, u1z, u2x, u2y, u2z, _, c, _, _ = st
            u0, u1, u2 = (u0x, u0y, u0z), (u1x, u1y, u1z), (u2x, u2y, u2z)
            p0x, p0y, p0z = _unsw(x, y, z)
            u0, u1, u2, c = _pv(jnp.bool_(True), u0, u1, u2, c, p0x, p0y, p0z)
            h0, o0 = _chk(p0x, p0y, p0z)
            at_end = x == x1
            cont0 = (~h0) & (~at_end)

            dxy1 = dxy - ady
            sy_cond = dxy1 < 0
            ny = jnp.where(sy_cond, y + sy, y)
            ndxy = jnp.where(sy_cond, dxy1 + adx, dxy1)
            p1x, p1y, p1z = _unsw(x, ny, z)
            do1 = cont0 & sy_cond
            u0, u1, u2, c = _pv(do1, u0, u1, u2, c, p1x, p1y, p1z)
            h1r, o1r = jax.lax.cond(do1, lambda _: _chk(p1x, p1y, p1z), lambda _: (jnp.bool_(False), jnp.bool_(False)), None)
            h1 = do1 & h1r
            o1 = h1 & o1r

            cont1 = cont0 & (~h1)
            dxz1 = dxz - adz
            sz_cond = dxz1 < 0
            nz = jnp.where(sz_cond, z + sz, z)
            ndxz = jnp.where(sz_cond, dxz1 + adx, dxz1)
            p2x, p2y, p2z = _unsw(x, ny, nz)
            do2 = cont1 & sz_cond
            u0, u1, u2, c = _pv(do2, u0, u1, u2, c, p2x, p2y, p2z)
            h2r, o2r = jax.lax.cond(do2, lambda _: _chk(p2x, p2y, p2z), lambda _: (jnp.bool_(False), jnp.bool_(False)), None)
            h2 = do2 & h2r
            o2 = h2 & o2r

            hit = h0 | h1 | h2
            oob = jnp.where(h0, o0, jnp.where(h1, o1, o2))
            done = hit | at_end
            return (
                x + sx, ny, nz, ndxy, ndxz,
                u0[0], u0[1], u0[2], u1[0], u1[1], u1[2], u2[0], u2[1], u2[2], ~done, c, hit, oob,
            )

        init = (
            x0, y0, z0, adx >> 1, adx >> 1,
            v0[0], v0[1], v0[2], v1[0], v1[1], v1[2], v2[0], v2[1], v2[2],
            jnp.bool_(True), cnt, jnp.bool_(False), jnp.bool_(False),
        )
        res = jax.lax.while_loop(_lc, _lb, init)
        return (res[5], res[6], res[7]), (res[8], res[9], res[10]), (res[11], res[12], res[13]), res[15], res[16], res[17]

    def _pc(pst):
        _, _, z_cur, _, _, _, _, hit, it_i = pst
        return (~hit) & (z_cur > jnp.int32(0)) & (it_i < jnp.int32(600))

    def _pb(pst):
        i_v, lp, _, v0, v1, v2, cnt, _, it_i = pst
        fi_f = i_v.astype(jnp.float32)
        px_ = (ox_v.astype(jnp.float32) + fi_f * cf).astype(jnp.int32)
        py_ = (oy_v.astype(jnp.float32) + fi_f * sf).astype(jnp.int32)
        pz_ = (oz_v.astype(jnp.float32) + fi_f * cfz - zK * (fi_f - ro * jnp.float32(0.5)) ** 2 + zA).astype(jnp.int32)
        nv0, nv1, nv2, ncnt, hit, oob = _line_vox(lp[0], lp[1], lp[2], px_, py_, pz_, v0, v0, v1, cnt - jnp.int32(1))
        return i_v + jnp.int32(1), (px_, py_, pz_), pz_, nv0, nv1, nv2, ncnt, hit, it_i + jnp.int32(1)

    start_p = (ox_v, oy_v, oz_v)
    p_res = jax.lax.while_loop(
        _pc, _pb,
        (jnp.int32(8), start_p, oz_v, start_p, start_p, start_p, jnp.int32(1), jnp.bool_(False), jnp.int32(0)),
    )
    _, _, _, v0, _, _, cnt, hit, _ = p_res
    oob = p_res[7] & False  # placeholder overwritten below via final check
    # Check oob at final impact voxel using last step
    dvx = jnp.where(cnt >= jnp.int32(3), v0[0], ox_v)
    dvy = jnp.where(cnt >= jnp.int32(3), v0[1], oy_v)
    _, oob = _chk(p_res[5][0], p_res[5][1], p_res[5][2])
    return hit & (ro > jnp.float32(0.0)), dvy >> jnp.int32(4), dvx >> jnp.int32(4), oob | (~hit) | (ro <= jnp.float32(0.0))


def _cpp_apply_throw_accuracy(
    k_roll: jnp.ndarray,
    k_dy: jnp.ndarray,
    k_dx: jnp.ndarray,
    ox_v: jnp.ndarray,
    oy_v: jnp.ndarray,
    oz_v: jnp.ndarray,
    tx_v: jnp.ndarray,
    ty_v: jnp.ndarray,
    tz_v: jnp.ndarray,
    throwing_acc: jnp.ndarray,
    use_dice_extract_order: bool = True,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Exact Projectile::applyAccuracy for BA_THROW (Projectile.cpp:639-766, shootingSpreadMode=1)."""
    throw_r = jax.random.randint(k_roll, (), 0, 101)
    if use_dice_extract_order:
        sy0 = jax.random.randint(k_dy, (), -2, 3)
        sx0 = jax.random.randint(k_dx, (), -2, 3)
        u_extra = jax.random.uniform(k_dx, (14, 2))
        xy_u = jnp.concatenate(
            [jnp.array([[(sx0.astype(jnp.float32) + 2.5) / 5.0, (sy0.astype(jnp.float32) + 2.5) / 5.0]], dtype=jnp.float32), u_extra],
            axis=0,
        )
        throw_z_u = jax.random.uniform(k_roll, ())
    else:
        xy_u = jax.random.uniform(k_dx, (15, 2))
        throw_z_u = jax.random.uniform(k_roll, ())

    x_dist = jnp.abs(ox_v - tx_v)
    y_dist = jnp.abs(oy_v - ty_v)
    z_dist = jnp.abs(oz_v - tz_v)
    xy_raw = jnp.where(x_dist <= y_dist, (x_dist >> 2) + y_dist, x_dist + (y_dist >> 2))
    xy_shift = (xy_raw.astype(jnp.float32) * jnp.float32(0.839)).astype(jnp.int32)
    z_shift = jnp.where(xy_shift <= z_dist, (xy_shift >> 1) + z_dist, xy_shift + (z_dist >> 1))

    dev0 = throw_r - throwing_acc
    dev0 = dev0 + jnp.where(dev0 >= 0, jnp.int32(50), jnp.int32(10))
    dev0 = jnp.maximum(jnp.int32(1), (z_shift * dev0) // jnp.int32(200))

    # Exact loop-free vectorization of the 15-step circle-rejection loop:
    # iteration 0 uses dev0 (shifted=False); if it fails, shifted becomes True and dev becomes
    # dev1 = int(dev0 * 0.85) for all remaining iterations 1..14 (never changes again).
    dev1 = (dev0.astype(jnp.float32) * jnp.float32(0.85)).astype(jnp.int32)
    devs = jnp.where(jnp.arange(15, dtype=jnp.int32) == jnp.int32(0), dev0, dev1)
    halves = devs >> jnp.int32(1)
    dxs = jnp.floor(xy_u[:, 0] * (devs + jnp.int32(1)).astype(jnp.float32)).astype(jnp.int32) - halves
    dys = jnp.floor(xy_u[:, 1] * (devs + jnp.int32(1)).astype(jnp.float32)).astype(jnp.int32) - halves
    oks = (dxs * dxs + dys * dys) <= (halves * halves)
    win = jnp.where(jnp.any(oks), jnp.argmax(oks).astype(jnp.int32), jnp.int32(14))
    d_x = dxs[win]
    d_y = dys[win]
    dev_fin = jnp.where(oks[0], dev0, dev1)
    d_z = (jnp.floor(throw_z_u * ((dev_fin >> 1) + 1).astype(jnp.float32)).astype(jnp.int32) >> 1) - (dev_fin >> 3)
    return d_x, d_y, d_z


def _cpp_throw_3d(
    state: EnvState,
    thrower_idx: jnp.ndarray,
    target_pos: jnp.ndarray,
    nf_he: jnp.ndarray,
    eff_th_acc: jnp.ndarray,
    k_scat: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Exact C++ validateThrow + calculateThrow (ProjectileFlyBState.cpp:901-966, TileEngine.cpp:6230-6310, Projectile.cpp:494-601)."""
    ter = state.terrain
    ug = state.unit_grid
    h, w = ter.shape
    tp_he = state.unit_pos[thrower_idx]
    ay, ax = tp_he[0], tp_he[1]
    by, bx = target_pos[0], target_pos[1]
    kn = state.unit_kneeling[thrower_idx]
    uh = jnp.where(state.unit_kneeling, jnp.int32(14), jnp.int32(22))

    door = ter == jnp.uint8(TILE_DOOR_CLOSED)
    wl = (ter == jnp.uint8(TILE_FULL_WALL)) | door
    wl_pad = jnp.pad(wl, ((1, 1), (0, 0)), constant_values=True)
    is_w_door = door & wl_pad[0:h, :] & wl_pad[2 : h + 2, :]

    dir_x = jnp.asarray((8, 14, 15, 15, 8, 1, 1, 1), dtype=jnp.int32)
    dir_y = jnp.asarray((1, 1, 8, 15, 15, 15, 8, 1), dtype=jnp.int32)
    ox_v = ax * jnp.int32(16) + dir_x[nf_he]
    oy_v = ay * jnp.int32(16) + dir_y[nf_he]
    oz_v = jnp.where(kn, jnp.int32(11), jnp.int32(19))
    tx_v = bx * jnp.int32(16) + jnp.int32(8)
    ty_v = by * jnp.int32(16) + jnp.int32(8)
    tz_v = jnp.int32(1)

    # ProjectileFlyBState::validThrowRange (strength=30, weight=3 -> 0.05 dz decrement per 8 voxels)
    def _rc(st):
        _, d_v, _, _, cont = st
        return cont & (d_v < jnp.float32(4000.0))

    def _rb(st):
        it, d_v, cz_v, dz_v, _ = st
        nd = d_v + jnp.float32(8.0)
        ncz = cz_v + jnp.where(dz_v < jnp.float32(-1.0), jnp.float32(-8.0), dz_v * jnp.float32(8.0))
        hit_g = (ncz < jnp.float32(0.0)) & (dz_v < jnp.float32(0.0))
        dz_c = jnp.maximum(dz_v, jnp.float32(-1.0))
        nd = jnp.where(hit_g & (jnp.abs(dz_c) > jnp.float32(1e-10)), nd - ncz / dz_c, nd)
        ndz = dz_v - jnp.float32(0.05)
        stop = hit_g | (ndz <= jnp.float32(-2.0)) | (it >= jnp.int32(500))
        return it + jnp.int32(1), nd, ncz, ndz, ~stop

    _, dist_v, _, _, _ = jax.lax.while_loop(
        _rc, _rb, (jnp.int32(0), jnp.float32(0.0), (oz_v - jnp.int32(2)).astype(jnp.float32) + jnp.float32(0.5), jnp.float32(1.0), jnp.bool_(True)),
    )
    max_d = (dist_v + jnp.float32(8.0)) / jnp.float32(16.0)
    d2_t = (bx - ax) ** 2 + (by - ay) ** 2
    ter_ok = ter[jnp.clip(by, 0, h - 1), jnp.clip(bx, 0, w - 1)] != jnp.uint8(TILE_FULL_WALL)
    in_rng = ter_ok & (d2_t <= jnp.int32(400)) & (jnp.sqrt(d2_t.astype(jnp.float32)) <= max_d)

    curv0 = jnp.float32(max(0.48, 1.73 / math.sqrt(math.sqrt(10.0)))) + jnp.where(kn, jnp.float32(0.1), jnp.float32(0.0))

    def _cc(st):
        curv, found, k_it = st
        return in_rng & (~found) & (curv < jnp.float32(5.0)) & (k_it < jnp.int32(9))

    def _cb(st):
        curv, _, k_it = st
        hit, ly, lx, oob = _cpp_trace_parabola_3d(
            ox_v, oy_v, oz_v, tx_v, ty_v, tz_v, curv, jnp.int32(0), jnp.int32(0), jnp.int32(0),
            ter, ug, uh, is_w_door, thrower_idx,
        )
        ok = hit & (~oob) & (ly == by) & (lx == bx)
        return jnp.where(ok, curv, curv + jnp.float32(0.5)), ok, k_it + jnp.int32(1)

    curv_fin, found_curv, _ = jax.lax.while_loop(_cc, _cb, (curv0, jnp.bool_(False), jnp.int32(0)))

    def _throw_try(try_i, cur_res):
        k_use = jax.lax.cond(try_i == 0, lambda _: k_scat, lambda _: jax.random.fold_in(k_scat, try_i), operand=None)
        k_roll, k_dy, k_dx = jax.random.split(k_use, 3)
        d_x, d_y, d_z = _cpp_apply_throw_accuracy(
            k_roll, k_dy, k_dx, ox_v, oy_v, oz_v, tx_v, ty_v, tz_v, eff_th_acc,
            use_dice_extract_order=True,
        )
        hit, ly, lx, oob = _cpp_trace_parabola_3d(
            ox_v, oy_v, oz_v, tx_v, ty_v, tz_v, curv_fin, d_x, d_y, d_z,
            ter, ug, uh, is_w_door, thrower_idx,
        )
        ok = hit & (~oob) & (ly >= 0) & (ly < h) & (lx >= 0) & (lx < w)
        return ok, jnp.array([jnp.clip(ly, 0, h - 1), jnp.clip(lx, 0, w - 1)], dtype=jnp.int32)

    def _tc(st):
        i, ok, _ = st
        return found_curv & (~ok) & (i < jnp.int32(16))

    def _tb(st):
        i, ok, lp = st
        nok, nlp = _throw_try(i, lp)
        return i + jnp.int32(1), nok, jnp.where(nok, nlp, lp)

    _, land_ok, land_pos = jax.lax.while_loop(_tc, _tb, (jnp.int32(0), jnp.bool_(False), target_pos))
    return found_curv & land_ok, jnp.where(land_ok, land_pos, target_pos)


def resolve_core_he_grenade(
    state: EnvState,
    params: EnvParams,
    thrower_idx: jnp.ndarray,
    target_pos: jnp.ndarray,
    act: jnp.ndarray | bool = True,
) -> tuple[EnvState, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """OpenXcom Core HE throw: TU cost, facing, throwing accuracy scatter + wall bounce, exact blast."""
    rng, k_scat = jax.random.split(state.rng, 2)
    t_team = state.unit_team[thrower_idx]
    tu_cost = get_grenade_tu_cost(state.unit_max_tu[thrower_idx], params)
    tp_he = state.unit_pos[thrower_idx]
    dy_he, dx_he = target_pos[0] - tp_he[0], target_pos[1] - tp_he[1]
    nf_he = jnp.where(
        (dy_he != 0) | (dx_he != 0),
        direction_from_delta(dy_he, dx_he),
        state.unit_facing[thrower_idx],
    )

    d_th = jnp.sqrt((dy_he * dy_he + dx_he * dx_he).astype(jnp.float32))
    bw = state.unit_body_wounds[thrower_idx] if state.unit_body_wounds is not None else None
    eff_th_acc = get_throwing_accuracy_exact(
        state.unit_throwing[thrower_idx],
        state.unit_hp[thrower_idx],
        state.unit_max_hp[thrower_idx],
        bw,
        d_th,
        enable_dropoff=True,
        exact_oxc_mod=True,
    )

    if params.core_cpp_rules:
        # BattlescapeGame.cpp:1998-1999 pushes UnitTurnBState before ProjectileFlyBState;
        # UnitTurnBState.cpp:111-120 charges 1 TU/45-deg step; ProjectileFlyBState.cpp:89,151-156,901-966;
        # TileEngine.cpp:6230-6310 (validateThrow), Projectile.cpp:494-601,639-766 (calculateThrow/applyAccuracy).
        old_facing = state.unit_facing[thrower_idx]
        cur_tu = state.unit_tu[thrower_idx]
        throw_tu = get_action_tu_cost(state.unit_max_tu[thrower_idx], jnp.int32(GRENADE_THROW_TU_PCT))
        prime_tu = jnp.maximum(jnp.int32(0), tu_cost - throw_tu) if params.enable_grenade_prime_tu else jnp.int32(0)
        throw_only_tu = throw_tu if params.enable_grenade_prime_tu else tu_cost
        not_stunned_out = state.unit_stun[thrower_idx].astype(jnp.int32) < state.unit_hp[thrower_idx].astype(jnp.int32)
        can_prime = not_stunned_out & (cur_tu >= prime_tu)
        tu_after_prime = jnp.where(can_prime, cur_tu - prime_tu, cur_tu)
        turned_facing, tu_after_turn = turn_towards_with_tu(old_facing, nf_he, tu_after_prime)
        facing_after = jnp.where(can_prime, turned_facing, old_facing)
        tu_pre_throw = jnp.where(can_prime, tu_after_turn, cur_tu)
        can_throw_tu = can_prime & (tu_pre_throw >= throw_only_tu)

        from jaxcom.mechanics.pallas_voxel_3d import pallas_cpp_throw_3d, pallas_voxel_enabled

        act_th = jnp.asarray(act, dtype=jnp.bool_) & can_throw_tu
        if pallas_voxel_enabled():
            from jaxcom.mechanics.batching import gwhen as _he_gwhen

            def _prep_dxyz(_):
                dir_x = jnp.asarray((8, 14, 15, 15, 8, 1, 1, 1), dtype=jnp.int32)
                dir_y = jnp.asarray((1, 1, 8, 15, 15, 15, 8, 1), dtype=jnp.int32)
                ox_v = tp_he[1] * jnp.int32(16) + dir_x[nf_he]
                oy_v = tp_he[0] * jnp.int32(16) + dir_y[nf_he]
                oz_v = jnp.where(state.unit_kneeling[thrower_idx], jnp.int32(11), jnp.int32(19))
                tx_v = target_pos[1] * jnp.int32(16) + jnp.int32(8)
                ty_v = target_pos[0] * jnp.int32(16) + jnp.int32(8)
                tz_v = jnp.int32(1)

                def _one_try(try_i):
                    k_use = jnp.where(try_i == jnp.int32(0), k_scat, jax.random.fold_in(k_scat, try_i))
                    k_roll, k_dy, k_dx = jax.random.split(k_use, 3)
                    dx_i, dy_i, dz_i = _cpp_apply_throw_accuracy(
                        k_roll, k_dy, k_dx, ox_v, oy_v, oz_v, tx_v, ty_v, tz_v, eff_th_acc,
                        use_dice_extract_order=True,
                    )
                    return jnp.stack([dx_i, dy_i, dz_i])

                return jax.vmap(_one_try)(jnp.arange(16, dtype=jnp.int32))

            dxyz_16 = _he_gwhen(act_th, _prep_dxyz, jnp.zeros((16, 3), dtype=jnp.int32))
            validate_ok, land_pos = pallas_cpp_throw_3d(state, thrower_idx, target_pos, nf_he, dxyz_16, act_th)
        else:
            validate_ok, land_pos = compact_gwhen(
                act_th,
                lambda _: _cpp_throw_3d(state, thrower_idx, target_pos, nf_he, eff_th_acc, k_scat),
                (jnp.bool_(False), target_pos),
            )
        can_throw = can_throw_tu & validate_ok
        tu_final = jnp.where(can_throw, jnp.maximum(jnp.int32(0), tu_pre_throw - throw_only_tu), tu_pre_throw)
        s_thrown = state.replace(
            rng=rng,
            unit_tu=set_at(state.unit_tu, thrower_idx, tu_final),
            unit_he_grenades=set_at(
                state.unit_he_grenades,
                thrower_idx,
                jnp.maximum(jnp.int32(0), state.unit_he_grenades[thrower_idx] - jnp.int32(1)),
            ),
            unit_facing=set_at(state.unit_facing, thrower_idx, facing_after),
            stats=state.stats.replace(he_grenades_thrown=add_at(state.stats.he_grenades_thrown, t_team, jnp.int32(1))),
        )
        if s_thrown.core_gren_fuse is not None:
            # Fuse-0 grenade lands and waits for endTurn (BattlescapeGame.cpp:585-641); nobody is hurt now.
            # All K slots full (never in Core presets): fall back to detonating at once.
            from jaxcom.mechanics.batching import gcond as _he_gcond
            z0 = jnp.int32(0)
            has_free = jnp.any(s_thrown.core_gren_fuse < 0)
            thrown_out = _he_gcond(
                jnp.asarray(act, dtype=jnp.bool_) & can_throw & (~has_free),
                lambda st: detonate_core_he_at(st, params, t_team, land_pos, act=act, thrower_idx=thrower_idx),
                lambda st: (_store_core_ground_grenade(st, t_team, land_pos, thrower_idx), z0, z0, z0, z0),
                s_thrown,
            )
        else:
            thrown_out = detonate_core_he_at(s_thrown, params, t_team, land_pos, act=act, thrower_idx=thrower_idx)
        s_aborted = state.replace(
            unit_tu=set_at(state.unit_tu, thrower_idx, tu_final),
            unit_facing=set_at(state.unit_facing, thrower_idx, facing_after),
        )
        z = jnp.int32(0)
        return jax.tree_util.tree_map(
            lambda a, b: jnp.where(can_throw, a, b),
            thrown_out,
            (s_aborted, z, z, z, z),
        )

    land_pos = scatter_throw_target(
        k_scat,
        state.terrain,
        tp_he,
        target_pos,
        eff_th_acc,
        jnp.bool_(True),
        block_walls=True,
    )

    s_thrown = state.replace(
        rng=rng,
        unit_tu=set_at(state.unit_tu, thrower_idx, jnp.maximum(jnp.int32(0), state.unit_tu[thrower_idx] - tu_cost)),
        unit_he_grenades=set_at(
            state.unit_he_grenades,
            thrower_idx,
            jnp.maximum(jnp.int32(0), state.unit_he_grenades[thrower_idx] - jnp.int32(1)),
        ),
        unit_facing=set_at(state.unit_facing, thrower_idx, nf_he),
        stats=state.stats.replace(he_grenades_thrown=add_at(state.stats.he_grenades_thrown, t_team, jnp.int32(1))),
    )
    return detonate_core_he_at(s_thrown, params, t_team, land_pos, act=act, thrower_idx=thrower_idx)  # V4 HOOK morale


def compute_core_he_expected_dmg_np(
    dy: int,
    dx: int,
    power: float = 50.0,
    blast_radius: float = CORE_HE_BLAST_RADIUS,
    under_armor: int = 2,
    side_armor: int = 8,
    dmg_mod: float = 1.0,
    wall_penalty: float = 0.0,
) -> float:
    """Pure-NumPy exact expectation oracle for ``detonate_core_he_at`` (open-field or wall-blocked)."""
    max_r = int(blast_radius)
    if abs(dy) > _EXPLODE_MAX_R or abs(dx) > _EXPLODE_MAX_R:
        return 0.0
    # Verbatim 2D TileEngine::explode open-field first-visit step l at (dy, dx)
    t_dy = _EXPLODE_TABS_NP["dy"]
    t_dx = _EXPLODE_TABS_NP["dx"]
    t_l = _EXPLODE_TABS_NP["step_l"]
    hits = (t_dy == dy) & (t_dx == dx) & (t_l <= max_r)
    if not np.any(hits):
        return 0.0
    first_flat = int(np.argmax(hits.reshape(-1)))
    first_l = int(t_l.reshape(-1)[first_flat])
    eff_p = max(0.0, max(0.0, power - CORE_HE_DECAY_PER_TILE * first_l) - wall_penalty)
    if eff_p <= 0.0:
        return 0.0
    p_int = int(eff_p)
    lo = (p_int * 50) // 100
    hi = (p_int * 150) // 100
    armor = under_armor if (abs(dy) < 2 and abs(dx) < 2) else side_armor
    rolls = np.arange(lo, hi + 1, dtype=np.int32)
    mod_rolls = np.floor(rolls.astype(np.float64) * dmg_mod).astype(np.int32)
    net = np.maximum(0, mod_rolls - armor)
    return float(np.mean(net))
