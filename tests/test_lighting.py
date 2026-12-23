"""Tests for JaxCom-Core v4 Lighting: Day/Dusk/Night presets, Personal Light & Electro-Flares."""

from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

from jaxcom.core_config import make_core_env_params, CORE_PRESETS
from jaxcom.state import TILE_OPEN, TILE_FULL_WALL
DIR_E = 2
from jaxcom.mechanics.core_tables import (
    precompute_core_los_bits,
    unit_fov_bits,
    unpack_bits_hw,
)
from jaxcom.mechanics.core_lighting import (
    CORE_SHADE_DAY,
    CORE_SHADE_DUSK,
    CORE_SHADE_NIGHT,
    CORE_SIGHT_RANGE_BY_SHADE,
    CORE_DAY_VISION_DIST,
    CORE_DUSK_VISION_DIST,
    CORE_NIGHT_VISION_DIST,
    compute_core_effective_shade,
    compute_core_light_bitsets,
    sight_range_sq_for_shade,
    oracle_core_effective_shade_np,
    oracle_sight_range_for_shade_np,
)
from jaxcom.mechanics.reaction import check_reaction_fire
from jaxcom.bots.core_brutal_ai import core_brutal_ai_action


def test_oracle_effective_shade_and_sight_range_table():
    """Verify JAX 3-layer effective shade & 16-entry sight-range LUT match pure-NumPy oracle bit-for-bit."""
    h, w = 24, 24
    rng = np.random.default_rng(1234)
    light_map_np = np.zeros((h, w), dtype=np.int16)
    # Place a lamp at (10, 10) with radial falloff max(0, 15 - round(dist))
    ys = np.arange(h)[:, None]
    xs = np.arange(w)[None, :]
    d_lamp = np.round(np.sqrt((ys - 10) ** 2 + (xs - 10) ** 2)).astype(np.int32)
    light_map_np = np.maximum(light_map_np, np.maximum(0, 15 - d_lamp).astype(np.int16))

    unit_pos_np = np.array([[4, 4], [18, 18], [5, 19], [20, 5]], dtype=np.int32)
    unit_team_np = np.array([0, 0, 1, 1], dtype=np.int32)
    unit_alive_np = np.array([True, False, True, True], dtype=bool)
    unit_uncon_np = np.array([False, False, True, False], dtype=bool)

    _, base_params = make_core_env_params("core_v4_night", height=h, width=w, units_per_team=2)
    for ws in (CORE_SHADE_DAY, CORE_SHADE_DUSK, CORE_SHADE_NIGHT, 15):
        for pl_on in (False, True):
            for asym in (False, True):
                p = base_params.replace(
                    world_shade=ws,
                    enable_personal_light=pl_on,
                    asymmetric_mode=asym,
                )
                got = np.asarray(
                    compute_core_effective_shade(
                        jnp.asarray(light_map_np),
                        jnp.asarray(unit_pos_np),
                        jnp.asarray(unit_team_np),
                        jnp.asarray(unit_alive_np),
                        p,
                        unit_unconscious=jnp.asarray(unit_uncon_np),
                    )
                )
                exp = oracle_core_effective_shade_np(
                    light_map_np, unit_pos_np, unit_team_np, unit_alive_np,
                    world_shade=ws, enable_personal_light=pl_on, asymmetric_mode=asym,
                    unit_unconscious=unit_uncon_np,
                )
                np.testing.assert_array_equal(got, exp)

    # Verify all 16 shade levels 0..15
    shades = np.arange(16, dtype=np.int32)
    got_r2 = np.asarray(sight_range_sq_for_shade(jnp.asarray(shades)))
    exp_r2 = oracle_sight_range_for_shade_np(shades) ** 2
    np.testing.assert_array_equal(got_r2, exp_r2)
    assert CORE_SIGHT_RANGE_BY_SHADE[0] == CORE_DAY_VISION_DIST == 20
    assert CORE_SIGHT_RANGE_BY_SHADE[7] == CORE_DUSK_VISION_DIST == 20
    assert CORE_SIGHT_RANGE_BY_SHADE[12] == CORE_NIGHT_VISION_DIST == 9


def test_per_light_level_fow_ranges_day_dusk_night():
    """Verify exact 20 / 14 / 9 tile visibility ranges for Day, Dusk, and Night bitsets."""
    h, w = 30, 30
    terrain = jnp.full((h, w), TILE_OPEN, dtype=jnp.int8)
    los_bits = precompute_core_los_bits(terrain)
    uy, ux = 15, 2
    u_flat = jnp.int32(uy * w + ux)
    facing = jnp.int32(DIR_E)
    alive = jnp.bool_(True)

    # 1. Day (eff_shade = 0 everywhere): visible up to d=20, not d=21
    bright_day, dusk_day = compute_core_light_bitsets(jnp.zeros((h, w), dtype=jnp.int32))
    vis_day = np.asarray(unpack_bits_hw(
        unit_fov_bits(los_bits, u_flat, facing, alive, h, w,
                      core_lit_bits=bright_day, is_night=True, core_dusk_bits=dusk_day),
        h, w,
    ))
    assert vis_day[uy, ux + 9]
    assert vis_day[uy, ux + 14]
    assert vis_day[uy, ux + 20]
    assert not vis_day[uy, ux + 21]

    # 2. Dusk (eff_shade = 7 everywhere except a bright flare tile at ux + 18 with eff_shade = 0)
    sh_dusk = jnp.full((h, w), 7, dtype=jnp.int32).at[uy, ux + 18].set(0)
    bright_dusk, dusk_dusk = compute_core_light_bitsets(sh_dusk)
    vis_dusk = np.asarray(unpack_bits_hw(
        unit_fov_bits(los_bits, u_flat, facing, alive, h, w,
                      core_lit_bits=bright_dusk, is_night=True, core_dusk_bits=dusk_dusk),
        h, w,
    ))
    assert vis_dusk[uy, ux + 9]
    assert vis_dusk[uy, ux + 14]
    assert vis_dusk[uy, ux + 18]       # OpenXcom 2-tier (TileEngine.cpp:1743): shade 0..9 visible up to 20 tiles
    assert vis_dusk[uy, ux + 20]
    assert not vis_dusk[uy, ux + 21]   # beyond 20-tile max view distance

    # 3. Night (eff_shade = 12 everywhere except dusk penumbra at ux + 14 and bright at ux + 19)
    sh_night = jnp.full((h, w), 12, dtype=jnp.int32).at[uy, ux + 14].set(8).at[uy, ux + 19].set(2)
    bright_n, dusk_n = compute_core_light_bitsets(sh_night)
    vis_n = np.asarray(unpack_bits_hw(
        unit_fov_bits(los_bits, u_flat, facing, alive, h, w,
                      core_lit_bits=bright_n, is_night=True, core_dusk_bits=dusk_n),
        h, w,
    ))
    assert vis_n[uy, ux + 9]
    assert not vis_n[uy, ux + 10]      # beyond 9-tile dark vision
    assert vis_n[uy, ux + 14]          # dusk penumbra visible at d=14
    assert not vis_n[uy, ux + 15]      # dark beyond 9
    assert vis_n[uy, ux + 19]          # bright lit visible at d=19

    # 4. Alien darkvision ignores darkness (sees dark tile at ux + 18)
    vis_dv = np.asarray(unpack_bits_hw(
        unit_fov_bits(los_bits, u_flat, facing, alive, h, w,
                      core_lit_bits=bright_n, is_night=True, core_dusk_bits=dusk_n,
                      has_darkvision=jnp.bool_(True)),
        h, w,
    ))
    assert vis_dv[uy, ux + 18]
    assert vis_dv[uy, ux + 20]


def test_personal_light_and_flare_throw_mechanics():
    """Verify personal light reveals units at >9 tiles, and electro-flares illuminate dark areas."""
    h, w, n = 30, 30, 2
    env, params = make_core_env_params(
        "core_v4_night", height=h, width=w, units_per_team=n,
        enable_personal_light=False, enable_throw_scatter=False,
    )
    key = jax.random.PRNGKey(7)
    _, state = env.reset(key, params)

    # Clear map & light_map to pure night (eff_shade = 12 everywhere)
    open_terrain = jnp.full((h, w), TILE_OPEN, dtype=jnp.int8)
    los_bits = precompute_core_los_bits(open_terrain)
    zero_light = jnp.zeros((h, w), dtype=jnp.int16)

    # Put Team 0 unit 0 at (12, 2) facing East; Team 1 unit 2 at (12, 14) (distance = 12 > 9)
    pos = state.unit_pos.at[0].set(jnp.array([12, 2], dtype=jnp.int32))
    pos = pos.at[1].set(jnp.array([2, 2], dtype=jnp.int32))
    pos = pos.at[2].set(jnp.array([12, 14], dtype=jnp.int32))
    pos = pos.at[3].set(jnp.array([22, 22], dtype=jnp.int32))
    facing = state.unit_facing.at[0].set(jnp.int32(DIR_E))
    ugrid = jnp.full((h, w), -1, dtype=jnp.int8)
    for i in range(4):
        ugrid = ugrid.at[pos[i, 0], pos[i, 1]].set(jnp.int8(i))

    # Rebuild state in pure darkness with personal_light=False
    eff0 = compute_core_effective_shade(zero_light, pos, state.unit_team, state.unit_alive, params)
    b0, d0 = compute_core_light_bitsets(eff0)
    u_flats = pos[:, 0] * w + pos[:, 1]
    uvis0 = unit_fov_bits(los_bits, u_flats, facing, state.unit_alive, h, w,
                          core_lit_bits=b0, is_night=True, core_dusk_bits=d0)
    st_dark = state.replace(
        terrain=open_terrain, light_map=zero_light, unit_pos=pos, unit_facing=facing,
        unit_grid=ugrid, core_los_bits=los_bits, core_lit_bits=b0, core_dusk_bits=d0,
        core_unit_vis_bits=uvis0, unit_visible=unpack_bits_hw(uvis0, h, w),
    )

    # Without personal light or flare, enemy at (12, 14) (dist=12) is NOT visible to unit 0!
    assert not bool(st_dark.unit_visible[0, 12, 14])

    # With personal light ON, enemy at (12, 14) emits personal light (eff_shade=0) -> VISIBLE at dist=12!
    params_pl = params.replace(enable_personal_light=True)
    eff_pl = compute_core_effective_shade(zero_light, pos, state.unit_team, state.unit_alive, params_pl)
    b_pl, d_pl = compute_core_light_bitsets(eff_pl)
    uvis_pl = unpack_bits_hw(
        unit_fov_bits(los_bits, u_flats, facing, state.unit_alive, h, w,
                      core_lit_bits=b_pl, is_night=True, core_dusk_bits=d_pl),
        h, w,
    )
    assert bool(uvis_pl[0, 12, 14])

    # Action mask: flare slot 12 + 4*n is LEGAL in Night when unit_flares > 0
    flare_slot = 12 + 4 * n
    mask_n = np.asarray(env.get_action_mask(st_dark, params))
    assert bool(mask_n[flare_slot])

    # Action mask: flare slot is ILLEGAL in Day (world_shade=0)
    params_day = params.replace(world_shade=0)
    mask_day = np.asarray(env.get_action_mask(st_dark, params_day))
    assert not bool(mask_day[flare_slot])

    # Throw flare forward (5 tiles East -> lands at (12, 7), illuminates (12, 14) at dist=7 -> light=8, eff_shade=7 -> dusk!)
    flares_before = int(st_dark.unit_flares[0])
    tu_before = int(st_dark.unit_tu[0])
    obs_after, st_after, _, _, _ = env.step(jax.random.PRNGKey(99), st_dark, jnp.int32(flare_slot), params)

    assert int(st_after.unit_flares[0]) == flares_before - 1
    assert int(st_after.unit_tu[0]) < tu_before
    assert int(st_after.stats.flares_thrown[0]) == 1
    assert int(st_after.light_map[12, 7]) == 15
    assert int(st_after.light_map[12, 14]) == 8  # 15 - 7 = 8 -> eff_shade = 7 (dusk, range 14!)
    # Enemy at (12, 14) is now in dusk penumbra (dist=12 <= 14) -> NOW VISIBLE!
    assert bool(st_after.unit_visible[0, 12, 14])
    assert bool(st_after.visible[0, 12, 14])
    # Obs channel 12 (tile_lit) reflects the bright core around the flare at (12, 7)
    assert float(obs_after["spatial"][12, 7, 12]) == 1.0


def test_reaction_fire_respects_darkness():
    """Retaliation RF must not fire at an unseen attacker beyond dark vision range."""
    h, w, n = 30, 30, 2
    env, params = make_core_env_params(
        "core_v4_night", height=h, width=w, units_per_team=n, enable_personal_light=False,
    )
    _, state = env.reset(jax.random.PRNGKey(3), params)
    open_terrain = jnp.full((h, w), TILE_OPEN, dtype=jnp.int8)
    los_bits = precompute_core_los_bits(open_terrain)
    zero_light = jnp.zeros((h, w), dtype=jnp.int16)

    # Attacker (unit 0, team 0) at (12, 2); Victim (unit 2, team 1) at (12, 15) (dist=13 > 9)
    pos = state.unit_pos.at[0].set(jnp.array([12, 2], dtype=jnp.int32))
    pos = pos.at[2].set(jnp.array([12, 15], dtype=jnp.int32))
    eff0 = compute_core_effective_shade(zero_light, pos, state.unit_team, state.unit_alive, params)
    b0, d0 = compute_core_light_bitsets(eff0)
    u_flats = pos[:, 0] * w + pos[:, 1]
    uvis0 = unit_fov_bits(los_bits, u_flats, state.unit_facing, state.unit_alive, h, w,
                          core_lit_bits=b0, is_night=True, core_dusk_bits=d0)
    st = state.replace(
        terrain=open_terrain, light_map=zero_light, unit_pos=pos,
        core_los_bits=los_bits, core_lit_bits=b0, core_dusk_bits=d0,
        core_unit_vis_bits=uvis0,
        unit_got_hit=state.unit_got_hit.at[2].set(jnp.bool_(True)),
        unit_reactions=state.unit_reactions.at[2].set(jnp.int32(100)),
        unit_tu=state.unit_tu.at[0].set(jnp.int32(10)).at[2].set(jnp.int32(60)),
    )
    st_rf, _, _ = check_reaction_fire(st, params, jnp.int32(0), geom=env.geom, act=jnp.bool_(True))
    # Victim at dist=13 in pure darkness cannot see attacker -> 0 reaction shots fired!
    assert int(st_rf.stats.reaction_shots[1]) == 0


def test_v4_presets_cpu_smoke_and_legacy_untouched():
    """CPU smoke test for core_v4_day/dusk/night with Brutal AI + verify legacy presets stay untouched."""
    # 1. Legacy presets must have core_lighting_v4=False and core_dusk_bits=None (0 extra leaves)
    for leg in ("core_medium", "core_hard", "core_night"):
        env_l, p_l = make_core_env_params(leg, height=30, width=30, units_per_team=4)
        assert not p_l.core_lighting_v4
        assert not p_l.core_enable_flares
        _, st_l = env_l.reset(jax.random.PRNGKey(0), p_l)
        assert st_l.core_dusk_bits is None

    # 2. V4 presets exist and run cleanly under jit(vmap) with Core Brutal AI
    for preset, exp_shade in (
        ("core_v4_day", CORE_SHADE_DAY),
        ("core_v4_dusk", CORE_SHADE_DUSK),
        ("core_v4_night", CORE_SHADE_NIGHT),
    ):
        assert preset in CORE_PRESETS
        env, params = make_core_env_params(preset, height=30, width=30, units_per_team=4)
        assert params.core_lighting_v4
        assert int(params.world_shade) == exp_shade
        assert params.enable_personal_light

        b_size = 4
        keys = jax.random.split(jax.random.PRNGKey(42), b_size)
        reset_fn = jax.jit(jax.vmap(lambda k: env.reset(k, params)))
        step_fn = jax.jit(jax.vmap(lambda k, s, a: env.step(k, s, a, params)))
        ai_fn = jax.jit(jax.vmap(lambda k, s: core_brutal_ai_action(env, k, s, params)))

        obs, state = reset_fn(keys)
        assert state.core_dusk_bits is not None
        assert np.all(np.isfinite(np.asarray(obs["spatial"])))

        rng = jax.random.PRNGKey(100)
        for _ in range(30):
            rng, k_ai, k_st = jax.random.split(rng, 3)
            acts = ai_fn(jax.random.split(k_ai, b_size), state)
            obs, state, rew, done, _ = step_fn(jax.random.split(k_st, b_size), state, acts)
            assert np.all(np.isfinite(np.asarray(obs["spatial"])))
            assert np.all(np.isfinite(np.asarray(rew)))
            assert np.all(np.asarray(state.unit_tu) >= 0)

        # Day must never throw flares
        if preset == "core_v4_day":
            assert int(np.sum(np.asarray(state.stats.flares_thrown))) == 0
