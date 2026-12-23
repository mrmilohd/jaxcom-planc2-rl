"""Tests for Core v4 exact OpenXcom reaction fire (`jaxcom/mechanics/core_rf.py`)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxcom.core_config import (
    CORE_CLASS_RIFLE,
    CORE_PRESETS,
    make_core_env_params,
    make_core_params,
)
from jaxcom.mechanics.core_rf import (
    CORE_EXACT_RF_MAX_ITERS,
    check_core_reaction_fire_exact,
    core_reaction_score,
    core_reaction_score_np,
    pick_core_reactor_exact,
    pick_core_reactor_exact_np,
    refresh_core_rf_unit_visible,
    simulate_core_rf_picks_np,
)
from jaxcom.mechanics.core_tables import (
    precompute_core_lit_bits,
    precompute_core_los_bits,
    precompute_core_tile_tables,
    team_vis_bits_from_units,
    test_bit as _test_bit,
    unit_fov_bits,
    unpack_bits_hw,
)
from jaxcom.mechanics.combat import get_action_tu_cost
from jaxcom.mechanics.reaction import check_reaction_fire
from jaxcom.rules import load_openxcom_rules
from jaxcom.state import EnvParams


def _make_open_core_state(
    *,
    h: int = 20,
    w: int = 20,
    u: int = 4,
    core_exact_rf: bool = True,
    seed: int = 0,
):
    """Build a clean open-arena Core state with precomputed tables for deterministic RF tests."""
    env, params = make_core_env_params(
        "core_easy",
        height=h,
        width=w,
        units_per_team=u,
        squad_team0=(CORE_CLASS_RIFLE,) * u,
        squad_team1=(CORE_CLASS_RIFLE,) * u,
        map_gen="buildings",
        core_exact_rf=core_exact_rf,
    )
    key = jax.random.PRNGKey(seed)
    _, state = env.reset(key, params)

    # Clear map to all open tiles and rebuild Core tables cleanly.
    terrain = jnp.zeros((h, w), dtype=jnp.uint8)
    light_map = jnp.zeros((h, w), dtype=jnp.uint8)
    los_bits = precompute_core_los_bits(terrain)
    lit_bits = precompute_core_lit_bits(light_map, is_night=False)
    tile_info, walk_adj, static_score = precompute_core_tile_tables(
        terrain, light_map, is_night=False, los_bits=los_bits
    )

    n = 2 * u
    # Team 0 at y=10, x=2..2+u-1 facing East (2)
    # Team 1 at y=10, x=8..8+u-1 facing West (6)
    pos = np.zeros((n, 2), dtype=np.int32)
    facing = np.zeros((n,), dtype=np.int32)
    for i in range(u):
        pos[i] = [10, 2 + i]
        facing[i] = 2
        pos[u + i] = [10, 9 + i]
        facing[u + i] = 6

    unit_pos = jnp.asarray(pos, dtype=jnp.int32)
    unit_facing = jnp.asarray(facing, dtype=jnp.int32)
    unit_grid = jnp.full((h, w), -1, dtype=jnp.int8)
    for i in range(n):
        unit_grid = unit_grid.at[pos[i, 0], pos[i, 1]].set(jnp.int8(i))

    u_flats = unit_pos[:, 0] * w + unit_pos[:, 1]
    uvis_bits = unit_fov_bits(
        los_bits, u_flats, unit_facing, state.unit_alive, h, w, core_lit_bits=lit_bits, is_night=False
    )
    tvis_bits = team_vis_bits_from_units(uvis_bits, state.unit_team, state.unit_alive)
    uvis = unpack_bits_hw(uvis_bits, h, w)
    vis = unpack_bits_hw(tvis_bits, h, w)

    state = state.replace(
        terrain=terrain,
        light_map=light_map,
        unit_pos=unit_pos,
        unit_facing=unit_facing,
        unit_grid=unit_grid,
        unit_hp=jnp.full((n,), 500, dtype=jnp.int32),
        unit_max_hp=jnp.full((n,), 500, dtype=jnp.int32),
        unit_tu=jnp.full((n,), 80, dtype=jnp.int32),
        unit_max_tu=jnp.full((n,), 80, dtype=jnp.int32),
        unit_reactions=jnp.full((n,), 60, dtype=jnp.int32),
        unit_ammo=jnp.full((n,), 12, dtype=jnp.int32),
        unit_got_hit=jnp.zeros((n,), dtype=jnp.bool_),
        unit_panicked=jnp.zeros((n,), dtype=jnp.bool_),
        unit_unconscious=jnp.zeros((n,), dtype=jnp.bool_),
        unit_spotted_ever=jnp.ones((2, n), dtype=jnp.bool_),
        core_los_bits=los_bits,
        core_tile_info=tile_info,
        core_walk_adj=walk_adj,
        core_static_score=static_score,
        core_lit_bits=lit_bits,
        core_unit_vis_bits=uvis_bits,
        core_vis_bits=tvis_bits,
        core_explored_bits=tvis_bits,
        unit_visible=uvis,
        visible=vis,
        explored=vis,
    )
    return env, params, state


def test_default_off_and_preset_registration():
    """Legacy/v3 presets keep core_exact_rf=False; core_v4_* presets enable it (0888aed)."""
    assert EnvParams(rules=load_openxcom_rules()).core_exact_rf is False
    for name in (
        "core_easy",
        "core_medium",
        "core_hard",
        "core_night",
        "core_exact",
        "core_large",
    ):
        p = make_core_params(preset=name)
        assert p.core_exact_rf is False, f"{name} must keep core_exact_rf=False"

    assert "core_v4_rf" in CORE_PRESETS
    for name in ("core_v4_rf", "core_v4_craft_ufo", "core_v4_fair"):
        p_v4 = make_core_params(preset=name)
        assert p_v4.core_mode is True
        assert p_v4.core_exact_rf is True, f"{name} must enable core_exact_rf=True"
    p_rf = make_core_params(preset="core_v4_rf")
    assert p_rf.enable_reaction_fire is True
    assert p_rf.enable_exact_rf_triggers is True


def test_reaction_score_formula_exact():
    """core_reaction_score matches OpenXcom (reactions * tu) / max(1, max_tu) bit-exact."""
    cases = [
        (50, 60, 60),
        (45, 30, 60),
        (80, 0, 70),
        (55, 25, 0),
        (99, 77, 81),
    ]
    for r, tu, mtu in cases:
        got = np.float32(core_reaction_score(jnp.int32(r), jnp.int32(tu), jnp.int32(mtu)))
        exp = core_reaction_score_np(r, tu, mtu)
        assert got == exp


def test_score_tie_and_tu_strict_gt_boundaries():
    """Verify actor_score <= reactor_score tie fires, and unit_tu > snap_tu is strict."""
    _, params, state = _make_open_core_state(u=4, core_exact_rf=True)
    actor = jnp.int32(3)  # Team 0 unit at (10, 5)
    # Rifle snap TU pct = 25 -> for max_tu=80, snap_tu = 20.
    snap_tu = int(get_action_tu_cost(jnp.int32(80), params.rules.weapon_tu_snap[CORE_CLASS_RIFLE]))
    assert snap_tu == 20

    # Keep only enemy unit 4 alive on team 1
    alive = jnp.array([True, True, True, True, True, False, False, False])
    # Exact tie in reaction score: actor=(60, 40, 80)=30.0, enemy 4=(60, 40, 80)=30.0
    tu_tie = state.unit_tu.at[3].set(40).at[4].set(40)
    st_tie = state.replace(unit_alive=alive, unit_tu=tu_tie)
    bi, sh = pick_core_reactor_exact(st_tie, params, actor, jnp.bool_(True))
    assert bool(sh) is True and int(bi) == 4

    # Actor strictly higher score: actor=(60, 41, 80)=30.75 > enemy 4=(60, 40, 80)=30.0
    st_hi = st_tie.replace(unit_tu=tu_tie.at[3].set(41))
    _, sh_hi = pick_core_reactor_exact(st_hi, params, actor, jnp.bool_(True))
    assert bool(sh_hi) is False

    # Xilmi OXCE TU boundary (BattlescapeGame.cpp:107 haveTU): tu == snap_tu - 1 must NOT fire
    st_lt = st_tie.replace(
        unit_tu=state.unit_tu.at[3].set(0).at[4].set(snap_tu - 1),
        unit_reactions=state.unit_reactions.at[4].set(99),
    )
    _, sh_lt = pick_core_reactor_exact(st_lt, params, actor, jnp.bool_(True))
    assert bool(sh_lt) is False

    # Enemy 4 has tu == snap_tu (20) -> MUST fire!
    st_eq = st_lt.replace(unit_tu=st_lt.unit_tu.at[4].set(snap_tu))
    bi_eq, sh_eq = pick_core_reactor_exact(st_eq, params, actor, jnp.bool_(True))
    assert bool(sh_eq) is True and int(bi_eq) == 4


def test_uncapped_rf_exceeds_legacy_2shot_and_3shot_caps():
    """Core v4 exact RF removes the 2/3-shot cap and matches the NumPy oracle."""
    _, params_legacy, st_legacy = _make_open_core_state(u=4, core_exact_rf=False)
    _, params_exact, st_exact = _make_open_core_state(u=4, core_exact_rf=True)

    # Actor (unit 3 at (10,5)) has 0 TU left -> actor_score = 0.
    # All 4 enemies (4,5,6,7) face West, see actor, have 81 TU (snap_tu=20 -> up to 4 shots each!).
    # Make actor very tanky so it survives all shots and we can verify exact shot count + TU + ammo.
    def _prep(st):
        return st.replace(
            unit_hp=jnp.full((8,), 5000, dtype=jnp.int32),
            unit_max_hp=jnp.full((8,), 5000, dtype=jnp.int32),
            unit_tu=jnp.array([80, 80, 80, 0, 81, 61, 41, 21], dtype=jnp.int32),
            unit_max_tu=jnp.full((8,), 80, dtype=jnp.int32),
            unit_reactions=jnp.array([50, 50, 50, 50, 80, 70, 60, 50], dtype=jnp.int32),
            unit_ammo=jnp.full((8,), 12, dtype=jnp.int32),
        )

    st_l = _prep(st_legacy)
    st_e = _prep(st_exact)
    actor = jnp.int32(3)

    # Legacy Core is capped at 2 shots
    out_l, _, _ = check_reaction_fire(st_l, params_legacy, actor, act=jnp.bool_(True))
    assert int(out_l.stats.reaction_shots[1]) == 2

    # Exact Core v4 RF fires ALL eligible shots:
    # unit 4: 81->61->41->21->1 (4 shots)
    # unit 5: 61->41->21->1 (3 shots)
    # unit 6: 41->21->1 (2 shots)
    # unit 7: 21->1 (1 shot)
    # Total = 10 shots (far above both 2-shot and 3-shot caps!)
    out_e, _, _ = check_reaction_fire(st_e, params_exact, actor, act=jnp.bool_(True))

    a_flat = int(st_e.unit_pos[3, 0]) * 20 + int(st_e.unit_pos[3, 1])
    sees = np.array([bool(_test_bit(st_e.core_unit_vis_bits[i], a_flat)) for i in range(8)])
    fired_np, exp_tu, exp_ammo = simulate_core_rf_picks_np(
        actor_idx=3,
        unit_alive=np.asarray(st_e.unit_alive),
        unit_unconscious=np.asarray(st_e.unit_unconscious),
        unit_team=np.asarray(st_e.unit_team),
        unit_pos=np.asarray(st_e.unit_pos),
        unit_reactions=np.asarray(st_e.unit_reactions),
        unit_tu=np.asarray(st_e.unit_tu),
        unit_max_tu=np.asarray(st_e.unit_max_tu),
        unit_weapon_id=np.asarray(st_e.unit_weapon_id),
        unit_ammo=np.asarray(st_e.unit_ammo),
        unit_got_hit=np.asarray(st_e.unit_got_hit),
        weapon_tu_snap=np.asarray(params_exact.rules.weapon_tu_snap),
        weapon_max_range=np.asarray(params_exact.rules.weapon_max_range),
        sees_actor=sees,
        retal_los=sees,
        enable_reload=True,
    )
    assert len(fired_np) == 10
    assert int(out_e.stats.reaction_shots[1]) == 10
    np.testing.assert_array_equal(np.asarray(out_e.unit_tu), exp_tu)
    np.testing.assert_array_equal(np.asarray(out_e.unit_ammo), exp_ammo)


def test_single_reactor_fires_4_shots_exceeding_3shot_cap():
    """A single reactor with 81 TU (snap_tu=20) fires 4 times, exceeding any 3-shot cap."""
    _, params, state = _make_open_core_state(u=4, core_exact_rf=True)
    alive = jnp.array([True, False, False, True, True, False, False, False])
    st = state.replace(
        unit_alive=alive,
        unit_hp=jnp.full((8,), 5000, dtype=jnp.int32),
        unit_max_hp=jnp.full((8,), 5000, dtype=jnp.int32),
        unit_tu=state.unit_tu.at[3].set(0).at[4].set(81),
        unit_reactions=state.unit_reactions.at[4].set(80),
    )
    out, _, _ = check_reaction_fire(st, params, jnp.int32(3), act=jnp.bool_(True))
    assert int(out.stats.reaction_shots[1]) == 4
    assert int(out.unit_tu[4]) == 1
    assert int(out.unit_ammo[4]) == 8


def test_unconscious_blocked_and_panicked_allowed():
    """Unconscious reactors/actors cannot RF; panicked reactors CAN RF (OpenXcom TileEngine.cpp:898)."""
    _, params, state = _make_open_core_state(u=4, core_exact_rf=True)
    alive = jnp.array([False, False, False, True, True, False, False, False])
    st = state.replace(
        unit_alive=alive,
        unit_tu=state.unit_tu.at[3].set(10).at[4].set(80),
        unit_reactions=state.unit_reactions.at[3].set(40).at[4].set(80),
    )

    # Unconscious reactor -> blocked
    st_unc_r = st.replace(unit_unconscious=st.unit_unconscious.at[4].set(True))
    _, sh = pick_core_reactor_exact(st_unc_r, params, jnp.int32(3), jnp.bool_(True))
    assert bool(sh) is False

    # Unconscious actor -> blocked
    st_unc_a = st.replace(unit_unconscious=st.unit_unconscious.at[3].set(True))
    _, sh = pick_core_reactor_exact(st_unc_a, params, jnp.int32(3), jnp.bool_(True))
    assert bool(sh) is False

    # Panicked reactor -> ALLOWED!
    st_pan = st.replace(unit_panicked=st.unit_panicked.at[4].set(True))
    bi, sh = pick_core_reactor_exact(st_pan, params, jnp.int32(3), jnp.bool_(True))
    assert bool(sh) is True and int(bi) == 4


def test_ammo_range_wall_and_retaliation_eligibility():
    """Verify ammo=0, out-of-range, wall-blocked LOS, and facing-away retaliation rules."""
    _, params, state = _make_open_core_state(u=4, core_exact_rf=True)
    alive = jnp.array([False, False, False, True, True, False, False, False])
    st = state.replace(
        unit_alive=alive,
        unit_tu=state.unit_tu.at[3].set(0).at[4].set(80),
        unit_reactions=state.unit_reactions.at[4].set(80),
    )

    # Empty ammo -> blocked
    _, sh = pick_core_reactor_exact(
        st.replace(unit_ammo=st.unit_ammo.at[4].set(0)), params, jnp.int32(3), jnp.bool_(True)
    )
    assert bool(sh) is False

    # Out of range (Rifle max_range = 16): put actor at (10, 0) and enemy 4 at (10, 19) -> d=19 > 16
    st_far = st.replace(unit_pos=st.unit_pos.at[3].set(jnp.array([10, 0])).at[4].set(jnp.array([10, 19])))
    _, sh = pick_core_reactor_exact(st_far, params, jnp.int32(3), jnp.bool_(True))
    assert bool(sh) is False

    # Facing away (East = 2) with unit_got_hit=False -> blocked
    u_flats = st.unit_pos[:, 0] * 20 + st.unit_pos[:, 1]
    facing_away = st.unit_facing.at[4].set(2)
    uvis_bits_away = unit_fov_bits(
        st.core_los_bits, u_flats, facing_away, st.unit_alive, 20, 20, core_lit_bits=st.core_lit_bits, is_night=False
    )
    st_away = st.replace(unit_facing=facing_away, core_unit_vis_bits=uvis_bits_away)
    _, sh = pick_core_reactor_exact(st_away, params, jnp.int32(3), jnp.bool_(True))
    assert bool(sh) is False

    # Facing away with unit_got_hit=True -> retaliation spin ALLOWED!
    st_retal = st_away.replace(unit_got_hit=st_away.unit_got_hit.at[4].set(True))
    bi, sh = pick_core_reactor_exact(st_retal, params, jnp.int32(3), jnp.bool_(True))
    assert bool(sh) is True and int(bi) == 4


def test_env_step_rf_triggers_and_spot_stop():
    """Verify exact RF triggers in env.step(): move/shoot/kneel/throw trigger; turn/reload/spot-stop do NOT."""
    env, params, state = _make_open_core_state(u=4, core_exact_rf=True)
    # Only unit 3 (slot 3, at (10, 5)) and enemy 4 (at (10, 9)) active.
    # Actually make unit 0 at (10, 5) so slot 0 = unit 0 for clean action indexing!
    n = 8
    pos = state.unit_pos.at[0].set(jnp.array([10, 5])).at[4].set(jnp.array([10, 9]))
    alive = jnp.array([True, False, False, False, True, False, False, False])
    grid = jnp.full((20, 20), -1, dtype=jnp.int8).at[10, 5].set(0).at[10, 9].set(4)
    u_flats = pos[:, 0] * 20 + pos[:, 1]
    uvis_bits = unit_fov_bits(
        state.core_los_bits, u_flats, state.unit_facing, alive, 20, 20, core_lit_bits=state.core_lit_bits, is_night=False
    )
    tvis_bits = team_vis_bits_from_units(uvis_bits, state.unit_team, alive)
    base_st = state.replace(
        unit_pos=pos,
        unit_alive=alive,
        unit_grid=grid,
        unit_hp=jnp.full((n,), 5000, dtype=jnp.int32),
        unit_max_hp=jnp.full((n,), 5000, dtype=jnp.int32),
        unit_tu=jnp.array([40, 0, 0, 0, 81, 0, 0, 0], dtype=jnp.int32),
        unit_max_tu=jnp.full((n,), 80, dtype=jnp.int32),
        unit_reactions=jnp.array([30, 30, 30, 30, 90, 50, 50, 50], dtype=jnp.int32),
        unit_ammo=jnp.array([5, 12, 12, 12, 12, 12, 12, 12], dtype=jnp.int32),
        core_unit_vis_bits=uvis_bits,
        core_vis_bits=tvis_bits,
        core_explored_bits=tvis_bits,
        unit_visible=unpack_bits_hw(uvis_bits, 20, 20),
        visible=unpack_bits_hw(tvis_bits, 20, 20),
        explored=unpack_bits_hw(tvis_bits, 20, 20),
    )

    k = jax.random.PRNGKey(42)
    # Core local actions for slot 0 (u=4):
    # 0..7 move (2=East), 8=TurnL, 9=TurnR, 10=Kneel, 11=Snap enemy 0, 11+3*4=23=ThrowHE enemy 0, 11+4*4=27=Reload
    # 1. Turn L (action 8) -> NEVER triggers RF
    _, s_turn, _, _, _ = env.step(k, base_st, jnp.int32(8), params)
    assert int(s_turn.stats.reaction_shots[1]) == 0

    # 2. Reload (action 27) -> NEVER triggers RF
    _, s_rel, _, _, _ = env.step(k, base_st, jnp.int32(27), params)
    assert int(s_rel.stats.reaction_shots[1]) == 0

    # 3. Move East (action 2), enemy already spotted -> triggers RF (4 shots!)
    _, s_mov, _, _, _ = env.step(k, base_st, jnp.int32(2), params)
    assert int(s_mov.stats.reaction_shots[1]) >= 3

    # 4. Move East when enemy was NOT previously spotted -> spot-stop prevents RF!
    st_unspotted = base_st.replace(unit_spotted_ever=jnp.zeros((2, n), dtype=jnp.bool_))
    _, s_spot, _, _, _ = env.step(k, st_unspotted, jnp.int32(2), params)
    assert int(s_spot.stats.reaction_shots[1]) == 0

    # 5. Snap shot at enemy 0 (action 11) -> triggers RF!
    _, s_shoot, _, _, _ = env.step(k, base_st, jnp.int32(11), params)
    assert int(s_shoot.stats.reaction_shots[1]) >= 3

    # 6. Kneel (action 10) -> triggers RF!
    _, s_kneel, _, _, _ = env.step(k, base_st, jnp.int32(10), params)
    assert int(s_kneel.stats.reaction_shots[1]) >= 3


def test_more_than_2_turned_reactors_refresh_unit_visible():
    """When 4 facing-away reactors all spin via retaliation RF, unit_visible updates for all 4."""
    env, params, state = _make_open_core_state(u=4, core_exact_rf=True)
    n = 8
    # Unit 0 at (10, 5) moves East (action 2); all 4 enemies (4,5,6,7) face East (away!) with unit_got_hit=True
    pos = state.unit_pos.at[0].set(jnp.array([10, 5]))
    alive = jnp.array([True, False, False, False, True, True, True, True])
    facing = jnp.array([2, 2, 2, 2, 2, 2, 2, 2], dtype=jnp.int32)  # enemies face East (away from unit 0)
    grid = jnp.full((20, 20), -1, dtype=jnp.int8)
    for i in (0, 4, 5, 6, 7):
        grid = grid.at[int(pos[i, 0]), int(pos[i, 1])].set(jnp.int8(i))
    u_flats = pos[:, 0] * 20 + pos[:, 1]
    uvis_bits = unit_fov_bits(
        state.core_los_bits, u_flats, facing, alive, 20, 20, core_lit_bits=state.core_lit_bits, is_night=False
    )
    tvis_bits = team_vis_bits_from_units(uvis_bits, state.unit_team, alive)
    st = state.replace(
        unit_pos=pos,
        unit_alive=alive,
        unit_facing=facing,
        unit_grid=grid,
        unit_hp=jnp.full((n,), 5000, dtype=jnp.int32),
        unit_max_hp=jnp.full((n,), 5000, dtype=jnp.int32),
        unit_tu=jnp.array([20, 0, 0, 0, 25, 25, 25, 25], dtype=jnp.int32),
        unit_max_tu=jnp.full((n,), 80, dtype=jnp.int32),
        unit_reactions=jnp.array([10, 10, 10, 10, 90, 90, 90, 90], dtype=jnp.int32),
        unit_got_hit=jnp.array([False, False, False, False, True, True, True, True]),
        core_unit_vis_bits=uvis_bits,
        core_vis_bits=tvis_bits,
        core_explored_bits=tvis_bits,
        unit_visible=unpack_bits_hw(uvis_bits, 20, 20),
        visible=unpack_bits_hw(tvis_bits, 20, 20),
        explored=unpack_bits_hw(tvis_bits, 20, 20),
    )

    _, s_after, _, _, _ = env.step(jax.random.PRNGKey(7), st, jnp.int32(2), params)
    assert int(s_after.stats.reaction_shots[1]) == 4
    # All 4 enemies spun to face West (6) and their unit_visible must match core_unit_vis_bits!
    for r in (4, 5, 6, 7):
        assert int(s_after.unit_facing[r]) == 6
        exp_uvis = np.asarray(unpack_bits_hw(s_after.core_unit_vis_bits[r], 20, 20))
        got_uvis = np.asarray(s_after.unit_visible[r])
        np.testing.assert_array_equal(got_uvis, exp_uvis)


def test_vmap_batch_invariance_bit_exact():
    """vmapped check_core_reaction_fire_exact matches unbatched bit-for-bit (incl. rng)."""
    _, params, base = _make_open_core_state(u=4, core_exact_rf=True)
    actor = jnp.int32(3)
    # 4 games with different shot counts: 0 shots, 1 shot, 4 shots, 7 shots
    tu_configs = [
        [80, 80, 80, 80, 10, 10, 10, 10],  # 0 shots
        [80, 80, 80, 0, 21, 10, 10, 10],   # 1 shot
        [80, 80, 80, 0, 81, 10, 10, 10],   # 4 shots
        [80, 80, 80, 0, 81, 61, 10, 10],   # 7 shots
    ]
    states = [
        base.replace(
            unit_hp=jnp.full((8,), 5000, dtype=jnp.int32),
            unit_max_hp=jnp.full((8,), 5000, dtype=jnp.int32),
            unit_tu=jnp.array(tus, dtype=jnp.int32),
            unit_reactions=jnp.array([50, 50, 50, 50, 80, 75, 60, 50], dtype=jnp.int32),
            rng=jax.random.PRNGKey(100 + i),
        )
        for i, tus in enumerate(tu_configs)
    ]

    batched = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *states)
    v_fn = jax.jit(
        jax.vmap(lambda s: check_core_reaction_fire_exact(s, params, actor, act=jnp.bool_(True)))
    )
    v_st, v_dmg, v_kill = v_fn(batched)

    s_fn = jax.jit(lambda s: check_core_reaction_fire_exact(s, params, actor, act=jnp.bool_(True)))
    for i, st in enumerate(states):
        u_st, u_dmg, u_kill = s_fn(st)
        assert int(v_dmg[i]) == int(u_dmg)
        assert int(v_kill[i]) == int(u_kill)
        np.testing.assert_array_equal(np.asarray(v_st.rng[i]), np.asarray(u_st.rng))
        np.testing.assert_array_equal(np.asarray(v_st.unit_tu[i]), np.asarray(u_st.unit_tu))
        np.testing.assert_array_equal(np.asarray(v_st.unit_hp[i]), np.asarray(u_st.unit_hp))
        np.testing.assert_array_equal(np.asarray(v_st.unit_ammo[i]), np.asarray(u_st.unit_ammo))
        np.testing.assert_array_equal(
            np.asarray(v_st.stats.reaction_shots[i]), np.asarray(u_st.stats.reaction_shots)
        )


def test_numpy_oracle_randomized_parity():
    """32 randomized scenarios: JAX pick_core_reactor_exact == pure-NumPy oracle bit-exact."""
    _, params, base = _make_open_core_state(u=4, core_exact_rf=True)
    rng = np.random.default_rng(12345)
    for _ in range(32):
        actor_idx = int(rng.integers(0, 8))
        alive = rng.random(8) > 0.2
        unconscious = rng.random(8) < 0.15
        tu = rng.integers(0, 85, size=8, dtype=np.int32)
        max_tu = rng.integers(50, 90, size=8, dtype=np.int32)
        react = rng.integers(20, 95, size=8, dtype=np.int32)
        ammo = rng.integers(0, 6, size=8, dtype=np.int32)
        got_hit = rng.random(8) < 0.3
        facing = rng.integers(0, 8, size=8, dtype=np.int32)
        u_flats = base.unit_pos[:, 0] * 20 + base.unit_pos[:, 1]
        uvis_bits = unit_fov_bits(
            base.core_los_bits,
            u_flats,
            jnp.asarray(facing),
            jnp.asarray(alive),
            20,
            20,
            core_lit_bits=base.core_lit_bits,
            is_night=False,
        )
        st = base.replace(
            unit_alive=jnp.asarray(alive),
            unit_unconscious=jnp.asarray(unconscious),
            unit_tu=jnp.asarray(tu),
            unit_max_tu=jnp.asarray(max_tu),
            unit_reactions=jnp.asarray(react),
            unit_ammo=jnp.asarray(ammo),
            unit_got_hit=jnp.asarray(got_hit),
            unit_facing=jnp.asarray(facing),
            core_unit_vis_bits=uvis_bits,
        )
        bi_j, sh_j = pick_core_reactor_exact(st, params, jnp.int32(actor_idx), jnp.bool_(True))

        a_flat = int(base.unit_pos[actor_idx, 0]) * 20 + int(base.unit_pos[actor_idx, 1])
        sees_np = np.array([bool(_test_bit(uvis_bits[i], a_flat)) for i in range(8)])
        # Open arena -> all pairs have clear LOS
        retal_np = np.ones((8,), dtype=bool)
        bi_n, sh_n = pick_core_reactor_exact_np(
            actor_idx=actor_idx,
            unit_alive=alive,
            unit_unconscious=unconscious,
            unit_team=np.asarray(base.unit_team),
            unit_pos=np.asarray(base.unit_pos),
            unit_reactions=react,
            unit_tu=tu,
            unit_max_tu=max_tu,
            unit_weapon_id=np.asarray(base.unit_weapon_id),
            unit_ammo=ammo,
            unit_got_hit=got_hit,
            weapon_tu_snap=np.asarray(params.rules.weapon_tu_snap),
            weapon_max_range=np.asarray(params.rules.weapon_max_range),
            sees_actor=sees_np,
            retal_los=retal_np,
            enable_reload=True,
            enabled=True,
        )
        assert bool(sh_j) == sh_n
        if sh_n:
            assert int(bi_j) == bi_n


def test_core_v4_rf_preset_cpu_smoke():
    """End-to-end CPU smoke test of core_v4_rf preset with Brutal AI (B=4, 20 steps)."""
    from jaxcom.bots.core_brutal_ai import core_brutal_ai_action

    env, params = make_core_env_params("core_v4_rf")
    assert params.core_exact_rf is True
    B = 4
    keys = jax.random.split(jax.random.PRNGKey(99), B)
    obs, states = jax.jit(jax.vmap(lambda k: env.reset(k, params)))(keys)
    step_fn = jax.jit(
        jax.vmap(lambda k, s, a: env.step(k, s, a, params))
    )
    ai_fn = jax.jit(
        jax.vmap(lambda k, s, m: core_brutal_ai_action(env, k, s, params, action_mask=m))
    )
    rng = jax.random.PRNGKey(123)
    for _ in range(20):
        rng, k_ai, k_step = jax.random.split(rng, 3)
        ak = jax.random.split(k_ai, B)
        sk = jax.random.split(k_step, B)
        acts = ai_fn(ak, states, obs["action_mask"])
        obs, states, rew, done, _ = step_fn(sk, states, acts)
        assert bool(jnp.all(jnp.isfinite(rew)))
        assert bool(jnp.all(states.unit_tu >= 0))
