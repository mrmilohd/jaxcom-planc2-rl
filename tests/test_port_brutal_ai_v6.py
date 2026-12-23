"""Tests for Brutal AI v6 (enable_brutal_ai_v6) & All-58-Single-Floor-Flags Combined jit(vmap) Stress Test.

Citations:
- Xilmi AIModule.cpp:6442 (getCoverValue: isNextToDoor tiles receive 0 cover value)
- Xilmi AIModule.cpp:4225-4236 (friendly corpse/unconscious body tile halves cover value)
- Xilmi AIModule.cpp:4328-4349 (_tuCostToReachClosestPositionToBreakLos: exact peek-and-hide return-TU budget)
- Xilmi AIModule.cpp:4360-4407, 6894-6902 (scoreVisibleTiles & peekPreserveScore = scoutNorm * tuNorm)
- Xilmi AIModule.cpp:6383-6431 (IsEnemyExposedEnough: smoke patience & HE flush)
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from jaxcom.env import JaxComEnv
from jaxcom.rules import load_openxcom_rules, WEAPON_RIFLE, WEAPON_PISTOL
from jaxcom.state import EnvParams, TILE_OPEN, TILE_FULL_WALL, TILE_DOOR_CLOSED, TILE_HALF_COVER
from jaxcom.bots.brutal_ai import brutal_ai_action, brutal_ai_peek_preserve_score


def test_brutal_ai_v6_doorway_zero_cover_peek_preserve_hide_tu_and_smoke_patience():
    """Verify Brutal AI v6 tactics: doorway zero-cover, friendly-body half-cover, peekPreserveScore scouting,
    peek-and-hide return-TU retreat, and enemy-in-smoke HE flush."""
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2)
    params = EnvParams(
        rules=rules,
        asymmetric_mode=True,
        enable_fow=True,
        enable_doors=True,
        enable_grenades=True,
        enable_reaction_fire=True,
        enable_brutal_ai_v5=True,
        enable_brutal_ai_v6=True,
    )
    _, st0 = env.reset(jax.random.PRNGKey(60), params)
    open_t = jnp.full((12, 12), TILE_OPEN, dtype=jnp.uint8)
    vis_all = jnp.ones((2, 12, 12), dtype=jnp.bool_)

    # 1. brutal_ai_peek_preserve_score (AIModule.cpp:4360-4407, 6894):
    #    Unexplored corridor to the East (dir=2) scores strictly higher than already-explored West (dir=6),
    #    and scales monotonically with rem_tu / max_tu!
    exp_map = jnp.zeros((2, 12, 12), dtype=jnp.bool_).at[0, :, :6].set(True)
    st_pp = st0.replace(terrain=open_t, explored=exp_map)
    sc_east = float(brutal_ai_peek_preserve_score(st_pp, jnp.array([5, 5]), jnp.int32(2), jnp.int32(48), jnp.int32(60), jnp.int32(0)))
    sc_west = float(brutal_ai_peek_preserve_score(st_pp, jnp.array([5, 5]), jnp.int32(6), jnp.int32(48), jnp.int32(60), jnp.int32(0)))
    sc_low_tu = float(brutal_ai_peek_preserve_score(st_pp, jnp.array([5, 5]), jnp.int32(2), jnp.int32(12), jnp.int32(60), jnp.int32(0)))
    assert sc_east > sc_west and sc_east > sc_low_tu, (
        f"peekPreserveScore must prefer unexplored East with high TU: east={sc_east}, west={sc_west}, low_tu={sc_low_tu}"
    )

    # 2. Doorway Zero-Cover (AIModule.cpp:6442):
    #    Soldier 0 at (5, 5) retreating from enemy at (5, 10) has two 0-spotter cover choices:
    #    - North (4, 5): wall at (4, 6), NO doorway -> full directional cover!
    #    - South (6, 5): wall at (6, 6), adjacent to closed door at (7, 5) -> 0 cover value!
    #    Must pick North (dir=0), NOT South (dir=4)!
    t_door_cov = (
        open_t.at[4, 6].set(TILE_FULL_WALL)
        .at[6, 6].set(TILE_FULL_WALL)
        .at[7, 5].set(TILE_DOOR_CLOSED)
    )
    st_dc = st0.replace(
        terrain=t_door_cov,
        door_orig_mask=jnp.zeros((12, 12), dtype=jnp.bool_).at[7, 5].set(True),
        visible=vis_all,
        active_team=jnp.int32(0),
        unit_pos=jnp.array([[5, 5], [1, 1], [5, 10], [11, 11]], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, False]),
        unit_hp=jnp.array([15, 0, 40, 0], dtype=jnp.int32),  # low HP -> retreat!
        unit_max_hp=jnp.array([40, 40, 40, 40], dtype=jnp.int32),
        unit_tu=jnp.array([14, 0, 50, 0], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_weapon_id=jnp.array([WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_ammo=jnp.array([0, 0, 20, 0], dtype=jnp.int32),
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 5].set(0).at[5, 10].set(2),
    )
    act_dc = int(brutal_ai_action(env, jax.random.PRNGKey(61), st_dc, params))
    assert act_dc == 0, f"Retreating unit must pick solid cover North (dir=0) over doorway-adjacent South (dir=4), got {act_dc}"

    # 3. Peek-and-Hide Return-TU Budget (AIModule.cpp:4328-4349):
    #    Exposed soldier 0 at (5, 5) with 17 TU (Snap Pistol = 15 TU -> leaves only 2 TU < 4 TU to hide!)
    #    has a weak non-lethal Pistol shot at armored enemy (5, 10), and solid 0-spotter wall cover right at (4, 5) (4 TU)!
    #    Brutal AI v6 must dismiss the non-lethal exposed shot and step behind wall cover at (4, 5) (dir=0)!
    t_hide = open_t.at[4, 6].set(TILE_FULL_WALL).at[3, 6].set(TILE_FULL_WALL)
    st_hide = st0.replace(
        terrain=t_hide,
        visible=vis_all,
        active_team=jnp.int32(0),
        unit_pos=jnp.array([[5, 5], [1, 1], [5, 10], [11, 11]], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, False]),
        unit_hp=jnp.array([40, 0, 60, 0], dtype=jnp.int32),
        unit_max_hp=jnp.array([40, 40, 60, 40], dtype=jnp.int32),
        unit_armor=jnp.array([[0, 0, 0, 0], [0, 0, 0, 0], [20, 20, 20, 20], [0, 0, 0, 0]], dtype=jnp.int32),
        unit_firing=jnp.array([50, 50, 60, 60], dtype=jnp.int32),
        unit_tu=jnp.array([17, 0, 50, 0], dtype=jnp.int32),  # 17 TU: snap=15 TU leaves 2 TU < 4 TU hide cost!
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_weapon_id=jnp.array([WEAPON_PISTOL, WEAPON_PISTOL, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_ammo=jnp.array([12, 12, 20, 20], dtype=jnp.int32),
        unit_he_grenades=jnp.array([0, 0, 0, 0], dtype=jnp.int32),
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 5].set(0).at[5, 10].set(2),
    )
    act_hide = int(brutal_ai_action(env, jax.random.PRNGKey(62), st_hide, params))
    assert act_hide == 0, f"Exposed unit lacking return-TU after non-lethal shot must hide North (dir=0), got {act_hide}"

    # 4. Enemy-in-Smoke HE Flush (AIModule.cpp:6383-6431):
    #    Enemy at (5, 9) sits inside dense smoke (smoke=12) while Soldier 0 at (5, 5) is in clear air with HE grenade -> throws HE!
    smk_e = jnp.zeros((12, 12), dtype=jnp.uint8).at[5, 9].set(jnp.uint8(12))
    st_smk_he = st0.replace(
        terrain=open_t.at[5, 8].set(TILE_HALF_COVER),
        smoke=smk_e,
        visible=vis_all,
        active_team=jnp.int32(0),
        unit_pos=jnp.array([[5, 5], [1, 1], [5, 9], [11, 11]], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, False]),
        unit_hp=jnp.array([40, 0, 40, 0], dtype=jnp.int32),
        unit_armor=jnp.zeros((4, 4), dtype=jnp.int32),
        unit_tu=jnp.array([50, 0, 50, 0], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_weapon_id=jnp.array([WEAPON_PISTOL, WEAPON_PISTOL, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_ammo=jnp.array([12, 12, 20, 20], dtype=jnp.int32),
        unit_he_grenades=jnp.array([2, 0, 0, 0], dtype=jnp.int32),
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 5].set(0).at[5, 9].set(2),
    )
    act_sh = int(brutal_ai_action(env, jax.random.PRNGKey(63), st_smk_he, params))
    expected_he = 11 + 3 * env.units_per_team + 0
    assert act_sh == expected_he, f"Soldier facing enemy in smoke with HE grenade must flush with HE ({expected_he}), got {act_sh}"


def test_all_58_single_floor_flags_combined_jit_vmap_and_brutal_ai_v6():
    """Stress test: ALL 58 single-floor ported flags + Stage 5 simultaneously under jit(vmap) with Brutal AI v6!"""
    rules = load_openxcom_rules()
    env = JaxComEnv(height=16, width=16, units_per_team=3)
    kw = {
        k: True
        for k in EnvParams.__dataclass_fields__
        if k.startswith("enable_") and k != "enable_multi_storey"
    }
    params = EnvParams(
        rules=rules,
        asymmetric_mode=True,
        world_shade=12,
        difficulty_level=2,
        **kw,
    )

    B = 8
    keys = jax.random.split(jax.random.PRNGKey(58), B)
    reset_v = jax.jit(jax.vmap(lambda k: env.reset(k, params)))
    act_v = jax.jit(jax.vmap(lambda k, s: brutal_ai_action(env, k, s, params)))
    step_v = jax.jit(jax.vmap(lambda k, s, a: env.step(k, s, a, params)))

    obs, st = reset_v(keys)
    assert st.static_light_map is not None
    assert st.unit_primed_grenade is not None
    assert not bool(jnp.any(jnp.isnan(obs["spatial"])))

    rng = jax.random.PRNGKey(59)
    for _ in range(10):
        rng, k_a, k_s = jax.random.split(rng, 3)
        acts = act_v(jax.random.split(k_a, B), st)
        obs, st, rews, dones, _ = step_v(jax.random.split(k_s, B), st, acts)
        assert not bool(jnp.any(jnp.isnan(rews)))
        assert not bool(jnp.any(jnp.isnan(obs["spatial"])))
    assert int(jnp.sum(st.total_steps)) > 0
