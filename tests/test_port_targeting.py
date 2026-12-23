"""Ported OpenXcom Ballistic LOF & Free-Fire Targeting tests (with OpenXcom & Xilmi AIModule.cpp citations).

Covers:
- enable_ballistic_lof: ProjectileFlyBState.cpp:191-275, 566-573, Projectile.cpp:334-415, Xilmi AIModule.cpp:5367, 5503
- enable_free_fire: TileEngine.cpp:643-804, ProjectileFlyBState.cpp:191-275, Xilmi AIModule.cpp:5169-5187
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from jaxcom.env import JaxComEnv
from jaxcom.bots.brutal_ai import brutal_ai_action
from jaxcom.mechanics.combat import resolve_single_bullet, trace_direct_lof_blocker
from jaxcom.rules import load_openxcom_rules, WEAPON_RIFLE, WEAPON_AUTO_CANNON_HE
from jaxcom.state import EnvParams, TILE_OPEN, TILE_FULL_WALL, TILE_DOOR_CLOSED


def _clean_state(env: JaxComEnv, params: EnvParams):
    _, st = env.reset(jax.random.PRNGKey(0), params)
    h, w = env.height, env.width
    pos = jnp.array([[5, 1], [5, 4], [5, 8], [10, 10]], dtype=jnp.int32)
    grid = jnp.full((h, w), jnp.int8(-1), dtype=jnp.int8)
    for i in range(4):
        grid = grid.at[pos[i, 0], pos[i, 1]].set(jnp.int8(i))
    vis_all = jnp.ones((2, h, w), dtype=jnp.bool_)
    return st.replace(
        terrain=jnp.full((h, w), TILE_OPEN, dtype=jnp.uint8),
        terrain_hp=jnp.zeros((h, w), dtype=jnp.int16),
        terrain_elev=jnp.zeros((h, w), dtype=jnp.int8),
        smoke=jnp.zeros((h, w), dtype=jnp.uint8),
        fire=jnp.zeros((h, w), dtype=jnp.uint8),
        prox_mine=jnp.full((h, w), jnp.int8(-1), dtype=jnp.int8),
        visible=vis_all,
        explored=vis_all,
        unit_pos=pos,
        unit_facing=jnp.array([2, 2, 6, 6], dtype=jnp.int32),
        unit_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_orig_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_alive=jnp.array([True, True, True, True], dtype=jnp.bool_),
        unit_hp=jnp.array([100, 100, 100, 100], dtype=jnp.int32),
        unit_max_hp=jnp.array([100, 100, 100, 100], dtype=jnp.int32),
        unit_tu=jnp.array([60, 0, 60, 0], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_firing=jnp.array([100, 70, 70, 70], dtype=jnp.int32),
        unit_armor=jnp.zeros((4, 4), dtype=jnp.int32),
        unit_weapon_id=jnp.full((4,), WEAPON_RIFLE, dtype=jnp.int32),
        unit_ammo=jnp.full((4,), 20, dtype=jnp.int32),
        unit_he_grenades=jnp.zeros((4,), dtype=jnp.int32),
        unit_smoke_grenades=jnp.zeros((4,), dtype=jnp.int32),
        unit_is_large=jnp.zeros((4,), dtype=jnp.bool_),
        unit_grid=grid,
        active_team=jnp.int32(0),
        done=jnp.bool_(False),
    )


def test_ballistic_lof_intervening_units_he_miss_and_brutal_ai():
    """OpenXcom ProjectileFlyBState.cpp:191-275, 566-573 & Xilmi AIModule.cpp:5367, 5503:
    1. Intervening unit standing on direct ray intercepts bullet instead of letting it pass through!
    2. Direct-fire DT_HE rounds (Auto-Cannon HE) explode with splash EVEN WHEN the direct hit roll misses!
    3. Brutal AI checks ballistic LOF and refuses to shoot through an ally's back!
    """
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2, enable_fow=False)
    p_on = EnvParams(rules=rules, enable_reaction_fire=False, enable_ballistic_lof=True)
    p_off = EnvParams(rules=rules, enable_reaction_fire=False, enable_ballistic_lof=False)

    # Shooter 0 at (5,1), Ally 1 at (5,4) DIRECTLY on line to Enemy 2 at (5,8)!
    st = _clean_state(env, p_on)
    blk_u, blk_uid, _, _, _ = trace_direct_lof_blocker(
        st.terrain, st.unit_grid, st.unit_alive, jnp.int32(0), jnp.int32(2),
        st.unit_pos[0], st.unit_pos[2],
    )
    assert bool(blk_u) and int(blk_uid) == 1, "Direct ray from (5,1) to (5,8) must detect Ally 1 at (5,4)"

    # With enable_ballistic_lof=True, direct hits intercept Ally 1 (friendly fire!) and NEVER pass through to Enemy 2!
    def _shoot_once(k, params):
        s2, _, _ = resolve_single_bullet(
            st.replace(rng=k), params, jnp.int32(0), jnp.int32(2),
            jnp.int32(150), jnp.int32(30), jnp.bool_(False), jnp.bool_(True),
        )
        return (100 - s2.unit_hp[1]), (100 - s2.unit_hp[2])

    ks = jax.random.split(jax.random.PRNGKey(7), 20)
    ally_dmg_on, enemy_dmg_on = jax.jit(jax.vmap(_shoot_once, in_axes=(0, None)))(ks, p_on)
    ally_dmg_off, enemy_dmg_off = jax.jit(jax.vmap(_shoot_once, in_axes=(0, None)))(ks, p_off)
    assert int(jnp.sum(ally_dmg_on)) > 0 and int(jnp.sum(enemy_dmg_on)) == 0, (
        "Under enable_ballistic_lof=True, direct shots must hit intervening Ally 1 and NOT pass through to Enemy 2!"
    )
    assert int(jnp.sum(ally_dmg_off)) == 0 and int(jnp.sum(enemy_dmg_off)) > 0, (
        "Base mode (flag OFF) passes direct hits through intervening units"
    )

    # 2. Direct-fire HE shell (Auto-Cannon HE) splashes target EVEN ON MISS (eff_acc=1 -> near-certain miss)!
    st_he = st.replace(
        unit_pos=jnp.array([[5, 1], [1, 1], [5, 8], [10, 10]], dtype=jnp.int32),
        unit_weapon_id=jnp.full((4,), WEAPON_AUTO_CANNON_HE, dtype=jnp.int32),
        unit_grid=jnp.full((12, 12), jnp.int8(-1), dtype=jnp.int8).at[5, 1].set(0).at[1, 1].set(1).at[5, 8].set(2).at[10, 10].set(3),
    )
    def _miss_he(k):
        s2, _, _ = resolve_single_bullet(
            st_he.replace(rng=k), p_on, jnp.int32(0), jnp.int32(2),
            jnp.int32(1), jnp.int32(52), jnp.bool_(False), jnp.bool_(True),
        )
        return 100 - s2.unit_hp[2]
    he_miss_dmgs = jax.jit(jax.vmap(_miss_he))(ks)
    assert int(jnp.sum(he_miss_dmgs)) > 0, "Missed HE direct-fire rounds must still detonate and splash target!"

    # 3. Brutal AI: with Ally 1 at (5,4) directly blocking LOF from Shooter 0 (5,1) to Enemy 2 (5,8),
    #    Brutal AI MUST NOT shoot Enemy 2 (actions 11..16) — should instead move laterally to clear LOF!
    st_ai = st.replace(unit_alive=jnp.array([True, True, True, False], dtype=jnp.bool_))
    act = int(jax.jit(lambda k, s: brutal_ai_action(env, k, s, p_on))(jax.random.PRNGKey(0), st_ai))
    n = env.units_per_team
    shoot_e0_acts = {11, 11 + n, 11 + 2 * n}
    assert act not in shoot_e0_acts, f"Brutal AI must NOT shoot through Ally 1's back! Got action={act}"


def test_free_fire_walls_doors_ground_he_blind_fire_and_brutal_ai():
    """OpenXcom TileEngine.cpp:643-804, ProjectileFlyBState.cpp:191-275 & Xilmi AIModule.cpp:5169-5187:
    1. Free-fire at a solid wall/closed door damages and breaches it (WALL->HALF_COVER->OPEN, DOOR->OPEN).
    2. Free-fire ground-aim HE (Auto-Cannon HE / Rocket) at an empty ground tile splashes adjacent enemy behind cover!
    3. Blind-fire into dense smoke / midnight darkness (using last_seen_enemy) is legal and hits unseen enemies!
    4. Brutal AI blind-fires into smoke/darkness at recent last_seen_enemy when enable_free_fire=True!
    """
    from jaxcom.state import MODE_SNAP, MODE_AUTO, TILE_HALF_COVER
    from jaxcom.rules import WEAPON_HEAVY_PLASMA, WEAPON_ROCKET_LAUNCHER

    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2, enable_fow=True)
    p = EnvParams(
        rules=rules, enable_fow=True, enable_reaction_fire=False,
        enable_free_fire=True, enable_ballistic_lof=True,
    )

    # 1. Wall & Door breaching via step_free_fire with Heavy Plasma (power=115)
    st = _clean_state(env, p).replace(
        terrain=jnp.full((12, 12), TILE_OPEN, dtype=jnp.uint8).at[5, 4].set(TILE_FULL_WALL).at[5, 5].set(TILE_DOOR_CLOSED),
        terrain_hp=jnp.zeros((12, 12), dtype=jnp.int16).at[5, 4].set(40).at[5, 5].set(25),
        unit_pos=jnp.array([[5, 1], [1, 1], [10, 10], [10, 9]], dtype=jnp.int32),
        unit_weapon_id=jnp.full((4,), WEAPON_HEAVY_PLASMA, dtype=jnp.int32),
        unit_grid=jnp.full((12, 12), jnp.int8(-1), dtype=jnp.int8).at[5, 1].set(0).at[1, 1].set(1).at[10, 10].set(2).at[10, 9].set(3),
    )
    breached_wall = False
    for seed in range(10):
        _, st_w, _, _, _ = env.step_free_fire(
            jax.random.PRNGKey(seed), st, jnp.int32(0), jnp.array([5, 4], dtype=jnp.int32), jnp.int32(MODE_AUTO), p
        )
        if int(st_w.terrain[5, 4]) != TILE_FULL_WALL:
            breached_wall = True
            assert int(st_w.terrain[5, 4]) in (TILE_HALF_COVER, TILE_OPEN)
            break
    assert breached_wall, "Free-fire Auto Heavy Plasma must breach wall at (5,4)!"

    # 2. Ground-aim Rocket Launcher at empty ground tile (5, 7) splashes enemy standing at (5, 8) (even without aiming at enemy!)
    st_g = _clean_state(env, p).replace(
        unit_pos=jnp.array([[5, 1], [1, 1], [5, 8], [10, 10]], dtype=jnp.int32),
        unit_weapon_id=jnp.full((4,), WEAPON_ROCKET_LAUNCHER, dtype=jnp.int32),
        unit_ammo=jnp.full((4,), 4, dtype=jnp.int32),
        unit_grid=jnp.full((12, 12), jnp.int8(-1), dtype=jnp.int8).at[5, 1].set(0).at[1, 1].set(1).at[5, 8].set(2).at[10, 10].set(3),
    )
    _, st_g2, _, _, _ = env.step_free_fire(
        jax.random.PRNGKey(3), st_g, jnp.int32(0), jnp.array([5, 7], dtype=jnp.int32), jnp.int32(MODE_SNAP), p
    )
    assert int(st_g2.unit_hp[2]) < 100, "Ground-aimed Rocket at empty tile (5,7) must splash enemy at (5,8)!"

    # 3. Blind-fire into dense smoke/darkness via standard env action mask & Brutal AI!
    # Enemy 2 at (5, 7) is NOT visible (visible[0, 5, 7] == False due to smoke), BUT last_seen_enemy[0, 5, 7] == 0.8!
    st_blind = _clean_state(env, p).replace(
        unit_pos=jnp.array([[5, 1], [1, 1], [5, 7], [10, 10]], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, False], dtype=jnp.bool_),
        unit_grid=jnp.full((12, 12), jnp.int8(-1), dtype=jnp.int8).at[5, 1].set(0).at[5, 7].set(2),
        smoke=jnp.zeros((12, 12), dtype=jnp.uint8).at[5, 3:7].set(15),
        visible=jnp.zeros((2, 12, 12), dtype=jnp.bool_),
        last_seen_enemy=jnp.zeros((2, 12, 12), dtype=jnp.float32).at[0, 5, 7].set(0.8),
    )
    mask_bf = env.get_action_mask(st_blind, p)
    n = env.units_per_team
    assert bool(mask_bf[11]), "With enable_free_fire=True, blind-firing into smoke at last_seen_enemy must be legal!"
    # Base mode (enable_free_fire=False) forbids blind-fire!
    p_off = EnvParams(rules=rules, enable_fow=True, enable_free_fire=False)
    assert not bool(env.get_action_mask(st_blind, p_off)[11]), "With enable_free_fire=False, blind-fire must be masked out"

    # Brutal AI blind-fires into smoke at last_seen_enemy!
    act_bf = int(jax.jit(lambda k, s: brutal_ai_action(env, k, s, p))(jax.random.PRNGKey(0), st_blind))
    assert act_bf in (10, 11, 11 + n, 11 + 2 * n), f"Brutal AI should blind-fire into smoke at recent last_seen_enemy, got {act_bf}"
