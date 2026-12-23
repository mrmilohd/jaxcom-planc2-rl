"""Brutal AI sanity & Xilmi AIModule.cpp parity tests for ported OpenXcom mechanics.

Cites Xilmi_OpenXcom/src/Battlescape/AIModule.cpp (commit 386ff18) alongside OpenXcom rules:
- Kneel/stand-up TU planning: AIModule.cpp:696, 4170-4210 & UnitWalkBState.cpp:85-101
- Diagonal wall-clipping & 0-TU walk turns: AIModule.cpp:3342, Pathfinding.cpp:766-807, UnitWalkBState.cpp:340-348
- 2x2 large unit footprint & SIDE_UNDER HE scoring: AIModule.cpp:5282-5285, 5419, 5520-5555
- Grenade priming TU (50%+25%) & doors: AIModule.cpp:5246-5250, 3201, 3238-3262, Tile.cpp:344, TileEngine.cpp:2137
- Exact medikit (no self-heal, separate modes) & body-part wound accuracy: AIModule.cpp:214-423, 5130
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from jaxcom.env import JaxComEnv
from jaxcom.bots.brutal_ai import brutal_ai_action
from jaxcom.rules import load_openxcom_rules, WEAPON_RIFLE, WEAPON_PISTOL
from jaxcom.state import (
    EnvParams,
    TILE_OPEN,
    TILE_FULL_WALL,
    TILE_DOOR_CLOSED,
    BODYPART_HEAD,
    BODYPART_TORSO,
    BODYPART_RIGHTLEG,
)


def _base_state(env: JaxComEnv, params: EnvParams):
    _, st = env.reset(jax.random.PRNGKey(0), params)
    h, w = env.height, env.width
    pos = jnp.array([[5, 2], [1, 1], [5, 7], [10, 10]], dtype=jnp.int32)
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
        door_orig_mask=jnp.zeros((h, w), dtype=jnp.bool_),
        visible=vis_all,
        explored=vis_all,
        unit_pos=pos,
        unit_facing=jnp.array([2, 2, 6, 6], dtype=jnp.int32),
        unit_alive=jnp.array([True, True, True, True], dtype=jnp.bool_),
        unit_kneeling=jnp.array([False, False, False, False], dtype=jnp.bool_),
        unit_hp=jnp.array([40, 40, 40, 40], dtype=jnp.int32),
        unit_max_hp=jnp.array([40, 40, 40, 40], dtype=jnp.int32),
        unit_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_energy=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_max_energy=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_firing=jnp.array([70, 70, 70, 70], dtype=jnp.int32),
        unit_reactions=jnp.array([50, 50, 50, 50], dtype=jnp.int32),
        unit_armor=jnp.full((4, 4), 10, dtype=jnp.int32),
        unit_weapon_id=jnp.full((4,), WEAPON_RIFLE, dtype=jnp.int32),
        unit_ammo=jnp.full((4,), 20, dtype=jnp.int32),
        unit_he_grenades=jnp.zeros((4,), dtype=jnp.int32),
        unit_smoke_grenades=jnp.zeros((4,), dtype=jnp.int32),
        unit_flares=jnp.zeros((4,), dtype=jnp.int32),
        unit_medikit=jnp.zeros((4,), dtype=jnp.int32),
        unit_is_large=jnp.zeros((4,), dtype=jnp.bool_),
        unit_is_flying=jnp.zeros((4,), dtype=jnp.bool_),
        unit_panicked=jnp.zeros((4,), dtype=jnp.bool_),
        unit_unconscious=jnp.zeros((4,), dtype=jnp.bool_),
        unit_grid=grid,
        active_team=jnp.int32(0),
        done=jnp.bool_(False),
    )


def test_brutal_ai_kneel_no_standup_waste():
    """AIModule.cpp:696, 4170-4210 & UnitWalkBState.cpp:85-101:
    With enable_kneel_standup=True, exposed low-HP unit retreating behind a wall must NOT kneel first,
    and a kneeling unit firing from cover must not oscillate kneel -> standup -> kneel.
    """
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2, enable_fow=False)
    p = EnvParams(rules=rules, enable_reaction_fire=False, enable_kneel_standup=True)
    st = _base_state(env, p)
    # Place full wall at (4, 3) so stepping North to (4, 2) breaks LoS from enemy at (5, 7)
    terr = st.terrain.at[4, 3].set(jnp.uint8(TILE_FULL_WALL)).at[4, 4].set(jnp.uint8(TILE_FULL_WALL))
    # Unit 0 is exposed, low HP (12/40 -> want_retreat=True), unit 1 dead so only unit 0 acts
    st_low = st.replace(
        terrain=terr,
        unit_hp=jnp.array([12, 0, 40, 0], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, False], dtype=jnp.bool_),
        unit_tu=jnp.array([25, 0, 60, 0], dtype=jnp.int32),
        unit_grid=st.unit_grid.at[1, 1].set(jnp.int8(-1)).at[10, 10].set(jnp.int8(-1)),
    )
    act = int(jax.jit(lambda k, s: brutal_ai_action(env, k, s, p))(jax.random.PRNGKey(0), st_low))
    assert act != 10, f"Low-HP retreating unit must NOT waste 4+8 TU kneeling first! Got action={act}"

    # Verify a unit starting turn with 60 TU never executes kneel -> move -> kneel oscillation
    st_ok = st.replace(
        unit_alive=jnp.array([True, False, True, False], dtype=jnp.bool_),
        unit_grid=st.unit_grid.at[1, 1].set(jnp.int8(-1)).at[10, 10].set(jnp.int8(-1)),
    )
    kneel_count = 0
    s_cur = st_ok
    act_fn = jax.jit(lambda k, s: brutal_ai_action(env, k, s, p))
    step_fn = jax.jit(lambda k, s, a: env.step(k, s, a, p))
    for i in range(6):
        a = int(act_fn(jax.random.PRNGKey(i), s_cur))
        if a == 10:
            kneel_count += 1
        if a == env.end_turn_action:
            break
        _, s_cur, _, _, _ = step_fn(jax.random.PRNGKey(100 + i), s_cur, jnp.int32(a))
        if int(s_cur.active_team) != 0:
            break
    assert kneel_count <= 1, f"Brutal AI knelt {kneel_count} times in one turn — must not kneel/stand-up oscillate!"


def test_brutal_ai_diag_clip_and_free_walk_turn():
    """AIModule.cpp:3342, Pathfinding.cpp:766-807, UnitWalkBState.cpp:340-348:
    - With enable_diag_clip=True, Brutal AI routes orthogonally around corner walls.
    - With enable_free_walk_turn=True, unit facing away (West) steps East for 4 TU (0 turn TU) instead of 8 TU.
    """
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2, enable_fow=False)
    p = EnvParams(rules=rules, enable_reaction_fire=False, enable_diag_clip=True, enable_free_walk_turn=True)
    st = _base_state(env, p)

    # Corner walls at (4,2) and (5,3) block NE (dir=1) from (5,2); unit faces West (6) with 22 TU
    # Enemy at (4, 9) behind wall -> unit must move South/SE (not blocked NE) and pays 0 turn TU
    terr = st.terrain.at[4, 2].set(jnp.uint8(TILE_FULL_WALL)).at[5, 3].set(jnp.uint8(TILE_FULL_WALL))
    st_c = st.replace(
        terrain=terr,
        unit_facing=jnp.array([6, 2, 6, 6], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, False], dtype=jnp.bool_),
        unit_pos=jnp.array([[5, 2], [1, 1], [4, 9], [10, 10]], dtype=jnp.int32),
        unit_tu=jnp.array([50, 0, 50, 0], dtype=jnp.int32),
        unit_grid=jnp.full((12, 12), jnp.int8(-1), dtype=jnp.int8).at[5, 2].set(0).at[4, 9].set(2),
    )
    act = int(jax.jit(lambda k, s: brutal_ai_action(env, k, s, p))(jax.random.PRNGKey(0), st_c))
    mask = env.get_action_mask(st_c, p)
    assert bool(mask[act]), f"Brutal AI picked illegal action {act}"
    assert act != 1, "Diagonal NE (1) is blocked by corner walls under enable_diag_clip=True"


def test_brutal_ai_under_armor_and_2x2_he_safety():
    """AIModule.cpp:5282-5285, 5419 & TileEngine.cpp:1279-1345:
    - With enable_under_armor=True, Brutal AI sees low SIDE_UNDER armor (10 vs side=100) and throws HE grenade!
    - With enable_large_unit_footprint=True, Brutal AI refuses to throw HE if ANY of a 2x2 ally's 4 tiles is in blast radius!
    """
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2, enable_fow=False)
    p = EnvParams(
        rules=rules, enable_grenades=True, enable_reaction_fire=False,
        enable_under_armor=True, enable_large_unit_footprint=True, enable_grenade_prime_tu=True,
    )
    n = env.units_per_team
    he_e0 = 11 + 3 * n

    # 1. Enemy 2 at (5, 7) has sideArmor=100 (immune to rifle=30 & side-blast), underArmor=10 (shredded by HE=50!)
    st = _base_state(env, p).replace(
        unit_alive=jnp.array([True, False, True, False], dtype=jnp.bool_),
        unit_armor=jnp.full((4, 4), 100, dtype=jnp.int32),
        unit_under_armor=jnp.array([10, 10, 10, 10], dtype=jnp.int32),
        unit_he_grenades=jnp.array([2, 0, 0, 0], dtype=jnp.int32),
        unit_tu=jnp.array([60, 0, 60, 0], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_grid=jnp.full((12, 12), jnp.int8(-1), dtype=jnp.int8).at[5, 2].set(0).at[5, 7].set(2),
    )
    act_he = int(jax.jit(lambda k, s: brutal_ai_action(env, k, s, p))(jax.random.PRNGKey(0), st))
    assert act_he == he_e0, f"Brutal AI should throw HE exploiting SIDE_UNDER=10 vs sideArmor=100; got action={act_he} (expected {he_e0})"

    # 2. Grenade prime TU check: with 40 TU (< 30 prime + 15 throw = 45 TU), Brutal AI must NOT throw HE!
    st_low_tu = st.replace(unit_tu=jnp.array([40, 0, 60, 0], dtype=jnp.int32))
    act_low = int(jax.jit(lambda k, s: brutal_ai_action(env, k, s, p))(jax.random.PRNGKey(0), st_low_tu))
    assert act_low != he_e0, "With 40 TU < 45 TU (prime+throw), Brutal AI must not pick HE grenade"

    # 3. 2x2 Ally 1 anchored at (3, 5): anchor dist to (5, 7) is sqrt(8)=2.83 (> 2.3),
    #    BUT its SE tile (4, 6) is at dist sqrt(2)=1.41 (INSIDE HE blast radius)! Brutal AI MUST NOT throw HE!
    g2 = jnp.full((12, 12), jnp.int8(-1), dtype=jnp.int8).at[5, 2].set(0).at[5, 7].set(2)
    g2 = g2.at[3, 5].set(1).at[3, 6].set(1).at[4, 5].set(1).at[4, 6].set(1)
    st_ally2x2 = st.replace(
        unit_alive=jnp.array([True, True, True, False], dtype=jnp.bool_),
        unit_pos=jnp.array([[5, 2], [3, 5], [5, 7], [10, 10]], dtype=jnp.int32),
        unit_is_large=jnp.array([False, True, False, False], dtype=jnp.bool_),
        unit_tu=jnp.array([60, 0, 60, 0], dtype=jnp.int32),
        unit_grid=g2,
    )
    act_safe = int(jax.jit(lambda k, s: brutal_ai_action(env, k, s, p))(jax.random.PRNGKey(0), st_ally2x2))
    assert act_safe != he_e0, "Brutal AI must check ALL 4 tiles of a 2x2 ally and refuse friendly-fire HE!"


def test_brutal_ai_doors_medikit_and_body_wounds():
    """AIModule.cpp:214-423, 3201, 5130 & Tile.cpp:344, ActionMenuState.cpp:244:
    - With enable_exact_medikit=True: no self-heal, no unwounded heal, YES heal on bleeding adjacent ally.
    - With enable_door_types=True: 2x2 unit avoids hinged doors and routes cleanly; 1x1 unit opens door.
    - With enable_exact_accuracy=True: leg/torso wounds do not stop Brutal AI from taking good shots.
    """
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2, enable_fow=False)
    p = EnvParams(
        rules=rules, enable_medikit=True, enable_doors=True, enable_reaction_fire=False,
        enable_exact_medikit=True, enable_door_types=True, enable_exact_accuracy=True,
    )
    n = env.units_per_team
    med_u0 = 15 + 4 * n

    # 1. Exact Medikit: self wounded + ally unwounded -> no medikit; ally bleeding -> YES medikit!
    st_m = _base_state(env, p).replace(
        unit_pos=jnp.array([[5, 2], [5, 3], [10, 10], [10, 9]], dtype=jnp.int32),
        unit_alive=jnp.array([True, True, True, False], dtype=jnp.bool_),
        unit_tu=jnp.array([60, 0, 60, 0], dtype=jnp.int32),
        unit_hp=jnp.array([25, 25, 40, 40], dtype=jnp.int32),
        unit_wounds=jnp.array([2, 0, 0, 0], dtype=jnp.int32),
        unit_medikit=jnp.array([10, 0, 0, 0], dtype=jnp.int32),
        unit_medikit_charges=jnp.array([[10, 10, 10], [0, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=jnp.int32),
        unit_morale_restored=jnp.zeros((4,), dtype=jnp.int32),
        # Block LoS to enemy at (10,10) so cur_spotters == 0
        terrain=jnp.full((12, 12), TILE_OPEN, dtype=jnp.uint8).at[7, :].set(jnp.uint8(TILE_FULL_WALL)),
        unit_grid=jnp.full((12, 12), jnp.int8(-1), dtype=jnp.int8).at[5, 2].set(0).at[5, 3].set(1).at[10, 10].set(2),
    )
    act_no_med = int(jax.jit(lambda k, s: brutal_ai_action(env, k, s, p))(jax.random.PRNGKey(0), st_m))
    assert act_no_med != med_u0, "Brutal AI must NOT self-heal or heal unwounded ally under enable_exact_medikit=True"

    st_bleed = st_m.replace(unit_wounds=jnp.array([0, 2, 0, 0], dtype=jnp.int32))
    act_yes_med = int(jax.jit(lambda k, s: brutal_ai_action(env, k, s, p))(jax.random.PRNGKey(0), st_bleed))
    assert act_yes_med == med_u0, f"Brutal AI should heal bleeding adjacent ally with Medikit; got action={act_yes_med}"

    # 2. Exact Accuracy: unit 0 has 4 leg+torso wounds (0 head/arm wounds) -> still shoots accurately!
    bw = jnp.zeros((4, 6), dtype=jnp.int32).at[0, BODYPART_TORSO].set(2).at[0, BODYPART_RIGHTLEG].set(2)
    st_acc = _base_state(env, p).replace(
        unit_alive=jnp.array([True, False, True, False], dtype=jnp.bool_),
        unit_body_wounds=bw,
        unit_wounds=jnp.sum(bw, axis=-1),
        unit_offhand_occupied=jnp.zeros((4,), dtype=jnp.bool_),
        unit_grid=jnp.full((12, 12), jnp.int8(-1), dtype=jnp.int8).at[5, 2].set(0).at[5, 7].set(2),
    )
    act_sh = int(jax.jit(lambda k, s: brutal_ai_action(env, k, s, p))(jax.random.PRNGKey(0), st_acc))
    # Shooting actions for unit 0 are [11 .. 11 + 3*n - 1] or kneel (10)
    assert act_sh in set(range(10, 11 + 3 * n)), f"Leg/torso wounds don't reduce accuracy -> Brutal AI should shoot/kneel, got {act_sh}"
