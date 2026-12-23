"""Batch 14 unit & Brutal AI tests for OpenXcom single-floor fidelity fixes and grenade throwback.

Citations:
- OpenXcom BattleUnit.cpp:1196-1215, 2535-2538 (explosion & melee fatal wounds, armor wear, collateral stun, morale)
- OpenXcom MeleeAttackBState.cpp:240-277 (Chryssalid zombifies ONLY human soldiers/civilians, not other aliens)
- OpenXcom TileEngine.cpp:183 (unconscious burning units emit fire light), 1346-1356 (carried bodies safe from ground HE; prox mines destroy ground weapons)
- OpenXcom UnitDieBState.cpp:220-223 (Zombie non-capturable insta-kill & Chryssalid hatch on HE/C4/Prox collateral stun KO)
- OpenXcom BattlescapeGame.cpp:381, 1303 (delayed C4 110-power detonation even when enable_fuse_delay=False; panic flee drops held primed grenade)
- OpenXcom ActionMenuState.cpp:237 (Medikit cannot heal dead hp==0 non-unconscious units)
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from jaxcom.env import JaxComEnv
from jaxcom.rules import (
    load_openxcom_rules,
    ARMOR_NONE,
    ARMOR_POWER_SUIT,
    ARMOR_ZOMBIE,
    SPECIES_SOLDIER,
    SPECIES_SECTOID,
    SPECIES_CHRYSSALID,
    SPECIES_ZOMBIE,
    SPECIES_MUTON,
    WEAPON_RIFLE,
    WEAPON_HEAVY_PLASMA,
    WEAPON_ROCKET_LAUNCHER,
)
from jaxcom.state import (
    EnvParams,
    TILE_OPEN,
    TILE_FULL_WALL,
    BODYPART_TORSO,
    MODE_SNAP,
)
from jaxcom.mechanics.combat import resolve_melee_attack, resolve_fire_action
from jaxcom.mechanics.explosives import _detonate_he_at, check_proximity_mine_trigger
from jaxcom.mechanics.lighting import compute_effective_shade_from_state
from jaxcom.mechanics.medikit import apply_medikit_mode, MEDIKIT_MODE_HEAL
from jaxcom.mechanics.explosives import THROW_ITEM_HE
from jaxcom.bots.brutal_ai import brutal_ai_grenade_throwback_action


def test_cross_flag_explosion_wounds_melee_damage_delayed_c4_carried_body_and_lighting():
    """Verify Batch 14 cross-flag OpenXcom fixes on hand-built states."""
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2)
    params = EnvParams(
        rules=rules,
        asymmetric_mode=True,
        world_shade=15,
        enable_fow=True,
        enable_grenades=True,
        enable_destructible_cover=True,
        enable_fire=True,
        enable_melee=True,
        enable_medikit=True,
        enable_proximity_mines=True,
        enable_unconscious_wakeup=True,
        enable_unit_ignition=True,
        enable_panic_actions=True,
        enable_fuse_delay=False,  # Deliberately OFF to verify delayed C4 still detonates!
        enable_exact_accuracy=True,
        enable_exact_damage_types=True,
        enable_exact_unconscious=True,
        enable_exact_zombification=True,
        enable_exact_melee=True,
        enable_exact_medikit=True,
        enable_exact_terrain_armor=True,
        enable_exact_aoe_weapons=True,
        enable_under_armor=True,
        enable_fire_light=True,
        enable_ground_loot=True,
        enable_mind_probe_and_c4=True,
        enable_carry_and_unload=True,
        enable_officer_morale_and_full_panic=True,
    )
    _, st0 = env.reset(jax.random.PRNGKey(0), params)
    open_t = jnp.full((12, 12), TILE_OPEN, dtype=jnp.uint8)
    zero_thp = jnp.zeros((12, 12), dtype=jnp.int16)

    # 1. BattleUnit.cpp:1203-1211: Surviving woundable X-COM soldier hit by HE grenade takes fatal wounds & wound morale loss,
    #    while alien (alienBleeding=false, BattleUnit.cpp:2535) takes 0 fatal wounds!
    st_he = st0.replace(
        terrain=open_t,
        terrain_hp=zero_thp,
        unit_pos=jnp.array([[5, 5], [1, 1], [5, 6], [10, 10]], dtype=jnp.int32),
        unit_alive=jnp.array([True, True, True, True]),
        unit_hp=jnp.array([120, 60, 120, 60], dtype=jnp.int32),
        unit_max_hp=jnp.array([120, 60, 120, 60], dtype=jnp.int32),
        unit_under_armor=jnp.array([2, 2, 2, 2], dtype=jnp.int32),
        unit_armor_id=jnp.array([ARMOR_NONE, ARMOR_NONE, ARMOR_NONE, ARMOR_NONE], dtype=jnp.int8),
        unit_wounds=jnp.zeros((4,), dtype=jnp.int32),
        unit_body_wounds=jnp.zeros((4, 6), dtype=jnp.int32),
        unit_morale=jnp.array([100, 100, 100, 100], dtype=jnp.int32),
        unit_damaged_this_turn=jnp.zeros((4,), dtype=jnp.bool_),
    )
    # Run across several RNG keys to guarantee at least one fatal wound trigger on soldier 0 (net_dmg >> 10)
    wounded_soldier = False
    for seed in range(5):
        s_b, _, _, _, _ = _detonate_he_at(
            st_he.replace(rng=jax.random.PRNGKey(seed + 10)),
            params,
            jnp.int32(1),
            jnp.array([5, 5], dtype=jnp.int32),
        )
        assert int(s_b.unit_wounds[2]) == 0, "Alien must NOT take fatal wounds under vanilla alienBleeding=false"
        assert bool(s_b.unit_damaged_this_turn[0]), "HE blast must mark unit_damaged_this_turn"
        if int(s_b.unit_wounds[0]) > 0:
            wounded_soldier = True
            assert int(s_b.unit_body_wounds[0, BODYPART_TORSO]) == int(s_b.unit_wounds[0])
            assert int(s_b.unit_morale[0]) < 100, "Fatal wound must deduct wound morale"
    assert wounded_soldier, "HE blast (BattleUnit.cpp:1203-1211) must inflict fatal wounds on surviving soldier"

    # 2. MeleeAttackBState.cpp:240-241 & BattleUnit.cpp:1196-1215:
    #    (a) Chryssalid melee against a Sectoid (non-human) deals normal melee damage & does NOT zombify it!
    #    (b) Alien melee against a human soldier degrades armor, deals collateral stun, & inflicts morale loss!
    st_mel = st0.replace(
        terrain=open_t,
        terrain_hp=zero_thp,
        unit_pos=jnp.array([[5, 5], [1, 1], [5, 6], [10, 10]], dtype=jnp.int32),
        unit_alive=jnp.array([True, True, True, True]),
        unit_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_orig_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_species=jnp.array([SPECIES_SECTOID, SPECIES_SOLDIER, SPECIES_CHRYSSALID, SPECIES_MUTON], dtype=jnp.int8),
        unit_hp=jnp.array([180, 180, 96, 125], dtype=jnp.int32),
        unit_max_hp=jnp.array([180, 180, 96, 125], dtype=jnp.int32),
        unit_armor=jnp.full((4, 4), 20, dtype=jnp.int32),
        unit_armor_id=jnp.array([ARMOR_NONE, ARMOR_NONE, ARMOR_NONE, ARMOR_NONE], dtype=jnp.int8),
        unit_tu=jnp.array([60, 60, 110, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 110, 60], dtype=jnp.int32),
        unit_morale=jnp.array([100, 100, 100, 100], dtype=jnp.int32),
        unit_wounds=jnp.zeros((4,), dtype=jnp.int32),
        unit_body_wounds=jnp.zeros((4, 6), dtype=jnp.int32),
    )
    hit_sectoid = False
    for seed in range(10):
        s_m, dmg_m, _ = resolve_melee_attack(
            st_mel.replace(rng=jax.random.PRNGKey(seed + 100)),
            params,
            jnp.int32(2),  # Chryssalid
            jnp.int32(0),  # Sectoid target (NOT human!)
            jnp.bool_(False),
        )
        if int(dmg_m) > 0:
            hit_sectoid = True
            assert int(s_m.unit_species[0]) == SPECIES_SECTOID, "Chryssalid must NOT zombify non-human aliens!"
            assert int(jnp.min(s_m.unit_armor[0])) < 20, "Alien DT_MELEE must degrade target armor!"
            assert int(s_m.unit_morale[0]) < 100, "Alien DT_MELEE hit must reduce victim morale!"
            break
    assert hit_sectoid

    # 3. Delayed C4 (fuse_turns=1) detonates at end-of-turn with full 110 power (breaching armor-40 UFO wall)
    #    even when enable_fuse_delay=False!
    t_wall = open_t.at[5, 7].set(TILE_FULL_WALL)
    thp_wall = zero_thp.at[5, 7].set(jnp.int16(40))  # 110 >= 2*40 breaches, 50 < 2*40 would NOT!
    st_c4 = st0.replace(
        terrain=t_wall,
        terrain_hp=thp_wall,
        active_team=jnp.int32(0),
        unit_pos=jnp.array([[5, 4], [1, 1], [10, 10], [11, 11]], dtype=jnp.int32),
        unit_alive=jnp.array([True, True, True, True]),
        unit_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_c4_count=jnp.array([1, 0, 0, 0], dtype=jnp.int8),
        ground_grenade_timer=jnp.full((12, 12), -1, dtype=jnp.int8),
        ground_grenade_owner=jnp.full((12, 12), -1, dtype=jnp.int8),
    )
    _, st_c4_arm, _, _, _ = env.step_c4_throw(
        jax.random.PRNGKey(7), st_c4, jnp.int32(0), jnp.array([5, 6], dtype=jnp.int32), jnp.int32(1), params
    )
    assert int(st_c4_arm.ground_grenade_timer[5, 6]) == 1
    assert int(st_c4_arm.ground_grenade_owner[5, 6]) == 2, "Delayed C4 encodes owner as team + 2"
    end_turn_jit = jax.jit(lambda s: env._apply_end_turn(s, params))
    # End turn 1: timer decrements 1 -> 0 (still intact)
    st_c4_t1, _ = end_turn_jit(st_c4_arm)
    assert int(st_c4_t1.ground_grenade_timer[5, 6]) == 0
    assert int(st_c4_t1.terrain[5, 7]) == TILE_FULL_WALL
    # End turn 2: timer == 0 detonates with C4_POWER=110 -> breaches armor-40 wall!
    st_c4_t2, _ = end_turn_jit(st_c4_t1)
    assert int(st_c4_t2.ground_grenade_timer[5, 6]) == -1
    assert int(st_c4_t2.terrain[5, 7]) != TILE_FULL_WALL, "Delayed C4 must detonate at 110 power and breach armor-40 wall!"

    # 4. Carried unconscious body is protected from ground-tile HE body-destruction (TileEngine.cpp:1346-1356),
    #    while uncarried unconscious body on blast tile IS killed!
    st_cb = st0.replace(
        terrain=open_t,
        terrain_hp=zero_thp,
        unit_pos=jnp.array([[5, 5], [5, 5], [5, 6], [10, 10]], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, False, True]),
        unit_unconscious=jnp.array([False, True, True, False]),
        unit_hp=jnp.array([150, 30, 30, 60], dtype=jnp.int32),
        unit_under_armor=jnp.array([80, 2, 2, 2], dtype=jnp.int32),
        unit_armor_id=jnp.array([ARMOR_POWER_SUIT, ARMOR_NONE, ARMOR_NONE, ARMOR_NONE], dtype=jnp.int8),
        unit_carrying_body=jnp.array([1, -1, -1, -1], dtype=jnp.int8),  # unit 0 carries unconscious unit 1; unit 2 lies on ground
    )
    st_cb_after, _, _, _, _ = _detonate_he_at(st_cb, params, jnp.int32(1), jnp.array([5, 5], dtype=jnp.int32))
    assert bool(st_cb_after.unit_unconscious[1]), "Carried unconscious body must NOT be destroyed by ground-tile HE"
    assert not bool(st_cb_after.unit_unconscious[2]) and int(st_cb_after.unit_hp[2]) == 0, "Uncarried body on ground MUST die to HE"

    # 5. Prox mine destroys ground weapons on blasted tile (TileEngine.cpp:1349-1355) & Zombie KO hatches Chryssalid!
    st_pm = st0.replace(
        terrain=open_t,
        terrain_hp=zero_thp,
        unit_pos=jnp.array([[5, 5], [1, 1], [5, 6], [10, 10]], dtype=jnp.int32),
        unit_alive=jnp.array([True, True, True, True]),
        unit_species=jnp.array([SPECIES_SOLDIER, SPECIES_SOLDIER, SPECIES_ZOMBIE, SPECIES_SECTOID], dtype=jnp.int8),
        unit_armor_id=jnp.array([ARMOR_POWER_SUIT, ARMOR_NONE, ARMOR_ZOMBIE, ARMOR_NONE], dtype=jnp.int8),
        unit_under_armor=jnp.array([80, 2, 4, 2], dtype=jnp.int32),
        unit_hp=jnp.array([100, 40, 84, 40], dtype=jnp.int32),
        unit_stun=jnp.array([0, 0, 83, 0], dtype=jnp.int32),  # 1 collateral stun KOs Zombie -> non-capturable insta-kill -> hatch!
        prox_mine=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 6].set(jnp.int8(0)),
        ground_weapon_id=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 6].set(jnp.int8(WEAPON_HEAVY_PLASMA)),
        ground_weapon_ammo=jnp.zeros((12, 12), dtype=jnp.int16).at[5, 6].set(jnp.int16(35)),
    )
    st_pm_after, _, _ = check_proximity_mine_trigger(st_pm, params, jnp.int32(0), act=True)
    assert int(st_pm_after.ground_weapon_id[5, 6]) == -1, "Prox mine (eff_power > 20) must destroy ground weapon!"
    assert int(st_pm_after.unit_species[2]) == SPECIES_CHRYSSALID, "Stun-KO'd Zombie is non-capturable and MUST hatch Chryssalid!"
    assert bool(st_pm_after.unit_alive[2])

    # 6. TileEngine.cpp:183: Unconscious unit on fire still emits fire light (power=15) at midnight!
    st_fl = st0.replace(
        terrain=open_t,
        fire=jnp.zeros((12, 12), dtype=jnp.uint8),
        light_map=jnp.zeros((12, 12), dtype=jnp.int16),
        unit_pos=jnp.array([[6, 6], [1, 1], [10, 10], [11, 11]], dtype=jnp.int32),
        unit_alive=jnp.array([False, True, True, True]),
        unit_unconscious=jnp.array([True, False, False, False]),
        unit_fire_turns=jnp.array([3, 0, 0, 0], dtype=jnp.int8),
    )
    sh_fl = compute_effective_shade_from_state(st_fl, params)
    assert int(sh_fl[6, 6]) == 0, "Burning unconscious unit must illuminate its tile (eff_shade == 0)"
    assert int(sh_fl[6, 10]) == 4, "Fire light falloff at dist 4 should be shade 15 - (15 - 4) = 4"

    # 7. ActionMenuState.cpp:237: Medikit must NOT heal a dead (hp==0, ~alive, ~unconscious) unit!
    st_md = st0.replace(
        unit_pos=jnp.array([[5, 5], [5, 6], [10, 10], [11, 11]], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, True]),
        unit_unconscious=jnp.array([False, False, False, False]),
        unit_hp=jnp.array([40, 0, 40, 40], dtype=jnp.int32),
        unit_wounds=jnp.array([0, 2, 0, 0], dtype=jnp.int32),
        unit_medikit=jnp.array([10, 0, 0, 0], dtype=jnp.int32),
        unit_medikit_charges=jnp.array([[10, 10, 10], [0, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=jnp.int32),
    )
    st_md_after = apply_medikit_mode(st_md, params, jnp.int32(0), jnp.int32(1), jnp.int32(MEDIKIT_MODE_HEAL))
    assert int(st_md_after.unit_hp[1]) == 0, "Medikit must NOT resurrect/heal a dead unit!"
    assert int(st_md_after.unit_medikit_charges[0, 0]) == 10, "Medikit must NOT burn charge on dead unit!"


def test_grenade_throwback_pickup_25pct_throw_and_brutal_ai():
    """Verify OpenXcom live grenade pickup (8 TU) & 25%-TU throwback + Xilmi AIModule.cpp:6330-6343."""
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2)
    params = EnvParams(
        rules=rules,
        enable_fow=True,
        enable_grenades=True,
        enable_grenade_prime_tu=True,
        enable_exact_accuracy=True,
        enable_throw_arc_block=True,
        enable_psi_modes_and_grenade_fuse=True,
        enable_grenade_throwback=True,
    )
    _, st0 = env.reset(jax.random.PRNGKey(21), params)
    open_t = jnp.full((12, 12), TILE_OPEN, dtype=jnp.uint8)
    vis_all = jnp.ones((2, 12, 12), dtype=jnp.bool_)

    # Enemy threw a live 1-turn fuse grenade right at soldier 0's feet (5, 5); enemy stands 4 tiles away at (5, 9)!
    # Soldier 0 has 0 HE grenades, 40 TU (enough for 8 TU pickup + 15 TU 25%-throw, NOT enough for 45 TU 75%-prime+throw!)
    st = st0.replace(
        terrain=open_t,
        visible=vis_all,
        active_team=jnp.int32(0),
        unit_pos=jnp.array([[5, 5], [1, 1], [5, 9], [11, 11]], dtype=jnp.int32),
        unit_alive=jnp.array([True, True, True, True]),
        unit_tu=jnp.array([40, 60, 60, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_he_grenades=jnp.array([0, 0, 0, 0], dtype=jnp.int32),
        unit_offhand_occupied=jnp.array([False, False, False, False]),
        ground_grenade_timer=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 5].set(jnp.int8(1)),
        ground_grenade_owner=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 5].set(jnp.int8(1)),
    )

    # 1. Brutal AI (AIModule.cpp:6330-6343 tryToPickUpGrenade) decides to scoop and throw it right back at enemy (5, 9)!
    should_tb, tb_tgt = brutal_ai_grenade_throwback_action(env, st, params, jnp.int32(0))
    assert bool(should_tb), "Brutal AI must scoop live primed grenade at feet when TU >= 8 + 25%"
    assert abs(int(tb_tgt[0]) - 5) <= 2 and abs(int(tb_tgt[1]) - 9) <= 2, f"Expected throwback near enemy (5,9), got {tb_tgt}"

    # 2. Execute step_pickup_grenade: costs 8 TU, clears ground timer, sets unit_primed_grenade=1, offhand=True, he_grenades=1
    _, st_picked, _, _, info_p = env.step_pickup_grenade(jax.random.PRNGKey(22), st, jnp.int32(0), params)
    assert bool(info_p["legal"])
    assert int(st_picked.unit_tu[0]) == 32, "Pickup must cost 8 TU (40 -> 32)"
    assert int(st_picked.ground_grenade_timer[5, 5]) == -1, "Ground tile grenade must be cleared"
    assert int(st_picked.unit_primed_grenade[0]) == 1, "Remaining fuse (1) must be preserved in hand"
    assert int(st_picked.unit_he_grenades[0]) == 1
    assert bool(st_picked.unit_offhand_occupied[0]), "Held primed grenade must occupy off-hand (-20% 2H acc)"

    # 3. Immediately throw it back via step_throw_tile for ONLY 25% TU (15 TU, NOT 75% = 45 TU)!
    _, st_thrown, _, _, info_t = env.step_throw_tile(
        jax.random.PRNGKey(23), st_picked, jnp.int32(0), tb_tgt, jnp.int32(THROW_ITEM_HE), jnp.int32(0), params
    )
    assert bool(info_t["legal"])
    assert int(st_thrown.unit_tu[0]) == 17, f"Pre-primed throwback must cost 15 TU (32 -> 17), got {int(st_thrown.unit_tu[0])}"
    assert int(st_thrown.unit_primed_grenade[0]) == -1
    assert not bool(st_thrown.unit_offhand_occupied[0])
    assert int(st_thrown.ground_grenade_timer[int(tb_tgt[0]), int(tb_tgt[1])]) == 1, "Original fuse=1 must carry over onto thrown target!"
    assert int(st_thrown.ground_grenade_owner[int(tb_tgt[0]), int(tb_tgt[1])]) == 0, "Owner must now be thrower's team (0)"

    # 4. When TU < 8 + 15, Brutal AI refuses to scoop (would die holding hot grenade!)
    st_low_tu = st.replace(unit_tu=jnp.array([15, 60, 60, 60], dtype=jnp.int32))
    should_tb_low, _ = brutal_ai_grenade_throwback_action(env, st_low_tu, params, jnp.int32(0))
    assert not bool(should_tb_low), "Brutal AI must NOT pick up live grenade without enough TU to throw it!"

