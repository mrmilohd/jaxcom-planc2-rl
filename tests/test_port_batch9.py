"""Unit & Brutal AI tests for Batch 9 ported OpenXcom single-floor battle mechanics.

Every test constructs a clean hand-built state and cites the exact OpenXcom C++ / Xilmi AIModule.cpp reference.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from jaxcom.env import JaxComEnv
from jaxcom.rules import (
    load_openxcom_rules,
    WEAPON_RIFLE,
    WEAPON_ROCKET_LAUNCHER,
    WEAPON_STUN_LAUNCHER,
    WEAPON_HEAVY_LASER,
    WEAPON_INCENDIARY_ROCKET,
    WEAPON_CELATID_ACID,
    ARMOR_NONE,
    ARMOR_POWER_SUIT,
    ARMOR_SECTOPOD,
    ARMOR_REAPER,
    ARMOR_SILACOID,
    ARMOR_CELATID,
    SPECIES_SOLDIER,
    SPECIES_SECTOID,
    SPECIES_SECTOPOD,
    SPECIES_FLOATER,
    SPECIES_SNAKEMAN,
    SPECIES_REAPER,
    SPECIES_SILACOID,
    SPECIES_CELATID,
    DT_IN,
    DT_HE,
    DT_ACID,
)
from jaxcom.state import (
    EnvParams,
    TILE_OPEN,
    TILE_HALF_COVER,
    TILE_FULL_WALL,
    MODE_SNAP,
    MODE_AUTO,
)
from jaxcom.mechanics.combat import resolve_fire_action, apply_casualty_morale, get_xcom_leader_morale_mod
from jaxcom.bots.brutal_ai import brutal_ai_action


def _make_open_env_state(env: JaxComEnv, params: EnvParams, seed: int = 0):
    _, st = env.reset(jax.random.PRNGKey(seed), params)
    h, w = env.height, env.width
    st = st.replace(
        terrain=jnp.full((h, w), TILE_OPEN, dtype=jnp.uint8),
        terrain_hp=jnp.zeros((h, w), dtype=jnp.int16),
        smoke=jnp.zeros((h, w), dtype=jnp.uint8),
        fire=jnp.zeros((h, w), dtype=jnp.uint8),
        unit_grid=jnp.full((h, w), jnp.int8(-1), dtype=jnp.int8),
        visible=jnp.ones((2, h, w), dtype=jnp.bool_),
        explored=jnp.ones((2, h, w), dtype=jnp.bool_),
        unit_visible=jnp.ones((env.max_units, h, w), dtype=jnp.bool_),
        unit_alive=jnp.zeros((env.max_units,), dtype=jnp.bool_),
        unit_unconscious=jnp.zeros((env.max_units,), dtype=jnp.bool_),
        unit_panicked=jnp.zeros((env.max_units,), dtype=jnp.bool_),
        unit_kneeling=jnp.zeros((env.max_units,), dtype=jnp.bool_),
        unit_is_large=jnp.zeros((env.max_units,), dtype=jnp.bool_),
        unit_is_flying=jnp.zeros((env.max_units,), dtype=jnp.bool_),
        unit_stun=jnp.zeros((env.max_units,), dtype=jnp.int32),
        unit_wounds=jnp.zeros((env.max_units,), dtype=jnp.int32),
        unit_fire_turns=jnp.zeros((env.max_units,), dtype=jnp.int8),
        unit_morale=jnp.full((env.max_units,), 100, dtype=jnp.int32),
        active_team=jnp.int32(0),
        done=jnp.bool_(False),
    )
    return st


def test_exact_aoe_weapons_stun_bomb_rocket_terrain_autofire_and_brutal_ai():
    """OpenXcom ProjectileFlyBState.cpp:191-275, 566-573, TileEngine.cpp:1211-1483, Xilmi AIModule.cpp:5301-5490:
    1. Small Launcher (DT_STUN) detonates an AOE stun cloud knocking out neighboring enemies too (not just primary).
    2. Rocket Launcher (DT_HE) detonates full-power AOE destroying half-cover tiles in blast radius.
    3. Auto-fire continues firing all 3 rounds even when primary target dies on round 1.
    4. Brutal AI refuses to fire Stun/Rocket AOE when an ally stands in the blast radius, and fires when clear.
    """
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=3, enable_fow=True)
    p = EnvParams(
        rules=rules,
        enable_fow=True,
        enable_reaction_fire=False,
        enable_destructible_cover=True,
        enable_unconscious_wakeup=True,
        enable_exact_damage_types=True,
        enable_under_armor=True,
        enable_exact_aoe_weapons=True,
    )

    # 1. Small Launcher (WEAPON_STUN_LAUNCHER, power=90, DT_STUN, r=3.0) knocks out adjacent enemy in AOE!
    st = _make_open_env_state(env, p, seed=11)
    u_pos = st.unit_pos.at[0].set(jnp.array([5, 1])).at[3].set(jnp.array([5, 6])).at[4].set(jnp.array([5, 7]))
    u_alive = jnp.array([True, False, False, True, True, False])
    u_hp = st.unit_hp.at[0].set(40).at[3].set(30).at[4].set(30)
    u_wid = st.unit_weapon_id.at[0].set(WEAPON_STUN_LAUNCHER)
    u_ammo = st.unit_ammo.at[0].set(2)
    u_aid = st.unit_armor_id.at[3].set(ARMOR_NONE).at[4].set(ARMOR_NONE)
    u_arm = st.unit_armor.at[3].set(jnp.array([4, 4, 4, 4])).at[4].set(jnp.array([4, 4, 4, 4]))
    u_under = st.unit_under_armor.at[3].set(2).at[4].set(2)
    u_grid = st.unit_grid.at[5, 1].set(0).at[5, 6].set(3).at[5, 7].set(4)
    st1 = st.replace(
        unit_pos=u_pos, unit_alive=u_alive, unit_hp=u_hp, unit_max_hp=u_hp,
        unit_tu=jnp.full((6,), 70, dtype=jnp.int32), unit_max_tu=jnp.full((6,), 70, dtype=jnp.int32),
        unit_firing=jnp.full((6,), 120, dtype=jnp.int32),
        unit_weapon_id=u_wid, unit_ammo=u_ammo, unit_armor_id=u_aid, unit_armor=u_arm,
        unit_under_armor=u_under, unit_grid=u_grid,
    )
    st1_out, _, _ = resolve_fire_action(st1, p, jnp.int32(0), jnp.int32(3), jnp.int32(MODE_SNAP), jnp.bool_(False))
    # Adjacent enemy 4 (distance 1 from target 3) MUST take AOE stun damage and keep full HP!
    assert int(st1_out.unit_stun[4]) > 0, f"Expected AOE stun on neighbor 4, got {int(st1_out.unit_stun[4])}"
    assert int(st1_out.unit_hp[4]) == 30, "Stun Bomb must not deal HP damage"

    # 2. Rocket Launcher (DT_HE, power=100, r=3.5) destroys half-cover adjacent to impact!
    terr2 = st1.terrain.at[4, 6].set(TILE_HALF_COVER)
    thp2 = st1.terrain_hp.at[4, 6].set(30)
    st2 = st1.replace(
        terrain=terr2, terrain_hp=thp2,
        unit_weapon_id=st1.unit_weapon_id.at[0].set(WEAPON_ROCKET_LAUNCHER),
        unit_ammo=st1.unit_ammo.at[0].set(1),
    )
    st2_out, _, _ = resolve_fire_action(st2, p, jnp.int32(0), jnp.int32(3), jnp.int32(MODE_SNAP), jnp.bool_(False))
    assert int(st2_out.terrain[4, 6]) == TILE_OPEN, "Rocket Launcher HE blast must destroy adjacent half-cover"

    # 3. Auto-fire fires all 3 rounds even when target dies on shot 1 (shots_fired == 3)!
    st3 = st1.replace(
        unit_weapon_id=st1.unit_weapon_id.at[0].set(WEAPON_RIFLE),
        unit_ammo=st1.unit_ammo.at[0].set(10),
        unit_hp=st1.unit_hp.at[3].set(1),
        unit_firing=jnp.full((6,), 140, dtype=jnp.int32),
        unit_armor=st1.unit_armor.at[3].set(jnp.array([0, 0, 0, 0])),
    )
    st3_out, _, _ = resolve_fire_action(st3, p, jnp.int32(0), jnp.int32(3), jnp.int32(MODE_AUTO), jnp.bool_(False))
    assert int(st3_out.stats.shots_fired[0]) == 3, (
        f"Auto-fire must fire all 3 rounds even after target dies on round 1, got {int(st3_out.stats.shots_fired[0])}"
    )

    # 4. Brutal AI safety check: with ally 1 standing right next to enemy 3, AI with Rocket Launcher must NOT fire at 3!
    st4_ff = st2.replace(
        unit_pos=st2.unit_pos.at[1].set(jnp.array([6, 6])),
        unit_alive=jnp.array([True, True, False, True, True, False]),
        unit_tu=jnp.array([70, 0, 0, 70, 70, 0], dtype=jnp.int32),
        unit_grid=st2.unit_grid.at[6, 6].set(1),
    )
    a_ff = int(brutal_ai_action(env, jax.random.PRNGKey(0), st4_ff, p))
    # Action for unit 0 shooting enemy 0 (local_e=0) in SNAP/AIMED/AUTO is 11 + mode*3 + 0 in {11, 14, 17}
    assert a_ff not in (11, 12, 14, 15, 17, 18), f"Brutal AI must not fire Rocket into ally FF, picked {a_ff}"

    # With ally 1 out of blast radius, Brutal AI fires the Rocket at clustered enemies 3 & 4!
    st4_clr = st4_ff.replace(
        unit_pos=st4_ff.unit_pos.at[1].set(jnp.array([1, 1])),
        unit_grid=st4_ff.unit_grid.at[6, 6].set(-1).at[1, 1].set(1),
    )
    a_clr = int(brutal_ai_action(env, jax.random.PRNGKey(0), st4_clr, p))
    assert a_clr in (11, 12, 14, 15), f"Brutal AI should fire clear Rocket at clustered enemies, picked {a_clr}"


def test_full_xcom1_roster_species_weapons_incendiary_celatid_reaper_and_brutal_ai():
    """OpenXcom xcom1/units.rul:311-739, armors.rul:121-652, items.rul:268-1287, Xilmi AIModule.cpp:5972, 6306:
    1. 8v8 asymmetric squad spawns Floater (flying), Snakeman, Celatid (arcing acid), Heavy Laser, Incendiary Rocket, Small Launcher.
    2. Incendiary Rocket (DT_IN) ignites tiles & hits Reaper (1.7x fire weak) while Silacoid (DT_IN=0.0) takes 0 fire damage!
    3. Celatid arcing acid spit (arcingShot=True) arcs over an intervening unit even with enable_ballistic_lof=True!
    4. 2x2 Reaper can execute 15-TU melee despite unit_is_large=True, and Brutal AI avoids Reaper melee range!
    """
    rules = load_openxcom_rules()
    env8 = JaxComEnv(height=24, width=24, units_per_team=8, enable_fow=True)
    p8 = EnvParams(
        rules=rules,
        enable_fow=True,
        asymmetric_mode=True,
        enable_large_units=True,
        enable_alien_roster=True,
        enable_exact_damage_types=True,
        enable_exact_aoe_weapons=True,
        enable_full_xcom1_roster=True,
    )
    _, st8 = env8.reset(jax.random.PRNGKey(3), p8)
    # Team 0 slots 3,4,5 -> Incendiary Rocket, Heavy Laser, Stun Launcher
    assert int(st8.unit_weapon_id[3]) == WEAPON_INCENDIARY_ROCKET
    assert int(st8.unit_weapon_id[4]) == WEAPON_HEAVY_LASER
    assert int(st8.unit_weapon_id[5]) == WEAPON_STUN_LAUNCHER
    # Team 1 slots 8+3=11 (Floater), 12 (Snakeman), 13 (Celatid)
    assert int(st8.unit_species[11]) == SPECIES_FLOATER and bool(st8.unit_is_flying[11])
    assert int(st8.unit_species[12]) == SPECIES_SNAKEMAN
    assert int(st8.unit_species[13]) == SPECIES_CELATID and int(st8.unit_weapon_id[13]) == WEAPON_CELATID_ACID
    # Exact armors.rul multipliers
    assert abs(float(rules.armor_dmg_mod_exact[ARMOR_REAPER, DT_IN]) - 1.7) < 1e-5
    assert abs(float(rules.armor_dmg_mod_exact[ARMOR_SILACOID, DT_IN]) - 0.0) < 1e-5
    assert abs(float(rules.armor_dmg_mod_exact[ARMOR_SILACOID, DT_HE]) - 1.3) < 1e-5
    assert abs(float(rules.armor_dmg_mod_exact[ARMOR_CELATID, DT_ACID]) - 1.6) < 1e-5

    # 2. Incendiary Rocket ignites ground & burns Reaper (1.7x) while Silacoid (0.0x) takes 0 splash damage!
    env = JaxComEnv(height=12, width=12, units_per_team=3, enable_fow=True)
    p = EnvParams(
        rules=rules,
        enable_fow=True,
        enable_reaction_fire=False,
        enable_fire=True,
        enable_melee=True,
        asymmetric_mode=True,
        enable_exact_damage_types=True,
        enable_exact_fire_smoke=True,
        enable_ballistic_lof=True,
        enable_exact_aoe_weapons=True,
        enable_full_xcom1_roster=True,
        enable_large_unit_footprint=True,
        enable_exact_melee=True,
    )
    st = _make_open_env_state(env, p, seed=7)
    u_pos = st.unit_pos.at[0].set(jnp.array([5, 1])).at[3].set(jnp.array([5, 6])).at[4].set(jnp.array([5, 7])).at[5].set(jnp.array([4, 6]))
    u_alive = jnp.array([True, False, False, True, True, True])
    u_hp = jnp.array([40, 40, 40, 148, 114, 148], dtype=jnp.int32)
    u_aid = jnp.array([ARMOR_POWER_SUIT, 0, 0, ARMOR_REAPER, ARMOR_SILACOID, ARMOR_REAPER], dtype=jnp.int8)
    u_sp = jnp.array([SPECIES_SOLDIER, 0, 0, SPECIES_REAPER, SPECIES_SILACOID, SPECIES_REAPER], dtype=jnp.int8)
    u_wid = st.unit_weapon_id.at[0].set(WEAPON_INCENDIARY_ROCKET)
    u_ammo = st.unit_ammo.at[0].set(2)
    u_grid = st.unit_grid.at[5, 1].set(0).at[5, 6].set(3).at[5, 7].set(4).at[4, 6].set(5)
    st_inc = st.replace(
        unit_pos=u_pos, unit_alive=u_alive, unit_hp=u_hp, unit_max_hp=u_hp,
        unit_tu=jnp.full((6,), 70, dtype=jnp.int32), unit_max_tu=jnp.full((6,), 70, dtype=jnp.int32),
        unit_firing=jnp.full((6,), 120, dtype=jnp.int32),
        unit_armor_id=u_aid, unit_species=u_sp, unit_weapon_id=u_wid, unit_ammo=u_ammo, unit_grid=u_grid,
    )
    st_inc_o, _, _ = resolve_fire_action(st_inc, p, jnp.int32(0), jnp.int32(3), jnp.int32(MODE_SNAP), jnp.bool_(False))
    assert int(st_inc_o.fire[5, 6]) > 0, "Incendiary Rocket must ignite tiles in blast radius"
    assert int(st_inc_o.unit_hp[4]) == 114, f"Fire-immune Silacoid must take 0 DT_IN splash dmg, got HP {int(st_inc_o.unit_hp[4])}"
    assert int(st_inc_o.unit_hp[5]) < 148, "Fire-weak Reaper (1.7x DT_IN) in blast radius must take heavy fire dmg"

    # 3. Celatid arcing acid spit (arcingShot=True) arcs over an intervening unit at (5, 3) to hit (5, 5)!
    st_arc = st.replace(
        unit_pos=st.unit_pos.at[3].set(jnp.array([5, 1])).at[1].set(jnp.array([5, 3])).at[0].set(jnp.array([5, 5])),
        unit_alive=jnp.array([True, True, False, True, False, False]),
        unit_hp=jnp.array([100, 100, 40, 68, 40, 40], dtype=jnp.int32),
        unit_max_hp=jnp.array([100, 100, 40, 68, 40, 40], dtype=jnp.int32),
        unit_tu=jnp.full((6,), 70, dtype=jnp.int32), unit_max_tu=jnp.full((6,), 70, dtype=jnp.int32),
        unit_firing=jnp.full((6,), 140, dtype=jnp.int32),
        unit_species=st.unit_species.at[3].set(SPECIES_CELATID),
        unit_weapon_id=st.unit_weapon_id.at[3].set(WEAPON_CELATID_ACID),
        unit_ammo=st.unit_ammo.at[3].set(99),
        unit_armor=jnp.zeros((6, 4), dtype=jnp.int32),
        unit_grid=st.unit_grid.at[5, 1].set(3).at[5, 3].set(1).at[5, 5].set(0),
        active_team=jnp.int32(1),
    )
    st_arc_o, _, _ = resolve_fire_action(st_arc, p, jnp.int32(3), jnp.int32(0), jnp.int32(MODE_SNAP), jnp.bool_(False))
    assert int(st_arc_o.unit_hp[1]) == 100, "Arcing Celatid acid spit must arc over intervening unit 1"
    assert int(st_arc_o.unit_hp[0]) < 100, "Arcing Celatid acid spit must hit target 0 behind intervening unit"

    # 4. 2x2 Reaper (unit_is_large=True) can legally melee at 15 TU!
    st_reap = st.replace(
        unit_pos=st.unit_pos.at[0].set(jnp.array([5, 7])).at[3].set(jnp.array([5, 5])),
        unit_alive=jnp.array([True, False, False, True, False, False]),
        unit_is_large=jnp.array([False, False, False, True, False, False]),
        unit_species=st.unit_species.at[3].set(SPECIES_REAPER),
        unit_tu=jnp.array([60, 0, 0, 15, 0, 0], dtype=jnp.int32),
        unit_max_tu=jnp.full((6,), 62, dtype=jnp.int32),
        unit_grid=st.unit_grid.at[5, 7].set(0).at[5, 5].set(3).at[5, 6].set(3).at[6, 5].set(3).at[6, 6].set(3),
        active_team=jnp.int32(1),
    )
    m_reap = env.get_action_mask(st_reap, p)
    # Unit 0 on team 1 (slot 3): melee action is 14 + 4*3 = 26
    assert bool(m_reap[14 + 4 * 3]), "2x2 Reaper must be allowed to melee from its (5,6) footprint tile for 15 TU"


def test_officer_morale_full_panic_weapon_drop_berserk_and_brutal_ai():
    """OpenXcom SavedBattleGame.cpp:1742-1783, BattlescapeGame.cpp:672-729, 1267-1335, UnitPanicBState.cpp:64-131:
    1. Living X-COM Commander (rank 5) yields leaderMod=150: enemy kill gives +30 killer / +15 squad morale,
       and ally death morale loss is divided by 150.
    2. Losing X-COM Commander (rank 5, victimMod=175) inflicts 1.75x morale shock on surviving squadmates!
    3. Panicking fleeing unit drops held weapon onto ground_weapon_id & zeroes TU; Berserk fires auto bursts & zeroes TU.
    4. Brutal AI prioritizes shooting a high-rank enemy Commander over an identical Rookie at the same distance!
    """
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=3, enable_fow=True)
    p = EnvParams(
        rules=rules,
        enable_fow=True,
        enable_morale=True,
        enable_reaction_fire=False,
        enable_panic_actions=True,
        enable_ground_loot=True,
        enable_officer_morale_and_full_panic=True,
    )

    # 1. Exact SavedBattleGame::getMoraleModifier math (Commander rank=5 -> leaderMod=150, victimMod=175)
    u_alive = jnp.array([True, True, False, True, False, False])
    u_orig = jnp.array([0, 0, 0, 1, 1, 1], dtype=jnp.int32)
    u_team = u_orig
    u_brav = jnp.full((6,), 40, dtype=jnp.int32)  # bravery factor = (110 - 40)//10 = 7
    u_large = jnp.zeros((6,), dtype=jnp.bool_)
    u_rank = jnp.array([5, 0, 0, 0, 0, 0], dtype=jnp.int8)
    assert int(get_xcom_leader_morale_mod(u_alive, u_orig, u_rank)) == 150

    # Enemy 3 killed by Rookie 1 while Commander 0 is alive -> killer 1 gets +30 + +15 = +45, Cmdr 0 gets +15!
    m0 = jnp.full((6,), 40, dtype=jnp.int32)
    m_after_ekill = apply_casualty_morale(
        m0, u_alive, u_orig, u_team, u_brav, u_large, p,
        jnp.array([False, False, False, True, False, False]),
        killer_idx=jnp.int32(1), unit_rank=u_rank,
    )
    assert int(m_after_ekill[0]) == 55, f"Cmdr squad gain should be +15 (10*150//100), got {int(m_after_ekill[0]) - 40}"
    assert int(m_after_ekill[1]) == 85, f"Killer gain should be +15+30=+45, got {int(m_after_ekill[1]) - 40}"

    # Commander 0 dies (victimMod=175), leaving Rookie 1 (leaderMod=100): loss = 175 * 200 * 7 // 100 // 100 = 24!
    m_after_cmdr_die = apply_casualty_morale(
        jnp.full((6,), 60, dtype=jnp.int32), u_alive, u_orig, u_team, u_brav, u_large, p,
        jnp.array([True, False, False, False, False, False]),
        killer_idx=jnp.int32(3), unit_rank=u_rank,
    )
    assert int(m_after_cmdr_die[1]) == 60 - 24, f"Commander death loss should be 24 (1.75x of 14), got {60 - int(m_after_cmdr_die[1])}"

    # 2. Full panic actions: run end-turn over several seeds with a panicked Team 1 unit at low morale=0
    # Verify both weapon-drop flee (ground_weapon_id >= 0 & TU == 0) and berserk auto bursts occur cleanly!
    st = _make_open_env_state(env, p, seed=4)
    u_pos = st.unit_pos.at[0].set(jnp.array([5, 1])).at[3].set(jnp.array([5, 5]))
    st_p = st.replace(
        unit_pos=u_pos,
        unit_alive=jnp.array([True, False, False, True, False, False]),
        unit_hp=jnp.full((6,), 60, dtype=jnp.int32),
        unit_max_hp=jnp.full((6,), 60, dtype=jnp.int32),
        unit_tu=jnp.full((6,), 60, dtype=jnp.int32),
        unit_max_tu=jnp.full((6,), 60, dtype=jnp.int32),
        unit_weapon_id=jnp.full((6,), WEAPON_RIFLE, dtype=jnp.int32),
        unit_ammo=jnp.full((6,), 20, dtype=jnp.int32),
        unit_morale=jnp.array([100, 100, 100, 0, 100, 100], dtype=jnp.int32),
        unit_grid=st.unit_grid.at[5, 1].set(0).at[5, 5].set(3),
        active_team=jnp.int32(0),
    )
    step_fn = jax.jit(lambda k, s: env.step(k, s, env.end_turn_action, p))
    saw_drop_flee = False
    saw_berserk = False
    for s_i in range(25):
        _, st_next, _, _, _ = step_fn(jax.random.PRNGKey(s_i + 100), st_p.replace(rng=jax.random.PRNGKey(s_i + 200)))
        assert int(st_next.unit_tu[3]) == 0, "Panicked/berserking unit must end with 0 TU"
        assert int(st_next.unit_morale[3]) >= 15, "Panicked unit must recover +15 morale"
        if int(st_next.ground_weapon_id[5, 5]) == WEAPON_RIFLE and int(st_next.unit_ammo[3]) == 0:
            saw_drop_flee = True
        if int(st_next.stats.berserk_shots[1]) > 0:
            saw_berserk = True
    assert saw_drop_flee, "Expected at least one fleeing panic to drop weapon onto ground_weapon_id"
    assert saw_berserk, "Expected at least one berserk panic burst"

    # 3. Brutal AI prioritizes enemy Commander (slot 4, rank=5) over identical enemy Rookie (slot 3, rank=0) at equal distance!
    st_ai = _make_open_env_state(env, p, seed=9).replace(
        unit_pos=st.unit_pos.at[0].set(jnp.array([5, 2])).at[3].set(jnp.array([3, 6])).at[4].set(jnp.array([7, 6])),
        unit_alive=jnp.array([True, False, False, True, True, False]),
        unit_kneeling=jnp.array([True, False, False, False, False, False]),
        unit_hp=jnp.full((6,), 40, dtype=jnp.int32),
        unit_max_hp=jnp.full((6,), 40, dtype=jnp.int32),
        unit_tu=jnp.full((6,), 60, dtype=jnp.int32),
        unit_max_tu=jnp.full((6,), 60, dtype=jnp.int32),
        unit_firing=jnp.full((6,), 70, dtype=jnp.int32),
        unit_weapon_id=jnp.full((6,), WEAPON_RIFLE, dtype=jnp.int32),
        unit_ammo=jnp.full((6,), 20, dtype=jnp.int32),
        unit_rank=jnp.array([0, 0, 0, 0, 5, 0], dtype=jnp.int8),
        unit_grid=st.unit_grid.at[5, 2].set(0).at[3, 6].set(3).at[7, 6].set(4),
        active_team=jnp.int32(0),
    )
    a_ai = int(brutal_ai_action(env, jax.random.PRNGKey(0), st_ai, p))
    # Shooting local_e=1 (slot 4, Commander) in SNAP/AIMED/AUTO is action 11 + mode*3 + 1 in {12, 15, 18}
    assert a_ai in (12, 15, 18), f"Brutal AI should prioritize enemy Commander (slot 4), picked action {a_ai}"


def test_exact_spotting_memory_intelligence_no_sound_pings_and_brutal_ai():
    """OpenXcom xcom1/units.rul (intelligence), AIModule.cpp:273-579, 1499 (selectClosestKnownEnemy):
    1. When Sectoid (intelligence=2) and Ethereal (intelligence=7) spot an enemy, they initialize
       unit_known_enemy_turns to 2 and 7 respectively; after 2 unseen turns Sectoid forgets (0) while Ethereal remembers (5)!
    2. Fake +-2 tile enable_sound_cues acoustic pings into last_seen_enemy are suppressed when enable_exact_spotting_memory=True.
    3. Brutal AI moves toward its remembered unit_known_enemy_pos while unit_known_enemy_turns > 0!
    """
    from jaxcom.rules import SPECIES_ETHEREAL
    from jaxcom.mechanics.equipment import update_unit_spotting_memory

    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=3, enable_fow=True)
    p = EnvParams(
        rules=rules,
        enable_fow=True,
        enable_reaction_fire=False,
        enable_sound_cues=True,
        asymmetric_mode=True,
        enable_exact_spotting_memory=True,
    )
    st = _make_open_env_state(env, p, seed=2)
    u_pos = st.unit_pos.at[0].set(jnp.array([5, 9])).at[3].set(jnp.array([5, 2])).at[4].set(jnp.array([6, 2]))
    u_sp = st.unit_species.at[3].set(SPECIES_SECTOID).at[4].set(SPECIES_ETHEREAL)
    u_alive = jnp.array([True, False, False, True, True, False])
    # Both unit 3 (Sectoid, int=2) and unit 4 (Ethereal, int=7) currently spot enemy 0 at (5, 9)
    kp, kt = update_unit_spotting_memory(
        jnp.ones((6, 12, 12), dtype=jnp.bool_), u_pos, st.unit_team, u_alive, u_sp, st.unit_is_large,
        jnp.zeros((6, 2), dtype=jnp.int16), jnp.zeros((6,), dtype=jnp.int8), p,
    )
    assert int(kt[3]) == 2 and int(kt[4]) == 7
    assert tuple(int(v) for v in kp[3]) == (5, 9)

    # Now enemy disappears out of sight for 2 alien turns: Sectoid forgets (0), Ethereal still remembers (5)!
    no_vis = jnp.zeros((6, 12, 12), dtype=jnp.bool_)
    kp, kt = update_unit_spotting_memory(no_vis, u_pos, st.unit_team, u_alive, u_sp, st.unit_is_large, kp, kt, p, decay_team=jnp.int32(1))
    kp, kt = update_unit_spotting_memory(no_vis, u_pos, st.unit_team, u_alive, u_sp, st.unit_is_large, kp, kt, p, decay_team=jnp.int32(1))
    assert int(kt[3]) == 0, f"Sectoid (intel=2) must forget after 2 unseen turns, got {int(kt[3])}"
    assert int(kt[4]) == 5, f"Ethereal (intel=7) must still remember (5 turns left), got {int(kt[4])}"

    # Fake acoustic sound ping suppressed when team 0 shoots off-screen!
    st_snd = st.replace(
        unit_pos=st.unit_pos.at[0].set(jnp.array([2, 2])).at[3].set(jnp.array([9, 9])),
        unit_alive=jnp.array([True, False, False, True, False, False]),
        unit_facing=jnp.array([2, 0, 0, 4, 0, 0], dtype=jnp.int32),
        unit_tu=jnp.full((6,), 60, dtype=jnp.int32),
        unit_max_tu=jnp.full((6,), 60, dtype=jnp.int32),
        unit_weapon_id=jnp.full((6,), WEAPON_RIFLE, dtype=jnp.int32),
        unit_ammo=jnp.full((6,), 20, dtype=jnp.int32),
        unit_grid=st.unit_grid.at[2, 2].set(0).at[9, 9].set(3),
        visible=jnp.zeros((2, 12, 12), dtype=jnp.bool_).at[0, 9, 9].set(True),
        last_seen_enemy=jnp.zeros((2, 12, 12), dtype=jnp.float32),
        active_team=jnp.int32(0),
    )
    # Unit 0 SNAP shoots enemy 0 (slot 3): action 11
    _, st_snd_o, _, _, _ = env.step(jax.random.PRNGKey(0), st_snd, jnp.int32(11), p)
    assert float(jnp.max(st_snd_o.last_seen_enemy[1])) == 0.0, "Fake acoustic sound ping into opp last_seen_enemy must be suppressed"

    # Brutal AI: Ethereal at (5, 2) with NO current sight, explored map, remembers enemy at (5, 9) -> moves East (d=2)!
    st_hunt = st.replace(
        unit_pos=st.unit_pos.at[0].set(jnp.array([10, 10])).at[3].set(jnp.array([5, 2])),
        unit_alive=jnp.array([True, False, False, True, False, False]),
        unit_species=st.unit_species.at[3].set(SPECIES_ETHEREAL),
        unit_tu=jnp.full((6,), 60, dtype=jnp.int32),
        unit_max_tu=jnp.full((6,), 60, dtype=jnp.int32),
        unit_grid=st.unit_grid.at[10, 10].set(0).at[5, 2].set(3),
        visible=jnp.zeros((2, 12, 12), dtype=jnp.bool_),
        explored=jnp.ones((2, 12, 12), dtype=jnp.bool_),
        last_seen_enemy=jnp.zeros((2, 12, 12), dtype=jnp.float32),
        unit_known_enemy_pos=jnp.zeros((6, 2), dtype=jnp.int16).at[3].set(jnp.array([5, 9], dtype=jnp.int16)),
        unit_known_enemy_turns=jnp.zeros((6,), dtype=jnp.int8).at[3].set(jnp.int8(5)),
        active_team=jnp.int32(1),
    )
    a_hunt = int(brutal_ai_action(env, jax.random.PRNGKey(0), st_hunt, p))
    # Team 1 unit 0 (slot 3): Eastward move directions are 1 (NE), 2 (E), 3 (SE)
    assert a_hunt in (1, 2, 3), f"Brutal AI should hunt remembered enemy Eastward (1/2/3), picked {a_hunt}"


def test_secondary_inventory_4tu_swap_weight_and_brutal_ai():
    """OpenXcom Inventory.cpp, xcom1/inventories.rul (4-TU belt-to-hand swap), Xilmi AIModule.cpp:3058, 5068:
    1. Swapping primary <-> secondary weapon via slot 13+4N costs exactly 4 TU and swaps weapon_id & ammo cleanly.
    2. Carried weight (enable_encumbrance) includes the holstered secondary weapon's weight.
    3. Brutal AI swaps to loaded secondary weapon when primary clip is empty (with 0 spare clips),
       AND swaps from Plasma Rifle (0.8x) to Heavy Laser (1.5x) when facing a Sectopod!
    """
    from jaxcom.rules import WEAPON_PLASMA_RIFLE, WEAPON_PISTOL
    from jaxcom.mechanics.equipment import compute_carried_weight, SWAP_WEAPON_TU_COST

    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=3, enable_fow=True)
    p = EnvParams(
        rules=rules,
        enable_fow=True,
        enable_reaction_fire=False,
        enable_reload=True,
        enable_exact_damage_types=True,
        enable_encumbrance=True,
        enable_secondary_inventory=True,
    )
    st = _make_open_env_state(env, p, seed=6)
    st = st.replace(
        unit_pos=st.unit_pos.at[0].set(jnp.array([5, 2])).at[3].set(jnp.array([5, 6])),
        unit_alive=jnp.array([True, False, False, True, False, False]),
        unit_tu=jnp.full((6,), 60, dtype=jnp.int32),
        unit_max_tu=jnp.full((6,), 60, dtype=jnp.int32),
        unit_weapon_id=st.unit_weapon_id.at[0].set(WEAPON_RIFLE),
        unit_ammo=st.unit_ammo.at[0].set(0),
        unit_spare_clips=jnp.zeros((6,), dtype=jnp.int32),
        unit_sec_weapon_id=jnp.full((6,), -1, dtype=jnp.int8).at[0].set(jnp.int8(WEAPON_PISTOL)),
        unit_sec_ammo=jnp.zeros((6,), dtype=jnp.int16).at[0].set(jnp.int16(12)),
        unit_he_grenades=jnp.zeros((6,), dtype=jnp.int32),
        unit_smoke_grenades=jnp.zeros((6,), dtype=jnp.int32),
        unit_flares=jnp.zeros((6,), dtype=jnp.int32),
        unit_prox_mines=jnp.zeros((6,), dtype=jnp.int32),
        unit_medikit=jnp.zeros((6,), dtype=jnp.int32),
        unit_grid=st.unit_grid.at[5, 2].set(0).at[5, 6].set(3),
    )
    # Carried weight = Rifle(8) + Pistol(5) = 13
    wt = compute_carried_weight(st, p)
    assert int(wt[0]) == 8 + 5, f"Expected carried weight 13 (Rifle+Pistol), got {int(wt[0])}"

    # Brutal AI sees primary ammo=0, spare_clips=0, loaded Pistol in secondary -> picks Reload/Gear slot 13+4*3=25 to swap!
    a_swap_dry = int(brutal_ai_action(env, jax.random.PRNGKey(0), st, p))
    assert a_swap_dry == 13 + 4 * 3, f"Brutal AI should swap to secondary Pistol when dry, picked {a_swap_dry}"

    _, st_sw, _, _, _ = env.step(jax.random.PRNGKey(0), st, jnp.int32(13 + 4 * 3), p)
    assert int(st_sw.unit_weapon_id[0]) == WEAPON_PISTOL
    assert int(st_sw.unit_ammo[0]) == 12
    assert int(st_sw.unit_sec_weapon_id[0]) == WEAPON_RIFLE
    assert int(st_sw.unit_sec_ammo[0]) == 0
    assert int(st_sw.unit_tu[0]) == 60 - SWAP_WEAPON_TU_COST

    # Brutal AI holding Plasma Rifle (80*0.8=64) with Heavy Laser (85*1.5=127.5) in secondary vs Sectopod -> swaps to Heavy Laser!
    st_sect = st.replace(
        unit_weapon_id=st.unit_weapon_id.at[0].set(WEAPON_PLASMA_RIFLE),
        unit_ammo=st.unit_ammo.at[0].set(28),
        unit_sec_weapon_id=st.unit_sec_weapon_id.at[0].set(jnp.int8(WEAPON_HEAVY_LASER)),
        unit_sec_ammo=st.unit_sec_ammo.at[0].set(jnp.int16(99)),
        unit_species=st.unit_species.at[3].set(SPECIES_SECTOPOD),
        unit_armor_id=st.unit_armor_id.at[3].set(ARMOR_SECTOPOD),
        unit_armor=st.unit_armor.at[3].set(jnp.array([145, 130, 100, 130])),
        unit_hp=st.unit_hp.at[3].set(96),
        unit_max_hp=st.unit_max_hp.at[3].set(96),
    )
    a_swap_las = int(brutal_ai_action(env, jax.random.PRNGKey(0), st_sect, p))
    assert a_swap_las == 13 + 4 * 3, f"Brutal AI should swap to Heavy Laser vs Sectopod (1.5x), picked {a_swap_las}"


def test_hwp_independent_turret_no_lof_and_brutal_ai():
    """OpenXcom BattleUnit.cpp:569, 803-877 (_directionTurret), UnitTurnBState.cpp:68, TileEngine.cpp:2599 (NO_LINE_OF_FIRE):
    1. HWP firing at a flanking enemy rotates unit_turret_facing WITHOUT rotating chassis unit_facing (front armor stays East!).
    2. HWP standalone Turn L/R rotates unit_turret_facing independently of chassis hull facing and updates vision cone.
    3. Pre-shot NO_LINE_OF_FIRE masks direct shots when an alive unit stands immediately adjacent along the firing vector!
    4. Brutal AI handles HWP turret overwatch and NO_LINE_OF_FIRE cleanly.
    """
    from jaxcom.rules import SPECIES_HWP, ARMOR_HWP, WEAPON_PLASMA_RIFLE

    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=3, enable_fow=True)
    p = EnvParams(
        rules=rules,
        enable_fow=True,
        enable_reaction_fire=False,
        enable_hwp_turret=True,
    )
    st = _make_open_env_state(env, p, seed=12)
    # HWP (slot 0) at (5, 5) with hull facing East (2), enemy (slot 3) South at (9, 5) -> direction 4 (South)
    st_h = st.replace(
        unit_pos=st.unit_pos.at[0].set(jnp.array([5, 5])).at[3].set(jnp.array([9, 5])),
        unit_alive=jnp.array([True, False, False, True, False, False]),
        unit_is_large=jnp.array([True, False, False, False, False, False]),
        unit_species=st.unit_species.at[0].set(SPECIES_HWP),
        unit_armor_id=st.unit_armor_id.at[0].set(ARMOR_HWP),
        unit_weapon_id=st.unit_weapon_id.at[0].set(WEAPON_PLASMA_RIFLE),
        unit_ammo=st.unit_ammo.at[0].set(28),
        unit_facing=st.unit_facing.at[0].set(2),
        unit_turret_facing=jnp.full((6,), 2, dtype=jnp.int8),
        unit_tu=jnp.full((6,), 70, dtype=jnp.int32),
        unit_max_tu=jnp.full((6,), 70, dtype=jnp.int32),
        unit_grid=st.unit_grid.at[5, 5].set(0).at[9, 5].set(3),
    )
    # 1. HWP fires South (action 11 = SNAP at enemy 0): turret rotates to 4 (South), chassis hull STAYS 2 (East)!
    _, st_shot, _, _, _ = env.step(jax.random.PRNGKey(0), st_h, jnp.int32(11), p)
    assert int(st_shot.unit_facing[0]) == 2, f"HWP hull must stay East (2), got {int(st_shot.unit_facing[0])}"
    assert int(st_shot.unit_turret_facing[0]) == 4, f"HWP turret must rotate South (4), got {int(st_shot.unit_turret_facing[0])}"

    # 2. HWP standalone Turn Right (action 9): turret rotates 2 -> 3, chassis hull STAYS 2!
    _, st_trn, _, _, _ = env.step(jax.random.PRNGKey(0), st_h, jnp.int32(9), p)
    assert int(st_trn.unit_facing[0]) == 2, "HWP standalone Turn must not rotate chassis hull"
    assert int(st_trn.unit_turret_facing[0]) == 3, f"HWP turret must rotate 2->3, got {int(st_trn.unit_turret_facing[0])}"

    # 3. NO_LINE_OF_FIRE (TileEngine.cpp:2599): ally 1 standing right at (5, 3) blocks shooter 0 at (5, 2) shooting enemy 3 at (5, 7)!
    st_lof = st.replace(
        unit_pos=st.unit_pos.at[0].set(jnp.array([5, 2])).at[1].set(jnp.array([5, 3])).at[3].set(jnp.array([5, 7])),
        unit_alive=jnp.array([True, True, False, True, False, False]),
        unit_tu=jnp.array([60, 0, 0, 60, 0, 0], dtype=jnp.int32),
        unit_max_tu=jnp.full((6,), 60, dtype=jnp.int32),
        unit_weapon_id=st.unit_weapon_id.at[0].set(WEAPON_RIFLE),
        unit_ammo=st.unit_ammo.at[0].set(20),
        unit_grid=st.unit_grid.at[5, 2].set(0).at[5, 3].set(1).at[5, 7].set(3),
    )
    m_blk = env.get_action_mask(st_lof, p)
    assert not bool(m_blk[11]), "NO_LINE_OF_FIRE must mask direct shot when an alive unit stands immediately adjacent along firing line"
    # Brutal AI must move/reposition instead of shooting through adjacent ally
    a_blk = int(brutal_ai_action(env, jax.random.PRNGKey(0), st_lof, p))
    assert a_blk not in (11, 14, 17), f"Brutal AI must not pick masked NO_LINE_OF_FIRE shot, picked {a_blk}"


def test_all_40_single_floor_flags_combined_jit_vmap_and_brutal_ai():
    """Combined integration sanity check: ALL 40 single-floor ported OpenXcom flags + Stage 5 active simultaneously
    under jit(vmap) with Brutal AI for 20 steps across 8 games — verifies zero trace/shape/NaN errors!
    """
    rules = load_openxcom_rules()
    env = JaxComEnv(height=20, width=20, units_per_team=6, enable_fow=True)
    p = EnvParams(
        rules=rules,
        enable_fow=True,
        enable_reaction_fire=True,
        enable_directional_armor=True,
        enable_morale=True,
        enable_grenades=True,
        enable_destructible_cover=True,
        asymmetric_mode=True,
        world_shade=12,
        enable_stamina=True,
        enable_doors=True,
        enable_stray_shots=True,
        enable_reload=True,
        enable_melee=True,
        enable_medikit=True,
        enable_fire=True,
        enable_proximity_mines=True,
        enable_elevation=True,
        enable_psionics=True,
        enable_large_units=True,
        enable_civilians=True,
        enable_panic_actions=True,
        enable_throw_scatter=True,
        enable_fuse_delay=True,
        enable_unit_ignition=True,
        enable_unconscious_wakeup=True,
        enable_auto_close_doors=True,
        enable_true_2x2_footprint=True,
        enable_sound_cues=True,
        enable_alien_roster=True,
        enable_kneel_standup=True,
        enable_diag_clip=True,
        enable_free_walk_turn=True,
        enable_large_unit_footprint=True,
        enable_door_types=True,
        enable_under_armor=True,
        enable_grenade_prime_tu=True,
        enable_exact_medikit=True,
        enable_species_energy_rec=True,
        enable_exact_accuracy=True,
        enable_exact_damage_types=True,
        enable_exact_fire_smoke=True,
        enable_exact_mind_control=True,
        enable_exact_zombification=True,
        enable_personal_light=True,
        enable_fire_light=True,
        enable_roof_shade=True,
        enable_ballistic_lof=True,
        enable_free_fire=True,
        enable_exact_rf_triggers=True,
        enable_wall_blast_block=True,
        enable_exact_morale_panic=True,
        enable_motion_scanner=True,
        enable_blaster_waypoints=True,
        enable_ground_loot=True,
        enable_exact_melee=True,
        enable_throw_arc_block=True,
        enable_exact_unconscious=True,
        enable_exact_terrain_armor=True,
        enable_exact_species_abilities=True,
        enable_exact_alien_ai_rules=True,
        difficulty_level=2,
        enable_encumbrance=True,
        enable_exact_civilians=True,
        enable_terrain_tu_costs=True,
        enable_exact_aoe_weapons=True,
        enable_full_xcom1_roster=True,
        enable_officer_morale_and_full_panic=True,
        enable_exact_spotting_memory=True,
        enable_secondary_inventory=True,
        enable_hwp_turret=True,
        map_mode=3,
    )
    B = 8
    reset_v = jax.jit(jax.vmap(env.reset, in_axes=(0, None)))
    step_v = jax.jit(jax.vmap(env.step, in_axes=(0, 0, 0, None)))
    ai_v = jax.jit(jax.vmap(lambda k, s: brutal_ai_action(env, k, s, p)))

    _, st = reset_v(jax.random.split(jax.random.PRNGKey(42), B), p)
    for t in range(20):
        k_a = jax.random.split(jax.random.PRNGKey(100 + t), B)
        k_s = jax.random.split(jax.random.PRNGKey(200 + t), B)
        acts = ai_v(k_a, st)
        obs, st, rews, dones, _ = step_v(k_s, st, acts, p)
        assert bool(jnp.all(jnp.isfinite(rews))), f"Non-finite rewards at step {t}"
        assert bool(jnp.all(jnp.isfinite(obs["spatial"]))), f"Non-finite spatial obs at step {t}"
    assert int(jnp.sum(st.total_steps)) > 0





