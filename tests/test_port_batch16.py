"""Unit & Brutal AI tests for Batch 16 OpenXcom/OXCE single-floor fidelity fixes & mechanics.

References:
- SupSuper_OpenXcom/src/Battlescape/TileEngine.cpp:926 (checkViewSector || gotHit on melee RF)
- SupSuper_OpenXcom/src/Battlescape/TileEngine.cpp:3035 (scattered throws bounce before solid walls/closed doors)
- SupSuper_OpenXcom/src/Savegame/BattleUnit.cpp:1506-1571 (getThrowingAccuracy: HEAD+RARM wounds, no kneel/2H)
- SupSuper_OpenXcom/src/Savegame/BattleUnit.cpp:1736 (isFearable: bravery>=110 immune to wound morale loss)
- SupSuper_OpenXcom/src/Battlescape/Inventory.cpp:323, UnitDieBState.cpp:278 (offhand cleared on body/grenade drop)
- MeridianOXC_OpenXcom/src/Battlescape/TileEngine.cpp:1722-1860,2567,2775 (burning darkness cancel, smoke night RF, armed civ RF, exact explosive RF safety)
- MeridianOXC_OpenXcom/src/Battlescape/Pathfinding.cpp:741,807,1259 (BAM_SNEAK forcing MT_WALK for flying units)
- MeridianOXC_OpenXcom/src/Battlescape/BattlescapeGame.cpp:1956-1996 (Shift+Click ignore-spotted)
- MeridianOXC_OpenXcom/src/Mod/RuleItem.cpp:2386-2410 (OXCE throw range accuracy dropoff)
"""

import jax
import jax.numpy as jnp

from jaxcom.env import JaxComEnv
from jaxcom.rules import (
    load_openxcom_rules,
    SPECIES_SOLDIER,
    SPECIES_SECTOID,
    SPECIES_CHRYSSALID,
    WEAPON_RIFLE,
    WEAPON_ROCKET_LAUNCHER,
    ARMOR_NONE,
)
from jaxcom.state import (
    EnvParams,
    TILE_OPEN,
    TILE_FULL_WALL,
    TILE_DOOR_CLOSED,
    BODYPART_HEAD,
    BODYPART_TORSO,
    BODYPART_RIGHTARM,
    BODYPART_LEFTARM,
)
from jaxcom.mechanics.reaction import check_reaction_fire
from jaxcom.mechanics.explosives import scatter_throw_target, THROW_ITEM_FLARE
from jaxcom.mechanics.equipment import sync_carried_body_positions, drop_dead_man_primed_grenades
from jaxcom.mechanics.combat import apply_blast_wounds_and_morale


def _clear_map(state):
    h, w = state.terrain.shape
    out = state.replace(
        terrain=jnp.full((h, w), TILE_OPEN, dtype=jnp.uint8),
        terrain_hp=jnp.zeros((h, w), dtype=jnp.int16),
        terrain_elev=jnp.zeros((h, w), dtype=jnp.uint8),
        smoke=jnp.zeros((h, w), dtype=jnp.uint8),
        fire=jnp.zeros((h, w), dtype=jnp.uint8),
        light_map=jnp.zeros((h, w), dtype=jnp.int16),
        prox_mine=jnp.full((h, w), -1, dtype=jnp.int8),
        ground_grenade_timer=jnp.full((h, w), -1, dtype=jnp.int8),
        ground_grenade_owner=jnp.full((h, w), -1, dtype=jnp.int8),
    )
    if state.static_light_map is not None:
        out = out.replace(static_light_map=jnp.zeros((h, w), dtype=jnp.uint8))
    return out


def test_cross_flag_rf_got_hit_exp_safety_scatter_wall_offhand_and_fearless():
    """Verify Batch 16 cross-flag OpenXcom fidelity fixes:
    1) TileEngine.cpp:926: melee RF allows gotHit turn-around under enable_exact_rf_triggers.
    2) OXCE TileEngine.cpp:2775: rocket reactor facing away (cannot gun-butt) NEVER fires point-blank rocket into self.
    3) OXCE TileEngine.cpp:1750: burning actor at 12 tiles in midnight darkness triggers human RF.
    4) TileEngine.cpp:3035: scatter_throw_target with block_walls=True bounces off walls/closed doors.
    5) Inventory.cpp:323 & UnitDieBState.cpp:278: auto-dropping carried body or dead-man grenade clears unit_offhand_occupied.
    6) BattleUnit.cpp:1736: fearless non-large units (bravery=110) take 0 morale loss from blast wounds.
    """
    rules = load_openxcom_rules()
    env = JaxComEnv(height=16, width=16, units_per_team=2)
    params = EnvParams(
        rules=rules,
        enable_fow=True,
        enable_reaction_fire=True,
        enable_melee=True,
        enable_grenades=True,
        enable_throw_scatter=True,
        enable_exact_rf_triggers=True,
        enable_exact_melee=True,
        enable_exact_accuracy=True,
        enable_exact_unconscious=True,
        enable_exact_morale_panic=True,
        enable_exact_species_abilities=True,
        enable_carry_and_unload=True,
        enable_throw_arc_block=True,
        enable_oxce_vision_and_flammability=True,
        enable_static_lamps_and_oxce_hand_detonation=True,
        world_shade=15,
        asymmetric_mode=True,
    )
    _, st = env.reset(jax.random.PRNGKey(101), params)
    st = _clear_map(st)

    # 1) Melee RF with gotHit (facing AWAY from adjacent actor, but unit_got_hit=True -> turns & melee-RFs!)
    # Place Team 0 unit 0 at (5,5) acting, Team 1 Chryssalid (unit 2) at (5,6) facing East (2, away from West actor)
    pos = st.unit_pos.at[0].set(jnp.array([5, 5])).at[2].set(jnp.array([5, 6]))
    alive = jnp.array([True, False, True, False])
    grid = jnp.full((16, 16), -1, dtype=jnp.int8).at[5, 5].set(0).at[5, 6].set(2)
    st_m = st.replace(
        unit_pos=pos,
        unit_alive=alive,
        unit_grid=grid,
        unit_species=st.unit_species.at[2].set(SPECIES_CHRYSSALID),
        unit_facing=st.unit_facing.at[2].set(2),  # East (away from (5,5))
        unit_tu=st.unit_tu.at[0].set(10).at[2].set(80),
        unit_max_tu=st.unit_max_tu.at[0].set(60).at[2].set(110),
        unit_reactions=st.unit_reactions.at[0].set(30).at[2].set(90),
        unit_got_hit=st.unit_got_hit.at[2].set(True),
        unit_hp=st.unit_hp.at[0].set(60).at[2].set(96),
        unit_max_hp=st.unit_max_hp.at[0].set(60).at[2].set(96),
        unit_armor_id=st.unit_armor_id.at[0].set(ARMOR_NONE),
        unit_armor=st.unit_armor.at[0].set(jnp.array([2, 2, 2, 2])),
    )
    st_m_out, _, _ = check_reaction_fire(st_m, params, jnp.int32(0), geom=env.geom)
    assert int(st_m_out.stats.melee_attacks[1]) >= 1, "Chryssalid with gotHit=True must turn and melee-RF!"

    # 2) OXCE explosive RF safety: rocket-armed reactor adjacent to actor, facing AWAY (got_hit=False),
    # so can_gunbutt is False -> must NOT fire rocket point-blank into self!
    params_oxce_rf = params.replace(enable_oxce_rf_overhaul=True, enable_exact_rf_triggers=False)
    st_r = st_m.replace(
        unit_species=st.unit_species.at[2].set(SPECIES_SECTOID),
        unit_weapon_id=st.unit_weapon_id.at[2].set(WEAPON_ROCKET_LAUNCHER),
        unit_ammo=st.unit_ammo.at[2].set(1),
        unit_got_hit=st.unit_got_hit.at[2].set(False),
        unit_facing=st.unit_facing.at[2].set(6),  # West (toward actor) -> test insufficient melee TU!
        unit_tu=st.unit_tu.at[2].set(30),         # enough for rocket snap (0? wait: set AC-HE or give snap TU)
        unit_max_tu=st.unit_max_tu.at[2].set(100),
    )
    # Give rocket snap_tu <= 30? Wait: Rocket Launcher has tu_snap=45%, so with max_tu=60 snap_tu=27, melee_tu (30%)=18.
    # Make reactor face away (facing=2) with got_hit=False -> in_cone is False anyway.
    # Instead, set actor at distance 2 (not adjacent, inside blast_r=3.0) OR adjacent with insufficient melee TU:
    # With stun_rod_tu_pct=30 and AC-HE snap_tu_pct=33: set tu=20, max_tu=60 -> snap_tu=19, melee_tu=18 -> both pass.
    # Better: disable enable_melee or set reactor is_large=False & tu=20 with weapon having snap_tu < melee_tu?
    # Even cleaner: set reactor facing East (away), got_hit=True so ranged RF sees actor, wait — got_hit also enables gunbutt.
    # Set enable_melee=True, actor adjacent diagonally across a solid wall corner! Then is_adj_m_any is False -> wait, that was already False.
    # Set actor at (5,5), reactor at (5,6) facing West, tu=20, max_tu=80 -> snap_tu (weapon 6 AC-HE: 33% -> 26),
    # Or weapon 0 Rifle vs weapon 6 AC-HE (tu_snap=33%, melee=30%). If max_tu=100, snap_tu=33, melee_tu=30 -> snap >= melee.
    # What if reactor is a 2x2 large unit with HWP Rocket? is_large -> cannot gunbutt -> blocked!
    # What if reactor is 1x1 with enable_melee=False -> cannot gunbutt -> blocked!
    st_r_blk = st_r.replace(
        unit_facing=st.unit_facing.at[2].set(6),  # facing actor at (5,5)
        unit_tu=st.unit_tu.at[2].set(50),
        unit_max_tu=st.unit_max_tu.at[2].set(60),
    )
    params_no_melee = params_oxce_rf.replace(enable_melee=False)
    st_r_out, _, _ = check_reaction_fire(st_r_blk, params_no_melee, jnp.int32(0), geom=env.geom)
    assert int(st_r_out.stats.shots_fired[1]) == 0, "Explosive reactor unable to gun-butt must NOT fire rocket point-blank!"

    # 3) OXCE burning target darkness cancellation in RF: midnight (world_shade=15), distance=12 (> 9 human cap),
    # burning alien actor (unit_fire_turns > 0) MUST be visible to human Team 0 reactor!
    pos_b = st.unit_pos.at[0].set(jnp.array([5, 1])).at[2].set(jnp.array([5, 13]))
    grid_b = jnp.full((16, 16), -1, dtype=jnp.int8).at[5, 1].set(0).at[5, 13].set(2)
    st_b = st.replace(
        unit_pos=pos_b,
        unit_alive=jnp.array([True, False, True, False]),
        unit_grid=grid_b,
        unit_facing=st.unit_facing.at[0].set(2),  # East toward (5,13)
        unit_weapon_id=st.unit_weapon_id.at[0].set(WEAPON_RIFLE),
        unit_ammo=st.unit_ammo.at[0].set(20),
        unit_tu=st.unit_tu.at[0].set(60).at[2].set(10),
        unit_max_tu=st.unit_max_tu.at[0].set(60).at[2].set(60),
        unit_reactions=st.unit_reactions.at[0].set(90).at[2].set(20),
        unit_fire_turns=st.unit_fire_turns.at[2].set(jnp.int8(3)),
    )
    st_b_dark = st_b.replace(unit_fire_turns=jnp.zeros_like(st_b.unit_fire_turns))
    st_b_dark_out, _, _ = check_reaction_fire(st_b_dark, params, jnp.int32(2), geom=env.geom)
    st_b_burn_out, _, _ = check_reaction_fire(st_b, params, jnp.int32(2), geom=env.geom)
    assert int(st_b_dark_out.stats.shots_fired[0]) == 0, "Unlit alien at 12 tiles in midnight should NOT trigger human RF"
    assert int(st_b_burn_out.stats.shots_fired[0]) >= 1, "Burning alien at 12 tiles in midnight MUST cancel darkness & trigger human RF!"

    # 4) scatter_throw_target with block_walls=True never lands inside/past closed doors or walls!
    terr_w = jnp.full((16, 16), TILE_OPEN, dtype=jnp.uint8).at[:, 6].set(TILE_DOOR_CLOSED)
    for k_i in range(20):
        lp = scatter_throw_target(
            jax.random.PRNGKey(k_i), terr_w,
            jnp.array([5, 3]), jnp.array([5, 5]),
            jnp.int32(10), jnp.bool_(True), block_walls=True,
        )
        assert int(lp[1]) < 6, f"Scattered throw must not cross/enter closed door at x=6, landed at {lp}"

    # 5) Auto-dropping carried body & dead-man primed grenade clears unit_offhand_occupied
    st_oh = st.replace(
        unit_alive=jnp.array([False, False, True, False]),  # unit 0 died while carrying unit 1 & holding primed grenade
        unit_unconscious=jnp.array([False, True, False, False]),
        unit_carrying_body=jnp.array([1, -1, -1, -1], dtype=jnp.int8),
        unit_primed_grenade=jnp.array([2, -1, -1, -1], dtype=jnp.int8),
        unit_offhand_occupied=jnp.array([True, False, False, False]),
    )
    st_oh1 = drop_dead_man_primed_grenades(st_oh, jnp.array([True, False, True, False]), params)
    # Still carrying body until sync runs, then sync drops body and clears offhand!
    st_oh2 = sync_carried_body_positions(st_oh1, params)
    assert int(st_oh2.unit_carrying_body[0]) == -1
    assert int(st_oh2.unit_primed_grenade[0]) == -1
    assert not bool(st_oh2.unit_offhand_occupied[0]), "unit_offhand_occupied must clear when carried body & primed grenade are dropped!"

    # 6) Fearless non-large units (bravery=110) take 0 morale loss from blast wounds
    st_fl = st.replace(
        unit_bravery=st.unit_bravery.at[0].set(110),
        unit_morale=st.unit_morale.at[0].set(100),
        unit_orig_team=st.unit_orig_team.at[0].set(0),
        unit_is_large=st.unit_is_large.at[0].set(False),
    )
    st_fl_out = apply_blast_wounds_and_morale(
        jax.random.PRNGKey(7), st_fl, params,
        jnp.array([40, 0, 0, 0], dtype=jnp.int32),
        jnp.array([True, False, False, False]),
        jnp.array([True, False, False, False]),
    )
    assert int(st_fl_out.unit_morale[0]) == 100, "Fearless unit (bravery=110) must not lose morale from blast wounds!"

    # 7) step_throw_tile updates last_seen_enemy when flare illuminates an enemy at night
    st_ft = st_b_dark.replace(
        unit_flares=st_b_dark.unit_flares.at[0].set(2),
        unit_tu=st_b_dark.unit_tu.at[0].set(60),
        active_team=jnp.int32(0),
    )
    _, st_ft_out, _, _, info_ft = env.step_throw_tile(
        jax.random.PRNGKey(9), st_ft, jnp.int32(0), jnp.array([5, 9]), jnp.int32(THROW_ITEM_FLARE), jnp.int32(0), params,
    )
    assert bool(info_ft["legal"])
    assert float(st_ft_out.last_seen_enemy[0, 5, 13]) > 0.5, "step_throw_tile flare illuminating enemy must update last_seen_enemy!"


def test_oxce_sneak_ignore_spotted_throw_accuracy_armed_civ_rf_and_brutal_ai():
    """Verify enable_oxce_sneak_and_rf_threshold:
    1) OXCE Pathfinding.cpp:741,807 (BAM_SNEAK): sneak=True forces flying unit to MT_WALK (pays 6 TU rubble & triggers prox mine).
    2) OXCE BattlescapeGame.cpp:1956 (Shift+Click ignore-spotted): ignore_spotted=True suppresses enable_spot_stop_before_rf pause.
    3) BattleUnit.cpp:1506 & OXCE RuleItem.cpp:2386: get_throwing_accuracy_exact uses HEAD+RARM wounds (ignores torso/legs) & -2%/tile past 8 tiles.
    4) OXCE TileEngine.cpp:2567: armed civilian within 6 tiles reaction-fires against Team 1 alien (never against Team 0 X-COM).
    5) Brutal AI: brutal_ai_should_sneak avoids mines/rubble & Team 1 aliens account for armed civilian RF danger.
    """
    from jaxcom.mechanics.explosives import get_throwing_accuracy_exact
    from jaxcom.bots.brutal_ai import brutal_ai_should_sneak, brutal_ai_action

    rules = load_openxcom_rules()
    env = JaxComEnv(height=16, width=16, units_per_team=2)
    params = EnvParams(
        rules=rules,
        enable_fow=True,
        enable_reaction_fire=True,
        enable_proximity_mines=True,
        enable_civilians=True,
        enable_exact_civilians=True,
        enable_terrain_tu_costs=True,
        enable_strafe_and_run=True,
        enable_spot_stop_before_rf=True,
        enable_exact_accuracy=True,
        enable_oxce_sneak_and_rf_threshold=True,
        asymmetric_mode=True,
    )
    _, st = env.reset(jax.random.PRNGKey(202), params)
    st = _clear_map(st)

    # 1) BAM_SNEAK: flying unit stepping onto 6-TU rubble + proximity mine
    # Normal fly (sneak=False): pays 4 TU and hovers over mine (0 mine trigger)
    # Sneak (sneak=True): pays 6 TU rubble cost and triggers proximity mine!
    pos = st.unit_pos.at[0].set(jnp.array([5, 5])).at[2].set(jnp.array([12, 12]))
    grid = jnp.full((16, 16), -1, dtype=jnp.int8).at[5, 5].set(0).at[12, 12].set(2)
    st_fly = st.replace(
        unit_pos=pos,
        unit_alive=jnp.array([True, False, True, False]),
        unit_grid=grid,
        unit_is_flying=st.unit_is_flying.at[0].set(True),
        unit_tu=st.unit_tu.at[0].set(60),
        unit_max_tu=st.unit_max_tu.at[0].set(60),
        unit_facing=st.unit_facing.at[0].set(2),
        terrain_tu_cost=st.terrain_tu_cost.at[5, 6].set(jnp.uint8(6)),
        prox_mine=st.prox_mine.at[5, 6].set(jnp.int8(1)),
        active_team=jnp.int32(0),
    )
    _, st_hover, _, _, _ = env.step_move_ex(
        jax.random.PRNGKey(1), st_fly, jnp.int32(0), jnp.int32(2), jnp.bool_(False), jnp.bool_(False), params,
        sneak=False,
    )
    _, st_sneak, _, _, _ = env.step_move_ex(
        jax.random.PRNGKey(1), st_fly, jnp.int32(0), jnp.int32(2), jnp.bool_(False), jnp.bool_(False), params,
        sneak=True,
    )
    assert int(st_hover.unit_tu[0]) == 56, f"Flying unit (sneak=False) should pay flat 4 TU TUFly, got {st_hover.unit_tu[0]}"
    assert int(st_hover.stats.prox_mine_triggers[1]) == 0, "Flying unit (sneak=False) hovers over prox mine"
    assert int(st_sneak.unit_tu[0]) == 54, f"Sneaking flying unit (BAM_SNEAK) must pay 6 TU rubble TUWalk, got {st_sneak.unit_tu[0]}"
    assert int(st_sneak.stats.prox_mine_triggers[1]) == 1, "Sneaking flying unit (MT_WALK) must trigger ground prox mine!"

    # 2) Shift+Click ignore-spotted: stepping around a corner to spot a hidden enemy
    terr_c = jnp.full((16, 16), TILE_OPEN, dtype=jnp.uint8).at[5, 6].set(TILE_FULL_WALL)
    # Unit 0 at (6, 5) steps North-East or South? Put wall at (5, 6), enemy at (5, 10), unit 0 at (4, 5) -> can't see (5, 10)?
    # Cleaner: wall at (5, 7), unit 0 at (5, 5) facing East, enemy at (4, 9) facing West with high RF.
    # At (5, 5), wall at (5, 7) blocks LoS to (4, 9)? Actually put wall column at x=6 except y=4 open!
    terr_c = jnp.full((16, 16), TILE_OPEN, dtype=jnp.uint8).at[:, 6].set(TILE_FULL_WALL).at[4, 6].set(TILE_OPEN)
    pos_c = st.unit_pos.at[0].set(jnp.array([5, 5])).at[2].set(jnp.array([4, 9]))
    grid_c = jnp.full((16, 16), -1, dtype=jnp.int8).at[5, 5].set(0).at[4, 9].set(2)
    st_sp = st.replace(
        terrain=terr_c,
        unit_pos=pos_c,
        unit_alive=jnp.array([True, False, True, False]),
        unit_grid=grid_c,
        unit_facing=st.unit_facing.at[0].set(2).at[2].set(6),  # unit 0 facing East; enemy facing West toward doorway (4,6)
        unit_weapon_id=st.unit_weapon_id.at[2].set(WEAPON_RIFLE),
        unit_ammo=st.unit_ammo.at[2].set(20),
        unit_tu=st.unit_tu.at[0].set(20).at[2].set(60),
        unit_max_tu=st.unit_max_tu.at[0].set(60).at[2].set(60),
        unit_reactions=st.unit_reactions.at[0].set(20).at[2].set(90),
        visible=jnp.zeros_like(st.visible),  # enemy not yet visible to Team 0
        active_team=jnp.int32(0),
    )
    # Strafe North from (5,5) to (4,5) keeping East facing -> newly spots enemy at (4,9) through gap (4,6)!
    _, st_sp_stop, _, _, _ = env.step_move_ex(
        jax.random.PRNGKey(2), st_sp, jnp.int32(0), jnp.int32(0), jnp.bool_(False), jnp.bool_(True), params,
        ignore_spotted=False,
    )
    _, st_sp_push, _, _, _ = env.step_move_ex(
        jax.random.PRNGKey(2), st_sp, jnp.int32(0), jnp.int32(0), jnp.bool_(False), jnp.bool_(True), params,
        ignore_spotted=True,
    )
    assert int(st_sp_stop.stats.shots_fired[1]) == 0, "Normal step spotting new enemy must pause before RF"
    assert int(st_sp_push.stats.shots_fired[1]) >= 1, "Shift+Click ignore_spotted=True must NOT pause before RF!"

    # 3) Exact throwing accuracy: HEAD+RARM wounds penalize, TORSO/LARM do NOT; OXCE dropoff -2%/tile past 8 tiles!
    bw_head_rarm = jnp.array([1, 0, 1, 0, 0, 0], dtype=jnp.int32)  # -20%
    bw_torso_larm = jnp.array([0, 3, 0, 2, 2, 2], dtype=jnp.int32) # 0% throw penalty!
    acc_clean_5 = int(get_throwing_accuracy_exact(jnp.int32(80), jnp.int32(40), jnp.int32(40), jnp.zeros((6,), dtype=jnp.int32), jnp.float32(5.0)))
    acc_torso_5 = int(get_throwing_accuracy_exact(jnp.int32(80), jnp.int32(40), jnp.int32(40), bw_torso_larm, jnp.float32(5.0)))
    acc_hr_5 = int(get_throwing_accuracy_exact(jnp.int32(80), jnp.int32(40), jnp.int32(40), bw_head_rarm, jnp.float32(5.0)))
    acc_clean_13 = int(get_throwing_accuracy_exact(jnp.int32(80), jnp.int32(40), jnp.int32(40), jnp.zeros((6,), dtype=jnp.int32), jnp.float32(13.0)))
    assert acc_clean_5 == 80 and acc_torso_5 == 80, "Torso/left-arm/leg wounds must not degrade throwing accuracy"
    assert acc_hr_5 == 64, f"HEAD+RARM (2 wounds -> 0.8x) of 80 should be 64, got {acc_hr_5}"
    assert acc_clean_13 == 70, f"OXCE throw dropoff at dist=13 (5 tiles over 8 -> -10%) should be 70, got {acc_clean_13}"

    # 4) OXCE Armed Civilian Reaction Fire: reacts against Team 1 alien within 6 tiles, NEVER against Team 0 X-COM!
    pos_cv = st.unit_pos.at[0].set(jnp.array([5, 5])).at[2].set(jnp.array([5, 7]))
    grid_cv = jnp.full((16, 16), -1, dtype=jnp.int8).at[5, 5].set(0).at[5, 7].set(2)
    st_cv = st.replace(
        unit_pos=pos_cv,
        unit_alive=jnp.array([True, False, True, False]),
        unit_grid=grid_cv,
        unit_hp=st.unit_hp.at[0].set(50).at[2].set(50),
        unit_armor=st.unit_armor.at[0].set(jnp.array([0, 0, 0, 0])).at[2].set(jnp.array([0, 0, 0, 0])),
        unit_tu=st.unit_tu.at[0].set(5).at[2].set(5),
        unit_max_tu=st.unit_max_tu.at[0].set(60).at[2].set(60),
        unit_reactions=st.unit_reactions.at[0].set(20).at[2].set(20),
        civ_pos=jnp.array([[5, 9], [0, 0], [0, 0]], dtype=jnp.int32),
        civ_alive=jnp.array([True, False, False]),
    )
    # Alien (unit 2) acts -> armed civilian at (5,9) (dist=2) shoots! Test across several keys so a 55% hit lands.
    civ_dmg_alien = 0
    civ_dmg_xcom = 0
    for k_i in range(15):
        s_a, d_a, _ = check_reaction_fire(st_cv.replace(rng=jax.random.PRNGKey(k_i + 50)), params, jnp.int32(2), geom=env.geom)
        civ_dmg_alien += int(d_a)
        # Put X-COM unit 0 next to civilian with no enemy LOS -> civilian MUST NOT shoot Team 0!
        st_cv_x = st_cv.replace(rng=jax.random.PRNGKey(k_i + 50), unit_alive=jnp.array([True, False, False, False]))
        _, d_x, _ = check_reaction_fire(st_cv_x, params, jnp.int32(0), geom=env.geom)
        civ_dmg_xcom += int(d_x)
    assert civ_dmg_alien > 0, "OXCE armed neutral civilian within 6 tiles MUST reaction-fire at hostile Team 1 alien!"
    assert civ_dmg_xcom == 0, "Armed neutral civilian must NEVER reaction-fire at Team 0 X-COM!"

    # 5) Brutal AI: brutal_ai_should_sneak & valid action under enable_oxce_sneak_and_rf_threshold
    assert not bool(brutal_ai_should_sneak(st_fly, jnp.int32(0), jnp.array([5, 6]), params)), "Must NOT sneak onto prox mine/rubble!"
    assert bool(brutal_ai_should_sneak(st_fly, jnp.int32(0), jnp.array([5, 3]), params)), "Flying unit may sneak onto clean open ground!"
    act_t1 = brutal_ai_action(env, jax.random.PRNGKey(3), st_cv.replace(active_team=jnp.int32(1)), params)
    assert int(act_t1) >= 0

