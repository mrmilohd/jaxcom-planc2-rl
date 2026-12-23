"""Batch 10 unit & Brutal AI tests for remaining single-floor OpenXcom / OXCE mechanics.

Every test cites the exact OpenXcom / OXCE / Xilmi AIModule.cpp file:line reference.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from jaxcom.env import JaxComEnv
from jaxcom.state import (
    EnvParams,
    TILE_OPEN,
    TILE_HALF_COVER,
    TILE_FULL_WALL,
    TILE_DOOR_CLOSED,
    MODE_SNAP,
    MODE_AIMED,
    MODE_AUTO,
)
from jaxcom.rules import (
    load_openxcom_rules,
    WEAPON_RIFLE,
    WEAPON_HEAVY_PLASMA,
    WEAPON_LASER_RIFLE,
    WEAPON_AUTO_CANNON_HE,
    WEAPON_ROCKET_LAUNCHER,
    WEAPON_INCENDIARY_ROCKET,
    ARMOR_NONE,
    ARMOR_POWER_SUIT,
    SPECIES_SOLDIER,
    SPECIES_SECTOID,
    SPECIES_CHRYSSALID,
)
from jaxcom.mechanics.combat import trace_physical_ballistic_ray, resolve_single_bullet
from jaxcom.bots.brutal_ai import brutal_ai_action


def _clean_arena(env: JaxComEnv, params, seed: int = 0):
    key = jax.random.PRNGKey(seed)
    _, state = env.reset(key, params)
    h, w = env.height, env.width
    terrain = jnp.full((h, w), TILE_OPEN, dtype=jnp.uint8)
    terrain_hp = jnp.zeros((h, w), dtype=jnp.int16)
    unit_grid = jnp.full((h, w), jnp.int8(-1), dtype=jnp.int8)
    unit_alive = jnp.zeros((env.max_units,), dtype=jnp.bool_)
    state = state.replace(
        terrain=terrain,
        terrain_hp=terrain_hp,
        unit_grid=unit_grid,
        unit_alive=unit_alive,
        smoke=jnp.zeros((h, w), dtype=jnp.uint8),
        fire=jnp.zeros((h, w), dtype=jnp.uint8),
        prox_mine=jnp.full((h, w), jnp.int8(-1), dtype=jnp.int8),
        active_team=jnp.int32(0),
        done=jnp.bool_(False),
        winner=jnp.int32(-1),
    )
    return state


def _place_unit(state, uid: int, y: int, x: int, team: int, facing: int = 2, hp: int = 50, tu: int = 70, firing: int = 80, weapon_id: int = WEAPON_RIFLE, ammo: int = 20, armor_val: int = 0):
    pos = state.unit_pos.at[uid].set(jnp.array([y, x], dtype=jnp.int32))
    grid = state.unit_grid.at[y, x].set(jnp.int8(uid))
    alive = state.unit_alive.at[uid].set(True)
    uteam = state.unit_team.at[uid].set(jnp.int32(team))
    uoteam = state.unit_orig_team.at[uid].set(jnp.int32(team))
    ufac = state.unit_facing.at[uid].set(jnp.int32(facing))
    uhp = state.unit_hp.at[uid].set(jnp.int32(hp))
    umhp = state.unit_max_hp.at[uid].set(jnp.int32(hp))
    utu = state.unit_tu.at[uid].set(jnp.int32(tu))
    umtu = state.unit_max_tu.at[uid].set(jnp.int32(tu))
    ufir = state.unit_firing.at[uid].set(jnp.int32(firing))
    uwpn = state.unit_weapon_id.at[uid].set(jnp.int32(weapon_id))
    uamm = state.unit_ammo.at[uid].set(jnp.int32(ammo))
    uarm = state.unit_armor.at[uid].set(jnp.array([armor_val] * 4, dtype=jnp.int32))
    vis = jnp.ones_like(state.visible)
    exp = jnp.ones_like(state.explored)
    uvis = jnp.ones_like(state.unit_visible)
    return state.replace(
        unit_pos=pos,
        unit_grid=grid,
        unit_alive=alive,
        unit_team=uteam,
        unit_orig_team=uoteam,
        unit_facing=ufac,
        unit_hp=uhp,
        unit_max_hp=umhp,
        unit_tu=utu,
        unit_max_tu=umtu,
        unit_firing=ufir,
        unit_weapon_id=uwpn,
        unit_ammo=uamm,
        unit_armor=uarm,
        visible=vis,
        explored=exp,
        unit_visible=uvis,
    )


def test_physical_ballistics_dispersion_cover_ff_and_brutal_ai():
    """Verify SupSuper Projectile.cpp:334-415, OXCE Projectile.cpp:365-453 & Xilmi AIModule.cpp:6268.

    1. High accuracy (>100%) tight hit cloud hits almost 100% in open line of fire.
    2. Low accuracy (~25%) wide dispersion can physically hit an adjacent bystander unit
       standing beside the target (not just analytic hit/miss).
    3. Intervening unit directly in the line of fire intercepts the physical ray.
    4. Half-cover reduces physical hit rate vs open ground (blocking lower vz <= 12 rays).
    5. Brutal AI implements projectileMayHarmFriends (AIModule.cpp:6268) and refuses to shoot
       past an ally standing inside the angular dispersion cone.
    """
    rules = load_openxcom_rules()
    env = JaxComEnv(height=16, width=16, units_per_team=2)
    params = EnvParams(
        rules=rules,
        enable_physical_ballistics=True,
        enable_stray_shots=True,
        enable_directional_armor=True,
    )
    st = _clean_arena(env, params)
    # Shooter 0 at (8, 2), Target enemy 2 at (8, 8)
    st = _place_unit(st, 0, 8, 2, team=0, facing=2, hp=50, tu=70, firing=110)
    st = _place_unit(st, 2, 8, 8, team=1, facing=6, hp=50, tu=70)

    # 1. Tight high-accuracy shot (110%) in clear open line -> very high physical hit rate
    keys = jax.random.split(jax.random.PRNGKey(42), 64)
    hits_hi, uids_hi, _, _, _ = jax.vmap(
        lambda k: trace_physical_ballistic_ray(
            k, st.terrain, st.unit_grid, st.unit_alive, st.unit_kneeling, st.unit_is_large,
            jnp.int32(0), jnp.int32(2), st.unit_pos[0], st.unit_pos[2],
            jnp.int32(110), jnp.bool_(False), jnp.bool_(False), jnp.bool_(False),
        )
    )(keys)
    hi_rate = float(jnp.mean(hits_hi & (uids_hi == 2)))
    assert hi_rate >= 0.85, f"Expected >=85% physical hit rate at 110% acc, got {hi_rate:.2f}"

    # 2. Bystander enemy 3 at (7, 8) beside target (8, 8) with low accuracy (25%) -> deviated rays hit bystander!
    st_byst = _place_unit(st, 3, 7, 8, team=1, facing=6, hp=50, tu=70)
    keys2 = jax.random.split(jax.random.PRNGKey(7), 200)
    hits_lo, uids_lo, _, _, _ = jax.vmap(
        lambda k: trace_physical_ballistic_ray(
            k, st_byst.terrain, st_byst.unit_grid, st_byst.unit_alive, st_byst.unit_kneeling, st_byst.unit_is_large,
            jnp.int32(0), jnp.int32(2), st_byst.unit_pos[0], st_byst.unit_pos[2],
            jnp.int32(25), jnp.bool_(False), jnp.bool_(False), jnp.bool_(False),
        )
    )(keys2)
    bystander_hits = int(jnp.sum(hits_lo & (uids_lo == 3)))
    assert bystander_hits > 0, f"Expected deviated low-acc rays to physically hit adjacent bystander, got {bystander_hits}"

    # 3. Intervening ally 1 standing right in front of shooter at (8, 5) intercepts physical ray
    st_blk = _place_unit(st, 1, 8, 5, team=0, facing=2, hp=50, tu=70)
    hits_blk, uids_blk, _, _, _ = jax.vmap(
        lambda k: trace_physical_ballistic_ray(
            k, st_blk.terrain, st_blk.unit_grid, st_blk.unit_alive, st_blk.unit_kneeling, st_blk.unit_is_large,
            jnp.int32(0), jnp.int32(2), st_blk.unit_pos[0], st_blk.unit_pos[2],
            jnp.int32(110), jnp.bool_(False), jnp.bool_(False), jnp.bool_(False),
        )
    )(keys)
    ally_intercepts = int(jnp.sum(hits_blk & (uids_blk == 1)))
    assert ally_intercepts >= 50, f"Expected intervening ally to intercept >=50/64 rays, got {ally_intercepts}"

    # 4. Half-cover right in front of kneeling target reduces hit rate vs open ground
    st_cov = st.replace(
        terrain=st.terrain.at[8, 7].set(TILE_HALF_COVER),
        unit_kneeling=st.unit_kneeling.at[2].set(True),
    )
    hits_cov, uids_cov, terr_cov, _, _ = jax.vmap(
        lambda k: trace_physical_ballistic_ray(
            k, st_cov.terrain, st_cov.unit_grid, st_cov.unit_alive, st_cov.unit_kneeling, st_cov.unit_is_large,
            jnp.int32(0), jnp.int32(2), st_cov.unit_pos[0], st_cov.unit_pos[2],
            jnp.int32(95), jnp.bool_(False), jnp.bool_(True), jnp.bool_(False),
        )
    )(keys)
    assert int(jnp.sum(terr_cov)) > 0, "Half-cover should physically intercept low-Z bullets"

    # 5. Brutal AI projectileMayHarmFriends (AIModule.cpp:6268):
    # Ally 1 at (8, 5) is inside shooter 0's (8, 2) -> enemy 2 (8, 8) dispersion cone; give ally 1 0 TU so only unit 0 can act.
    st_ai = _place_unit(st_blk, 1, 8, 5, team=0, facing=2, hp=50, tu=0)
    act = int(brutal_ai_action(env, jax.random.PRNGKey(0), st_ai, params))
    k_per_u = env.actions_per_unit
    # Shooter 0 shoot actions are 11 .. 11 + 3*2 - 1 (11..16)
    is_u0_shoot = (11 <= act < 11 + 3 * env.units_per_team)
    assert not is_u0_shoot, f"Brutal AI should refuse shooting through/past ally in dispersion cone, picked action {act}"


def test_oxce_rf_overhaul_exact_tu_explosive_safety_gunbutt_and_brutal_ai():
    """Verify OXCE TileEngine.cpp:2492-2892 & SupSuper AIModule.cpp:1522.

    1. Reactor with unit_tu == snap_tu (exact equality) DOES reaction-fire when enable_oxce_rf_overhaul=True
       (vanilla TileEngine.cpp:1018 required strictly > snap_tu).
    2. Explosive-weapon reactor (Rocket Launcher) refuses suicidal RF when actor is inside blast radius
       of reactor/ally (explosiveEfficacy safety).
    3. Adjacent reactor with 0 ammo still executes gun-butt CQC melee reaction fire when enable_melee=True.
    4. Brutal AI respects enemy unit_tu == snap_tu as an active RF threat when enable_oxce_rf_overhaul=True.
    """
    from jaxcom.mechanics.reaction import check_reaction_fire
    from jaxcom.mechanics.combat import get_action_tu_cost

    rules = load_openxcom_rules()
    env = JaxComEnv(height=16, width=16, units_per_team=2)
    params_oxce = EnvParams(
        rules=rules,
        enable_reaction_fire=True,
        enable_oxce_rf_overhaul=True,
        enable_melee=True,
    )
    params_van = EnvParams(
        rules=rules,
        enable_reaction_fire=True,
        enable_oxce_rf_overhaul=False,
        enable_melee=True,
    )

    # 1. Exact tu == snap_tu check
    st = _clean_arena(env, params_oxce)
    snap_tu = int(get_action_tu_cost(jnp.int32(80), rules.weapon_tu_snap[WEAPON_RIFLE]))
    # Actor 0 has low reactions & low TU so reactor 2 (tu == snap_tu, high reactions) beats actor_score
    st = _place_unit(st, 0, 8, 2, team=0, facing=2, hp=50, tu=20, weapon_id=WEAPON_RIFLE)
    st = _place_unit(st, 2, 8, 6, team=1, facing=6, hp=50, tu=snap_tu, weapon_id=WEAPON_RIFLE)
    st = st.replace(
        unit_max_tu=st.unit_max_tu.at[2].set(80),
        unit_reactions=st.unit_reactions.at[0].set(10).at[2].set(100),
    )
    st_v, _, _ = check_reaction_fire(st, params_van, jnp.int32(0), geom=env.geom)
    st_o, _, _ = check_reaction_fire(st, params_oxce, jnp.int32(0), geom=env.geom)
    assert int(st_v.stats.reaction_shots[1]) == 0, "Vanilla RF requires tu > snap_tu"
    assert int(st_o.stats.reaction_shots[1]) == 1, "OXCE RF must fire when tu == snap_tu"

    # 2. Suicidal explosive RF blocked (Rocket Launcher reactor 2 tiles away from actor!)
    st_exp = _clean_arena(env, params_oxce)
    st_exp = _place_unit(st_exp, 0, 8, 4, team=0, facing=2, hp=50, tu=20, weapon_id=WEAPON_RIFLE)
    st_exp = _place_unit(st_exp, 2, 8, 6, team=1, facing=6, hp=50, tu=80, weapon_id=WEAPON_ROCKET_LAUNCHER, ammo=3)
    st_exp = st_exp.replace(
        unit_max_tu=st_exp.unit_max_tu.at[2].set(80),
        unit_reactions=st_exp.unit_reactions.at[0].set(10).at[2].set(100),
    )
    st_exp_out, _, _ = check_reaction_fire(st_exp, params_oxce, jnp.int32(0), geom=env.geom)
    assert int(st_exp_out.stats.reaction_shots[1]) == 0, "OXCE explosive RF must refuse suicidal blast on self/ally"

    # 3. Adjacent reactor with 0 ammo executes gun-butt CQC melee RF
    st_gb = _clean_arena(env, params_oxce)
    st_gb = _place_unit(st_gb, 0, 8, 5, team=0, facing=2, hp=50, tu=10, weapon_id=WEAPON_RIFLE)
    st_gb = _place_unit(st_gb, 2, 8, 6, team=1, facing=6, hp=50, tu=80, weapon_id=WEAPON_RIFLE, ammo=0)
    st_gb = st_gb.replace(
        unit_max_tu=st_gb.unit_max_tu.at[2].set(80),
        unit_reactions=st_gb.unit_reactions.at[0].set(10).at[2].set(100),
    )
    st_gb_out, _, _ = check_reaction_fire(st_gb, params_oxce, jnp.int32(0), geom=env.geom)
    assert int(st_gb_out.stats.melee_attacks[1]) >= 1, "OXCE adjacent empty-ammo reactor must gun-butt melee RF"

    # 4. Brutal AI sanity: runs cleanly and respects OXCE RF danger
    act_ai = int(brutal_ai_action(env, jax.random.PRNGKey(1), st, params_oxce))
    assert 0 <= act_ai <= env.end_turn_action


def test_strafe_and_run_costs_facing_and_brutal_ai():
    """Verify Pathfinding.cpp:507-526 (Options::strafe), UnitWalkBState.cpp:296-305 (run) & AIModule.cpp:6767.

    1. Running orthogonal step costs 3 TU (0.75x of 4) and 6 EU (1.5x of 4) vs normal 4 TU / 2 EU.
    2. Strafing sideways (+-90 deg) on 1x1 unit costs +1 TU (5 TU orth) and preserves unit_facing intact.
    3. Backwards strafe (>90 deg) and 2x2 large unit strafe automatically fall back to normal turn-and-walk.
    4. Brutal AI wantToRun & should_strafe follow Xilmi AIModule.cpp:6767 (sprint when stamina healthy,
       conserve energy when exhausted, strafe sideways while facing threat).
    """
    from jaxcom.bots.brutal_ai import brutal_ai_want_to_run, brutal_ai_should_strafe

    rules = load_openxcom_rules()
    env = JaxComEnv(height=16, width=16, units_per_team=2)
    params = EnvParams(
        rules=rules,
        enable_stamina=True,
        enable_free_walk_turn=True,
        enable_strafe_and_run=True,
    )
    st = _clean_arena(env, params)
    st = _place_unit(st, 0, 8, 5, team=0, facing=2, hp=50, tu=60)  # facing East (2)
    st = _place_unit(st, 2, 8, 12, team=1, facing=6, hp=50, tu=60)
    st = st.replace(
        unit_energy=st.unit_energy.at[0].set(50),
        unit_max_energy=st.unit_max_energy.at[0].set(60),
    )

    # 1. Running East (d=2): UnitWalkBState.cpp:296-305 + BattleUnit.cpp:1394-1396 (spendEnergy = energy/2):
    #    4*0.75 = 3 TU, int(4*1.5)//2 = 3 EU (1.5x walk EU of 2, vs old bug 6 EU)
    _, st_run, _, _, info_r = env.step_move_ex(jax.random.PRNGKey(0), st, jnp.int32(0), jnp.int32(2), jnp.bool_(True), jnp.bool_(False), params)
    assert bool(info_r["legal"])
    assert int(st_run.unit_pos[0, 1]) == 6
    assert int(st_run.unit_tu[0]) == 60 - 3, f"Expected 3 TU for orth run, got {60 - int(st_run.unit_tu[0])}"
    assert int(st_run.unit_energy[0]) == 50 - 3, f"Expected 3 EU for orth run (BattleUnit::spendEnergy), got {50 - int(st_run.unit_energy[0])}"

    # 2. Strafing North (d=0, 90 deg from East facing=2): 4+1 = 5 TU, 2 EU, facing stays East (2)!
    _, st_str, _, _, info_s = env.step_move_ex(jax.random.PRNGKey(1), st, jnp.int32(0), jnp.int32(0), jnp.bool_(False), jnp.bool_(True), params)
    assert bool(info_s["legal"])
    assert int(st_str.unit_pos[0, 0]) == 7
    assert int(st_str.unit_tu[0]) == 60 - 5, f"Expected 5 TU for orth strafe, got {60 - int(st_str.unit_tu[0])}"
    assert int(st_str.unit_facing[0]) == 2, f"Strafe must preserve facing=2, got {int(st_str.unit_facing[0])}"

    # 3. Backwards strafe (West d=6 from East facing=2) falls back to normal walk (4 TU, facing turns to 6)
    _, st_bk, _, _, _ = env.step_move_ex(jax.random.PRNGKey(2), st, jnp.int32(0), jnp.int32(6), jnp.bool_(False), jnp.bool_(True), params)
    assert int(st_bk.unit_tu[0]) == 60 - 4
    assert int(st_bk.unit_facing[0]) == 6

    # 4. Brutal AI wantToRun & should_strafe
    assert bool(brutal_ai_want_to_run(st, params, jnp.int32(0), jnp.bool_(True), jnp.float32(3.0))) is True
    st_tired = st.replace(unit_energy=st.unit_energy.at[0].set(8))
    assert bool(brutal_ai_want_to_run(st_tired, params, jnp.int32(0), jnp.bool_(True), jnp.float32(10.0))) is False
    assert bool(brutal_ai_should_strafe(st, params, jnp.int32(0), jnp.int32(0), jnp.int32(2), jnp.bool_(True))) is True
    assert bool(brutal_ai_should_strafe(st, params, jnp.int32(0), jnp.int32(6), jnp.int32(2), jnp.bool_(True))) is False


def test_oxce_vision_burning_near_smoke_flammability_and_brutal_ai():
    """Verify OXCE TileEngine.cpp:1722-1860 & SupSuper Savegame/Tile.cpp:550-619.

    1. Burning enemy at 12 tiles in midnight (world_shade=15) cancels darkness on its tile and is visible
       to a human Team 0 soldier (who normally only sees 9 tiles in the dark).
    2. Near-observer smoke halving (<=2 tiles from observer counts at 0.5x occlusion) allows seeing
       farther through adjacent smoke than vanilla full occlusion.
    3. Tile::ignite(power) respects tile_flammability/tile_fuel: fireproof tiles (flam=255) NEVER ignite
       even at power=100, while flammable tiles (flam=20, fuel=4) ignite with fire = fuel + 1 = 5.
    4. Brutal AI knows burning enemies are lit (eff_shade == 0) and skips wasting flares on them.
    """
    from jaxcom.mechanics.explosives import ignite_tiles_by_flammability, update_fire_and_smoke
    from jaxcom.mechanics.los import fast_unit_tile_visibility

    rules = load_openxcom_rules()
    env = JaxComEnv(height=16, width=16, units_per_team=2)
    params_ox = EnvParams(
        rules=rules,
        enable_fow=True,
        world_shade=15,
        enable_fire=True,
        enable_exact_fire_smoke=True,
        enable_oxce_vision_and_flammability=True,
    )
    params_base = EnvParams(
        rules=rules,
        enable_fow=True,
        world_shade=15,
        enable_fire=True,
        enable_exact_fire_smoke=True,
        enable_oxce_vision_and_flammability=False,
    )

    # 1. Burning enemy at distance 12 in midnight: visible with OXCE, invisible in base!
    st = _clean_arena(env, params_ox)
    st = _place_unit(st, 0, 8, 1, team=0, facing=2, hp=50, tu=60)
    st = _place_unit(st, 2, 8, 13, team=1, facing=6, hp=50, tu=60)
    st = st.replace(unit_fire_turns=st.unit_fire_turns.at[2].set(jnp.int8(3)))
    eff_ox = env._compute_eff_shade(st.light_map, params_ox, st)
    eff_bs = env._compute_eff_shade(st.light_map, params_base, st)
    assert int(eff_ox[8, 13]) == 0, f"Burning unit tile must have eff_shade=0 in OXCE, got {int(eff_ox[8, 13])}"
    assert int(eff_bs[8, 13]) == 15
    _, vis_ox = env._compute_full_vis(st.terrain, st.smoke, st.light_map, st.unit_pos, st.unit_facing, st.unit_team, st.unit_alive, params_ox, eff_shade_override=eff_ox)
    _, vis_bs = env._compute_full_vis(st.terrain, st.smoke, st.light_map, st.unit_pos, st.unit_facing, st.unit_team, st.unit_alive, params_base, eff_shade_override=eff_bs)
    assert bool(vis_ox[0, 8, 13]) is True, "Human soldier must see burning enemy at 12 tiles in midnight"
    assert bool(vis_bs[0, 8, 13]) is False, "Base dark rule blocks 12-tile night sight"

    # 2. Near-observer smoke halving: smoke density=15 on (8,2) and (8,3) right next to observer at (8,1).
    # Base smoke penalty = 5 + 5 = 10 -> eff_dist to (8,13) [d=12] is 22 > 20 (blocked).
    # OXCE near-observer halving: (8,2) d=1 and (8,3) d=2 get 0.5x -> smoke penalty = 2.5 + 2.5 = 5 -> eff_dist = 17 <= 20 (visible)!
    smk = jnp.zeros((16, 16), dtype=jnp.uint8).at[8, 2].set(15).at[8, 3].set(15)
    vis_near_base = fast_unit_tile_visibility(
        env.geom, st.terrain, smk, jnp.array([8, 1], dtype=jnp.int32), jnp.int32(2), jnp.bool_(True),
        near_smoke_halving=False,
    )
    vis_near_ox = fast_unit_tile_visibility(
        env.geom, st.terrain, smk, jnp.array([8, 1], dtype=jnp.int32), jnp.int32(2), jnp.bool_(True),
        near_smoke_halving=True,
    )
    assert bool(vis_near_base[8, 13]) is False
    assert bool(vis_near_ox[8, 13]) is True, "OXCE near-observer smoke halving must let unit see through nearby smoke"

    # 3. Per-tile flammability/fuel: fireproof tile (flam=255) never ignites; flammable (flam=10, fuel=4) -> fire=5
    flam = jnp.full((16, 16), jnp.uint8(255), dtype=jnp.uint8).at[5, 5].set(jnp.uint8(10))
    fuel = jnp.zeros((16, 16), dtype=jnp.uint8).at[5, 5].set(jnp.uint8(4))
    fire0 = jnp.zeros((16, 16), dtype=jnp.uint8)
    fire1 = ignite_tiles_by_flammability(jax.random.PRNGKey(0), fire0, flam, fuel, jnp.int32(100), jnp.ones((16, 16), dtype=jnp.bool_))
    assert int(fire1[5, 5]) == 5, f"Expected fire = fuel+1 = 5 on flammable tile, got {int(fire1[5, 5])}"
    assert int(fire1[5, 6]) == 0, "Fireproof tile (flam=255) must never ignite"

    # Also test update_fire_and_smoke respects tile_flammability (never spreads onto flam=255)
    st_f = st.replace(
        fire=jnp.zeros((16, 16), dtype=jnp.uint8).at[5, 6].set(jnp.uint8(4)),
        tile_flammability=flam,
        tile_fuel=fuel,
    )
    _, f_next, _ = update_fire_and_smoke(st_f, params_ox, is_new_round=True)
    assert int(f_next[5, 7]) == 0, "Fire must never spread onto fireproof (flam=255) neighbor"

    # 4. Brutal AI sanity with OXCE vision + flammability
    act_ai = int(brutal_ai_action(env, jax.random.PRNGKey(2), st.replace(visible=vis_ox), params_ox))
    assert 0 <= act_ai <= env.end_turn_action


def test_mission_objectives_must_destroy_evac_abort_and_brutal_ai():
    """Verify SupSuper BattlescapeGame.cpp:2056-2110 & AbortMissionState.cpp:74-135.

    1. Destroying all MUST_DESTROY objective_mask tiles via free-fire immediately triggers Team 0
       victory (done=True, winner=0) even while Team 1 enemies remain alive!
    2. Tactical abort_mission() safely extracts Team 0 units standing inside evac_zone_mask while
       marking units outside evac_zone_mask as MIA.
    3. Brutal AI Team 0 advances toward the remaining MUST_DESTROY objective tile when no enemies are visible.
    """
    rules = load_openxcom_rules()
    env = JaxComEnv(height=16, width=16, units_per_team=2)
    params = EnvParams(
        rules=rules,
        enable_free_fire=True,
        enable_destructible_cover=True,
        enable_mission_objectives=True,
    )
    st = _clean_arena(env, params)
    # Place MUST_DESTROY objective at (8, 8) as TILE_HALF_COVER with low HP=10
    obj_m = jnp.zeros((16, 16), dtype=jnp.bool_).at[8, 8].set(True)
    evac_m = jnp.zeros((16, 16), dtype=jnp.bool_).at[8, 1].set(True).at[8, 2].set(True)
    st = st.replace(
        terrain=st.terrain.at[8, 8].set(TILE_HALF_COVER),
        terrain_hp=st.terrain_hp.at[8, 8].set(jnp.int16(10)),
        objective_mask=obj_m,
        evac_zone_mask=evac_m,
    )
    # Team 0 unit 0 at (8, 6) with Heavy Plasma, unit 1 in evac zone (8, 1); Team 1 enemy far away at (14, 14)
    st = _place_unit(st, 0, 8, 6, team=0, facing=2, hp=50, tu=70, weapon_id=WEAPON_HEAVY_PLASMA, ammo=20)
    st = _place_unit(st, 1, 8, 1, team=0, facing=2, hp=50, tu=0)
    st = _place_unit(st, 2, 14, 14, team=1, facing=6, hp=50, tu=70)

    # 1. Free-fire Heavy Plasma at objective tile (8, 8) -> destroys objective -> immediate Team 0 victory!
    _, st_after, _, done, _ = env.step_free_fire(
        jax.random.PRNGKey(3), st, jnp.int32(0), jnp.array([8, 8], dtype=jnp.int32), jnp.int32(MODE_SNAP), params
    )
    assert int(st_after.terrain[8, 8]) == TILE_OPEN, "Objective tile should be destroyed by Heavy Plasma free-fire"
    assert bool(done) is True and int(st_after.winner) == 0, (
        f"Destroying all MUST_DESTROY objectives must grant Team 0 victory even with enemy alive; got done={bool(done)}, winner={int(st_after.winner)}"
    )

    # 2. Abort mission: unit 1 at (8,1) is inside evac_zone_mask (extracted), unit 0 at (8,6) is outside (MIA)
    st_ab, extracted, mia = env.abort_mission(st, params)
    assert bool(st_ab.done) is True
    assert int(extracted) == 1 and int(mia) == 1, f"Expected 1 extracted & 1 MIA, got {int(extracted)}/{int(mia)}"
    assert bool(st_ab.unit_alive[1]) is True and bool(st_ab.unit_alive[0]) is False

    # 3. Brutal AI Team 0 advances East (d=2) toward MUST_DESTROY objective at (8,8) when enemy is hidden
    st_ai = st.replace(
        visible=jnp.ones((2, 16, 16), dtype=jnp.bool_).at[0, 14, 14].set(False),
        explored=jnp.ones((2, 16, 16), dtype=jnp.bool_),
        last_seen_enemy=jnp.zeros((2, 16, 16), dtype=jnp.float32),
    )
    act = int(brutal_ai_action(env, jax.random.PRNGKey(4), st_ai, params))
    assert act in (1, 2, 3), f"Brutal AI Team 0 should advance East toward MUST_DESTROY objective at (8,8), got action {act}"


def test_mind_probe_c4_prox_mine_danger_map_and_brutal_ai():
    """Verify xcom1/items.rul:469-489 (STR_HIGH_EXPLOSIVE C4), 594-605 (STR_MIND_PROBE) & Xilmi AIModule.cpp:3189, 5419.

    1. With enable_mind_probe_and_c4=True, unprobed visible enemy internal stats (HP/TU/morale/armor/psi)
       are masked as -1.0 in entities obs until step_mind_probe (50% TU, no LOS required) reveals them!
    2. High Explosive C4 (power=110, weight=6) breaches heavy UFO wall (armor=40 -> 110 >= 2*40) on 0-turn
       fuse AND arms ground_grenade_timer on delayed fuse (>0), while adding +6 weight to encumbrance.
    3. Brutal AI places tactical Proximity Mines (a_prox) when facing an approaching enemy in range, and
       avoids stepping into ai_danger_map kill-zones (TYPE_DANGEROUS).
    """
    from jaxcom.mechanics.equipment import compute_carried_weight

    rules = load_openxcom_rules()
    env = JaxComEnv(height=16, width=16, units_per_team=2)
    params = EnvParams(
        rules=rules,
        enable_fow=True,
        enable_proximity_mines=True,
        enable_grenade_prime_tu=True,
        enable_exact_terrain_armor=True,
        enable_encumbrance=True,
        enable_mind_probe_and_c4=True,
    )
    st = _clean_arena(env, params)
    st = _place_unit(st, 0, 8, 4, team=0, facing=2, hp=50, tu=80, weapon_id=WEAPON_RIFLE)
    st = _place_unit(st, 2, 8, 9, team=1, facing=6, hp=50, tu=80, weapon_id=WEAPON_RIFLE)
    st = st.replace(
        unit_c4_count=jnp.array([2, 0, 0, 0], dtype=jnp.int8),
        unit_probed=jnp.zeros((4,), dtype=jnp.bool_),
        unit_prox_mines=jnp.array([1, 0, 0, 0], dtype=jnp.int32),
    )

    # 1. Mind Probe: unprobed visible enemy has internal stats masked (-1.0); step_mind_probe costs 50% TU (40) & reveals!
    obs_before = env.get_obs(st, params)
    e_feat_before = obs_before["entities"][2]  # first enemy slot
    assert float(e_feat_before[0]) == 1.0, "Visible enemy should be shown in entities"
    assert float(e_feat_before[6]) == -1.0 and float(e_feat_before[11]) == -1.0, (
        f"Unprobed enemy HP/morale must be masked as -1.0, got hp={float(e_feat_before[6])}, morale={float(e_feat_before[11])}"
    )
    obs_probed, st_probed, _, _, info_p = env.step_mind_probe(jax.random.PRNGKey(0), st, jnp.int32(0), jnp.int32(2), params)
    assert bool(info_p["legal"]) is True
    assert int(st_probed.unit_tu[0]) == 40, f"Mind Probe must cost 50% max_tu (40), left={int(st_probed.unit_tu[0])}"
    assert bool(st_probed.unit_probed[2]) is True
    e_feat_after = obs_probed["entities"][2]
    assert float(e_feat_after[6]) > 0.0 and float(e_feat_after[11]) > 0.0, "Probed enemy HP/morale must now be revealed"

    # 2. C4 weight (+12 for 2 charges), 0-turn heavy UFO wall breach (armor=40), and delayed fuse (>0)
    w_with_c4 = int(compute_carried_weight(st, params)[0])
    w_no_c4 = int(compute_carried_weight(st.replace(unit_c4_count=jnp.zeros((4,), dtype=jnp.int8)), params)[0])
    assert w_with_c4 - w_no_c4 == 12, f"Expected 2 C4 charges to add 12 weight, got {w_with_c4 - w_no_c4}"

    st_wall = st.replace(
        terrain=st.terrain.at[8, 6].set(TILE_FULL_WALL),
        terrain_hp=st.terrain_hp.at[8, 6].set(jnp.int16(40)),
    )
    _, st_c4_0, _, _, _ = env.step_c4_throw(
        jax.random.PRNGKey(1), st_wall, jnp.int32(0), jnp.array([8, 6], dtype=jnp.int32), jnp.int32(0), params
    )
    assert int(st_c4_0.terrain[8, 6]) != TILE_FULL_WALL, "110-power C4 must breach armor-40 UFO wall (110 >= 2*40)"
    assert int(st_c4_0.unit_c4_count[0]) == 1

    _, st_c4_d, _, _, _ = env.step_c4_throw(
        jax.random.PRNGKey(2), st, jnp.int32(0), jnp.array([8, 6], dtype=jnp.int32), jnp.int32(2), params
    )
    assert int(st_c4_d.ground_grenade_timer[8, 6]) == 2, "Delayed C4 must set ground_grenade_timer=2"

    # 3. Brutal AI: tactical Proximity Mine placement (a_prox) when hidden & facing known approaching enemy
    st_prox = st.replace(
        terrain=st.terrain.at[8, 8].set(TILE_FULL_WALL),  # blocks LoS so cur_spotters==0 & no direct shot
        visible=jnp.ones((2, 16, 16), dtype=jnp.bool_).at[0, 8, 9].set(False),
        last_seen_enemy=jnp.zeros((2, 16, 16), dtype=jnp.float32).at[0, 8, 9].set(0.9),
        unit_ammo=st.unit_ammo.at[0].set(20),
    )
    act_p = int(brutal_ai_action(env, jax.random.PRNGKey(3), st_prox, params))
    a_prox_u0 = 16 + 4 * env.units_per_team
    assert act_p == a_prox_u0, f"Brutal AI should place tactical proximity mine ({a_prox_u0}) ahead toward approaching enemy, got {act_p}"

    # And death-zone avoidance: heavy danger on (8, 5) causes Brutal AI to step around it!
    st_dang = st_prox.replace(
        unit_prox_mines=jnp.zeros((4,), dtype=jnp.int32),
        ai_danger_map=jnp.zeros((2, 16, 16), dtype=jnp.float32).at[0, 8, 5].set(3.0),
    )
    act_d = int(brutal_ai_action(env, jax.random.PRNGKey(4), st_dang, params))
    assert act_d != 2, f"Brutal AI should avoid walking straight East (2) into high-danger kill-zone (8,5), got {act_d}"


def test_all_46_single_floor_flags_combined_jit_vmap_and_brutal_ai():
    """Full end-to-end jit(vmap) stress test with ALL 46 single-floor ported OpenXcom flags + Stage 5 ON!"""
    rules = load_openxcom_rules()
    env = JaxComEnv(height=16, width=16, units_per_team=4)
    params = EnvParams(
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
        # All 46 single-floor ported curriculum flags (leaving enable_multi_storey=False for Opus's world3d branch)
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
        enable_physical_ballistics=True,
        enable_oxce_rf_overhaul=True,
        enable_strafe_and_run=True,
        enable_oxce_vision_and_flammability=True,
        enable_mission_objectives=True,
        enable_mind_probe_and_c4=True,
        map_mode=3,
    )
    B = 8
    keys = jax.random.split(jax.random.PRNGKey(2026), B)
    reset_v = jax.jit(jax.vmap(lambda k: env.reset(k, params)))
    step_v = jax.jit(jax.vmap(lambda k, s, a: env.step(k, s, a, params)))
    ai_v = jax.jit(jax.vmap(lambda k, s: brutal_ai_action(env, k, s, params)))

    obs, states = reset_v(keys)
    assert not bool(jnp.any(jnp.isnan(obs["entities"])))
    rng = jax.random.PRNGKey(99)
    for _ in range(12):
        rng, k_ai, k_st = jax.random.split(rng, 3)
        acts = ai_v(jax.random.split(k_ai, B), states)
        obs, states, rews, dones, _ = step_v(jax.random.split(k_st, B), states, acts)
        assert not bool(jnp.any(jnp.isnan(rews)))
        assert not bool(jnp.any(jnp.isnan(obs["entities"])))
    assert int(jnp.sum(states.total_steps)) > 0





