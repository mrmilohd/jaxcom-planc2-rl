"""Unit tests verifying exact OpenXcom mechanics, JIT/vmap/scan purity, and PPO smoke run."""

import jax
import jax.numpy as jnp
import numpy as np

from jaxcom.rules import load_openxcom_rules, WEAPON_RIFLE, ARMOR_NONE
from jaxcom.state import EnvParams, TILE_OPEN, TILE_HALF_COVER, TILE_FULL_WALL, SIDE_FRONT, SIDE_REAR, SIDE_LEFT, SIDE_RIGHT
from jaxcom.mechanics.los import in_view_sector, has_los, direction_from_delta
from jaxcom.mechanics.combat import get_firing_accuracy, compute_hit_side
from jaxcom.mechanics.reaction import reaction_score, check_reaction_fire
from jaxcom.env import JaxComEnv
from jaxcom.bots.heuristic import random_bot_action, greedy_bot_action, tactical_bot_action
from jaxcom.agents.ppo import PPOConfig, train_ppo
from jaxcom.eval.analysis import PolicySpec, compute_cross_play_matrix


def test_yaml_rules_load_exact_openxcom_values():
    rules = load_openxcom_rules()
    # Exact Rifle stats from OpenXcom/bin/standard/xcom1/items.rul
    assert int(rules.weapon_power[WEAPON_RIFLE]) == 30
    assert int(rules.weapon_acc_snap[WEAPON_RIFLE]) == 60
    assert int(rules.weapon_acc_auto[WEAPON_RIFLE]) == 35
    assert int(rules.weapon_acc_aimed[WEAPON_RIFLE]) == 110
    assert int(rules.weapon_tu_snap[WEAPON_RIFLE]) == 25
    assert int(rules.weapon_tu_auto[WEAPON_RIFLE]) == 35
    assert int(rules.weapon_tu_aimed[WEAPON_RIFLE]) == 80
    # Exact Unarmored (STR_NONE_UC) from armors.rul: 12/8/5/8
    assert list(map(int, rules.armor_sides[ARMOR_NONE])) == [12, 8, 5, 8]


def test_exact_openxcom_90deg_vision_cone_and_wall_los():
    origin = jnp.array([5, 5], dtype=jnp.int32)
    # Facing East (dir=2): (5, 9) is inside, (1, 9) is on 45-deg edge (inside), (0, 9) outside, (5, 2) behind
    assert bool(in_view_sector(origin, jnp.int32(2), jnp.array([5, 9])))
    assert bool(in_view_sector(origin, jnp.int32(2), jnp.array([1, 9])))
    assert not bool(in_view_sector(origin, jnp.int32(2), jnp.array([0, 9])))
    assert not bool(in_view_sector(origin, jnp.int32(2), jnp.array([5, 2])))

    # Wall blocks LoS, half cover does not
    terrain = jnp.full((12, 12), TILE_OPEN, dtype=jnp.uint8)
    smoke = jnp.zeros((12, 12), dtype=jnp.uint8)
    assert bool(has_los(terrain, smoke, jnp.array([5, 2]), jnp.array([5, 9])))

    terrain_cov = terrain.at[5, 5].set(TILE_HALF_COVER)
    assert bool(has_los(terrain_cov, smoke, jnp.array([5, 2]), jnp.array([5, 9])))

    terrain_wall = terrain.at[5, 5].set(TILE_FULL_WALL)
    assert not bool(has_los(terrain_wall, smoke, jnp.array([5, 2]), jnp.array([5, 9])))


def test_exact_openxcom_accuracy_and_directional_armor():
    # Exact BattleUnit::getFiringAccuracy: firing=60, snap=60 -> 36; kneeling (+15%) -> 41
    acc_stand = int(get_firing_accuracy(jnp.int32(60), jnp.int32(60), jnp.bool_(False), jnp.int32(40), jnp.int32(40), jnp.int32(0)))
    acc_kneel = int(get_firing_accuracy(jnp.int32(60), jnp.int32(60), jnp.bool_(True), jnp.int32(40), jnp.int32(40), jnp.int32(0)))
    assert acc_stand == 36
    assert acc_kneel == 41

    # Shooter directly East of target facing East -> FRONT; target facing West -> REAR
    k = jax.random.PRNGKey(0)
    shooter = jnp.array([5, 9], dtype=jnp.int32)
    target = jnp.array([5, 5], dtype=jnp.int32)
    assert int(compute_hit_side(k, shooter, target, jnp.int32(2))) == SIDE_FRONT
    assert int(compute_hit_side(k, shooter, target, jnp.int32(6))) == SIDE_REAR
    assert int(compute_hit_side(k, shooter, target, jnp.int32(0))) == SIDE_RIGHT
    assert int(compute_hit_side(k, shooter, target, jnp.int32(4))) == SIDE_LEFT


def test_exact_openxcom_reaction_fire_triggers_and_spends_tu():
    rules = load_openxcom_rules()
    params = EnvParams(rules=rules, enable_fow=True, enable_reaction_fire=True)
    env = JaxComEnv(height=12, width=12, units_per_team=2)
    _, state = env.reset(jax.random.PRNGKey(7), params)

    # Clear map & place unit 0 (T0) in front of unit 2 (T1) who has full TUs & high reactions
    terrain = jnp.full((12, 12), TILE_OPEN, dtype=jnp.uint8)
    ugrid = jnp.full((12, 12), jnp.int8(-1), dtype=jnp.int8)
    pos = jnp.array([[5, 2], [0, 0], [5, 7], [11, 11]], dtype=jnp.int32)
    for i in range(4):
        ugrid = ugrid.at[pos[i, 0], pos[i, 1]].set(jnp.int8(i))
    state = state.replace(
        terrain=terrain,
        unit_grid=ugrid,
        unit_pos=pos,
        unit_facing=jnp.array([2, 2, 6, 6], dtype=jnp.int32),
        unit_tu=jnp.array([20, 50, 60, 50], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_reactions=jnp.array([30, 30, 80, 30], dtype=jnp.int32),
    )
    # Reactor score (80 * 60/60 = 80) >> actor score (30 * 20/60 = 10) -> must fire reaction shot(s)!
    s_after, _, _ = jax.jit(check_reaction_fire)(state, params, jnp.int32(0))
    assert int(s_after.stats.reaction_shots[1]) >= 1
    assert int(s_after.unit_tu[2]) < 60


def test_jit_vmap_rollout_and_ppo_smoke():
    rules = load_openxcom_rules()
    params = EnvParams(rules=rules, enable_fow=True, enable_reaction_fire=True)
    env = JaxComEnv(height=12, width=12, units_per_team=3)

    # Verify vmap reset + step produces zero NaNs
    keys = jax.random.split(jax.random.PRNGKey(1), 16)
    obs, states = jax.jit(jax.vmap(env.reset, in_axes=(0, None)))(keys, params)
    acts = jax.jit(jax.vmap(lambda k, s: tactical_bot_action(env, k, s, params)))(keys, states)
    obs2, states2, rews, dones, _ = jax.jit(jax.vmap(env.step, in_axes=(0, 0, 0, None)))(keys, states, acts, params)
    assert not bool(jnp.any(jnp.isnan(obs2["spatial"])))
    assert not bool(jnp.any(jnp.isnan(rews)))

    # Quick PPO + MMD + cross-play smoke check
    cfg = PPOConfig(
        mode="mmd",
        num_envs=8,
        num_steps=16,
        num_updates=2,
        update_epochs=2,
        num_minibatches=2,
        hidden_dim=32,
        log_interval=1,
    )
    res = train_ppo(env, params, cfg, verbose=False)
    assert len(res["history"]) == 2
    assert not np.isnan(res["history"][-1]["pg_loss"])

    policies = [
        PolicySpec("Random", "random"),
        PolicySpec("Greedy", "greedy"),
        PolicySpec("Tactical", "tactical"),
    ]
    cp = compute_cross_play_matrix(env, params, policies, num_games=8, verbose=False)
    assert cp["payoff"].shape == (3, 3)
    assert np.isclose(np.sum(cp["nash"]), 1.0)
    assert np.isclose(np.sum(cp["alpha_rank"]), 1.0)


def test_stage2_grenades_smoke_los_and_destructible_cover():
    from jaxcom.mechanics.explosives import resolve_he_grenade, resolve_smoke_grenade
    from jaxcom.eval.probing import evaluate_fow_concept_probes
    from jaxcom.agents.networks import TacticalActorCritic

    rules = load_openxcom_rules()
    params = EnvParams(
        rules=rules,
        enable_fow=True,
        enable_reaction_fire=True,
        enable_grenades=True,
        enable_destructible_cover=True,
    )
    env = JaxComEnv(height=12, width=12, units_per_team=2)
    obs, state = env.reset(jax.random.PRNGKey(42), params)
    assert obs["spatial"].shape == (12, 12, 19)
    assert obs["entities"].shape == (4, 32)
    assert int(state.unit_he_grenades[0]) == 1
    assert int(state.unit_smoke_grenades[0]) == 1

    # Put a half-cover wall next to target & detonate HE grenade -> cover must break!
    terrain = jnp.full((12, 12), TILE_OPEN, dtype=jnp.uint8).at[5, 6].set(TILE_HALF_COVER)
    thp = jnp.zeros((12, 12), dtype=jnp.int16).at[5, 6].set(jnp.int16(10))
    state = state.replace(terrain=terrain, terrain_hp=thp)
    st_after_he, _, _, _, _ = jax.jit(resolve_he_grenade)(state, params, jnp.int32(0), jnp.array([5, 6], dtype=jnp.int32))
    assert int(st_after_he.terrain[5, 6]) == TILE_OPEN
    assert int(st_after_he.stats.he_grenades_thrown[0]) == 1
    assert int(st_after_he.stats.cover_destroyed[0]) >= 1

    # Deploy Smoke Grenade between (5, 1) and (5, 10) -> must block LoS via OpenXcom smoke // 3 rule!
    st_clear = state.replace(terrain=jnp.full((12, 12), TILE_OPEN, dtype=jnp.uint8), smoke=jnp.zeros((12, 12), dtype=jnp.uint8))
    assert bool(has_los(st_clear.terrain, st_clear.smoke, jnp.array([5, 1]), jnp.array([5, 10])))
    st_smoked = jax.jit(resolve_smoke_grenade)(st_clear, params, jnp.int32(0), jnp.array([5, 5], dtype=jnp.int32))
    assert int(st_smoked.smoke[5, 5]) == 15
    assert int(st_smoked.stats.smoke_grenades_thrown[0]) == 1
    # Distance 9 + 3 tiles of density 15 (15//3 = 5 each -> +15) = 24 > 20 -> blocked!
    assert not bool(has_los(st_smoked.terrain, st_smoked.smoke, jnp.array([5, 1]), jnp.array([5, 10])))

    # Verify hidden-state concept probing runs cleanly without NaNs
    net = TacticalActorCritic(num_actions=env.num_actions, hidden_dim=32, use_gru=True, use_asymmetric_critic=True)
    ob_b = jax.tree_util.tree_map(lambda x: x[None, ...], obs)
    p_init = net.init(jax.random.PRNGKey(0), ob_b, net.init_carry(1, 32), jnp.zeros((1,), dtype=jnp.bool_))
    probe = evaluate_fow_concept_probes(env, params, net, p_init, hidden_dim=32, num_envs=8, num_steps=16)
    assert np.isfinite(probe["probe_hp_diff_r2"])
    assert np.isfinite(probe["probe_unseen_rf_r2"])


def test_stage3_asymmetric_night_flares_stamina_doors_and_stray_shots():
    """Verify all 5 Stage 3 OpenXcom C++ mechanics against exact xcom1 rules & formulas."""
    from jaxcom.rules import WEAPON_PLASMA_PISTOL, ARMOR_PERSONAL, ARMOR_SECTOID
    from jaxcom.state import TILE_DOOR_CLOSED
    from jaxcom.mechanics.explosives import resolve_electro_flare
    from jaxcom.mechanics.combat import resolve_fire_action

    rules = load_openxcom_rules()
    # Exact STR_PLASMA_PISTOL & STR_ALIEN_GRENADE & STR_ELECTRO_FLARE values from xcom1/items.rul
    assert int(rules.weapon_power[WEAPON_PLASMA_PISTOL]) == 52
    assert int(rules.alien_grenade_power) == 90
    assert int(rules.flare_power) == 15

    # 1. Asymmetric X-COM vs Sectoids + Midnight (world_shade=15) + Stamina + Doors + Stray Shots
    params = EnvParams(
        rules=rules,
        enable_fow=True,
        enable_reaction_fire=True,
        enable_grenades=True,
        enable_destructible_cover=True,
        asymmetric_mode=True,
        team0_weapon_id=WEAPON_RIFLE,
        team1_weapon_id=WEAPON_PLASMA_PISTOL,
        team0_armor_id=ARMOR_PERSONAL,
        team1_armor_id=ARMOR_SECTOID,
        world_shade=15,
        enable_stamina=True,
        enable_doors=True,
        enable_stray_shots=True,
    )
    env = JaxComEnv(height=12, width=12, units_per_team=2, enable_fow=True)
    obs, state = env.reset(jax.random.PRNGKey(123), params)

    # Pure symbolic grid + entity tensors (no images!)
    assert obs["spatial"].shape == (12, 12, 19)
    assert obs["entities"].shape == (4, 32)
    # Closed bulkhead doors spawned on map
    assert int(jnp.sum(state.terrain == TILE_DOOR_CLOSED)) >= 1
    # Humans get 2 Electro-Flares at night; Sectoids have darkvision (0 flares) & exact Sectoid stats
    assert int(state.unit_flares[0]) == 2
    assert int(state.unit_flares[2]) == 0
    assert int(state.unit_max_hp[2]) == 30
    assert int(state.unit_max_energy[2]) == 90

    # 2. Asymmetric Night Vision & Electro-Flare Illumination (TileEngine.cpp#L401-L408)
    terrain = jnp.full((12, 12), TILE_OPEN, dtype=jnp.uint8)
    ugrid = jnp.full((12, 12), jnp.int8(-1), dtype=jnp.int8)
    pos = jnp.array([[5, 0], [0, 0], [5, 11], [11, 11]], dtype=jnp.int32)  # distance 11 > 9 tiles!
    for i in range(4):
        ugrid = ugrid.at[pos[i, 0], pos[i, 1]].set(jnp.int8(i))
    st_night = state.replace(
        terrain=terrain,
        unit_grid=ugrid,
        unit_pos=pos,
        unit_facing=jnp.array([2, 2, 6, 6], dtype=jnp.int32),
        light_map=jnp.zeros((12, 12), dtype=jnp.int16),
    )
    _, vis_dark = env._compute_full_vis(
        st_night.terrain, st_night.smoke, st_night.light_map,
        st_night.unit_pos, st_night.unit_facing, st_night.unit_team, st_night.unit_alive, params,
    )
    # In midnight darkness (shade=15) at distance 11: Human (T0) CANNOT see (5, 11), Sectoid (T1) CAN see (5, 0)!
    assert not bool(vis_dark[0, 5, 11]), "Human must NOT see >9 tiles in shade 15 darkness!"
    assert bool(vis_dark[1, 5, 0]), "Sectoid MUST have 20-tile alien darkvision!"

    # Throw Electro-Flare near (5, 9) -> illuminates (5, 11) (dist=2 -> light=13 -> eff_shade=2 <= 9) -> Human sees Sectoid!
    st_lit = jax.jit(resolve_electro_flare)(st_night, params, jnp.int32(0), jnp.array([5, 9], dtype=jnp.int32))
    assert int(st_lit.stats.flares_thrown[0]) == 1
    assert int(st_lit.unit_flares[0]) == 1
    _, vis_lit = env._compute_full_vis(
        st_lit.terrain, st_lit.smoke, st_lit.light_map,
        st_lit.unit_pos, st_lit.unit_facing, st_lit.unit_team, st_lit.unit_alive, params,
    )
    assert bool(vis_lit[0, 5, 11]), "Electro-Flare MUST illuminate distant Sectoid for human squad!"

    # 3. Interactive Door Opening & Stamina Spending
    terrain_door = terrain.at[5, 1].set(TILE_DOOR_CLOSED)
    st_door = st_night.replace(
        terrain=terrain_door,
        terrain_hp=jnp.zeros((12, 12), dtype=jnp.int16).at[5, 1].set(jnp.int16(25)),
        unit_energy=jnp.array([20, 20, 90, 90], dtype=jnp.int32),
    )
    # Closed door blocks LoS
    assert not bool(has_los(st_door.terrain, st_door.smoke, jnp.array([5, 0]), jnp.array([5, 5])))
    # Unit 0 moves East (dir=2, action=2) -> opens door in-place without stepping onto (5, 1)!
    _, st_opened, _, _, _ = jax.jit(env.step)(jax.random.PRNGKey(1), st_door, jnp.int32(2), params)
    assert int(st_opened.terrain[5, 1]) == TILE_OPEN
    assert int(st_opened.stats.doors_opened[0]) == 1
    assert list(map(int, st_opened.unit_pos[0])) == [5, 0]
    assert bool(has_los(st_opened.terrain, st_opened.smoke, jnp.array([5, 0]), jnp.array([5, 5])))

    # Step East again (action=2) -> walks into (5, 1) and spends 4//2 = 2 Energy/Stamina!
    _, st_walked, _, _, _ = jax.jit(env.step)(jax.random.PRNGKey(2), st_opened, jnp.int32(2), params)
    assert list(map(int, st_walked.unit_pos[0])) == [5, 1]
    assert int(st_walked.unit_energy[0]) == 18

    # Exhausted unit (0 energy) MUST have moves masked out!
    st_exhaust = st_walked.replace(unit_energy=jnp.zeros((4,), dtype=jnp.int32))
    mask_ex = env.get_action_mask(st_exhaust, params)
    assert not bool(jnp.any(mask_ex[:8])), "Exhausted soldier with 0 energy must not be able to walk!"

    # 4. Exact Projectile::applyAccuracy Stray-Shot Raycast (misses can hit bystanders/allies or walls!)
    pos_ff = jnp.array([[5, 1], [5, 4], [5, 9], [5, 8]], dtype=jnp.int32)
    ugrid_ff = jnp.full((12, 12), jnp.int8(-1), dtype=jnp.int8)
    for i in range(4):
        ugrid_ff = ugrid_ff.at[pos_ff[i, 0], pos_ff[i, 1]].set(jnp.int8(i))
    st_ff = st_night.replace(
        terrain=terrain,
        unit_grid=ugrid_ff,
        unit_pos=pos_ff,
        unit_firing=jnp.array([15, 50, 50, 50], dtype=jnp.int32),  # terrible aim -> lots of stray shots!
        unit_hp=jnp.array([200, 200, 200, 200], dtype=jnp.int32),
        unit_max_hp=jnp.array([200, 200, 200, 200], dtype=jnp.int32),
        unit_armor=jnp.zeros((4, 4), dtype=jnp.int32),
    )
    total_stray = 0
    total_ff = 0
    cur = st_ff
    fire_jit = jax.jit(resolve_fire_action)
    for k_i in range(40):
        cur = cur.replace(rng=jax.random.PRNGKey(500 + k_i), unit_tu=jnp.full((4,), 60, dtype=jnp.int32), unit_ammo=jnp.full((4,), 20, dtype=jnp.int32))
        cur, _, _ = fire_jit(cur, params, jnp.int32(0), jnp.int32(2), jnp.int32(2), jnp.bool_(False))  # Auto burst
    total_stray = int(cur.stats.stray_hits[0])
    total_ff = int(cur.stats.friendly_fire_hits[0])
    assert (total_stray + total_ff) >= 1, f"Stray-shot dispersion should produce bystander/FF hits over 120 wild rounds (got stray={total_stray}, ff={total_ff})"


def test_stage35_reload_melee_medikit_fire_and_proximity_mines():
    """Verify all 5 Stage 3.5 OpenXcom mechanics against exact xcom1 rules & C++ source."""
    rules = load_openxcom_rules()
    assert int(rules.prox_grenade_power) == 70
    assert int(rules.stun_rod_power) == 65
    assert int(rules.medikit_tu) == 10
    assert int(rules.reload_tu) == 15

    params = EnvParams(
        rules=rules,
        enable_fow=False,
        enable_reaction_fire=True,
        enable_grenades=True,
        enable_destructible_cover=True,
        enable_reload=True,
        enable_melee=True,
        enable_medikit=True,
        enable_fire=True,
        enable_proximity_mines=True,
    )
    env = JaxComEnv(height=12, width=12, units_per_team=2, enable_fow=False)
    obs, state = env.reset(jax.random.PRNGKey(77), params)
    assert obs["spatial"].shape == (12, 12, 19)
    assert obs["entities"].shape == (4, 32)

    terrain = jnp.full((12, 12), TILE_OPEN, dtype=jnp.uint8)
    pos = jnp.array([[5, 4], [5, 2], [5, 5], [10, 10]], dtype=jnp.int32)
    ugrid = jnp.full((12, 12), jnp.int8(-1), dtype=jnp.int8)
    for i in range(4):
        ugrid = ugrid.at[pos[i, 0], pos[i, 1]].set(jnp.int8(i))
    st = state.replace(
        terrain=terrain,
        unit_grid=ugrid,
        unit_pos=pos,
        unit_facing=jnp.array([2, 2, 6, 6], dtype=jnp.int32),
        unit_tu=jnp.array([60, 60, 0, 0], dtype=jnp.int32),  # disable enemy RF for clean action tests
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_ammo=jnp.array([2, 20, 20, 20], dtype=jnp.int32),
        unit_wounds=jnp.array([2, 0, 0, 0], dtype=jnp.int32),
        unit_hp=jnp.array([20, 35, 30, 30], dtype=jnp.int32),
        unit_max_hp=jnp.array([35, 35, 30, 30], dtype=jnp.int32),
        unit_armor=jnp.zeros((4, 4), dtype=jnp.int32),
    )

    n = env.units_per_team
    act_reload = 13 + 4 * n
    act_melee = 14 + 4 * n
    act_medikit = 15 + 4 * n
    act_prox = 16 + 4 * n

    # 1. Reload action (15 TU, refills clip to 20, decrements spare_clips)
    mask = env.get_action_mask(st, params)
    assert bool(mask[act_reload]) and bool(mask[act_melee]) and bool(mask[act_medikit])
    _, st1, _, _, _ = jax.jit(env.step)(jax.random.PRNGKey(1), st, jnp.int32(act_reload), params)
    assert int(st1.unit_ammo[0]) == 20
    assert int(st1.unit_spare_clips[0]) == 1
    assert int(st1.unit_tu[0]) == 45
    assert int(st1.stats.reloads[0]) == 1

    # 2. Medikit heal (10 TU, heals 1 fatal wound + 3 HP, decrements medikit charges)
    _, st2, _, _, _ = jax.jit(env.step)(jax.random.PRNGKey(2), st1, jnp.int32(act_medikit), params)
    assert int(st2.unit_wounds[0]) == 1
    assert int(st2.unit_hp[0]) == 23
    assert int(st2.unit_medikit[0]) == 9
    assert int(st2.stats.medikit_heals[0]) == 1

    # 3. Melee / Stun Rod against adjacent enemy 2 at (5, 5) (30% TU = 18 TU, inflicts STUN!)
    _, st3, _, _, _ = jax.jit(env.step)(jax.random.PRNGKey(3), st2, jnp.int32(act_melee), params)
    assert int(st3.stats.melee_attacks[0]) == 1
    assert int(st3.unit_stun[2]) > 0 or (not bool(st3.unit_alive[2]))

    # 4. Proximity Mine placement & 3x3 movement trigger!
    # Unit 1 at (5, 2) faces East -> drops mine at (5, 4)... move unit 0 away first, put mine at (8, 8) and walk enemy 3 into (9, 9)!
    st_mine = st.replace(
        prox_mine=jnp.full((12, 12), jnp.int8(-1), dtype=jnp.int8).at[8, 8].set(jnp.int8(0)),
        active_team=jnp.int32(1),
        unit_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
    )
    # Unit 3 is at (10, 10) -> local unit 1 on team 1 moves NW (dir=7) to (9, 9), adjacent to mine at (8, 8) -> BOOM!
    u3_move_nw = 1 * env.actions_per_unit + 7
    _, st_boom, _, _, _ = jax.jit(env.step)(jax.random.PRNGKey(4), st_mine, jnp.int32(u3_move_nw), params)
    assert int(st_boom.prox_mine[8, 8]) == -1, "Proximity mine must detonate and clear!"
    assert int(st_boom.stats.prox_mine_triggers[0]) == 1
    assert int(st_boom.unit_hp[3]) < 30, "Detonating proximity mine must damage unit entering 3x3 zone!"

    # 5. Fire burning damage on unit standing in fire at end of turn!
    st_fire = st.replace(fire=jnp.zeros((12, 12), dtype=jnp.uint8).at[5, 5].set(jnp.uint8(3)))
    _, st_burned, _, _, _ = jax.jit(env.step)(jax.random.PRNGKey(5), st_fire, jnp.int32(env.end_turn_action), params)
    assert int(st_burned.unit_hp[2]) < 30, "Burning tile MUST inflict DT_IN fire damage on turn start!"
    assert int(st_burned.smoke[5, 5]) >= 8, "Burning tile MUST emit dense smoke!"


def test_stage4_full_parity_elevation_psionics_large_units_civilians_and_map_loader():
    """Verify final Stage 4 OpenXcom mechanics (37/37 Full Battlescape Skirmish Parity!):
    - Multi-level 3D elevation (rooftops, climb TU cost, high-ground accuracy & cover bypass)
    - Exact PsiAttackBState.cpp Psionics (Panic & 1-turn Mind Control revert on prepareNewTurn)
    - 2x2 Large Units (HWP Tank / Cyberdisc: heavy HP/armor, kneel & psi immunity)
    - Terror-Site roaming Civilians & classic .MAP loader / UFO Scout arena
    - Bit-exact Pallas/Triton fused bitboard FoW GPU kernel verification!
    """
    from jaxcom.rules import WEAPON_RIFLE, WEAPON_PLASMA_PISTOL, ARMOR_NONE, ARMOR_SECTOID
    from jaxcom.mechanics.openxcom_map_loader import build_classic_ufo_scout_arena, build_urban_terror_arena
    from jaxcom.kernels.pallas_los import build_padded_bitboard_tables, pallas_batched_bitboard_vis
    from jaxcom.mechanics.los import pack_tile_bitmask, fast_unit_tile_visibility

    rules = load_openxcom_rules()
    params = EnvParams(
        rules=rules,
        enable_fow=True,
        enable_reaction_fire=True,
        enable_grenades=True,
        enable_destructible_cover=True,
        asymmetric_mode=True,
        team0_weapon_id=WEAPON_RIFLE,
        team1_weapon_id=WEAPON_PLASMA_PISTOL,
        team0_armor_id=ARMOR_NONE,
        team1_armor_id=ARMOR_SECTOID,
        world_shade=15,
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
    )
    env = JaxComEnv(height=12, width=12, units_per_team=3, enable_fow=True)
    obs, state = env.reset(jax.random.PRNGKey(2026), params)

    # Pure symbolic grid (19 ch) + entity (32 ch) world state — ZERO images!
    assert obs["spatial"].shape == (12, 12, 19)
    assert obs["entities"].shape == (6, 32)
    # 1. Elevation rooftops generated
    assert int(jnp.sum(state.terrain_elev > 0)) >= 4
    # 2. 2x2 Large Units spawned: slot 2 = HWP Tank (90 HP), slot 5 = Cyberdisc (120 HP)
    assert bool(state.unit_is_large[2]) and int(state.unit_max_hp[2]) == 90
    assert bool(state.unit_is_large[5]) and int(state.unit_max_hp[5]) == 120
    # HWP Tank CANNOT kneel!
    mask0 = env.get_action_mask(state, params)
    tank_kneel_act = 2 * env.actions_per_unit + 10
    assert not bool(mask0[tank_kneel_act]), "2x2 HWP Tank must NOT be able to kneel!"
    # 3. Civilians spawned alive
    assert int(jnp.sum(state.civ_alive)) == 3
    # 4. Psionics: slot 0 Commander (psiSkill=50, psiStrength=65) attacks weak-willed enemy -> Panic or Mind Control!
    st_psi = state.replace(
        visible=jnp.ones((2, 12, 12), dtype=jnp.bool_),
        unit_psi_skill=jnp.array([100, 0, 0, 50, 0, 0], dtype=jnp.int32),
        unit_psi_strength=jnp.array([100, 50, 100, 10, 10, 100], dtype=jnp.int32),  # guaranteed MC (>def+20)!
        unit_tu=jnp.full((6,), 60, dtype=jnp.int32),
    )
    psi_act = 17 + 4 * env.units_per_team
    mask_p = env.get_action_mask(st_psi, params)
    assert bool(mask_p[psi_act]), "Psi Commander must have Psi Attack legal!"
    _, st_mc, _, _, _ = jax.jit(env.step)(jax.random.PRNGKey(9), st_psi, jnp.int32(psi_act), params)
    assert int(st_mc.stats.psi_attacks[0]) == 1
    assert int(st_mc.stats.psi_mind_controls[0]) == 1
    assert bool(jnp.any(st_mc.unit_mind_controlled)), "Overwhelming psi attack must Mind Control target!"
    # Mind Control MUST revert to original faction on prepareNewTurn (BattleUnit.cpp#L1657)!
    _, st_rev, _, _, _ = jax.jit(env.step)(jax.random.PRNGKey(10), st_mc, jnp.int32(env.end_turn_action), params)
    assert not bool(jnp.any(st_rev.unit_mind_controlled)), "Mind Control must revert on turn end!"
    assert np.array_equal(np.array(st_rev.unit_team), np.array(st_rev.unit_orig_team))

    # 5. Classic UFO Scout & Urban Terror maps load cleanly
    t_ufo, e_ufo = build_classic_ufo_scout_arena(12, 12)
    t_urb, e_urb = build_urban_terror_arena(12, 12)
    assert t_ufo.shape == (12, 12) and int(jnp.max(e_ufo)) == 1
    assert t_urb.shape == (12, 12) and int(jnp.max(e_urb)) == 1

    # 6. Pallas/Triton fused bitboard FoW kernel matches fast_unit_tile_visibility bit-for-bit!
    ray_pad, cone_pad, _, hw, _, words_pad = build_padded_bitboard_tables(env.geom)
    terr = state.terrain
    smoke0 = jnp.zeros_like(state.smoke)
    ref = fast_unit_tile_visibility(env.geom, terr, smoke0, state.unit_pos[0], state.unit_facing[0], jnp.bool_(True))
    opaque = ((terr == TILE_FULL_WALL) | (terr == 3)).reshape(-1)
    wb = pack_tile_bitmask(opaque, words_pad)[None, :]
    uf = jnp.array([state.unit_pos[0, 0] * 12 + state.unit_pos[0, 1]], dtype=jnp.int32)
    got = pallas_batched_bitboard_vis(ray_pad, cone_pad, wb, uf, state.unit_facing[0:1], jnp.array([True]), hw, interpret=True)[0].reshape(12, 12)
    assert np.array_equal(np.array(ref), np.array(got))
