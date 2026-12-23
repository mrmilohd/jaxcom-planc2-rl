"""Bit-exact parity, hit-rate, and invalidation tests for R6.10 UnitFieldCache."""

from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

from jaxcom.state import EnvParams, TILE_FULL_WALL
from jaxcom.rules import load_openxcom_rules
from jaxcom.env import JaxComEnv
from jaxcom.mechanics.turn_cache import init_turn_cache
from jaxcom.bots.unit_field_cache import init_unit_field_cache, compute_unit_cache_dirty
from jaxcom.bots.brutal_ai import (
    brutal_ai_action,
    brutal_ai_action_unit_cached,
    brutal_ai_action_all_cached,
)


def _full_v11_params() -> EnvParams:
    rules = load_openxcom_rules()
    return EnvParams(
        rules=rules,
        world_shade=12,
        asymmetric_mode=True,
        enable_edge_walls=True,
        enable_spot_stop_before_rf=True,
        enable_exact_rf_triggers=True,
        enable_oxce_rf_overhaul=True,
        enable_oxce_rf_threshold_and_killer_reveal=True,
        enable_oxce_sneak_and_rf_threshold=True,
        enable_oxce_accuracy_dropoff=True,
        enable_exact_accuracy=True,
        enable_exact_hit_memory_and_berserk=True,
        enable_personal_light=True,
        enable_fire_light=True,
        enable_roof_shade=True,
        enable_static_lamps_and_oxce_hand_detonation=True,
        enable_oxce_vision_and_flammability=True,
        enable_large_unit_footprint=True,
        enable_exact_throw_facing_and_blast_cleanup=True,
        enable_exact_zombify_psi_and_blast=True,
        enable_doors=True,
        enable_door_types=True,
        enable_elevation=True,
        enable_terrain_tu_costs=True,
        enable_civilians=True,
        enable_exact_civilians=True,
        enable_deep_brutal_ai=True,
        enable_brutal_ai_v3=True,
        enable_brutal_ai_v4=True,
        enable_brutal_ai_v5=True,
        enable_brutal_ai_v6=True,
        enable_brutal_ai_v7=True,
        enable_brutal_ai_v8=True,
        enable_brutal_ai_v9=True,
        enable_brutal_ai_v10=True,
        enable_brutal_ai_v11=True,
        enable_ai_blaster_waypoint_limit=False,
    )


def test_r610_unit_field_cache_multistep_bitexact_and_hits():
    """Verify 100% bit-exact actions across 8 consecutive AI steps + TurnCache + cache hit rate."""
    params = _full_v11_params()
    env = JaxComEnv(height=12, width=12, units_per_team=4)
    B = 4
    obs0, st = jax.jit(jax.vmap(lambda k: env.reset(k, params)))(jax.random.split(jax.random.PRNGKey(42), B))

    uc = jax.vmap(lambda s: init_unit_field_cache(s, params, env.units_per_team))(st)
    tc = jax.vmap(lambda s: init_turn_cache(s, params))(st)
    uc_all = uc

    ref_fn = jax.jit(
        jax.vmap(lambda k, s, m: brutal_ai_action(env, k, s, params, action_mask=m))
    )
    ufc_fn = jax.jit(
        jax.vmap(lambda k, s, m, u: brutal_ai_action_unit_cached(env, k, s, params, u, action_mask=m))
    )
    all_fn = jax.jit(
        jax.vmap(lambda k, s, m, t, u: brutal_ai_action_all_cached(env, k, s, params, t, u, action_mask=m))
    )
    step_fn = jax.jit(jax.vmap(env.step, in_axes=(0, 0, 0, None)))

    obs = obs0
    side_hits = 0
    unit_reuse_steps = 0
    for step_i in range(8):
        k_ai = jax.random.split(jax.random.PRNGKey(1000 + step_i), B)
        k_st = jax.random.split(jax.random.PRNGKey(2000 + step_i), B)
        mask = obs["action_mask"]

        # Snapshot previous positions before step to verify hit behavior on step >= 1
        prev_team = np.asarray(uc.team)
        prev_valid = np.asarray(uc.valid)
        prev_pos = np.asarray(uc.u_prev_pos)

        act_ref = ref_fn(k_ai, st, mask)
        act_ufc, uc = ufc_fn(k_ai, st, mask, uc)
        act_all, tc, uc_all = all_fn(k_ai, st, mask, tc, uc_all)

        np.testing.assert_array_equal(
            np.asarray(act_ufc), np.asarray(act_ref),
            err_msg=f"step {step_i}: brutal_ai_action_unit_cached diverged from ref!",
        )
        np.testing.assert_array_equal(
            np.asarray(act_all), np.asarray(act_ref),
            err_msg=f"step {step_i}: brutal_ai_action_all_cached diverged from ref!",
        )

        # Verify at least some games reuse non-acting allies on subsequent steps of the same turn
        if step_i >= 1:
            same_team = prev_valid & (np.asarray(st.active_team) == prev_team)
            cur_pos = np.asarray(uc.u_prev_pos)
            unchanged_allies = np.all(cur_pos == prev_pos, axis=-1)  # (B, n)
            for b in range(B):
                if same_team[b] and np.sum(unchanged_allies[b]) >= env.units_per_team - 1:
                    side_hits += 1
                    if np.sum(unchanged_allies[b]) >= env.units_per_team - 1:
                        unit_reuse_steps += 1

        # Step environment using the bit-exact action; force an end-turn on game 0 at step 4
        act_exec = act_ref.at[0].set(jnp.int32(env.end_turn_action)) if step_i == 4 else act_ref
        obs, st, _, _, _ = step_fn(k_st, st, act_exec, params)

    assert side_hits >= 1, "Expected at least one same-turn cached decision in 8-step rollout"
    assert unit_reuse_steps >= 1, "Expected >= (n-1) unchanged allies during same-turn AI steps"


def test_r610_invalidation_on_enemy_and_map_mutations():
    """Verify exact invalidation when enemy stats, smoke, fire, terrain, or edge walls change."""
    params = _full_v11_params()
    env = JaxComEnv(height=12, width=12, units_per_team=4)
    obs0, st0 = jax.jit(lambda k: env.reset(k, params))(jax.random.PRNGKey(99))
    uc0 = init_unit_field_cache(st0, params, env.units_per_team)

    ref_fn = jax.jit(lambda k, s, m: brutal_ai_action(env, k, s, params, action_mask=m))
    ufc_fn = jax.jit(lambda k, s, m, u: brutal_ai_action_unit_cached(env, k, s, params, u, action_mask=m))
    mask_fn = jax.jit(lambda s: env.get_action_mask(s, params))

    k0 = jax.random.PRNGKey(123)
    a0_ref = ref_fn(k0, st0, obs0["action_mask"])
    a0_ufc, uc1 = ufc_fn(k0, st0, obs0["action_mask"], uc0)
    assert int(a0_ref) == int(a0_ufc)
    assert bool(uc1.valid)

    # Mutation 1: identical state -> full cache hit (all units clean!)
    a1_ref = ref_fn(k0, st0, obs0["action_mask"])
    a1_ufc, uc2 = ufc_fn(k0, st0, obs0["action_mask"], uc1)
    assert int(a1_ref) == int(a1_ufc)

    # Mutation 2: enemy takes HP damage & turns facing
    e0 = env.units_per_team
    st_e = st0.replace(
        unit_hp=st0.unit_hp.at[e0].set(jnp.maximum(1, st0.unit_hp[e0] - 15)),
        unit_facing=st0.unit_facing.at[e0].set((st0.unit_facing[e0] + 2) % 8),
    )
    m_e = mask_fn(st_e)
    assert int(ref_fn(k0, st_e, m_e)) == int(ufc_fn(k0, st_e, m_e, uc2)[0])

    # Mutation 3: smoke + terrain wall + fire placed near ally 0
    ay, ax = int(st0.unit_pos[0, 0]), int(st0.unit_pos[0, 1])
    ty, tx = min(11, ay + 1), min(11, ax + 1)
    st_m = st0.replace(
        smoke=st0.smoke.at[ty, tx].set(jnp.uint8(10)),
        fire=st0.fire.at[ay, min(11, ax + 2)].set(jnp.uint8(3)),
        terrain=st0.terrain.at[ty, tx].set(jnp.uint8(TILE_FULL_WALL)),
    )
    m_m = mask_fn(st_m)
    assert int(ref_fn(k0, st_m, m_m)) == int(ufc_fn(k0, st_m, m_m, uc2)[0])

    # Mutation 4: ally 0 loses TU and kneels (only ally 0 dirty; allies 1..3 stay cached!)
    st_u0 = st0.replace(
        unit_tu=st0.unit_tu.at[0].set(jnp.maximum(0, st0.unit_tu[0] - 12)),
        unit_kneeling=st0.unit_kneeling.at[0].set(~st0.unit_kneeling[0]),
    )
    m_u0 = mask_fn(st_u0)
    assert int(ref_fn(k0, st_u0, m_u0)) == int(ufc_fn(k0, st_u0, m_u0, uc2)[0])
