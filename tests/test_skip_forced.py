"""Bit-exact tests for R3.7: forced-action / no-decision step detection and skipping."""

from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

from jaxcom.env import JaxComEnv
from jaxcom.rules import load_openxcom_rules
from jaxcom.state import EnvParams


_RULES = load_openxcom_rules()


def _assert_trees_bitexact(a, b, label=""):
    la = jax.tree_util.tree_flatten_with_path(a)[0]
    lb = jax.tree_util.tree_flatten_with_path(b)[0]
    assert len(la) == len(lb), f"{label}: tree length mismatch {len(la)} vs {len(lb)}"
    for (ka, va), (kb, vb) in zip(la, lb):
        assert ka == kb, f"{label}: key mismatch {ka} vs {kb}"
        na, nb = np.asarray(va), np.asarray(vb)
        assert na.shape == nb.shape and na.dtype == nb.dtype, (
            f"{label} {jax.tree_util.keystr(ka)}: shape/dtype {na.shape}/{na.dtype} vs {nb.shape}/{nb.dtype}"
        )
        assert np.array_equal(
            np.ascontiguousarray(na).reshape(-1).view(np.uint8),
            np.ascontiguousarray(nb).reshape(-1).view(np.uint8),
        ), (
            f"{label} {jax.tree_util.keystr(ka)}: value mismatch\n{na}\nvs\n{nb}"
        )


def _reference_step_skip_forced_batch(env, step_keys, st_batch, actions, params, max_skips, skip_keys):
    v_step = jax.jit(jax.vmap(env.step, in_axes=(0, 0, 0, None)))
    obs, cur, tot_r, done, info = v_step(step_keys, st_batch, actions, params)
    B = actions.shape[0]
    skips = np.zeros((B,), dtype=np.int32)
    end_actions = jnp.full((B,), env.end_turn_action, dtype=jnp.int32)
    for k in range(max_skips):
        mask = np.asarray(obs["action_mask"])
        forced = (~np.asarray(done)) & (
            (np.asarray(cur.team_step_count) >= int(params.max_steps_per_turn)) | (~mask[:, :-1].any(axis=1))
        )
        if not forced.any():
            break
        o2, s2, r2, d2, i2 = v_step(skip_keys[:, k], cur, end_actions, params)
        fm = jnp.asarray(forced)
        sel = lambda a, b: jnp.where(fm.reshape((-1,) + (1,) * (a.ndim - 1)), a, b)
        obs = jax.tree_util.tree_map(sel, o2, obs)
        cur = jax.tree_util.tree_map(sel, s2, cur)
        tot_r = tot_r + jnp.where(fm[:, None], r2, 0.0)
        done = jnp.where(fm, d2, done)
        info = jax.tree_util.tree_map(sel, i2, info)
        skips = skips + forced.astype(np.int32)
    info = dict(info)
    info["skipped_steps"] = jnp.asarray(skips)
    return obs, cur, tot_r, done, info


def test_has_any_unit_action_matches_mask():
    env = JaxComEnv(height=12, width=12, units_per_team=4)
    for free_turn in (False, True):
        params = EnvParams(rules=_RULES, enable_free_walk_turn=free_turn, max_steps_per_turn=20)
        _, st0 = env.reset(jax.random.PRNGKey(0), params)
        for tu_val in (0, 1, 2, 3, 4, 20):
            st = st0.replace(unit_tu=jnp.full_like(st0.unit_tu, tu_val))
            mask = env.get_action_mask(st, params)
            expected = bool(np.asarray(mask[:-1]).any())
            got = bool(np.asarray(env.has_any_unit_action(st, params)))
            assert got == expected, f"free_turn={free_turn} tu={tu_val}: got={got} expected={expected}"

        # All panicked on active team -> no unit actions
        st_pan = st0.replace(unit_panicked=jnp.ones_like(st0.unit_panicked))
        assert not bool(env.has_any_unit_action(st_pan, params))
        assert bool(env.is_forced_end_turn(st_pan, params))

        # team_step_count >= max_steps_per_turn -> forced end turn even with TU > 0
        st_cap = st0.replace(team_step_count=jnp.int32(params.max_steps_per_turn))
        assert bool(env.has_any_unit_action(st_cap, params))
        assert bool(env.is_forced_end_turn(st_cap, params))

        # done -> never forced
        st_done = st0.replace(done=jnp.bool_(True), unit_tu=jnp.zeros_like(st0.unit_tu))
        assert not bool(env.is_forced_end_turn(st_done, params))


def test_step_skip_forced_bitexact_vmapped_mixed_batch():
    env = JaxComEnv(height=12, width=12, units_per_team=4)
    params = EnvParams(rules=_RULES, enable_free_walk_turn=True, enable_morale=True, max_steps_per_turn=10)
    B = 6
    max_skips = 2

    # Build 6 distinct game scenarios in one vmapped batch:
    # 0: normal action with TU left -> 0 skips
    # 1: action exhausts last TU (1 TU turn left -> 0 TU after) -> 1 forced skip
    # 2: action hits team_step_count == max_steps_per_turn -> 1 forced skip
    # 3: explicit end_turn -> 0 skips
    # 4: action exhausts last TU AND opponent team is all panicked -> 2 forced skips!
    # 5: already done=True -> no-op, 0 skips
    base_keys = jax.random.split(jax.random.PRNGKey(42), B)
    obs0, st0 = jax.vmap(env.reset, in_axes=(0, None))(base_keys, params)

    # Action for unit 0 turn-left = local_a=8 (costs 1 TU when enable_free_walk_turn=True)
    turn_a = jnp.int32(8)
    end_a = jnp.int32(env.end_turn_action)
    actions = jnp.array([turn_a, turn_a, turn_a, end_a, turn_a, turn_a], dtype=jnp.int32)

    unit_tu = np.asarray(st0.unit_tu).copy()
    # Game 1: team 0 has only unit 0 with 1 TU, others 0 TU
    unit_tu[1, :4] = [1, 0, 0, 0]
    # Game 4: team 0 has only unit 0 with 1 TU; team 1 is all panicked (morale=0 so panic persists or panicked=True)
    unit_tu[4, :4] = [1, 0, 0, 0]

    team_step_count = np.asarray(st0.team_step_count).copy()
    team_step_count[2] = params.max_steps_per_turn - 1

    unit_morale = np.asarray(st0.unit_morale).copy()
    unit_morale[4, 4:] = 0  # ensures team 1 stays panicked after end-turn morale/panic check

    done = np.asarray(st0.done).copy()
    done[5] = True

    st_batch = st0.replace(
        unit_tu=jnp.asarray(unit_tu),
        team_step_count=jnp.asarray(team_step_count),
        unit_morale=jnp.asarray(unit_morale),
        done=jnp.asarray(done),
    )

    step_keys = jax.random.split(jax.random.PRNGKey(100), B)
    skip_keys = jax.vmap(lambda k: jax.random.split(k, max_skips))(jax.random.split(jax.random.PRNGKey(200), B))

    v_skip = jax.jit(jax.vmap(
        lambda k, s, a, sk: env.step_skip_forced(k, s, a, params, max_skips=max_skips, skip_keys=sk),
        in_axes=(0, 0, 0, 0),
    ))
    got_obs, got_st, got_r, got_d, got_info = v_skip(step_keys, st_batch, actions, skip_keys)

    ref_obs, ref_st, ref_r, ref_d, ref_info = _reference_step_skip_forced_batch(
        env, step_keys, st_batch, actions, params, max_skips, skip_keys
    )
    expected_skips = [0, 1, 1, 0, 2, 0]
    assert list(np.asarray(got_info["skipped_steps"])) == expected_skips
    _assert_trees_bitexact(got_st, ref_st, "batch.state")
    _assert_trees_bitexact(got_obs, ref_obs, "batch.obs")
    _assert_trees_bitexact(got_r, ref_r, "batch.reward")
    _assert_trees_bitexact(got_d, ref_d, "batch.done")
    _assert_trees_bitexact(got_info, ref_info, "batch.info")


def test_step_skip_forced_zero_equals_step():
    env = JaxComEnv(height=12, width=12, units_per_team=4)
    params = EnvParams(rules=_RULES, enable_free_walk_turn=True)
    _, st = env.reset(jax.random.PRNGKey(7), params)
    k = jax.random.PRNGKey(9)
    a = jnp.int32(8)
    o1, s1, r1, d1, i1 = env.step(k, st, a, params)
    o2, s2, r2, d2, i2 = env.step_skip_forced(k, st, a, params, max_skips=0)
    assert int(i2["skipped_steps"]) == 0
    _assert_trees_bitexact(s1, s2, "max_skips=0.state")
    _assert_trees_bitexact(o1, o2, "max_skips=0.obs")
    _assert_trees_bitexact(r1, r2, "max_skips=0.reward")
    _assert_trees_bitexact(d1, d2, "max_skips=0.done")
