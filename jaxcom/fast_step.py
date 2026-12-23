"""Address-stable drivers for the vmapped env.step (SPEED_BACKLOG R1.6). Pure wrappers: the per-game step is unchanged.

Why: XLA runs the step as ~100 CUDA graphs (command buffers) separated by host-evaluated conditionals / while loops.
A command buffer is re-recorded and updated (cuGraphExecUpdate, up to ~2 ms for the big ones) whenever one of the
device buffers it touches sits at a different address than at its previous execution. Calling a jitted
``vmap(env.step)`` once per Python call gives every call a fresh state input (the previous call's output), fresh
output buffers and a fresh action array, so ~30 command buffers are re-instantiated on EVERY step (~13 ms/step at
B=512 in the c3 profile; ~20 ms at B=1024). The conditionals themselves are not the cause: inside a loop the same
graphs are reused without updates.

Two ways to keep the addresses fixed:
  * ``make_step(env, donate=True)``: donate the state (output state aliases the input state buffers, so the state
    lives at the same addresses every step) and optionally the previous observation (``make_step_obs``).
  * ``make_scan_steps(env, n)`` / ``make_random_rollout(env, n)``: run n steps inside ONE executable (lax.scan with a
    static trip count; this is what agents/ppo.py and agents/bc.py already do): every address inside the loop
    body is fixed, the command buffers are updated at most once per call instead of once per step, and the
    per-call host overhead (argument handling, Thunks::Initialize, buffer allocation) is paid once per n steps.

All of them compute exactly the same per-game step as ``jax.jit(jax.vmap(env.step, in_axes=(0, 0, 0, None)))``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp


def batch_step_fn(env):
    return jax.vmap(env.step, in_axes=(0, 0, 0, None))


def device_params(params):
    """EnvParams with every runtime (pytree) leaf committed to the default device once (instead of converting Python
    scalars on every call). Static fields are untouched, so the traced program is identical."""
    return jax.device_put(params)


def make_step(env, donate: bool = True):
    """jit(vmap(env.step)) with the state donated: ``obs, state, rew, done, info = f(keys, state, actions, params)``.
    The caller must not reuse the input state after the call (it is the same buffer as the output state)."""
    return jax.jit(batch_step_fn(env), donate_argnums=(1,) if donate else ())


def make_step_obs(env):
    """Like ``make_step`` but also donates the previous observation dict so the new observation is written in place:
    ``obs, state, rew, done, info = f(keys, state, prev_obs, actions, params)``."""
    bstep = batch_step_fn(env)

    def _f(keys, state, prev_obs, actions, params):
        del prev_obs  # donated only: its buffers receive the new observation (same shapes / dtypes)
        return bstep(keys, state, actions, params)

    return jax.jit(_f, donate_argnums=(1, 2))


def make_scan_steps(env, n: int, donate: bool = True):
    """n steps in one executable with given actions:
    ``obs, state, rews[n], dones[n] = f(keys[n, B, 2], state, actions[n, B], params)`` (obs = after the last step)."""
    bstep = batch_step_fn(env)

    def _f(keys, state, actions, params):
        # The observation is a loop carry (not a stacked scan output): one obs buffer instead of n.
        obs_shape = jax.eval_shape(bstep, keys[0], state, actions[0], params)[0]
        obs0 = jax.tree_util.tree_map(lambda s: jnp.zeros(s.shape, s.dtype), obs_shape)

        def _body(c, xs):
            st, _ = c
            k, a = xs
            obs, st2, r, d, _ = bstep(k, st, a, params)
            return (st2, obs), (r, d)

        (st_f, obs_last), (rews, dones) = jax.lax.scan(_body, (state, obs0), (keys, actions), length=n)
        return obs_last, st_f, rews, dones

    return jax.jit(_f, donate_argnums=(1,) if donate else ())


def make_random_rollout(env, n: int, donate: bool = True):
    """n steps in one executable with uniformly random LEGAL actions drawn on device from each step's action mask
    (the bench workload of integ/fhab.py, without a host round trip per step):
    ``obs, state, rews[n], dones[n] = f(rng, state, obs, params)``. The keys for step i are
    ``split(fold_in(rng, i), 2)`` -> (action keys, step keys), each split over the batch."""
    bstep = batch_step_fn(env)

    def _pick(k, m):
        return jax.random.categorical(k, jnp.where(m, 0.0, -1e9)).astype(jnp.int32)

    pickv = jax.vmap(_pick)

    def _f(rng, state, obs, params):
        b = obs["action_mask"].shape[0]

        def _body(c, i):
            st, ob = c
            ka, ks = jax.random.split(jax.random.fold_in(rng, i))
            a = pickv(jax.random.split(ka, b), ob["action_mask"])
            ob2, st2, r, d, _ = bstep(jax.random.split(ks, b), st, a, params)
            return (st2, ob2), (r, d)

        (st_f, ob_f), (rews, dones) = jax.lax.scan(_body, (state, obs), jnp.arange(n, dtype=jnp.int32))
        return ob_f, st_f, rews, dones

    return jax.jit(_f, donate_argnums=(1, 2) if donate else ())


# ---------------------------------------------------------------------------------------------------------------
# R3.4: Fused whole-opponent-turn execution on device (lax.while_loop, zero intermediate get_obs / host syncs)
# ---------------------------------------------------------------------------------------------------------------


def run_opponent_turn_single(
    env,
    bot_fn,
    key: jnp.ndarray,
    state,
    params,
    opp_team: jnp.ndarray,
    max_steps: int | None = None,
):
    """Run an entire opponent turn for ONE game in a single on-device ``lax.while_loop``.

    Executes ``bot_fn(env, k_bot, st, params)`` followed by ``env.step_no_obs(k_stp, st, act, params)``
    until ``st.done`` or ``st.active_team != opp_team`` or ``steps == cap``. Skips all intermediate ``get_obs``
    calls and accumulates ``rewards`` (float32[2]) across the whole opponent turn (exact cross-turn credit,
    including Reaction Fire damage/kills).

    Returns ``(final_state, rew_acc[2], done, steps_taken, final_key)``.
    """
    cap = jnp.int32(max_steps) if max_steps is not None else (jnp.asarray(params.max_steps_per_turn, dtype=jnp.int32) + jnp.int32(2))
    opp_team = jnp.asarray(opp_team, dtype=jnp.int32)

    def _cond(carry):
        st, _, _, steps = carry
        return (~st.done) & (st.active_team == opp_team) & (steps < cap)

    def _body(carry):
        st, k_c, rew_acc, steps = carry
        k_next, k_bot, k_stp = jax.random.split(k_c, 3)
        act = bot_fn(env, k_bot, st, params).astype(jnp.int32)
        st_next, rew, _, _ = env.step_no_obs(k_stp, st, act, params)
        return (st_next, k_next, rew_acc + rew, steps + jnp.int32(1))

    init = (state, key, jnp.zeros((2,), dtype=jnp.float32), jnp.int32(0))
    st_f, k_f, rew_f, steps_f = jax.lax.while_loop(_cond, _body, init)
    return st_f, rew_f, st_f.done, steps_f, k_f


def run_opponent_turn_batch(
    env,
    bot_fn,
    keys: jnp.ndarray,
    states,
    params,
    opp_teams: jnp.ndarray,
    max_steps: int | None = None,
    compact: bool = True,
    chunk_frac: int = 4,
    min_k: int = 16,
):
    """Run an entire opponent turn across a batch of B games in ONE fused on-device ``lax.while_loop``.

    Per game ``i``, bit-exact identical to ``run_opponent_turn_single(env, bot_fn, keys[i], states[i], params, opp_teams[i])``:
    - Each game advances its own RNG key only on iterations where it is active.
    - No ``get_obs`` is computed on intermediate opponent actions.
    - When ``compact=True`` and ``B > min_k``, active games are gathered in fixed chunks of
      ``K = min(B, max(min_k, B // chunk_frac))`` so early-finishing games do zero work and peak VRAM stays bounded.

    Returns ``(final_states, rew_acc[B, 2], done[B], steps_taken[B], final_keys[B, 2])``.
    """
    b = opp_teams.shape[0]
    cap = jnp.int32(max_steps) if max_steps is not None else (jnp.asarray(params.max_steps_per_turn, dtype=jnp.int32) + jnp.int32(2))
    opp_teams = jnp.asarray(opp_teams, dtype=jnp.int32)

    batch_bot = jax.vmap(lambda k, s: bot_fn(env, k, s, params), in_axes=(0, 0))
    batch_step_no_obs = jax.vmap(env.step_no_obs, in_axes=(0, 0, 0, None))
    batch_split3 = jax.vmap(lambda k: jax.random.split(k, 3))

    def _active_mask(st):
        return (~st.done) & (st.active_team == opp_teams)

    def _cond(carry):
        st, _, _, _, it = carry
        return jnp.any(_active_mask(st)) & (it < cap)

    use_compact = bool(compact) and (b > min_k) and (max(min_k, b // max(chunk_frac, 1)) < b)
    k_chunk = min(b, max(min_k, b // max(chunk_frac, 1))) if use_compact else b
    n_chunks = -(-b // k_chunk)

    def _body(carry):
        st, ks, rew_acc, steps, it = carry
        active = _active_mask(st)

        if use_compact:
            cnt = jnp.sum(active.astype(jnp.int32))
            idx_all = jnp.nonzero(active, size=n_chunks * k_chunk, fill_value=0)[0].astype(jnp.int32)

            def _chunk_cond(cc):
                return cc[0] * k_chunk < cnt

            def _chunk_body(cc):
                j, st_c, ks_c, rew_c, steps_c = cc
                base = j * k_chunk
                sl = jax.lax.dynamic_slice(idx_all, (base,), (k_chunk,))
                # Pad trailing slots with sl[0] (first active index of THIS chunk, guaranteed valid since base < cnt)
                # so no index from an earlier chunk is ever stepped twice.
                sel = jnp.where(base + jnp.arange(k_chunk, dtype=jnp.int32) < cnt, sl, sl[0])

                st_sub = jax.tree_util.tree_map(lambda x: x[sel], st_c)
                ks_sub = ks_c[sel]
                sp = batch_split3(ks_sub)
                k_nxt_sub, k_bot_sub, k_stp_sub = sp[:, 0], sp[:, 1], sp[:, 2]
                act_sub = batch_bot(k_bot_sub, st_sub).astype(jnp.int32)
                st_out_sub, rew_sub, _, _ = batch_step_no_obs(k_stp_sub, st_sub, act_sub, params)

                st_c = jax.tree_util.tree_map(lambda o, r: o.at[sel].set(r), st_c, st_out_sub)
                ks_c = ks_c.at[sel].set(k_nxt_sub)
                rew_c = rew_c.at[sel].set(rew_c[sel] + rew_sub)
                steps_c = steps_c.at[sel].set(steps_c[sel] + jnp.int32(1))
                return (j + jnp.int32(1), st_c, ks_c, rew_c, steps_c)

            _, st_new, ks_new, rew_new, steps_new = jax.lax.while_loop(
                _chunk_cond, _chunk_body, (jnp.int32(0), st, ks, rew_acc, steps)
            )
            return (st_new, ks_new, rew_new, steps_new, it + jnp.int32(1))
        else:
            sp = batch_split3(ks)
            k_nxt, k_bot, k_stp = sp[:, 0], sp[:, 1], sp[:, 2]
            act = batch_bot(k_bot, st).astype(jnp.int32)
            st_step, rew_step, _, _ = batch_step_no_obs(k_stp, st, act, params)
            st_new = jax.tree_util.tree_map(
                lambda n, o: jnp.where(active.reshape((b,) + (1,) * (o.ndim - 1)), n, o),
                st_step,
                st,
            )
            ks_new = jnp.where(active[:, None], k_nxt, ks)
            rew_new = rew_acc + jnp.where(active[:, None], rew_step, jnp.float32(0.0))
            steps_new = steps + active.astype(jnp.int32)
            return (st_new, ks_new, rew_new, steps_new, it + jnp.int32(1))

    init = (
        states,
        keys,
        jnp.zeros((b, 2), dtype=jnp.float32),
        jnp.zeros((b,), dtype=jnp.int32),
        jnp.int32(0),
    )
    st_f, ks_f, rew_f, steps_f, _ = jax.lax.while_loop(_cond, _body, init)
    return st_f, rew_f, st_f.done, steps_f, ks_f


def make_opponent_turn_runner(
    env,
    bot_fn,
    max_steps: int | None = None,
    compact: bool = True,
    donate: bool = True,
):
    """Address-stable jitted whole-opponent-turn driver:
    ``states, rews[B, 2], dones[B], steps[B], keys = f(keys, states, opp_teams, params)``."""
    def _f(keys, states, opp_teams, params):
        return run_opponent_turn_batch(
            env, bot_fn, keys, states, params, opp_teams, max_steps=max_steps, compact=compact
        )

    return jax.jit(_f, donate_argnums=(1,) if donate else ())


def make_fused_learner_step(
    env,
    bot_fn,
    max_opp_steps: int | None = None,
    compact: bool = True,
    donate: bool = True,
):
    """Fused learner-decision step: executes ONE learner action (``step_no_obs``) and, for any game whose
    turn switched to the opponent, immediately runs the ENTIRE opponent turn on device inside a single
    ``lax.while_loop``, accumulating rewards across both phases and building ``obs`` ONCE at the end.

    Signature: ``obs, states, rews[B, 2], dones[B], opp_steps[B] = f(step_keys, opp_keys, states, actions, learner_teams, params)``.
    """
    batch_step_no_obs = jax.vmap(env.step_no_obs, in_axes=(0, 0, 0, None))
    batch_get_obs = jax.vmap(env.get_obs, in_axes=(0, None))

    def _f(step_keys, opp_keys, states, actions, learner_teams, params):
        st_mid, rews_lrn, _, _ = batch_step_no_obs(step_keys, states, actions, params)
        opp_teams = jnp.int32(1) - jnp.asarray(learner_teams, dtype=jnp.int32)
        st_fin, rews_opp, dones, opp_steps, _ = run_opponent_turn_batch(
            env, bot_fn, opp_keys, st_mid, params, opp_teams, max_steps=max_opp_steps, compact=compact
        )
        obs = batch_get_obs(st_fin, params)
        return obs, st_fin, rews_lrn + rews_opp, dones, opp_steps

    return jax.jit(_f, donate_argnums=(2,) if donate else ())


# ---------------------------------------------------------------------------------------------------------------
# Plan C Stage 2: Whole Brutal / Brutal-Fast Turn in ONE Fused GPU Loop + Walk-Lane Compaction
# ---------------------------------------------------------------------------------------------------------------


def run_brutal_turn_fast(
    env,
    keys: jnp.ndarray,
    states,
    params,
    opp_teams: jnp.ndarray,
    max_steps: int | None = None,
    step_chunk_size: int | None = None,
    plan_chunk_size: int | None = None,
    plan_opp_only: bool = False,
    static_tables=None,
    map_ids: jnp.ndarray | None = None,
    use_enemy_cache: bool = True,
):
    """Run an entire Brutal / Brutal-Fast turn across `B` games in ONE fused on-device `lax.while_loop`.

    Key engineering wins (100% bit-exact to step-by-step `full_brutal_action` + `env.step(..., brutal_think=True,
    throw_tile=tt)` for both `core_brutal_fast=False` and `core_brutal_fast=True` when `plan_opp_only=False`):
      1. Skips `get_obs` completely on all Brutal ticks (`env.step_no_obs(..., brutal_think=True, throw_tile=tt,
         skip_brutal_post_step=True)`).
      2. Active-lane compaction on `step_no_obs` (`step_chunk_size`) so games that finish Brutal's turn drop out.
      3. Walk-lane compaction on `post_step_replan_one` (`plan_chunk_size`): walking games (~78% of Brutal ticks)
         advance in O(1) via `post_step_walk_prep` and NEVER invoke `env.get_action_mask` or `_plan_next`.
      4. Single compiled `_plan_next` call site handles both rare cache-misses (tick 0) and post-step replans.
      5. When `plan_opp_only=True` (PPO vs Brutal), skips planning for the learner team on turn-end.

    Returns ``(final_states, rew_acc[B, 2], done[B], steps_taken[B], final_keys[B, 2])``.
    """
    from jaxcom.core_brutal_full import (
        _fast_2d,
        _norm_tt,
        _update_tracking,
        full_brutal_action_cache_check,
        init_enemy_cache,
        post_step_walk_prep,
        post_step_replan_one,
    )

    opp_teams = jnp.asarray(opp_teams, dtype=jnp.int32)
    b = int(opp_teams.shape[0])
    cap = jnp.int32(max_steps) if max_steps is not None else (jnp.asarray(params.max_steps_per_turn, dtype=jnp.int32) + jnp.int32(2))
    it_cap = cap * jnp.int32(2) + jnp.int32(4)

    if step_chunk_size is None:
        k_step = b
    else:
        k_step = min(b, max(1, int(step_chunk_size)))
    use_step_compact = k_step < b
    n_step_chunks = -(-b // k_step)

    if plan_chunk_size is None:
        k_plan = min(b, max(64, (3 * b) // 8)) if b >= 128 else min(b, max(16, b // 2))
    else:
        k_plan = min(b, max(1, int(plan_chunk_size)))
    n_plan_chunks = -(-b // k_plan)

    plan_teams_mask_all = (jnp.int32(1) << opp_teams) if plan_opp_only else jnp.full((b,), jnp.int32(params.core_brutal_full_teams), dtype=jnp.int32)

    _use_st_gather = (static_tables is not None) and (map_ids is not None) and (static_tables.los_bits is not None)
    _map_ids_arr = jnp.asarray(map_ids, dtype=jnp.int32) if _use_st_gather else None

    batch_cache_check = jax.vmap(lambda s, a: full_brutal_action_cache_check(env, s, params, active=a), in_axes=(0, 0))
    batch_update_track = jax.vmap(lambda s: _update_tracking(env, s, params, _norm_tt(s.core_ai_mem), s.active_team, jnp.bool_(False)))
    batch_step_no_obs = jax.vmap(
        lambda k, s, a, tt: env.step_no_obs(
            k, s, a, params, brutal_think=jnp.bool_(True), throw_tile=tt, skip_brutal_post_step=True
        ),
        in_axes=(0, 0, 0, 0),
    )
    if _use_st_gather:
        batch_walk_prep = jax.vmap(
            lambda ps, m, a, ns, ptm, mid: post_step_walk_prep(
                env, params, ps, m, a, ns, plan_teams_mask=ptm, static_tables=static_tables, map_id=mid,
            ),
            in_axes=(0, 0, 0, 0, 0, 0),
        )
    else:
        batch_walk_prep = jax.vmap(
            lambda ps, m, a, ns, ptm: post_step_walk_prep(env, params, ps, m, a, ns, plan_teams_mask=ptm),
            in_axes=(0, 0, 0, 0, 0),
        )

    _use_ec = bool(use_enemy_cache) and bool(params.core_brutal_cpp_info)
    _ec_fast_mode = _fast_2d(params)
    if _use_st_gather:
        if _use_ec:
            def _rp_one_st(st_light, m, la, mid, ec_i):
                st_full = st_light.replace(
                    core_los_bits=static_tables.los_bits[mid],
                    core_los_bits_closed=(
                        static_tables.los_bits_closed[mid]
                        if static_tables.los_bits_closed is not None
                        else st_light.core_los_bits_closed
                    ),
                )
                return post_step_replan_one(
                    env, params, st_full, m, lane_active=la, static_tables=static_tables, map_id=mid, enemy_cache=ec_i,
                )

            batch_replan_one = jax.vmap(_rp_one_st, in_axes=(0, 0, 0, 0, 0))
        else:
            def _rp_one_st(st_light, m, la, mid):
                st_full = st_light.replace(
                    core_los_bits=static_tables.los_bits[mid],
                    core_los_bits_closed=(
                        static_tables.los_bits_closed[mid]
                        if static_tables.los_bits_closed is not None
                        else st_light.core_los_bits_closed
                    ),
                )
                return post_step_replan_one(
                    env, params, st_full, m, lane_active=la, static_tables=static_tables, map_id=mid,
                )

            batch_replan_one = jax.vmap(_rp_one_st, in_axes=(0, 0, 0, 0))
    else:
        if _use_ec:
            batch_replan_one = jax.vmap(
                lambda ns, m, la, ec_i: post_step_replan_one(env, params, ns, m, lane_active=la, enemy_cache=ec_i),
                in_axes=(0, 0, 0, 0),
            )
        else:
            batch_replan_one = jax.vmap(
                lambda ns, m, la: post_step_replan_one(env, params, ns, m, lane_active=la),
                in_axes=(0, 0, 0),
            )
    batch_split3 = jax.vmap(lambda k: jax.random.split(k, 3))

    step_iota = jnp.arange(k_step, dtype=jnp.int32)
    plan_iota = jnp.arange(k_plan, dtype=jnp.int32)
    sentinel_b = jnp.int32(b)

    def _active_mask(st, steps):
        return (~st.done) & (st.active_team == opp_teams) & (steps < cap)

    def _cond(carry):
        st, _, _, steps, _, _, _, it, _ = carry
        return jnp.any(_active_mask(st, steps)) & (it < it_cap)

    def _body(carry):
        st, ks, rew_acc, steps, pend_act, pend_tt, has_pend, it, ec_all = carry
        active = _active_mask(st, steps)

        # 1. O(1) cache-hit check gated strictly on active games (inactive games never trigger slow mask)
        act_c, tt_c, hit_c = batch_cache_check(st, active)
        ready = active & (has_pend | hit_c)
        need_miss = active & (~ready)
        act_use = jnp.where(has_pend, pend_act, act_c)
        tt_use = jnp.where(has_pend, pend_tt, tt_c)

        # 2. Execute step_no_obs + O(1) walk_prep ONLY on `ready` games (chunk-compacted when k_step < B)
        need_post_rp = jnp.zeros((b,), dtype=jnp.bool_)
        if use_step_compact:
            cnt_s = jnp.sum(ready.astype(jnp.int32))
            idx_s = jnp.nonzero(ready, size=n_step_chunks * k_step, fill_value=0)[0].astype(jnp.int32)
            first_s = jnp.argmax(ready).astype(jnp.int32)

            def _sc_cond(cc):
                return cc[0] * jnp.int32(k_step) < cnt_s

            def _sc_body(cc):
                j, st_c, ks_c, rew_c, steps_c, nrp_c = cc
                base = j * jnp.int32(k_step)
                sl = jax.lax.dynamic_slice(idx_s, (base,), (k_step,))
                valid_sl = (base + step_iota) < cnt_s
                sel = jnp.where(valid_sl, sl, first_s)
                dst = jnp.where(valid_sl, sl, sentinel_b)

                st_sub = jax.tree_util.tree_map(lambda x: x[sel], st_c)
                ks_sub = ks_c[sel]
                sp = batch_split3(ks_sub)
                k_nxt_sub, k_stp_sub = sp[:, 0], sp[:, 2]
                a_sub = act_use[sel]
                tt_sub = tt_use[sel]
                ptm_sub = plan_teams_mask_all[sel]

                st_mid_sub, rew_sub, _, _ = batch_step_no_obs(k_stp_sub, st_sub, a_sub, tt_sub)
                if _use_st_gather:
                    mem_pre_sub, nrp_sub = batch_walk_prep(st_sub, st_sub.core_ai_mem, a_sub, st_mid_sub, ptm_sub, _map_ids_arr[sel])
                else:
                    mem_pre_sub, nrp_sub = batch_walk_prep(st_sub, st_sub.core_ai_mem, a_sub, st_mid_sub, ptm_sub)
                st_out_sub = st_mid_sub.replace(core_ai_mem=mem_pre_sub)

                st_c = jax.tree_util.tree_map(lambda o, r: o.at[dst].set(r, mode="drop"), st_c, st_out_sub)
                ks_c = ks_c.at[dst].set(k_nxt_sub, mode="drop")
                rew_c = rew_c.at[dst].set(rew_c[sel] + rew_sub, mode="drop")
                steps_c = steps_c.at[dst].set(steps_c[sel] + jnp.int32(1), mode="drop")
                nrp_c = nrp_c.at[dst].set(nrp_sub, mode="drop")
                return j + jnp.int32(1), st_c, ks_c, rew_c, steps_c, nrp_c

            _, st_new, ks_new, rew_new, steps_new, need_post_rp = jax.lax.while_loop(
                _sc_cond, _sc_body, (jnp.int32(0), st, ks, rew_acc, steps, need_post_rp)
            )
        else:
            def _do_full_step(_):
                sp = batch_split3(ks)
                k_nxt, k_stp = sp[:, 0], sp[:, 2]
                # Mask inactive lanes as done=True so step_no_obs skips combat/RF/lighting/end-turn on them!
                st_in = st.replace(done=st.done | (~ready))
                st_mid, rew_s, _, _ = batch_step_no_obs(k_stp, st_in, act_use, tt_use)
                if _use_st_gather:
                    mem_pre, nrp = batch_walk_prep(st_in, st.core_ai_mem, act_use, st_mid, plan_teams_mask_all, _map_ids_arr)
                else:
                    mem_pre, nrp = batch_walk_prep(st_in, st.core_ai_mem, act_use, st_mid, plan_teams_mask_all)
                st_step = st_mid.replace(core_ai_mem=mem_pre)
                st_o = jax.tree_util.tree_map(
                    lambda n, o: jnp.where(ready.reshape((b,) + (1,) * (o.ndim - 1)), n, o),
                    st_step,
                    st,
                )
                ks_o = jnp.where(ready[:, None], k_nxt, ks)
                rew_o = rew_acc + jnp.where(ready[:, None], rew_s, jnp.float32(0.0))
                stp_o = steps + ready.astype(jnp.int32)
                nrp_o = ready & nrp
                return st_o, ks_o, rew_o, stp_o, nrp_o

            st_new, ks_new, rew_new, steps_new, need_post_rp = jax.lax.cond(
                jnp.any(ready),
                _do_full_step,
                lambda _: (st, ks, rew_acc, steps, need_post_rp),
                None,
            )

        has_pend_new = jnp.where(ready, jnp.bool_(False), has_pend)

        # 3. Walk-lane compacted planner: ONE compiled _plan_next serves both rare cache-misses and ~22% post-step replans!
        # Walking games (~78%) have need_any_plan == False and NEVER enter get_action_mask or _plan_next.
        need_any_plan = need_miss | need_post_rp
        cnt_p = jnp.sum(need_any_plan.astype(jnp.int32))
        idx_p = jnp.nonzero(need_any_plan, size=n_plan_chunks * k_plan, fill_value=0)[0].astype(jnp.int32)
        first_p = jnp.argmax(need_any_plan).astype(jnp.int32)

        def _pc_cond(cc):
            return cc[0] * jnp.int32(k_plan) < cnt_p

        def _pc_body(cc):
            j, mem_all, pa_c, ptt_c, hp_c, ec_c = cc
            base = j * jnp.int32(k_plan)
            sl = jax.lax.dynamic_slice(idx_p, (base,), (k_plan,))
            valid_sl = (base + plan_iota) < cnt_p
            sel = jnp.where(valid_sl, sl, first_p)

            if _use_st_gather:
                st_light_all = st_new.replace(
                    core_los_bits=None,
                    core_los_bits_closed=None if static_tables.los_bits_closed is not None else st_new.core_los_bits_closed,
                )
                st_p = jax.tree_util.tree_map(lambda x: x[sel], st_light_all)
                mid_p = _map_ids_arr[sel]
            else:
                st_p = jax.tree_util.tree_map(lambda x: x[sel], st_new)
            is_m = need_miss[sel] & valid_sl
            is_r = need_post_rp[sel] & valid_sl

            # Cache-miss lanes need _update_tracking(..., turn_inc=False) before _plan_next (matches full_brutal_action)
            mem_trk = jax.lax.cond(
                jnp.any(is_m),
                lambda _: batch_update_track(st_p),
                lambda _: st_p.core_ai_mem,
                None,
            )
            mem_in_p = jax.tree_util.tree_map(
                lambda mt, mp: jnp.where(is_m.reshape((k_plan,) + (1,) * (mp.ndim - 1)), mt, mp),
                mem_trk,
                st_p.core_ai_mem,
            )
            if _use_ec:
                ec_p = jax.tree_util.tree_map(lambda x: x[sel], ec_c)
                if _use_st_gather:
                    mem_out_p, ec_out_p = batch_replan_one(st_p, mem_in_p, valid_sl, mid_p, ec_p)
                else:
                    mem_out_p, ec_out_p = batch_replan_one(st_p, mem_in_p, valid_sl, ec_p)
                dst_ec = jnp.where(valid_sl, sl, sentinel_b)
                ec_c = jax.tree_util.tree_map(lambda o, r: o.at[dst_ec].set(r, mode="drop"), ec_c, ec_out_p)
            else:
                if _use_st_gather:
                    mem_out_p = batch_replan_one(st_p, mem_in_p, valid_sl, mid_p)
                else:
                    mem_out_p = batch_replan_one(st_p, mem_in_p, valid_sl)

            # Post-step replan lanes write mem_out_p into st.core_ai_mem;
            # cache-miss lanes keep st.core_ai_mem untouched and store (pend_act, pend_tt) for exact step-0 parity.
            dst_r = jnp.where(is_r, sl, sentinel_b)
            mem_all = jax.tree_util.tree_map(lambda o, r: o.at[dst_r].set(r, mode="drop"), mem_all, mem_out_p)
            dst_m = jnp.where(is_m, sl, sentinel_b)
            pa_c = pa_c.at[dst_m].set(mem_out_p.plan_next_action, mode="drop")
            ptt_c = ptt_c.at[dst_m].set(mem_out_p.plan_throw_tile, mode="drop")
            hp_c = hp_c.at[dst_m].set(jnp.bool_(True), mode="drop")
            return j + jnp.int32(1), mem_all, pa_c, ptt_c, hp_c, ec_c

        _, mem_fin, pend_act_new, pend_tt_new, has_pend_fin, ec_fin = jax.lax.while_loop(
            _pc_cond,
            _pc_body,
            (jnp.int32(0), st_new.core_ai_mem, pend_act, pend_tt, has_pend_new, ec_all),
        )
        st_fin = st_new.replace(core_ai_mem=mem_fin)
        return st_fin, ks_new, rew_new, steps_new, pend_act_new, pend_tt_new, has_pend_fin, it + jnp.int32(1), ec_fin

    ec0 = jax.vmap(lambda _: init_enemy_cache(env, fast_mode=_ec_fast_mode))(jnp.arange(b)) if _use_ec else jnp.int32(0)
    init = (
        states,
        keys,
        jnp.zeros((b, 2), dtype=jnp.float32),
        jnp.zeros((b,), dtype=jnp.int32),
        jnp.zeros((b,), dtype=jnp.int32),
        jnp.full((b,), jnp.int32(-1), dtype=jnp.int32),
        jnp.zeros((b,), dtype=jnp.bool_),
        jnp.int32(0),
        ec0,
    )
    st_f, ks_f, rew_f, steps_f, _, _, _, _, _ = jax.lax.while_loop(_cond, _body, init)
    return st_f, rew_f, st_f.done, steps_f, ks_f


def make_brutal_turn_runner(
    env,
    max_steps: int | None = None,
    step_chunk_size: int | None = None,
    plan_chunk_size: int | None = None,
    plan_opp_only: bool = False,
    donate: bool = True,
):
    """Address-stable jitted whole-Brutal-turn runner with walk-lane compaction:
    ``states, rews[B, 2], dones[B], steps[B], keys = f(keys, states, opp_teams, params)``."""
    def _f(keys, states, opp_teams, params):
        return run_brutal_turn_fast(
            env, keys, states, params, opp_teams,
            max_steps=max_steps,
            step_chunk_size=step_chunk_size,
            plan_chunk_size=plan_chunk_size,
            plan_opp_only=plan_opp_only,
        )

    return jax.jit(_f, donate_argnums=(1,) if donate else ())


def replan_batch_compacted(
    env,
    params,
    states,
    mem_all,
    need_rp: jnp.ndarray,
    *,
    plan_chunk_size: int | None = None,
    plan_tail_chunk_size: int | None = None,
    static_tables=None,
    map_ids: jnp.ndarray | None = None,
    enemy_caches=None,
    compact_plan_iters: bool = True,
):
    """Plan C v2 Opt 3: Compacted batch replanner with outer active-lane re-compaction across
    `_plan_next`'s `while_loop(8)` units and `while_loop(2)` rethink passes.

    - Pass 0 runs ONE unit-plan step across `need_rp` games in chunks of `k_plan` (~95-98% finish immediately).
    - Any remaining unfinished/rethink games (~2-5%) are re-compacted into tiny `k_tail` chunks (32-64)
      so 1 slow game never forces `k_plan` lanes through 2-8 redundant iterations.
    - 100% bit-exact to `post_step_replan_one` (verified in exact mode and Brutal-Fast).
    Returns `(mem_fin, cnt_p)` (or `(mem_fin, cnt_p, ec_fin)` when `enemy_caches is not None`).
    """
    from jaxcom.core_brutal_full import post_step_replan_one, post_step_replan_one_step

    need_rp = jnp.asarray(need_rp, dtype=jnp.bool_)
    b = int(need_rp.shape[0])
    k_plan = min(b, max(64, (3 * b) // 8)) if plan_chunk_size is None else min(b, max(1, int(plan_chunk_size)))
    k_tail = (
        min(k_plan, max(16, b // 32))
        if plan_tail_chunk_size is None
        else min(k_plan, max(1, int(plan_tail_chunk_size)))
    )
    n_plan_chunks = -(-b // k_plan)
    n_tail_chunks = -(-b // k_tail)
    plan_iota = jnp.arange(k_plan, dtype=jnp.int32)
    tail_iota = jnp.arange(k_tail, dtype=jnp.int32)
    sentinel_b = jnp.int32(b)

    _use_st_g = (static_tables is not None) and (map_ids is not None) and (static_tables.los_bits is not None)
    _mid_arr = jnp.asarray(map_ids, dtype=jnp.int32) if _use_st_g else None
    _has_ec = enemy_caches is not None

    st_src = (
        states.replace(
            core_los_bits=None,
            core_los_bits_closed=None if static_tables.los_bits_closed is not None else states.core_los_bits_closed,
        )
        if _use_st_g
        else states
    )

    cnt_p = jnp.sum(need_rp.astype(jnp.int32))
    idx_p = jnp.nonzero(need_rp, size=n_plan_chunks * k_plan, fill_value=0)[0].astype(jnp.int32)
    first_p = jnp.argmax(need_rp).astype(jnp.int32)

    if not compact_plan_iters:
        if _use_st_g:
            if _has_ec:
                def _rp_full(st_light, m, la, mid, ec_i):
                    st_full = st_light.replace(
                        core_los_bits=static_tables.los_bits[mid],
                        core_los_bits_closed=(
                            static_tables.los_bits_closed[mid]
                            if static_tables.los_bits_closed is not None
                            else st_light.core_los_bits_closed
                        ),
                    )
                    return post_step_replan_one(
                        env, params, st_full, m, lane_active=la, static_tables=static_tables, map_id=mid, enemy_cache=ec_i,
                    )
                batch_rp = jax.vmap(_rp_full, in_axes=(0, 0, 0, 0, 0))
            else:
                def _rp_full(st_light, m, la, mid):
                    st_full = st_light.replace(
                        core_los_bits=static_tables.los_bits[mid],
                        core_los_bits_closed=(
                            static_tables.los_bits_closed[mid]
                            if static_tables.los_bits_closed is not None
                            else st_light.core_los_bits_closed
                        ),
                    )
                    return post_step_replan_one(
                        env, params, st_full, m, lane_active=la, static_tables=static_tables, map_id=mid,
                    )
                batch_rp = jax.vmap(_rp_full, in_axes=(0, 0, 0, 0))
        else:
            if _has_ec:
                batch_rp = jax.vmap(
                    lambda ns, m, la, ec_i: post_step_replan_one(env, params, ns, m, lane_active=la, enemy_cache=ec_i),
                    in_axes=(0, 0, 0, 0),
                )
            else:
                batch_rp = jax.vmap(
                    lambda ns, m, la: post_step_replan_one(env, params, ns, m, lane_active=la),
                    in_axes=(0, 0, 0),
                )

        def _pc_old(cc):
            j, ma, ecc = cc
            base = j * jnp.int32(k_plan)
            sl = jax.lax.dynamic_slice(idx_p, (base,), (k_plan,))
            val = (base + plan_iota) < cnt_p
            sel = jnp.where(val, sl, first_p)
            st_p = jax.tree_util.tree_map(lambda x: x[sel], st_src)
            m_p = jax.tree_util.tree_map(lambda x: x[sel], ma)
            if _use_st_g:
                if _has_ec:
                    ec_p = jax.tree_util.tree_map(lambda x: x[sel], ecc)
                    m_out, ec_out = batch_rp(st_p, m_p, val, _mid_arr[sel], ec_p)
                else:
                    m_out = batch_rp(st_p, m_p, val, _mid_arr[sel])
            else:
                if _has_ec:
                    ec_p = jax.tree_util.tree_map(lambda x: x[sel], ecc)
                    m_out, ec_out = batch_rp(st_p, m_p, val, ec_p)
                else:
                    m_out = batch_rp(st_p, m_p, val)
            dst = jnp.where(val, sl, sentinel_b)
            ma = jax.tree_util.tree_map(lambda o, r: o.at[dst].set(r, mode="drop"), ma, m_out)
            if _has_ec:
                ecc = jax.tree_util.tree_map(lambda o, r: o.at[dst].set(r, mode="drop"), ecc, ec_out)
            return j + jnp.int32(1), ma, ecc

        _, mem_fin, ec_fin = jax.lax.while_loop(
            lambda cc: cc[0] * jnp.int32(k_plan) < cnt_p,
            _pc_old,
            (jnp.int32(0), mem_all, enemy_caches if _has_ec else jnp.int32(0)),
        )
        return (mem_fin, cnt_p, ec_fin) if _has_ec else (mem_fin, cnt_p)

    # Opt 3: Single-step outer re-compaction
    if _use_st_g:
        if _has_ec:
            def _rp_step(st_light, m, la, ru, it, mid, ec_i):
                st_full = st_light.replace(
                    core_los_bits=static_tables.los_bits[mid],
                    core_los_bits_closed=(
                        static_tables.los_bits_closed[mid]
                        if static_tables.los_bits_closed is not None
                        else st_light.core_los_bits_closed
                    ),
                )
                return post_step_replan_one_step(
                    env, params, st_full, m, la, ru, it, static_tables=static_tables, map_id=mid, enemy_cache=ec_i,
                )
            batch_step = jax.vmap(_rp_step, in_axes=(0, 0, 0, 0, 0, 0, 0))
        else:
            def _rp_step(st_light, m, la, ru, it, mid):
                st_full = st_light.replace(
                    core_los_bits=static_tables.los_bits[mid],
                    core_los_bits_closed=(
                        static_tables.los_bits_closed[mid]
                        if static_tables.los_bits_closed is not None
                        else st_light.core_los_bits_closed
                    ),
                )
                return post_step_replan_one_step(
                    env, params, st_full, m, la, ru, it, static_tables=static_tables, map_id=mid,
                )
            batch_step = jax.vmap(_rp_step, in_axes=(0, 0, 0, 0, 0, 0))
    else:
        if _has_ec:
            batch_step = jax.vmap(
                lambda ns, m, la, ru, it, ec_i: post_step_replan_one_step(env, params, ns, m, la, ru, it, enemy_cache=ec_i),
                in_axes=(0, 0, 0, 0, 0, 0),
            )
        else:
            batch_step = jax.vmap(
                lambda ns, m, la, ru, it: post_step_replan_one_step(env, params, ns, m, la, ru, it),
                in_axes=(0, 0, 0, 0, 0),
            )

    fin0 = ~need_rp
    ru0 = jnp.full((b,), jnp.int8(-1), dtype=jnp.int8)
    it0 = jnp.zeros((b,), dtype=jnp.int32)
    ec0 = enemy_caches if _has_ec else jnp.int32(0)

    # Pass 0: wide chunk k_plan (1 step only — ~95-98% of replanning games finish immediately!)
    def _p0_body(cc):
        j, ma, ecc, fin, ru, it = cc
        base = j * jnp.int32(k_plan)
        sl = jax.lax.dynamic_slice(idx_p, (base,), (k_plan,))
        val = (base + plan_iota) < cnt_p
        sel = jnp.where(val, sl, first_p)
        st_p = jax.tree_util.tree_map(lambda x: x[sel], st_src)
        m_p = jax.tree_util.tree_map(lambda x: x[sel], ma)
        ru_p = jnp.full((k_plan,), jnp.int8(-1), dtype=jnp.int8)
        it_p = jnp.zeros((k_plan,), dtype=jnp.int32)
        if _use_st_g:
            if _has_ec:
                ec_p = jax.tree_util.tree_map(lambda x: x[sel], ecc)
                m_out, f_out, ru_out, it_out, ec_out = batch_step(st_p, m_p, val, ru_p, it_p, _mid_arr[sel], ec_p)
            else:
                m_out, f_out, ru_out, it_out = batch_step(st_p, m_p, val, ru_p, it_p, _mid_arr[sel])
        else:
            if _has_ec:
                ec_p = jax.tree_util.tree_map(lambda x: x[sel], ecc)
                m_out, f_out, ru_out, it_out, ec_out = batch_step(st_p, m_p, val, ru_p, it_p, ec_p)
            else:
                m_out, f_out, ru_out, it_out = batch_step(st_p, m_p, val, ru_p, it_p)
        dst = jnp.where(val, sl, sentinel_b)
        ma = jax.tree_util.tree_map(lambda o, r: o.at[dst].set(r, mode="drop"), ma, m_out)
        if _has_ec:
            ecc = jax.tree_util.tree_map(lambda o, r: o.at[dst].set(r, mode="drop"), ecc, ec_out)
        fin = fin.at[dst].set(f_out, mode="drop")
        ru = ru.at[dst].set(ru_out, mode="drop")
        it = it.at[dst].set(it_out, mode="drop")
        return j + jnp.int32(1), ma, ecc, fin, ru, it

    _, mem_p0, ec_p0, fin_p0, ru_p0, it_p0 = jax.lax.while_loop(
        lambda cc: cc[0] * jnp.int32(k_plan) < cnt_p,
        _p0_body,
        (jnp.int32(0), mem_all, ec0, fin0, ru0, it0),
    )

    # Tail loop: re-compact ONLY the ~2-5% remaining unfinished/rethink games into tiny k_tail chunks!
    max_tail_rounds = jnp.int32(2 * env.units_per_team + 2)

    def _tail_cond(tc):
        rnd, ma, ecc, fin, ru, it = tc
        return (rnd < max_tail_rounds) & jnp.any(need_rp & (~fin))

    def _tail_body(tc):
        rnd, ma, ecc, fin, ru, it = tc
        rem = need_rp & (~fin)
        cnt_t = jnp.sum(rem.astype(jnp.int32))
        idx_t = jnp.nonzero(rem, size=n_tail_chunks * k_tail, fill_value=0)[0].astype(jnp.int32)
        first_t = jnp.argmax(rem).astype(jnp.int32)

        def _tc_body(cc):
            j, m_c, ec_c, f_c, r_c, i_c = cc
            base = j * jnp.int32(k_tail)
            sl = jax.lax.dynamic_slice(idx_t, (base,), (k_tail,))
            val = (base + tail_iota) < cnt_t
            sel = jnp.where(val, sl, first_t)
            st_p = jax.tree_util.tree_map(lambda x: x[sel], st_src)
            m_p = jax.tree_util.tree_map(lambda x: x[sel], m_c)
            ru_p = r_c[sel]
            it_p = i_c[sel]
            if _use_st_g:
                if _has_ec:
                    ec_p = jax.tree_util.tree_map(lambda x: x[sel], ec_c)
                    m_out, f_out, ru_out, it_out, ec_out = batch_step(st_p, m_p, val, ru_p, it_p, _mid_arr[sel], ec_p)
                else:
                    m_out, f_out, ru_out, it_out = batch_step(st_p, m_p, val, ru_p, it_p, _mid_arr[sel])
            else:
                if _has_ec:
                    ec_p = jax.tree_util.tree_map(lambda x: x[sel], ec_c)
                    m_out, f_out, ru_out, it_out, ec_out = batch_step(st_p, m_p, val, ru_p, it_p, ec_p)
                else:
                    m_out, f_out, ru_out, it_out = batch_step(st_p, m_p, val, ru_p, it_p)
            dst = jnp.where(val, sl, sentinel_b)
            m_c = jax.tree_util.tree_map(lambda o, r: o.at[dst].set(r, mode="drop"), m_c, m_out)
            if _has_ec:
                ec_c = jax.tree_util.tree_map(lambda o, r: o.at[dst].set(r, mode="drop"), ec_c, ec_out)
            f_c = f_c.at[dst].set(f_out, mode="drop")
            r_c = r_c.at[dst].set(ru_out, mode="drop")
            i_c = i_c.at[dst].set(it_out, mode="drop")
            return j + jnp.int32(1), m_c, ec_c, f_c, r_c, i_c

        _, ma, ecc, fin, ru, it = jax.lax.while_loop(
            lambda cc: cc[0] * jnp.int32(k_tail) < cnt_t,
            _tc_body,
            (jnp.int32(0), ma, ecc, fin, ru, it),
        )
        return rnd + jnp.int32(1), ma, ecc, fin, ru, it

    _, mem_fin, ec_fin, _, _, _ = jax.lax.while_loop(
        _tail_cond,
        _tail_body,
        (jnp.int32(0), mem_p0, ec_p0, fin_p0, ru_p0, it_p0),
    )
    return (mem_fin, cnt_p, ec_fin) if _has_ec else (mem_fin, cnt_p)


def step_brutal_compacted(
    env,
    keys: jnp.ndarray,
    states,
    params,
    active_mask: jnp.ndarray,
    *,
    actions_override: jnp.ndarray | None = None,
    plan_chunk_size: int | None = None,
    plan_tail_chunk_size: int | None = None,
    plan_teams_mask: jnp.ndarray | None = None,
    static_tables=None,
    map_ids: jnp.ndarray | None = None,
    enemy_caches=None,
    compact_plan_iters: bool = True,
):
    """Execute ONE batched step for `active_mask` games with walk-lane compaction on Brutal replans.

    - For games where `active_mask` is True: picks cached Brutal action (or `actions_override`),
      runs `step_no_obs(..., skip_brutal_post_step=True)`, runs O(1) `post_step_walk_prep`,
      and gathers ONLY the ~22% replanning games into compact chunks of `plan_chunk_size` for
      `get_action_mask + _plan_next`. Walking games (~78%) NEVER enter the planner!
    - With `compact_plan_iters=True` (Opt 3), Pass 0 runs ONE unit step at `plan_chunk_size` and
      re-compacts only the ~2-5% unfinished/rethink games into `plan_tail_chunk_size` chunks.
    - Inactive games (`~active_mask`) take the zero-cost `done=True` fast path and remain unchanged.
    """
    from jaxcom.core_brutal_full import (
        _norm_tt,
        _update_tracking,
        full_brutal_action_cache_check,
        post_step_walk_prep,
    )

    active = jnp.asarray(active_mask, dtype=jnp.bool_) & (~states.done)
    b = int(active.shape[0])
    ptm_all = (
        jnp.full((b,), jnp.int32(params.core_brutal_full_teams), dtype=jnp.int32)
        if plan_teams_mask is None
        else jnp.asarray(plan_teams_mask, dtype=jnp.int32)
    )

    _use_st_g = (static_tables is not None) and (map_ids is not None) and (static_tables.los_bits is not None)
    _mid_arr = jnp.asarray(map_ids, dtype=jnp.int32) if _use_st_g else None

    batch_cc = jax.vmap(lambda s, a: full_brutal_action_cache_check(env, s, params, active=a), in_axes=(0, 0))
    batch_ut = jax.vmap(lambda s: _update_tracking(env, s, params, _norm_tt(s.core_ai_mem), s.active_team, jnp.bool_(False)))
    batch_sno = jax.vmap(
        lambda k, s, a, tt: env.step_no_obs(
            k, s, a, params, brutal_think=jnp.bool_(True), throw_tile=tt, skip_brutal_post_step=True
        ),
        in_axes=(0, 0, 0, 0),
    )
    if _use_st_g:
        batch_wp = jax.vmap(
            lambda ps, m, a, ns, ptm, mid: post_step_walk_prep(
                env, params, ps, m, a, ns, plan_teams_mask=ptm, static_tables=static_tables, map_id=mid,
            ),
            in_axes=(0, 0, 0, 0, 0, 0),
        )
    else:
        batch_wp = jax.vmap(
            lambda ps, m, a, ns, ptm: post_step_walk_prep(env, params, ps, m, a, ns, plan_teams_mask=ptm),
            in_axes=(0, 0, 0, 0, 0),
        )
    _has_ec_sc = enemy_caches is not None

    ec_cur = enemy_caches
    if actions_override is None:
        act_c, tt_c, hit_c = batch_cc(states, active)
        need_miss = active & (~hit_c)
        # Rare cache-miss fallback (only step 0 after reset); 0.00 ms when all active games hit cache!
        def _resolve_miss(_):
            m_trk = batch_ut(states)
            if _has_ec_sc:
                m_out, _, ec_f = replan_batch_compacted(
                    env, params, states, m_trk, need_miss,
                    plan_chunk_size=plan_chunk_size, plan_tail_chunk_size=plan_tail_chunk_size,
                    static_tables=static_tables, map_ids=map_ids, enemy_caches=ec_cur,
                    compact_plan_iters=compact_plan_iters,
                )
            else:
                m_out, _ = replan_batch_compacted(
                    env, params, states, m_trk, need_miss,
                    plan_chunk_size=plan_chunk_size, plan_tail_chunk_size=plan_tail_chunk_size,
                    static_tables=static_tables, map_ids=map_ids, enemy_caches=None,
                    compact_plan_iters=compact_plan_iters,
                )
                ec_f = jnp.int32(0)
            ac_f = jnp.where(need_miss, m_out.plan_next_action, act_c)
            tc_f = jnp.where(need_miss, m_out.plan_throw_tile, tt_c)
            return ac_f, tc_f, ec_f

        act_use, tt_use, ec_after_miss = jax.lax.cond(
            jnp.any(need_miss),
            _resolve_miss,
            lambda _: (act_c, tt_c, ec_cur if _has_ec_sc else jnp.int32(0)),
            None,
        )
        if _has_ec_sc:
            ec_cur = ec_after_miss
    else:
        act_use = actions_override.astype(jnp.int32)
        tt_use = jnp.full((b,), jnp.int32(-1), dtype=jnp.int32)

    st_in = states.replace(done=states.done | (~active))
    st_mid, rew_s, _, _ = batch_sno(keys, st_in, act_use, tt_use)
    if _use_st_g:
        mem_pre, nrp = batch_wp(st_in, states.core_ai_mem, act_use, st_mid, ptm_all, _mid_arr)
    else:
        mem_pre, nrp = batch_wp(st_in, states.core_ai_mem, act_use, st_mid, ptm_all)
    st_step = st_mid.replace(core_ai_mem=mem_pre)

    st_new = jax.tree_util.tree_map(
        lambda n, o: jnp.where(active.reshape((b,) + (1,) * (o.ndim - 1)), n, o),
        st_step,
        states,
    )
    rew_out = jnp.where(active[:, None], rew_s, jnp.float32(0.0))
    need_rp = active & nrp

    if _has_ec_sc:
        mem_fin, cnt_p, ec_fin = replan_batch_compacted(
            env, params, st_new, st_new.core_ai_mem, need_rp,
            plan_chunk_size=plan_chunk_size, plan_tail_chunk_size=plan_tail_chunk_size,
            static_tables=static_tables, map_ids=map_ids, enemy_caches=ec_cur,
            compact_plan_iters=compact_plan_iters,
        )
        st_fin = st_new.replace(core_ai_mem=mem_fin)
        return st_fin, rew_out, st_fin.done, cnt_p, ec_fin

    mem_fin, cnt_p = replan_batch_compacted(
        env, params, st_new, st_new.core_ai_mem, need_rp,
        plan_chunk_size=plan_chunk_size, plan_tail_chunk_size=plan_tail_chunk_size,
        static_tables=static_tables, map_ids=map_ids, enemy_caches=None,
        compact_plan_iters=compact_plan_iters,
    )
    st_fin = st_new.replace(core_ai_mem=mem_fin)
    return st_fin, rew_out, st_fin.done, cnt_p
