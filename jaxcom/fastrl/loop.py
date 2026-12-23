"""Fully-jitted training loop skeleton: lax.scan over `chunk` updates per host call, no host syncs inside.

algo = Algo(init, policy_params, update):
  init(rng) -> algo_state
  policy_params(algo_state) -> params used by the collector
  update(algo_state, batch, rng) -> (algo_state, metrics: dict of scalars)
Opponent params (for opponent="frozen") live in the loop carry and are refreshed from the policy every
`opp_refresh` updates (frozen self-play copy); pass opp_refresh=0 to keep the given ones."""
from __future__ import annotations
import queue
import threading
import time
from typing import Any, Callable, NamedTuple, Optional
import jax
import jax.numpy as jnp


class Algo(NamedTuple):
    init: Callable
    policy_params: Callable
    update: Callable


def _copy_params(params: Any, device: Optional[Any] = None) -> Any:
    """Copy policy parameters onto target device (tiny vs rollout buffer) so update can donate train_state safely."""
    if device is not None:
        return jax.device_put(jax.tree_util.tree_map(jnp.copy, params), device)
    return jax.tree_util.tree_map(jnp.copy, params)


def _put_device(tree: Any, device: Optional[Any]) -> Any:
    return jax.device_put(tree, device) if device is not None else tree


def make_train(collector, algo: Algo, env_params, chunk: int = 1, opp_refresh: int = 0):
    from jaxcom.compile_utils import auto_configure_compile_cache
    auto_configure_compile_cache()
    init_c, collect = collector

    def _one(carry, _):
        runner, a_state, opp, it, rng = carry
        rng, k1, k2 = jax.random.split(rng, 3)
        p = algo.policy_params(a_state)
        if opp_refresh > 0:
            opp = jax.lax.cond(it % opp_refresh == 0, lambda _: p, lambda _: opp, None)
        runner, batch = collect(runner, p, opp, env_params, k1)
        a_state, m = algo.update(a_state, batch, k2)
        m = dict(m, win_rate=jnp.sum(batch["ep_win"]) / jnp.maximum(jnp.sum(batch["done"]), 1),
                 episodes=jnp.sum(batch["done"]).astype(jnp.float32))
        return (runner, a_state, opp, it + 1, rng), m

    @jax.jit(donate_argnums=(0,))
    def run_chunk(carry):
        return jax.lax.scan(_one, carry, None, length=chunk)

    def train(rng, num_chunks: int, opp_params: Any = None, log: Optional[Callable] = None):
        rng, k_env, k_alg = jax.random.split(rng, 3)
        a_state = algo.init(k_alg)
        opp = jax.tree_util.tree_map(jnp.copy, algo.policy_params(a_state) if opp_params is None else opp_params)
        carry = (init_c(k_env, env_params), a_state, opp, jnp.int32(0), rng)
        pending, hist, t0 = None, [], time.time()
        for i in range(num_chunks):
            carry, m = run_chunk(carry)            # async dispatch; fetch the previous chunk's metrics meanwhile
            if pending is not None:
                hist.append(jax.device_get(pending))
                if log: log(len(hist) - 1, hist[-1], time.time() - t0)
            pending = m
        hist.append(jax.device_get(pending))
        if log: log(len(hist) - 1, hist[-1], time.time() - t0)
        return carry, hist
    return train, run_chunk


def make_async_train(
    collector,
    algo: Algo,
    env_params,
    chunk: int = 1,
    opp_refresh: int = 0,
    use_thread: bool = True,
    actor_device: Optional[Any] = None,
    learner_device: Optional[Any] = None,
):
    """Double-buffered async overlapped rollout + algorithm update (1-step bounded policy lag).

    Splits collection (`j_collect`, donating runner state) and learner update (`j_update`, donating
    algo_state and trajectory batch) into two independent jitted executables connected by a 2-slot
    double buffer. While `j_update` trains on batch k-1, `j_collect` concurrently collects batch k
    with a read-only parameter snapshot (theta_{k-1}):
      - Zero data dependency between rollout k and update k.
      - Update k donates algo_state and batch k-1 safely without aliasing rollout k's snapshot.
      - With `use_thread=True` (default), a dedicated actor thread feeds `batch_q(maxsize=2)` so host
        dispatch, metric fetches, and (when `actor_device != learner_device`) hardware execution run
        concurrently. With `use_thread=False`, dispatches both asynchronously on the main thread.
    Returns `(train, (j_collect, j_update))` with the same `(carry, hist)` signature as `make_train`
    (`num_chunks * chunk` total updates; metrics stacked per chunk of `chunk` updates).
    """
    init_c, collect = collector
    cross_device = (actor_device is not None) and (learner_device is not None) and (actor_device != learner_device)

    @jax.jit(donate_argnums=(0,))
    def j_collect(runner, p, opp, k_roll):
        runner, batch = collect(runner, p, opp, env_params, k_roll)
        ep_win = jnp.sum(batch["ep_win"])
        ep_done = jnp.sum(batch["done"]).astype(jnp.float32)
        return runner, batch, ep_win, ep_done

    @jax.jit(donate_argnums=(0,))
    def j_update(a_state, batch, ep_win, ep_done, k_upd):
        a_state, m = algo.update(a_state, batch, k_upd)
        m = dict(m, win_rate=ep_win / jnp.maximum(ep_done, 1.0), episodes=ep_done)
        return a_state, m

    def train(rng, num_chunks: int, opp_params: Any = None, log: Optional[Callable] = None):
        total_updates = int(num_chunks) * int(chunk)
        rng, k_env, k_alg = jax.random.split(rng, 3)
        a_state = _put_device(algo.init(k_alg), learner_device)
        init_p = algo.policy_params(a_state)
        opp_base = init_p if opp_params is None else opp_params
        opp_actor = _copy_params(opp_base, actor_device)
        runner = _put_device(init_c(k_env, env_params), actor_device)
        snap_p = _copy_params(init_p, actor_device)

        hist, t0 = [], time.time()
        if total_updates <= 0:
            carry = (runner, a_state, opp_actor, jnp.int32(0), rng)
            return carry, hist

        chunk_pending: list[Any] = []
        prev_chunk_metrics = None

        def _flush_chunk(force: bool = False):
            nonlocal prev_chunk_metrics
            if prev_chunk_metrics is not None:
                fetched = jax.device_get(prev_chunk_metrics)
                stacked = {k: jnp.asarray([m[k] for m in fetched]) for k in fetched[0]}
                hist.append(stacked)
                if log:
                    log(len(hist) - 1, hist[-1], time.time() - t0)
                prev_chunk_metrics = None
            if force and chunk_pending:
                fetched = jax.device_get(chunk_pending)
                stacked = {k: jnp.asarray([m[k] for m in fetched]) for k in fetched[0]}
                hist.append(stacked)
                if log:
                    log(len(hist) - 1, hist[-1], time.time() - t0)
                chunk_pending.clear()

        if use_thread:
            param_q: queue.Queue = queue.Queue(maxsize=2)
            batch_q: queue.Queue = queue.Queue(maxsize=2)
            actor_final: dict[str, Any] = {"runner": runner, "opp": opp_actor, "error": None}

            def _actor_worker():
                r_state = runner
                opp_cur = opp_actor
                try:
                    while True:
                        job = param_q.get()
                        if job is None:
                            break
                        it_idx, p_snap, k_roll, refresh_opp = job
                        if refresh_opp:
                            opp_cur = p_snap
                        r_state, batch, ep_win, ep_done = j_collect(r_state, p_snap, opp_cur, k_roll)
                        if cross_device:
                            batch = jax.device_put(batch, learner_device)
                            ep_win = jax.device_put(ep_win, learner_device)
                            ep_done = jax.device_put(ep_done, learner_device)
                        batch_q.put((it_idx, batch, ep_win, ep_done, None))
                except BaseException as exc:
                    actor_final["error"] = exc
                    batch_q.put((-1, None, None, None, exc))
                finally:
                    actor_final["runner"] = r_state
                    actor_final["opp"] = opp_cur

            actor_thread = threading.Thread(target=_actor_worker, name="fastrl-actor", daemon=True)
            actor_thread.start()
            try:
                # Prime pipeline: dispatch rollout 0 immediately
                rng, k_roll0 = jax.random.split(rng)
                param_q.put((0, snap_p, _put_device(k_roll0, actor_device), opp_refresh > 0))

                for it in range(total_updates):
                    item = batch_q.get()
                    _, batch, ep_win, ep_done, err = item
                    if err is not None:
                        raise err

                    # Dispatch rollout (it + 1) BEFORE update(it) so actor and learner overlap
                    if it + 1 < total_updates:
                        rng, k_roll = jax.random.split(rng)
                        refresh = (opp_refresh > 0) and (((it + 1) % opp_refresh) == 0)
                        param_q.put((it + 1, snap_p, _put_device(k_roll, actor_device), refresh))

                    rng, k_upd = jax.random.split(rng)
                    a_state, m = j_update(a_state, batch, ep_win, ep_done, _put_device(k_upd, learner_device))
                    if it + 1 < total_updates:
                        snap_p = _copy_params(algo.policy_params(a_state), actor_device)

                    chunk_pending.append(m)
                    if len(chunk_pending) == chunk:
                        _flush_chunk(force=False)
                        prev_chunk_metrics = list(chunk_pending)
                        chunk_pending.clear()
            finally:
                param_q.put(None)
                actor_thread.join(timeout=30.0)
            runner = actor_final["runner"]
            opp_actor = actor_final["opp"]
            if actor_final["error"] is not None:
                raise actor_final["error"]
        else:
            # Main-thread double-buffered async dispatch (no thread overhead)
            rng, k_roll0 = jax.random.split(rng)
            if opp_refresh > 0:
                opp_actor = snap_p
            runner, pending_batch, pending_win, pending_done = j_collect(
                runner, snap_p, opp_actor, _put_device(k_roll0, actor_device)
            )
            for it in range(total_updates):
                batch = _put_device(pending_batch, learner_device) if cross_device else pending_batch
                ep_win = _put_device(pending_win, learner_device) if cross_device else pending_win
                ep_done = _put_device(pending_done, learner_device) if cross_device else pending_done
                pending_batch = None  # drop reference so j_update can donate immediately

                if it + 1 < total_updates:
                    rng, k_roll = jax.random.split(rng)
                rng, k_upd = jax.random.split(rng)
                a_state, m = j_update(a_state, batch, ep_win, ep_done, _put_device(k_upd, learner_device))

                if it + 1 < total_updates:
                    if opp_refresh > 0 and ((it + 1) % opp_refresh) == 0:
                        opp_actor = snap_p
                    runner, pending_batch, pending_win, pending_done = j_collect(
                        runner, snap_p, opp_actor, _put_device(k_roll, actor_device)
                    )
                    snap_p = _copy_params(algo.policy_params(a_state), actor_device)

                chunk_pending.append(m)
                if len(chunk_pending) == chunk:
                    _flush_chunk(force=False)
                    prev_chunk_metrics = list(chunk_pending)
                    chunk_pending.clear()

        _flush_chunk(force=True)
        carry = (runner, a_state, opp_actor, jnp.int32(total_updates), rng)
        return carry, hist

    return train, (j_collect, j_update)
