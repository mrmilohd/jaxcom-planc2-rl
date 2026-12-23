"""Fast, algorithm-agnostic JaxCom rollout collector (trainspeed).

Tricks (all measured in REPORT.md): one jitted lax.scan per rollout; per-update map pool for resets (no per-tick
batch reset); learner network evaluated only on envs whose learner team is active (compact_apply); scripted bots
only on envs where the bot acts; fp16 spatial obs storage; stored learner GRU carry per tick (enables
learner-tick packing and exact stored-state forwards)."""
from __future__ import annotations
from typing import Any, Callable, Dict, Optional, Sequence
import jax
import jax.numpy as jnp
from jaxcom.fastrl.opponents import make_opponent, compact_apply


def _resolve_obs_dtype(obs_dtype: Any) -> jnp.dtype:
    if isinstance(obs_dtype, str):
        return getattr(jnp, obs_dtype)
    return jnp.dtype(obs_dtype)


def make_collector(env, apply_fn: Callable, num_envs: int = 8192, num_steps: int = 8, hidden_dim: int = 256,
                   opponent: str = "brutal", team0_frac: float = 0.5, compact: bool = True,
                   reset_pool: bool = True, sample_fn: Optional[Callable] = None,
                   obs_dtype: Any = jnp.float16):
    """apply_fn(params, obs, carry, done) -> (masked_logits[E,A], value[E], new_carry[E,H]).
    opponent: brutal | greedy | tactical | openxcom | frozen | self.
    sample_fn(key, masked_logits) -> int32 actions (default: categorical; e.g. epsilon-greedy for DQN). Note it is
    a static Python function; put a schedule inside it via the key / a closed-over constant.
    Returns (init, collect):
      init(rng, env_params) -> runner
      collect(runner, params, opp_params, env_params, rng) -> (runner, batch)
    batch fields are (T, E, ...): obs, act, rew, done, done_prev, val, logp, is_lrn, lrn_carry; plus last_val (E,),
    and episode metrics: ep_done (T,E), ep_win (T,E)."""
    E = num_envs
    obs_dt = _resolve_obs_dtype(obs_dtype)
    n_t0 = int(round(team0_frac * E))
    learner_teams = jnp.concatenate([jnp.zeros((n_t0,), jnp.int32), jnp.ones((E - n_t0,), jnp.int32)])
    batch_reset = jax.vmap(env.reset, in_axes=(0, None))
    batch_step = jax.vmap(env.step, in_axes=(0, 0, 0, None))
    opp_fn = make_opponent(opponent, env, apply_fn)

    def init(rng, env_params):
        if not static_flags:
            pin_flags(env_params)
        obs, st = batch_reset(jax.random.split(rng, E), env_params)
        runner = dict(
            st=st, obs=obs,
            c0=jnp.zeros((E, hidden_dim), jnp.float32),
            c1=jnp.zeros((E, hidden_dim), jnp.float32),
            done=jnp.zeros((E,), bool),
        )
        return jax.tree_util.tree_map(lambda x: jnp.array(x, copy=True), runner)

    static_flags = {}

    def pin_flags(env_params):
        """Call once outside jit with the concrete EnvParams: later traced copies get enable_* pinned to it."""
        static_flags.update({f: getattr(env_params, f) for f in env_params.__dataclass_fields__ if f.startswith("enable_")})

    def collect(runner, params, opp_params, env_params, rng):
        if static_flags:
            env_params = env_params.replace(**static_flags)
        rng, k_pool = jax.random.split(rng)
        if reset_pool:
            pool_obs, pool_st = batch_reset(jax.random.split(k_pool, E), env_params)
        start_done = runner["done"]

        def step(carry, _):
            st, obs, c0, c1, l_done, ptr, key = carry
            key, k_a, k_o, k_s, k_r = jax.random.split(key, 5)
            cur_team = st.active_team
            is_lrn = cur_team == learner_teams
            cur_c = jnp.where((cur_team == 0)[:, None], c0, c1)
            lrn_c = jnp.where((learner_teams == 0)[:, None], c0, c1)
            c0 = jnp.where(l_done[:, None], 0.0, c0)
            c1 = jnp.where(l_done[:, None], 0.0, c1)
            if compact and opp_fn is not None:
                lg, val, nc_l = compact_apply(apply_fn, params, obs, cur_c, l_done, is_lrn)
            else:
                lg, val, nc_l = apply_fn(params, obs, cur_c, l_done)
            a_l = (jax.random.categorical(k_a, lg) if sample_fn is None else sample_fn(k_a, lg)).astype(jnp.int32)
            lsm = jax.nn.log_softmax(jnp.where(obs["action_mask"], lg, -1e9))
            logp = jnp.take_along_axis(lsm, a_l[:, None], -1)[:, 0]
            if opp_fn is None:
                act, nc_o = a_l, nc_l
            else:
                a_o, nc_o = opp_fn(opp_params, obs, cur_c, l_done, st, env_params, k_o, ~is_lrn)
                act = jnp.where(is_lrn, a_l, a_o)
            nc = jnp.where(is_lrn[:, None], nc_l, nc_o)
            c0 = jnp.where((cur_team == 0)[:, None], nc, c0)
            c1 = jnp.where((cur_team == 1)[:, None], nc, c1)
            o2, s2, r2, done, _ = batch_step(jax.random.split(k_s, E), st, act, env_params)
            rew = jnp.where(learner_teams == 0, r2[:, 0], r2[:, 1])
            # --- V4 HOOK trunc begin ---
            if env_params.core_trunc_v4:  # collector has no gamma: adds V(s_T) undiscounted (turn_gae's gamma is ~0.99)
                from jaxcom.mechanics.core_acc_v4 import trunc_bootstrap
                rew = rew + trunc_bootstrap(env, apply_fn, params, s2, env_params, learner_teams, c0, c1, done, 1.0)
            # --- V4 HOOK trunc end ---
            win = done & (s2.winner == learner_teams)
            if reset_pool:
                src = jnp.clip(ptr + jnp.cumsum(done.astype(jnp.int32)) - 1, 0, E - 1)
                over = ptr + jnp.sum(done.astype(jnp.int32)) > E
                r_obs, r_st = jax.lax.cond(
                    over, lambda _: batch_reset(jax.random.split(k_r, E), env_params),
                    lambda _: (jax.tree_util.tree_map(lambda x: x[src], pool_obs),
                               jax.tree_util.tree_map(lambda x: x[src], pool_st)), None)
                ptr = jnp.where(over, ptr, ptr + jnp.sum(done.astype(jnp.int32)))
            else:
                r_obs, r_st = batch_reset(jax.random.split(k_r, E), env_params)
            sel = lambda r, n: jnp.where(done.reshape((-1,) + (1,) * (n.ndim - 1)), r, n)
            st_n = jax.tree_util.tree_map(sel, r_st, s2)
            obs_n = jax.tree_util.tree_map(sel, r_obs, o2)
            obs_store = {**obs, "spatial": obs["spatial"].astype(obs_dt),
                         "priv_spatial": obs["priv_spatial"].astype(obs_dt)}
            tr = dict(obs=obs_store, act=a_l, rew=rew, done=done, done_prev=l_done, val=val, logp=logp,
                      is_lrn=is_lrn, lrn_carry=lrn_c, ep_win=win)
            return (st_n, obs_n, c0, c1, done, ptr, key), tr

        (st, obs, c0, c1, done, _, _), traj = jax.lax.scan(
            step, (runner["st"], runner["obs"], runner["c0"], runner["c1"], start_done, jnp.int32(0), rng),
            None, length=num_steps)
        lrn_obs = jax.vmap(env.get_obs_for_team, in_axes=(0, None, 0))(st, env_params, learner_teams)
        lrn_c = jnp.where((learner_teams == 0)[:, None], c0, c1)
        _, last_val, _ = apply_fn(params, lrn_obs, lrn_c, done)
        traj["last_val"] = last_val
        return dict(st=st, obs=obs, c0=c0, c1=c1, done=done), traj

    return init, collect


def turn_gae(rew, done, val, is_lrn, last_val, gamma, lam):
    """Alternating-turn GAE: opponent-turn rewards are credited to the learner's preceding decision."""
    def body(carry, xs):
        nv, ng = carry
        r, d, v, il = xs
        nd = 1.0 - d.astype(jnp.float32)
        nv, ng = nv * nd, ng * nd
        g = r + nv - v + gamma * lam * ng
        return (jnp.where(il, gamma * v, r + nv), jnp.where(il, g, ng)), g
    _, adv = jax.lax.scan(body, (gamma * last_val, jnp.zeros_like(last_val)), (rew, done, val, is_lrn), reverse=True)
    return adv, adv + val


def pack_learner_indices(b: Dict[str, Any], pack_len: int = 8, pack_frac: float = 0.8, row_multiple: int = 1):
    """Compute packed learner-tick gather indices & masks WITHOUT materializing a second full obs buffer.

    At B=8192, T=8, avoiding a full packed copy of obs saves ~4 GB VRAM: callers gather only one minibatch
    at a time inside the minibatch scan via `gather_packed_mb(b, meta, row_ids, keep_keys=...)`.
    Returns dict: idx_rows (rows, L) int32 flat env-major indices, valid/load/od/dp (L, rows) bool,
    drop (scalar float32), T, E, rows, pack_len.
    """
    T, E = b["is_lrn"].shape
    L = pack_len
    rows = max(1, -(-int(pack_frac * T * E) // L))
    rows = -(-rows // row_multiple) * row_multiple
    K, tot = rows * L, T * E
    em = lambda x: jnp.swapaxes(x, 0, 1).reshape((tot,) + x.shape[2:])
    il = em(b["is_lrn"])
    idx = jnp.nonzero(il, size=K, fill_value=tot)[0]
    idx_c = jnp.minimum(idx, tot - 1)
    n_l = jnp.sum(il.astype(jnp.int32))
    env_of = idx_c // T
    cumd = em(jnp.cumsum(b["done_prev"].astype(jnp.int32), axis=0))[idx_c]
    same = jnp.concatenate([jnp.array([False]), env_of[1:] == env_of[:-1]])
    prev_cumd = jnp.concatenate([jnp.zeros((1,), cumd.dtype), cumd[:-1]])
    load = ((jnp.arange(K) % L) == 0) | ~same
    od = em(b["done_prev"])[idx_c]
    to_seq = lambda x: jnp.swapaxes(x.reshape((rows, L) + x.shape[1:]), 0, 1)
    return dict(
        idx_rows=idx_c.reshape((rows, L)),
        valid=to_seq(idx < tot),
        load=to_seq(load),
        od=to_seq(od),
        dp=to_seq(jnp.where(load, od, (cumd - prev_cumd) > 0)),
        drop=jnp.maximum(n_l - K, 0).astype(jnp.float32) / jnp.maximum(n_l, 1).astype(jnp.float32),
        T=T,
        E=E,
        rows=rows,
        pack_len=L,
    )


def gather_packed_mb(
    b: Dict[str, Any],
    meta: Dict[str, Any],
    row_ids: jnp.ndarray,
    keep_keys: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Gather a single minibatch of packed learner rows `(L, len(row_ids), ...)` directly from rollout `b`.

    Produces bit-identical tensors to `pack_learner_ticks(b, ...)` followed by slicing `[:, row_ids]`,
    while keeping only 1/num_minibatches of the packed observations live in VRAM.
    """
    T, E = meta["T"], meta["E"]
    tot = T * E
    idx_mb = meta["idx_rows"][row_ids]            # (M, L)
    # Transpose (M, L) -> (L, M) so gather directly emits (L, M, ...) without an extra copy
    idx_lm = jnp.swapaxes(idx_mb, 0, 1)           # (L, M)
    e_idx = idx_lm // T
    t_idx = idx_lm % T

    def _gather(x):
        return x[t_idx, e_idx]

    key_set = set(keep_keys) if keep_keys is not None else None
    out: Dict[str, Any] = {}
    for k, v in b.items():
        if k == "last_val":
            continue
        if key_set is not None and k not in key_set:
            continue
        if isinstance(v, dict) or (hasattr(v, "ndim") and v.ndim >= 2 and v.shape[:2] == (T, E)):
            out[k] = jax.tree_util.tree_map(_gather, v)
    out.update(
        valid=meta["valid"][:, row_ids],
        load=meta["load"][:, row_ids],
        od=meta["od"][:, row_ids],
        dp=meta["dp"][:, row_ids],
        drop=meta["drop"],
    )
    return out


def pack_learner_ticks(
    b: Dict[str, Any],
    pack_len: int = 8,
    pack_frac: float = 0.8,
    row_multiple: int = 1,
    keep_keys: Optional[Sequence[str]] = None,
):
    """Drop opponent ticks and pack every env's learner ticks (env-major, time order) into rows of pack_len.
    Returns dict with every (T, E, ...) field of b (filtered by `keep_keys` if set) as (pack_len, rows, ...) plus:
    valid (padding mask), load (tick (re)loads the stored carry: row start / new env), dp (reset flag for a
    carried-over carry: any done since the env's previous learner tick), od (the tick's own done flag), drop
    (fraction of learner ticks past capacity)."""
    meta = pack_learner_indices(b, pack_len=pack_len, pack_frac=pack_frac, row_multiple=row_multiple)
    all_rows = jnp.arange(meta["rows"], dtype=jnp.int32)
    return gather_packed_mb(b, meta, all_rows, keep_keys=keep_keys)


def seq_apply(apply_fn, params, seq, recurrent: bool, unroll: int = 1):
    """Forward over packed (S, N) sequences. recurrent=True: lax.scan with BPTT inside rows, carry (re)loaded from
    the stored rollout carry where load is set. recurrent=False: one batched forward with each tick's stored carry
    (exact rollout logits before the first gradient step, no BPTT). Returns (logits (S,N,A), values (S,N))."""
    S, N = seq["valid"].shape
    if not recurrent:
        flat = lambda x: x.reshape((S * N,) + x.shape[2:])
        lg, v, _ = apply_fn(params, jax.tree_util.tree_map(flat, seq["obs"]), flat(seq["lrn_carry"]), flat(seq["od"]))
        return lg.reshape(S, N, -1), v.reshape(S, N)

    def body(c, xs):
        o, d, il, ld, sc = xs
        c = jnp.where(ld[:, None], sc, c)
        c = jnp.where(d[:, None], 0.0, c)
        lg, v, nc = apply_fn(params, o, c, d)
        return jnp.where(il[:, None], nc, c), (lg, v)
    _, (lg, v) = jax.lax.scan(body, seq["lrn_carry"][0],
                              (seq["obs"], seq["dp"], seq["valid"], seq["load"], seq["lrn_carry"]), unroll=unroll)
    return lg, v
