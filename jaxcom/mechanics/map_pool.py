"""Opt-in Fixed Map Pool (default 512 pre-generated maps) for O(1) batched RL auto-reset & low VRAM.

Strictly opt-in (OFF by default so `exact_v1` procedural resets remain 100% untouched).
Uses `get_core_train_map_keys` from `core_mapgen.py` so pool maps are guaranteed disjoint from
held-out test seeds (`CORE_TEST_MAP_SEEDS`: 900000..900255) and H2H seeds (700000..700199).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import jax
import jax.numpy as jnp
from flax import struct

from jaxcom.state import EnvParams, EnvState, TILE_OPEN, TILE_FULL_WALL, TILE_DOOR_CLOSED
from jaxcom.mechanics.core_mapgen import get_core_train_map_keys

_DIR_DY = (-1, -1, 0, 1, 1, 1, 0, -1)
_DIR_DX = (0, 1, 1, 1, 0, -1, -1, -1)


@struct.dataclass
class StaticMapTables:
    """Opt-in precomputed per-map static tables for `FixedMapPool` (wired into Brutal-Fast).

    - `los_bits` / `los_bits_closed` alias `pool.states.core_los_bits[_closed]` (0 extra VRAM!).
    - `in_ok_bits` / `in_wc_bits` / `is_w_door` / `is_n_door` / `tile_adj_door` eliminate all
      per-replan terrain-flag decoding (~1.6 MiB for M=256).
    - `dist_walk_half` (`uint8 (M, W_max+1, W_max+1)`, `cost // 2`, `255` = unreachable) +
      `tile_to_walk` (`int16 (M, H*W)`) compress APSP over walkable tiles only (~340 MiB for M=256,
      nearly 2x smaller than full 1600x1600 so B=2048 fits inside MEM_FRACTION=0.22) and turn
      `8x enemy_reach`, `tu_to_tgt`, `_select_next_unit`, `_pick_unit_to_walk_to`, `_friend_rem`,
      and `_update_tracking._reguess_one` into O(1) gathers!
    """

    los_bits: Optional[jnp.ndarray]          # uint32 (M, H*W, nw)
    los_bits_closed: Optional[jnp.ndarray]   # uint32 (M, H*W, nw) or None
    in_ok_bits: jnp.ndarray                  # uint8  (M, H, W)
    in_wc_bits: jnp.ndarray                  # uint8  (M, H, W)
    is_w_door: jnp.ndarray                   # bool   (M, H, W)
    is_n_door: jnp.ndarray                   # bool   (M, H, W)
    tile_adj_door: jnp.ndarray               # bool   (M, H*W)
    dist_walk_half: Optional[jnp.ndarray]    # uint8  (M, W_max+1, W_max+1) or None
    tile_to_walk: Optional[jnp.ndarray]      # int16  (M, H*W) or None


def static_dist_row(static_tables: StaticMapTables, map_id: jnp.ndarray, src_flat: jnp.ndarray) -> jnp.ndarray:
    """Return `(..., H*W) uint8` static TU distance // 2 (255 = unreachable) from `src_flat`."""
    t2w = static_tables.tile_to_walk[map_id]  # (H*W,) int16
    w_src = t2w[src_flat]                     # (...) int16
    d_w = static_tables.dist_walk_half[map_id, w_src]  # (..., W_max+1) uint8
    return jnp.take(d_w, t2w.astype(jnp.int32), axis=-1)


def static_dist_pair(static_tables: StaticMapTables, map_id: jnp.ndarray, src_flat: jnp.ndarray, dst_flat: jnp.ndarray) -> jnp.ndarray:
    """Return `uint8` static TU distance // 2 (255 = unreachable) between `src_flat` and `dst_flat`."""
    t2w = static_tables.tile_to_walk[map_id]
    return static_tables.dist_walk_half[map_id, t2w[src_flat], t2w[dst_flat]]


@struct.dataclass
class FixedMapPool:
    """Pre-generated bank of `size` reset states (and optional reset obs & static tables) resident on device."""

    states: EnvState
    obs: Optional[Dict[str, jnp.ndarray]]
    size: int = struct.field(pytree_node=False)
    base_seed: int = struct.field(pytree_node=False, default=0)
    static_tables: Optional[StaticMapTables] = None


def _compute_static_walk_tables_one(terrain: jnp.ndarray, wadj: jnp.ndarray):
    """Precompute static `(in_ok_bits, in_wc_bits, is_w_door, is_n_door, tile_adj_door)` for one map."""
    h, w = terrain.shape
    door = terrain == jnp.uint8(TILE_DOOR_CLOSED)
    wl_d = (terrain == jnp.uint8(TILE_FULL_WALL)) | door
    wl_dp = jnp.pad(wl_d, 1, constant_values=True)
    is_w_door = door & wl_dp[0:h, 1 : w + 1] & wl_dp[2 : h + 2, 1 : w + 1]
    is_n_door = door & (~is_w_door)
    w_dp = jnp.pad(is_w_door, 1, constant_values=False)
    n_dp = jnp.pad(is_n_door, 1, constant_values=False)
    is_open = (terrain == jnp.uint8(TILE_OPEN)) | door

    door_p = jnp.pad(door, 1, constant_values=False)
    open_p = jnp.pad(is_open, 1, constant_values=False)
    wadj_i = wadj.astype(jnp.int32)
    for d in range(8):
        sdy, sdx = _DIR_DY[d], _DIR_DX[d]
        add = is_open & open_p[1 + sdy : 1 + sdy + h, 1 + sdx : 1 + sdx + w] & (door | door_p[1 + sdy : 1 + sdy + h, 1 + sdx : 1 + sdx + w])
        if sdy != 0 and sdx != 0:
            add = add & (~wl_dp[1 + sdy : 1 + sdy + h, 1 : 1 + w]) & (~wl_dp[1 : 1 + h, 1 + sdx : 1 + sdx + w])
        wadj_i = wadj_i | (add.astype(jnp.int32) << jnp.int32(d))

    wp = jnp.pad(wadj_i, 1, constant_values=jnp.int32(0))
    in_ok_bits = jnp.zeros((h, w), dtype=jnp.uint8)
    in_wc_bits = jnp.zeros((h, w), dtype=jnp.uint8)
    for d in range(8):
        sdy, sdx = _DIR_DY[d], _DIR_DX[d]
        src_w = wp[1 - sdy : 1 - sdy + h, 1 - sdx : 1 - sdx + w]
        ok = (((src_w >> jnp.int32(d)) & jnp.int32(1)) != 0) & is_open
        in_ok_bits = in_ok_bits | (ok.astype(jnp.uint8) << jnp.uint8(d))
        wh = jnp.zeros((h, w), dtype=jnp.bool_)
        if d in (0, 1, 7):
            wh = wh | n_dp[1 - sdy : 1 - sdy + h, 1 - sdx : 1 - sdx + w]
        if d in (2, 1, 3):
            wh = wh | is_w_door
        if d in (4, 3, 5):
            wh = wh | is_n_door
        if d in (6, 5, 7):
            wh = wh | w_dp[1 - sdy : 1 - sdy + h, 1 - sdx : 1 - sdx + w]
        in_wc_bits = in_wc_bits | (wh.astype(jnp.uint8) << jnp.uint8(d))

    n_pad = jnp.pad(is_n_door, ((0, 1), (0, 0)), constant_values=False)
    w_pad = jnp.pad(is_w_door, ((0, 0), (0, 1)), constant_values=False)
    tile_adj_door = (door | n_pad[1 : h + 1, :] | w_pad[:, 1 : w + 1]).reshape(-1)
    return in_ok_bits, in_wc_bits, is_w_door, is_n_door, tile_adj_door


def build_static_map_tables(
    states: EnvState,
    env,
    params: EnvParams,
    *,
    include_dist: bool = True,
    src_batch: int = 256,
) -> StaticMapTables:
    """Precompute `StaticMapTables` ONCE for a `FixedMapPool`'s `states` (`M` maps)."""
    m_size = int(states.terrain.shape[0])
    h, w = int(states.terrain.shape[1]), int(states.terrain.shape[2])
    n_tiles = h * w

    walk_fn = jax.jit(jax.vmap(_compute_static_walk_tables_one))
    in_ok_all, in_wc_all, is_wd_all, is_nd_all, tad_all = walk_fn(states.terrain, states.core_walk_adj)

    dist_walk_all = None
    t2w_all = None
    if include_dist:
        import numpy as np
        from jaxcom.bots.pallas_brutal_full import pallas_brutal_full_enabled, pallas_tu_reach_cost_only

        use_pallas = pallas_brutal_full_enabled()
        orth_c = jnp.full((h, w), jnp.int16(4), dtype=jnp.int16)
        diag_c = jnp.full((h, w), jnp.int16(6), dtype=jnp.int16)

        # Build compact walkable-tile index maps on host (fast O(M * H*W) numpy)
        ter_np = np.asarray(states.terrain)
        open_np = ((ter_np == TILE_OPEN) | (ter_np == TILE_DOOR_CLOSED)).reshape(m_size, n_tiles)
        w_counts = open_np.sum(axis=1)
        w_max = int(w_counts.max())
        w_sent = w_max  # sentinel index for non-walkable tiles (row & col = 255)
        t2w_np = np.full((m_size, n_tiles), w_sent, dtype=np.int16)
        w2t_np = np.zeros((m_size, w_max), dtype=np.int32)
        wact_np = np.zeros((m_size, w_max), dtype=np.bool_)
        for i in range(m_size):
            idxs = np.flatnonzero(open_np[i])
            k_i = len(idxs)
            t2w_np[i, idxs] = np.arange(k_i, dtype=np.int16)
            w2t_np[i, :k_i] = idxs
            wact_np[i, :k_i] = True
        t2w_all = jnp.asarray(t2w_np, dtype=jnp.int16)
        w2t_all = jnp.asarray(w2t_np, dtype=jnp.int32)
        wact_all = jnp.asarray(wact_np, dtype=jnp.bool_)

        sb = min(w_max, max(32, int(src_batch)))
        n_chunks = (w_max + sb - 1) // sb
        pad_src = n_chunks * sb - w_max

        def _apsp_one_map_walk(in_ok_m, in_wc_m, w2t_m, wact_m):
            if pad_src > 0:
                s_pad = jnp.pad(w2t_m, (0, pad_src), constant_values=jnp.int32(0))
                a_pad = jnp.pad(wact_m, (0, pad_src), constant_values=jnp.bool_(False))
            else:
                s_pad = w2t_m
                a_pad = wact_m
            src_chunks = s_pad.reshape(n_chunks, sb)
            act_chunks = a_pad.reshape(n_chunks, sb)

            def _run_src(s_flat, s_on):
                sy = s_flat // jnp.int32(w)
                sx = s_flat - sy * jnp.int32(w)
                c0 = jnp.full((h, w), jnp.int16(20000), dtype=jnp.int16).at[sy, sx].set(jnp.int16(0))
                if use_pallas:
                    cf = pallas_tu_reach_cost_only(
                        c0, in_ok_m, in_wc_m, orth_c, diag_c, None,
                        h=h, w=w, max_iters=min(128, n_tiles), max_tu_strict=False, active=s_on,
                    )
                else:
                    in_ok_d = [(((in_ok_m >> jnp.uint8(d)) & jnp.uint8(1)) != jnp.uint8(0)) for d in range(8)]
                    st_d = [
                        jnp.int16(6 if (d & 1) else 4)
                        + jnp.where(((in_wc_m >> jnp.uint8(d)) & jnp.uint8(1)) != jnp.uint8(0), jnp.int16(4), jnp.int16(0))
                        for d in range(8)
                    ]

                    def _wc(carry):
                        i, _, chg = carry
                        return s_on & chg & (i < jnp.int32(min(128, n_tiles)))

                    def _wb(carry):
                        i, cur, _ = carry
                        cp = jnp.pad(cur, 1, constant_values=jnp.int16(20000))
                        nc = cur
                        for d in range(8):
                            sdy, sdx = _DIR_DY[d], _DIR_DX[d]
                            sc = cp[1 - sdy : 1 - sdy + h, 1 - sdx : 1 - sdx + w]
                            cand = jnp.where(in_ok_d[d] & (sc < jnp.int16(20000)), sc + st_d[d], jnp.int16(20000))
                            nc = jnp.minimum(nc, cand)
                        return i + jnp.int32(1), nc, jnp.any(nc != cur)

                    _, cf, _ = jax.lax.while_loop(_wc, _wb, (jnp.int32(0), c0, jnp.bool_(True)))
                cf_w = cf.reshape(-1)[w2t_m]  # (w_max,) int16
                row_w = jnp.where(s_on & wact_m & (cf_w < jnp.int16(510)), (cf_w >> jnp.int16(1)).astype(jnp.uint8), jnp.uint8(255))
                return jnp.pad(row_w, (0, 1), constant_values=jnp.uint8(255))  # (w_max + 1,)

            v_run = jax.vmap(_run_src, in_axes=(0, 0))

            def _scan_ch(_, xs):
                return None, v_run(xs[0], xs[1])

            _, rows = jax.lax.scan(_scan_ch, None, (src_chunks, act_chunks))
            rows_trim = rows.reshape(n_chunks * sb, w_max + 1)[:w_max]
            sent_row = jnp.full((1, w_max + 1), jnp.uint8(255), dtype=jnp.uint8)
            return jnp.concatenate([rows_trim, sent_row], axis=0)

        apsp_jit = jax.jit(_apsp_one_map_walk)
        dist_list = [apsp_jit(in_ok_all[i], in_wc_all[i], w2t_all[i], wact_all[i]) for i in range(m_size)]
        dist_walk_all = jnp.stack(dist_list, axis=0)

    return StaticMapTables(
        los_bits=states.core_los_bits,
        los_bits_closed=getattr(states, "core_los_bits_closed", None),
        in_ok_bits=in_ok_all,
        in_wc_bits=in_wc_all,
        is_w_door=is_wd_all,
        is_n_door=is_nd_all,
        tile_adj_door=tad_all,
        dist_walk_half=dist_walk_all,
        tile_to_walk=t2w_all,
    )


def build_fixed_map_pool(
    env,
    params: EnvParams,
    pool_size: int = 512,
    base_seed: int = 0,
    chunk_size: int = 64,
    include_obs: bool = True,
    include_static_tables: bool = False,
    include_static_dist: bool = True,
) -> FixedMapPool:
    """Pre-generate `pool_size` reset states (default 512 `core_v4_full_fair` maps) in low-VRAM chunks."""
    n = int(pool_size)
    if n <= 0:
        raise ValueError(f"pool_size must be positive, got {n}")
    keys = get_core_train_map_keys(n, base_seed=int(base_seed))
    cs = max(1, min(n, int(chunk_size)))

    if include_obs:
        reset_chunk = jax.jit(jax.vmap(env.reset, in_axes=(0, None)))
    else:
        reset_chunk = jax.jit(jax.vmap(lambda k, p: env.reset(k, p)[1], in_axes=(0, None)))

    obs_chunks = []
    st_chunks = []
    for start in range(0, n, cs):
        end = min(n, start + cs)
        k_sub = keys[start:end]
        if include_obs:
            o_sub, s_sub = reset_chunk(k_sub, params)
            obs_chunks.append(o_sub)
            st_chunks.append(s_sub)
        else:
            s_sub = reset_chunk(k_sub, params)
            st_chunks.append(s_sub)

    states_all = jax.tree_util.tree_map(lambda *xs: jnp.concatenate(xs, axis=0), *st_chunks)
    obs_all = (
        jax.tree_util.tree_map(lambda *xs: jnp.concatenate(xs, axis=0), *obs_chunks)
        if include_obs
        else None
    )
    st_tables = (
        build_static_map_tables(states_all, env, params, include_dist=include_static_dist)
        if include_static_tables
        else None
    )
    return FixedMapPool(
        states=states_all,
        obs=obs_all,
        size=n,
        base_seed=int(base_seed),
        static_tables=st_tables,
    )


def reset_batch_from_pool(
    pool: FixedMapPool,
    key: jnp.ndarray,
    batch_size: int,
    *,
    return_map_ids: bool = False,
):
    """O(1) gather of `batch_size` reset states (and obs if present) from `pool`."""
    idx = jax.random.randint(key, (int(batch_size),), 0, int(pool.size), dtype=jnp.int32)
    states = jax.tree_util.tree_map(lambda x: x[idx], pool.states)
    obs = jax.tree_util.tree_map(lambda x: x[idx], pool.obs) if pool.obs is not None else None
    if return_map_ids:
        return obs, states, idx
    return obs, states


def auto_reset_from_pool(
    pool: FixedMapPool,
    key: jnp.ndarray,
    next_states: EnvState,
    next_obs: Optional[Dict[str, jnp.ndarray]],
    done: jnp.ndarray,
    *,
    chunk_size: int = 64,
    map_ids: Optional[jnp.ndarray] = None,
):
    """O(1) sparse auto-reset from `pool` updating ONLY `done` lanes without allocating a full-B copy.

    At B=4096, avoids allocating a ~2.9 GB temporary reset-state batch by gathering only `chunk_size`
    (default 64, ~45 MB) entries per chunk and scattering into `done` slots with `mode="drop"`.
    When `~jnp.any(done)`, exits immediately with 0 memory traffic.
    """
    done_b = jnp.asarray(done, dtype=jnp.bool_)
    b = int(done_b.shape[0])
    k_c = min(b, max(1, int(chunk_size)))
    n_chunks = -(-b // k_c)
    iota = jnp.arange(k_c, dtype=jnp.int32)
    sent = jnp.int32(b)
    has_obs = (next_obs is not None) and (pool.obs is not None)
    has_mids = map_ids is not None
    mids0 = map_ids if has_mids else jnp.zeros((b,), dtype=jnp.int32)

    def _do_reset(_):
        cnt = jnp.sum(done_b.astype(jnp.int32))
        idx_done = jnp.nonzero(done_b, size=n_chunks * k_c, fill_value=0)[0].astype(jnp.int32)
        pool_picks = jax.random.randint(key, (n_chunks * k_c,), 0, int(pool.size), dtype=jnp.int32)

        def _body(carry):
            j, st_c, ob_c, mi_c = carry
            base = j * jnp.int32(k_c)
            sl = jax.lax.dynamic_slice(idx_done, (base,), (k_c,))
            pk = jax.lax.dynamic_slice(pool_picks, (base,), (k_c,))
            valid = (base + iota) < cnt
            dst = jnp.where(valid, sl, sent)

            st_sub = jax.tree_util.tree_map(lambda x: x[pk], pool.states)
            st_c = jax.tree_util.tree_map(lambda o, r: o.at[dst].set(r, mode="drop"), st_c, st_sub)
            if has_obs:
                ob_sub = jax.tree_util.tree_map(lambda x: x[pk], pool.obs)
                ob_c = jax.tree_util.tree_map(lambda o, r: o.at[dst].set(r, mode="drop"), ob_c, ob_sub)
            if has_mids:
                mi_c = mi_c.at[dst].set(pk, mode="drop")
            return j + jnp.int32(1), st_c, ob_c, mi_c

        _, st_out, ob_out, mi_out = jax.lax.while_loop(
            lambda c: c[0] * jnp.int32(k_c) < cnt,
            _body,
            (jnp.int32(0), next_states, next_obs, mids0),
        )
        return ob_out, st_out, mi_out

    ob_f, st_f, mi_f = jax.lax.cond(
        jnp.any(done_b),
        _do_reset,
        lambda _: (next_obs, next_states, mids0),
        None,
    )
    if has_mids:
        return ob_f, st_f, mi_f
    return ob_f, st_f
