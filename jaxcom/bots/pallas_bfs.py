"""Fused Pallas (Triton backend) GPU kernel for ai_module._bfs_distance_field (pure performance, bit-exact).

Runs all 8-connected Bellman-Ford relaxation sweeps (e.g. 14 on <=16x16, 32 on 40x40) in ONE single
Triton kernel launch, ping-ponging through the output buffer with ``plt.debug_barrier()`` between each
sweep's store and the next sweep's neighbor loads (same proven pattern as pallas_kernels.blaster_bfs_pallas).

Reproduces ai_module._bfs_distance_field bit-for-bit:
  - Identical 1x1 / 2x2 passable mask, closed-door +0.5 penalty, diag_clip corner blocking, and
    edge_walls.move_block_masks directional blocking (packed into one 10-bit int32 flags word per tile).
  - Identical initialization (inf=64.0, near_goal=0.5 for large_2x2, goal=0.0) and identical float32
    minimum/addition order (+1.0 orth, +1.4 diag, +door_extra).
  - Disabled automatically on CPU/TPU (unless JAXCOM_PALLAS_INTERPRET=1 for CPU interpret testing) or
    when JAXCOM_PALLAS=0 or JAXCOM_PALLAS_BFS=0.
"""

from __future__ import annotations

import os

import jax
import jax.numpy as jnp

# Packed per-tile 10-bit flags layout (int32):
#   bit 0: passable
#   bit 1: is_door (terrain == TILE_DOOR_CLOSED -> +0.5 extra step cost)
#   bit 2: allow_n  (y-1, x  )   dir 0
#   bit 3: allow_ne (y-1, x+1)   dir 1
#   bit 4: allow_e  (y,   x+1)   dir 2
#   bit 5: allow_se (y+1, x+1)   dir 3
#   bit 6: allow_s  (y+1, x  )   dir 4
#   bit 7: allow_sw (y+1, x-1)   dir 5
#   bit 8: allow_w  (y,   x-1)   dir 6
#   bit 9: allow_nw (y-1, x-1)   dir 7


def pallas_bfs_enabled() -> bool:
    """Static (trace-time) switch: enabled on GPU unless JAXCOM_PALLAS=0 or JAXCOM_PALLAS_BFS=0,
    or on CPU when JAXCOM_PALLAS_INTERPRET=1 for interpret-mode verification."""
    if os.environ.get("JAXCOM_PALLAS", "1") == "0":
        return False
    if os.environ.get("JAXCOM_PALLAS_BFS", "1") == "0":
        return False
    if os.environ.get("JAXCOM_PALLAS_INTERPRET", "0") == "1":
        return True
    try:
        return jax.default_backend() == "gpu"
    except Exception:  # pragma: no cover
        return False


def _pad_pow2(n: int) -> int:
    p = 1
    while p < n:
        p *= 2
    return p


def pack_bfs_flags(
    passable: jnp.ndarray,
    is_door: jnp.ndarray,
    blk_n: jnp.ndarray | None = None,
    blk_ne: jnp.ndarray | None = None,
    blk_e: jnp.ndarray | None = None,
    blk_se: jnp.ndarray | None = None,
    blk_s: jnp.ndarray | None = None,
    blk_sw: jnp.ndarray | None = None,
    blk_w: jnp.ndarray | None = None,
    blk_nw: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Pack (H, W) passable, door, and 8 directional-allow bits into one (H, W) int32 array."""
    flags = passable.astype(jnp.int32) | (is_door.astype(jnp.int32) << jnp.int32(1))
    all_blk = (blk_n, blk_ne, blk_e, blk_se, blk_s, blk_sw, blk_w, blk_nw)
    ones_bit = 0
    for d, b in enumerate(all_blk):
        bit_py = 1 << (2 + d)
        if b is None:
            ones_bit |= bit_py
        else:
            flags = flags | jnp.where(b, jnp.int32(0), jnp.int32(bit_py))
    if ones_bit:
        flags = flags | jnp.int32(ones_bit)
    return flags


def _ai_bfs_kernel_factory(h: int, w: int, npad: int, iters: int, interpret: bool):
    if not interpret:
        from jax.experimental.pallas import triton as plt

    n = h * w

    def kernel(flags_ref, goal_ref, is_l_ref, o_ref):
        inf = jnp.float32(64.0)
        idx = jax.lax.broadcasted_iota(jnp.int32, (npad,), 0)
        y = idx // w
        x = idx - y * w
        inb = idx < n
        fl = flags_ref[...]
        passable = inb & ((fl & jnp.int32(1)) != 0)
        door_extra = jnp.where((fl & jnp.int32(2)) != 0, jnp.float32(0.5), jnp.float32(0.0))

        ok_n = inb & (y > 0) & ((fl & jnp.int32(4)) != 0)
        ok_ne = inb & (y > 0) & (x < w - 1) & ((fl & jnp.int32(8)) != 0)
        ok_e = inb & (x < w - 1) & ((fl & jnp.int32(16)) != 0)
        ok_se = inb & (y < h - 1) & (x < w - 1) & ((fl & jnp.int32(32)) != 0)
        ok_s = inb & (y < h - 1) & ((fl & jnp.int32(64)) != 0)
        ok_sw = inb & (y < h - 1) & (x > 0) & ((fl & jnp.int32(128)) != 0)
        ok_w = inb & (x > 0) & ((fl & jnp.int32(256)) != 0)
        ok_nw = inb & (y > 0) & (x > 0) & ((fl & jnp.int32(512)) != 0)

        gy = jnp.clip(goal_ref[0], jnp.int32(0), jnp.int32(h - 1))
        gx = jnp.clip(goal_ref[1], jnp.int32(0), jnp.int32(w - 1))
        is_l = is_l_ref[0] != jnp.int32(0)
        near_goal = is_l & (jnp.abs(y - gy) <= jnp.int32(1)) & (jnp.abs(x - gx) <= jnp.int32(1)) & passable
        d = jnp.where(near_goal, jnp.float32(0.5), inf)
        d = jnp.where(inb & (y == gy) & (x == gx), jnp.float32(0.0), d)

        def nb(ok, off):
            j = jnp.clip(idx + off, jnp.int32(0), jnp.int32(npad - 1))
            return jnp.where(ok, o_ref[j], inf)

        for _ in range(iters):
            o_ref[...] = d
            if not interpret:
                plt.debug_barrier()
            e_n = nb(ok_n, -w)
            e_s = nb(ok_s, w)
            e_w = nb(ok_w, -1)
            e_e = nb(ok_e, 1)
            orth = jnp.minimum(jnp.minimum(e_n, e_s), jnp.minimum(e_w, e_e)) + jnp.float32(1.0)
            d_nw = nb(ok_nw, -w - 1)
            d_ne = nb(ok_ne, -w + 1)
            d_sw = nb(ok_sw, w - 1)
            d_se = nb(ok_se, w + 1)
            diag = jnp.minimum(jnp.minimum(d_nw, d_ne), jnp.minimum(d_sw, d_se)) + jnp.float32(1.4)
            if not interpret:
                plt.debug_barrier()
            cand = jnp.minimum(d, jnp.minimum(orth, diag) + door_extra)
            d = jnp.where(passable, cand, inf)
        o_ref[...] = d

    return kernel


def ai_bfs_from_flags_pallas(
    flags_2d: jnp.ndarray,
    goal_pos: jnp.ndarray,
    is_large: jnp.ndarray,
    iters: int,
) -> jnp.ndarray:
    """Run all ``iters`` Bellman-Ford sweeps of ai_module._bfs_distance_field in one Pallas/Triton kernel."""
    from jax.experimental import pallas as pl

    h, w = flags_2d.shape
    n = h * w
    npad = _pad_pow2(n)
    interpret = os.environ.get("JAXCOM_PALLAS_INTERPRET", "0") == "1"
    fl_pad = jnp.pad(flags_2d.reshape(-1).astype(jnp.int32), (0, npad - n))
    goal_i = jnp.asarray(goal_pos, dtype=jnp.int32).reshape(2)
    is_l_i = jnp.asarray(is_large, dtype=jnp.int32).reshape(1)
    kwargs = {"interpret": True} if interpret else {}
    if not interpret:
        from jax.experimental.pallas import triton as plt
        kwargs["compiler_params"] = plt.CompilerParams(num_warps=4, num_stages=1)
    out = pl.pallas_call(
        _ai_bfs_kernel_factory(h, w, npad, int(iters), interpret),
        out_shape=jax.ShapeDtypeStruct((npad,), jnp.float32),
        **kwargs,
    )(fl_pad, goal_i, is_l_i)
    return out[:n].reshape(h, w)
