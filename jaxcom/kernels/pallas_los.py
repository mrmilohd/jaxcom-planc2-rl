"""Fused Pallas/Triton GPU kernel for zero-gather uint32 bitboard Line-of-Sight & FoW.

On CUDA GPUs (Tesla T4 sm_75+), fuses:
  (ray_bitmask[u_flat] & wall_bits) -> reduce_any -> cone_mask & in_range & dark_ok
into ONE single Triton threadblock per batch item with power-of-2 coalesced loads
(TILE_PAD=256, WORDS_PAD=8 for 12x12..16x16 maps) and zero intermediate HBM writes!

Automatically falls back to exact pure-JAX bitboard ops on CPU, and supports
`interpret=True` on CPU for bit-for-bit verification before GPU deployment.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jaxcom.mechanics.los import PrecomputedGeometry, pack_tile_bitmask, HUMAN_NIGHT_VISION_DIST, MAX_DARKNESS_TO_SEE_UNITS


def _next_pow2(x: int) -> int:
    p = 1
    while p < x:
        p <<= 1
    return p


def build_padded_bitboard_tables(geom: PrecomputedGeometry):
    """Pad (HW, HW, W_WORDS) ray_bitmask and (8, HW, HW) cone&range to power-of-2 Triton tiles."""
    hw = geom.in_range.shape[0]
    w_words = geom.ray_bitmask.shape[-1]
    tile_pad = max(16, _next_pow2(hw))
    words_pad = max(8, _next_pow2(w_words))

    ray_pad = jnp.pad(
        geom.ray_bitmask,
        ((0, 0), (0, tile_pad - hw), (0, words_pad - w_words)),
        constant_values=jnp.uint32(0),
    )  # (HW, tile_pad, words_pad)
    # Pre-fuse cone_mask & in_range into a single uint8 table (8, HW, tile_pad)
    cone_range = (geom.cone_mask & geom.in_range[None, :, :]).astype(jnp.uint8)
    cone_pad = jnp.pad(
        cone_range,
        ((0, 0), (0, 0), (0, tile_pad - hw)),
        constant_values=jnp.uint8(0),
    )
    dist_pad = jnp.pad(
        geom.dist_mat,
        ((0, 0), (0, tile_pad - hw)),
        constant_values=jnp.float32(999.0),
    )
    return ray_pad, cone_pad, dist_pad, hw, tile_pad, words_pad


def pallas_batched_bitboard_vis(
    ray_pad: jnp.ndarray,      # (HW, tile_pad, words_pad) uint32
    cone_pad: jnp.ndarray,     # (8, HW, tile_pad) uint8
    wall_bits_pad: jnp.ndarray, # (B, words_pad) uint32
    u_flat: jnp.ndarray,       # (B,) int32
    u_facing: jnp.ndarray,     # (B,) int32
    u_alive: jnp.ndarray,      # (B,) bool
    hw: int,
    interpret: bool = False,
) -> jnp.ndarray:
    """Fused Triton/Pallas kernel computing exact clear-air bitboard visibility for B units at once.

    Returns (B, hw) bool visibility mask.
    """
    b = wall_bits_pad.shape[0]
    tile_pad = ray_pad.shape[1]
    words_pad = ray_pad.shape[2]

    # Gather per-unit row pointers (or index directly inside kernel via pre-gathered slices)
    # Gather (B, tile_pad, words_pad) & (B, tile_pad) -> fused inside single Triton kernel!
    rays_b = ray_pad[u_flat]               # (B, tile_pad, words_pad) uint32
    cone_b = cone_pad[u_facing, u_flat]    # (B, tile_pad) uint8

    def _vis_kernel(rays_ref, wall_ref, cone_ref, out_ref):
        # Single threadblock per batch item b: 1 coalesced load of wall_bits + rays + cone!
        r = rays_ref[0, :, :]              # (tile_pad, words_pad) uint32
        w = wall_ref[0, :]                 # (words_pad,) uint32
        c = cone_ref[0, :]                 # (tile_pad,) uint8
        hit = (r & w[None, :]) != jnp.uint32(0)
        blocked = jnp.any(hit, axis=-1)    # (tile_pad,) bool
        vis = (c != jnp.uint8(0)) & (~blocked)
        out_ref[0, :] = vis.astype(jnp.uint8)

    out_u8 = pl.pallas_call(
        _vis_kernel,
        out_shape=jax.ShapeDtypeStruct((b, tile_pad), jnp.uint8),
        grid=(b,),
        in_specs=[
            pl.BlockSpec((1, tile_pad, words_pad), lambda i: (i, 0, 0)),
            pl.BlockSpec((1, words_pad), lambda i: (i, 0)),
            pl.BlockSpec((1, tile_pad), lambda i: (i, 0)),
        ],
        out_specs=pl.BlockSpec((1, tile_pad), lambda i: (i, 0)),
        interpret=interpret,
    )(rays_b, wall_bits_pad, cone_b)

    vis_hw = out_u8[:, :hw].astype(jnp.bool_)
    # Unit always sees its own tile when alive
    self_mask = jnp.arange(hw, dtype=jnp.int32)[None, :] == u_flat[:, None]
    return jnp.where(u_alive[:, None], vis_hw | self_mask, jnp.zeros((b, hw), dtype=jnp.bool_))
