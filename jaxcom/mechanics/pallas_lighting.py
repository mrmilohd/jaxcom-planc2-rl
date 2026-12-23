"""Fused Pallas (Triton backend) GPU kernel for lighting.compute_effective_shade (R5.22).

Fuses ALL stages of OpenXcom dynamic lighting into ONE single Triton kernel launch with ZERO host gcond D2H syncs:
  - Layer 0: ambient world_shade + roof_shade penalty
  - Layer 1: Electro-Flares (light_map) + static street/UFO lamps JFA + fire JFA (both guarded on-device via @pl.when!)
  - Layer 2: Team-0 personal light + burning-unit radial light (merged exact min_d2 in registers, zero (N, H, W) buffer!)
  - OXCE burning-unit darkness cancel (1x1 and 2x2 large-unit footprints)

Bit-exact with lighting.compute_effective_shade across all flag combinations and map sizes <= 64x64.
Disable with ``JAXCOM_PALLAS_LIGHT=0`` or ``JAXCOM_PALLAS=0``; test on CPU with ``JAXCOM_PALLAS_INTERPRET=1``.
"""

from __future__ import annotations

import os
import jax
import jax.numpy as jnp

_ENV_PALLAS = os.environ.get("JAXCOM_PALLAS", "1") != "0"
_ENV_LIGHT = os.environ.get("JAXCOM_PALLAS_LIGHT", "1") != "0"
_INTERPRET = os.environ.get("JAXCOM_PALLAS_INTERPRET", "0") == "1"

_JFA_INF = 10000  # matches lighting._jfa_fire_light; (10000 << 16) | 10000 fits in signed int32
_LIGHT_POWER = 15  # PERSONAL_LIGHT_POWER == FIRE_LIGHT_POWER == 15


def pallas_lighting_enabled(h: int, w: int) -> bool:
    """Static trace-time switch: enabled on GPU (or CPU interpret) for maps <= 4096 tiles."""
    if not (_ENV_PALLAS and _ENV_LIGHT):
        return False
    if h * w > 4096:
        return False
    if _INTERPRET:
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


def _barrier():
    if not _INTERPRET:
        from jax.experimental.pallas import triton as plt
        plt.debug_barrier()


def _eff_shade_kernel_factory(
    h: int,
    w: int,
    npad: int,
    n_units: int,
    use_roof: bool,
    use_lamps: bool,
    use_fire: bool,
    use_unit_light: bool,
    use_oxce_burn: bool,
    large_burn: bool,
):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    n = h * w

    def _run_jfa_into_out(has_src, idx, ys, xs, in_b, o_ref):
        inf = jnp.int32(_JFA_INF)
        inf_half = jnp.int32(_JFA_INF // 2)
        cy = jnp.where(has_src, ys, inf)
        cx = jnp.where(has_src, xs, inf)
        for stride in (8, 4, 2, 1, 1):
            o_ref[...] = (cy << jnp.int32(16)) | cx
            _barrier()
            by, bx = cy, cx
            bd2 = (cy - ys) * (cy - ys) + (cx - xs) * (cx - xs)
            for dy in (-stride, 0, stride):
                for dx in (-stride, 0, stride):
                    if dy == 0 and dx == 0:
                        continue
                    ok = in_b & (ys + dy >= 0) & (ys + dy < h) & (xs + dx >= 0) & (xs + dx < w)
                    j = jnp.where(ok, idx + jnp.int32(dy * w + dx), jnp.int32(0))
                    code = o_ref[j]
                    ny = jnp.where(ok, code >> jnp.int32(16), inf)
                    nx = jnp.where(ok, code & jnp.int32(0xFFFF), inf)
                    d2 = (ny - ys) * (ny - ys) + (nx - xs) * (nx - xs)
                    better = d2 < bd2
                    by = jnp.where(better, ny, by)
                    bx = jnp.where(better, nx, bx)
                    bd2 = jnp.where(better, d2, bd2)
            _barrier()
            cy, cx = by, bx
        d2 = ((cy - ys) * (cy - ys) + (cx - xs) * (cx - xs)).astype(jnp.float32)
        # Exact for all integer d2 in 0..1,000,000 (sqrt(int) never hits exact .5 tie)
        dist = jnp.floor(jnp.sqrt(d2) + jnp.float32(0.5)).astype(jnp.int32)
        valid = cy < inf_half
        o_ref[...] = jnp.where(valid, jnp.maximum(jnp.int32(0), jnp.int32(_LIGHT_POWER) - dist), jnp.int32(0))

    def kernel(lmap_ref, roof_ref, lamp_ref, fire_ref, u_ref, ws_ref, o_ref):
        idx = jax.lax.broadcasted_iota(jnp.int32, (npad,), 0)
        in_b = idx < n
        safe_idx = jnp.where(in_b, idx, jnp.int32(0))
        ys = safe_idx // w
        xs = safe_idx - ys * w

        # Layer 0: Ambient + Roof shade
        ws = ws_ref[0]
        layer0 = jnp.full((npad,), jnp.int32(15), dtype=jnp.int32) - ws
        if use_roof:
            has_r = plt.load(roof_ref.at[safe_idx], mask=in_b, other=jnp.int8(0)) > jnp.int8(0)
            roof_pen = jnp.where((ws <= jnp.int32(4)) & has_r, jnp.int32(2), jnp.int32(0))
            layer0 = jnp.maximum(jnp.int32(0), layer0 - roof_pen)

        # Layer 1: Flares + Static Lamps JFA + Fire JFA (per-game on-device @pl.when -> ZERO host D2H sync!)
        layer1 = plt.load(lmap_ref.at[safe_idx], mask=in_b, other=jnp.int16(0)).astype(jnp.int32)
        if use_lamps:
            has_l = in_b & (plt.load(lamp_ref.at[safe_idx], mask=in_b, other=jnp.uint8(0)) > jnp.uint8(0))
            any_l = jnp.max(has_l.astype(jnp.int32)) > jnp.int32(0)

            @pl.when(any_l)
            def _do_lamp():
                _run_jfa_into_out(has_l, idx, ys, xs, in_b, o_ref)

            @pl.when(jnp.logical_not(any_l))
            def _no_lamp():
                o_ref[...] = jnp.zeros((npad,), dtype=jnp.int32)

            layer1 = jnp.maximum(layer1, o_ref[...])

        if use_fire:
            has_f = in_b & (plt.load(fire_ref.at[safe_idx], mask=in_b, other=jnp.uint8(0)) > jnp.uint8(0))
            any_f = jnp.max(has_f.astype(jnp.int32)) > jnp.int32(0)

            @pl.when(any_f)
            def _do_fire():
                _run_jfa_into_out(has_f, idx, ys, xs, in_b, o_ref)

            @pl.when(jnp.logical_not(any_f))
            def _no_fire():
                o_ref[...] = jnp.zeros((npad,), dtype=jnp.int32)

            layer1 = jnp.maximum(layer1, o_ref[...])

        # Layer 2 (merged personal + burning unit radial light) + OXCE burning-unit cancel in ONE register loop!
        min_d2 = jnp.full((npad,), jnp.int32(1000000), dtype=jnp.int32)
        has_burn = jnp.zeros((npad,), dtype=jnp.bool_)
        if use_unit_light or use_oxce_burn:
            for u in range(n_units):
                uy = u_ref[u * 3 + 0]
                ux = u_ref[u * 3 + 1]
                fl = u_ref[u * 3 + 2]
                dy = ys - uy
                dx = xs - ux
                if use_unit_light:
                    is_emit = (fl & jnp.int32(1)) != jnp.int32(0)
                    d2 = dy * dy + dx * dx
                    min_d2 = jnp.where(is_emit & (d2 < min_d2), d2, min_d2)
                if use_oxce_burn:
                    is_burn = (fl & jnp.int32(2)) != jnp.int32(0)
                    if large_burn:
                        is_lg = (fl & jnp.int32(4)) != jnp.int32(0)
                        h1 = (dy == jnp.int32(0)) & (dx == jnp.int32(0))
                        h2 = (dy >= jnp.int32(0)) & (dy <= jnp.int32(1)) & (dx >= jnp.int32(0)) & (dx <= jnp.int32(1))
                        has_burn = has_burn | (is_burn & jnp.where(is_lg, h2, h1))
                    else:
                        has_burn = has_burn | (is_burn & (dy == jnp.int32(0)) & (dx == jnp.int32(0)))

        if use_unit_light:
            u_dist = jnp.floor(jnp.sqrt(min_d2.astype(jnp.float32)) + jnp.float32(0.5)).astype(jnp.int32)
            layer2 = jnp.maximum(jnp.int32(0), jnp.int32(_LIGHT_POWER) - u_dist)
        else:
            layer2 = jnp.zeros((npad,), dtype=jnp.int32)

        total_light = jnp.maximum(layer0, jnp.maximum(layer1, layer2))
        eff_sh = jnp.clip(jnp.int32(15) - total_light, jnp.int32(0), jnp.int32(15))
        if use_oxce_burn:
            eff_sh = jnp.where(has_burn, jnp.int32(0), eff_sh)
        o_ref[...] = eff_sh

    return kernel


def eff_shade_pallas(
    light_map: jnp.ndarray,
    fire: jnp.ndarray,
    terrain_elev: jnp.ndarray,
    unit_pos: jnp.ndarray,
    unit_team: jnp.ndarray,
    unit_alive: jnp.ndarray,
    unit_fire_turns: jnp.ndarray,
    params,
    roof_mask: jnp.ndarray | None = None,
    unit_unconscious: jnp.ndarray | None = None,
    static_light_map: jnp.ndarray | None = None,
    unit_is_large: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Compute (H, W) int32 effective shade in [0, 15] in ONE fused Pallas/Triton kernel launch."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    h, w = light_map.shape
    n = h * w
    npad = _pad_pow2(n)
    n_units = unit_pos.shape[0]

    use_roof = bool(params.enable_roof_shade)
    use_lamps = bool(params.enable_static_lamps_and_oxce_hand_detonation) and (static_light_map is not None)
    use_fire = bool(params.enable_fire_light)
    use_personal = bool(params.enable_personal_light)
    use_unit_light = use_personal or use_fire
    use_oxce_burn = bool(params.enable_oxce_vision_and_flammability)
    large_burn = use_oxce_burn and bool(params.enable_large_unit_footprint) and (unit_is_large is not None)

    # Pack unit flags (O(N) bytes): bit0 = emits light (power=15), bit1 = burning alive (OXCE cancel), bit2 = large 2x2
    emit = jnp.zeros((n_units,), dtype=jnp.bool_)
    if use_personal:
        emit = emit | (unit_alive & (unit_team == 0))
    if use_fire:
        u_present = (unit_alive | unit_unconscious) if unit_unconscious is not None else unit_alive
        emit = emit | (u_present & (unit_fire_turns > 0))
    b_on_fire = (unit_alive & (unit_fire_turns > 0)) if use_oxce_burn else jnp.zeros((n_units,), dtype=jnp.bool_)
    u_lg = unit_is_large if large_burn else jnp.zeros((n_units,), dtype=jnp.bool_)
    u_flags = emit.astype(jnp.int32) | (b_on_fire.astype(jnp.int32) << 1) | (u_lg.astype(jnp.int32) << 2)
    u_desc = jnp.stack([unit_pos[:, 0].astype(jnp.int32), unit_pos[:, 1].astype(jnp.int32), u_flags], axis=-1).reshape(-1)

    if use_roof:
        roof_flat = (roof_mask.reshape(-1) if roof_mask is not None else (terrain_elev.reshape(-1) > 0)).astype(jnp.int8)
    else:
        roof_flat = jnp.zeros((1,), dtype=jnp.int8)
    lamp_flat = static_light_map.reshape(-1).astype(jnp.uint8) if use_lamps else jnp.zeros((1,), dtype=jnp.uint8)
    fire_flat = fire.reshape(-1).astype(jnp.uint8) if use_fire else jnp.zeros((1,), dtype=jnp.uint8)
    ws_arr = jnp.asarray(params.world_shade, dtype=jnp.int32).reshape(1)

    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    num_warps = 8 if npad >= 2048 else 4
    out = pl.pallas_call(
        _eff_shade_kernel_factory(
            h, w, npad, n_units, use_roof, use_lamps, use_fire, use_unit_light, use_oxce_burn, large_burn
        ),
        out_shape=jax.ShapeDtypeStruct((npad,), jnp.int32),
        in_specs=[any_spec] * 6,
        compiler_params=plt.CompilerParams(num_warps=num_warps, num_stages=1),
        interpret=_INTERPRET,
        name="jaxcom_eff_shade",
    )(
        light_map.reshape(-1).astype(jnp.int16),
        roof_flat,
        lamp_flat,
        fire_flat,
        u_desc,
        ws_arr,
    )
    return out[:n].reshape(h, w)
