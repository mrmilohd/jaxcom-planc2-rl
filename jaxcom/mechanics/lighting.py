"""Exact OpenXcom Dynamic Lighting: Soldier Personal Light, Fire Light, Burning Units & Roof Shade.

Directly mirrors OpenXcom/src/Battlescape/TileEngine.cpp:72-188 & Tile.cpp:423-456:
- Layer 0 (Ambient / Sun Shading, TileEngine.cpp:88-111):
    power = 15 - world_shade; if world_shade <= 4 and tile has roof overhead -> power -= 2.
- Layer 1 (Terrain Lighting, TileEngine.cpp:116-158):
    Electro-Flares (light_map) & burning tiles (fire > 0 -> fireLightPower = 15, max(0, 15 - round(dist))).
- Layer 2 (Unit Lighting, TileEngine.cpp:163-188):
    Conscious/alive FACTION_PLAYER (Team 0) units emit personalLightPower = 15;
    burning units (unit_fire_turns > 0) emit fireLightPower = 15.
- Effective tile shade (Tile.cpp:423-456):
    eff_shade = clip(15 - max(layer0, layer1, layer2), 0, 15).
"""

from __future__ import annotations

import os
import jax
import jax.numpy as jnp
from jaxcom.state import EnvParams, EnvState
from jaxcom.mechanics.batching import batch_any, gcond

PERSONAL_LIGHT_POWER = 15  # TileEngine.cpp:166
FIRE_LIGHT_POWER = 15      # TileEngine.cpp:119, 167


_JFA_OFFSETS_9 = jnp.array(
    [[0, 0], [-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0], [1, 1]],
    dtype=jnp.int32,
)
_JFA_STRIDES_5 = jnp.array([8, 4, 2, 1, 1], dtype=jnp.int32)


def _jfa_fire_light(fire: jnp.ndarray) -> jnp.ndarray:
    """Compute exact radial light max(0, 15 - round(dist_to_nearest_fire)) via 5-step Jump Flooding (O(5*H*W))."""
    from jaxcom.mechanics import pallas_kernels as _PK
    # R6.11 (pallas@6b30ee9 / DEEP_ANALYSIS_1H §2.6 #1): jfa_fire_light_pallas regresses ~3x vs XLA's fused
    # packed-int32 jnp JFA due to register spills (3.86 ms vs 1.3 ms @ B=512). Default OFF; opt-in via JAXCOM_JFA_PALLAS=1.
    if os.environ.get("JAXCOM_JFA_PALLAS", "0") == "1" and _PK.pallas_enabled():
        # same jump flooding in one Triton kernel (bit-exact, ptools/t_jfa.py)
        return _PK.jfa_fire_light_pallas(fire, FIRE_LIGHT_POWER)
    h, w = fire.shape
    ys1 = jnp.arange(h, dtype=jnp.int32)[:, None]
    xs1 = jnp.arange(w, dtype=jnp.int32)[None, :]
    has_f = fire if fire.dtype == jnp.bool_ else (fire > 0)
    inf = jnp.int32(10000)

    if h < 10000 and w < 10000:
        # Pack (sy, sx) in [0..10000] into one int32 ((sy << 16) | sx) -> 2x less bandwidth & selects.
        # R9.5: single lax.scan over strides (8,4,2,1,1) + vmap over the 9 offsets (first-min argmax order == strict `<`).
        inf_c = jnp.int32((10000 << 16) | 10000)
        mask16 = jnp.int32(0xFFFF)
        c0 = jnp.where(has_f, (ys1 << jnp.int32(16)) | xs1, inf_c)

        def _jfa_step_scan(carry, stride):
            pc = jnp.pad(carry, 8, mode="constant", constant_values=inf_c)

            def _shift_one(off):
                return jax.lax.dynamic_slice(
                    pc,
                    (jnp.int32(8) + off[0] * stride, jnp.int32(8) + off[1] * stride),
                    (h, w),
                )

            cand = jax.vmap(_shift_one)(_JFA_OFFSETS_9)  # (9, h, w)
            cy = cand >> jnp.int32(16)
            cx = cand & mask16
            d2 = (cy - ys1[None, :, :]) ** 2 + (cx - xs1[None, :, :]) ** 2
            best_i = jnp.argmin(d2, axis=0)
            best_c = jnp.take_along_axis(cand, best_i[None, :, :], axis=0)[0]
            return best_c, None

        c, _ = jax.lax.scan(_jfa_step_scan, c0, _JFA_STRIDES_5)
        sy = c >> jnp.int32(16)
        sx = c & mask16
    else:
        ys, xs = jnp.broadcast_arrays(ys1, xs1)
        sy = jnp.where(has_f, ys, inf)
        sx = jnp.where(has_f, xs, inf)

        def _jfa_step(carry, stride):
            cy, cx = carry
            py = jnp.pad(cy, 8, mode="constant", constant_values=inf)
            px = jnp.pad(cx, 8, mode="constant", constant_values=inf)

            def _shift_pair(off):
                ry = jnp.int32(8) + off[0] * stride
                rx = jnp.int32(8) + off[1] * stride
                return (
                    jax.lax.dynamic_slice(py, (ry, rx), (h, w)),
                    jax.lax.dynamic_slice(px, (ry, rx), (h, w)),
                )

            ny, nx = jax.vmap(_shift_pair)(_JFA_OFFSETS_9)
            d2 = (ny - ys1[None, :, :]) ** 2 + (nx - xs1[None, :, :]) ** 2
            best_i = jnp.argmin(d2, axis=0)
            by = jnp.take_along_axis(ny, best_i[None, :, :], axis=0)[0]
            bx = jnp.take_along_axis(nx, best_i[None, :, :], axis=0)[0]
            return (by, bx), None

        (sy, sx), _ = jax.lax.scan(_jfa_step, (sy, sx), _JFA_STRIDES_5)

    d2 = ((sy - ys1) ** 2 + (sx - xs1) ** 2).astype(jnp.float32)
    dist = jnp.round(jnp.sqrt(d2)).astype(jnp.int32)
    valid = sy < (inf // 2)
    return jnp.where(valid, jnp.maximum(jnp.int32(0), jnp.int32(FIRE_LIGHT_POWER) - dist), jnp.int32(0))


def _unit_radial_light(
    h: int,
    w: int,
    unit_pos: jnp.ndarray,
    active_mask: jnp.ndarray,
    power: int,
) -> jnp.ndarray:
    """Compute max_u max(0, power - round(dist(tile, unit_pos[u]))) over active units.
    Pre-squares 1D dy2/dx2 in int16 and folds active_mask before broadcast so sqrt/round runs once on (H, W)."""
    use_i16 = max(h, w) <= 60
    dt = jnp.int16 if use_i16 else jnp.int32
    inf_d2 = dt(10000) if use_i16 else dt(1000000)
    ys = jnp.arange(h, dtype=dt)[None, :]
    xs = jnp.arange(w, dtype=dt)[None, :]
    dy = ys - unit_pos[:, 0:1].astype(dt)
    dx = xs - unit_pos[:, 1:2].astype(dt)
    dy2 = jnp.where(active_mask[:, None], dy * dy, inf_d2)
    dx2 = dx * dx
    min_d2 = jnp.min(dy2[:, :, None] + dx2[:, None, :], axis=0)
    dist = jnp.round(jnp.sqrt(min_d2.astype(jnp.float32))).astype(jnp.int32)
    return jnp.maximum(jnp.int32(0), jnp.int32(power) - dist)


def has_dynamic_lighting(params: EnvParams) -> bool:
    """True if any dynamic lighting flag requiring `compute_effective_shade` is enabled."""
    return bool(
        params.enable_personal_light
        or params.enable_fire_light
        or params.enable_roof_shade
        or params.enable_oxce_vision_and_flammability
        or params.enable_static_lamps_and_oxce_hand_detonation
    )


def compute_lamp_light(static_light_map: jnp.ndarray | None, params: EnvParams) -> jnp.ndarray | None:
    """Compute (H, W) int32 static lamp radial light via JFA (skipped batch-wide when no lamps exist)."""
    if not (params.enable_static_lamps_and_oxce_hand_detonation and static_light_map is not None):
        return None
    h, w = static_light_map.shape
    return gcond(
        jnp.any(static_light_map > 0),
        lambda lm: _jfa_fire_light(lm),
        lambda lm: jnp.zeros((h, w), dtype=jnp.int32),
        static_light_map > 0,  # bool mask, as the batched path passes (pallas JFA input dtype)
    )


def compute_fire_light(fire: jnp.ndarray, params: EnvParams) -> jnp.ndarray | None:
    """Compute (H, W) int32 burning-tile radial light via JFA (skipped batch-wide when no tiles burn)."""
    if not params.enable_fire_light:
        return None
    h, w = fire.shape
    return gcond(
        jnp.any(fire > 0),
        lambda f: _jfa_fire_light(f),
        lambda f: jnp.zeros((h, w), dtype=jnp.int32),
        fire > 0,
    )


def compute_effective_shade(
    light_map: jnp.ndarray,
    fire: jnp.ndarray,
    terrain_elev: jnp.ndarray,
    unit_pos: jnp.ndarray,
    unit_team: jnp.ndarray,
    unit_alive: jnp.ndarray,
    unit_fire_turns: jnp.ndarray,
    params: EnvParams,
    roof_mask: jnp.ndarray | None = None,
    unit_unconscious: jnp.ndarray | None = None,
    static_light_map: jnp.ndarray | None = None,
    unit_is_large: jnp.ndarray | None = None,
    lamp_light_override: jnp.ndarray | None = None,
    fire_light_override: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Compute (H, W) int32 effective shade in [0, 15].

    When all dynamic lighting flags are OFF, returns the exact legacy base formula
    `clip(world_shade - light_map, 0, 15)` (100% parity).
    """
    if not (
        params.enable_personal_light
        or params.enable_fire_light
        or params.enable_roof_shade
        or params.enable_oxce_vision_and_flammability
        or params.enable_static_lamps_and_oxce_hand_detonation
    ):
        return jnp.clip(jnp.int32(params.world_shade) - light_map.astype(jnp.int32), 0, 15)

    h, w = light_map.shape
    from jaxcom.mechanics.pallas_lighting import pallas_lighting_enabled, eff_shade_pallas
    if pallas_lighting_enabled(h, w):
        return eff_shade_pallas(
            light_map, fire, terrain_elev, unit_pos, unit_team, unit_alive, unit_fire_turns, params,
            roof_mask=roof_mask, unit_unconscious=unit_unconscious,
            static_light_map=static_light_map, unit_is_large=unit_is_large,
        )
    # Layer 0: Ambient / Sun Shading (TileEngine.cpp:88-111)
    ws = jnp.int32(params.world_shade)
    layer0 = jnp.full((h, w), jnp.int32(15) - ws, dtype=jnp.int32)
    if params.enable_roof_shade:
        has_roof = roof_mask if roof_mask is not None else (terrain_elev > 0)
        roof_pen = jnp.where((ws <= 4) & has_roof, jnp.int32(2), jnp.int32(0))
        layer0 = jnp.maximum(jnp.int32(0), layer0 - roof_pen)

    # Layer 1: Static / Terrain lighting (Electro-Flares + static street lamps/UFO lights + burning tiles, TileEngine.cpp:116-158)
    layer1 = light_map.astype(jnp.int32)
    use_lamps = bool(params.enable_static_lamps_and_oxce_hand_detonation and static_light_map is not None)
    use_fire = bool(params.enable_fire_light)
    if lamp_light_override is None and fire_light_override is None:
        # no cached JFA fields (R3.3 TurnCache) -> batched lamp+fire JFA pass (agyspeed_c)
        if use_lamps and use_fire:
            # Run independent JFA on [lamp_mask, fire_mask] in a single batched pass (halves JFA launches & conds; 100% bit-exact).
            lamp_mask = static_light_map > 0
            fire_mask = fire > 0
            any_l1 = jnp.any(lamp_mask | fire_mask)
            l1_jfa = jax.lax.cond(
                batch_any(any_l1),
                lambda pair: jnp.max(jax.vmap(_jfa_fire_light)(pair), axis=0),
                lambda pair: jnp.zeros((h, w), dtype=jnp.int32),
                jnp.stack([lamp_mask, fire_mask], axis=0),
            )
            layer1 = jnp.maximum(layer1, l1_jfa)
        elif use_lamps:
            lamp_mask = static_light_map > 0
            lamp_light = jax.lax.cond(
                batch_any(jnp.any(lamp_mask)),
                _jfa_fire_light,
                lambda lm: jnp.zeros((h, w), dtype=jnp.int32),
                lamp_mask,
            )
            layer1 = jnp.maximum(layer1, lamp_light)
        elif use_fire:
            fire_mask = fire > 0
            f_light = jax.lax.cond(
                batch_any(jnp.any(fire_mask)),
                _jfa_fire_light,
                lambda f: jnp.zeros((h, w), dtype=jnp.int32),
                fire_mask,
            )
            layer1 = jnp.maximum(layer1, f_light)
    else:
        # R3.3: reuse cached per-turn lamp / fire JFA fields when the caller has them
        if use_lamps:
            lamp_light = lamp_light_override if lamp_light_override is not None else compute_lamp_light(static_light_map, params)
            layer1 = jnp.maximum(layer1, lamp_light)
        if use_fire:
            f_light = fire_light_override if fire_light_override is not None else compute_fire_light(fire, params)
            layer1 = jnp.maximum(layer1, f_light)

    # Layer 2: Dynamic Unit lighting (Player personal light + burning units, TileEngine.cpp:163-188)
    # PERSONAL_LIGHT_POWER == FIRE_LIGHT_POWER == 15 -> merge masks into a single radial light pass (eliminates gcond + 2nd pass; 100% bit-exact).
    layer2 = jnp.zeros((h, w), dtype=jnp.int32)
    if params.enable_personal_light and params.enable_fire_light:
        p_emit = unit_alive & (unit_team == 0)
        u_present = (unit_alive | unit_unconscious) if unit_unconscious is not None else unit_alive
        b_emit = u_present & (unit_fire_turns > 0)
        layer2 = _unit_radial_light(h, w, unit_pos, p_emit | b_emit, PERSONAL_LIGHT_POWER)
    elif params.enable_personal_light:
        # FACTION_PLAYER (Team 0) alive/conscious units emit personalLightPower = 15
        p_emit = unit_alive & (unit_team == 0)
        layer2 = _unit_radial_light(h, w, unit_pos, p_emit, PERSONAL_LIGHT_POWER)
    elif params.enable_fire_light:
        # Burning units emit fireLightPower = 15 (TileEngine.cpp:183-186: includes unconscious burning bodies!)
        u_present = (unit_alive | unit_unconscious) if unit_unconscious is not None else unit_alive
        b_emit = u_present & (unit_fire_turns > 0)
        layer2 = jax.lax.cond(
            batch_any(jnp.any(b_emit)),
            lambda args: _unit_radial_light(h, w, args[0], args[1], FIRE_LIGHT_POWER),
            lambda args: jnp.zeros((h, w), dtype=jnp.int32),
            (unit_pos, b_emit),
        )

    total_light = jnp.maximum(layer0, jnp.maximum(layer1, layer2))
    eff_sh = jnp.clip(jnp.int32(15) - total_light, 0, 15)
    if params.enable_oxce_vision_and_flammability:
        # OXCE TileEngine.cpp:1725-1731: a burning unit cancels darkness on its tile(s) (targetOnFire -> targetIsDark=false)
        # Scatter-free separable uint32 row/col bitmask (exact for N <= 32, falls back cleanly otherwise).
        from jaxcom.mechanics.batching import footprint_any_inb_2d
        b_on_fire = unit_alive & (unit_fire_turns > 0)
        is_lrg_b = (
            unit_is_large
            if (params.enable_large_unit_footprint and unit_is_large is not None)
            else jnp.zeros_like(b_on_fire)
        )
        has_burning_u = footprint_any_inb_2d(h, w, unit_pos, is_lrg_b, b_on_fire)
        eff_sh = jnp.where(has_burning_u, jnp.int32(0), eff_sh)
    return eff_sh


def compute_effective_shade_from_state(
    state: EnvState,
    params: EnvParams,
    lamp_light_override: jnp.ndarray | None = None,
    fire_light_override: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Convenience wrapper taking EnvState directly."""
    return compute_effective_shade(
        state.light_map,
        state.fire,
        state.terrain_elev,
        state.unit_pos,
        state.unit_team,
        state.unit_alive,
        state.unit_fire_turns,
        params,
        roof_mask=state.roof_mask,
        unit_unconscious=state.unit_unconscious,
        static_light_map=state.static_light_map,
        unit_is_large=state.unit_is_large,
        lamp_light_override=lamp_light_override,
        fire_light_override=fire_light_override,
    )
