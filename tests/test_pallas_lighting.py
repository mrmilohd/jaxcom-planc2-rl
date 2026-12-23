"""Bit-exact CPU interpret + Triton MLIR lowering tests for pallas_lighting.eff_shade_pallas (R5.22)."""
from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

from jaxcom.state import EnvParams
from jaxcom.rules import load_openxcom_rules
from jaxcom.mechanics import lighting as LGT
from jaxcom.mechanics import pallas_lighting as PL


def _make_inputs(h: int, w: int, n_u: int, seed: int, has_lamp: bool, has_fire: bool):
    rng = np.random.default_rng(seed)
    light_map = jnp.asarray(rng.choice([0, 0, 0, 5, 10, 15], size=(h, w)).astype(np.int16))
    fire = jnp.asarray(rng.choice([0, 0, 0, 0, 1, 4], size=(h, w)).astype(np.uint8)) if has_fire else jnp.zeros((h, w), jnp.uint8)
    static_light = jnp.asarray(rng.choice([0, 0, 0, 0, 1], size=(h, w)).astype(np.uint8)) if has_lamp else jnp.zeros((h, w), jnp.uint8)
    terrain_elev = jnp.asarray(rng.integers(0, 3, size=(h, w), dtype=np.int8))
    roof_mask = jnp.asarray(rng.choice([False, False, True], size=(h, w)))
    unit_pos = jnp.asarray(np.stack([rng.integers(0, h, size=n_u), rng.integers(0, w, size=n_u)], axis=-1).astype(np.int32))
    unit_pos = unit_pos.at[n_u - 1].set(jnp.array([h - 1, w - 1], dtype=jnp.int32))
    unit_team = jnp.asarray(np.arange(n_u) >= (n_u // 2), dtype=jnp.int32)
    unit_alive = jnp.asarray(rng.choice([True, True, False], size=(n_u,)))
    unit_unconscious = jnp.asarray((~np.asarray(unit_alive)) & rng.choice([True, False], size=(n_u,)))
    unit_fire_turns = jnp.asarray(rng.choice([0, 0, 2, 4], size=(n_u,)).astype(np.int32))
    unit_is_large = jnp.asarray(rng.choice([False, False, True], size=(n_u,)))
    unit_is_large = unit_is_large.at[n_u - 1].set(True)
    return (
        light_map, fire, terrain_elev, unit_pos, unit_team, unit_alive,
        unit_fire_turns, roof_mask, unit_unconscious, static_light, unit_is_large,
    )


def test_eff_shade_pallas_bit_exact_all_combos():
    """Verify 0 mismatches vs lighting.compute_effective_shade across all flag & emptiness combos."""
    rules = load_openxcom_rules()
    old_interp, old_light = PL._INTERPRET, PL._ENV_LIGHT
    try:
        cases = [
            # (h, w, n_u, ws, personal, fire_l, roof, oxce, lamps, large, has_lamp, has_fire)
            (40, 40, 16, 12, True, True, True, True, True, True, True, True),
            (40, 40, 16, 12, True, True, True, True, True, True, False, False),
            (40, 40, 16, 3, True, True, True, True, True, True, True, False),
            (40, 40, 16, 15, True, False, True, False, True, False, False, True),
            (12, 12, 4, 14, False, True, False, True, False, True, False, True),
            (12, 12, 4, 2, False, False, True, False, False, False, False, False),
        ]
        for idx, (h, w, nu, ws, pl_f, fl_f, rf_f, ox_f, lm_f, lg_f, has_l, has_f) in enumerate(cases):
            params = EnvParams(
                rules=rules,
                world_shade=ws,
                enable_personal_light=pl_f,
                enable_fire_light=fl_f,
                enable_roof_shade=rf_f,
                enable_oxce_vision_and_flammability=ox_f,
                enable_static_lamps_and_oxce_hand_detonation=lm_f,
                enable_large_unit_footprint=lg_f,
            )
            (
                lmap, fire, elev, upos, uteam, ual, uft, rmask, uunc, slmap, ulg
            ) = _make_inputs(h, w, nu, seed=100 + idx, has_lamp=has_l, has_fire=has_f)

            PL._ENV_LIGHT = False
            ref = LGT.compute_effective_shade(
                lmap, fire, elev, upos, uteam, ual, uft, params,
                roof_mask=rmask, unit_unconscious=uunc, static_light_map=slmap, unit_is_large=ulg,
            )
            PL._ENV_LIGHT = True
            PL._INTERPRET = True
            cand = LGT.compute_effective_shade(
                lmap, fire, elev, upos, uteam, ual, uft, params,
                roof_mask=rmask, unit_unconscious=uunc, static_light_map=slmap, unit_is_large=ulg,
            )
            assert np.array_equal(np.asarray(ref), np.asarray(cand)), f"Mismatch on case {idx}"
    finally:
        PL._INTERPRET, PL._ENV_LIGHT = old_interp, old_light


def test_eff_shade_pallas_vmap_triton_lowering():
    """Verify real Triton MLIR lowering under jax.vmap (zero host gcond syncs!)."""
    from jax._src.pallas.triton import lowering as tl

    rules = load_openxcom_rules()
    B = 8
    old_interp, old_light = PL._INTERPRET, PL._ENV_LIGHT
    try:
        PL._INTERPRET = False
        PL._ENV_LIGHT = True
        params = EnvParams(
            rules=rules,
            world_shade=12,
            enable_personal_light=True,
            enable_fire_light=True,
            enable_roof_shade=True,
            enable_oxce_vision_and_flammability=True,
            enable_static_lamps_and_oxce_hand_detonation=True,
            enable_large_unit_footprint=True,
        )
        inps = _make_inputs(40, 40, 16, seed=7, has_lamp=True, has_fire=True)
        inps_b = tuple(jnp.broadcast_to(x[None], (B,) + x.shape) for x in inps)

        def _call(lmap, fire, elev, upos, uteam, ual, uft, rmask, uunc, slmap, ulg):
            return PL.eff_shade_pallas(
                lmap, fire, elev, upos, uteam, ual, uft, params,
                roof_mask=rmask, unit_unconscious=uunc, static_light_map=slmap, unit_is_large=ulg,
            )

        jp = jax.make_jaxpr(jax.vmap(_call))(*inps_b)
        pallas_eqns = [e for e in jp.jaxpr.eqns if e.primitive.name == "pallas_call"]
        cond_eqns = [e for e in jp.jaxpr.eqns if e.primitive.name == "cond"]
        assert len(pallas_eqns) == 1, f"Expected 1 pallas_call, got {len(pallas_eqns)}"
        assert len(cond_eqns) == 0, f"Expected 0 host conds (zero D2H syncs!), got {len(cond_eqns)}"
        eqn = pallas_eqns[0]
        ctx = type("M", (), {
            "platforms": ("cuda",), "backend": None, "axis_context": None,
            "name_stack": None, "keepalives": [], "channel_iterator": None,
            "traceback_caches": None, "host_callbacks": [], "lowering_parameters": None,
        })()
        res = tl.lower_jaxpr_to_triton_module(
            eqn.params["jaxpr"], eqn.params["grid_mapping"], "cuda", 89, ctx
        )
        assert "tt.store" in str(res.module)
    finally:
        PL._INTERPRET, PL._ENV_LIGHT = old_interp, old_light
