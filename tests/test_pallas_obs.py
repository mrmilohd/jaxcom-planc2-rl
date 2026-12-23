"""Bit-exact CPU interpret + Triton MLIR lowering tests for pallas_obs.obs_spatial_pallas (R5.13)."""
from __future__ import annotations

import os
import numpy as np
import jax
import jax.numpy as jnp

from jaxcom.env import JaxComEnv
from jaxcom.state import EnvParams
from jaxcom.rules import load_openxcom_rules
from jaxcom.mechanics import pallas_obs as PO


def _make_rich_state(env: JaxComEnv, params: EnvParams, seed: int = 42):
    rng = np.random.default_rng(seed)
    h, w = env.height, env.width
    n_u = env.max_units
    _, st = env.reset(jax.random.PRNGKey(seed), params)
    # Exercise every channel: smoke 0..15, fire 0..6, prox -1/0/1, elev 0..2, overlapping & border 2x2 units, civs
    smoke = jnp.asarray(rng.integers(0, 16, size=(h, w), dtype=np.uint8))
    fire = jnp.asarray(rng.integers(0, 7, size=(h, w), dtype=np.uint8))
    prox = jnp.asarray(rng.choice([-1, -1, 0, 1], size=(h, w)).astype(np.int8))
    elev = jnp.asarray(rng.integers(0, 3, size=(h, w), dtype=np.int8))
    lse = jnp.asarray(rng.uniform(0.0, 1.0, size=(2, h, w)).astype(np.float32))
    pos = np.asarray(st.unit_pos).copy()
    # Force two allies onto the same tile (test last-writer-wins) and one large unit onto bottom-right border
    pos[1] = pos[0]
    pos[n_u - 1] = [h - 1, w - 1]
    is_lrg = np.asarray(st.unit_is_large).copy()
    is_lrg[0] = True
    is_lrg[n_u - 1] = True
    civ_al = jnp.ones_like(st.civ_alive)
    return st.replace(
        smoke=smoke,
        fire=fire,
        prox_mine=prox,
        terrain_elev=elev,
        last_seen_enemy=lse,
        unit_pos=jnp.asarray(pos),
        unit_is_large=jnp.asarray(is_lrg),
        civ_alive=civ_al,
    )


def test_obs_spatial_pallas_bit_exact_all_combos():
    """Verify 0 bit mismatches vs jnp reference across (edge_walls x large_fp x team) on 40x40 and 12x12."""
    rules = load_openxcom_rules()
    old_interp, old_obs = PO._INTERPRET, PO._ENV_OBS
    try:
        for (h, w, u) in [(40, 40, 8), (12, 12, 2)]:
            env = JaxComEnv(height=h, width=w, units_per_team=u)
            for use_ew in (False, True):
                for use_lg in (False, True):
                    params = EnvParams(
                        rules=rules,
                        enable_edge_walls=use_ew,
                        enable_large_unit_footprint=use_lg,
                        enable_personal_light=True,
                        enable_fire_light=True,
                        enable_civilians=True,
                        enable_proximity_mines=True,
                    )
                    st = _make_rich_state(env, params, seed=10 + h + int(use_ew) * 2 + int(use_lg))
                    for team in (0, 1):
                        t_arr = jnp.int32(team)
                        PO._ENV_OBS = False
                        obs_ref = jax.jit(env.get_obs_for_team)(st, params, t_arr)
                        PO._ENV_OBS = True
                        PO._INTERPRET = True
                        obs_pal = env.get_obs_for_team(st, params, t_arr)
                        for key in ("spatial", "priv_spatial"):
                            a = np.asarray(obs_ref[key])
                            b = np.asarray(obs_pal[key])
                            assert a.shape == b.shape and a.dtype == b.dtype
                            assert np.array_equal(a.view(np.uint32), b.view(np.uint32)), (
                                f"Mismatch on {h}x{w} ew={use_ew} lg={use_lg} team={team} {key}: "
                                f"max_diff={np.max(np.abs(a - b))}"
                            )
    finally:
        PO._INTERPRET, PO._ENV_OBS = old_interp, old_obs


def test_obs_spatial_pallas_vmap_triton_lowering():
    """Verify real Triton MLIR lowering under jax.vmap (no GPU required) for edge_walls & large_fp combos."""
    from jax._src.pallas.triton import lowering as tl

    rules = load_openxcom_rules()
    env = JaxComEnv(height=40, width=40, units_per_team=8)
    B = 8
    old_interp, old_obs = PO._INTERPRET, PO._ENV_OBS
    try:
        PO._INTERPRET = False
        PO._ENV_OBS = True
        for use_ew, use_lg in [(True, True), (False, False)]:
            params = EnvParams(rules=rules, enable_edge_walls=use_ew, enable_large_unit_footprint=use_lg)
            st = _make_rich_state(env, params, seed=77)
            st_b = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x[None], (B,) + x.shape), st)
            vis = st_b.visible[:, 0]
            exp = st_b.explored[:, 0]
            lse = st_b.last_seen_enemy[:, 0]
            eff = jnp.zeros((B, 40, 40), jnp.int32)
            team = jnp.zeros((B,), jnp.int32)
            a_pos = st_b.unit_pos[:, :8]
            e_pos = st_b.unit_pos[:, 8:]
            a_lg = st_b.unit_is_large[:, :8]
            e_lg = st_b.unit_is_large[:, 8:]
            ok = jnp.ones((B, 8), jnp.bool_)
            z = jnp.zeros((B, 8), jnp.float32)
            cok = jnp.ones((B, st.civ_pos.shape[0]), jnp.bool_)

            def _call(t, sm, fi, pm, el, ex, vi, ls, sh, tm, ap, alg, aok, ah, at, ak, ep, elg, eok, evok, eh, et, ek, es, ec, cp, co, ew, en):
                return PO.obs_spatial_pallas(
                    t, sm, fi, pm, el, ex, vi, ls, sh, tm,
                    ap, alg, aok, ah, at, ak,
                    ep, elg, eok, evok, eh, et, ek, es, ec,
                    cp, co,
                    ew if use_ew else None,
                    en if use_ew else None,
                    large_fp=use_lg,
                )

            ew_arg = st_b.edge_w if use_ew else jnp.zeros((B, 1), jnp.uint8)
            en_arg = st_b.edge_n if use_ew else jnp.zeros((B, 1), jnp.uint8)
            jp = jax.make_jaxpr(jax.vmap(_call))(
                st_b.terrain, st_b.smoke, st_b.fire, st_b.prox_mine, st_b.terrain_elev,
                exp, vis, lse, eff, team,
                a_pos, a_lg, ok, z, z, z,
                e_pos, e_lg, ok, ok, z, z, z, z, z,
                st_b.civ_pos, cok, ew_arg, en_arg,
            )
            pallas_eqns = [e for e in jp.jaxpr.eqns if e.primitive.name == "pallas_call"]
            assert len(pallas_eqns) == 1
            eqn = pallas_eqns[0]
            ctx = type("M", (), {
                "platforms": ("cuda",), "backend": None, "axis_context": None,
                "name_stack": None, "keepalives": [], "channel_iterator": None,
                "traceback_caches": None, "host_callbacks": [], "lowering_parameters": None,
            })()
            res = tl.lower_jaxpr_to_triton_module(
                eqn.params["jaxpr"], eqn.params["grid_mapping"], "cuda", 89, ctx
            )
            mod_txt = str(res.module)
            assert "tt.store" in mod_txt and "tt.load" in mod_txt, "Expected Triton load/store ops in IR"
    finally:
        PO._INTERPRET, PO._ENV_OBS = old_interp, old_obs
