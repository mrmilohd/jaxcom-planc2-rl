"""Bit-exact CPU interpret + Triton MLIR lowering tests for pallas_mask_rays.mask_rays_pallas (R5.26)."""
from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

from jaxcom.env import JaxComEnv
from jaxcom.state import EnvParams
from jaxcom.rules import load_openxcom_rules
from jaxcom.mechanics import pallas_mask_rays as PM


def _make_rich_state(env: JaxComEnv, params: EnvParams, seed: int, with_smoke: bool = True):
    rng = np.random.default_rng(seed)
    h, w = env.height, env.width
    _, st = env.reset(jax.random.PRNGKey(seed), params)
    smoke = jnp.asarray(rng.choice([0, 0, 3, 6, 12, 15], size=(h, w)).astype(np.uint8)) if with_smoke else jnp.zeros((h, w), jnp.uint8)
    # Place teams close enough so shooting, blind fire, HE throws, and prox mines are heavily exercised
    pos = np.asarray(st.unit_pos).copy()
    for i in range(8):
        pos[i] = [10 + (i // 2) * 3, 12 + (i % 2) * 3]
        pos[8 + i] = [10 + (i // 2) * 3, 18 + (i % 2) * 3]
    pos[15] = [h - 1, w - 1]
    is_lrg = np.zeros((16,), dtype=bool)
    is_lrg[9] = True
    is_lrg[11] = True
    is_lrg[15] = True
    vis = np.asarray(st.visible).copy()
    vis[0, 8:26, 10:26] = True
    # Make tile (0,0) of large enemy 9 hidden while tile (0,1) is visible -> tests 2x2 footprint fallback!
    vis[0, pos[9, 0], pos[9, 1]] = False
    vis[0, pos[9, 0], min(w - 1, pos[9, 1] + 1)] = True
    # Make enemy 10 hidden under vis but known under last_seen_enemy -> tests blind-fire LOS!
    vis[0, pos[10, 0], pos[10, 1]] = False
    lse = np.asarray(st.last_seen_enemy).copy()
    lse[0, pos[10, 0], pos[10, 1]] = 0.8
    return st.replace(
        smoke=smoke,
        unit_pos=jnp.asarray(pos),
        unit_is_large=jnp.asarray(is_lrg),
        visible=jnp.asarray(vis),
        last_seen_enemy=jnp.asarray(lse),
        unit_he_grenades=jnp.full((16,), 2, dtype=jnp.int32),
        unit_prox_mines=jnp.full((16,), 2, dtype=jnp.int32),
        unit_tu=jnp.full((16,), 70, dtype=jnp.int32),
        unit_max_tu=jnp.full((16,), 70, dtype=jnp.int32),
    )


def test_mask_rays_pallas_bit_exact_all_combos():
    """Verify 0 mismatches in full env.get_action_mask across edge_walls x large_fp x free_fire x smoke."""
    rules = load_openxcom_rules()
    env = JaxComEnv(height=40, width=40, units_per_team=8)
    old_interp, old_mask = PM._INTERPRET, PM._ENV_MASK
    try:
        for use_ew in (False, True):
            for use_lg in (False, True):
                for use_ff in (False, True):
                    params = EnvParams(
                        rules=rules,
                        enable_fow=True,
                        enable_edge_walls=use_ew,
                        enable_large_unit_footprint=use_lg,
                        enable_free_fire=use_ff,
                        enable_grenades=True,
                        enable_proximity_mines=True,
                        enable_throw_arc_block=True,
                        enable_hwp_turret=True,
                        enable_exact_throw_facing_and_blast_cleanup=True,
                        enable_exact_xcom1_rules_and_cqc=True,
                    )
                    for with_smoke in (True, False):
                        st = _make_rich_state(
                            env, params,
                            seed=50 + int(use_ew) * 4 + int(use_lg) * 2 + int(use_ff) + int(with_smoke) * 10,
                            with_smoke=with_smoke,
                        )
                        PM._ENV_MASK = False
                        m_ref = np.asarray(env.get_action_mask(st, params))
                        PM._ENV_MASK = True
                        PM._INTERPRET = True
                        m_pal = np.asarray(env.get_action_mask(st, params))
                        assert np.array_equal(m_ref, m_pal), (
                            f"Mismatch ew={use_ew} lg={use_lg} ff={use_ff} smoke={with_smoke}: "
                            f"diff indices={np.where(m_ref != m_pal)[0][:10]}"
                        )
    finally:
        PM._INTERPRET, PM._ENV_MASK = old_interp, old_mask


def test_mask_rays_pallas_vmap_triton_lowering():
    """Verify real Triton MLIR lowering under jax.vmap (1 pallas_call, 0 host conds)."""
    from jax._src.pallas.triton import lowering as tl

    rules = load_openxcom_rules()
    env = JaxComEnv(height=40, width=40, units_per_team=8)
    B = 8
    old_interp, old_mask = PM._INTERPRET, PM._ENV_MASK
    try:
        PM._INTERPRET = False
        PM._ENV_MASK = True
        for use_ew, use_lg, use_ff in [(True, True, True), (False, False, False)]:
            params = EnvParams(
                rules=rules,
                enable_edge_walls=use_ew,
                enable_large_unit_footprint=use_lg,
                enable_free_fire=use_ff,
                enable_grenades=True,
                enable_proximity_mines=True,
                enable_throw_arc_block=True,
            )
            st = _make_rich_state(env, params, seed=91)
            st_b = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x[None], (B,) + x.shape), st)
            ec_b = jnp.zeros((B, 1600), jnp.int32)
            ok8 = jnp.ones((B, 8), jnp.bool_)
            i8 = jnp.full((B, 8), 400, jnp.int32)
            f8 = jnp.full((B, 8), 10.0, jnp.float32)
            c8 = jnp.full((B, 8), 15, jnp.int32)
            hs = jnp.ones((B,), jnp.bool_)

            def _call(tf, sf, vis, lse, ec, h_s, ap, aal, aha, amr, ahhe, ahpx, ahemr, apxmr, apy, apx, ep, eal, elg, ehv):
                return PM.mask_rays_pallas(
                    tf, sf, vis, lse, ec if use_ew else None, h_s,
                    ap, aal, aha, amr, ahhe, ahpx, ahemr, apxmr, apy, apx,
                    ep, eal, elg, ehv,
                    40, 40, large_fp=use_lg, use_free_fire=use_ff, use_throw_arc=True,
                )

            jp = jax.make_jaxpr(jax.vmap(_call))(
                st_b.terrain.reshape(B, -1), st_b.smoke.reshape(B, -1), st_b.visible[:, 0], st_b.last_seen_enemy[:, 0],
                ec_b, hs,
                st_b.unit_pos[:, :8], ok8, ok8, i8, ok8, ok8, f8, f8, c8, c8,
                st_b.unit_pos[:, 8:], ok8, st_b.unit_is_large[:, 8:], ok8,
            )
            pallas_eqns = [e for e in jp.jaxpr.eqns if e.primitive.name == "pallas_call"]
            cond_eqns = [e for e in jp.jaxpr.eqns if e.primitive.name == "cond"]
            assert len(pallas_eqns) == 1
            assert len(cond_eqns) == 0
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
        PM._INTERPRET, PM._ENV_MASK = old_interp, old_mask
