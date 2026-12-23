"""Bit-exactness & Triton MLIR lowering tests for R5.24 (pallas_brutal + extended AI gating)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from jaxcom.env import JaxComEnv
from jaxcom.rules import load_openxcom_rules
from jaxcom.state import EnvParams, TILE_OPEN, TILE_HALF_COVER, TILE_FULL_WALL, TILE_DOOR_CLOSED
from jaxcom.mechanics import edge_walls as EW
from jaxcom.bots import pallas_brutal as PB
from jaxcom.bots.brutal_ai import (
    _compute_enemy_reach_tu,
    brutal_ai_discover_threat,
    brutal_ai_c4_breach_target,
    brutal_ai_best_grenade_tile,
    brutal_ai_throw_tile_action,
    brutal_ai_grenade_throwback_action,
    brutal_ai_blaster_tile_target,
    brutal_ai_blind_fire_tile,
)


def _rand_map(h: int, w: int, seed: int):
    rng = np.random.default_rng(seed)
    terr = rng.choice(
        [TILE_OPEN, TILE_OPEN, TILE_OPEN, TILE_HALF_COVER, TILE_FULL_WALL, TILE_DOOR_CLOSED],
        size=(h, w),
    ).astype(np.uint8)
    smoke = rng.choice([0, 0, 0, 3, 6, 9], size=(h, w)).astype(np.int8)
    ew = rng.choice([0, 0, 0, 1, 2, 3, 4, 5, 6], size=(h, w)).astype(np.uint8)
    en = rng.choice([0, 0, 0, 1, 2, 3, 4, 5, 6], size=(h, w)).astype(np.uint8)
    terr_j = jnp.asarray(terr)
    ec = EW.build_code(terr_j, jnp.asarray(ew), jnp.asarray(en))
    return terr_j, jnp.asarray(smoke), ec


def test_reach_tu_pallas_bitexact_interpret():
    old_interp, old_en = PB._INTERPRET, PB._ENV_BRUTAL
    try:
        for (h, w, iters) in [(12, 12, 10), (40, 40, 10), (40, 40, 6)]:
            terr, _, ec = _rand_map(h, w, seed=100 + h + iters)
            for use_ec in (False, True):
                ec_arg = ec if use_ec else None
                for all_zero in (False, True):
                    rng = np.random.default_rng(200 + h + int(use_ec))
                    e_pos = jnp.asarray(
                        np.stack([rng.integers(0, h, size=8), rng.integers(0, w, size=8)], axis=-1),
                        dtype=jnp.int32,
                    )
                    # Also test overlapping seed positions + tile (0,0)
                    e_pos = e_pos.at[0].set(jnp.array([0, 0], dtype=jnp.int32))
                    e_pos = e_pos.at[1].set(e_pos[2])
                    e_vis = jnp.zeros((8,), dtype=jnp.bool_) if all_zero else jnp.asarray(rng.random(8) > 0.4)
                    e_mtu = jnp.asarray(rng.integers(40, 80, size=8), dtype=jnp.int32)

                    PB._ENV_BRUTAL = False
                    ref = jax.jit(
                        lambda t, p, v, m, c: _compute_enemy_reach_tu(t, p, v, m, iters=iters, edge_code=c)
                    )(terr, e_pos, e_vis, e_mtu, ec_arg)

                    PB._ENV_BRUTAL = True
                    PB._INTERPRET = True
                    got = PB.reach_tu_pallas(terr, e_pos, e_vis, e_mtu, iters=iters, edge_code=ec_arg)

                    a, b = np.asarray(ref), np.asarray(got)
                    assert a.shape == b.shape and a.dtype == b.dtype
                    assert np.array_equal(a.view(np.uint32), b.view(np.uint32)), (
                        f"reach_tu mismatch {h}x{w} iters={iters} ec={use_ec} zero={all_zero}: "
                        f"max_diff={np.max(np.abs(a - b))}"
                    )
    finally:
        PB._INTERPRET, PB._ENV_BRUTAL = old_interp, old_en


def test_discover_threat_grid_pallas_bitexact_interpret():
    old_interp, old_en = PB._INTERPRET, PB._ENV_BRUTAL
    try:
        for (h, w) in [(12, 12), (40, 40)]:
            terr, smk, ec = _rand_map(h, w, seed=300 + h)
            rng = np.random.default_rng(400 + h)
            e_pos = jnp.asarray(
                np.stack([rng.integers(0, h, size=8), rng.integers(0, w, size=8)], axis=-1),
                dtype=jnp.int32,
            )
            e_vis = jnp.asarray(rng.random(8) > 0.4)
            e_mtu = jnp.asarray(rng.integers(45, 75, size=8), dtype=jnp.int32)
            for use_ec in (False, True):
                ec_arg = ec if use_ec else None
                for zero_reach in (False, True):
                    PB._ENV_BRUTAL = False
                    reach = (
                        jnp.zeros((h, w), dtype=jnp.float32)
                        if zero_reach
                        else _compute_enemy_reach_tu(terr, e_pos, e_vis, e_mtu, iters=10, edge_code=ec_arg)
                    )
                    ys, xs = jnp.meshgrid(jnp.arange(h, dtype=jnp.int32), jnp.arange(w, dtype=jnp.int32), indexing="ij")
                    coords = jnp.stack([ys.reshape(-1), xs.reshape(-1)], axis=-1)
                    ref = jax.jit(
                        lambda t, s, r, c: jax.vmap(
                            lambda p: brutal_ai_discover_threat(t, s, r, p, edge_code=c)
                        )(coords).reshape(h, w)
                    )(terr, smk, reach, ec_arg)

                    PB._ENV_BRUTAL = True
                    PB._INTERPRET = True
                    got = PB.discover_threat_grid_pallas(terr, smk, reach, edge_code=ec_arg)

                    a, b = np.asarray(ref), np.asarray(got)
                    assert a.shape == b.shape and a.dtype == b.dtype
                    assert np.array_equal(a.view(np.uint32), b.view(np.uint32)), (
                        f"discover_threat mismatch {h}x{w} ec={use_ec} zero={zero_reach}: "
                        f"max_diff={np.max(np.abs(a - b))}"
                    )
    finally:
        PB._INTERPRET, PB._ENV_BRUTAL = old_interp, old_en


def test_pallas_brutal_vmap_triton_lowering():
    """Verify real Triton MLIR lowering under jax.vmap (no GPU required) for both kernels."""
    from jax._src.pallas.triton import lowering as tl

    B, h, w, n_u = 8, 40, 40, 8
    terr, smk, ec = _rand_map(h, w, seed=555)
    tb = jnp.broadcast_to(terr[None], (B, h, w))
    sb = jnp.broadcast_to(smk[None], (B, h, w))
    ecb = jnp.broadcast_to(ec[None], (B, h, w))
    ep = jnp.zeros((B, n_u, 2), dtype=jnp.int32)
    ev = jnp.ones((B, n_u), dtype=jnp.bool_)
    em = jnp.full((B, n_u), 60, dtype=jnp.int32)
    rtu = jnp.full((B, h, w), 30.0, dtype=jnp.float32)

    old_interp, old_en = PB._INTERPRET, PB._ENV_BRUTAL
    try:
        PB._INTERPRET = False
        PB._ENV_BRUTAL = True
        ctx = type("M", (), {
            "platforms": ("cuda",), "backend": None, "axis_context": None,
            "name_stack": None, "keepalives": [], "channel_iterator": None,
            "traceback_caches": None, "host_callbacks": [], "lowering_parameters": None,
        })()

        for use_ec in (False, True):
            jp1 = jax.make_jaxpr(
                jax.vmap(lambda t, p, v, m, c: PB.reach_tu_pallas(t, p, v, m, iters=10, edge_code=(c if use_ec else None)))
            )(tb, ep, ev, em, ecb)
            pe1 = [e for e in jp1.jaxpr.eqns if e.primitive.name == "pallas_call"]
            assert len(pe1) == 1
            res1 = tl.lower_jaxpr_to_triton_module(pe1[0].params["jaxpr"], pe1[0].params["grid_mapping"], "cuda", 89, ctx)
            txt1 = str(res1.module)
            assert "tt.load" in txt1 and "tt.store" in txt1

            jp2 = jax.make_jaxpr(
                jax.vmap(lambda t, s, r, c: PB.discover_threat_grid_pallas(t, s, r, edge_code=(c if use_ec else None)))
            )(tb, sb, rtu, ecb)
            pe2 = [e for e in jp2.jaxpr.eqns if e.primitive.name == "pallas_call"]
            assert len(pe2) == 1
            res2 = tl.lower_jaxpr_to_triton_module(pe2[0].params["jaxpr"], pe2[0].params["grid_mapping"], "cuda", 89, ctx)
            txt2 = str(res2.module)
            assert "tt.load" in txt2 and "tt.store" in txt2
    finally:
        PB._INTERPRET, PB._ENV_BRUTAL = old_interp, old_en


def test_extended_ai_gcond_bitexact():
    """Verify gcond-gated extended AI planners match ungated nogate() outputs bit-for-bit."""
    from jaxcom.mechanics.batching import nogate

    env = JaxComEnv(height=12, width=12, units_per_team=4)
    rules = load_openxcom_rules()
    base = EnvParams(rules=rules)
    kw = {f: True for f in base.__dataclass_fields__ if f.startswith("enable_") and f not in ("enable_multi_storey", "enable_elevation", "enable_ai_blaster_waypoint_limit")}
    kw["world_shade"] = 12
    kw["asymmetric_mode"] = True
    params = base.replace(**kw)

    keys = jax.random.split(jax.random.PRNGKey(7), 4)
    _, st = jax.jit(jax.vmap(lambda k: env.reset(k, params)))(keys)
    # Mix active & inactive conditions across the 4 envs
    st = st.replace(
        visible=st.visible.at[0].set(True).at[1].set(False),
        unit_he_grenades=st.unit_he_grenades.at[0, 0].set(2).at[1, 0].set(0),
        unit_flares=st.unit_flares.at[0, 0].set(2).at[1, 0].set(0),
        unit_smoke_grenades=st.unit_smoke_grenades.at[0, 0].set(2).at[1, 0].set(0),
        unit_prox_mines=st.unit_prox_mines.at[0, 0].set(2).at[1, 0].set(0),
        ground_grenade_timer=st.ground_grenade_timer.at[0, st.unit_pos[0, 0, 0], st.unit_pos[0, 0, 1]].set(jnp.int8(1)),
        last_seen_enemy=st.last_seen_enemy.at[0, 0, 5, 5].set(jnp.float32(0.8)),
    )
    uids = jnp.zeros((4,), dtype=jnp.int32)

    for fn in (
        brutal_ai_c4_breach_target,
        brutal_ai_best_grenade_tile,
        brutal_ai_throw_tile_action,
        brutal_ai_grenade_throwback_action,
        brutal_ai_blaster_tile_target,
        brutal_ai_blind_fire_tile,
    ):
        gated = jax.jit(jax.vmap(lambda s, u: fn(env, s, params, u)))(st, uids)
        with nogate():
            ungated = jax.jit(jax.vmap(lambda s, u: fn(env, s, params, u)))(st, uids)
        for a, b in zip(jax.tree_util.tree_leaves(gated), jax.tree_util.tree_leaves(ungated)):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b), err_msg=f"Mismatch in {fn.__name__}")
