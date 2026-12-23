"""Bit-exactness unit tests for R5.2 (Brutal AI alive-unit compaction + shared LOS deduplication)."""

from __future__ import annotations

import os
import jax
import jax.numpy as jnp
import numpy as np

from jaxcom.env import JaxComEnv
from jaxcom.rules import load_openxcom_rules
from jaxcom.state import EnvParams
from jaxcom.bots.brutal_ai import brutal_ai_action, _union_window_mask


def _make_full_params(all_v: bool = True) -> EnvParams:
    base = EnvParams(rules=load_openxcom_rules())
    kw = {}
    for f in base.__dataclass_fields__:
        if f.startswith("enable_"):
            if f in ("enable_multi_storey", "enable_elevation", "enable_ai_blaster_waypoint_limit"):
                kw[f] = False
            elif f.startswith("enable_brutal_ai_v"):
                kw[f] = True if all_v else (f == "enable_brutal_ai_v11")
            else:
                kw[f] = True
    kw["world_shade"] = 12
    kw["asymmetric_mode"] = True
    return base.replace(**kw)


def _make_diverse_states(env: JaxComEnv, params: EnvParams, batch_size: int = 6):
    """Build a diverse batch of full-game states with corpses, smoke, live grenades,
    2x2 units, exposed/hidden units, dead/panicked/0-TU units, and both teams."""
    keys = jax.random.split(jax.random.PRNGKey(42), batch_size)
    _, states = jax.jit(jax.vmap(lambda k: env.reset(k, params)))(keys)

    # Inject diverse combat conditions across the batch
    h, w = env.height, env.width
    n = env.units_per_team
    n_tot = 2 * n

    # Smoke, live grenades, corpses, panicked, 0-TU, Team 0/1, done, tile (0,0) unit
    smoke = states.smoke
    smoke = smoke.at[:, 2:6, 2:6].set(jnp.int8(9))
    smoke = smoke.at[:, h // 2 - 2 : h // 2 + 2, w // 2 - 2 : w // 2 + 2].set(jnp.int8(6))

    gtimer = states.ground_grenade_timer
    gtimer = gtimer.at[0, 3, 3].set(jnp.int8(1))
    gtimer = gtimer.at[1, h // 2, w // 2].set(jnp.int8(0))

    # Reveal parts of map so enemies are visible in most envs, invisible in env 2
    vis = states.visible
    vis = vis.at[0].set(True)
    vis = vis.at[1].set(True)
    vis = vis.at[2].set(False)  # 0 visible enemies case!
    vis = vis.at[3].set(True)
    vis = vis.at[4].set(True)
    vis = vis.at[5].set(True)

    # Active team mix (Team 0 and Team 1)
    active_team = jnp.array([0, 1, 0, 1, 0, 1], dtype=jnp.int32)[:batch_size]

    # Unit positions: place env 0 unit 0 at (0, 0) to test tile-0 scatter edge case!
    upos = states.unit_pos
    upos = upos.at[0, 0].set(jnp.array([0, 0], dtype=jnp.int32))
    # Bring enemies closer in envs 0, 1, 3, 4 so LOS & 7x7 windows overlap heavily
    upos = upos.at[0, n : n + 2].set(jnp.array([[3, 4], [5, 2]], dtype=jnp.int32))
    upos = upos.at[1, 0:2].set(jnp.array([[4, 4], [6, 5]], dtype=jnp.int32))
    upos = upos.at[1, n : n + 2].set(jnp.array([[5, 6], [7, 5]], dtype=jnp.int32))

    # Corpses (alive=False, unconscious=False, hp=0), panicked, 0-TU, all-dead env 5
    ualive = states.unit_alive
    uhp = states.unit_hp
    upan = states.unit_panicked
    utu = states.unit_tu
    udone = states.done
    ulrg = states.unit_is_large

    # Env 0: 1 corpse on ally side, 1 panicked, 1 0-TU
    ualive = ualive.at[0, 1].set(False)
    uhp = uhp.at[0, 1].set(jnp.int32(0))
    upan = upan.at[0, 2].set(True)
    utu = utu.at[0, 3].set(jnp.int32(0))
    # Env 1: 2x2 enemy + corpse
    ulrg = ulrg.at[1, 0].set(True)
    ualive = ualive.at[1, n + 2].set(False)
    uhp = uhp.at[1, n + 2].set(jnp.int32(0))
    # Env 4: done=True
    udone = udone.at[4].set(True)
    # Env 5: all active team units dead (0 active units)
    ualive = ualive.at[5, n:].set(False)

    # Clear terrain at (0,0) so unit 0 is on open tile
    terr = states.terrain.at[0, 0, 0].set(jnp.uint8(0))

    return states.replace(
        terrain=terr,
        smoke=smoke,
        ground_grenade_timer=gtimer,
        visible=vis,
        active_team=active_team,
        unit_pos=upos,
        unit_alive=ualive,
        unit_hp=uhp,
        unit_panicked=upan,
        unit_tu=utu,
        unit_is_large=ulrg,
        done=udone,
    )


def _run_mode(env, states, params, dedup: str, compact: str, omniscient: bool):
    old_d = os.environ.get("JAXCOM_BOT_LOS_DEDUP")
    old_c = os.environ.get("JAXCOM_BOT_COMPACT")
    try:
        os.environ["JAXCOM_BOT_LOS_DEDUP"] = dedup
        os.environ["JAXCOM_BOT_COMPACT"] = compact
        keys = jax.random.split(jax.random.PRNGKey(123), states.done.shape[0])
        fn_v = jax.jit(
            jax.vmap(lambda k, s: brutal_ai_action(env, k, s, params, omniscient=omniscient))
        )
        v_acts = np.asarray(fn_v(keys, states))
        return v_acts
    finally:
        if old_d is None:
            os.environ.pop("JAXCOM_BOT_LOS_DEDUP", None)
        else:
            os.environ["JAXCOM_BOT_LOS_DEDUP"] = old_d
        if old_c is None:
            os.environ.pop("JAXCOM_BOT_COMPACT", None)
        else:
            os.environ["JAXCOM_BOT_COMPACT"] = old_c


def test_union_window_mask_exact():
    pos = jnp.array([[0, 0], [5, 7], [15, 15], [3, 3]], dtype=jnp.int32)
    act = jnp.array([True, False, True, True], dtype=jnp.bool_)
    h, w, rad = 16, 16, 3
    got = np.asarray(_union_window_mask(pos, act, h, w, rad))
    exp = np.zeros((h, w), dtype=bool)
    for p, a in zip(np.asarray(pos), np.asarray(act)):
        if a:
            for dy in range(-rad, rad + 1):
                for dx in range(-rad, rad + 1):
                    y = max(0, min(h - 1, int(p[0]) + dy))
                    x = max(0, min(w - 1, int(p[1]) + dx))
                    exp[y, x] = True
    np.testing.assert_array_equal(got, exp)


def test_brutal_ai_r52_bitexact_table_and_dda():
    # Test both geometry paths: use_table=True (12x12) and use_table=False DDA (24x24),
    # plus unbatched vs vmapped parity on 12x12.
    for (h, w, n, all_v) in [(12, 12, 4, True), (24, 24, 4, True)]:
        env = JaxComEnv(height=h, width=w, units_per_team=n)
        params = _make_full_params(all_v=all_v)
        states = _make_diverse_states(env, params, batch_size=6)

        ref_v = _run_mode(env, states, params, dedup="0", compact="0", omniscient=False)
        opt_v = _run_mode(env, states, params, dedup="1", compact="1", omniscient=False)
        np.testing.assert_array_equal(
            opt_v, ref_v,
            err_msg=f"vmapped mismatch at {h}x{w}: opt={opt_v} ref={ref_v}",
        )
        if h == 12:
            # Also verify unbatched path matches vmapped exactly
            keys = jax.random.split(jax.random.PRNGKey(123), states.done.shape[0])
            fn_s = jax.jit(lambda k, s: brutal_ai_action(env, k, s, params, omniscient=False))
            for i in (0, 1, 2, 5):
                si = jax.tree_util.tree_map(lambda x: x[i], states)
                assert int(fn_s(keys[i], si)) == int(opt_v[i]), f"unbatched mismatch on env {i}"
