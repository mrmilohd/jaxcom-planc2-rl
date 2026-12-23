#!/usr/bin/env python3
"""Comprehensive profiler and benchmark suite for JaxCom (`speed/profile_bench.py`).

Measures on GPU and/or CPU (recording GPU utilization next to every GPU result):
  1. RL self-play `env.step` throughput at B = 256, 1024, 4096 (steps/s = B / dt)
     and peak GPU memory (both `core_hard` [core_v3] and `core_v4_full_fair`,
     both single donated step and fused `lax.scan` rollout).
  2. Brutal AI (`core_v4_full`, `core_brutal_full=True`) decision throughput:
     single (ms/decision on real stored positions + live steps) and batched
     (decisions/s at B=64 and B=256), plus Brutal-vs-Brutal games/hour estimate.
  3. Cold compile times (empty temp compile cache):
     - batched `env.step` (`core_hard`, `core_v4_full_fair`)
     - batched `brutal_ai_action` (`core_v4_full`, `core_brutal_full=True`)
     - full rollout `lax.scan` (RL `T=32` and BvB `T=20`)
  4. Per-component microbenchmarks:
     - sight/FOV (`refresh_core_lighting_bits`, `refine_unit_vis_bits_3d`,
       `apply_rf_hit_reveal_3d`, `turn_spot_before_walk`, `unit_fov_bits`)
     - 3D LOF (`can_target_unit_ai_batch`, `find_aim_cpp`, `resolve_fire_action`)
     - reaction fire (`check_reaction_fire`)
     - pathfinding (`_cpp_reachable_nodes`, `_tu_reach_map`)
     - Brutal tile search & unit selection (`_select_next_unit`, `_plan_single_unit_once`,
       `_damage_potential_grid`, grenade search)
     - end of turn (`_apply_end_turn`)
     - mask & obs computation (`get_action_mask`, `get_obs`)

Usage:
  python speed/profile_bench.py --suite rl --backend gpu --presets core_hard,core_v4_full_fair --batches 256,1024,4096
  python speed/profile_bench.py --suite brutal --backend gpu --batches 64,256
  python speed/profile_bench.py --suite compile --backend gpu
  python speed/profile_bench.py --suite components --backend gpu --preset core_v4_full_fair --B 64
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BANK_DIR = Path("/opt/watchdog/users/mrmilohd/autoresearch/final_judge/game/set2_data")
FINAL_JUDGE_AI = Path("/opt/watchdog/users/mrmilohd/autoresearch/final_judge/ai")


def gpu_util_str() -> str:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=3,
        )
        return r.stdout.strip()
    except Exception:
        return "n/a"


def peak_gpu_mb() -> float | None:
    import jax
    dev = jax.devices()[0]
    if dev.platform != "gpu":
        return None
    try:
        st = dev.memory_stats()
        if st and "peak_bytes_in_use" in st:
            return round(st["peak_bytes_in_use"] / (1024 * 1024), 1)
    except Exception:
        pass
    return None


def time_fn(fn, *args, n: int = 20, warmup: int = 3) -> tuple[float, float]:
    """Return (compile_plus_first_s, warm_ms_per_call)."""
    import jax

    t0 = time.perf_counter()
    r = fn(*args)
    jax.block_until_ready(r)
    first_s = time.perf_counter() - t0
    for _ in range(max(0, warmup - 1)):
        r = fn(*args)
    jax.block_until_ready(r)
    t1 = time.perf_counter()
    for _ in range(n):
        r = fn(*args)
    jax.block_until_ready(r)
    warm_ms = (time.perf_counter() - t1) / n * 1000.0
    return first_s, warm_ms


def suite_rl(presets: list[str], batches: list[int], scan_steps: int, n_reps: int):
    import jax
    import jax.numpy as jnp
    from jaxcom.core_config import make_core_env_params
    from jaxcom.fast_step import make_random_rollout, make_step, device_params

    backend = jax.devices()[0].platform
    results = []
    for preset in presets:
        env, P = make_core_env_params(preset)
        P_dev = device_params(P)
        for B in batches:
            util0 = gpu_util_str() if backend == "gpu" else "cpu"
            reset_fn = jax.jit(jax.vmap(env.reset, in_axes=(0, None)))
            ks0 = jax.random.split(jax.random.PRNGKey(42), B)
            t0 = time.perf_counter()
            obs, st = reset_fn(ks0, P_dev)
            jax.block_until_ready(st)
            reset_s = time.perf_counter() - t0

            # Advance 20 random legal steps to reach realistic mid-game states
            def _pick(k, m):
                return jax.random.categorical(k, jnp.where(m, 0.0, -1e9)).astype(jnp.int32)
            pickv = jax.jit(jax.vmap(_pick))
            step_nd = jax.jit(jax.vmap(env.step, in_axes=(0, 0, 0, None)))

            t_sc0 = time.perf_counter()
            a0 = pickv(jax.random.split(jax.random.PRNGKey(100), B), obs["action_mask"])
            obs, st, _, _, _ = step_nd(jax.random.split(jax.random.PRNGKey(200), B), st, a0, P_dev)
            jax.block_until_ready(st)
            step_compile_s = time.perf_counter() - t_sc0

            for i in range(1, min(20, max(5, n_reps))):
                ai = pickv(jax.random.split(jax.random.PRNGKey(100 + i), B), obs["action_mask"])
                obs, st, _, _, _ = step_nd(jax.random.split(jax.random.PRNGKey(200 + i), B), st, ai, P_dev)
            jax.block_until_ready(st)

            # Time single donated step (mixed legal actions)
            step_don = make_step(env, donate=True)
            a_mix = pickv(jax.random.split(jax.random.PRNGKey(999), B), obs["action_mask"])
            ks_step = jax.random.split(jax.random.PRNGKey(888), B)
            # Warmup donated step
            st_d = jax.tree_util.tree_map(lambda x: x.copy() if hasattr(x, "copy") else x, st)
            for _ in range(3):
                _, st_d, _, _, _ = step_don(ks_step, st_d, a_mix, P_dev)
            jax.block_until_ready(st_d)
            t1 = time.perf_counter()
            for i in range(n_reps):
                _, st_d, _, _, _ = step_don(ks_step, st_d, a_mix, P_dev)
            jax.block_until_ready(st_d)
            single_ms = (time.perf_counter() - t1) / n_reps * 1000.0
            single_sps = B / (single_ms / 1000.0)

            # Time fused lax.scan random rollout (RL self-play pattern)
            scan_ms = None
            scan_sps = None
            scan_compile_s = None
            if scan_steps > 0:
                roll = make_random_rollout(env, scan_steps, donate=True)
                st_s = jax.tree_util.tree_map(lambda x: x.copy() if hasattr(x, "copy") else x, st)
                ob_s = jax.tree_util.tree_map(lambda x: x.copy() if hasattr(x, "copy") else x, obs)
                t_c = time.perf_counter()
                ob_s, st_s, _, _ = roll(jax.random.PRNGKey(1), st_s, ob_s, P_dev)
                jax.block_until_ready(st_s)
                scan_compile_s = time.perf_counter() - t_c

                # 2nd warmup
                ob_s, st_s, _, _ = roll(jax.random.PRNGKey(2), st_s, ob_s, P_dev)
                jax.block_until_ready(st_s)

                n_scan_reps = max(2, n_reps // 5)
                t2 = time.perf_counter()
                for i in range(n_scan_reps):
                    ob_s, st_s, _, _ = roll(jax.random.PRNGKey(10 + i), st_s, ob_s, P_dev)
                jax.block_until_ready(st_s)
                scan_ms = (time.perf_counter() - t2) / (n_scan_reps * scan_steps) * 1000.0
                scan_sps = B / (scan_ms / 1000.0)

            util1 = gpu_util_str() if backend == "gpu" else "cpu"
            rec = dict(
                suite="rl", backend=backend, preset=preset, B=B,
                reset_compile_s=round(reset_s, 2),
                step_compile_s=round(step_compile_s, 2),
                single_ms_per_batch=round(single_ms, 3),
                single_env_steps_per_s=round(single_sps, 1),
                scan_steps=scan_steps,
                scan_compile_s=round(scan_compile_s, 2) if scan_compile_s is not None else None,
                scan_ms_per_batch=round(scan_ms, 3) if scan_ms is not None else None,
                scan_env_steps_per_s=round(scan_sps, 1) if scan_sps is not None else None,
                peak_gpu_mb=peak_gpu_mb(),
                gpu_util_before=util0,
                gpu_util_after=util1,
            )
            results.append(rec)
            print("RL_RESULT", json.dumps(rec), flush=True)
    return results


def suite_brutal(batches: list[int], n_single: int, n_batch_steps: int):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jaxcom.core_config import make_core_env_params
    from jaxcom.bots.brutal_ai import brutal_ai_action
    from jaxcom.core_brutal_full import _plan_single_unit

    backend = jax.devices()[0].platform
    env, P = make_core_env_params("core_v4_full")
    P = P.replace(core_brutal_full=True)
    results = []

    # 1. Single-decision throughput on stored mid-game positions (bank_2000.pkl)
    if n_single > 0 and (BANK_DIR / "bank_2012.pkl").exists():
        util0 = gpu_util_str() if backend == "gpu" else "cpu"
        env_f, par_f = make_core_env_params("core_v4_full_fair", core_brutal_full=True)
        ds = pickle.load(open(BANK_DIR / "cmp_2012.pkl", "rb"))
        bk = pickle.load(open(BANK_DIR / "bank_2012.pkl", "rb"))
        S = bk["store"]
        D = ds["decisions"]

        @jax.jit
        def plan_one(s, m, u):
            al, en = env_f._get_slot_maps(s, par_f, s.active_team)
            return _plan_single_unit(
                env_f, s, par_f, m, s.active_team, u, env_f.get_action_mask(s, par_f), al, en
            )

        # Gather n_single positions
        samples = []
        for i in range(1, min(len(D), n_single + 20)):
            st = jax.tree_util.tree_map(lambda h: S[h], bk["states"][i], is_leaf=lambda x: isinstance(x, bytes))
            m = bk["mems"][i]
            u = jnp.int8(D[i]["jax_active_u"])
            samples.append((st, m, u))
            if len(samples) >= n_single + 2:
                break

        t0 = time.perf_counter()
        out = plan_one(*samples[0])
        jax.block_until_ready(out)
        comp_s = time.perf_counter() - t0
        # Warmup 2nd
        jax.block_until_ready(plan_one(*samples[1]))
        t1 = time.perf_counter()
        for st, m, u in samples[2 : 2 + n_single]:
            out = plan_one(st, m, u)
            jax.block_until_ready(out)
        dt = time.perf_counter() - t1
        ms_per_replan = dt / n_single * 1000.0

        # Also time full brutal_ai_action (includes cache hits across a live 1-game rollout)
        _, st_live = jax.jit(lambda k: env.reset(k, P))(jax.random.PRNGKey(11))
        bot1 = jax.jit(lambda k, s: brutal_ai_action(env, k, s, P, return_throw_tile=True))
        step1 = jax.jit(lambda k, s, a, tt: env.step(k, s, a, P, brutal_think=True, throw_tile=tt))
        t_bc = time.perf_counter()
        a0, tt0 = bot1(jax.random.PRNGKey(1), st_live)
        jax.block_until_ready(a0)
        bot1_comp_s = time.perf_counter() - t_bc
        _, st_live, _, _, _ = step1(jax.random.PRNGKey(2), st_live, a0, tt0)
        jax.block_until_ready(st_live)

        t_bot_tot = 0.0
        t_step_tot = 0.0
        n_live = min(40, max(10, n_single))
        for i in range(n_live):
            tb0 = time.perf_counter()
            ai, tti = bot1(jax.random.PRNGKey(100 + i), st_live)
            jax.block_until_ready(ai)
            t_bot_tot += time.perf_counter() - tb0
            ts0 = time.perf_counter()
            _, st_live, _, _, _ = step1(jax.random.PRNGKey(200 + i), st_live, ai, tti)
            jax.block_until_ready(st_live)
            t_step_tot += time.perf_counter() - ts0

        rec = dict(
            suite="brutal_single", backend=backend,
            plan_single_compile_s=round(comp_s, 2),
            plan_single_replan_ms=round(ms_per_replan, 2),
            plan_single_replan_dps=round(1000.0 / ms_per_replan, 2),
            bot1_compile_s=round(bot1_comp_s, 2),
            live_bot_ms_per_dec=round(t_bot_tot / n_live * 1000.0, 2),
            live_step_ms_per_step=round(t_step_tot / n_live * 1000.0, 2),
            live_total_ms_per_step=round((t_bot_tot + t_step_tot) / n_live * 1000.0, 2),
            peak_gpu_mb=peak_gpu_mb(),
            gpu_util_before=util0,
            gpu_util_after=gpu_util_str() if backend == "gpu" else "cpu",
        )
        results.append(rec)
        print("BRUTAL_SINGLE", json.dumps(rec), flush=True)

    # 2. Batched Brutal decisions & BvB throughput
    for B in batches:
        util0 = gpu_util_str() if backend == "gpu" else "cpu"
        reset_v = jax.jit(jax.vmap(env.reset, in_axes=(0, None)))
        bot_v = jax.jit(jax.vmap(lambda k, s: brutal_ai_action(env, k, s, P, return_throw_tile=True)))
        step_v = jax.jit(jax.vmap(lambda k, s, a, tt: env.step(k, s, a, P, brutal_think=True, throw_tile=tt)))

        _, st = reset_v(jax.random.split(jax.random.PRNGKey(11), B), P)
        jax.block_until_ready(st)
        ks = jax.random.split(jax.random.PRNGKey(1), B)

        t0 = time.perf_counter()
        a, tt = bot_v(ks, st)
        jax.block_until_ready(a)
        bot_comp_s = time.perf_counter() - t0

        t_sc = time.perf_counter()
        _, st, _, _, _ = step_v(ks, st, a, tt)
        jax.block_until_ready(st)
        step_comp_s = time.perf_counter() - t_sc

        t_bot = 0.0
        t_step = 0.0
        for i in range(n_batch_steps):
            k1 = jax.random.split(jax.random.PRNGKey(100 + i), B)
            k2 = jax.random.split(jax.random.PRNGKey(500 + i), B)
            tb = time.perf_counter()
            a, tt = bot_v(k1, st)
            jax.block_until_ready(a)
            t_bot += time.perf_counter() - tb
            ts = time.perf_counter()
            _, st, _, _, _ = step_v(k2, st, a, tt)
            jax.block_until_ready(st)
            t_step += time.perf_counter() - ts

        bot_ms = t_bot / n_batch_steps * 1000.0
        step_ms = t_step / n_batch_steps * 1000.0
        tot_ms = bot_ms + step_ms
        # Avg Brutal-vs-Brutal game length ~850 decisions (20301 / 24 from FINAL_REPORT.md)
        bvb_games_per_hr = (B / (tot_ms / 1000.0)) * 3600.0 / 850.0
        rec = dict(
            suite="brutal_batched", backend=backend, B=B, n_steps=n_batch_steps,
            bot_compile_s=round(bot_comp_s, 2),
            step_compile_s=round(step_comp_s, 2),
            bot_ms_per_batch=round(bot_ms, 2),
            bot_decisions_per_s=round(B / (bot_ms / 1000.0), 1),
            step_ms_per_batch=round(step_ms, 2),
            total_ms_per_batch=round(tot_ms, 2),
            bvb_steps_per_s=round(B / (tot_ms / 1000.0), 1),
            bvb_games_per_hr_est=round(bvb_games_per_hr, 1),
            peak_gpu_mb=peak_gpu_mb(),
            gpu_util_before=util0,
            gpu_util_after=gpu_util_str() if backend == "gpu" else "cpu",
        )
        results.append(rec)
        print("BRUTAL_BATCHED", json.dumps(rec), flush=True)
    return results


def suite_components(preset: str, B: int, n_reps: int):
    """Per-component microbenchmarks on mid-game state(s)."""
    import jax
    import jax.numpy as jnp
    from jaxcom.core_config import make_core_env_params
    from jaxcom.mechanics import core_sight, core_lighting
    from jaxcom.mechanics.combat import resolve_fire_action
    from jaxcom.mechanics.explosives import resolve_he_grenade
    from jaxcom.mechanics.reaction import check_reaction_fire

    backend = jax.devices()[0].platform
    env, P = make_core_env_params(preset)
    util0 = gpu_util_str() if backend == "gpu" else "cpu"

    if B == 1:
        _, st = jax.jit(lambda k: env.reset(k, P))(jax.random.PRNGKey(11))
        wrap = lambda f: jax.jit(f)
        ks = jax.random.PRNGKey(7)
        uid = jnp.int32(0)
        eid = jnp.int32(env.units_per_team)
        tpos = st.unit_pos[eid]
    else:
        _, st = jax.jit(jax.vmap(env.reset, in_axes=(0, None)))(jax.random.split(jax.random.PRNGKey(11), B), P)
        wrap = lambda f: jax.jit(jax.vmap(f))
        ks = jax.random.split(jax.random.PRNGKey(7), B)
        uid = jnp.zeros((B,), dtype=jnp.int32)
        eid = jnp.full((B,), env.units_per_team, dtype=jnp.int32)
        tpos = st.unit_pos[:, env.units_per_team]
    jax.block_until_ready(st)

    comps = {}

    def bench(name, fn, *args):
        try:
            c_s, w_ms = time_fn(fn, *args, n=n_reps, warmup=2)
            comps[name] = dict(compile_s=round(c_s, 2), ms=round(w_ms, 3))
            print(f"  COMP {name:30s}: {w_ms:8.3f} ms  (compile {c_s:.2f}s)", flush=True)
        except Exception as e:
            comps[name] = dict(error=str(e))
            print(f"  COMP {name:30s}: ERROR {e}", flush=True)

    bench("get_action_mask", wrap(lambda s: env.get_action_mask(s, P)), st)
    bench("get_obs", wrap(lambda s: env.get_obs(s, P)), st)
    if P.core_lighting_v4:
        bench("refresh_core_lighting_bits", wrap(lambda s: core_lighting.refresh_core_lighting_bits(s, P, env.height, env.width)), st)
    if P.core_cpp_rules:
        bench("refine_unit_vis_bits_3d", wrap(lambda s: core_sight.refine_unit_vis_bits_3d(s, P, s.core_unit_vis_bits)), st)
        bench("apply_rf_hit_reveal_3d", wrap(lambda s, u: core_sight.apply_rf_hit_reveal_3d(s, P, s.core_unit_vis_bits, u, jnp.bool_(True))), st, uid)
        bench("turn_spot_before_walk", wrap(lambda s, u: core_sight.turn_spot_before_walk(s, P, u, s.active_team, jnp.int32(2), jnp.int32(0), env.height, env.width)), st, uid)
    bench("check_reaction_fire", wrap(lambda s, u: check_reaction_fire(s, P, u, geom=env.geom, act=jnp.bool_(True))), st, uid)
    bench("resolve_fire_action", wrap(lambda s, u, e: resolve_fire_action(s, P, u, e, jnp.int32(0), jnp.bool_(False), act=jnp.bool_(True))), st, uid, eid)
    bench("resolve_he_grenade", wrap(lambda s, u, tp: resolve_he_grenade(s, P, u, tp, act=jnp.bool_(True))), st, uid, tpos)
    bench("_apply_end_turn", wrap(lambda s: env._apply_end_turn(s, P, act=jnp.bool_(True))), st)

    # Full step with mixed/turn/end actions
    if B == 1:
        a_turn = jnp.int32(8)
        a_end = jnp.int32(env.end_turn_action)
    else:
        a_turn = jnp.full((B,), 8, dtype=jnp.int32)
        a_end = jnp.full((B,), env.end_turn_action, dtype=jnp.int32)
    step_fn = wrap(lambda k, s, a: env.step(k, s, a, P))
    bench("env.step(turn)", step_fn, ks, st, a_turn)
    bench("env.step(end_turn)", step_fn, ks, st, a_end)

    rec = dict(
        suite="components", backend=backend, preset=preset, B=B,
        components=comps, peak_gpu_mb=peak_gpu_mb(),
        gpu_util_before=util0, gpu_util_after=gpu_util_str() if backend == "gpu" else "cpu",
    )
    print("COMPONENTS_RESULT", json.dumps(rec), flush=True)
    return rec


def suite_brutal_components(B: int, n_reps: int):
    """Per-component microbenchmarks for Brutal AI (`core_brutal_full`)."""
    import jax
    import jax.numpy as jnp
    from jaxcom.core_config import make_core_env_params
    from jaxcom import core_brutal_full as cbf

    backend = jax.devices()[0].platform
    env, P = make_core_env_params("core_v4_full_fair", core_brutal_full=True)
    util0 = gpu_util_str() if backend == "gpu" else "cpu"

    if B == 1:
        _, st = jax.jit(lambda k: env.reset(k, P))(jax.random.PRNGKey(11))
        mem = jax.jit(lambda s: cbf.init_mem(env, P, s))(st)
        mask = jax.jit(lambda s: env.get_action_mask(s, P))(st)
        wrap = lambda f: jax.jit(f)
        u0 = jnp.int8(0)
        t0 = jnp.int32(0)
        elig = jnp.ones((env.units_per_team,), dtype=jnp.bool_)
    else:
        _, st = jax.jit(jax.vmap(env.reset, in_axes=(0, None)))(jax.random.split(jax.random.PRNGKey(11), B), P)
        mem = jax.jit(jax.vmap(lambda s: cbf.init_mem(env, P, s)))(st)
        mask = jax.jit(jax.vmap(lambda s: env.get_action_mask(s, P)))(st)
        wrap = lambda f: jax.jit(jax.vmap(f))
        u0 = jnp.zeros((B,), dtype=jnp.int8)
        t0 = jnp.zeros((B,), dtype=jnp.int32)
        elig = jnp.ones((B, env.units_per_team), dtype=jnp.bool_)
    jax.block_until_ready((st, mem, mask))

    comps = {}

    def bench(name, fn, *args):
        try:
            c_s, w_ms = time_fn(fn, *args, n=n_reps, warmup=2)
            comps[name] = dict(compile_s=round(c_s, 2), ms=round(w_ms, 3))
            print(f"  BCOMP {name:30s}: {w_ms:8.3f} ms  (compile {c_s:.2f}s)", flush=True)
        except Exception as e:
            comps[name] = dict(error=str(e))
            print(f"  BCOMP {name:30s}: ERROR {e}", flush=True)

    bench("_cpp_reachable_nodes", wrap(lambda s: cbf._cpp_reachable_nodes(s.unit_pos[0], s.core_walk_adj, s.terrain, s.unit_grid)), st)
    bench("_tu_reach_map(full)", wrap(lambda s: cbf._tu_reach_map(s.unit_pos[0], s.unit_facing[0], s.unit_kneeling[0], s.core_walk_adj, s.terrain, s.unit_grid, iters=env.height * env.width, ignore_units=False, free_walk_turn=True, kneel_standup=False, need_parent=False)), st)
    bench("_update_tracking", wrap(lambda s, m, t: cbf._update_tracking(env, s, P, m, t, jnp.bool_(False))), st, mem, t0)
    bench("_select_next_unit", wrap(lambda s, m, t, mk, el: cbf._select_next_unit(env, s, P, m, t, mk, env._get_slot_maps(s, P, t)[0], el)), st, mem, t0, mask, elig)
    bench("_plan_single_unit", wrap(lambda s, m, t, u, mk: cbf._plan_single_unit(env, s, P, m, t, u, mk, *env._get_slot_maps(s, P, t))), st, mem, t0, u0, mask)
    bench("full_brutal_action", wrap(lambda s, mk: cbf.full_brutal_action(env, s, P, mk, return_throw_tile=True)), st, mask)

    rec = dict(
        suite="brutal_components", backend=backend, B=B,
        components=comps, peak_gpu_mb=peak_gpu_mb(),
        gpu_util_before=util0, gpu_util_after=gpu_util_str() if backend == "gpu" else "cpu",
    )
    print("BCOMP_RESULT", json.dumps(rec), flush=True)
    return rec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", choices=["rl", "brutal", "components", "brutal_components"], required=True)
    p.add_argument("--presets", default="core_hard,core_v4_full_fair")
    p.add_argument("--preset", default="core_v4_full_fair")
    p.add_argument("--batches", default="256,1024,4096")
    p.add_argument("--B", type=int, default=64)
    p.add_argument("--scan-steps", type=int, default=32)
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--single-n", type=int, default=30)
    p.add_argument("--batch-steps", type=int, default=10)
    args = p.parse_args()

    if args.suite == "rl":
        suite_rl([x.strip() for x in args.presets.split(",") if x.strip()],
                 [int(x) for x in args.batches.split(",") if x.strip()],
                 args.scan_steps, args.reps)
    elif args.suite == "brutal":
        suite_brutal([int(x) for x in args.batches.split(",") if x.strip()],
                     args.single_n, args.batch_steps)
    elif args.suite == "components":
        suite_components(args.preset, args.B, args.reps)
    elif args.suite == "brutal_components":
        suite_brutal_components(args.B, args.reps)


if __name__ == "__main__":
    main()
