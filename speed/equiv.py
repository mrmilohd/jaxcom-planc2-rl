#!/usr/bin/env python3
"""Bit-exact equivalence gate for JaxCom speed optimizations (`speed/equiv.py`).

Compares the current worktree against frozen `exact_v1` (`../wt_exact_v1`) across:
  1. Batched RL-style rollouts (`core_v4_full_fair` and `core_hard` [=core_v3]):
     every leaf of EnvState, obs, reward, done, action at every step.
  2. Brutal-vs-Brutal rollouts (`core_v4_full`, `core_brutal_full=True`,
     `env.step(..., brutal_think=True, throw_tile=...)`): identical actions,
     throw_tiles, rewards, dones, and every leaf of EnvState at every step.
  3. Brutal decisions on stored positions (paired replay using
     `/opt/watchdog/users/mrmilohd/autoresearch/final_judge/ai` and stored
     banks): 0 changed decisions vs `exact_v1`.
  4. `core_v3` bit-exact reference check (`scripts/core_ref.py check`).
  5. Unit tests (`tests/test_brutal_full.py`, `tests/test_brutal_features.py`,
     `tests/test_cpp_actions.py`, `tests/test_fuse0_endturn.py`).

Notes on exactness & execution:
  - All bit-exact checks run on CPU (deterministic x86 IEEE-754 matching
    `core_v3_ref_hard.npz` and `FINAL_REPORT.md`), where per-game execution
    and `jax.vmap` are verified 100% bit-for-bit identical across all leaves.
  - Because `exact_v1` suffers from `vmap(lax.cond)` explosion in
    `refine_unit_vis_bits_3d`, `exact_v1` reference generation for Check 1
    (`core_v4_full_fair`) and Check 2 runs per-game across up to 8 parallel CPU
    workers (100% bit-identical to `vmap`!) and caches results in
    `speed/.ref_cache/`.
  - Candidate (`wt_speed`) verification runs true `jax.vmap` by default (use
    `--cand-mode pergame` only when testing the unoptimized baseline itself).
  - Use `--gpu-verify` to ALSO run Check 1 & 2 vmapped on GPU and check that
    all integer/bool leaves, actions, throw_tiles and dones are bit-exact vs
    `exact_v1` and float leaves match within 1e-5.

Usage:
  python speed/equiv.py quick                  # ~2-3 min fast iteration gate
  python speed/equiv.py full                   # full acceptance gate (required before commit)
  python speed/equiv.py full --checks 1,2,3    # run subset of checks
  python speed/equiv.py full --recompute-ref   # regenerate exact_v1 cached references
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXACT_TREE = (ROOT.parent / "wt_exact_v1").resolve()
REF_CACHE_DIR = ROOT / "speed" / ".ref_cache"
JAX_CACHE_GPU = ROOT / "speed" / ".jaxcache_gpu"
JAX_CACHE_CPU = ROOT / "speed" / ".jaxcache_cpu"
FINAL_JUDGE_AI = Path("/opt/watchdog/users/mrmilohd/autoresearch/final_judge/ai")
BANK_DIR = Path("/opt/watchdog/users/mrmilohd/autoresearch/final_judge/game/set2_data")
JSONL_DIR = Path("/opt/watchdog/users/mrmilohd/autoresearch/nightdiff/fix/runs/1220_192850/out")
CORE_V3_REF_NPZ = Path("/opt/watchdog/users/mrmilohd/autoresearch/trainspeed/core_v3_ref_hard.npz")

MODE_CFG = {
    "quick": {
        "c1_presets": ["core_v4_full_fair", "core_hard"],
        "c1_B": 16,
        "c1_T": 80,
        "c1_seeds": [11],
        "c2_B": 2,
        "c2_T": 120,
        "c2_seeds": [11],
        "c3_seeds": [2012],
        "c5_tests": [
            "tests/test_fuse0_endturn.py",
            "tests/test_cpp_actions.py",
        ],
    },
    "full": {
        "c1_presets": ["core_v4_full_fair", "core_hard"],
        "c1_B": 64,
        "c1_T": 300,
        "c1_seeds": [11, 22, 33],
        "c2_B": 4,
        "c2_T": 500,
        "c2_seeds": [11, 22],
        "c3_seeds": [2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017],
        "c5_tests": [
            "tests/test_brutal_full.py",
            "tests/test_brutal_features.py",
            "tests/test_cpp_actions.py",
            "tests/test_fuse0_endturn.py",
        ],
    },
}


# ---------------------------------------------------------------------------
# Hashing / serialization helpers
# ---------------------------------------------------------------------------


def _leaf_dual_checksums_single(tree):
    """Unbatched PyTree -> (h1, h2) uint32 (n_leaves,) using raw-bit dual hashing."""
    import jax
    import jax.numpy as jnp

    def _hash_leaf(v):
        v = jnp.asarray(v)
        if v.dtype == jnp.bool_:
            u = v.astype(jnp.uint32)
        elif jnp.issubdtype(v.dtype, jnp.floating):
            if v.dtype == jnp.float32:
                u = jax.lax.bitcast_convert_type(v, jnp.uint32)
            elif v.dtype in (jnp.float16, jnp.bfloat16):
                u = jax.lax.bitcast_convert_type(v, jnp.uint16).astype(jnp.uint32)
            else:
                u = jax.lax.bitcast_convert_type(v.astype(jnp.float32), jnp.uint32)
        else:
            u = v.astype(jnp.uint32)
        u = u.reshape(-1)
        idx = jnp.arange(u.shape[0], dtype=jnp.uint32)
        w1 = (idx * jnp.uint32(2654435761)) | jnp.uint32(1)
        w2 = ((idx + jnp.uint32(17)) * jnp.uint32(2246822519)) | jnp.uint32(1)
        h1 = jnp.sum(u * w1, dtype=jnp.uint32)
        h2 = jnp.sum((u ^ (u >> jnp.uint32(16))) * w2, dtype=jnp.uint32)
        return h1, h2

    leaves = jax.tree_util.tree_leaves(tree)
    hs = [_hash_leaf(x) for x in leaves]
    return jnp.stack([a for a, _ in hs]), jnp.stack([b for _, b in hs])


def _leaf_dual_checksums_batched_fn():
    import jax
    return jax.jit(jax.vmap(_leaf_dual_checksums_single))


def _flatten_meta_and_arrays(tree, prefix: str) -> tuple[dict, dict]:
    import jax
    import numpy as np

    meta = {}
    arrs = {}
    for kp, v in jax.tree_util.tree_flatten_with_path(tree)[0]:
        name = jax.tree_util.keystr(kp)
        a = np.asarray(v)
        meta[name] = [list(a.shape), str(a.dtype)]
        arrs[f"{prefix}{name}"] = a
    return meta, arrs


# ---------------------------------------------------------------------------
# Subprocess worker implementations
# ---------------------------------------------------------------------------


def _worker_c1_slice(preset: str, B: int, T: int, seed: int, b_start: int, b_end: int, exec_mode: str, out_path: str):
    """Run games [b_start, b_end) of Check 1 (preset, B, T, seed) in either 'vmap' or 'pergame' mode."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jaxcom.core_config import make_core_env_params

    env, P = make_core_env_params(preset)
    seed_base = seed * 100000
    ks0_all = jax.random.split(jax.random.PRNGKey(seed), B)
    ks0 = ks0_all[b_start:b_end]
    nb = b_end - b_start

    def _pick(k, m):
        return jax.random.categorical(k, jnp.where(m, 0.0, -1e9)).astype(jnp.int32)

    if exec_mode == "vmap":
        reset_fn = jax.jit(jax.vmap(env.reset, in_axes=(0, None)))
        step_fn = jax.jit(jax.vmap(env.step, in_axes=(0, 0, 0, None)))
        pick_fn = jax.jit(jax.vmap(_pick))
        csum_fn = _leaf_dual_checksums_batched_fn()

        obs, st = reset_fn(ks0, P)
        rsh1, rsh2 = [np.asarray(x) for x in csum_fn(st)]
        roh1, roh2 = [np.asarray(x) for x in csum_fn(obs)]

        A_l, R_l, D_l, SH1_l, SH2_l, OH1_l, OH2_l = [], [], [], [], [], [], []
        for t in range(T):
            ka = jax.random.split(jax.random.PRNGKey(seed_base + 10000 + t), B)[b_start:b_end]
            ks = jax.random.split(jax.random.PRNGKey(seed_base + 50000 + t), B)[b_start:b_end]
            a = pick_fn(ka, obs["action_mask"])
            obs, st, r, d, _ = step_fn(ks, st, a, P)
            sh1, sh2 = csum_fn(st)
            oh1, oh2 = csum_fn(obs)
            A_l.append(np.asarray(a))
            R_l.append(np.asarray(r))
            D_l.append(np.asarray(d))
            SH1_l.append(np.asarray(sh1))
            SH2_l.append(np.asarray(sh2))
            OH1_l.append(np.asarray(oh1))
            OH2_l.append(np.asarray(oh2))

        out = dict(
            reset_sh1=rsh1, reset_sh2=rsh2, reset_oh1=roh1, reset_oh2=roh2,
            actions=np.stack(A_l, axis=0),
            rewards=np.stack(R_l, axis=0),
            dones=np.stack(D_l, axis=0),
            sh1=np.stack(SH1_l, axis=0),
            sh2=np.stack(SH2_l, axis=0),
            oh1=np.stack(OH1_l, axis=0),
            oh2=np.stack(OH2_l, axis=0),
        )
        s_meta, s_arrs = _flatten_meta_and_arrays(st, "final_s")
        o_meta, o_arrs = _flatten_meta_and_arrays(obs, "final_o")
        out.update(s_arrs)
        out.update(o_arrs)
    else:
        # Per-game un-vmapped execution (100% bit-exact identical to vmap on CPU)
        reset1 = jax.jit(lambda k: env.reset(k, P))
        step1 = jax.jit(lambda k, s, a: env.step(k, s, a, P))
        pick1 = jax.jit(_pick)
        csum1 = jax.jit(_leaf_dual_checksums_single)

        # Precompute per-step PRNG keys for the slice
        ka_all = np.asarray(jax.vmap(lambda t: jax.random.split(jax.random.PRNGKey(seed_base + 10000 + t), B)[b_start:b_end])(jnp.arange(T, dtype=jnp.int32)))
        ks_all = np.asarray(jax.vmap(lambda t: jax.random.split(jax.random.PRNGKey(seed_base + 50000 + t), B)[b_start:b_end])(jnp.arange(T, dtype=jnp.int32)))

        rsh1_g, rsh2_g, roh1_g, roh2_g = [], [], [], []
        A_g, R_g, D_g, SH1_g, SH2_g, OH1_g, OH2_g = [], [], [], [], [], [], []
        st_final_l, obs_final_l = [], []

        for bi in range(nb):
            obs, st = reset1(ks0[bi])
            h1, h2 = csum1(st)
            oh1, oh2 = csum1(obs)
            rsh1_g.append(np.asarray(h1))
            rsh2_g.append(np.asarray(h2))
            roh1_g.append(np.asarray(oh1))
            roh2_g.append(np.asarray(oh2))

            Al, Rl, Dl, SH1l, SH2l, OH1l, OH2l = [], [], [], [], [], [], []
            for t in range(T):
                a = pick1(jnp.asarray(ka_all[t, bi]), obs["action_mask"])
                obs, st, r, d, _ = step1(jnp.asarray(ks_all[t, bi]), st, a)
                h1, h2 = csum1(st)
                oh1, oh2 = csum1(obs)
                Al.append(np.asarray(a))
                Rl.append(np.asarray(r))
                Dl.append(np.asarray(d))
                SH1l.append(np.asarray(h1))
                SH2l.append(np.asarray(h2))
                OH1l.append(np.asarray(oh1))
                OH2l.append(np.asarray(oh2))
            A_g.append(np.stack(Al, axis=0))
            R_g.append(np.stack(Rl, axis=0))
            D_g.append(np.stack(Dl, axis=0))
            SH1_g.append(np.stack(SH1l, axis=0))
            SH2_g.append(np.stack(SH2l, axis=0))
            OH1_g.append(np.stack(OH1l, axis=0))
            OH2_g.append(np.stack(OH2l, axis=0))
            st_final_l.append(st)
            obs_final_l.append(obs)

        st_stack = jax.tree_util.tree_map(lambda *xs: np.stack([np.asarray(x) for x in xs], axis=0), *st_final_l)
        obs_stack = jax.tree_util.tree_map(lambda *xs: np.stack([np.asarray(x) for x in xs], axis=0), *obs_final_l)
        out = dict(
            reset_sh1=np.stack(rsh1_g, axis=0),
            reset_sh2=np.stack(rsh2_g, axis=0),
            reset_oh1=np.stack(roh1_g, axis=0),
            reset_oh2=np.stack(roh2_g, axis=0),
            actions=np.stack(A_g, axis=1),
            rewards=np.stack(R_g, axis=1),
            dones=np.stack(D_g, axis=1),
            sh1=np.stack(SH1_g, axis=1),
            sh2=np.stack(SH2_g, axis=1),
            oh1=np.stack(OH1_g, axis=1),
            oh2=np.stack(OH2_g, axis=1),
        )
        s_meta, s_arrs = _flatten_meta_and_arrays(st_stack, "final_s")
        o_meta, o_arrs = _flatten_meta_and_arrays(obs_stack, "final_o")
        out.update(s_arrs)
        out.update(o_arrs)

    meta = {
        "state_leaves": list(s_meta.keys()),
        "state_meta": s_meta,
        "obs_leaves": list(o_meta.keys()),
        "obs_meta": o_meta,
        "dones_total": int(out["dones"].sum()),
    }
    out["__meta_json__"] = np.asarray(json.dumps(meta))
    np.savez(out_path, **out)


def _worker_c2_slice(B: int, T: int, seed: int, b_start: int, b_end: int, exec_mode: str, out_path: str):
    """Run games [b_start, b_end) of Check 2 (Brutal-vs-Brutal, core_brutal_full=True)."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jaxcom.core_config import make_core_env_params
    from jaxcom.bots.brutal_ai import brutal_ai_action

    env, P = make_core_env_params("core_v4_full")
    P = P.replace(core_brutal_full=True)
    ks0 = jax.random.split(jax.random.PRNGKey(seed), B)[b_start:b_end]
    keys0 = jax.random.split(jax.random.PRNGKey(seed * 100 + 3), B)[b_start:b_end]
    nb = b_end - b_start

    def one_game_step(s, kk):
        kk, k1, k2 = jax.random.split(kk, 3)
        a, tt = brutal_ai_action(env, k1, s, P, return_throw_tile=True)
        _, s2, r, d, _ = env.step(k2, s, a, P, brutal_think=True, throw_tile=tt)
        s2 = jax.tree_util.tree_map(
            lambda x, y: jnp.where(s.done, x, y) if hasattr(x, "shape") and x.shape == y.shape else y,
            s,
            s2,
        )
        return s2, kk, a, tt, r, d

    if exec_mode == "vmap":
        reset_fn = jax.jit(jax.vmap(env.reset, in_axes=(0, None)))
        step_fn = jax.jit(jax.vmap(one_game_step))
        csum_fn = _leaf_dual_checksums_batched_fn()

        _, st = reset_fn(ks0, P)
        keys = keys0
        A_l, TT_l, R_l, D_l, SH1_l, SH2_l = [], [], [], [], [], []
        for t in range(T):
            st, keys, a, tt, r, d = step_fn(st, keys)
            sh1, sh2 = csum_fn(st)
            A_l.append(np.asarray(a))
            TT_l.append(np.asarray(tt))
            R_l.append(np.asarray(r))
            D_l.append(np.asarray(d))
            SH1_l.append(np.asarray(sh1))
            SH2_l.append(np.asarray(sh2))

        out = dict(
            actions=np.stack(A_l, axis=0),
            throw_tiles=np.stack(TT_l, axis=0),
            rewards=np.stack(R_l, axis=0),
            dones=np.stack(D_l, axis=0),
            sh1=np.stack(SH1_l, axis=0),
            sh2=np.stack(SH2_l, axis=0),
        )
        s_meta, s_arrs = _flatten_meta_and_arrays(st, "final_s")
        out.update(s_arrs)
    else:
        reset1 = jax.jit(lambda k: env.reset(k, P))
        step1 = jax.jit(one_game_step)
        csum1 = jax.jit(_leaf_dual_checksums_single)

        A_g, TT_g, R_g, D_g, SH1_g, SH2_g = [], [], [], [], [], []
        st_final_l = []
        for bi in range(nb):
            _, st = reset1(ks0[bi])
            kk = keys0[bi]
            Al, TTl, Rl, Dl, SH1l, SH2l = [], [], [], [], [], []
            for t in range(T):
                st, kk, a, tt, r, d = step1(st, kk)
                h1, h2 = csum1(st)
                Al.append(np.asarray(a))
                TTl.append(np.asarray(tt))
                Rl.append(np.asarray(r))
                Dl.append(np.asarray(d))
                SH1l.append(np.asarray(h1))
                SH2l.append(np.asarray(h2))
            A_g.append(np.stack(Al, axis=0))
            TT_g.append(np.stack(TTl, axis=0))
            R_g.append(np.stack(Rl, axis=0))
            D_g.append(np.stack(Dl, axis=0))
            SH1_g.append(np.stack(SH1l, axis=0))
            SH2_g.append(np.stack(SH2l, axis=0))
            st_final_l.append(st)

        st_stack = jax.tree_util.tree_map(lambda *xs: np.stack([np.asarray(x) for x in xs], axis=0), *st_final_l)
        out = dict(
            actions=np.stack(A_g, axis=1),
            throw_tiles=np.stack(TT_g, axis=1),
            rewards=np.stack(R_g, axis=1),
            dones=np.stack(D_g, axis=1),
            sh1=np.stack(SH1_g, axis=1),
            sh2=np.stack(SH2_g, axis=1),
        )
        s_meta, s_arrs = _flatten_meta_and_arrays(st_stack, "final_s")
        out.update(s_arrs)

    meta = {
        "state_leaves": list(s_meta.keys()),
        "state_meta": s_meta,
        "done_games": int(out["final_s.done"].sum()) if "final_s.done" in out else 0,
        "turns_mean": float(out["final_s.turn_count"].mean()) if "final_s.turn_count" in out else 0.0,
    }
    out["__meta_json__"] = np.asarray(json.dumps(meta))
    np.savez(out_path, **out)


def _worker_c3_seed(sd: int, out_path: str):
    """Run Check 3 (stored-position paired replay) for a single seed."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    sys.path.insert(0, str(FINAL_JUDGE_AI / "think"))
    sys.path.insert(0, str(FINAL_JUDGE_AI / "oracle_ai"))
    from dump_positions import positions
    from record_states import decode_action, _reconstruct_travel_target
    from jaxcom.core_config import make_core_env_params
    from jaxcom.core_brutal_full import _plan_single_unit

    env, par = make_core_env_params("core_v4_full_fair", core_brutal_full=True)
    n, k = env.units_per_team, env.actions_per_unit
    STAY = getattr(env, "cpp_stay_slot", -1)

    @jax.jit
    def plan_fn(s, m, u):
        al, en = env._get_slot_maps(s, par, s.active_team)
        a, mo, done = _plan_single_unit(
            env, s, par, m, s.active_team, u, env.get_action_mask(s, par), al, en
        )
        tt = getattr(mo, "plan_throw_tile", None)
        return a, mo.plan_dirs, mo.plan_len, done, (jnp.int32(-1) if tt is None else tt)

    ts = time.perf_counter()
    ds = pickle.load(open(BANK_DIR / f"cmp_{sd}.pkl", "rb"))
    bk = pickle.load(open(BANK_DIR / f"bank_{sd}.pkl", "rb"))
    jpath = JSONL_DIR / f"{sd}.jsonl"
    J = {r["idx"]: r for r in map(json.loads, open(jpath))} if jpath.exists() else None
    P_pos = positions(ds)
    D = ds["decisions"]
    S = bk["store"]

    seed_recs = []
    for i in range(1, len(D)):
        if J is not None:
            if i not in J or J[i]["same_status"] not in ("match", "mismatch"):
                continue
        elif D[i].get("jax_active_u", -1) < 0:
            continue
        st = jax.tree_util.tree_map(
            lambda h: S[h], bk["states"][i], is_leaf=lambda x: isinstance(x, bytes)
        )
        m = bk["mems"][i]
        d = D[i]
        u = d["jax_active_u"]
        t = int(d["state"]["active_team"])
        al, en = d["state"]["ally_ids"], d["state"]["enemy_ids"]
        q = np.array(m.turns_since_seen)
        pt = np.array(P_pos[i]["tss"])
        q[t] = pt[en]
        q[1 - t] = np.where(
            np.array(P_pos[i]["contact"])[al].astype(bool), 0, np.maximum(1, pt[al])
        )
        m = m.replace(turns_since_seen=q.astype(np.int16))
        a, dirs, ln, done, tt = plan_fn(st, m, jnp.int8(u))
        a_i = env.end_turn_action if bool(done) else int(a)
        ln_i = int(ln)
        tt_i = int(tt)
        dirs_np = np.asarray(dirs, dtype=np.int8)
        e = decode_action(a_i, n, k, env.end_turn_action)
        j = dict(
            type=e["action_type"],
            mode=e["mode"],
            target=int(en[e["target_e"]]) if e["target_e"] >= 0 else -1,
            travel_tile=_reconstruct_travel_target(
                np.asarray(st.unit_pos[al[u]]), dirs_np, ln_i
            ).tolist(),
        )
        if a_i != env.end_turn_action and a_i % k == STAY:
            j = dict(type="STAY", mode="NONE", target=-1, travel_tile=[-1, -1])
        if j["type"] == "ATTACK" and j["mode"] == "THROW":
            j["throw_tile"] = (
                [tt_i // env.width, tt_i % env.width]
                if tt_i >= 0
                else [int(v) for v in np.asarray(st.unit_pos[en[e["target_e"]]])]
            )
        seed_recs.append(
            {
                "idx": i,
                "a": a_i,
                "ln": ln_i,
                "done": bool(done),
                "tt": tt_i,
                "dirs": dirs_np[:ln_i].tolist(),
                "dec": j,
            }
        )
    with open(out_path, "w") as f:
        json.dump({str(sd): seed_recs}, f)
    print(f"  [worker c3] seed={sd} decisions={len(seed_recs)} ({time.perf_counter()-ts:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# Subprocess orchestration & slice merging
# ---------------------------------------------------------------------------


def _subproc_env(tree: Path, backend: str) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(tree)
    cache_dir = JAX_CACHE_GPU if backend == "gpu" else JAX_CACHE_CPU
    cache_dir.mkdir(parents=True, exist_ok=True)
    env["JAX_ENABLE_COMPILATION_CACHE"] = "1"
    env["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "0"
    env["JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES"] = "-1"
    env["JAX_COMPILATION_CACHE_DIR"] = str(cache_dir)
    if backend == "gpu":
        env.pop("JAX_PLATFORMS", None)
        env["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.45"
    else:
        env["JAX_PLATFORMS"] = "cpu"
        env["OMP_NUM_THREADS"] = "1"
        env["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false"
    return env


def _run_cmd(cmd: list[str], *, tree: Path, backend: str, core_pin: str = "24-31") -> subprocess.CompletedProcess:
    full_cmd = ["nice", "-n", "19", "taskset", "-c", core_pin] + cmd
    return subprocess.run(full_cmd, cwd=str(ROOT), env=_subproc_env(tree, backend))


def _merge_slices(slice_paths: list[Path], tag: str, out_dict: dict, meta_dict: dict):
    import numpy as np

    loaded = [np.load(p, allow_pickle=False) for p in slice_paths]
    m0 = json.loads(str(loaded[0]["__meta_json__"]))
    for k in loaded[0].files:
        if k == "__meta_json__":
            continue
        arrs = [d[k] for d in loaded]
        # Per-step arrays have shape (T, B_slice, ...); reset/final arrays have shape (B_slice, ...)
        axis = 1 if k in ("actions", "throw_tiles", "rewards", "dones", "sh1", "sh2", "oh1", "oh2") else 0
        out_dict[f"{tag}_{k}"] = np.concatenate(arrs, axis=axis)
    # Fix shapes in meta_dict to reflect merged B
    merged_meta = dict(m0)
    if "state_meta" in merged_meta:
        sm = {}
        for ln in merged_meta["state_leaves"]:
            a = out_dict[f"{tag}_final_s{ln}"]
            sm[ln] = [list(a.shape), str(a.dtype)]
        merged_meta["state_meta"] = sm
    if "obs_meta" in merged_meta:
        om = {}
        for ln in merged_meta["obs_leaves"]:
            a = out_dict[f"{tag}_final_o{ln}"]
            om[ln] = [list(a.shape), str(a.dtype)]
        merged_meta["obs_meta"] = om
    if "dones" in loaded[0].files:
        merged_meta["dones_total"] = int(out_dict[f"{tag}_dones"].sum())
    meta_dict[tag] = merged_meta


def _run_c1_for_tree(tree: Path, mode: str, backend: str, exec_mode_v4: str, exec_mode_v3: str, out_path: Path, n_workers: int):
    import numpy as np

    cfg = MODE_CFG[mode]
    B, T = cfg["c1_B"], cfg["c1_T"]
    tmp_dir = out_path.parent / f".tmp_{out_path.stem}"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    out_dict = {}
    meta_dict = {}
    script = str(Path(__file__).resolve())

    for preset in cfg["c1_presets"]:
        em = exec_mode_v4 if preset == "core_v4_full_fair" else exec_mode_v3
        t0 = time.perf_counter()
        # Run slices: if pergame on CPU, shard across n_workers; if vmap, 1 single batched call!
        for seed in cfg["c1_seeds"]:
            tag = f"{preset}_s{seed}"
            if em == "pergame" and backend == "cpu" and n_workers > 1:
                nw = min(n_workers, B)
                # Warm compile cache with first slice if cache is cold? Workers share cache fine.
                bounds = [(i * B // nw, (i + 1) * B // nw) for i in range(nw)]
                slice_paths = [tmp_dir / f"{tag}_sl{i}.npz" for i in range(nw)]

                def _launch(idx):
                    bs, be = bounds[idx]
                    core = str(24 + (idx % 8))
                    r = _run_cmd(
                        [sys.executable, script, mode, "--worker", "c1_slice",
                         "--preset", preset, "--B", str(B), "--T", str(T), "--seed", str(seed),
                         "--b-start", str(bs), "--b-end", str(be), "--exec-mode", em, "--out", str(slice_paths[idx])],
                        tree=tree, backend=backend, core_pin=core,
                    )
                    if r.returncode != 0:
                        raise RuntimeError(f"c1_slice failed rc={r.returncode}")

                # Compile once on slice 0 so remaining workers hit warm cache without competing XLA compiles
                _launch(0)
                if nw > 1:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=min(nw - 1, 7)) as ex:
                        list(ex.map(_launch, range(1, nw)))
                _merge_slices(slice_paths, tag, out_dict, meta_dict)
            else:
                sp = tmp_dir / f"{tag}_all.npz"
                r = _run_cmd(
                    [sys.executable, script, mode, "--worker", "c1_slice",
                     "--preset", preset, "--B", str(B), "--T", str(T), "--seed", str(seed),
                     "--b-start", "0", "--b-end", str(B), "--exec-mode", em, "--out", str(sp)],
                    tree=tree, backend=backend,
                )
                if r.returncode != 0:
                    raise RuntimeError(f"c1_slice failed rc={r.returncode}")
                _merge_slices([sp], tag, out_dict, meta_dict)
        print(f"  [c1 {tree.name}] {preset} ({em}/{backend}) B={B} T={T} seeds={cfg['c1_seeds']} in {time.perf_counter()-t0:.1f}s", flush=True)

    out_dict["__meta_json__"] = np.asarray(json.dumps(meta_dict))
    np.savez(out_path, **out_dict)


def _run_c2_for_tree(tree: Path, mode: str, backend: str, exec_mode: str, out_path: Path, n_workers: int):
    import numpy as np

    cfg = MODE_CFG[mode]
    B, T = cfg["c2_B"], cfg["c2_T"]
    tmp_dir = out_path.parent / f".tmp_{out_path.stem}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    out_dict = {}
    meta_dict = {}
    script = str(Path(__file__).resolve())
    t0 = time.perf_counter()

    for seed in cfg["c2_seeds"]:
        tag = f"bvb_s{seed}"
        if exec_mode == "pergame" and backend == "cpu" and n_workers > 1:
            nw = min(n_workers, B)
            bounds = [(i * B // nw, (i + 1) * B // nw) for i in range(nw)]
            slice_paths = [tmp_dir / f"{tag}_sl{i}.npz" for i in range(nw)]

            def _launch(idx):
                bs, be = bounds[idx]
                core = str(24 + (idx % 8))
                r = _run_cmd(
                    [sys.executable, script, mode, "--worker", "c2_slice",
                     "--B", str(B), "--T", str(T), "--seed", str(seed),
                     "--b-start", str(bs), "--b-end", str(be), "--exec-mode", exec_mode, "--out", str(slice_paths[idx])],
                    tree=tree, backend=backend, core_pin=core,
                )
                if r.returncode != 0:
                    raise RuntimeError(f"c2_slice failed rc={r.returncode}")

            # Warm cache with slice 0 on first seed, then parallelize
            if seed == cfg["c2_seeds"][0]:
                _launch(0)
                if nw > 1:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=min(nw - 1, 7)) as ex:
                        list(ex.map(_launch, range(1, nw)))
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=min(nw, 8)) as ex:
                    list(ex.map(_launch, range(nw)))
            _merge_slices(slice_paths, tag, out_dict, meta_dict)
        else:
            sp = tmp_dir / f"{tag}_all.npz"
            r = _run_cmd(
                [sys.executable, script, mode, "--worker", "c2_slice",
                 "--B", str(B), "--T", str(T), "--seed", str(seed),
                 "--b-start", "0", "--b-end", str(B), "--exec-mode", exec_mode, "--out", str(sp)],
                tree=tree, backend=backend,
            )
            if r.returncode != 0:
                raise RuntimeError(f"c2_slice failed rc={r.returncode}")
            _merge_slices([sp], tag, out_dict, meta_dict)
    print(f"  [c2 {tree.name}] ({exec_mode}/{backend}) B={B} T={T} seeds={cfg['c2_seeds']} in {time.perf_counter()-t0:.1f}s", flush=True)
    out_dict["__meta_json__"] = np.asarray(json.dumps(meta_dict))
    np.savez(out_path, **out_dict)


def _run_c3_for_tree(tree: Path, mode: str, backend: str, out_path: Path, n_workers: int):
    cfg = MODE_CFG[mode]
    seeds = cfg["c3_seeds"]
    tmp_dir = out_path.parent / f".tmp_{out_path.stem}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    script = str(Path(__file__).resolve())
    seed_paths = [tmp_dir / f"s{sd}.json" for sd in seeds]

    def _launch(idx):
        sd = seeds[idx]
        core = str(24 + (idx % 8)) if backend == "cpu" else "24-31"
        r = _run_cmd(
            [sys.executable, script, mode, "--worker", "c3_seed", "--seed", str(sd), "--out", str(seed_paths[idx])],
            tree=tree, backend=backend, core_pin=core,
        )
        if r.returncode != 0:
            raise RuntimeError(f"c3_seed {sd} failed rc={r.returncode}")

    t0 = time.perf_counter()
    _launch(0)
    if len(seeds) > 1:
        mw = min(n_workers, len(seeds) - 1, 7) if backend == "cpu" else 1
        if mw > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=mw) as ex:
                list(ex.map(_launch, range(1, len(seeds))))
        else:
            for idx in range(1, len(seeds)):
                _launch(idx)

    merged = {}
    for p in seed_paths:
        merged.update(json.load(open(p)))
    with open(out_path, "w") as f:
        json.dump(merged, f)
    tot = sum(len(v) for v in merged.values())
    print(f"  [c3 {tree.name}] {tot} decisions across {len(seeds)} seeds in {time.perf_counter()-t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# Comparison utilities
# ---------------------------------------------------------------------------


def _arrays_bit_equal(a, b) -> bool:
    import numpy as np

    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype.kind in ("U", "S", "O"):
        return bool(np.array_equal(a, b))
    ab = np.ascontiguousarray(a).ravel().view(np.uint8)
    bb = np.ascontiguousarray(b).ravel().view(np.uint8)
    return bool(np.array_equal(ab, bb))


def _compare_npz_rollout(ref_path: Path, cand_path: Path, label: str, float_tol: float | None = None) -> tuple[bool, list[str]]:
    import numpy as np

    ref = np.load(ref_path, allow_pickle=False)
    cand = np.load(cand_path, allow_pickle=False)
    ref_meta = json.loads(str(ref["__meta_json__"]))
    cand_meta = json.loads(str(cand["__meta_json__"]))

    errors = []
    if set(ref.files) != set(cand.files):
        missing = sorted(set(ref.files) - set(cand.files))
        extra = sorted(set(cand.files) - set(ref.files))
        errors.append(f"{label}: key set mismatch (missing={missing[:8]}, extra={extra[:8]})")

    for tag, rinfo in ref_meta.items():
        if tag not in cand_meta:
            errors.append(f"{label}/{tag}: missing in candidate")
            continue
        cinfo = cand_meta[tag]
        if rinfo["state_leaves"] != cinfo["state_leaves"]:
            errors.append(f"{label}/{tag}: EnvState leaf list changed!")
        if rinfo["state_meta"] != cinfo["state_meta"]:
            diffs = [
                (k, rinfo["state_meta"].get(k), cinfo["state_meta"].get(k))
                for k in set(rinfo["state_meta"]) | set(cinfo["state_meta"])
                if rinfo["state_meta"].get(k) != cinfo["state_meta"].get(k)
            ]
            errors.append(f"{label}/{tag}: EnvState shape/dtype changed: {diffs[:5]}")

        # Determine float leaf indices if cross-backend float_tol is enabled
        s_float_idx = set()
        o_float_idx = set()
        if float_tol is not None:
            for i, ln in enumerate(rinfo["state_leaves"]):
                if "float" in rinfo["state_meta"][ln][1]:
                    s_float_idx.add(i)
            for i, ln in enumerate(rinfo.get("obs_leaves", [])):
                if "float" in rinfo["obs_meta"][ln][1]:
                    o_float_idx.add(i)

        for field in ("actions", "throw_tiles", "rewards", "dones"):
            k = f"{tag}_{field}"
            if k in ref.files and k in cand.files:
                ra, ca = ref[k], cand[k]
                if float_tol is not None and ra.dtype.kind == "f":
                    if not np.allclose(ra, ca, atol=float_tol, rtol=float_tol):
                        mx = float(np.max(np.abs(ra - ca)))
                        errors.append(f"{label}/{tag}: {field} max float diff={mx}")
                elif not _arrays_bit_equal(ra, ca):
                    neq = (ra.view(np.uint32) != ca.view(np.uint32)) if ra.dtype.kind == "f" else (ra != ca)
                    axes = tuple(range(1, neq.ndim))
                    steps = np.nonzero(neq.any(axis=axes) if axes else neq)[0]
                    t0 = int(steps[0]) if len(steps) else -1
                    errors.append(f"{label}/{tag}: {field} mismatch first at step {t0} ({len(steps)} steps differ)")

        for hfield, leaf_key, fset in (
            ("reset_sh1", "state_leaves", s_float_idx),
            ("reset_sh2", "state_leaves", s_float_idx),
            ("reset_oh1", "obs_leaves", o_float_idx),
            ("reset_oh2", "obs_leaves", o_float_idx),
        ):
            k = f"{tag}_{hfield}"
            if k in ref.files and k in cand.files:
                ra, ca = ref[k], cand[k]
                neq = ra != ca
                if fset:
                    for fi in fset:
                        neq[:, fi] = False
                if np.any(neq):
                    diff_l = np.nonzero(neq.any(0))[0]
                    names = rinfo.get(leaf_key, [])
                    bad_names = [names[i] for i in diff_l[:8]]
                    errors.append(f"{label}/{tag}: RESET mismatch in {hfield}, leaves={bad_names}")

        for hfield, leaf_key, fset in (
            ("sh1", "state_leaves", s_float_idx),
            ("sh2", "state_leaves", s_float_idx),
            ("oh1", "obs_leaves", o_float_idx),
            ("oh2", "obs_leaves", o_float_idx),
        ):
            k = f"{tag}_{hfield}"
            if k in ref.files and k in cand.files:
                neq = ref[k] != cand[k]
                if fset:
                    for fi in fset:
                        neq[:, :, fi] = False
                if np.any(neq):
                    steps = np.nonzero(neq.any(axis=(1, 2)))[0]
                    t0 = int(steps[0])
                    li = np.nonzero(neq[t0].any(axis=0))[0]
                    names = rinfo.get(leaf_key, [])
                    bad_names = [names[i] for i in li[:10]]
                    errors.append(
                        f"{label}/{tag}: {hfield} mismatch first at step {t0} ({len(steps)} steps), leaves={bad_names}"
                    )

    final_bad = []
    for k in ref.files:
        if k == "__meta_json__" or "_final_" not in k:
            continue
        if k not in cand.files:
            final_bad.append(f"{k} (missing)")
            continue
        ra, ca = ref[k], cand[k]
        if float_tol is not None and ra.dtype.kind == "f":
            if not np.allclose(ra, ca, atol=float_tol, rtol=float_tol):
                final_bad.append(f"{k}(max={float(np.max(np.abs(ra - ca))):.2e})")
        elif not _arrays_bit_equal(ra, ca):
            final_bad.append(k)
    if final_bad:
        errors.append(f"{label}: {len(final_bad)} final leaf arrays differ: {final_bad[:10]}")

    return (len(errors) == 0), errors


def _compare_c3_json(ref_path: Path, cand_path: Path) -> tuple[bool, list[str], int]:
    ref = json.load(open(ref_path))
    cand = json.load(open(cand_path))
    errors = []
    total = 0
    changed_dec = 0
    changed_raw = 0
    for sd, rlist in ref.items():
        clist = cand.get(sd, [])
        if len(rlist) != len(clist):
            errors.append(f"c3/seed={sd}: count mismatch {len(rlist)} vs {len(clist)}")
            continue
        for r, c in zip(rlist, clist):
            total += 1
            if r["dec"] != c["dec"]:
                changed_dec += 1
                if len(errors) < 10:
                    errors.append(f"c3/seed={sd} idx={r['idx']}: decision changed ref={r['dec']} vs cand={c['dec']}")
            elif (r["a"], r["ln"], r["done"], r["tt"], r["dirs"]) != (c["a"], c["ln"], c["done"], c["tt"], c["dirs"]):
                changed_raw += 1
                if len(errors) < 10:
                    errors.append(
                        f"c3/seed={sd} idx={r['idx']}: raw plan changed ref={(r['a'], r['ln'], r['done'], r['tt'])} "
                        f"vs cand={(c['a'], c['ln'], c['done'], c['tt'])}"
                    )
    if changed_dec or changed_raw:
        errors.insert(0, f"c3: {changed_dec} changed decisions, {changed_raw} changed raw plans out of {total}")
    return (changed_dec == 0 and changed_raw == 0 and len(errors) == 0), errors, total


def _git_rev(tree: Path) -> str:
    r = subprocess.run(["git", "-C", str(tree), "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or "unknown"


def main():
    p = argparse.ArgumentParser(description="JaxCom bit-exact equivalence gate vs exact_v1")
    p.add_argument("mode", nargs="?", choices=["quick", "full"], default="quick")
    p.add_argument("--checks", default="1,2,3,4,5", help="Comma-separated check numbers (1..5)")
    p.add_argument("--cand-mode", choices=["vmap", "pergame"], default="vmap",
                   help="Execution mode for candidate on v4/bvb (default: vmap)")
    p.add_argument("--gpu-verify", action="store_true",
                   help="Also run candidate Check 1 & 2 vmapped on GPU vs exact_v1")
    p.add_argument("--recompute-ref", action="store_true", help="Regenerate exact_v1 cached refs")
    p.add_argument("--workers", type=int, default=8, help="Max CPU workers (<=8)")
    # Internal worker arguments
    p.add_argument("--worker", choices=["c1_slice", "c2_slice", "c3_seed"], default=None)
    p.add_argument("--preset", default=None)
    p.add_argument("--B", type=int, default=None)
    p.add_argument("--T", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--b-start", type=int, default=None)
    p.add_argument("--b-end", type=int, default=None)
    p.add_argument("--exec-mode", choices=["vmap", "pergame"], default="vmap")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    if args.worker is not None:
        if args.worker == "c1_slice":
            _worker_c1_slice(args.preset, args.B, args.T, args.seed, args.b_start, args.b_end, args.exec_mode, args.out)
        elif args.worker == "c2_slice":
            _worker_c2_slice(args.B, args.T, args.seed, args.b_start, args.b_end, args.exec_mode, args.out)
        elif args.worker == "c3_seed":
            _worker_c3_seed(args.seed, args.out)
        return

    assert EXACT_TREE.is_dir(), f"Frozen exact_v1 worktree not found at {EXACT_TREE}"
    checks = [int(x.strip()) for x in args.checks.split(",") if x.strip()]
    n_workers = min(8, max(1, args.workers))
    cand_rev = _git_rev(ROOT)
    exact_rev = _git_rev(EXACT_TREE)
    REF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = REF_CACHE_DIR / "tmp_cand"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"=== EQUIV GATE ({args.mode}) cand={cand_rev} vs exact_v1={exact_rev} "
        f"cand_mode={args.cand_mode} gpu_verify={args.gpu_verify} checks={checks} ===",
        flush=True,
    )

    t_all = time.perf_counter()
    summary = {}
    all_ok = True

    # Check 1: Batched RL-style rollouts
    if 1 in checks:
        t0 = time.perf_counter()
        print("\n[Check 1] Batched RL-style rollouts (core_v4_full_fair + core_hard)", flush=True)
        ref_p = REF_CACHE_DIR / f"exact_v1_{exact_rev}_c1_{args.mode}_cpu.npz"
        if not ref_p.exists() or args.recompute_ref:
            print(f"  [ref] generating exact_v1 ({exact_rev}) c1 reference ({args.mode}, cpu)...", flush=True)
            tmp_ref = ref_p.with_suffix(".tmp.npz")
            _run_c1_for_tree(EXACT_TREE, args.mode, "cpu", "pergame", "vmap", tmp_ref, n_workers)
            tmp_ref.replace(ref_p)
        else:
            print(f"  [ref] using cached {ref_p.name}", flush=True)

        cand_p = tmp_dir / f"cand_c1_{args.mode}_cpu.npz"
        _run_c1_for_tree(ROOT, args.mode, "cpu", args.cand_mode, "vmap", cand_p, n_workers)
        ok, errs = _compare_npz_rollout(ref_p, cand_p, "c1-cpu")

        if ok and args.gpu_verify:
            cand_gpu_p = tmp_dir / f"cand_c1_{args.mode}_gpu.npz"
            _run_c1_for_tree(ROOT, args.mode, "gpu", "vmap", "vmap", cand_gpu_p, 1)
            ok_g, errs_g = _compare_npz_rollout(ref_p, cand_gpu_p, "c1-gpu", float_tol=1e-5)
            ok = ok and ok_g
            errs.extend(errs_g)

        dt = time.perf_counter() - t0
        summary[1] = (ok, dt, errs)
        print(f"[Check 1] {'PASS' if ok else 'FAIL'} ({dt:.1f}s)", flush=True)
        for e in errs:
            print(f"  ERR: {e}", flush=True)
        all_ok &= ok

    # Check 2: Brutal-vs-Brutal rollouts
    if 2 in checks:
        t0 = time.perf_counter()
        print("\n[Check 2] Brutal-vs-Brutal rollouts (core_v4_full, core_brutal_full=True)", flush=True)
        ref_p = REF_CACHE_DIR / f"exact_v1_{exact_rev}_c2_{args.mode}_cpu.npz"
        if not ref_p.exists() or args.recompute_ref:
            print(f"  [ref] generating exact_v1 ({exact_rev}) c2 reference ({args.mode}, cpu)...", flush=True)
            tmp_ref = ref_p.with_suffix(".tmp.npz")
            _run_c2_for_tree(EXACT_TREE, args.mode, "cpu", "pergame", tmp_ref, n_workers)
            tmp_ref.replace(ref_p)
        else:
            print(f"  [ref] using cached {ref_p.name}", flush=True)

        cand_p = tmp_dir / f"cand_c2_{args.mode}_cpu.npz"
        _run_c2_for_tree(ROOT, args.mode, "cpu", args.cand_mode, cand_p, n_workers)
        ok, errs = _compare_npz_rollout(ref_p, cand_p, "c2-cpu")

        if ok and args.gpu_verify:
            cand_gpu_p = tmp_dir / f"cand_c2_{args.mode}_gpu.npz"
            _run_c2_for_tree(ROOT, args.mode, "gpu", "vmap", cand_gpu_p, 1)
            ok_g, errs_g = _compare_npz_rollout(ref_p, cand_gpu_p, "c2-gpu", float_tol=1e-5)
            ok = ok and ok_g
            errs.extend(errs_g)

        dt = time.perf_counter() - t0
        summary[2] = (ok, dt, errs)
        print(f"[Check 2] {'PASS' if ok else 'FAIL'} ({dt:.1f}s)", flush=True)
        for e in errs:
            print(f"  ERR: {e}", flush=True)
        all_ok &= ok

    # Check 3: Brutal decisions on stored positions (paired replay)
    if 3 in checks:
        t0 = time.perf_counter()
        print("\n[Check 3] Brutal decisions on stored positions (paired replay vs exact_v1)", flush=True)
        ref_p = REF_CACHE_DIR / f"exact_v1_{exact_rev}_c3_{args.mode}_cpu.json"
        if not ref_p.exists() or args.recompute_ref:
            print(f"  [ref] generating exact_v1 ({exact_rev}) c3 reference ({args.mode}, cpu)...", flush=True)
            tmp_ref = ref_p.with_suffix(".tmp.json")
            _run_c3_for_tree(EXACT_TREE, args.mode, "cpu", tmp_ref, n_workers)
            tmp_ref.replace(ref_p)
        else:
            print(f"  [ref] using cached {ref_p.name}", flush=True)

        cand_p = tmp_dir / f"cand_c3_{args.mode}_cpu.json"
        _run_c3_for_tree(ROOT, args.mode, "cpu", cand_p, n_workers)
        ok, errs, n_tot = _compare_c3_json(ref_p, cand_p)
        dt = time.perf_counter() - t0
        summary[3] = (ok, dt, errs)
        print(f"[Check 3] {'PASS' if ok else 'FAIL'} ({n_tot} decisions, 0 changed={ok}, {dt:.1f}s)", flush=True)
        for e in errs:
            print(f"  ERR: {e}", flush=True)
        all_ok &= ok

    # Check 4: core_v3 bit-exact reference
    if 4 in checks:
        t0 = time.perf_counter()
        print("\n[Check 4] core_v3 bit-exact (scripts/core_ref.py check on CPU)", flush=True)
        r = _run_cmd(
            [sys.executable, str(ROOT / "scripts" / "core_ref.py"), "check", str(ROOT), str(CORE_V3_REF_NPZ), "8", "150", "core_hard"],
            tree=ROOT, backend="cpu",
        )
        ok = r.returncode == 0
        dt = time.perf_counter() - t0
        summary[4] = (ok, dt, [] if ok else [f"core_ref.py failed rc={r.returncode}"])
        print(f"[Check 4] {'PASS' if ok else 'FAIL'} ({dt:.1f}s)", flush=True)
        all_ok &= ok

    # Check 5: pytest suite (parallelized across test files on CPU)
    if 5 in checks:
        t0 = time.perf_counter()
        test_files = MODE_CFG[args.mode]["c5_tests"]
        print(f"\n[Check 5] pytest {' '.join(test_files)}", flush=True)

        def _run_tf(idx):
            tf = test_files[idx]
            core = str(24 + (idx % 8))
            r = _run_cmd([sys.executable, "-m", "pytest", "-q", tf], tree=ROOT, backend="cpu", core_pin=core)
            return tf, r.returncode

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(test_files), 4)) as ex:
            results_tf = list(ex.map(_run_tf, range(len(test_files))))
        bad_tf = [f"{tf}(rc={rc})" for tf, rc in results_tf if rc != 0]
        ok = len(bad_tf) == 0
        dt = time.perf_counter() - t0
        summary[5] = (ok, dt, bad_tf)
        print(f"[Check 5] {'PASS' if ok else 'FAIL'} ({dt:.1f}s)", flush=True)
        for e in bad_tf:
            print(f"  ERR: {e}", flush=True)
        all_ok &= ok

    tot_dt = time.perf_counter() - t_all
    print("\n=== EQUIV SUMMARY ===", flush=True)
    for c in checks:
        ok, dt, errs = summary[c]
        print(f"  Check {c}: {'PASS' if ok else 'FAIL'} ({dt:.1f}s)", flush=True)
    print(f"OVERALL ({args.mode}): {'PASS' if all_ok else 'FAIL'} in {tot_dt:.1f}s", flush=True)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
