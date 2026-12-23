"""GPU/CPU evaluation suite for JaxCom-Core Brutal AI:
  1. Brutal vs Brutal mirror balance (N=256) on core_easy, core_medium, core_hard, core_night
  2. Brutal vs Random win rate (N=256) on core_hard & core_easy
  3. Difficulty check: Superhuman vs Normal (N=256) on core_hard (mirrored stats)
  4. Record & bit-exact check `core_ref.npz` (B=64, T=300, core_hard)
"""

from __future__ import annotations

import os
import subprocess
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

import jax
import jax.numpy as jnp
import numpy as np

from jaxcom.bots.brutal_ai import brutal_ai_action
from jaxcom.core_config import make_core_env_params


def run_eval(preset: str, n_games: int, t0_kind: str, t1_kind: str, t0_diff: str | None = None, t1_diff: str | None = None, seed: int = 42, max_steps: int = 3200, swap_first_mover: bool = False):
    t_start = time.time()
    env, params = make_core_env_params(preset)

    def _pick_rand(k, m):
        return jax.random.categorical(k, jnp.where(m, 0.0, -1e9)).astype(jnp.int32)

    def _act(kind, diff, k, st, obs):
        if kind == "brutal":
            return brutal_ai_action(env, k, st, params, action_mask=obs["action_mask"], core_mode=True, difficulty=diff)
        return _pick_rand(k, obs["action_mask"])

    def _step(carry, _):
        rng, st, obs, steps, has_nan = carry
        rng, k0, k1, ks = jax.random.split(rng, 4)
        if t0_kind == t1_kind and t0_diff == t1_diff:
            a = _act(t0_kind, t0_diff, k0, st, obs)
        else:
            a0 = _act(t0_kind, t0_diff, k0, st, obs)
            a1 = _act(t1_kind, t1_diff, k1, st, obs)
            a = jnp.where(st.active_team == 0, a0, a1)
        prev_done = st.done
        obs2, st2, r, _, _ = env.step(ks, st, a, params)
        nan_now = jnp.any(jnp.isnan(r)) | jnp.any(jnp.isnan(obs2["spatial"]))
        return (rng, st2, obs2, steps + (~prev_done).astype(jnp.int32), has_nan | nan_now), None

    v_reset = jax.jit(jax.vmap(env.reset, in_axes=(0, None)))
    v_obs = jax.jit(jax.vmap(env.get_obs, in_axes=(0, None)))
    v_chunk = jax.jit(jax.vmap(lambda c: jax.lax.scan(_step, c, None, length=64)[0]))

    rngs = jax.random.split(jax.random.PRNGKey(seed), n_games)
    rkeys = jax.random.split(jax.random.PRNGKey(seed + 10000), n_games)
    obs, st = v_reset(rkeys, params)
    if swap_first_mover:
        start_team = (jnp.arange(n_games, dtype=jnp.int32) >= (n_games // 2)).astype(jnp.int32)
        st = st.replace(active_team=start_team)
        obs = v_obs(st, params)
    carry = (rngs, st, obs, jnp.zeros((n_games,), jnp.int32), jnp.zeros((n_games,), jnp.bool_))
    for _ in range(max_steps // 64):
        carry = v_chunk(carry)
        if bool(jnp.all(carry[1].done)):
            break

    st = carry[1]
    winners = np.asarray(st.winner)
    dones = np.asarray(st.done)
    w0 = int(np.sum(winners == 0))
    w1 = int(np.sum(winners == 1))
    dr = int(np.sum((winners == 2) | (~dones)))
    dec = w0 + w1
    share0 = w0 / max(dec, 1)
    nans = bool(np.any(np.asarray(carry[4])))
    dt = time.time() - t_start
    print(
        f"[{preset:11s}] {t0_kind}({t0_diff or 'vet'}) vs {t1_kind}({t1_diff or 'vet'}) N={n_games}: "
        f"w0={w0} w1={w1} draw={dr} | dec={dec/n_games:.1%} w0_dec={share0:.1%} w0_all={w0/n_games:.1%} | "
        f"turns={float(np.mean(np.asarray(st.turn_count))):.1f} nan={nans} ({dt:.1f}s)",
        flush=True,
    )
    return {"w0": w0, "w1": w1, "dr": dr, "dec": dec / n_games, "share0": share0, "w0_all": w0 / n_games, "nan": nans}


def main():
    n_games = int(os.environ.get("EVAL_N", "256"))
    ref_out = os.environ.get("CORE_REF_OUT", os.path.join(os.path.dirname(REPO_ROOT), "integ", "core_ref.npz"))
    print(f"=== CORE AI GPU EVAL SUITE (backend={jax.default_backend()}, N={n_games}) ===", flush=True)

    # 1. Brutal vs Brutal mirror across all 4 named presets (half start Team 0, half start Team 1 for fair mirror)
    for i, pr in enumerate(["core_easy", "core_medium", "core_hard", "core_night"]):
        run_eval(pr, n_games, "brutal", "brutal", seed=200 + i, swap_first_mover=True)

    # 2. Brutal vs Random on core_hard and core_easy
    run_eval("core_hard", n_games, "brutal", "random", seed=101)
    run_eval("core_easy", n_games, "brutal", "random", seed=102)

    # 3. Superhuman vs Normal (mirrored stats, pure AI difficulty strength, balanced first mover)
    run_eval("core_hard", n_games, "brutal", "brutal", t0_diff="superhuman", t1_diff="normal", seed=301, swap_first_mover=True)

    # 4. Record & verify core_ref.npz oracle (B=64, T=300, core_hard)
    if ref_out:
        script = os.path.join(REPO_ROOT, "scripts", "core_ref.py")
        print(f"\n=== Recording & checking {ref_out} (B=64, T=300, core_hard) ===", flush=True)
        subprocess.run([sys.executable, script, "record", REPO_ROOT, ref_out, "64", "300", "core_hard"], check=True)
        subprocess.run([sys.executable, script, "check", REPO_ROOT, ref_out, "64", "300", "core_hard"], check=True)
    print("=== SUITE DONE ===", flush=True)


if __name__ == "__main__":
    main()
