"""core_breakdown.py <code> <B> [rounds=5] [preset=core_hard]

integ/coresp.sh-style per-part ms + scan64 breakdown for JaxCom-Core (env + Core Brutal AI):
  full    = Core Brutal AI on team 1 + random legal on team 0 + env.step (obs built)
  noai    = random legal actions everywhere + env.step
  noobs   = full but env obs builder returns zeros
  neither = noai + noobs
  ai_only = Core brutal_ai_action alone
  SCAN64  = 64 consecutive `full` steps inside one `jax.lax.scan`
"""

from __future__ import annotations

import os
import sys
import time


def main():
    if len(sys.argv) < 3:
        print("Usage: core_breakdown.py <code_dir> <B> [rounds=5] [preset=core_hard]")
        sys.exit(2)
    code = os.path.abspath(sys.argv[1])
    B = int(sys.argv[2])
    R = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    preset = sys.argv[4] if len(sys.argv) > 4 else os.environ.get("CORE_PRESET", "core_hard")

    sys.path.insert(0, code)
    sys.path.insert(0, os.path.join(code, "scripts"))

    import jax
    import jax.numpy as jnp
    import numpy as np
    from core_ref import make_core_env_and_params
    from jaxcom.bots.brutal_ai import brutal_ai_action

    env, P = make_core_env_and_params(preset=preset)
    core_env_active = bool(getattr(P, "core_mode", False))
    print(
        f"CORE_BREAKDOWN code={code} preset={preset} ({env.height}x{env.width} "
        f"{env.units_per_team}v{env.units_per_team}) B={B} R={R} core_env_mode={core_env_active}",
        flush=True,
    )

    cls = type(env)
    orig_bofs = cls._build_obs_from_spatial

    def zero_bofs(self, state, params, team, *a, **k):
        shp = jax.eval_shape(lambda s: orig_bofs(self, s, params, team, *a, **k), state)
        return jax.tree_util.tree_map(lambda x: jnp.zeros(x.shape, x.dtype), shp)

    def pick(k, m):
        return jax.random.categorical(k, jnp.where(m, 0.0, -1e9)).astype(jnp.int32)

    def make(ai: bool, obs_on: bool):
        def one(k, st, obs):
            k1, k2, k3 = jax.random.split(k, 3)
            a = pick(k1, obs["action_mask"])
            if ai:
                with jax.named_scope("brutal_ai_core"):
                    b = brutal_ai_action(env, k2, st, P, action_mask=obs["action_mask"], core_mode=True)
                a = jnp.where(st.active_team == 1, b, a)
            with jax.named_scope("env_step_core"):
                o2, s2, r, d, _ = env.step(k3, st, a, P)
            return s2, o2

        f = jax.vmap(one)

        def run(ks, st, obs):
            if not obs_on:
                cls._build_obs_from_spatial = zero_bofs
            try:
                return f(ks, st, obs)
            finally:
                cls._build_obs_from_spatial = orig_bofs

        return jax.jit(run)

    reset = jax.jit(jax.vmap(env.reset, in_axes=(0, None)))
    obs0, st0 = reset(jax.random.split(jax.random.PRNGKey(0), B), P)
    st_bytes = sum(int(np.asarray(x).nbytes) for x in jax.tree_util.tree_leaves(st0))
    obs_bytes = sum(int(np.asarray(x).nbytes) for x in jax.tree_util.tree_leaves(obs0))
    print(
        f"MEM B={B}: state={st_bytes / 1e6:.1f} MB ({st_bytes / B / 1e3:.1f} KB/env)  "
        f"obs={obs_bytes / 1e6:.1f} MB ({obs_bytes / B / 1e3:.1f} KB/env)",
        flush=True,
    )

    V = {
        "full": make(True, True),
        "noai": make(False, True),
        "noobs": make(True, False),
        "neither": make(False, False),
    }
    if os.environ.get("LEAN"):
        V = {"full": V["full"]}
    aionly = jax.jit(
        jax.vmap(
            lambda k, s, o: brutal_ai_action(env, k, s, P, action_mask=o["action_mask"], core_mode=True)
        )
    )

    states = {}
    for n, f in V.items():
        t0 = time.time()
        ks = jax.random.split(jax.random.PRNGKey(1), B)
        c = f.lower(ks, st0, obs0).compile()
        ca = c.cost_analysis()
        ca = ca[0] if isinstance(ca, list) else (ca or {})
        st, ob = st0, obs0
        for i in range(20):
            st, ob = f(jax.random.split(jax.random.PRNGKey(10 + i), B), st, ob)
        jax.block_until_ready(st)
        states[n] = (st, ob)
        print(
            "%s READY %.1fs  bytes %.3g GB  flops %.3g"
            % (n, time.time() - t0, ca.get("bytes accessed", 0) / 1e9, ca.get("flops", 0)),
            flush=True,
        )

    c = aionly.lower(jax.random.split(jax.random.PRNGKey(1), B), st0, obs0).compile()
    ca = c.cost_analysis()
    ca = ca[0] if isinstance(ca, list) else (ca or {})
    print(
        "ai_only bytes %.3g GB flops %.3g" % (ca.get("bytes accessed", 0) / 1e9, ca.get("flops", 0)),
        flush=True,
    )

    T = {n: [] for n in list(V) + ["ai_only"]}
    for r in range(R):
        for n, f in V.items():
            st, ob = states[n]
            t0 = time.perf_counter()
            for i in range(20):
                st, ob = f(jax.random.split(jax.random.PRNGKey(1000 + 20 * r + i), B), st, ob)
            jax.block_until_ready(st)
            T[n].append((time.perf_counter() - t0) / 20 * 1e3)
            states[n] = (st, ob)
        st, ob = states["full"]
        t0 = time.perf_counter()
        for i in range(20):
            x = aionly(jax.random.split(jax.random.PRNGKey(5000 + i), B), st, ob)
        jax.block_until_ready(x)
        T["ai_only"].append((time.perf_counter() - t0) / 20 * 1e3)
        print("round", r, {n: "%.2f" % v[-1] for n, v in T.items()}, flush=True)

    m = {n: float(np.median(v)) for n, v in T.items()}
    print(
        "BREAKDOWN B=%d " % B + "  ".join("%s %.2f ms" % (n, v) for n, v in m.items()),
        flush=True,
    )
    h_1e9 = 1e9 / (B / m["full"] * 1e3) / 3600.0
    if not os.environ.get("LEAN"):
        print(
            "DERIVED ai=%.2f (full-noai)  obs=%.2f (full-noobs)  core_step=%.2f (neither)  h/1e9 full %.2f"
            % (m["full"] - m["noai"], m["full"] - m["noobs"], m["neither"], h_1e9),
            flush=True,
        )

    def _one(k, st, obs):
        k1, k2, k3 = jax.random.split(k, 3)
        a = pick(k1, obs["action_mask"])
        b = brutal_ai_action(env, k2, st, P, action_mask=obs["action_mask"], core_mode=True)
        a = jnp.where(st.active_team == 1, b, a)
        o2, s2, r, d, _ = env.step(k3, st, a, P)
        return s2, o2

    vone = jax.vmap(_one)

    @jax.jit
    def scan64(k, st, obs):
        def body(carry, kk):
            s, o = carry
            return vone(jax.random.split(kk, B), s, o), None

        (s, o), _ = jax.lax.scan(body, (st, obs), jax.random.split(k, 64))
        return s, o

    st, ob = states["full"]
    st, ob = scan64(jax.random.PRNGKey(77), st, ob)
    jax.block_until_ready(st)
    ts = []
    for r in range(3):
        t0 = time.perf_counter()
        st, ob = scan64(jax.random.PRNGKey(80 + r), st, ob)
        jax.block_until_ready(st)
        ts.append((time.perf_counter() - t0) / 64 * 1e3)
    ms = float(np.median(ts))
    print(
        "SCAN64 B=%d full %.2f ms/step  %.0f steps/s  h/1e9 %.2f"
        % (B, ms, B / ms * 1e3, 1e9 / (B / ms * 1e3) / 3600.0),
        flush=True,
    )

    td = os.environ.get("TRACE_DIR")
    if td:
        st, ob = states["full"]
        with jax.profiler.trace(td):
            for i in range(5):
                st, ob = V["full"](jax.random.split(jax.random.PRNGKey(9000 + i), B), st, ob)
            jax.block_until_ready(st)
        print("TRACE written", td, flush=True)


if __name__ == "__main__":
    main()
