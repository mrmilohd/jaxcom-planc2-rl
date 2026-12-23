"""core_ref.py record|check <code_dir> <npz> [B=64] [T=300] [preset=core_hard]

JaxCom-Core bit-exact oracle (env + Core Brutal AI):
- Uses `jaxcom.core_config.make_core_env_params` across all named presets
  (`core_easy`, `core_medium`, `core_hard`, `core_night`, `core_large`/`60x60`, and aliases).
- Runs T steps over B parallel games with Team 0 = random legal actions, Team 1 = Core Brutal AI
  (`core_mode=True`), plus a standalone Core Brutal AI snapshot every 10 steps across all B games.
- Records per-step rewards, dones, chosen actions, per-leaf uint32 state checksums, periodic
  Brutal AI action checks, and full state + obs snapshots every 50 steps and at step T.
"""

from __future__ import annotations

import os
import sys


def make_core_env_and_params(preset: str = "core_hard", **param_overrides):
    """Build (JaxComEnv, EnvParams) for JaxCom-Core using jaxcom.core_config."""
    from jaxcom.core_config import make_core_env_params

    h_env = os.environ.get("ENV_H")
    w_env = os.environ.get("ENV_W")
    u_env = os.environ.get("ENV_U")
    h_ov = int(h_env) if h_env is not None else None
    w_ov = int(w_env) if w_env is not None else None
    u_ov = int(u_env) if u_env is not None else None

    return make_core_env_params(
        preset=preset,
        height=h_ov,
        width=w_ov,
        units_per_team=u_ov,
        **param_overrides,
    )


def main():
    if len(sys.argv) < 4:
        print("Usage: core_ref.py record|check <code_dir> <npz> [B=64] [T=300] [preset=core_hard]")
        sys.exit(2)
    mode, code, path = sys.argv[1], sys.argv[2], sys.argv[3]
    if mode not in ("record", "check"):
        raise ValueError(f"mode must be 'record' or 'check', got {mode!r}")
    B = int(sys.argv[4]) if len(sys.argv) > 4 else 64
    T = int(sys.argv[5]) if len(sys.argv) > 5 else 300
    preset = sys.argv[6] if len(sys.argv) > 6 else "core_hard"

    sys.path.insert(0, os.path.abspath(code))
    sys.path.insert(0, os.path.join(os.path.abspath(code), "scripts"))

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jaxcom.bots.brutal_ai import brutal_ai_action

    env, P = make_core_env_and_params(preset=preset)
    core_env_active = bool(getattr(P, "core_mode", False))

    reset = jax.jit(jax.vmap(env.reset, in_axes=(0, None)))
    step = jax.jit(jax.vmap(env.step, in_axes=(0, 0, 0, None)))
    bot = jax.jit(
        jax.vmap(
            lambda k, s, m: brutal_ai_action(env, k, s, P, action_mask=m, core_mode=True)
        )
    )

    def pick(k, m):
        return jax.random.categorical(k, jnp.where(m, 0.0, -1e9)).astype(jnp.int32)

    pickv = jax.jit(jax.vmap(pick))

    def leaves(t):
        out = {}
        for kp, v in jax.tree_util.tree_flatten_with_path(t)[0]:
            out[jax.tree_util.keystr(kp)] = np.asarray(v)
        return out

    @jax.jit
    def csum(st):
        def c(v):
            v = jnp.asarray(v)
            if v.dtype == jnp.bool_:
                v = v.astype(jnp.uint32)
            if jnp.issubdtype(v.dtype, jnp.floating):
                v = jax.lax.bitcast_convert_type(v.astype(jnp.float32), jnp.uint32)
            v = v.astype(jnp.uint32).reshape(v.shape[0], -1)
            w = (jnp.arange(v.shape[1], dtype=jnp.uint32) * jnp.uint32(2654435761)) | jnp.uint32(1)
            return jnp.sum(v * w, axis=1, dtype=jnp.uint32)

        return jnp.stack([c(x) for x in jax.tree_util.tree_leaves(st)], axis=1)

    ks = jax.random.split(jax.random.PRNGKey(7), B)
    obs, st = reset(ks, P)
    rec = {
        "meta_B": np.asarray(B, dtype=np.int32),
        "meta_T": np.asarray(T, dtype=np.int32),
        "meta_core_env_mode": np.asarray(core_env_active, dtype=np.bool_),
        "meta_preset": np.asarray(preset),
    }
    R, D, C, A, BA = [], [], [], [], []
    for t in range(T):
        if t % 10 == 0:
            ba = bot(jax.random.split(jax.random.PRNGKey(7000 + t), B), st, obs["action_mask"])
            BA.append(np.asarray(ba))
        a_rand = pickv(jax.random.split(jax.random.PRNGKey(1000 + t), B), obs["action_mask"])
        a_ai = bot(jax.random.split(jax.random.PRNGKey(3000 + t), B), st, obs["action_mask"])
        a = jnp.where(st.active_team == 1, a_ai, a_rand)
        sk = jax.random.split(jax.random.PRNGKey(5000 + t), B)
        obs, st, r, d, _ = step(sk, st, a, P)
        R.append(np.asarray(r))
        D.append(np.asarray(d))
        C.append(np.asarray(csum(st)))
        A.append(np.asarray(a))
        if (t + 1) % 50 == 0 or t == T - 1:
            for k, v in leaves(st).items():
                rec[f"s{t+1}{k}"] = v
            for k, v in leaves(obs).items():
                rec[f"o{t+1}{k}"] = v

    rec["rewards"] = np.stack(R)
    rec["dones"] = np.stack(D)
    rec["csum"] = np.stack(C)
    rec["actions"] = np.stack(A)
    rec["bot_actions"] = np.stack(BA)
    names = [jax.tree_util.keystr(kp) for kp, _ in jax.tree_util.tree_flatten_with_path(st)[0]]
    print(
        f"preset={preset} B={B} T={T} core_env_mode={core_env_active} "
        f"dones_total={int(rec['dones'].sum())} leaves={len(names)} bot_snaps={len(BA)}",
        flush=True,
    )

    if mode == "record":
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        np.savez_compressed(path, **rec)
        print("RECORDED", path, len(rec), flush=True)
    else:
        ref = np.load(path, allow_pickle=False)
        bad = []
        for k in ref.files:
            if k not in rec:
                bad.append(k + " (missing)")
                continue
            r_arr, c_arr = ref[k], rec[k]
            if r_arr.shape != c_arr.shape or r_arr.dtype != c_arr.dtype:
                bad.append(f"{k} (shape/dtype {r_arr.shape}/{r_arr.dtype} vs {c_arr.shape}/{c_arr.dtype})")
                continue
            if r_arr.dtype.kind in ("U", "S", "O"):
                if not np.array_equal(r_arr, c_arr):
                    bad.append(k)
            else:
                r_b = np.ascontiguousarray(r_arr).ravel().view(np.uint8)
                c_b = np.ascontiguousarray(c_arr).ravel().view(np.uint8)
                if not np.array_equal(r_b, c_b):
                    bad.append(k)
        if "csum" in bad and ref["csum"].shape == rec["csum"].shape:
            diff = np.nonzero((ref["csum"] != rec["csum"]).any(1).any(1))[0]
            if len(diff):
                t0 = int(diff[0])
                li = np.nonzero((ref["csum"][t0] != rec["csum"][t0]).any(0))[0]
                print("first csum divergence step", t0, "leaves", [names[i] for i in li][:20])
        if "bot_actions" in bad and ref["bot_actions"].shape == rec["bot_actions"].shape:
            bdiff = np.nonzero((ref["bot_actions"] != rec["bot_actions"]).any(1))[0]
            if len(bdiff):
                print("first bot_actions divergence snap", int(bdiff[0]), "step", int(bdiff[0]) * 10)
        if not bad:
            print("CORE BITEXACT OK", flush=True)
        else:
            print(f"CORE BITEXACT FAIL {len(bad)}: {bad[:15]}", flush=True)
            sys.exit(1)


if __name__ == "__main__":
    main()
