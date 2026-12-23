#!/usr/bin/env python3
"""Batched GPU evaluation of a checkpoint (or random-legal policy) against EXACT Brutal AI
on core_v4_full_fair (core_brutal_full=True, brutal_think=True, throw_tile).

Plays N = 2 * n_seeds games on unseen seeds [seed_base, seed_base + n_seeds - 1],
each seed played twice with sides swapped (learner as Team 0 and as Team 1).
Reports W/L/D, 95% Wilson CI, kills, and game length.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def wilson_ci(k: float, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt(max(p * (1.0 - p) / n + z * z / (4.0 * n * n), 0.0))
    return (max(0.0, center - half), min(1.0, center + half))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", type=str, default="ckpt", choices=["ckpt", "random"])
    ap.add_argument("--ckpt", type=str, default="")
    ap.add_argument("--greedy", action="store_true", help="Use argmax over legal logits instead of sampling")
    ap.add_argument("--preset", type=str, default="core_v4_full_fair")
    ap.add_argument("--seed_base", type=int, default=900000)
    ap.add_argument("--n_seeds", type=int, default=16, help="Number of map seeds (plays 2*n_seeds games with sides swapped)")
    ap.add_argument("--batch", type=int, default=32, help="Games per GPU batch (must be even)")
    ap.add_argument("--chunk", type=int, default=64, help="Steps per compiled scan chunk")
    ap.add_argument("--max_steps", type=int, default=4000, help="Hard step cap per game")
    ap.add_argument("--out_json", type=str, default="")
    args = ap.parse_args()

    if args.policy == "ckpt" and not args.ckpt:
        raise ValueError("--ckpt is required when --policy ckpt")

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jaxcom.compile_utils import auto_configure_compile_cache
    from jaxcom.core_config import make_core_env_params
    from jaxcom.bots.brutal_ai import brutal_ai_action
    from jaxcom.agents.networks import TacticalActorCritic

    auto_configure_compile_cache()
    t_total = time.time()
    env, p = make_core_env_params(args.preset, core_brutal_full=True, core_brutal_cpp_info=True, core_brutal_fast=True)
    assert p.core_cpp_rules and p.core_brutal_full

    net = None
    params_dev = None
    hdim = 256
    ckpt_meta = {}
    if args.policy == "ckpt":
        with open(args.ckpt, "rb") as f:
            payload = pickle.load(f)
        ckpt_meta = payload.get("meta", {})
        hdim = int(ckpt_meta.get("hidden_dim", 256))
        net = TacticalActorCritic(
            num_actions=env.num_actions,
            hidden_dim=hdim,
            use_gru=bool(ckpt_meta.get("use_gru", True)),
            memory_type=str(ckpt_meta.get("memory_type", "gru")),
            use_asymmetric_critic=bool(ckpt_meta.get("use_asymmetric_critic", True)),
            use_mixed_precision=bool(ckpt_meta.get("use_mixed_precision", True)),
            compute_dtype=str(ckpt_meta.get("compute_dtype", "bf16")),
            arch_version=str(ckpt_meta.get("arch_version", "v1")),
        )
        params_dev = jax.device_put(payload["params"])

    batch_reset = jax.jit(jax.vmap(env.reset, in_axes=(0, None)))
    batch_brutal = jax.vmap(
        lambda k, s, m: brutal_ai_action(env, k, s, p, action_mask=m, return_throw_tile=True),
        in_axes=(0, 0, 0),
    )
    batch_step = jax.vmap(
        lambda k, s, a, bt, tt: env.step(k, s, a, p, brutal_think=bt, throw_tile=tt),
        in_axes=(0, 0, 0, 0, 0),
    )
    batch_get_obs = jax.vmap(env.get_obs, in_axes=(0, None))
    n_units = env.units_per_team

    def make_chunk_fn(B: int):
        @jax.jit
        def run_chunk(st, obs, carry, lrn_team, step_cnt, rng, params_in):
            def body(c, _):
                st, obs, carry, step_cnt, rng = c
                rng, kl, kb, ks = jax.random.split(rng, 4)
                live = ~st.done
                is_lrn = live & (st.active_team == lrn_team)
                is_brutal = live & (st.active_team != lrn_team)

                # Learner or random legal action
                mask = obs["action_mask"]
                if args.policy == "random":
                    # Uniform over legal actions
                    rnd_logits = jnp.where(mask, jnp.float32(0.0), jnp.float32(-1e9))
                    act_lrn = jax.random.categorical(kl, rnd_logits).astype(jnp.int32)
                    next_carry = carry
                else:
                    done_zeros = jnp.zeros((B,), dtype=jnp.bool_)
                    logits, _, c_out = net.apply(params_in, obs, carry, done_zeros)
                    masked_logits = jnp.where(mask, logits.astype(jnp.float32), jnp.float32(-1e9))
                    if args.greedy:
                        act_lrn = jnp.argmax(masked_logits, axis=-1).astype(jnp.int32)
                    else:
                        act_lrn = jax.random.categorical(kl, masked_logits).astype(jnp.int32)
                    next_carry = jnp.where(is_lrn[:, None], c_out, carry)

                # Exact Brutal action (only compute if at least one game is on Brutal's turn)
                kb_v = jax.random.split(kb, B)
                def _do_brutal(_):
                    return batch_brutal(kb_v, st, mask)
                def _skip_brutal(_):
                    return (
                        jnp.full((B,), env.end_turn_action, dtype=jnp.int32),
                        jnp.full((B,), -1, dtype=jnp.int32),
                    )
                act_b, tt_b = jax.lax.cond(jnp.any(is_brutal), _do_brutal, _skip_brutal, None)

                act = jnp.where(is_brutal, act_b, act_lrn)
                tt = jnp.where(is_brutal, tt_b, jnp.int32(-1))

                ks_v = jax.random.split(ks, B)
                next_obs, next_st, _, _, _ = batch_step(ks_v, st, act, is_brutal, tt)

                # Freeze completed games
                def _freeze(old, new):
                    if hasattr(old, "shape") and old.shape == new.shape and old.ndim >= 1 and old.shape[0] == B:
                        m = st.done.reshape((B,) + (1,) * (old.ndim - 1))
                        return jnp.where(m, old, new)
                    return new

                st_out = jax.tree_util.tree_map(_freeze, st, next_st)
                obs_out = jax.tree_util.tree_map(_freeze, obs, next_obs)
                step_cnt_out = step_cnt + live.astype(jnp.int32)
                return (st_out, obs_out, next_carry, step_cnt_out, rng), None

            (st, obs, carry, step_cnt, rng), _ = jax.lax.scan(
                body, (st, obs, carry, step_cnt, rng), None, length=args.chunk
            )
            return st, obs, carry, step_cnt, rng

        return run_chunk

    # Build paired games: each seed twice (team 0, team 1)
    seeds = list(range(args.seed_base, args.seed_base + args.n_seeds))
    pairs = []
    for s in seeds:
        pairs.append((s, 0))
        pairs.append((s, 1))
    total_games = len(pairs)
    B = min(args.batch, total_games)
    if B % 2 != 0:
        B = max(2, B - 1)

    chunk_fn = make_chunk_fn(B)
    results = []
    idx = 0
    batch_idx = 0
    while idx < total_games:
        cur = pairs[idx : idx + B]
        pad = B - len(cur)
        cur_padded = cur + [cur[-1]] * pad
        rst_keys = jnp.stack([jax.random.PRNGKey(s) for s, _ in cur_padded])
        lrn_team = jnp.array([t for _, t in cur_padded], dtype=jnp.int32)

        obs, st = batch_reset(rst_keys, p)
        carry = net.init_carry(B, hdim) if net is not None else jnp.zeros((B, 1), dtype=jnp.float32)
        step_cnt = jnp.zeros((B,), dtype=jnp.int32)
        rng = jax.random.PRNGKey(123456 + batch_idx)

        t_b0 = time.time()
        steps = 0
        while steps < args.max_steps:
            st, obs, carry, step_cnt, rng = chunk_fn(st, obs, carry, lrn_team, step_cnt, rng, params_dev)
            steps += args.chunk
            n_done = int(jnp.sum(st.done[: len(cur)]))
            if steps % (args.chunk * 4) == 0 or n_done == len(cur):
                print(
                    f"[eval] batch={batch_idx} steps={steps} done={n_done}/{len(cur)} elapsed={time.time()-t_b0:.1f}s",
                    flush=True,
                )
            if n_done == len(cur):
                break

        winners = np.asarray(st.winner[: len(cur)])
        dones = np.asarray(st.done[: len(cur)])
        turns = np.asarray(st.turn_count[: len(cur)])
        scnts = np.asarray(step_cnt[: len(cur)])
        alive = np.asarray(st.unit_alive[: len(cur)])  # (len, 2*n_units)

        for i, (sd, lt) in enumerate(cur):
            w = int(winners[i])
            dn = bool(dones[i])
            t0_dead = int(n_units - alive[i, :n_units].sum())
            t1_dead = int(n_units - alive[i, n_units:].sum())
            lrn_kills = t1_dead if lt == 0 else t0_dead
            opp_kills = t0_dead if lt == 0 else t1_dead
            if not dn:
                outcome = "unfinished"
            elif w == lt:
                outcome = "win"
            elif w == (1 - lt):
                outcome = "loss"
            else:
                outcome = "draw"
            results.append({
                "seed": sd,
                "learner_team": lt,
                "outcome": outcome,
                "winner": w,
                "done": dn,
                "turns": int(turns[i]),
                "steps": int(scnts[i]),
                "learner_kills": lrn_kills,
                "brutal_kills": opp_kills,
            })

        idx += len(cur)
        batch_idx += 1

    def summarize(rows):
        n = len(rows)
        w = sum(1 for r in rows if r["outcome"] == "win")
        l = sum(1 for r in rows if r["outcome"] == "loss")
        d = sum(1 for r in rows if r["outcome"] == "draw")
        u = sum(1 for r in rows if r["outcome"] == "unfinished")
        wr = w / n if n else 0.0
        wr_ci = wilson_ci(w, n)
        sr = (w + 0.5 * d) / n if n else 0.0
        sr_ci = wilson_ci(w + 0.5 * d, n)
        return {
            "n_games": n,
            "wins": w,
            "losses": l,
            "draws": d,
            "unfinished": u,
            "win_rate": round(wr, 4),
            "win_rate_ci95": [round(wr_ci[0], 4), round(wr_ci[1], 4)],
            "score_rate": round(sr, 4),
            "score_rate_ci95": [round(sr_ci[0], 4), round(sr_ci[1], 4)],
            "avg_learner_kills": round(float(np.mean([r["learner_kills"] for r in rows])), 3) if n else 0.0,
            "avg_brutal_kills": round(float(np.mean([r["brutal_kills"] for r in rows])), 3) if n else 0.0,
            "avg_turns": round(float(np.mean([r["turns"] for r in rows])), 2) if n else 0.0,
            "avg_steps": round(float(np.mean([r["steps"] for r in rows])), 1) if n else 0.0,
        }

    overall = summarize(results)
    by_team0 = summarize([r for r in results if r["learner_team"] == 0])
    by_team1 = summarize([r for r in results if r["learner_team"] == 1])
    out = {
        "policy": args.policy,
        "ckpt": args.ckpt,
        "greedy": bool(args.greedy),
        "preset": args.preset,
        "seed_base": args.seed_base,
        "n_seeds": args.n_seeds,
        "wall_s": round(time.time() - t_total, 2),
        "ckpt_meta": {k: v for k, v in ckpt_meta.items() if k in ("update", "env_steps", "elapsed_s")},
        "overall": overall,
        "as_team0": by_team0,
        "as_team1": by_team1,
        "games": results,
    }
    print(
        f"[RESULT] {args.policy} ({Path(args.ckpt).name if args.ckpt else 'random'}, greedy={args.greedy}) "
        f"vs exact Brutal | N={overall['n_games']} W={overall['wins']} L={overall['losses']} "
        f"D={overall['draws']} U={overall['unfinished']} | "
        f"WR={overall['win_rate']*100:.1f}% (95% CI {overall['win_rate_ci95'][0]*100:.1f}%-{overall['win_rate_ci95'][1]*100:.1f}%) | "
        f"kills={overall['avg_learner_kills']:.2f} vs {overall['avg_brutal_kills']:.2f} | "
        f"turns={overall['avg_turns']:.1f} steps={overall['avg_steps']:.0f} wall={out['wall_s']:.1f}s",
        flush=True,
    )
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
