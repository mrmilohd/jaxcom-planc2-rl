import argparse
import json
import os
import pickle
import sys
import time

sys.path.insert(0, "/tmp/rishav_jaxcom/runs_planc2/tree")

import jax
from jaxcom.core_config import make_core_env_params
from jaxcom.agents.ppo import PPOConfig, train_ppo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["brutal", "selfplay"], required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--num-envs", type=int, default=2048)
    ap.add_argument("--num-steps", type=int, default=16)
    ap.add_argument("--num-updates", type=int, default=30518)
    ap.add_argument("--ckpt-every-min", type=float, default=30.0)
    ap.add_argument("--ckpt-first-upd", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    ckpt_dir = os.path.join(args.out_dir, "ckpt")
    os.makedirs(ckpt_dir, exist_ok=True)
    metrics_path = os.path.join(args.out_dir, "metrics.jsonl")
    total_steps = args.num_envs * args.num_steps * args.num_updates
    t0 = time.time()
    last_ckpt_t = [t0]
    saved_first = [False]

    model_meta = {
        "kind": args.kind,
        "seed": args.seed,
        "arch_version": "fast_c",
        "hidden_dim": 128,
        "use_gru": True,
        "memory_type": "gru",
        "use_asymmetric_critic": True,
        "compute_dtype": "bfloat16",
    }

    def save_ckpt(path, params, upd, env_steps, elapsed_s):
        host_params = jax.device_get(params)
        payload = {
            "params": host_params,
            "meta": {
                **model_meta,
                "update": int(upd),
                "env_steps": int(env_steps),
                "elapsed_s": float(elapsed_s),
            },
        }
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(payload, f)
        os.replace(tmp, path)
        print(f"[ckpt] saved {path} (upd={upd} steps={env_steps} elapsed={elapsed_s:.1f}s)", flush=True)

    def on_update(upd, params, m_last):
        with open(metrics_path, "a") as f:
            f.write(json.dumps(m_last) + "\n")
        now = time.time()
        elapsed_s = now - t0
        due_first = (not saved_first[0]) and (upd >= args.ckpt_first_upd)
        due_time = (now - last_ckpt_t[0]) >= (args.ckpt_every_min * 60.0)
        if due_first or due_time:
            saved_first[0] = True
            last_ckpt_t[0] = now
            p = os.path.join(ckpt_dir, f"ckpt_upd{int(upd):06d}.pkl")
            save_ckpt(p, params, upd, int(m_last.get("env_steps", upd * args.num_envs * args.num_steps)), elapsed_s)

    if args.kind == "brutal":
        env, params = make_core_env_params(
            "core_v4_full_fair",
            core_brutal_full=True,
            core_brutal_full_teams=3,
            core_brutal_cpp_info=True,
            core_brutal_fast=True,
        )
        cfg = PPOConfig(
            mode="pve_brutal",
            num_envs=args.num_envs,
            num_steps=args.num_steps,
            num_updates=args.num_updates,
            arch_version="fast_c",
            hidden_dim=128,
            use_gru=True,
            memory_type="gru",
            use_asymmetric_critic=True,
            use_mixed_precision=True,
            compute_dtype="bfloat16",
            obs_store_dtype="uint8",
            update_epochs=1,
            num_minibatches=8,
            remat_update=False,
            rollout_net_compact=False,
            compact_lrn_obs=False,
            fuse_opponent_turn=False,
            fixed_map_pool_size=256,
            fixed_map_pool_static_tables=True,
            use_brutal_enemy_cache=True,
            log_interval=10,
            seed=args.seed,
        )
    else:
        env, params = make_core_env_params(
            "core_v4_full_fair",
            core_brutal_full=False,
        )
        cfg = PPOConfig(
            mode="pfsp",
            pfsp_heuristic_prob=0.0,
            train_both_sides=True,
            pfsp_snapshot_interval=40,
            pfsp_max_pool=12,
            num_envs=args.num_envs,
            num_steps=args.num_steps,
            num_updates=args.num_updates,
            arch_version="fast_c",
            hidden_dim=128,
            use_gru=True,
            memory_type="gru",
            use_asymmetric_critic=True,
            use_mixed_precision=True,
            compute_dtype="bfloat16",
            obs_store_dtype="uint8",
            update_epochs=1,
            num_minibatches=8,
            remat_update=False,
            rollout_net_compact=False,
            compact_lrn_obs=False,
            fuse_opponent_turn=False,
            fixed_map_pool_size=256,
            fixed_map_pool_static_tables=False,
            log_interval=10,
            seed=args.seed,
        )

    print(
        f"[launch] kind={args.kind} B={args.num_envs} T={args.num_steps} "
        f"U={args.num_updates} total_steps={total_steps} out={args.out_dir}",
        flush=True,
    )
    res = train_ppo(env, params, cfg, verbose=True, on_update=on_update)
    wall_s = time.time() - t0
    save_ckpt(os.path.join(args.out_dir, "final.pkl"), res["params"], args.num_updates, total_steps, wall_s)
    with open(os.path.join(args.out_dir, "history.pkl"), "wb") as f:
        pickle.dump(res["history"], f)
    summary = {
        "kind": args.kind,
        "updates": args.num_updates,
        "env_steps": total_steps,
        "wall_s": round(wall_s, 2),
        "avg_sps": round(total_steps / max(wall_s, 1e-6), 1),
        "seed": args.seed,
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("[DONE]", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
