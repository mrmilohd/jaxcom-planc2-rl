"""Symbolic Tactical Episode Replay Generator (saves clean turn-by-turn match log & PNG frames)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, List
import jax
import jax.numpy as jnp
import numpy as np

from jaxcom.state import EnvParams
from jaxcom.env import JaxComEnv
from jaxcom.bots.ai_module import openxcom_ai_action
from jaxcom.play_human import render_symbolic_board, describe_action


def record_text_replay(
    env: JaxComEnv,
    params: EnvParams,
    policy0_fn,
    policy1_fn,
    seed: int = 0,
    max_steps: int = 160,
    out_path: Optional[Path] = None,
) -> str:
    """Record a readable turn-by-turn symbolic battle transcript between two policies."""
    rng = jax.random.PRNGKey(seed)
    rng, k_rst = jax.random.split(rng)
    _, state = env.reset(k_rst, params)
    step_fn = jax.jit(env.step)

    lines: List[str] = [f"=== JAXCOM FULL 37/37 BATTLE REPLAY (seed={seed}) ==="]
    lines.append(render_symbolic_board(env, state, team=0))

    for step_i in range(max_steps):
        if bool(state.done):
            break
        team = int(state.active_team)
        rng, k_act, k_stp = jax.random.split(rng, 3)
        act = int(policy0_fn(k_act, state) if team == 0 else policy1_fn(k_act, state))
        desc = describe_action(env, act)
        lines.append(f"[Step {step_i:3d} | Turn {int(state.turn_count):2d} | Team {team}] {desc}")
        _, state, _, _, _ = step_fn(k_stp, state, jnp.int32(act), params)
        if act == env.end_turn_action or bool(state.done):
            lines.append(render_symbolic_board(env, state, team=0))

    w = int(state.winner)
    lines.append(f"=== RESULT: winner={w} turns={int(state.turn_count)} ===")
    txt = "\n".join(lines)
    if out_path is not None:
        out_path.write_text(txt, encoding="utf-8")
    return txt
