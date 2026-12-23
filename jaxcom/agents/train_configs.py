"""Training configuration presets for large-batch (up to B=8192) JaxCom PPO/BC training (R4.3).

Filters optional fields against PPOConfig / BCConfig dataclass definitions so presets remain
forward- and backward-compatible across branch merges (e.g. trainspeed pack_len/stored_carry,
R4.1 overlap_rollout_update, R4.2 smaller/bf16 network options).
"""
from __future__ import annotations

from typing import Any, Dict

from jaxcom.agents.bc import BCConfig
from jaxcom.agents.ppo import PPOConfig


def make_full_game_params(rules, base_params=None):
    """Build full single-floor JaxCom EnvParams (every single-floor enable_* flag on; multi_storey/elevation off)."""
    if base_params is None:
        from jaxcom.rules import WEAPON_LASER_RIFLE, WEAPON_PLASMA_PISTOL, ARMOR_PERSONAL, ARMOR_SECTOID
        from jaxcom.state import EnvParams

        base_params = EnvParams(
            rules=rules,
            enable_fow=True,
            enable_reaction_fire=True,
            enable_directional_armor=True,
            enable_morale=True,
            enable_grenades=True,
            enable_destructible_cover=True,
            asymmetric_mode=True,
            world_shade=15,
            team0_weapon_id=WEAPON_LASER_RIFLE,
            team1_weapon_id=WEAPON_PLASMA_PISTOL,
            team0_armor_id=ARMOR_PERSONAL,
            team1_armor_id=ARMOR_SECTOID,
            map_mode=3,
            close_start_prob=0.75,
            max_turns=64,
            max_steps_per_turn=48,
            win_reward=20.0,
            draw_penalty_mult=1.25,
            dmg_weight=0.06,
            kill_weight=2.5,
            death_weight=2.5,
            turn_penalty=0.02,
        )
    skip = ("multi_storey", "elevation")
    flags = {
        f: True
        for f in base_params.__dataclass_fields__
        if f.startswith("enable_") and not any(s in f for s in skip)
    }
    return base_params.replace(**flags)


# Calibrated PPO recipes (1B env steps = 15,259 updates at 8192x8).
# 1 epoch + pack_len + stored_carry + rollout_net_compact avoids off-policy zero-carry drift while
# keeping per-minibatch sample counts (~3,200 learner ticks) in the kratos-validated stability band.
TRAINING_PRESETS: Dict[str, Dict[str, Any]] = {
    "b1024": {
        "ppo": dict(
            mode="pfsp_brutal",
            num_envs=1024,
            num_steps=16,
            num_updates=61036,     # ~1B env steps
            update_epochs=1,
            num_minibatches=2,
            lr=3.0e-4,
            lr_end_frac=0.25,
            gamma=0.997,
            gae_lambda=0.97,
            clip_eps=0.20,
            ent_coef=0.003,
            ent_coef_end=0.001,
            kl_anchor_coef=0.05,
            hidden_dim=256,
            use_gru=True,
            use_asymmetric_critic=True,
            train_both_sides=True,
            team0_env_frac=0.50,
            t0_draw_bonus=21.0,
            repeat_kneel_penalty=0.25,
            reverse_turn_penalty=0.25,
            premature_end_penalty=0.60,
            pfsp_heuristic_prob=0.65,
            pfsp_snapshot_interval=40,
            pfsp_max_pool=12,
            alpha_start=1.0,
            alpha_end=0.25,
            unroll_steps=1,
            reset_pool=True,
            pack_len=16,
            pack_frac=0.80,
            rollout_net_compact=True,
            stored_carry=True,
            enable_difficulty_curriculum=False,
        ),
        "bc": dict(
            num_envs=1024,
            num_steps=16,
            num_updates=80,
            update_epochs=2,
            num_minibatches=8,
            lr=7e-4,
            gamma=0.997,
            gae_lambda=0.97,
            vf_coef=0.05,
            ent_coef=0.004,
            hidden_dim=256,
            use_gru=True,
            use_asymmetric_critic=True,
            train_both_sides=True,
            bc_all_ticks=True,
            dagger_start_frac=0.50,
            dagger_end_prob=0.25,
            unroll_steps=1,
        ),
        "full_game": False,
    },
    "b4096": {
        "ppo": dict(
            mode="pfsp_brutal",
            num_envs=4096,
            num_steps=8,
            num_updates=30518,     # ~1B env steps (32,768 steps/update)
            update_epochs=1,
            num_minibatches=8,
            lr=3.5e-4,
            lr_end_frac=0.25,
            gamma=0.997,
            gae_lambda=0.97,
            clip_eps=0.20,
            ent_coef=0.003,
            ent_coef_end=0.001,
            kl_anchor_coef=0.05,
            hidden_dim=256,
            use_gru=True,
            use_asymmetric_critic=True,
            train_both_sides=True,
            team0_env_frac=0.50,
            t0_draw_bonus=21.0,
            repeat_kneel_penalty=0.25,
            reverse_turn_penalty=0.25,
            premature_end_penalty=0.60,
            pfsp_heuristic_prob=0.65,
            pfsp_snapshot_interval=30,
            pfsp_max_pool=12,
            alpha_start=1.0,
            alpha_end=0.25,
            unroll_steps=1,
            reset_pool=True,
            pack_len=8,
            pack_frac=0.80,
            rollout_net_compact=True,
            stored_carry=True,
            enable_difficulty_curriculum=False,
        ),
        "bc": dict(
            num_envs=4096,
            num_steps=8,
            num_updates=40,
            update_epochs=2,
            num_minibatches=16,
            lr=8e-4,
            gamma=0.997,
            gae_lambda=0.97,
            vf_coef=0.05,
            ent_coef=0.004,
            hidden_dim=256,
            use_gru=True,
            use_asymmetric_critic=True,
            train_both_sides=True,
            bc_all_ticks=True,
            dagger_start_frac=0.50,
            dagger_end_prob=0.25,
            unroll_steps=1,
        ),
        "full_game": False,
    },
    "b8192": {
        "ppo": dict(
            mode="pfsp_brutal",
            num_envs=8192,
            num_steps=8,           # 65,536 env-steps/update; short T=8 keeps rollout buffer <= ~5 GB
            num_updates=15259,     # ~1B env steps (1,000,013,824 steps)
            update_epochs=1,
            num_minibatches=16,    # 4,096 env-ticks / ~3,200 packed learner ticks per minibatch
            lr=4.0e-4,
            lr_end_frac=0.25,
            gamma=0.997,
            gae_lambda=0.97,
            clip_eps=0.20,
            ent_coef=0.003,
            ent_coef_end=0.001,
            kl_anchor_coef=0.05,
            hidden_dim=256,
            use_gru=True,
            use_asymmetric_critic=True,
            train_both_sides=True,
            team0_env_frac=0.50,
            t0_draw_bonus=21.0,
            repeat_kneel_penalty=0.25,
            reverse_turn_penalty=0.25,
            premature_end_penalty=0.60,
            pfsp_heuristic_prob=0.65,
            pfsp_snapshot_interval=20,
            pfsp_max_pool=12,
            alpha_start=1.0,
            alpha_end=0.25,
            unroll_steps=1,
            reset_pool=True,
            pack_len=8,
            pack_frac=0.80,
            rollout_net_compact=True,
            stored_carry=True,
            enable_difficulty_curriculum=False,
        ),
        "bc": dict(
            num_envs=4096,         # BC stores full (T, E) labels; 4096x8 = 32,768 steps/upd fits cleanly
            num_steps=8,
            num_updates=30,
            update_epochs=2,
            num_minibatches=16,
            lr=9e-4,
            gamma=0.997,
            gae_lambda=0.97,
            vf_coef=0.05,
            ent_coef=0.004,
            hidden_dim=256,
            use_gru=True,
            use_asymmetric_critic=True,
            train_both_sides=True,
            bc_all_ticks=True,
            dagger_start_frac=0.50,
            dagger_end_prob=0.25,
            unroll_steps=1,
        ),
        "full_game": False,
    },
}
TRAINING_PRESETS["full_b8192"] = {
    "ppo": dict(TRAINING_PRESETS["b8192"]["ppo"]),
    "bc": dict(TRAINING_PRESETS["b8192"]["bc"]),
    "full_game": True,
}


def _filter_dataclass_kwargs(cls, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    valid = set(cls.__dataclass_fields__.keys())
    return {k: v for k, v in kwargs.items() if k in valid}


def make_ppo_config(preset: str = "b8192", **overrides: Any) -> PPOConfig:
    if preset not in TRAINING_PRESETS:
        raise ValueError(f"Unknown preset {preset!r}; expected one of {sorted(TRAINING_PRESETS)}")
    raw = dict(TRAINING_PRESETS[preset]["ppo"])
    raw.update(overrides)
    return PPOConfig(**_filter_dataclass_kwargs(PPOConfig, raw))


def make_bc_config(preset: str = "b8192", **overrides: Any) -> BCConfig:
    if preset not in TRAINING_PRESETS:
        raise ValueError(f"Unknown preset {preset!r}; expected one of {sorted(TRAINING_PRESETS)}")
    raw = dict(TRAINING_PRESETS[preset]["bc"])
    raw.update(overrides)
    return BCConfig(**_filter_dataclass_kwargs(BCConfig, raw))
