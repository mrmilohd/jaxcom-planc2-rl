"""Default hyperparameters and presets for jaxcom.fastrl (R4.3: B=8192 + memory-safe chunk=1)."""
from __future__ import annotations

from typing import Any, Dict

# Recommended high-throughput B=8192 preset (65,536 env-steps/update; ~15,259 updates = 1B steps).
# Short T=8 rollout horizon + lazy minibatch packing + chunk=1 keeps rollout VRAM ~4-5 GB so B=8192
# fits alongside the policy network once state/obs memory cuts land.
B8192_DEFAULTS: Dict[str, Any] = {
    "num_envs": 8192,
    "num_steps": 8,
    "chunk": 1,
    "hidden_dim": 256,
    "opponent": "brutal",
    "team0_frac": 0.5,
    "compact": True,
    "reset_pool": True,
    "obs_dtype": "float16",
    "lr": 4e-4,
    "epochs": 1,
    "minibatches": 16,     # ~3,200 learner ticks/mb (~4,096 total ticks/mb)
    "pack_len": 8,
    "pack_frac": 0.8,
    "gamma": 0.997,
    "lam": 0.97,
    "clip": 0.2,
    "vf_coef": 0.5,
    "ent_coef": 0.003,
    "recurrent": False,
    "lazy_pack": True,
}

FASTRL_PRESETS: Dict[str, Dict[str, Any]] = {
    "b1024": {
        **B8192_DEFAULTS,
        "num_envs": 1024,
        "num_steps": 16,
        "lr": 3e-4,
        "minibatches": 2,
        "pack_len": 16,
    },
    "b4096": {
        **B8192_DEFAULTS,
        "num_envs": 4096,
        "num_steps": 8,
        "lr": 3.5e-4,
        "minibatches": 8,
        "pack_len": 8,
    },
    "b8192": dict(B8192_DEFAULTS),
}

FASTRL_DEFAULTS: Dict[str, Any] = dict(B8192_DEFAULTS)


def get_fastrl_preset(name: str = "b8192", **overrides: Any) -> Dict[str, Any]:
    if name not in FASTRL_PRESETS:
        raise ValueError(f"Unknown fastrl preset {name!r}; expected one of {sorted(FASTRL_PRESETS)}")
    cfg = dict(FASTRL_PRESETS[name])
    cfg.update(overrides)
    return cfg
