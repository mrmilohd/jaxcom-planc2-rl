"""jaxcom: Hardware-accelerated OpenXcom Skirmish RL environment in JAX."""

# R9.3: Automatically activate the persistent JAX compilation cache on package import
# (opt-out via JAXCOM_AUTO_CACHE=0 or JAX_ENABLE_COMPILATION_CACHE=0).
from jaxcom.compile_utils import (
    auto_configure_compile_cache,
    configure_compile_cache,
    aot_compile_and_save,
    load_aot_executable,
    load_or_compile_aot,
    apply_xla_flags,
    cache_stats,
)

auto_configure_compile_cache()

from jaxcom.rules import load_openxcom_rules, RulesTable
from jaxcom.state import EnvParams, EnvState, TacticalStats
from jaxcom.env import JaxComEnv

__all__ = [
    "load_openxcom_rules",
    "RulesTable",
    "EnvParams",
    "EnvState",
    "TacticalStats",
    "JaxComEnv",
    "auto_configure_compile_cache",
    "configure_compile_cache",
    "aot_compile_and_save",
    "load_aot_executable",
    "load_or_compile_aot",
    "apply_xla_flags",
    "cache_stats",
]
