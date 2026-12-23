"""Tests for R9.3 compile_utils + automatic persistent compilation cache across entry points."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp

import jaxcom
from jaxcom.compile_utils import (
    aot_compile_and_save,
    auto_configure_compile_cache,
    cache_stats,
    configure_compile_cache,
    inspect_xla_flags,
    load_aot_executable,
    read_aot_metadata,
    recommended_xla_flags,
    reset_compile_cache,
)


def test_auto_configure_and_xla_flag_helpers():
    # Importing jaxcom auto-configures the persistent compilation cache
    assert jax.config.jax_enable_compilation_cache is True
    assert float(jax.config.jax_persistent_cache_min_compile_time_secs) == 0.0
    assert int(jax.config.jax_persistent_cache_min_entry_size_bytes) == -1
    assert jax.config.jax_compilation_cache_include_metadata_in_key is False

    bal = recommended_xla_flags("balanced", compilation_parallelism=4)
    assert "--xla_gpu_force_compilation_parallelism=4" in bal
    assert inspect_xla_flags(bal)["runtime_safe"] is True

    fast = recommended_xla_flags("fast_compile", compilation_parallelism=4)
    assert "--xla_gpu_autotune_level=0" in fast
    assert inspect_xla_flags(fast)["runtime_safe"] is True

    bad = inspect_xla_flags("--xla_gpu_enable_command_buffer=FUSION,CONDITIONAL,WHILE")
    assert bad["runtime_safe"] is False
    assert len(bad["warnings"]) >= 2


def test_cross_process_persistent_cache_hit_and_aot_bitexact():
    repo_root = str(Path(__file__).resolve().parents[1])
    with tempfile.TemporaryDirectory(prefix="jaxcom_r93_cache_") as tmp:
        cache_dir = os.path.join(tmp, "jax_cache")
        aot_path = os.path.join(tmp, "step_aot.bin")
        out_cold = os.path.join(tmp, "cold.npz")
        out_warm = os.path.join(tmp, "warm.npz")

        worker_code = r"""
import os, sys, time, json
import numpy as np
import jax, jax.numpy as jnp
import jaxcom
from jaxcom import JaxComEnv, EnvParams, load_openxcom_rules

out_npz = sys.argv[1]
env = JaxComEnv(height=12, width=12)
params = EnvParams(rules=load_openxcom_rules())
reset = jax.jit(jax.vmap(env.reset, in_axes=(0, None)))
step = jax.jit(jax.vmap(env.step, in_axes=(0, 0, 0, None)))

t0 = time.perf_counter()
obs, st = reset(jax.random.split(jax.random.PRNGKey(7), 4), params)
acts = jnp.argmax(obs["action_mask"].astype(jnp.int32), axis=-1).astype(jnp.int32)
obs2, st2, rew, done, _ = step(jax.random.split(jax.random.PRNGKey(8), 4), st, acts, params)
jax.block_until_ready(rew)
dt = time.perf_counter() - t0
np.savez(out_npz, rew=np.asarray(rew), done=np.asarray(done), upos=np.asarray(st2.unit_pos), mask=np.asarray(obs2["action_mask"]))
print(json.dumps({"dt": dt, "cache_dir": os.environ.get("JAX_COMPILATION_CACHE_DIR", "")}))
"""
        env_sub = dict(os.environ)
        env_sub["JAX_PLATFORMS"] = "cpu"
        env_sub["PYTHONPATH"] = repo_root
        env_sub["JAX_COMPILATION_CACHE_DIR"] = cache_dir
        env_sub["JAXCOM_AUTO_CACHE"] = "1"

        # 1) Cold process populates the persistent cache automatically on `import jaxcom`
        r_cold = subprocess.run([sys.executable, "-c", worker_code, out_cold], env=env_sub, check=True, capture_output=True, text=True)
        info_cold = json.loads(r_cold.stdout.strip().splitlines()[-1])
        stats_after_cold = cache_stats(cache_dir)
        assert stats_after_cold["files"] > 0 and stats_after_cold["bytes"] > 0, stats_after_cold

        # 2) Warm process hits the persistent cache automatically & matches bit-for-bit
        r_warm = subprocess.run([sys.executable, "-c", worker_code, out_warm], env=env_sub, check=True, capture_output=True, text=True)
        info_warm = json.loads(r_warm.stdout.strip().splitlines()[-1])
        print(f"R9.3 cold={info_cold['dt']:.2f}s warm={info_warm['dt']:.2f}s cache_files={stats_after_cold['files']}")

        d_cold = np.load(out_cold)
        d_warm = np.load(out_warm)
        for k in d_cold.files:
            np.testing.assert_array_equal(d_warm[k], d_cold[k])

        # 3) AOT serialize & reload bit-exact check on vmap(env.step)
        env = jaxcom.JaxComEnv(height=12, width=12)
        params = jaxcom.EnvParams(rules=jaxcom.load_openxcom_rules())
        obs, st = jax.jit(jax.vmap(env.reset, in_axes=(0, None)))(jax.random.split(jax.random.PRNGKey(7), 4), params)
        acts = jnp.argmax(obs["action_mask"].astype(jnp.int32), axis=-1).astype(jnp.int32)
        ks = jax.random.split(jax.random.PRNGKey(8), 4)
        step_v = jax.vmap(env.step, in_axes=(0, 0, 0, None))

        comp = aot_compile_and_save(step_v, ks, st, acts, params, path=aot_path, compress=True, metadata={"test": "r93"})
        meta = read_aot_metadata(aot_path)
        assert meta["metadata"]["test"] == "r93" and meta["blob_bytes"] > 0
        loaded = load_aot_executable(aot_path)
        ref_out = comp(ks, st, acts, params)
        got_out = loaded(ks, st, acts, params)
        for a, b in zip(jax.tree_util.tree_leaves(got_out), jax.tree_util.tree_leaves(ref_out)):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
