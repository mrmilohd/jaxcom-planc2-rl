"""JAX compilation cache, AOT executable serialization, and XLA flag utilities for JaxCom (R9.3).

Ported from fix_neonA/jaxcom/compile_utils.py and wired into jaxcom/__init__.py plus all training,
evaluation, and benchmark entry points so repeated runs hit the on-disk persistent cache immediately:
1. Persistent on-disk JAX + XLA autotune caches hit across restarts and git worktrees
   (via ``configure_compile_cache`` / ``auto_configure_compile_cache``, with
   ``min_compile_time_secs=0.0``, ``min_entry_size_bytes=-1``, and ``include_metadata_in_key=False``).
2. Pre-compiled executables (e.g., ``vmap(env.step)``, ``vmap(env.reset)``, ``vmap(brutal_ai_action)``)
   can be compiled ahead of time (AOT) and serialized to a single file with
   ``jax.experimental.serialize_executable`` for near-instant reload (via ``aot_compile_and_save`` /
   ``load_aot_executable`` / ``load_or_compile_aot``).
3. XLA compile-time flags can be configured without triggering known runtime regressions documented
   in ``FULLHOT_REPORT.md`` (section 8):
   - NEVER enable ``CONDITIONAL`` or ``WHILE`` CUDA command buffers (0.57x-0.58x slower per-call).
   - NEVER enable ``WHILE_LOOP_UNROLLING_AUTO_UNROLL`` (0.84x slower).
   - NEVER disable command buffers or raise ``--xla_gpu_graph_min_graph_size`` (0.64x-0.76x slower).
   - Keep jaxlib 0.12.1 runtime defaults; only tune compile-side levers such as
     ``--xla_gpu_force_compilation_parallelism`` or (when dev/compile speed is prioritized and
     verified runtime-neutral) ``--xla_gpu_autotune_level=0``.
"""

from __future__ import annotations

import logging
import os
import pickle
import shlex
import warnings
import zlib
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import jax

logger = logging.getLogger(__name__)

_AOT_MAGIC_RAW = b"JXCAOT01"
_AOT_MAGIC_ZLIB = b"JXCAOTZ1"
_AOT_FORMAT_VERSION = 1

_AUTO_CONFIGURED = False

# XLA flags proven to regress full-game JaxCom runtime in FULLHOT_REPORT.md §8
_REGRESSING_XLA_SUBSTRINGS: tuple[tuple[str, str], ...] = (
    (
        "CONDITIONAL",
        "FULLHOT_REPORT.md §8: CONDITIONAL in --xla_gpu_enable_command_buffer regresses runtime to 0.57x-0.58x.",
    ),
    (
        "WHILE_LOOP_UNROLLING_AUTO_UNROLL",
        "FULLHOT_REPORT.md §8: --xla_gpu_enable_while_loop_unrolling=WHILE_LOOP_UNROLLING_AUTO_UNROLL regresses runtime to 0.84x.",
    ),
    (
        "--xla_gpu_graph_min_graph_size=",
        "FULLHOT_REPORT.md §8: overriding --xla_gpu_graph_min_graph_size regresses runtime to 0.57x-0.76x.",
    ),
)


def _default_cache_dir() -> str:
    env_dir = os.environ.get("JAX_COMPILATION_CACHE_DIR") or os.environ.get("JAXCOM_CACHE_DIR")
    if env_dir:
        return os.path.abspath(os.path.expanduser(env_dir))
    # Share the standard autoresearch cache directory when present (matches integ/bench.sh)
    jaxspeed_root = os.path.expanduser("~/autoresearch/jaxspeed")
    if os.path.isdir(jaxspeed_root):
        return os.path.abspath(os.path.join(jaxspeed_root, ".jaxcache"))
    xdg = os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache"))
    return os.path.abspath(os.path.join(xdg, "jaxcom", "jax_cache"))


def configure_compile_cache(
    cache_dir: str | os.PathLike[str] | None = None,
    *,
    min_compile_time_secs: float = 0.0,
    min_entry_size_bytes: int = -1,
    enable_xla_caches: str | None = "all",
    include_metadata_in_key: bool = False,
    explain_cache_misses: bool = False,
    max_size_bytes: int | None = None,
    disable_full_tracebacks: bool = False,
) -> str:
    """Configure JAX's persistent on-disk compilation cache so every compiled entry hits immediately.

    Call as early as possible in process startup (before the first ``jax.jit`` compilation).

    Args:
        cache_dir: Directory for cached executables. Defaults to ``$JAX_COMPILATION_CACHE_DIR``,
            ``$JAXCOM_CACHE_DIR``, ``~/autoresearch/jaxspeed/.jaxcache`` (if workspace exists),
            or ``~/.cache/jaxcom/jax_cache``.
        min_compile_time_secs: Minimum compile time in seconds required before writing an entry.
            ``0.0`` (default) caches every compiled computation, including reset and helper kernels.
        min_entry_size_bytes: Minimum entry size in bytes (``-1`` default disables size floor so
            small entries and filesystem defaults never skip caching).
        enable_xla_caches: Value for ``jax_persistent_cache_enable_xla_caches`` (e.g. ``"all"`` or
            ``"xla_gpu_per_fusion_autotune_cache_dir"``). Pass ``None`` to leave untouched.
        include_metadata_in_key: If ``False`` (default), file paths and line numbers are excluded
            from cache keys so hits transfer cleanly across git worktrees and sandboxes.
        explain_cache_misses: If ``True``, emit JAX warnings explaining every cache miss.
        max_size_bytes: Optional LRU size cap in bytes (``-1`` = unlimited).
        disable_full_tracebacks: If ``True``, sets ``jax_include_full_tracebacks_in_locations=False``
            to reduce MLIR location metadata overhead during tracing/lowering of large graphs.

    Returns:
        Absolute path to the configured compilation cache directory.
    """
    resolved = os.path.abspath(os.path.expanduser(str(cache_dir))) if cache_dir is not None else _default_cache_dir()
    os.makedirs(resolved, exist_ok=True)

    # Set env var as well so any child processes inherit the same cache directory.
    os.environ["JAX_COMPILATION_CACHE_DIR"] = resolved

    jax.config.update("jax_enable_compilation_cache", True)
    try:
        from jax.experimental.compilation_cache import compilation_cache as _cc
        _cc.set_cache_dir(resolved)
    except Exception:
        jax.config.update("jax_compilation_cache_dir", resolved)

    jax.config.update("jax_persistent_cache_min_compile_time_secs", float(min_compile_time_secs))
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", int(min_entry_size_bytes))
    jax.config.update("jax_compilation_cache_include_metadata_in_key", bool(include_metadata_in_key))
    jax.config.update("jax_explain_cache_misses", bool(explain_cache_misses))

    if enable_xla_caches is not None:
        try:
            jax.config.update("jax_persistent_cache_enable_xla_caches", str(enable_xla_caches))
        except AttributeError:
            pass

    if max_size_bytes is not None:
        try:
            jax.config.update("jax_compilation_cache_max_size", int(max_size_bytes))
        except AttributeError:
            pass

    if disable_full_tracebacks:
        try:
            jax.config.update("jax_include_full_tracebacks_in_locations", False)
        except AttributeError:
            pass

    return resolved


def auto_configure_compile_cache(force: bool = False) -> str | None:
    """Idempotent one-shot startup hook called by ``jaxcom/__init__.py`` and all entry points.

    Opt-out via ``JAXCOM_AUTO_CACHE=0`` or ``JAX_ENABLE_COMPILATION_CACHE=0`` / ``false``.
    Optional env tuning:
      - ``JAX_COMPILATION_CACHE_DIR`` / ``JAXCOM_CACHE_DIR``
      - ``JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS`` (default ``0.0``)
      - ``JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES`` (default ``-1``)
      - ``JAXCOM_EXPLAIN_CACHE_MISSES=1``
      - ``JAXCOM_XLA_PROFILE=balanced|fast_compile`` (applied before backend init only)
    """
    global _AUTO_CONFIGURED
    if _AUTO_CONFIGURED and not force:
        return os.environ.get("JAX_COMPILATION_CACHE_DIR") or _default_cache_dir()

    if os.environ.get("JAXCOM_AUTO_CACHE", "1").strip().lower() in ("0", "false", "no", "off"):
        return None
    if os.environ.get("JAX_ENABLE_COMPILATION_CACHE", "1").strip().lower() in ("0", "false", "no", "off"):
        return None

    xla_profile = os.environ.get("JAXCOM_XLA_PROFILE", "").strip()
    if xla_profile in ("balanced", "fast_compile"):
        try:
            from jax._src import xla_bridge
            if not getattr(xla_bridge, "_backends", None):
                apply_xla_flags(profile=xla_profile, preserve_existing=True)
        except Exception:
            pass

    min_t = float(os.environ.get("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0") or 0.0)
    min_sz_env = os.environ.get("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES")
    min_sz = int(min_sz_env) if (min_sz_env is not None and min_sz_env != "") else -1
    explain = os.environ.get("JAXCOM_EXPLAIN_CACHE_MISSES", "0") == "1"
    no_tb = os.environ.get("JAXCOM_DISABLE_FULL_TRACEBACKS", "0") == "1"

    try:
        resolved = configure_compile_cache(
            min_compile_time_secs=min_t,
            min_entry_size_bytes=min_sz,
            enable_xla_caches=None,  # integ3: "all" shares XLA autotune/kernel caches across builds -> not bit-exact vs ref
            include_metadata_in_key=True,
            explain_cache_misses=explain,
            disable_full_tracebacks=no_tb,
        )
        _AUTO_CONFIGURED = True
        return resolved
    except Exception as exc:  # pragma: no cover
        logger.debug("auto_configure_compile_cache skipped: %s", exc)
        return None


def reset_compile_cache() -> None:
    """Reset JAX's in-process persistent cache handle so a subsequent ``configure_compile_cache`` re-initializes it."""
    global _AUTO_CONFIGURED
    _AUTO_CONFIGURED = False
    from jax.experimental.compilation_cache import compilation_cache as _cc
    _cc.reset_cache()


def cache_stats(cache_dir: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Return file count and total disk usage (bytes) for the persistent compilation cache directory."""
    resolved = os.path.abspath(os.path.expanduser(str(cache_dir))) if cache_dir is not None else _default_cache_dir()
    n_files = 0
    total_bytes = 0
    if os.path.isdir(resolved):
        for root, _, files in os.walk(resolved):
            for name in files:
                p = os.path.join(root, name)
                try:
                    total_bytes += os.path.getsize(p)
                    n_files += 1
                except OSError:
                    pass
    return {"path": resolved, "files": n_files, "bytes": total_bytes}


def _backend_info(backend: Any = None) -> tuple[str, str]:
    try:
        devs = jax.devices(backend) if (backend is None or isinstance(backend, str)) else backend.devices()
        if devs:
            d0 = devs[0]
            return str(getattr(d0, "platform", "unknown")), str(getattr(d0, "device_kind", "unknown"))
    except Exception:
        pass
    return "unknown", "unknown"


def _jaxlib_version() -> str:
    try:
        import jaxlib
        return str(jaxlib.__version__)
    except Exception:
        return "unknown"


def _ensure_jitted(
    fn: Callable[..., Any],
    *,
    static_argnums: int | Sequence[int] | None = None,
    static_argnames: str | Sequence[str] | None = None,
    donate_argnums: int | Sequence[int] | None = None,
) -> Any:
    if hasattr(fn, "lower") and static_argnums is None and static_argnames is None and donate_argnums is None:
        return fn
    jit_kw: dict[str, Any] = {}
    if static_argnums is not None:
        jit_kw["static_argnums"] = static_argnums
    if static_argnames is not None:
        jit_kw["static_argnames"] = static_argnames
    if donate_argnums is not None:
        jit_kw["donate_argnums"] = donate_argnums
    return jax.jit(fn, **jit_kw)


def aot_compile_and_save(
    fn: Callable[..., Any],
    *example_args: Any,
    path: str | os.PathLike[str],
    example_kwargs: Mapping[str, Any] | None = None,
    static_argnums: int | Sequence[int] | None = None,
    static_argnames: str | Sequence[str] | None = None,
    donate_argnums: int | Sequence[int] | None = None,
    compiler_options: Mapping[str, Any] | None = None,
    compress: bool = False,
    metadata: Mapping[str, Any] | None = None,
) -> jax.stages.Compiled:
    """AOT-compile ``fn`` for ``example_args`` and serialize the binary executable to ``path``."""
    from jax.experimental import serialize_executable

    jitted = _ensure_jitted(
        fn,
        static_argnums=static_argnums,
        static_argnames=static_argnames,
        donate_argnums=donate_argnums,
    )
    kw = dict(example_kwargs) if example_kwargs is not None else {}
    lowered = jitted.lower(*example_args, **kw)
    if compiler_options is not None:
        compiled = lowered.compile(compiler_options=dict(compiler_options))
    else:
        compiled = lowered.compile()

    serialized_bytes, in_tree, out_tree = serialize_executable.serialize(compiled)
    platform, device_kind = _backend_info()
    payload = {
        "format_version": _AOT_FORMAT_VERSION,
        "jax_version": str(jax.__version__),
        "jaxlib_version": _jaxlib_version(),
        "platform": platform,
        "device_kind": device_kind,
        "metadata": dict(metadata) if metadata is not None else {},
        "serialized": serialized_bytes,
        "in_tree": in_tree,
        "out_tree": out_tree,
    }

    raw = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    out_path = Path(os.path.abspath(os.path.expanduser(str(path))))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
    try:
        with open(tmp_path, "wb") as f:
            if compress:
                f.write(_AOT_MAGIC_ZLIB)
                f.write(zlib.compress(raw, level=1))
            else:
                f.write(_AOT_MAGIC_RAW)
                f.write(raw)
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return compiled


def _read_aot_payload(path: str | os.PathLike[str]) -> dict[str, Any]:
    in_path = Path(os.path.abspath(os.path.expanduser(str(path))))
    with open(in_path, "rb") as f:
        header = f.read(len(_AOT_MAGIC_RAW))
        body = f.read()
    if header == _AOT_MAGIC_RAW:
        payload = pickle.loads(body)
    elif header == _AOT_MAGIC_ZLIB:
        payload = pickle.loads(zlib.decompress(body))
    else:
        raise ValueError(f"Unrecognized AOT executable header in {in_path}: {header!r}")
    if not isinstance(payload, dict) or payload.get("format_version") != _AOT_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported AOT format version in {in_path}: {payload.get('format_version') if isinstance(payload, dict) else type(payload)}"
        )
    return payload


def read_aot_metadata(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read AOT artifact metadata (versions, platform, device kind, user metadata, blob size) without loading onto device."""
    in_path = Path(os.path.abspath(os.path.expanduser(str(path))))
    payload = _read_aot_payload(in_path)
    return {
        "path": str(in_path),
        "file_bytes": in_path.stat().st_size,
        "blob_bytes": len(payload["serialized"]),
        "format_version": payload["format_version"],
        "jax_version": payload["jax_version"],
        "jaxlib_version": payload["jaxlib_version"],
        "platform": payload["platform"],
        "device_kind": payload["device_kind"],
        "metadata": payload.get("metadata", {}),
    }


def load_aot_executable(
    path: str | os.PathLike[str],
    *,
    backend: Any = None,
    execution_devices: Sequence[Any] | None = None,
    verify_platform: bool = True,
) -> jax.stages.Compiled:
    """Deserialize and load a pre-compiled JAX executable saved by ``aot_compile_and_save``."""
    from jax.experimental import serialize_executable

    payload = _read_aot_payload(path)
    if verify_platform:
        cur_platform, cur_kind = _backend_info(backend)
        saved_platform = payload.get("platform", "unknown")
        if saved_platform != "unknown" and cur_platform != "unknown" and saved_platform != cur_platform:
            raise ValueError(
                f"AOT executable platform mismatch: saved on {saved_platform!r} "
                f"({payload.get('device_kind')}), current backend is {cur_platform!r} ({cur_kind})."
            )
    return serialize_executable.deserialize_and_load(
        payload["serialized"],
        payload["in_tree"],
        payload["out_tree"],
        backend=backend,
        execution_devices=execution_devices,
    )


def load_or_compile_aot(
    fn: Callable[..., Any],
    *example_args: Any,
    path: str | os.PathLike[str],
    force_recompile: bool = False,
    backend: Any = None,
    execution_devices: Sequence[Any] | None = None,
    verify_platform: bool = True,
    **compile_kwargs: Any,
) -> tuple[jax.stages.Compiled, bool]:
    """Load an AOT executable from ``path`` if available, else compile and save it."""
    out_path = Path(os.path.abspath(os.path.expanduser(str(path))))
    if (not force_recompile) and out_path.is_file():
        return (
            load_aot_executable(
                out_path,
                backend=backend,
                execution_devices=execution_devices,
                verify_platform=verify_platform,
            ),
            True,
        )
    compiled = aot_compile_and_save(fn, *example_args, path=out_path, **compile_kwargs)
    return compiled, False


def _merge_xla_flags(existing: str | None, updates: Sequence[str]) -> str:
    tokens = shlex.split(existing) if existing else []
    by_key: dict[str, str] = {}
    order: list[str] = []
    for tok in tokens:
        key = tok.split("=", 1)[0]
        if key not in by_key:
            order.append(key)
        by_key[key] = tok
    for tok in updates:
        key = tok.split("=", 1)[0]
        if key not in by_key:
            order.append(key)
        by_key[key] = tok
    return " ".join(by_key[k] for k in order)


def recommended_xla_flags(
    profile: str = "balanced",
    *,
    compilation_parallelism: int | None = None,
    autotune_level: int | None = None,
    existing_flags: str | None = None,
) -> str:
    """Build a runtime-safe ``XLA_FLAGS`` string tuned for JaxCom compilation speed."""
    if profile not in ("default", "balanced", "fast_compile"):
        raise ValueError(f"Unknown XLA flag profile {profile!r}; expected 'default', 'balanced', or 'fast_compile'.")

    updates: list[str] = []
    if profile in ("balanced", "fast_compile"):
        if compilation_parallelism is None:
            cpu_cnt = os.cpu_count() or 4
            compilation_parallelism = max(1, min(8, cpu_cnt // 2))
        if compilation_parallelism > 0:
            updates.append(f"--xla_gpu_force_compilation_parallelism={int(compilation_parallelism)}")
    elif compilation_parallelism is not None and compilation_parallelism > 0:
        updates.append(f"--xla_gpu_force_compilation_parallelism={int(compilation_parallelism)}")

    if autotune_level is None and profile == "fast_compile":
        autotune_level = 0
    if autotune_level is not None:
        if not (0 <= int(autotune_level) <= 4):
            raise ValueError(f"autotune_level must be in 0..4, got {autotune_level!r}")
        updates.append(f"--xla_gpu_autotune_level={int(autotune_level)}")

    return _merge_xla_flags(existing_flags, updates)


def apply_xla_flags(
    profile: str = "balanced",
    *,
    compilation_parallelism: int | None = None,
    autotune_level: int | None = None,
    preserve_existing: bool = True,
) -> str:
    """Apply ``recommended_xla_flags(...)`` into ``os.environ['XLA_FLAGS']`` before JAX backend init."""
    try:
        from jax._src import xla_bridge
        if getattr(xla_bridge, "_backends", None):
            warnings.warn(
                "JAX backend is already initialized; updating os.environ['XLA_FLAGS'] will not "
                "affect the active XLA compiler instance (only child processes).",
                RuntimeWarning,
                stacklevel=2,
            )
    except Exception:
        pass

    base = os.environ.get("XLA_FLAGS") if preserve_existing else None
    merged = recommended_xla_flags(
        profile=profile,
        compilation_parallelism=compilation_parallelism,
        autotune_level=autotune_level,
        existing_flags=base,
    )
    if merged:
        os.environ["XLA_FLAGS"] = merged
    return merged


def inspect_xla_flags(flags_str: str | None = None) -> dict[str, Any]:
    """Parse ``XLA_FLAGS`` and warn about flags known to regress JaxCom full-game runtime."""
    raw = os.environ.get("XLA_FLAGS", "") if flags_str is None else flags_str
    tokens = shlex.split(raw) if raw else []
    parsed: dict[str, str | bool] = {}
    for tok in tokens:
        if "=" in tok:
            k, v = tok.split("=", 1)
            parsed[k] = v
        else:
            parsed[tok] = True

    flag_warnings: list[str] = []
    for needle, msg in _REGRESSING_XLA_SUBSTRINGS:
        if needle in raw:
            flag_warnings.append(msg)
    if "--xla_gpu_enable_command_buffer=" in parsed or parsed.get("--xla_gpu_enable_command_buffer") == "":
        flag_warnings.append(
            "FULLHOT_REPORT.md §8: disabling --xla_gpu_enable_command_buffer regresses runtime to 0.64x."
        )
    if "WHILE" in str(parsed.get("--xla_gpu_enable_command_buffer", "")):
        flag_warnings.append(
            "FULLHOT_REPORT.md §8: WHILE in --xla_gpu_enable_command_buffer regresses runtime to 0.57x-0.58x."
        )

    return {
        "raw": raw,
        "flags": parsed,
        "warnings": flag_warnings,
        "runtime_safe": len(flag_warnings) == 0,
    }


__all__ = [
    "apply_xla_flags",
    "aot_compile_and_save",
    "auto_configure_compile_cache",
    "cache_stats",
    "configure_compile_cache",
    "inspect_xla_flags",
    "load_aot_executable",
    "load_or_compile_aot",
    "read_aot_metadata",
    "recommended_xla_flags",
    "reset_compile_cache",
]
