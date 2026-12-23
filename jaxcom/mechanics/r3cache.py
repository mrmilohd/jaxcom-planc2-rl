"""R3 incremental-update caches: self-check support.

JAXCOM_R3_SELFCHECK=1 (read at trace time): every cached / incrementally maintained value is also recomputed from
scratch next to its use and compared per game; mismatches are counted on the host (jax.debug.callback) and a
summary line per tag is printed at exit:  R3SELFCHECK <tag> mismatches=<m> checked=<n>.
The cached value is still the one used, so a self-check run produces the same trajectory as a normal run.
"""
from __future__ import annotations

import atexit
import os

import jax
import jax.numpy as jnp
import numpy as np


def selfcheck_on() -> bool:
    return os.environ.get("JAXCOM_R3_SELFCHECK", "0") == "1"


COUNTS: dict = {}
_SUPPRESS = [0]


class suppress:
    """Trace-time context: no self-check callbacks (custom_vmap regions such as compact_gwhen / compact_map
    do not accept effects)."""

    def __enter__(self):
        _SUPPRESS[0] += 1

    def __exit__(self, *exc):
        _SUPPRESS[0] -= 1


def _report():
    for tag, (m, n) in sorted(COUNTS.items()):
        print(f"R3SELFCHECK {tag} mismatches={m} checked={n}", flush=True)


atexit.register(_report)


def check_equal(tag: str, cached, fresh) -> None:
    """Record whether `cached` == `fresh` (pytrees of arrays; None leaves skipped) for this game."""
    if not selfcheck_on() or _SUPPRESS[0]:
        return
    cl = [x for x in jax.tree_util.tree_leaves(cached) if x is not None]
    fl = [x for x in jax.tree_util.tree_leaves(fresh) if x is not None]
    if not cl:
        return
    assert len(cl) == len(fl), tag
    bad = jnp.bool_(False)
    for a, b in zip(cl, fl):
        a = jnp.asarray(a)
        b = jnp.asarray(b)
        assert a.shape == b.shape and a.dtype == b.dtype, (tag, a.shape, b.shape, a.dtype, b.dtype)
        if jnp.issubdtype(a.dtype, jnp.floating):
            a = jax.lax.bitcast_convert_type(a, jnp.uint32 if a.dtype == jnp.float32 else jnp.uint16)
            b = jax.lax.bitcast_convert_type(b, a.dtype)
        bad = bad | jnp.any(a != b)

    def _cb(x):
        x = np.asarray(x)
        c = COUNTS.setdefault(tag, [0, 0])
        c[0] += int(x.sum())
        c[1] += int(x.size)

    jax.debug.callback(_cb, bad)
