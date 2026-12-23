"""Brutal-vs-Brutal from banked game-judge states right before a recorded Brutal HE throw (seed, idx), run with
brutal_think=True until the throwing side's END_TURN: grenade stored, then exploding at END_TURN.
usage: fuse0_bvb_bank.py DATA_DIR RULECHECK_DIR MAXSTEPS seed:idx ..."""
import sys, time, jax, jax.numpy as jnp, numpy as np
sys.path.insert(1, sys.argv[2])
from state_io import load_game, reconstruct_state
from jaxcom.core_config import make_core_env_params
from jaxcom.bots.brutal_ai import brutal_ai_action
from jaxcom.mechanics.core_he import init_core_he
from pathlib import Path

env, p = make_core_env_params("core_v4_full_fair", core_brutal_full=True)
data = Path(sys.argv[1]); MAXS = int(sys.argv[3])
step = jax.jit(lambda k, s, a: env.step(k, s, a, p, brutal_think=True)[1])
act = jax.jit(lambda k, s: brutal_ai_action(env, k, s, p))
from jaxcom.core_brutal_full import init_mem
for spec in sys.argv[4:]:
    seed, idx = map(int, spec.split(":"))
    st = init_core_he(reconstruct_state(load_game(seed, data)[1], idx), p)
    if getattr(st, "core_ai_mem", None) is None:
        st = st.replace(core_ai_mem=init_mem(env, p, st))
    team0 = int(st.active_team); key = jax.random.PRNGKey(seed * 1000 + idx); t0 = time.time()
    stored_seen = 0
    for t in range(MAXS):
        key, k1, k2 = jax.random.split(key, 3)
        a = act(k1, st); a = a[0] if isinstance(a, tuple) else a
        s2 = step(k2, st, a)
        g0, g1 = int((st.core_gren_fuse == 0).sum()), int((s2.core_gren_fuse == 0).sum())
        hp0 = int(jnp.where(st.unit_alive, st.unit_hp, 0).sum()); hp1 = int(jnp.where(s2.unit_alive, s2.unit_hp, 0).sum())
        et = int(s2.active_team) != int(st.active_team)
        if g1 > g0:
            stored_seen += g1 - g0
            print(f"{seed}:{idx} t={t} STORED grenade at {np.asarray(s2.core_gren_pos)[np.asarray(s2.core_gren_fuse)==0].tolist()} hp_change={hp0-hp1} (RF possible)", flush=True)
        if et:
            print(f"{seed}:{idx} t={t} END_TURN team {int(st.active_team)}->{int(s2.active_team)} grenades {g0}->{g1} "
                  f"hp_lost={hp0-hp1} deaths={int(st.unit_alive.sum()-s2.unit_alive.sum())} done={bool(s2.done)} {time.time()-t0:.0f}s", flush=True)
        st = s2
        if et and stored_seen:
            break
        if bool(st.done):
            print(f"{seed}:{idx} done at t={t}"); break
    leaves = [x for x in jax.tree_util.tree_leaves(st) if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating)]
    print(f"{seed}:{idx} RESULT stored={stored_seen} nan={any(bool(jnp.any(~jnp.isfinite(x))) for x in leaves)}", flush=True)
