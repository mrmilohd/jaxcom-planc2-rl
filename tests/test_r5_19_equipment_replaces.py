import jax
import jax.numpy as jnp
import numpy as np

from jaxcom.env import JaxComEnv
from jaxcom.packed import pack_state
from jaxcom.state import EnvParams
from jaxcom.rules import load_openxcom_rules
from jaxcom.mechanics.combat import apply_blast_wounds_and_morale
from jaxcom.mechanics.equipment import (
    resolve_blaster_launch,
    resolve_c4_throw,
    toggle_carry_unconscious_body,
    prime_held_grenade,
    drop_held_weapon,
)


def _full_params() -> EnvParams:
    rules = load_openxcom_rules()
    kw = {"rules": rules}
    excl = {"enable_multi_storey", "enable_elevation"}
    for f in EnvParams.__dataclass_fields__:
        if f.startswith("enable_") and f not in excl:
            kw[f] = True
    return EnvParams(**kw)


def test_r5_19_equipment_and_blast_wounds_smoke():
    params = _full_params()
    env = JaxComEnv(height=12, width=12, units_per_team=4)
    keys = jax.random.split(jax.random.PRNGKey(19), 4)
    _, states = jax.vmap(lambda k: env.reset(k, params))(keys)
    # Give units blaster/C4/grenades/unconscious bodies so every branch executes.
    n_u = states.unit_alive.shape[1]
    states = states.replace(
        unit_tu=jnp.full_like(states.unit_tu, 60),
        unit_ammo=jnp.full_like(states.unit_ammo, 5),
        unit_he_grenades=jnp.full_like(states.unit_he_grenades, 2),
        unit_c4_count=jnp.full_like(states.unit_c4_count, 2),
        unit_unconscious=states.unit_unconscious.at[:, 1].set(True),
        unit_alive=states.unit_alive.at[:, 1].set(False),
        unit_pos=states.unit_pos.at[:, 1].set(states.unit_pos[:, 0]),
        explosive_terrain=None,
    )
    packed = jax.vmap(pack_state)(states)

    def _tgt(s):
        return jnp.clip(s.unit_pos[0] + jnp.array([1, 1], dtype=jnp.int32), 0, s.terrain.shape[0] - 1)

    s1, *_ = jax.jit(jax.vmap(lambda s: (lambda r: (r[0].unpack(), *r[1:]))(resolve_blaster_launch(s, params, jnp.int32(0), _tgt(s)))))(packed)
    s2, *_ = jax.jit(jax.vmap(lambda s: (lambda r: (r[0].unpack(), *r[1:]))(resolve_c4_throw(s, params, jnp.int32(0), _tgt(s), jnp.int32(0)))))(packed)
    s3, *_ = jax.jit(jax.vmap(lambda s: (lambda r: (r[0].unpack(), *r[1:]))(resolve_c4_throw(s, params, jnp.int32(0), _tgt(s), jnp.int32(2)))))(packed)
    s4, did_cb = jax.jit(jax.vmap(lambda s: (lambda r: (r[0].unpack(), r[1]))(toggle_carry_unconscious_body(s, params, jnp.int32(0)))))(packed)
    s5, did_pg = jax.jit(jax.vmap(lambda s: (lambda r: (r[0].unpack(), r[1]))(prime_held_grenade(s, params, jnp.int32(0), jnp.int32(1)))))(packed)
    s6, did_dw = jax.jit(jax.vmap(lambda s: (lambda r: (r[0].unpack(), r[1]))(drop_held_weapon(s, params, jnp.int32(0)))))(packed)
    net_d = jnp.where(jnp.arange(n_u) < 4, jnp.int32(35), jnp.int32(0))
    hit_m = jnp.arange(n_u) < 4
    s7 = jax.jit(jax.vmap(lambda s: apply_blast_wounds_and_morale(jax.random.PRNGKey(99), s, params, net_d, hit_m, s.unit_alive).unpack()))(packed)

    assert did_cb.shape == (4,)
    assert np.all(np.asarray(did_pg))
    assert np.all(np.asarray(s7.unit_wounds) >= 0)
    assert s1.unit_hp.shape == (4, n_u)
    assert s2.unit_hp.shape == (4, n_u)
    assert s3.ground_grenade_timer.shape == (4, 12, 12)
    assert s4.unit_carrying_body.shape == (4, n_u)
    assert s5.unit_primed_grenade.shape == (4, n_u)
    assert s6.unit_weapon_id.shape == (4, n_u)
    assert did_dw.shape == (4,)
