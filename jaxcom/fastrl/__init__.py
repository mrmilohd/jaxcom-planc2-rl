"""jaxcom.fastrl: algorithm-agnostic fast RL plumbing for JaxCom (trainspeed).

  opponents.make_opponent(kind, env)      -> opponent policy (brutal / greedy / tactical / openxcom / frozen net / self)
  collector.make_collector(...)           -> jitted rollout collector (any Flax apply_fn), map-pool resets,
                                             learner-only compact net forward, stored learner carry
  collector.turn_gae(...)                 -> alternating-turn GAE (learner ticks only)
  collector.pack_learner_ticks(...)       -> drop opponent ticks, pack learner ticks into (L, rows) sequences
  loop.make_train(...)                    -> whole loop (collect + algorithm update) jitted, lax.scan over
                                             `chunk` updates per host call, metrics fetched once per chunk
An algorithm only supplies init(rng)->algo_state, policy_params(algo_state), update(algo_state, batch, rng).
See examples/ppo.py and examples/reinforce.py.
"""
from jaxcom.fastrl.opponents import make_opponent
from jaxcom.fastrl.collector import (
    make_collector,
    turn_gae,
    pack_learner_ticks,
    pack_learner_indices,
    gather_packed_mb,
    seq_apply,
)
from jaxcom.fastrl.loop import make_train, make_async_train
from jaxcom.fastrl.defaults import B8192_DEFAULTS, FASTRL_DEFAULTS, FASTRL_PRESETS, get_fastrl_preset
