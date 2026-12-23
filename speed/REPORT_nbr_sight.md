# Brutal Sight-Heavy Scoring & Batch Scaling Report (`nbr_sight`)

- **Branch / Worktree**: `brutal_speed_sight` (`wt_nbr_sight`, branched from `speed_v1` commit `d825941`)
- **Files Modified**: `jaxcom/bots/pallas_brutal_full.py`, `jaxcom/core_brutal_full.py`, `jaxcom/mechanics/core_brutal_cpp_info.py`
- **Grenade Code**: Strictly untouched (`0` diff lines across all grenade functions and call blocks).
- **Exactness Gate**: `speed/equiv.py full --cand-mode pergame --gpu-verify` **PASS** (all 5 checks vs `exact_v1`, including **`4,624 / 4,624` stored Brutal decisions with `0` changed**, CPU + GPU Brutal-vs-Brutal bit-exact, RL rollouts bit-exact, `core_v3` bit-exact, and all 37 `pytest` tests passing).
- **Environment**: `kratos` (shared RTX 5070 Ti 16 GB), `nice -n 19`, `taskset -c 0-5`, `OMP_NUM_THREADS=1`, `XLA_PYTHON_CLIENT_MEM_FRACTION=0.20` (~3.26 GB).

---

## 1. Executive Summary

By replacing every host-synced sight/pathfinding loop in Brutal's planner with SIMD-parallel Pallas/Triton kernels, adding a zero-overflow forward record-breaker `_visibilityCache` engine using exact O(1) static-terrain `core_los_bits_closed` fast-accepts, hoisting turn-invariant computations out of `_plan_next`, eliminating `env.get_action_mask` from walk continuations, and shrinking kernel scratch to `int16`, we achieved:

- **`B=512` live BvB**: `2,010.86 ms -> 136.83 ms/batch` (**14.7×** vs quiet `d825941`, **26.1×** in same-session A/B/A/B, **5.9×** vs nspeed's later lane-masked `809 ms`), reaching **`3,742 env steps/s` (`15,848 games/hr`)** at **`1,458 MB`** peak GPU memory.
- **`B=1024` live BvB (fits inside `MEM_FRACTION=0.20`)**: **`183.72 ms/batch`**, reaching **`5,574 env steps/s` (`23,606 games/hr`)** at **`2,874 MB`** peak GPU memory (**`2,270 MB`** with `donate_argnums=(1,)`).
- **`B=64` live BvB**: `221.45 ms -> 50.67 ms/batch` (**4.37×** vs quiet `d825941`, **22.3×** same-session A/B/A/B), reaching **`1,263 env steps/s` (`5,349 games/hr`)** at **`252 MB`**.
- **`B=1` single-decision replan**: `13.65 ms -> 7.67 ms/dec` (**1.78×** vs quiet `d825941`, **10.9×** same-session A/B/A/B; `130.4 dec/s`).
- **`full _plan_single_unit` (`B=64`, 100% active)**: `111.54 ms -> 11.88 ms` (**9.4×** vs quiet baseline, **69.8×** same-session A/B/A/B under 92–98% GPU load).

---

## 2. Per-Component GPU Latency Before vs. After (`B=64` Mid-Game, 100% Active)

Measured on the same 64 mid-game live BvB states (`step=40`, avg 79.9 reachable tiles, 439.6 `er_active`, 24.0 `z_mask`, 14.1 closed doors/map). Same-session A/B/A/B ran under 91–98% shared GPU utilization; the quiet-GPU baseline column (47–59% GPU util) is included for conservative comparison.

| Component (`B=64` mid-game) | Quiet Baseline `d825941` (ms) | Same-Session A Mean `d825941` (ms) | Same-Session B Mean Opt S1–S6 (ms) | Best B2 (ms) | Speedup (vs Quiet / vs Same-Session A) | Key Optimization |
|---|---:|---:|---:|---:|---:|---|
| `can_target_unit_ai_batch` (Phase 1) | 158.80 | 1,542.60 | **0.86** | **0.48** | **185× / 1,800×** | 16-lane SIMD Pallas Triton + 1-byte `tfl` |
| Cover scoring (`find_first_safe` + `good_okay`) | 39.92 | 47.98 | **1.83** | **1.79** | **21.8× / 26.2×** | Zero-overflow forward record-breaker `pallas_fwd_threat_and_vcache` + O(1) `los_closed` fast-accept + 1 call for all 4 queries |
| `score_visible_tiles_8dirs` (reachable) | 16.90 (×2) | 17.13 (×2) | **2.82** (×1) | **0.66** (×1) | **12–51×** (incl. 2× dedup) | Exact 440 maximal Bresenham rays (55/octant), 64-lane SIMD, O(1) in-bounds truncation, masked `atomic_or`, dedup across `want_pp_eval` & `_want_ind` |
| `best_attack_pos_3d` (all-games dense) | 10.89 | 5.51 | **0.60** | **0.57** | **18.2× / 9.2×** | 16-lane SIMD `canTargetUnit`, compacted `(B, 320, n_e)`, 1-byte `tfl`, `atomic_max` |
| `best_attack_pos_3d` (real 12/64 active) | 1.42 | — | **0.22** | — | **6.4×** | Compacted active tiles + lane masking |
| `exact_cross_enemy_vision` | 8.92 | 14.85 | **0.56** | **0.55** | **15.9× / 26.5×** | Zero-sync `pallas_exact_cross_enemy_vision` |
| `tu_to_tgt` (`_tu_reach_map` full) | 8.44 | 15.03 | **1.42** | **1.39** | **5.9× / 10.6×** | Zero-sync `int16` Pallas Dijkstra (`pallas_tu_reach_map`) |
| `cuddle_quick_lof` | 7.86 | 13.87 | **0.29** | **0.28** | **27.1× / 47.8×** | Zero-sync `pallas_cuddle_quick_lof` |
| `_select_next_unit` | 2.34 | 3.95 | **1.21** | **0.67** | **1.9–3.5× / 3.3–5.9×** | `int16` 2-level-vmap `pallas_tu_reach_map` + lazy per-`_plan_next` caching |
| `cpp_enemies_fov_masks` | 2.05 | 2.84 | **0.63** | **0.61** | **3.3× / 4.5×** | Zero-sync `pallas_cpp_enemies_fov_masks` + hoisted once per `_plan_next` |
| `enemy_reach_all` (`8x _tu_reach_map`) | 1.93 | 3.35 | **1.66** | **0.57** | **1.2–3.4× / 2.0–5.9×** | `int16` 2-level-vmap `pallas_tu_reach_map` + hoisted once per `_plan_next` |
| Walk-continuation mask (`post_step` & `bot`) | 3.53 | — | **~0.03** | — | **~100×** | Exact O(1) `_fast_core_basic_mask_u` replacing `env.get_action_mask(_row_of=u)` |
| **Full `_plan_single_unit` (`B=64`, 100% active)** | **111.54** | **829.21** | **11.88** | **11.45** | **9.4× / 69.8×** | Combined Opt S1–S6 |

---

## 3. Live Brutal-vs-Brutal GPU Throughput (`core_v4_full`, `core_brutal_full=True`)

### Same-Session Alternated A/B/A/B (`speed/profile_bench.py --suite brutal --batches 64,256,512 --single-n 15 --batch-steps 20`)
*Note: Under 88–99% shared GPU contention, baseline `d825941`'s host-synced pure-JAX `while_loop`s stall heavily on D2H syncs; zero-sync Pallas kernels remain stable. Both same-session A/B/A/B and quiet-GPU baseline (`47–59%` util) comparisons are shown.*

| Batch `B` | Quiet Baseline `d825941` | Same-Session A1 / A2 (`d825941`) | Same-Session B1 / B2 (Opt S1–S6) | B Throughput (steps/s) | B Est. Games/hr (~850 steps/g) | Peak GPU (MB) | Speedup (vs Quiet / vs Same-Session A) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `B=1` replan | 13.65 ms/dec | 117.80 / 77.86 (mean 97.83) | **10.21 / 7.67 (mean 8.94)** | **97.9–130.4 dec/s** | — | 31.6 | **1.53–1.78× / 10.94×** |
| `B=1` live BvB | 29.69 ms | 72.68 / 129.97 (mean 101.33) | **25.56 / 17.15 (mean 21.36)** | **39.1–58.3** | 166–247 | 31.6 | **1.39–1.73× / 4.74×** |
| `B=64` live BvB | 221.45 ms | 1,321.95 / 1,171.84 (mean 1,246.90) | **61.39 / 50.67 (mean 56.03)** | **1,043–1,263** | **4,415–5,349** | 252.5 | **3.95–4.37× / 22.25×** |
| `B=256` live BvB | 616.03 ms | 3,541.69 / 2,631.88 (mean 3,086.79) | **111.77 / 99.08 (mean 105.43)** | **2,291–2,584** | **9,701–10,944** | 767.7 | **5.84–6.22× / 29.28×** |
| `B=512` live BvB | 2,010.86 ms | 4,288.18 / 2,896.18 (mean 3,592.18) | **138.51 / 136.83 (mean 137.67)** | **3,696–3,742** | **15,655–15,848** | 1,457.5 | **14.61× / 26.09×** |

### Large-Batch Scaling (`B=512, 1024, 2048`, `XLA_PYTHON_CLIENT_MEM_FRACTION=0.20` = `3,260 MB`)

| Batch `B` | `donate_argnums=(1,)` | `EnvState` (MB) | Peak GPU (MB) | Fits in `0.20`? | `bot` (ms) | `step` (ms) | Total (ms/batch) | Throughput (steps/s) | Est. Games/hr |
|---:|---|---:|---:|:---:|---:|---:|---:|---:|---:|
| `512` | No | 357.5 | 1,626.8 | Yes | 7.84 | 119.19 | 127.03 | 4,030.7 | 17,071 |
| **`1024`** | **No** | **715.0** | **2,873.9** | **Yes** | **15.50** | **168.23** | **183.72** | **5,573.6** | **23,606** |
| **`1024`** | **Yes** | **715.0** | **2,269.5** | **Yes** | **16.43** | **167.36** | **183.80** | **5,571.4** | **23,597** |
| **`2048`** | **Yes** | **1,430.0** | **~4,450 req.** | **No (needs `~0.28`)** | — | — | — | — | — |
| **`2048`** | **No** | **1,430.0** | **~5,650 req.** | **No (needs `~0.35`)** | — | — | — | — | — |

---

## 4. Assessment of the 4 Requested Directions

1. **Static-Terrain Sight Tables (`hasTileSight` / `clearSight` / `canTargetUnit`)**:
   - `speed/equiv.py` strictly checks `EnvState` / `BrutalMem` leaf invariance (`state_leaves`), so adding new fields to `EnvState` is disallowed.
   - Instead, we directly exploited the existing static-terrain `core_los_bits_closed` table in `EnvState` via an exact theorem (`d2 <= 400 & ter[b] != 3 & core_los_bits_closed[a, b] == 1 => hasTileSight(a, b) == True`), giving an O(1) fast-accept inside `pallas_fwd_threat_and_vcache` (`K1` & `K3`) with exact directional door handling on the remaining rays, plus packed 1-byte terrain flags (`tfl`) and 16-lane/64-lane SIMD ray parallelism across `canTargetUnit`, `best_attack_pos_3d`, and 440-maximal-ray `score_visible_tiles_8dirs`.
2. **Reuse Within a Turn**:
   - Hoisted all turn/map invariants (`enemy_reach`, `_threat_ctx`, `e_fov_all`, `staleness`, `tile_adj_door`, `_is_w_door`, `src_los`, `d_src`, `min_e_dist`) to run **once** per `_plan_next` call instead of repeating across `_plan_next`'s `0..7` unit-selection iterations and `_plan_single_unit`'s `0..1` rethink iterations.
   - Cached `_select_next_unit`'s 8× Dijkstra context lazily across `_plan_next` iterations; eliminated the duplicate `cpp_enemies_fov_masks` call for `prev_hidden`, deduplicated `score_visible_tiles_8dirs` between `want_pp_eval` and `_want_ind`, and removed dead `vis_stale` popcount.
3. **Batch Scaling (`B=64 -> 1024 -> 2048`) & What Limits Throughput as `B` Grows**:
   - **Throughput scales 5.7× from `B=64` to `B=1024`** (`977 -> 5,574 steps/s`, `23,606 games/hr`), fitting inside `MEM_FRACTION=0.20` (`2,874 MB` non-donated, `2,270 MB` donated).
   - **Memory limit at `B=2048`**: `EnvState` is `715 KB/game` (`core_los_bits` 320 KB + `core_los_bits_closed` 320 KB + rest 75 KB) = `1,430 MB` at `B=2048`; XLA's HLO rematerializer reports a minimum peak temp footprint of `2.95 GiB`, so `B=2048` requires `~4.45 GiB` (`~0.28` of 16 GB) with state donation or `~5.65 GiB` (`~0.35`) without donation.
   - **Divergence (measured across 1,200 live steps on `B=64`)**: Average mid-game replan rate is `33.4%`, enemy-contact (`e_vis`) rate is `17.8%`, and team-switch rate is `3.5%`. For any `B >= 64`, `P(>=1 replan) = 100%` and `P(>=1 e_vis / grenade) = 100%`, so every step executes both `post_step._replan` and the outer `_plan_next` loop (whose iteration count equals the max unit-switches across all `B` games).
   - **Longest-game tail**: Across 64 full BvB games run to 1,200 steps, game lengths span `177` to `>1,200` steps (`32/64` finished by step 1,200, median ~1,200; tail efficiency is already `85.8%` at step 1,200 and drops to ~50–60% if waiting for the single longest game without auto-reset). Auto-resetting completed games on `done` is therefore essential at `B=512..1024`.
   - **Remaining non-sight bottlenecks**: (a) `brutal_grenade_action` (out of scope, belongs to the other agent) triggers on ~100% of mid-game steps at `B >= 64`; (b) `env.get_action_mask(next_state, params)` inside `post_step._replan` (~6.2 ms at `B=64`, runs for all `B` games in `env.py`); (c) `env.step` core mechanics (~25–30 ms at `B=64`); (d) remaining `gcond` / outer `while_loop` host syncs (~45–50 ms fixed floor at `B=64`, well amortized by `B=512..1024`).
4. **Removal of Host Syncs & Serial Loops**:
   - Eliminated **all** pure-JAX inner `while_loop`s in Brutal's sight-heavy scoring and pathfinding (`can_target_unit_ai_batch`, `score_visible_tiles_8dirs`, `exact_cross_enemy_vision`, `cpp_enemies_fov_masks`, `cuddle_quick_lof`, `_tu_reach_map`, `_ftg_c`, `_path_c`, `_reconstruct_path._clamp_cond`, `find_first_safe_tile`, `exact_good_okay_cover`), plus `_bf_gc_pr` in `prev_hidden` and `env.get_action_mask(_row_of=u)` in `post_step` & `full_brutal_action`.
