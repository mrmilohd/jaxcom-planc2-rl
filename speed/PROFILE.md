# JaxCom Baseline Performance Profile (`exact_v1`, commit `7f7ad70`)

Measured on `kratos` (32 CPU threads, NVIDIA GeForce RTX 5070 Ti 16 GB, JAX `0.12.1`), using `nice -n 19`, `taskset -c 24-31` (≤8 CPU threads), `OMP_NUM_THREADS=1`, and `XLA_PYTHON_CLIENT_MEM_FRACTION=0.45` (~7.3 GB budget). Shared GPU utilization is recorded next to every GPU number.

---

## 1. RL Self-Play `env.step` Throughput & GPU Memory

### 1.1 `core_hard` (`core_v3`, 40×40, 8v8, static bitset FoW)

| Backend | Batch `B` | Single donated `env.step` (ms/batch) | Single `env.step` (env steps/s) | Fused `lax.scan` (ms/batch) | Fused `lax.scan` (env steps/s) | Peak GPU Mem (MB) | Shared GPU Util |
|---|---:|---:|---:|---:|---:|---:|---|
| GPU | 256 | 1.857 | 137,852 | 0.839 (`T=32`) | 304,959 | 619.7 | 98–99% (11.6 GiB total) |
| GPU | 1024 | 2.216 | 462,048 | 2.072 (`T=32`) | 494,188 | 1,857.0 | 99% (11.6 GiB total) |
| GPU | 4096 | 8.032 | 509,943 | 8.021 (`T=32`) | 510,682 | 6,328.1 | 99% (11.6 GiB total) |
| CPU (`1t`) | 64 | 3.883 | 16,484 | 15.896 (`T=16`) | 4,026 | — | CPU |
| CPU (`1t`) | 256 | 14.455 | 17,710 | 74.944 (`T=16`) | 3,416 | — | CPU |

*Note*: `core_hard` already exceeds the 280k env steps/s stretch goal (reaching **511k env steps/s** at `B=4096` even under 99% shared GPU contention), with memory footprint dominated by `EnvState` (~1.54 MB/env; `out_MB = 551 MB` at `B=1024`, `temp_MB = 15.7 MB`).

### 1.2 `core_v4_full_fair` (40×40, 8v8, full C++-verified OpenXcom ruleset)

| Backend | Batch `B` | `env.reset` (ms) | `env.step` (ms/batch) | Throughput (env steps/s) | Notes |
|---|---:|---:|---:|---:|---|
| GPU | 1 (un-vmapped) | 1,327.3 | 1,942.0 | **0.51** | 98% GPU util; `temp_MB=27.3`, `out_MB=0.9` |
| GPU | 16 (vmapped) | >210,000 | >300,000 (timed out) | **<0.05** | `vmap(lax.cond)` explosion in `core_sight.py` + `core_fire_v4.py` |
| GPU | 256 / 1024 / 4096 | — | infeasible on `exact_v1` | — | Blocked by `vmap(lax.cond)` running 3D voxel raycasts for all pairs |
| CPU (`1t`) | 1 (un-vmapped) | 1,140.2 | 179.6 (early) / ~482 (mid-game) | **2.1–5.6** | 89% of time in `get_action_mask` (`core_lof_row_cpp`) |
| CPU (`1t`) | 4 (vmapped) | — | >12,000 | **<0.33** | Same `vmap(lax.cond)` explosion |

**Headline finding**: `core_v4_full_fair` is **~1,000,000× slower per env than `core_hard` on GPU** and completely unusable under `jax.vmap` on `exact_v1`, despite sharing the same O(1) bitset foundation.

---

## 2. Brutal AI (`core_v4_full`, `core_brutal_full=True`) Throughput

| Workload | Backend | Batch `B` | Latency | Throughput | Est. BvB Games/hr (~850 steps/game) | Peak GPU Mem / Util |
|---|---|---:|---:|---:|---:|---|
| Single `_plan_single_unit` (stored mid-game `bank_2012.pkl`, 15 pos) | CPU (`1t`) | 1 | 208.5 ms/dec | 4.8 dec/s | — | CPU |
| Single live `brutal_ai_action` (with walk-plan cache) | CPU (`1t`) | 1 | 288.0 ms/dec | 3.5 dec/s | — | CPU |
| Single live BvB (`bot + step`) | CPU (`1t`) | 1 | 770.5 ms/step | 1.3 steps/s | **5.5 games/hr** | CPU |
| Single `full_brutal_action` (turn 0 replan) | GPU | 1 | 621.4 ms/dec | 1.6 dec/s | — | 240.9 MB, 0% util |
| Batched `full_brutal_action` | GPU | 64 | 5,228.5 ms/batch | **12.2 dec/s** | — | 0% util |
| Batched `full_brutal_action` | GPU | 256 | OOM (>7.93 GiB) | — | — | Exceeded 6.45 GiB remat budget (`31 MB/game`) |

---

## 3. Compile Times (Cold Compilation)

| Function | Preset | Backend | Batch `B` | Cold Compile Time |
|---|---|---|---:|---:|
| `vmap(env.reset)` | `core_hard` | GPU | 256 / 1024 / 4096 | 5.0s / 5.5s / 6.6s |
| `vmap(env.step)` | `core_hard` | GPU | 256 / 1024 / 4096 | 16.8s / 18.7s / 17.0s |
| `make_random_rollout(T=32)` | `core_hard` | GPU | 256 / 1024 / 4096 | 30.0s / 34.6s / 29.6s |
| `vmap(env.step)` | `core_hard` | CPU (`1t`) | 64 / 256 | 7.5s / 7.9s |
| `make_random_rollout(T=16)` | `core_hard` | CPU (`1t`) | 64 / 256 | 38.2s / 49.8s |
| `env.step` (un-vmapped) | `core_v4_full_fair` | GPU / CPU | 1 | **72.4s** / **51.8s** |
| `_plan_single_unit` | `core_v4_full_fair` | GPU / CPU | 1 | **48.4s** / **40.0s** |
| `full_brutal_action` | `core_v4_full` | GPU / CPU | 1 | **56.6s** / **40.8s** |
| `vmap(full_brutal_action)` | `core_v4_full` | GPU | 64 | **74.5s** |
| BvB 1-game `bot + step` | `core_v4_full` | CPU (`1t`) | 1 | **139.3s** |

---

## 4. Per-Component Microbenchmark Breakdown

### 4.1 `env.step` Components: `core_v4_full_fair` (`B=1`, GPU vs CPU) and `core_hard` (`B=1024`, GPU)

| Component | `core_v4_full_fair` GPU `B=1` (ms) | `core_v4_full_fair` CPU `B=1` (ms) | `core_hard` GPU `B=1024` (ms) | Root Cause / Hotspot |
|---|---:|---:|---:|---|
| `get_action_mask` | **465.874** | **159.069** | 0.239 | `core_lof_row_cpp` runs 3D voxel `find_aim_cpp` unconditionally for all 64 `(ally, enemy)` pairs even when `tgt_ok == False`; under `vmap`, `lax.cond(is_pl)` executes BOTH 65-ray player and 16-ray AI modes! |
| `get_obs` (incl. mask) | **640.036** | **158.545** | 1.059 | Dominated by `get_action_mask` on v4; spatial 13ch+8ch f32 scatter on `core_hard` |
| `refine_unit_vis_bits_3d` | **582.066** (×2/step!) | 0.082 (B=1!) | n/a | 256-iter `fori_loop` with `lax.cond(cand[u,e], can_see_unit_3d_cpp)`. On GPU `B=1` launches 256× sequential host-synced loop steps (7,000× slower than CPU!). Under `vmap`, `lax.cond` lowers to `select` and executes up to `256 × 107` 3D voxel Bresenham `while_loop`s unconditionally! |
| `_apply_end_turn` | **588.245** | 2.790 | 2.550* | Calls `refresh_state_vis_3d` -> `refine_unit_vis_bits_3d`! |
| `resolve_he_grenade` (`act=True`) | **98.660** | 0.475 | 2.550* | 3D parabola voxel `while_loop` + ungated `lax.cond(has_free)` running `detonate_core_he_at` under `vmap` |
| `resolve_fire_action` (`act=True`) | **63.496** | 0.729 | 2.565* | 3D voxel `find_aim_cpp` (`vmap` over all 65/16 rays without early exit) + 3-bullet Bresenham |
| `check_reaction_fire` (`act=True`) | 5.083 | 0.550 | 2.578* | 11.3–12.8s compile; 3D sight/LOF checks |
| `turn_spot_before_walk` | 2.702 | 0.096 | n/a | Uses `compact_gwhen` (good!), but `fori_loop(0, 16)` + `lax.cond` inside |
| `apply_rf_hit_reveal_3d` | 2.247 | 0.101 | n/a | Plain `lax.cond(any(cand))` (explodes under `vmap`!) |
| `refresh_core_lighting_bits` | 0.458 | 0.080 | n/a | Runs 16×40×40 sqrt personal light + 16-unit FOV gather TWICE per step even in Day mode (`world_shade <= 5`) where `eff_shade == 0` everywhere! |
| **Full `env.step(turn)`** | **1,942.040** | **179.581** | 4.066* (2.07 donated) | Sum of above (`refine` ×2 + `get_obs`/`mask`) |

*\*On `core_hard` `B=1024`, standalone component calls without state donation pay ~2.5 ms just to copy the full `EnvState` (~330 MB `core_los_bits`); donated full `env.step` is `2.072 ms`.*

### 4.2 Brutal AI (`core_brutal_full`) Components (`B=1`, GPU vs CPU)

| Component | GPU `B=1` (ms) | CPU `B=1` (ms) | Compile GPU / CPU (s) | Root Cause / Hotspot |
|---|---:|---:|---:|---|
| `_cpp_reachable_nodes` | **571.353** | 9.946 | 1.86 / 1.36 | **96.8% of GPU Brutal AI!** Serial binary-heap Dijkstra (`while_loop` → `fori_loop(8)` → heap `while_loop`) + serial GCC `std::sort` introsort/heapsort/insertion-sort in `while_loop`! |
| `_tu_reach_map(full)` | 1.814 | ~0.4 | 1.00 / — | Vectorized Bellman-Ford — **315× faster than `_cpp_reachable_nodes` on GPU!** |
| `_select_next_unit` | 1.693 | 3.159 | 1.46 / 0.93 | Calls 8× `_tu_reach_map(iters=1600)` (unbounded to full map instead of `tu_u + 1` step; `vmap(lax.cond(elig))` runs for all 8 units!) |
| `_update_tracking` | 0.509 | — | 0.92 / — | Fast |
| `_plan_single_unit` | **590.138** | **77.575** (208.5 mid-game) | 48.42 / 40.02 | Dominated by `_cpp_reachable_nodes` on GPU; on CPU mid-game dominated by 8× `_enemy_reach_one` (`iters=1600`), Phase-2 tile search (`enemy_should_be_visible`, `cuddle_quick_lof`, `hasTileSight`, grenade search), and evaluating Phase 2 even when Phase 1 already hits under `vmap` |
| `full_brutal_action` | **621.435** | **93.887** | 56.55 / 40.77 | `vmap(B=64)` = **5,228.5 ms/batch** (`12.2 dec/s`) on GPU |

---

## 5. Ranked Optimization Plan (Largest Win First)

1. **Opt 1 — Eliminate `vmap(lax.cond)` & unpruned 3D raycast explosions in `core_v4_full_fair` (`core_sight.py`, `core_fire_v4.py`, `env.py`, `core_he.py`)**:
   - Gate `core_lof_row_cpp` on `tgt_ok & (snap|aimed|auto TU)` via `compact_gwhen` + compact active-pair loop + unified player/AI early-exit ray loop (`find_aim_cpp`).
   - Rewrite `refine_unit_vis_bits_3d` and `apply_rf_hit_reveal_3d` to use `compact_gwhen(jnp.any(cand), ...)` + `while_loop` over ONLY `cand == True` pairs + unified player/AI ray loop (eliminating all 256-iter `fori_loop` and `vmap(lax.cond)` explosions).
   - Gate `env.py:4320` post-RF `refine_unit_vis_bits_3d` with `compact_gwhen(_rf_vis_chg, ...)`, and `core_he.py:916` overflow detonation with `gcond(act & can_throw & ~has_free, ...)`.
   - **Expected win**: **100×–10,000× speedup** on `core_v4_full_fair` GPU batched `env.step` (enabling `B=256/1024/4096` RL self-play on GPU!) and **5–20×** on CPU `B=1`.
2. **Opt 2 — Fast Day-mode lighting & incremental FOV/unpack + `env.step` / `get_obs` hot-path cleanup (`core_lighting.py`, `env.py`, `core_rf.py`, `combat.py`)**:
   - Skip 16×40×40 sqrt personal light & full-squad FOV rebuild when `world_shade <= 5` (where `eff_shade == 0`, `bright_bits == all-1s`, `dusk_bits == all-1s` identically); update only acting unit + turned reactors; unpack only changed units' `unit_visible` rows.
   - Gate rare action branches (`_shoot_c`, `_throw_he_c`, `_throw_flare_c`, `door_toggle`, `step_melee`, `step_medikit`, `step_prox`) cleanly with `compact_gwhen` / `gwhen` and optimize `get_obs` spatial/entity construction for BOTH `core_hard` and `core_v4_full_fair`.
   - **Expected win**: Push `core_v4_full_fair` toward **150k–300k+ env steps/s** and `core_hard` toward **600k–900k+ env steps/s** on RTX 5070 Ti.
3. **Opt 3 — Replace/accelerate `_cpp_reachable_nodes` & Brutal pathfinding (`core_brutal_full.py`)**:
   - Bound `_select_next_unit` and `_enemy_reach_one` Bellman-Ford by `max_tu` (converges in ~15–20 iters instead of full-map ~60 iters!) + skip ineligible units via `compact_gwhen` / early exit.
   - Optimize `_cpp_reachable_nodes` (and `_introsort` / Dijkstra) — exact bit-for-bit identical `(tu_arr, parent_dir, en_arr, cvis, node_ord)` without thousands of sequential scalar GPU kernel launches (e.g., vectorized bucketed wavefront or fast exact algorithm + fast `node_ord` / Pallas or pure-JAX optimizations).
   - **Expected win**: **10×–50× speedup** on GPU Brutal AI (single & batched `B=64/256`).
4. **Opt 4 — Brutal AI Phase-1/Phase-2 batch gating, memory reduction (`B=256` fits in <2 GB!), tile-search pruning, and compile-time reduction (`core_brutal_full.py`, `core_brutal_cpp_info.py`)**:
   - Batch-gate Phase 2 tile search (`compact_gwhen`) when Phase 1 already decides an immediate attack; batch-gate `full_brutal_action` replan when walk-plan cache hits!
   - Shrink giant intermediate buffers so `B=256` runs without OOM; eliminate duplicate `core_los_bits` / `enemy_should_be_visible` / `cuddle_quick_lof` work; reduce compile time via `jax.checkpoint` / unroll / deduplicated helpers.
5. **Opt 5 — End-to-end RL & BvB rollout fusion + XLA flags (`fast_step.py`, `brutal_full_bvb.py`)**.
