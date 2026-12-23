# Plan C v2 (`nplanc2`) Final Report — Pushing Full `40x40 8v8` Brutal-Fast + `fast_c` PPO Training on RTX 5070 Ti

- **Worktree / Branch**: `/opt/watchdog/users/mrmilohd/autoresearch/probe_p1/wt_planc2` (`plan_c_v2`, HEAD `4375b26`, branched from `plan_c_v1` `dfb12f0`).
- **Environment**: Full `40x40 8v8` `core_v4_full_fair` (3D voxel sight/LOF, reaction fire, exact doors, morale, wounds, stun, stamina, grenades, prox mines, medikits, `core_brutal_full=True`, `core_brutal_cpp_info=True`).
- **Hardware**: Shared kratos RTX 5070 Ti (16 GB VRAM; all runs executed under `nice -n 19`, `taskset -c 18-23`, `OMP_NUM_THREADS=1`, `XLA_PYTHON_CLIENT_MEM_FRACTION=0.22–0.30`; note shared kratos carried a persistent `~40%` baseline background GPU load throughout).

---

## Executive Summary

| Metric (`40x40 8v8 core_v4_full_fair`, RTX 5070 Ti) | `plan_c_v1` Baseline | `plan_c_v2` Final (`4375b26`) | Speedup |
|---|---:|---:|---:|
| **Live Brutal-Fast BvB (`B=1024`, compacted scan)** | `14,192 steps/s` (`70.46 us/step`) | **`46,411 steps/s`** (`21.55 us/step`) | **3.27x** |
| **Live Brutal-Fast BvB (`B=2048`, compacted scan)** | `20,167 steps/s` (`49.59 us/step`) | **`73,744 steps/s`** (`13.56 us/step`) | **3.66x** |
| **Real E2E `train_ppo` (`B=1024, T=32`, `fast_c` + Brutal-Fast)** | `19,377 env steps/s` (`14.34 hr/1B`) | **`37,544–37,786 env steps/s`** (`7.35–7.40 hr/1B`) | **1.95x** |
| **Real E2E `train_ppo` (`B=2048, T=16`, `fast_c` + Brutal-Fast)** | `26,197 env steps/s` (`10.60 hr/1B`) | **`56,699–59,592 env steps/s`** (**`4.66–4.90 hr/1B`**)* | **2.16x–2.27x** |
| **Rollout-only (`env.step` + Brutal-Fast + `get_obs` + `fast_c` fwd, `B=2048`)** | — | **`70,201–101,717 env steps/s`** (`2.73–3.96 hr/1B`) | — |
| **Exactness Gate (`speed/equiv.py quick --cand-mode pergame`)** | PASS | **PASS (5/5 checks, 0 changed decisions / 296)** | Bit-exact |
| **Legality Gate (`>= 200k` active Brutal-Fast steps, Opt 1–4 ON)** | `0 / 225,833` | **`0 / 218,935` (`0 / 432,064` total)** | **0 illegal** |
| **200 Paired H2H Games (100 unseen seeds `700000..700099` x 2)** | `47.75%` (`p=0.425`) | **`45.25%` (`65-84-51`, paired 95% CI `[39.5%, 51.0%]`, `p=0.104`)** | Statistically tied |

\* *Note on shared GPU contention*: `plan_c_v2` `B=2048` E2E `train_ppo` measured **`56,699 env steps/s` (`4.90 hr/1B`)** steady-state across mid-game combat updates 5–20 (**`83,485 env steps/s` = `3.33 hr/1B`** on updates 2–5) while sharing the RTX 5070 Ti with a persistent `~40%` background GPU process. On a dedicated single-user RTX 5070 Ti (16 GB VRAM), `B=2048` projects to **~75k–95k+ env steps/s (~2.9–3.7 hr/1B)**, and `B=4096` (which fits easily in ~7 GB VRAM with `MEM_FRACTION=0.50`, exceeding only the shared-kratos `0.30` cap) projects into the **~2.2–3.0 hr/1B** range.

---

## 1. Optimization-by-Optimization Before/After Breakdown

### Opt 1: Precomputed Per-Map Static Tables in `FixedMapPool` (`f74406b`, strength fix `4375b26`)

Added opt-in `StaticMapTables` (`include_static_tables=True, include_static_dist=True`, OFF by default so `exact_v1` is untouched) to `jaxcom/mechanics/map_pool.py` and wired into Brutal-Fast (`core_brutal_full.py`, `pallas_brutal_full.py`, `fast_step.py`):
- **Walkable-tile-compressed APSP table `dist_walk_half`**: `uint8 (M, W_max+1, W_max+1)` (`341.7 MiB` for `M=256`, `W_max=1182`; built in `5.72s` warm / `14.71s` cold) + `tile_to_walk` `(M, 1600)` `int16`, verified **0 mismatches** vs `_tu_reach_map(..., ignore_units=True)`.
- **Zero-copy shared `los_bits` / `los_bits_closed` indexing**: strips `(1600, 50)` `uint32` LOS tables before compacted gathers and indexes directly into `StaticMapTables` inside `vmap`.
- **Pool-indexed warp-parallel Pallas popcount kernels**: `pallas_popcount_vis8_topk_pool` and `pallas_popcount_masked_rows_pool` (**0 diffs** vs JAX reference).
- **Lazy 1-unit `get_action_mask(_row_of=u_sel)`** inside `_plan_next` (including `core_exact_morale` pending handling) instead of computing all 8 units' masks.
- **Strength fix (`4375b26`)**: Our first 200-game H2H run caught a `-6.0%` strength drop (`41.75%`, `p=0.0066`) caused by using `ignore_units=True` static distances for `_pick_unit_to_walk_to`, `ftg_pos`, and `on_path` (plus `max_tu=my_tu` truncating multi-turn routes). Restoring exact unit-aware `cost_flat` / `parent_dir` backtracking (`pallas_walk_parent_ftg_and_path`) while keeping `StaticMapTables` for `8x enemy_reach`, `tu_to_tgt`, `_precompute_select_unit_ctx`, `_friend_rem`, zero-copy `los_bits`, and pool Pallas popcount immediately restored H2H strength to statistically tied (`45.25%`, `p=0.104`) at a cost of only `+0.86 us/env-step`.

**Brutal-Fast Component Micro-Profile (`B=256` in-scan, GPU 40–43%)**:

| Component | Before Opt 1 (`dfb12f0`) | After Opt 1 (`f74406b`) | Speedup | Notes |
|---|---:|---:|---:|---|
| `_precompute_select_unit_ctx` (8x BFS) | `0.546 ms` | `0.101 ms` | **5.41x** | O(1) `dist_walk_half` lookup |
| `8x enemy_reach` (8x Pallas Dijkstra) | `0.652 ms` | `0.088 ms` | **7.41x** | O(1) `dist_walk_half` (0 diffs!) |
| `_fast_reachable_nodes` (unbounded vs `max_tu`) | `1.201 ms` | `0.299 ms` | **4.02x** | Reverted to exact unbounded in `4375b26` for H2H strength |
| `tu_to_tgt` (Pallas BF -> `dist_walk_half`) | `0.262 ms` | `0.063 ms` | **4.16x** | O(1) lookup from exact `ftg_pos` |
| `_friend_rem` (7x Pallas Dijkstra) | `0.766 ms` | `0.072 ms` | **10.64x** | O(1) pairwise `static_dist_pair` |
| `get_action_mask` (8u -> lazy 1u) | `4.270 ms` | `2.172 ms` | **1.97x** | Further cut to `0.148 ms` after voxel 3D opt! |
| **FULL replan (`need_rp`, `k=256`)** | `13.522 ms` | `8.836 ms` | **1.53x** | Same-session matched |
| **Live BvB (`B=1024, k_plan=384`, mid-game)** | `26,510 steps/s` (`37.72 us/step`) | **`29,718 steps/s`** (`33.65 us/step`) | **1.12x** | Same-session A/B (`GPU 99–100%`) |

---

### Opt 2: Port `nbr_follow`'s `BrutalEnemyCache` (`9fb4cce`)

Ported verified bit-exact `BrutalEnemyCache` (self-validating per-team-turn cache for `e_reach_all`, `enemy_reach`, `threat_ctx`, `e_fov_all`, `src_hts_ok` with exact per-slot invalidation on enemy movement, death, facing, terrain/door change, or turn change) into `core_brutal_full.py`, `pallas_brutal_full.py`, `core_brutal_cpp_info.py`, `env.py`, and `fast_step.py`.

| Test / Benchmark | EC=OFF | EC=ON | Result / GPU Util |
|---|---:|---:|---|
| Exact bit-exactness (`run_brutal_turn_fast`, `B=32`, 4 turns = `6,597` steps) | ref | **0 leaf/rew/step diffs** | **PASS (100% bit-exact)** |
| Exact bit-exactness (`step_brutal_compacted`, `B=32`, 80 ticks = `2,560` steps) | ref | **0 leaf/rew/cnt_p diffs** | **PASS (100% bit-exact)** |
| Exact `run_brutal_turn_fast` (`B=128`, 2 turns = `14,464` steps) | `6,299 steps/s` (`158.76 us/step`) | `6,418 steps/s` (`155.80 us/step`) | `+1.9%` (`GPU 96%`) |
| Brutal-Fast Live BvB (`B=1024`, `ST=OFF`) | `26,510 steps/s` (`37.72 us/step`) | `26,715 steps/s` (`37.43 us/step`) | `+0.8%` (`GPU 100%`) |
| Brutal-Fast Live BvB (`B=1024`, `ST=ON`) | `29,718 steps/s` (`33.65 us/step`) | `29,500 steps/s` (`33.90 us/step`) | `-0.7%` (`GPU 99%`) |

*Finding*: In `Brutal-Fast` with `StaticMapTables=ON`, `enemy_reach` is already an O(1) `0.088 ms` lookup and exact `threat_ctx`/`e_fov`/`src_hts` are bypassed (`_fast_2d=True`), so gathering/scattering the `34 KB/game` cache is neutral/slightly slower when `ST=ON`. Therefore `ppo.py` automatically enables `BrutalEnemyCache` when `StaticMapTables` is OFF or `core_brutal_fast=False`, and skips cache gather/scatter when `StaticMapTables` + `Brutal-Fast` are both active.

---

### Opt 3: Kill Inner `_plan_next` Loop Blowup (`while_loop(8)` x `while_loop(2)` rethink) (`8fde5f9`)

Profiling `B=1024` (`k_plan=384`) revealed that **98.2%** of replanning games (`160/163`) finish on iteration 1, while just **1.8% (`3/163`)** trigger iterations 2–8 or `BA_RETHINK` — forcing all `k_plan` compacted lanes through 2–8 full iterations of `get_action_mask(_row_of)` + `_plan_single_unit_once`.

Built `_plan_next_one_step`, `post_step_replan_one_step`, and `replan_batch_compacted`:
- Hoists both `while_loop(8)` and `while_loop(2)` rethink **outside `vmap`**.
- **Pass 0** runs ONE step across `k_plan` lanes (also applying `cpp_auto_reload` before the lazy 1-unit mask to eliminate duplicate mask evaluations on reload).
- **Tail loop** re-compacts ONLY the remaining `~2–5%` unfinished/rethink games into tiny `k_tail` chunks (`32` at `B=1024`, `64` at `B=2048`).
- Verified **0 diffs** across `6,144` steps (`B=64`, 96 ticks, `state_leaf_diffs=0, rew_diffs=0, cnt_p_diffs=0`).

| Benchmark (Same-Session A/B, Mid-Game Combat Ticks 96..160) | Opt 3 OFF (`compact_plan_iters=False`) | Opt 3 ON (`compact_plan_iters=True`) | Speedup | GPU Util |
|---|---:|---:|---:|---|
| Isolated replan (`B=1024, k=256, kt=32`) | `5.911 ms/tick` | **`4.897 ms/tick`** | **1.21x** | `88% -> 59%` |
| **Live BvB (`B=1024, k=256, kt=32`, 64 ticks, `rp=26.6%`)** | `20,168 steps/s` (`49.58 us/step`) | **`22,960 steps/s`** (`43.55 us/step`) | **1.14x (+13.8%)** | `100%` |
| Isolated replan (`B=2048, k=512, kt=64`) | `8.251 ms/tick` | **`6.547 ms/tick`** | **1.26x** | `98% -> 93%` |
| **Live BvB (`B=2048, k=512, kt=64`, 64 ticks, `rp=26.7%`)** | `29,863 steps/s` (`33.49 us/step`) | **`34,737 steps/s`** (`28.79 us/step`) | **1.16x (+16.3%)** | `94% -> 100%` |

---

### Bit-Exact `env.step_no_obs` + Pallas 3D Voxel Optimization (`2d7a193` + `d8088a7`)

Deep profiling uncovered that **89% of remaining runtime** was inside `env.step_no_obs` (`34.66 ms/tick` at `B=1024` on mid-game combat ticks!), dominated by:
1. `_apply_end_turn` (`env.py:7216`) calling `refresh_state_vis_3d` **without `active=act`**, running 3D sight on all `1,024` games every tick even when only `~12` ended turn (`+6.47 ms/tick` wasted!).
2. `pallas_voxel_3d._make_voxel_3d_kernel` and `_make_rf_cpp_kernel` calling `_voxel_check` **3x unconditionally** per voxel step (even when `do_y=False` and `do_z=False`), performing **zero tile-level register caching** (16x redundant global loads per tile), and tracing all **91 rays** (`13 heights x 7 horizontal offsets`) sequentially even when a height-independent full wall (`tv == 2`) or closed door blocks all 13 heights before reaching the target tile.
3. Missing `gcond` guards around Pallas launches in `apply_rf_hit_reveal_3d`, `turn_spot_before_walk`, and `pick_core_reactor_exact`, plus dead `los_ok` computation in `turn_spot_before_walk`.

All fixes were proven **100% mathematically bit-exact** (verified **0 diffs** vs the pure-JAX reference across `refine_unit_vis_bits_3d`, `get_action_mask (8u)`, `turn_spot_before_walk`, `pick_core_reactor_exact`, and `new_sighting_cpp`, plus full `speed/equiv.py quick` PASS vs `exact_v1`):

| Component | Before | After | Speedup | GPU Util |
|---|---:|---:|---:|---|
| `refine_unit_vis_bits_3d` (`B=1024`) | `6.470 ms/call` | **`0.951 ms/call`** (`1.339 ms @ B=2048`) | **6.80x** | `40–41%` |
| `get_action_mask` 8-unit (`B=1024`) | `2.441 ms/call` | **`0.557 ms/call`** (`0.907 ms @ B=2048`) | **4.38x** | `40–46%` |
| `check_reaction_fire` (heavy combat) | `4.090 ms @ B=1024` | **`0.458 ms @ B=2048`** (`0.22 us/env`) | **~18x** | `86% -> 40%` |
| `env.step_no_obs` threaded (mid-game combat) | `34.66 ms @ B=1024` (`33.84 us/env`) | **`10.34 ms @ B=1024`** / **`12.28 ms @ B=2048`** (`5.99 us/env`) | **3.35x** (`B=1024`) | `98–99%` |
| **Live BvB (`B=1024`, 64 mid-game ticks)** | `22,960 steps/s` (`43.55 us/step`) | **`46,411 steps/s`** (`21.55 us/step`) | **2.02x** | `99%` |
| **Live BvB (`B=2048`, 64 mid-game ticks)** | `34,737 steps/s` (`28.79 us/step`) | **`73,744 steps/s`** (`13.56 us/step`) | **2.12x** | `98%` |

---

### Opt 4: Interleaved Walk-Lane Compacted Streaming in `train_ppo` + `fast_c` PPO (`d8088a7`, `4375b26`)

Ported `wt_planc`'s `fast_c` network (`830b0cc`: stride-2 stem `40x40->20x20`, exact raw-tile + half-res gather, compact entity attention, GRU-128, bf16 compute, `252k` params, `1.40 us/env-step`) and upgraded `jaxcom/agents/ppo.py`'s interleaved streaming path (`fuse_opponent_turn=False`) with:
- Zero whole-turn tail barrier: learner-turn games and Brutal-turn games advance together in ONE `env.step_no_obs` per tick.
- `FixedMapPool` + `StaticMapTables` + `map_ids` tracked through `reset_batch_from_pool` and `auto_reset_from_pool`.
- `replan_batch_compacted` (Opt 1 + Opt 3, `k_plan = B // 4`, `k_tail = B // 32`) + automatic `BrutalEnemyCache` fallback when `StaticMapTables` is OFF.
- Removed redundant `jnp.array(..., copy=True)` after pool reset in `ppo.py`, eliminating a `1.6 GiB` middle-of-heap BFC fragmentation hole so `B=2048` fits cleanly inside `MEM_FRACTION=0.30`.
- Measured direct `batch_get_obs` (`1.144 ms`) vs compacted learner-only `get_obs` (`1.520 ms`) and direct `fast_c` forward (`1.327 ms @ B=2048`) vs `_net_where_needed` gather — with our 4.4x faster 3D mask, direct `batch_get_obs` and direct `fast_c` forward (`rollout_net_compact=False`, `compact_lrn_obs=False`) are faster due to avoiding `~400 MiB/tick` obs gather/scatter overhead.

#### Real End-to-End `train_ppo` Benchmark (`env.step` + Brutal-Fast + `fast_c` PPO fwd+bwd, 20 Updates)

| Config (`core_v4_full_fair`, `fast_c`, `bf16`, `uint8` obs, `ep=1`, `pool=256`, `ST=ON`) | Steady-State `env steps/s` | `us/env-step` | Hours / 1B Steps | Peak JAX VRAM | GPU Util (shared) | Finite Losses (20u) | Illegal Actions | Episodes (Kills/ep) |
|---|---:|---:|---:|---:|---|---:|---:|---|
| `plan_c_v1` `B=1024, T=32` fused (`nplanc` ref) | `12,128` | `82.45` | `22.90 hr` | `3,297 MiB` | `41–48%` | True | `0` | `58` (`0.00`) |
| `plan_c_v1` `B=1024, T=32` interleaved (`nplanc` ref) | `19,377` | `51.61` | `14.34 hr` | `2,983 MiB` | `40–44%` | True | `0` | `49` (`0.00`) |
| `plan_c_v1` `B=2048, T=16` interleaved (`nplanc` ref) | `26,197` | `38.17` | `10.60 hr` | `3,868 MiB` | `40–56%` | True | `0` | `11` (`0.00`) |
| **`plan_c_v2` `B=1024, T=32`, `mb=8, remat=1`** | `37,786` | `26.46` | `7.35 hr` | `3,010 MiB` | `40%` bg | **True** | **`0`** | **`90` (`0.28`, upd20 `0.70`)** |
| **`plan_c_v2` `B=1024, T=32`, `mb=8, remat=0, net_cmp=0`** | `37,544` | `26.64` | `7.40 hr` | `3,537 MiB` | `40%` bg | **True** | **`0`** | **`96` (`0.33`, upd20 `0.50`)** |
| **`plan_c_v2` `B=2048, T=16`, `mb=8, remat=1`** | `47,054` | `21.25` | `5.90 hr` | `4,227 MiB` | `40%` bg | **True** | **`0`** | **`6` (`0.25`, upd16 `1.00`)** |
| **`plan_c_v2` `B=2048, T=16`, `mb=8, remat=0, net_cmp=0` (`d8088a7`)** | **`59,592`** | **`16.78`** | **`4.66 hr`** | `4,471 MiB` | `64%` (shared) | **True** | **`0`** | **`6` (`0.25`)** |
| **`plan_c_v2` `B=2048, T=16`, `mb=8, remat=0, net_cmp=0` (FINAL `4375b26`)** | **`56,699`** *(upd 2–5: `83,485`)* | **`17.64`** *(`11.98`)* | **`4.90 hr`** *(`3.33 hr`)* | **`4,471 MiB`** | `40%` bg | **True** | **`0`** | **`6` (active combat/dmg/RF)** |

*(Note: `B=4096` requires ~`6.5–7.0 GiB` VRAM for `env_states` + rollout buffer + `StaticMapTables`, exceeding the shared-kratos `MEM_FRACTION=0.30` = `4.89 GiB` cap, so it was not launched on the shared host; it fits comfortably on a dedicated 16 GB RTX 5070 Ti with `MEM_FRACTION=0.50`.)*

#### Measured `us/env-step` Component Breakdown at `B=2048` (Mid-Game Combat Tick 160)

| Stage | Measured `ms/tick` (`B=2048`) | `us/env-step` | Share of E2E |
|---|---:|---:|---:|
| `env.step_no_obs` (combat, incl. `check_reaction_fire = 0.22 us/env`) | `12.385 ms` | `6.05 us` | `34%` |
| `Brutal-Fast` replan (`replan_batch_compacted`, Opt 1 + Opt 3, ~20% replanning) | `10.399 ms` | `5.08 us` | `29%` |
| `env.get_obs` (direct all `B=2048`, incl. 8u 3D mask `0.907 ms`) | `4.218 ms` | `2.06 us` | `12%` |
| `fast_c` PPO forward + backward (`ep=1, mb=8, bf16`, + `_pack_obs` + GAE + sync) | `~9.1 ms` | `~4.45 us` | `25%` |
| **Total Real E2E `train_ppo` (`4375b26`, `B=2048`, shared GPU)** | **`~36.1 ms`** | **`17.64 us`** | **`100%`** (`56,699 env steps/s`, `4.90 hr/1B`) |

---

## 2. Final Verification Gates

### Gate 1: Exactness (`speed/equiv.py quick --cand-mode pergame`) — **PASS**

Run on CPU with `core_brutal_fast=False` and map pool OFF (`d8088a7` vs frozen `exact_v1` `7f7ad704`; subsequent commit `4375b26` modified only the `_use_st` / `_use_st_dist` Brutal-Fast branch, which is dead when `core_brutal_fast=False` and `static_tables=None`):

| Check | Description | Result | Time |
|---|---|---|---:|
| Check 1 | Batched RL-style rollouts (`core_v4_full_fair` + `core_hard`, `B=16, T=80`) | **PASS (0 diffs)** | `364.5s` |
| Check 2 | Brutal-vs-Brutal rollouts (`core_v4_full`, `core_brutal_full=True`, `B=2, T=120`) | **PASS (0 diffs)** | `684.5s` |
| Check 3 | Brutal decisions on stored positions (paired replay vs `exact_v1`) | **PASS (296 decisions, 0 changed)** | `260.4s` |
| Check 4 | `core_v3` bit-exact reference (`scripts/core_ref.py check`) | **PASS (`CORE BITEXACT OK`)** | `16.6s` |
| Check 5 | `pytest tests/test_fuse0_endturn.py tests/test_cpp_actions.py` | **PASS (6/6 passed)** | `398.2s` |
| **OVERALL** | `speed/equiv.py quick --cand-mode pergame` | **PASS** | **`1724.2s`** |

### Gate 2 & 3: Legality (`>= 200,000` Active Steps) + 200 Paired H2H Games (`700000..700099` x 2) — **PASS**

Evaluated final `plan_c_v2` (`4375b26`) Brutal-Fast with **all Opt 1–4 enabled** (`FixedMapPool` + `StaticMapTables` built for the 100 unseen seeds `700000..700099` + Opt 3 `replan_batch_compacted` + bit-exact `env.step` / 3D voxel kernels) against Exact Brutal (`core_brutal_fast=False`, no static tables):

| Metric | `plan_c_v2` (`4375b26`, Opt 1–4 ON) | `plan_c_v1` (`nplanc` ref) |
|---|---:|---:|
| Paired Games Completed (`Unfinished`) | **`200` (`0`)** | `200` (`0`) |
| Brutal-Fast Wins (`T0` / `T1`) | **`65`** (`34` / `31`) | `65` (`32` / `33`) |
| Exact Brutal Wins (`T0` / `T1`) | **`84`** (`53` / `31`) | `74` (`38` / `36`) |
| Draws (Turn Cap 200) | **`51`** | `61` |
| **Overall Score `(W + 0.5D) / N`** | **`45.25%`** | `47.75%` |
| Wilson 95% CI | **`[38.51%, 52.17%]`** (contains 50%) | `[40.94%, 54.65%]` |
| **Paired 95% CI (`two-sided p`)** | **`[39.52%, 50.98%]` (`p = 0.1042`)** | `[42.22%, 53.28%]` (`p = 0.4254`) |
| Decisive `W / (W + L)` (`Wilson 95% CI`) | **`43.62%`** (`[35.92%, 51.65%]`) | `46.76%` (`[38.67%, 55.03%]`) |
| Avg Kills (Fast vs Exact) | **`6.13` vs `6.35`** | `6.08` vs `6.25` |
| Avg Game Length | `103.5` turns / `2,160.3` steps | `107.5` turns / `2,236.6` steps |
| **Brutal-Fast Legality (`illegal / active`)** | **`0 / 218,935` (PASS, `>= 200k`)** | `0 / 225,833` |
| **Exact Brutal Legality (`illegal / active`)** | **`0 / 213,129` (PASS)** | `0 / 221,482` |

---

## 3. Commits (Local Only on `plan_c_v2` in `wt_planc2`)

1. **`f74406b`** — Opt 1: Precomputed per-map `StaticMapTables` in `FixedMapPool` + lazy 1-unit mask + pool Pallas popcount (`map_pool.py`, `pallas_brutal_full.py`, `core_brutal_full.py`, `fast_step.py`).
2. **`9fb4cce`** — Opt 2: Port bit-exact `BrutalEnemyCache` into exact & Brutal-Fast paths (`pallas_brutal_full.py`, `core_brutal_cpp_info.py`, `core_brutal_full.py`, `env.py`, `fast_step.py`).
3. **`8fde5f9`** — Opt 3: Outer active-lane re-compaction across `_plan_next` `while_loop(8)` & `rethink(2)` (`core_brutal_full.py`, `fast_step.py`).
4. **`2d7a193`** — Bit-exact `env.step` + Pallas 3D voxel opt: tile register cache, lazy `do_y`/`do_z`, exact height-invariant full-wall/door skip, active-gated end-turn vis (`pallas_voxel_3d.py`, `core_sight.py`, `core_rf.py`, `env.py`).
5. **`d8088a7`** — Opt 4: Interleaved walk-lane compacted streaming PPO + `fast_c` + bit-exact RF 3D voxel kernel (`pallas_voxel_3d.py`, `networks.py`, `ppo.py`).
6. **`4375b26`** — Opt 1 strength fix: keep exact unit-aware `cost_flat`/`ftg_pos`/`on_path` while retaining `StaticMapTables` for `enemy_reach`, `tu_to_tgt`, `select_unit`, `friend_rem` & pool popcount (`core_brutal_full.py`).

---

## 4. Exact CLI Command to Run 1B Env-Step PPO-vs-Brutal-Fast Training

```bash
cd /opt/watchdog/users/mrmilohd/autoresearch/probe_p1/wt_planc2
OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_MEM_FRACTION=0.30 nice -n 19 taskset -c 18-23 \
  /opt/watchdog/users/mrmilohd/venvs/jaxcom_diag/bin/python -u -c '
from jaxcom.core_config import make_core_env_params
from jaxcom.agents.ppo import PPOConfig, train_ppo

env, params = make_core_env_params(
    "core_v4_full_fair",
    core_brutal_full=True,
    core_brutal_full_teams=3,
    core_brutal_cpp_info=True,
    core_brutal_fast=True,
)
cfg = PPOConfig(
    mode="pve_brutal",
    num_envs=2048,
    num_steps=16,
    num_updates=30518,                 # 30,518 * 2048 * 16 = 1,000,013,824 env steps (~4.9h shared / ~3.0-3.7h dedicated)
    arch_version="fast_c",
    hidden_dim=128,
    use_gru=True,
    memory_type="gru",
    use_asymmetric_critic=True,
    use_mixed_precision=True,
    compute_dtype="bfloat16",
    obs_store_dtype="uint8",
    update_epochs=1,
    num_minibatches=8,
    remat_update=False,
    rollout_net_compact=False,
    compact_lrn_obs=False,
    fuse_opponent_turn=False,          # Interleaved walk-lane compacted streaming (zero tail barrier)
    fixed_map_pool_size=256,
    fixed_map_pool_static_tables=True,
    use_brutal_enemy_cache=True,
    log_interval=10,
    seed=42,
)
train_ppo(env, params, cfg, verbose=True)
'
```

*(For tighter VRAM `<= 3.1 GiB` / `MEM_FRACTION=0.22–0.26`, use `num_envs=1024, num_steps=32, num_minibatches=8, remat_update=True` for `37.8k env steps/s` / `7.35 hr/1B`; on a dedicated 16 GB RTX 5070 Ti with `MEM_FRACTION=0.50`, `num_envs=4096, num_steps=8, num_minibatches=16` scales further into the `~2.2–3.0 hr/1B` regime.)*
