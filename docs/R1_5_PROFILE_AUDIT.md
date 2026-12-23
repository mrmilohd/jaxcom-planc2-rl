# R1.5 Audit: Remaining D2H Copies, Kernel Launches, and CUDA-Graph Updates per Step

Tool: `scripts/prof_r1_5_audit.py` (works on any saved JAX profiler trace + HLO dump via `--prefix`, or records a fresh trace on the integrated build via `--record --out <prefix> --batch 1024 --steps 20 --cfg B`).

## Executive Summary (Latest Available Traces: `B5_B1024` 17:35 IST & `prof_c3_B512`)

| Metric (per step) | `prof_c3_B512` (Pallas c3, B=512, per-call) | `B5_B1024` (Kernels B5, B=1024, per-call) | Primary Root Cause |
|---|---:|---:|---|
| GPU `MemcpyD2H` (predicate readbacks) | **26.9/step** | **34.5/step** | Host `while`/`cond` predicates (`compact_gwhen`, `_run_oxce_rf`, `gcond`/`gwhen`) |
| Host `BUFFER_FLUSH` syncs | **55.2/step** (22.5 ms) | **15.1/step** (3.0 ms) | Per-cond/while host waits on D2H predicate |
| Host `DevicePut` / H2D scalar puts | **138.0/step** (7.4 ms) | **41.4/step** (10.1 ms) | Per-call Python-scalar `EnvParams` + undonated inputs (removed in `lax.scan` / R1.6) |
| GPU kernel launches | **9,517–10,758/step** | **2,324–4,328/step** | `packed.py` restacks (fixed in c4/c5), `compact_gwhen` scatters, JFA lighting, `get_obs` |
| CUDA-graph `command_buffer::execute` | **107.5/step** (23.7 ms) | **44.4/step** (4.1 ms) | One command buffer per host-split control-flow segment |
| CUDA-graph `command_buffer::update` | **32.2/step** (13.3 ms) | **17.1/step** (3.1 ms) | Changing buffer addresses in per-call harness (`cuGraphExecUpdate` on first iter/step) |

## Top 10 Sources (Consolidated Actionable List)

### Top 10 D2H Copies / Host Predicate Syncs (`B5_B1024` & `prof_c3_B512`)
1. `compact_gwhen` chunk while-loops (`batching.py:204-207`) — 8 distinct loop sites account for **22.6 D2H syncs/step** (`while.5329` 4.5, `while.2594` 3.5, `while.5994` 3.0, `while.2633` 2.65, `while.5179` 2.6, `while.194` 2.5, `while.40` 2.2, `while.4113` 2.1): pellet/RF/explosion/end-turn chunked compaction.
2. `reaction.check_reaction_fire._run_oxce_rf` (`reaction.py:640`) — **2.2–7.95 syncs/step** (4.0–13.4 ms host/step): up to 10-iteration reaction-fire while loop.
3. `explosives.detonate_primed_grenades._det_while` (`explosives.py:814`) — **2.75 syncs/step** (2.45 ms host/step).
4. `env._apply_end_turn._run_panic_actions` (`env.py:5015` / `_do_berserk` / `_do_flee`) — **4.8 syncs/step** when panic triggers (~9.6 ms host/step).
5. Top-level `step()` `gcond` for `_apply_end_turn` (`env.py:3068`, `cond.2812`/`cond.931`) — **1.0 sync/step** (17.6–18.2 ms inclusive).
6. Top-level `step()` `gcond` for `_exec_valid` (`env.py:3071`, `cond.2848`/`cond.1247`) — **1.0 sync/step** (31.4–41.7 ms inclusive).
7. `inventory.sync_inventory._one` (`inventory.py:467`) — **2.4 syncs/step** (`fori_loop` over `N_KINDS=7`).
8. `combat.resolve_fire_action` & `resolve_free_fire_tile` pellet loops (`combat.py:2241, 3288`) — **3.0 + 3.0 loop syncs/step**.
9. `lighting.compute_effective_shade` JFA `gwhen` gate (`lighting.py:166`) — ~10 static sites (re-evaluated per RF/spot/action).
10. `edge_walls._blast_edge_penalty_windowed` `gcond` fallback (`edge_walls.py:735`, eliminated on GPU by Pallas c4/c5 windowed Triton kernel).

### Top 10 Kernel Launch & GPU Time Sources
1. `packed.py:192` restack (c3: **4,230 launches/step, 4.69 ms**; cut by Pallas c4/c5 multi-run DUS).
2. `compact_gwhen` scatter-back `o.at[sel].set(r)` (`B5_B1024`: **~280 scatter kernels/step, >2.5 ms/step** across `input_scatter_fusion_*`).
3. `lighting._jfa_fire_light` (`lighting.py:49`: **100–144 kernels/step, 1.3–1.6 ms/step**; fused into 1 kernel in Pallas c4/c5).
4. `env.get_obs_for_team` spatial concat (`env.py:1803-1806`: **1.55–3.46 ms/step**, largest single non-FOV kernel; cut by R2.7/R2.8 single-alloc obs).
5. `los.fast_unit_tile_visibility` + `edge_walls.fov_edge_blocked` (`B5_B1024` non-Pallas: **~10+ ms/step**; cut to ~0.16 ms/call by Pallas cone FOV Triton kernel).
6. `edge_walls.blast_with_edges` / `blast_edge_penalty` (`B5_B1024` non-Pallas: **3.85 ms/step**; cut by Pallas windowed Triton kernel).
7. `equipment.drop_dead_unit_weapons` / `drop_dead_man_primed_grenades` / `sync_carried_body_positions` (c3: **384 kernels/step, 0.56 ms/step**; vectorized in `integ` + R2.9).
8. `combat.resolve_single_bullet` + `clear_blasted_ground_items` (**~1.3 ms/step**).
9. `inventory.first_fit` / `_set_item` / `sync_inventory` (c3: **273 kernels/step, 0.30 ms/step**; scatters/sort removed in R2.9 + fused in `fuse2`).
10. `edge_walls.build_code` + `detonate_edges` (**~0.65 ms/step**; 12->2 gathers in R2.9) and `equipment.update_ai_danger_map` (**0.21 ms/step**; bitmask+popc in R2.9).

### Top 10 CUDA-Graph `command_buffer::update` Sources
All `command_buffer::update` events occur **at most once per executable call** (on first entry / `[iter=0]`, never on subsequent loop iterations), caused by changing input/output buffer addresses in the per-call harness (`fhab.py`/`prof.py`). In `lax.scan` training rollouts with donated carries (R1.6 `jaxcom/fast_step.py`), buffer addresses stay stable across steps.
Top enclosing thunks in per-call mode (`prof_c3_B512`: 32.2 updates/step = 13.26 ms; `B5_B1024`: 17.1 updates/step = 3.06 ms):
1. `cond.2848` / `cond.1247` (`_exec_valid` action branch graph): 2.1–6.0 updates/step, **0.65–4.17 ms/step**.
2. `while.2507` / `while.5621` (`reaction._run_oxce_rf`): 0.6–1.0 updates/step, **0.10–1.98 ms/step**.
3. `cond.2812` / `cond.1217` (`_apply_end_turn`): 0.9–5.0 updates/step, **0.17–1.43 ms/step**.
4. `while.2417` (`combat.resolve_fire_action` pellet loop): 1.0 update/step, **1.32 ms/step**.
5. `while.2416` (`combat.resolve_free_fire_tile` pellet loop): 1.0 update/step, **0.90 ms/step**.
6. `while.120` (`explosives._det_while`): 0.9 update/step, **0.72 ms/step**.
7. Top-level post-step `get_obs` / `unpack` command buffer (`command_buffer_8561`/`command_buffer_9304`): **0.12–0.59 ms/step**.
8. Top-level pre-step `pack` / `action_valid` command buffer (`command_buffer_1`): **0.14–0.50 ms/step**.
9. `while.6665` / `while.5329` / `while.5179` (`compact_gwhen` chunk gather/scatter graphs in B5): **0.17–0.34 ms/step each**.
10. `while.2556` / `while.2555` (berserk fire / free-fire graphs inside panic): **0.22–0.26 ms/step each**.

## How to Re-Run on the Post-21:00 Integrated Build
```bash
JAX_COMPILATION_CACHE_DIR=$HOME/autoresearch/jaxspeed/.jaxcache \
  /tmp/jaxcom_diag_venv/bin/python scripts/prof_r1_5_audit.py \
  --record --out /tmp/r1_5_integ_B1024 --batch 1024 --steps 20 --cfg B \
  --write-md docs/R1_5_INTEG_B1024.md
```
