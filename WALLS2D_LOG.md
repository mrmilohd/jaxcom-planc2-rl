# WALLS2D_LOG — OpenXcom edge walls in the 2D game (`enable_edge_walls`)

Branch `walls2d` (worktree ~/autoresearch/jxport/w2d_walls). New sessions: resume from the STATUS section.

## Design
- `jaxcom/mechanics/edge_walls.py`: part table (from w3d `world3d/parts.py` wall/door rows), packed per-tile int32
  edge code (`B_SELF`, `B_LOS`, `B_NB`, `B_COV`, `B_MOVE` bit groups), movement / LOS / cover / door / blast / bullet /
  mapgen / obs helpers. Everything pure, fixed shape, vmap friendly.
- State: `edge_w`, `edge_n` uint8 (H, W) part-id maps; `None` when the flag is off (0 extra pytree leaves -> parity).
- Flag `enable_edge_walls` is static (`pytree_node=False`), every call site is Python-gated.

## Coverage (OpenXcom citations in code)
- Movement: `Pathfinding::isBlocked` (Pathfinding.cpp:747-817) incl. diagonal corner rule, wall TU cost with the
  wallTmp quirk (405-435), 2x2 units (all parts, no hinged doors, (1,1) part not on a door edge).
- Doors: `unitOpensDoor` check positions (TileEngine.cpp:2022-2092), hinged -> altMCD & walk through, UFO door opens
  in place + `checkAdjacentDoors` (2158-2182), `closeUfoDoors` at end of turn (2188-2210, gated by
  `enable_auto_close_doors`, 2x2 doorway exception). Step move, step_move_ex, panic flee & civilians.
- Vision / LOS: `fast_has_los` & `fast_unit_tile_visibility` take `edge_code` (table and DDA backends),
  two-way diagonal rule (TileEngine.cpp:1691-1858). All env / reaction / targeting call sites.
- Combat: cover from partial-LOFT edges (window/fence), stray/physical ballistic bullets stopped by edges, edge parts
  destroyed by `TileEngine::hit` roll RNG(p/4, 3p/4) >= armor; free fire (resolve_free_fire_tile) hits wall parts.
- Explosions: grenade HE, prox mines, blaster, C4, combat splash, free-fire splash, chained terrain explosions:
  power -= 2*HE_Block per crossed part (TileEngine.cpp:1430-1437), `detonate` 2*armor <= power + dieMCD chain.
- Mapgen: full-tile wall blocks become thin-wall buildings / UFO hulls (UFO walls + sliding doors), barns (wood),
  urban (brick, windows, hinged doors), fences/hedges; doors dropped without `enable_doors`.
- Obs: +6 spatial channels (LOS walls W/N, cover/movement-only W/N, closed doors W/N, explored-gated), +2 critic.
- AI: `ai_module._bfs_distance_field(edge_code=)`, Brutal AI LOS (all `fast_has_los`), `_hcb_e` cover, directional
  cover value, door-adjacent rules, discoverThreat rays, enemy/friend reach BF, 7x7 BF lookahead, move-eval door TU,
  free-fire & blind-fire line checks; vanilla `openxcom_ai_action` LOS/BFS.

## Known approximations
- Direct ballistic LOF (`trace_direct_lof_blocker`) is not edge-aware (LOS already is).
- Flee/civilian random moves treat closed edge doors as walls.
- Fences may land inside building interiors in mapgen.

## STATUS
- [x] core + movement + doors + LOS + combat + explosions + mapgen + obs  (smoke OK, PARITY OK)
- [x] Brutal AI + vanilla AI
- [x] tests/test_port_edge_walls.py (13 tests)
- [ ] full pytest, bench, commit
- [ ] merge latest master, re-verify, DONE
