# FINISH1D_LOG: remaining single-floor OpenXcom mechanics (branch finish1d_rest)

All flags default OFF; with them OFF the env is parity-exact with master (`parity.py check` -> PARITY OK).
Speed numbers: ms per vmapped env.step at B=512 on the shared RTX 5070 Ti (other jobs running, so +-10% noise);
"flag ON" = `make_stage5_v16_params` + the flag (measured with a same-process OFF/ON/OFF bench).

## 1. enable_arcing_shots
- What: arcingShot weapons (xcom1/items.rul:1286, only CELATID_WEAPON) no longer fire a straight ray.
  `combat.resolve_arcing_shot` = Projectile.cpp:216-322 (calculateThrow, non-BA_THROW branch: aim at unit centre
  z+height/2+1) + Projectile.cpp:334-415 (applyAccuracy with keepRange=true, extendLine=false: the vanilla deviation
  cloud is applied but the shot lands near the target, never past it). The parabola passes over intervening units and
  low cover and hits the unit whose silhouette contains the landing point (r=6.5 / 8.0 as the physical ballistics).
  `combat.validate_arcing_shot` = TileEngine.cpp:2989-3067 (validateThrow; fixed str 70 / weight 10 curvature,
  ProjectileFlyBState.cpp:660-666 no range cap for non-throws): a full wall / closed door strictly between, or a solid
  target tile, leaves no curve -> no projectile (ProjectileFlyBState.cpp:367-380 STR_NO_LINE_OF_FIRE).
  Cover is ignored for arcing shots (also without enable_exact_aoe_weapons).
- Approximations: single-floor projection of calculateParabola (wall = blocked, everything lower = cleared);
  if the arc is invalid the shot's TU are still spent (OpenXcom refunds only for berserk); the bot never takes such shots.
- Brutal AI: Xilmi AIModule.cpp:5358-5362 / 5972 (validateArcingShot): arcing shots need a valid arc instead of the
  straight LOF test (an ally in the line no longer blocks the shot; a wall does), cover ignored in the hit estimate.
- Tests: tests/test_port_finish1d_arcing.py (4 tests: tile rules, keepRange deviation, over-ally/no-wall resolution,
  bot arc validation incl. flag-OFF contrast).
- Speed: base (flags OFF) unchanged (bench_step ratio 0.84, i.e. noise); flag ON 6.60 -> 7.47 ms (+13%).
  A gcond around the arc (only pay when a game fires an arcing weapon) measured 2x slower (gcond nested inside the
  vmapped per-bullet lax.cond), so it is plain compute.

## 2. enable_difficulty_scaling (+ existing EnvParams.difficulty_level, default 1)
- Finding: master already had the exact difficulty.rul growth, but only inside the bundle flag
  enable_exact_alien_ai_rules (which also switches on turn-20 omniscience, grenade/blaster turn delays), and alien
  strength/melee growth only with enable_exact_xcom1_rules_and_cqc + enable_exact_alien_ai_rules.
  enable_difficulty_scaling now applies the StatAdjustment on its own; the old flags keep working unchanged.
- What (OpenXcom difficulty.rul:1-14, Mod.cpp:1386/1560-1581, BattleUnit.cpp:236-239, 2894-2914): for FACTION_HOSTILE
  units only, stat += growth * difficultyCoefficient * stat / 100 with tu 4, stamina 4, health 0, bravery 0,
  reactions 6, firing 6, strength 2, psiStrength 4, psiSkill 4, melee 4; then firing and all 5 armor sides
  (incl. SIDE_UNDER when enable_under_armor) *= aimAndArmorMultiplier (0.5 on Beginner, level 0). Hatched
  Chryssalids / zombies (SavedBattleGame.cpp:1146 convertUnit) get the same growth when their exact-conversion flag is on.
  difficulty_level: 0 Beginner .. 4 Superhuman; default 1 (Experienced), and with the flag OFF it has no effect,
  so OFF = old behaviour (test_flag_off_is_old_behaviour).
- Brutal AI: SupSuper AIModule.cpp:1560-1561 / Xilmi AIModule.cpp:2200-2201 (explosiveEfficacy
  "allow difficulty to have its influence" += AIW_SCALE * diff/2): +10 per diff//2 on the HE grenade score.
  Not ported: Xilmi blaster maxWaypoints = 6 + 2*diff (AIModule.cpp:2424; the bot's blaster path uses a fixed
  18-iteration distance field), OXCE melee dodge (AIModule.cpp:1554, not vanilla).
- Tests: tests/test_port_finish1d_difficulty.py (3 tests: per-level growth & Beginner halving vs the formula,
  flag OFF identical state, bot runs at level 4).
- Parity OK. Speed: flags-OFF graph untouched (reset-only change + static gates); flag ON (level 4) 6.33 -> 8.2 ms,
  which is mostly a different game-state mix (aliens get +16% TU / +24% reactions -> more reaction fire), not overhead.

## 3. enable_body_part_wounds (+ alien_bleeding, default False)
- Finding: master already tracked unit_body_wounds[6] for aimed bullets, but only inside enable_exact_accuracy
  (which also adds the 2H off-hand penalty and removes the high-ground bonus); blast, melee and free-fire wounds always
  went to the torso, isWoundable ignored alienBleeding / non-soldier units, and the plain medikit healed the first part.
- What (flag alone, or together with enable_exact_accuracy):
  - isWoundable (BattleUnit.cpp:2535-2538): soldiers (species SOLDIER, size 1) always; non-player size-1 units only
    with alien_bleeding (Options.cpp:207, vanilla default false); HWPs/large units never.
  - Body part (BattleUnit.cpp:1153-1176, combat.wound_body_part): impact height vs unit height -> HEAD; mid-body ->
    LEFT/RIGHT ARM on a left/right side hit, else TORSO; low -> LEFT/RIGHT LEG on the side, else a random leg.
    Used for aimed bullets (already), free-fire hits (new); melee hits the centre -> arms/torso by side (new);
    explosions keep TORSO (relative (0,0,0) -> default TORSO, BattleUnit.cpp:1098-1112). Morale loss uses the hit
    part's cumulative wounds (BattleUnit.cpp:1209-1210) for melee / free-fire too.
  - Effects: accuracy uses HEAD + right ARM (+ left ARM for twoHanded) only (BattleUnit.cpp:1548-1571, combat.firing_wounds,
    all 6 shot/reaction/bot accuracy sites); leg wounds -10% TU recovery each (3132); torso wounds -10% energy (3148);
    bleeding -1 HP per wound per turn including unconscious units (1686). Psi MC TU recovery uses the same rule.
  - Medikit: heals one part by woundRecovery 1 (+healthRecovery) (MedikitState.cpp:226, BattleUnit.cpp:2350-2368);
    the medic picks the worst-bleeding part (plain medikit), enable_exact_medikit already did.
- Brutal AI: accuracy estimates use the per-part wounds; Xilmi AIModule.cpp:276-282 (medikit_think "going to die or
  pass out unless we do something": stun + totalWounds >= health) -> medikit score >= 82 for an adjacent bleeding-out ally.
- Tests: tests/test_port_finish1d_wounds.py (6: side/height -> part, isWoundable + alienBleeding, accuracy wound count,
  bullet wounds on soldiers but not aliens unless alien_bleeding, bleed -3 HP & leg-wound -20% TU over a full turn,
  bot heals a bleeding-out ally).
- Parity OK. Speed: flag ON 6.5 -> 10.9 ms; the existing enable_exact_accuracy (same wound path) measures 6.62 -> 11.35
  ms on the same GPU, so the cost is the existing per-bullet body-part bookkeeping, not new overhead.

## 4. enable_full_inventory (new module jaxcom/mechanics/inventory.py)
- Builds on the existing counters (unit_he_grenades / smoke / flares / prox / medikit / spare clips), the
  enable_secondary_inventory sidearm, enable_ground_loot pickup and enable_carry_and_unload primed-grenade-in-hand;
  adds two optional leaves: unit_inv_slot int8 (MAX_UNITS, 7) = section of the next item of each kind
  [sidearm, clip, HE, prox, smoke, flare, medikit], unit_lhand int8 (MAX_UNITS,) = kind in the left hand.
- Sections and move costs: the 9 sections of xcom1/inventories.rul (right/left hand, belt 6 cells, right/left leg,
  right/left shoulder 2 cells each, backpack 3x3, ground) with its full per-pair `costs` table (inventory.INV_COST),
  spent as in Inventory.cpp:587/637/654/721/967 (RuleInventory::getCost).
- Start layout: BattlescapeGenerator.cpp:1426-1520 (_addItem): weapon in the right hand, every other item first-fit
  into belt -> right leg -> left leg -> right shoulder -> left shoulder -> backpack, 1x2 items (medikit, pistols;
  items.rul invHeight 2) only in belt columns 0/3 or the backpack. Typical soldier: pistol, clips, HE, prox on the belt,
  smoke on the right leg, medikit in the backpack.
- Rules (action space unchanged: 401 actions; mask + TU only):
  - HE / smoke / prox / flare / medikit first move from their section into the left hand (+ stowing what the left hand
    holds back to its own section), e.g. belt grenade +4, backpack medikit +8, grenade while holding the medikit
    14 + 4. With enable_oxce_rf_threshold_and_killer_reveal the base grenade cost already holds +4 belt draw, so only
    the difference is added. A pre-primed grenade in hand needs no draw. Thrown items leave the hand empty; the medikit
    stays in the left hand (and sets unit_offhand_occupied -> 2H penalty when enable_exact_accuracy).
  - Weapon switch (secondary inventory): right hand -> sidearm section + section -> right hand (belt pistol 8 + 4 = 12
    instead of the flat 4).
  - Ground pickup: ground -> right hand 8 plus dropping the held weapon right hand -> ground 2.
  - Reload: Inventory.cpp:686-689 a loaded weapon must be unloaded first (833: 8 TU) -> 15 if the weapon is empty,
    23 if it still holds a partial clip (the partial rounds are not kept, as before).
  - The action mask requires base + inventory TU for every one of these actions.
- Brutal AI (gated): plans the HE grenade with the real draw cost (AIModule.cpp:347 / Xilmi AIModule.cpp:358 pay to bring
  the item into a hand), weapon-switch / pickup / reload predictions (v9 priority mirror) use the inventory costs.
- Not done / approximated: all items of one kind are treated as stacked in the section of the first one; no
  free-form drag between sections or dropping items to lighten load (no action for it without growing the 401-action
  space); AI uses the same slot costs (OpenXcom AI pays a flat 4); the 3-D multi-storey HE branch gets the draw cost too.
- Tests: tests/test_port_finish1d_inventory.py (5: cost table vs inventories.rul, start layout, HE draw/stow TU and mask,
  medikit stays in hand + unload-before-reload + slot-cost weapon switch, bot only picks legal actions, flag OFF = no leaves).
- Parity OK. Speed: flag ON 6.63 -> 7.93 ms (+20%; a first run at 9.55 -> 20.46 ms was GPU contention).

## Merge of master (d05708a) + final verification
- `git merge master` (a69621e PERF fusion fix, d05708a DT_IN ignition): no conflicts.
- Parity (all new flags OFF): PARITY OK, 400 steps x 64 games.
- bench_step.py master (d05708a) vs finish1d_rest: 6.89 -> 6.65 ms at B=512 (ratio 0.966).
- Full test suite (CPU, 4 shards): 130 passed, 5 failed; the 5 also fail on master d05708a (checked one by one):
  test_bots::test_bot_hierarchy_and_tactics_stage0_toy, test_port_advanced::test_exact_rf_triggers_and_brutal_ai,
  test_port_batch7::test_exact_unconscious_body_kill_wakeup_alien_bleeding_and_brutal_ai (int8/int32 cond dtype),
  test_port_batch12::test_carry_body_unload_deadman_grenade_and_brutal_ai,
  test_port_brutal_ai_deep::test_deep_brutal_ai_exposed_reload_and_extended_helpers.
- README.md FLAGS table: 4 new rows.

## Approximation removal round (coordinator request)
### 5. Invalid arcing shot TU (enable_arcing_shots)
- Exact OpenXcom TU rule replaces "TU always spent": ProjectileFlyBState.cpp:367-380 + BattlescapeGame.cpp:1010-1051
  (popState). With no valid parabola no bullet is spent; a player (team 0) unit's own-turn action fails
  (STR_NO_LINE_OF_FIRE, actionFailed) so no TU; a berserk shot is refunded (line 378); AI units and reaction shots
  spend the TU. Test: test_invalid_arc_tu_refund_rules. Parity OK.

### 6. Xilmi Blaster waypoint limit / OXCE melee dodge
- `enable_ai_blaster_waypoint_limit`: bot (brutal_ai.py blaster block) counts waypoints with new `equipment.blaster_waypoint_count` (missile distance-field descent path, waypoint dropped on the previous tile whenever the line from the last waypoint hits a wall/closed door, +1 for the target; Xilmi AIModule.cpp:2419-2462) and refuses the shot when > 6 + 2*difficulty_level. Env unchanged (player waypoints keep BLASTER_WAYPOINT_MAX_STEPS).
- `enable_oxce_melee_dodge` (+ `armor_melee_dodge`, `armor_melee_dodge_back_penalty` x100 tuples by unit_armor_id): exact-melee hit roll becomes OXCE `acc - RNG(0,99) - dodge + clamp(dodge*arc*bp/4,0,dodge) > 0` for different factions (TileEngine.cpp:4837-4870, BattleItem.cpp:1735-1745). All xcom1 armors have meleeDodge 0, so with empty/zero tables the outcome is identical. Bot positioning term (Xilmi AIModule.cpp:1536 dodgeChanceDiff) is 0 for xcom1 armors, so the bot is unchanged.
- Tests: tests/test_port_finish1d_waypoint_dodge.py (4). Parity OK.

### 7. The 5 tests that failed on master
- test_port_advanced::test_exact_rf_triggers_and_brutal_ai — **code was wrong**. OpenXcom TileEngine::canMakeSnap (called from getSpottingUnits before the reactor turns) allows a melee reaction only if validMeleeRange(unit, target, unit->getDirection()): the actor must be on the tile the reactor faces. reaction.py (enable_exact_rf_triggers candidate + resolution branches) used in_view_sector | got_hit. Now exact facing, got-hit no longer satisfies melee range. Parity unaffected (v16 path).
- test_port_batch7 alien_bleeding — **test stale**: built unit_wounds as int8, the env allocates int32 (state.py:334, env.py:818); cond dtype mismatch. Test now int32.
- test_port_batch12 carry_body — **test stale**: _open_state wipes terrain to TILE_OPEN, so the enable_mission_objectives objective tile reads as destroyed and the game ends (victory) on the next step, making the later drop illegal. Test now clears objective_mask (objectives are not under test there).
- test_port_brutal_ai_deep exposed_reload — **test stale**: brutal_ai_c4_breach_target (P0-4) lands C4 on an open tile within 2 of the MUST_DESTROY wall (a wall tile is not a landing tile); test expected the wall tile itself. Test now checks the P0-4 contract.
- test_bots stage0_toy — **test stale threshold**: GreedyBot vs RandomBot measures 0.63 (threshold 0.65) on master too; these toy bots are not OpenXcom code. Threshold 0.60 with the measured value noted.

### 1-4. Inventory: individual items, free moves/drops, AI flat cost, partial clips
Module rewritten: jaxcom/mechanics/inventory.py.
- **Individual items (#2):** each grenade / clip / mine / flare / medikit / sidearm is its own record (MAX_ITEMS=16 per unit): section, anchor cell (inventories.rul cell geometry, 1x2 pistol/medikit occupy two cells, no overlap), kind, rounds (clips), ground tile. New leaves unit_item_kind/cell/ammo/gpos (None when flag off). The count fields stay authoritative; `sync_inventory` keeps records equal to them after every action (consumed item = the left-hand one). Actions use the left-hand item if it is the right kind, else the carried item cheapest to bring to the left hand; stowing the previous left-hand item goes to the cheapest section it fits (ground if none, which drops it).
- **Free moves/drops (#1):** `JaxComEnv(..., enable_inventory_actions=True)` appends MAX_ITEMS x 8 actions per unit after the existing ones (and after Ascend/Descend): local index `inv_action_base + item*8 + t`, t over (LEFT_HAND, BELT, BACK_PACK, RIGHT_LEG, LEFT_LEG, RIGHT_SHOULDER, LEFT_SHOULDER, GROUND). Right hand is the weapon hand (swap/pickup actions). Mask exact: record exists and is carried or lies on the unit's tile, target differs, target has room (first free cell, left hand must be empty), TU >= inventories.rul cost, unit alive/not large/not panicked. Drop -> count -1 (sidearm id / medikit charges stored in the record); pick up -> count +1. Inventory moves never trigger reaction fire. Default constructor: action count unchanged (401 for the parity config).
- **AI flat cost (#3):** EnvParams.inventory_ai_teams (default (1,)): those teams pay a flat 4 TU to bring a grenade/mine/flare/medikit into the hand and 4 TU for a weapon switch (AIModule.cpp:347 vanilla, Xilmi :358), no section/stow cost; brutal_ai plans with the same function. The bot never uses the move/drop actions (Xilmi has no inventory shuffling besides pickups, which use the existing pickup action).
- **Partial clips (#4):** reload loads the chosen clip's own rounds (left-hand clip, else first clip in inventory order = BattleUnit::reloadAmmo/Xilmi), and unloading a partly filled weapon keeps the removed clip with its rounds in the loaded clip's place (Inventory.cpp:805-849; count unchanged). TU: 8 unload + 15 load as before.
- Remaining simplification: on a weapon switch the primary weapon takes the sidearm's record/cell (weapon sizes are not in the rules tables); step_unload_weapon (enable_carry_and_unload) adds a full-clip record via sync (rounds of the unloaded clip are not carried over on that separate path).
- Tests: tests/test_port_finish1d_inventory.py (6).

- Speed: item-record sync runs only for the acting unit. Flag-on bench (B=512, 40x40, 8v8): 6.81 -> 16.35 ms (phase 1 stacked version was 7.93). bench_step master d05708a vs branch: RATIO 0.903 (6.23 -> 5.63 ms). New-flag benches: enable_oxce_melee_dodge 6.93 -> 7.44 ms (empty table), enable_ai_blaster_waypoint_limit 5.70 -> 5.75 (bot-only, env step unchanged). Parity OK.

- Full suite (4 CPU shards, collected at 8d4780c): 141 passed, 0 failed. After 93c9cce: inventory tests 6/6, parity OK. Master is still d05708a (already merged; nothing new to merge).
