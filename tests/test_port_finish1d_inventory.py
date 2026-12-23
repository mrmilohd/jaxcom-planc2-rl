"""FINISH1D: enable_full_inventory (9-section OpenXcom inventory, individual items, optional move/drop actions).

OpenXcom refs: xcom1/inventories.rul (sections + per-pair `costs`), Inventory.cpp:587,637,654,721,967 (spend
RuleInventory::getCost on every move), Inventory.cpp:689 (load clip 15 TU), 686 (STR_WEAPON_IS_ALREADY_LOADED),
833 (unload 8 TU), BattlescapeGenerator.cpp:1426-1520 (_addItem auto-placement), items.rul invHeight (medikit/pistol 1x2),
AIModule.cpp:347 / Xilmi AIModule.cpp:358 (AI: flat 4 TU to bring grenade / medikit into a hand),
Inventory.cpp:805-849 (unloaded clip keeps its rounds), BattleUnit::reloadAmmo (first clip in inventory order).
"""
import jax
import jax.numpy as jnp
from jaxcom.env import JaxComEnv
from jaxcom.rules import load_openxcom_rules, WEAPON_RIFLE, WEAPON_PISTOL
from jaxcom.state import EnvParams, TILE_OPEN
from jaxcom.mechanics.inventory import (
    INV_COST, SLOT_RH, SLOT_LH, SLOT_BELT, SLOT_BACKPACK, SLOT_RLEG, SLOT_GROUND, SLOT_RSH,
    K_SEC, K_CLIP, K_HE, K_PROX, K_SMOKE, K_FLARE, K_MEDIKIT, MAX_ITEMS, N_MOVE_TARGETS, MOVE_TARGETS, N_INV_ACTIONS,
    _item_mask, TALL,
)
import numpy as np
from jaxcom.mechanics.explosives import get_grenade_tu_cost
from jaxcom.bots.brutal_ai import brutal_ai_action


def test_cost_table_matches_inventories_rul():
    assert int(INV_COST[SLOT_BELT, SLOT_LH]) == 4
    assert int(INV_COST[SLOT_BACKPACK, SLOT_LH]) == 8
    assert int(INV_COST[SLOT_LH, SLOT_BACKPACK]) == 14
    assert int(INV_COST[SLOT_GROUND, SLOT_RH]) == 8
    assert int(INV_COST[SLOT_RH, SLOT_GROUND]) == 2
    assert int(INV_COST[SLOT_RSH, SLOT_RH]) == 3
    assert int(INV_COST[SLOT_RLEG, SLOT_LH]) == 6
    assert int(INV_COST[SLOT_RH, SLOT_BELT]) == 8


def _params(**kw):
    rules = load_openxcom_rules()
    return EnvParams(rules=rules, enable_full_inventory=True, enable_grenades=True, enable_medikit=True,
                     enable_secondary_inventory=True, enable_proximity_mines=True, enable_reload=True,
                     enable_reaction_fire=False, **kw)


def _state(env, p):
    _, st = env.reset(jax.random.PRNGKey(0), p)
    h, w = env.height, env.width
    grid = jnp.full((h, w), -1, jnp.int8).at[5, 2].set(0).at[5, 3].set(1).at[5, 7].set(2).at[10, 10].set(3)
    return st.replace(
        terrain=jnp.full((h, w), TILE_OPEN, jnp.uint8), terrain_hp=jnp.zeros((h, w), jnp.int16),
        smoke=jnp.zeros((h, w), jnp.uint8), fire=jnp.zeros((h, w), jnp.uint8), unit_grid=grid,
        visible=jnp.ones((2, h, w), bool), unit_visible=jnp.ones((env.max_units, h, w), bool),
        explored=jnp.ones((2, h, w), bool),
        unit_pos=jnp.array([[5, 2], [5, 3], [5, 7], [10, 10]], jnp.int32),
        unit_alive=jnp.ones((4,), bool), unit_is_large=jnp.zeros((4,), bool), unit_kneeling=jnp.zeros((4,), bool),
        unit_hp=jnp.full((4,), 300, jnp.int32), unit_max_hp=jnp.full((4,), 300, jnp.int32),
        active_team=jnp.int32(0),
    )


def _recs(st, u):
    return [(int(k), int(s), int(c)) for k, s, c in zip(st.unit_item_kind[u], st.unit_inv_slot[u], st.unit_item_cell[u]) if int(k) >= 0]


def test_auto_placement_individual_items():
    p = _params()
    env = JaxComEnv(height=12, width=12, units_per_team=2)
    _, st = env.reset(jax.random.PRNGKey(0), p)
    r = _recs(st, 0)
    # one record per item, counts match
    assert sum(1 for k, _, _ in r if k == K_HE) == int(st.unit_he_grenades[0])
    assert sum(1 for k, _, _ in r if k == K_CLIP) == int(st.unit_spare_clips[0])
    # pistol (1x2) on the belt, medikit (1x2) in the backpack, every item in its own cells (no overlap)
    assert any(k == K_SEC and s == SLOT_BELT for k, s, _ in r)
    assert any(k == K_MEDIKIT and s == SLOT_BACKPACK for k, s, _ in r)
    occ = 0
    for k, s, c in r:
        m = int(_item_mask(jnp.int32(s), jnp.int32(c), TALL[k]))
        assert m != 0 and (occ & m) == 0
        occ |= m
    assert int(st.unit_lhand[0]) == -1
    # clips start full
    clip = int(p.rules.weapon_clip_size[max(0, int(st.unit_weapon_id[0]))])
    for j in range(MAX_ITEMS):
        if int(st.unit_item_kind[0, j]) == K_CLIP:
            assert int(st.unit_item_ammo[0, j]) == clip


def test_he_throw_draw_stow_consume_and_ai_flat_cost():
    p = _params()
    env = JaxComEnv(height=12, width=12, units_per_team=2)
    n = env.units_per_team
    st = _state(env, p)
    mt = int(st.unit_max_tu[0])
    base = int(get_grenade_tu_cost(st.unit_max_tu[0], p))
    a_he = 11 + 3 * n + 0
    s = st.replace(unit_tu=st.unit_tu.at[0].set(mt))
    n_he = sum(1 for k, _, _ in _recs(s, 0) if k == K_HE)
    _, s1, _, _, _ = env.step(jax.random.PRNGKey(1), s, jnp.int32(a_he), p)
    assert mt - int(s1.unit_tu[0]) == base + 4  # belt -> left hand
    assert sum(1 for k, _, _ in _recs(s1, 0) if k == K_HE) == n_he - 1 == int(s1.unit_he_grenades[0])
    assert int(s1.unit_lhand[0]) == -1
    # medikit held in the left hand: stowed to the cheapest section it fits, then the grenade is drawn
    jm = [j for j in range(MAX_ITEMS) if int(s.unit_item_kind[0, j]) == K_MEDIKIT][0]
    s = s.replace(unit_lhand=s.unit_lhand.at[0].set(jm), unit_inv_slot=s.unit_inv_slot.at[0, jm].set(SLOT_LH),
                  unit_item_cell=s.unit_item_cell.at[0, jm].set(0))
    _, s2, _, _, _ = env.step(jax.random.PRNGKey(1), s, jnp.int32(a_he), p)
    stow_sec = int(s2.unit_inv_slot[0, jm])
    assert stow_sec not in (SLOT_LH, SLOT_RH)
    assert mt - int(s2.unit_tu[0]) == base + 4 + int(INV_COST[SLOT_LH, stow_sec])
    # mask exact: base + draw
    assert not bool(env.get_action_mask(st.replace(unit_tu=st.unit_tu.at[0].set(base + 3)), p)[a_he])
    assert bool(env.get_action_mask(st.replace(unit_tu=st.unit_tu.at[0].set(base + 4)), p)[a_he])
    # AI team (inventory_ai_teams=(1,)) pays the flat 4 TU even with its left hand full (AIModule.cpp:347)
    s_ai = s.replace(active_team=jnp.int32(1), unit_tu=s.unit_tu.at[2].set(mt),
                     unit_lhand=s.unit_lhand.at[2].set(jm), unit_inv_slot=s.unit_inv_slot.at[2, jm].set(SLOT_LH))
    from jaxcom.mechanics.inventory import draw_extra_tu
    assert int(draw_extra_tu(s_ai, 2, K_HE, False, p.inventory_ai_teams)) == 4
    assert int(draw_extra_tu(s_ai, 2, K_HE, False, ())) > 4


def test_partial_clip_kept_and_reused():
    p = _params()
    env = JaxComEnv(height=12, width=12, units_per_team=2)
    n = env.units_per_team
    st = _state(env, p)
    mt = int(st.unit_max_tu[0])
    rules = p.rules
    clip = int(rules.weapon_clip_size[WEAPON_RIFLE])
    s = st.replace(unit_tu=st.unit_tu.at[0].set(mt), unit_ammo=st.unit_ammo.at[0].set(5),
                   unit_weapon_id=st.unit_weapon_id.at[0].set(WEAPON_RIFLE))
    n_clips = int(s.unit_spare_clips[0])
    _, s3, _, _, _ = env.step(jax.random.PRNGKey(4), s, jnp.int32(13 + 4 * n), p)
    assert int(s3.unit_ammo[0]) == clip and mt - int(s3.unit_tu[0]) == int(rules.reload_tu) + 8
    # the 5-round clip is still carried (count unchanged: one loaded, one unloaded)
    assert int(s3.unit_spare_clips[0]) == n_clips
    partial = [j for j in range(MAX_ITEMS) if int(s3.unit_item_kind[0, j]) == K_CLIP and int(s3.unit_item_ammo[0, j]) == 5]
    assert len(partial) == 1
    # empty the weapon, hold the partial clip in the left hand -> reload loads those 5 rounds
    jp = partial[0]
    s4 = s3.replace(unit_ammo=s3.unit_ammo.at[0].set(0), unit_tu=s3.unit_tu.at[0].set(mt),
                    unit_lhand=s3.unit_lhand.at[0].set(jp), unit_inv_slot=s3.unit_inv_slot.at[0, jp].set(SLOT_LH))
    _, s5, _, _, _ = env.step(jax.random.PRNGKey(5), s4, jnp.int32(13 + 4 * n), p)
    assert int(s5.unit_ammo[0]) == 5 and mt - int(s5.unit_tu[0]) == int(rules.reload_tu)
    assert int(s5.unit_spare_clips[0]) == n_clips - 1 and int(s5.unit_lhand[0]) == -1


def test_inventory_actions_move_drop_pickup():
    p = _params()
    env0 = JaxComEnv(height=12, width=12, units_per_team=2)
    env = JaxComEnv(height=12, width=12, units_per_team=2, enable_inventory_actions=True)
    assert env.num_actions == env0.num_actions + 2 * N_INV_ACTIONS
    st = _state(env, p)
    mt = int(st.unit_max_tu[0])
    st = st.replace(unit_tu=st.unit_tu.at[0].set(mt))
    j = [k for k in range(MAX_ITEMS) if int(st.unit_item_kind[0, k]) == K_HE][0]
    base0 = env.inv_action_base
    a_lh = base0 + j * N_MOVE_TARGETS + MOVE_TARGETS.index(SLOT_LH)
    a_gr = base0 + j * N_MOVE_TARGETS + MOVE_TARGETS.index(SLOT_GROUND)
    m = env.get_action_mask(st, p)
    assert bool(m[a_lh]) and bool(m[a_gr])
    # belt -> left hand: 4 TU, no reaction fire / no other effect
    _, s1, _, _, _ = env.step(jax.random.PRNGKey(1), st, jnp.int32(a_lh), p)
    assert int(s1.unit_lhand[0]) == j and mt - int(s1.unit_tu[0]) == 4
    # left hand full -> another item cannot go there
    j2 = [k for k in range(MAX_ITEMS) if int(s1.unit_item_kind[0, k]) == K_CLIP][0]
    assert not bool(env.get_action_mask(s1, p)[base0 + j2 * N_MOVE_TARGETS + MOVE_TARGETS.index(SLOT_LH)])
    # drop from the left hand: 2 TU, count -1, item on the unit's tile
    n_he = int(s1.unit_he_grenades[0])
    _, s2, _, _, _ = env.step(jax.random.PRNGKey(2), s1, jnp.int32(a_gr), p)
    assert int(s2.unit_he_grenades[0]) == n_he - 1 and int(s2.unit_lhand[0]) == -1
    assert int(s1.unit_tu[0]) - int(s2.unit_tu[0]) == 2 and int(s2.unit_inv_slot[0, j]) == SLOT_GROUND
    # pick it back up to the belt: ground -> belt 12 TU, count +1
    a_belt = base0 + j * N_MOVE_TARGETS + MOVE_TARGETS.index(SLOT_BELT)
    assert bool(env.get_action_mask(s2, p)[a_belt])
    _, s3, _, _, _ = env.step(jax.random.PRNGKey(3), s2, jnp.int32(a_belt), p)
    assert int(s3.unit_he_grenades[0]) == n_he and int(s2.unit_tu[0]) - int(s3.unit_tu[0]) == 12
    # not enough TU -> illegal
    assert not bool(env.get_action_mask(s3.replace(unit_tu=s3.unit_tu.at[0].set(3)), p)[a_lh])


def test_flag_off_unchanged_and_bot_legal():
    p = _params()
    env = JaxComEnv(height=12, width=12, units_per_team=2)
    st = _state(env, p)
    base = int(get_grenade_tu_cost(st.unit_max_tu[0], p))
    # Brutal AI plans grenades with the draw cost (AIModule.cpp:347): with base+3 TU it never picks the HE throw
    s = st.replace(unit_tu=st.unit_tu.at[0].set(base + 3))
    m = env.get_action_mask(s, p)
    for k in range(4):
        a = int(brutal_ai_action(env, jax.random.PRNGKey(k), s, p))
        assert bool(m[a]), a
    p_off = p.replace(enable_full_inventory=False)
    _, s_off = env.reset(jax.random.PRNGKey(0), p_off)
    assert s_off.unit_inv_slot is None and s_off.unit_lhand is None and s_off.unit_item_kind is None
