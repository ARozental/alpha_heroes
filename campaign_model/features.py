"""The campaign model's hand-made features: functions of the raw inputs, the game's tables (prices, creature stats,
experience per level) and, where a function says so, a few learnable prior parameters passed in. model.CustomFeatures
calls them in order in make_custom_features; each is small and named for what it computes, and returns plain units
(gold, tiles, days, log strength) that the model maps to bounded inputs.

Values are in gold, Φ's (empire.py) and the labels' unit, so they add up: what a tile offers is the object we may
take there, plus the expected return of the fight that stepping there starts, plus the worth of the land it reveals.
value_logit maps gold to a logit for the fixed priors. The game's rules used here are VCMI's: a battle's experience
is the hit points of the creatures killed, +500 for beating a hero or taking a town (BattleResultProcessor.cpp).
"""
import math
import os

import torch
from torch.nn import functional as F

from battle_model.device import constant, moved
from battle_model.features import scales, signed_scales
from battle_model.layers import vocab_index
from game_values import ATTACK_POINTS, ATTACK_STEP, DAMAGE_SPELLS, DEFENSE_POINTS, DEFENSE_STEP, MOVEMENT_POINTS_LAND, SPELL_ROUNDS
from game_values import HERO_HIRE_COST as HERO_GOLD_COST

from . import constants as c
from .schema import HEADS, SPECS

HO, W, G, L, TG = c.OWN_HEROES, c.WINDOW, c.MAP_GRID, c.MAP_LEVELS, c.TRAVEL_GRID
# A typical count for each of VCMI's quantity ids (CCreature::CreatureQuantityId: 0 unknown, few 1-4, several 5-9,
# pack 10-19, lots 20-49, horde 50-99, throng 100-249, swarm 250-499, zounds 500-999, legion 1000+)
QUANTITY_COUNTS = (15, 3, 7, 15, 35, 75, 175, 375, 750, 1500)
OBJ_HERO, OBJ_TOWN, OBJ_MONSTER = 34, 98, 54  # Obj ids
DWELLING_OBJECTS = (17, 20, 78, 106)  # CREATURE_GENERATOR1, 4, REFUGEE_CAMP, WAR_MACHINE_FACTORY: "Would you like to recruit?"
VISIT_OBJECTS = (9, 83, 102, 215)  # BORDER_GUARD (pass: it goes), SEER_HUT, QUEST_GUARD (the quest completed), TREE_OF_KNOWLEDGE
DANGER_RANGE = 15.0  # tiles: an enemy hero this far reaches a tile with even odds (about a day's walk)
SIGHT_RADIUS = 5  # tiles a hero reveals around it (VCMI's scouting radius without the Scouting skill)
HERO_XP = TOWN_XP = 500.0  # experience for beating a hero, for taking a town (VCMI)
# value_logit: OBJECT_BASE x tanh(gold / BASE_GOLD) + sign x log(1 + |gold| / OBJECT_SCALE): about +2 for anything worth
# taking (a +-0.5 logit nudge does nothing among ~300 legal tiles), Nullkiller2's spread on a log scale, 4.0 at 10,000
OBJECT_BASE, BASE_GOLD, OBJECT_SCALE = 2.0, 300.0, 1565.0
MOVEMENT_PER_TILE = 100.0  # movement points a step on normal terrain costs (diagonals more, roads less)


# ---- small helpers ----

def bit(flags, value):
	return torch.remainder(torch.div(flags, value, rounding_mode="floor"), 2) == 1


def log_add(a, b):
	"""log(e^a + e^b) (torch.logaddexp, which ONNX opset 17 lacks)."""
	return torch.maximum(a, b) + torch.log1p(torch.exp(-(a - b).abs()))


def one_hot(index, n):
	return (index.unsqueeze(-1) == torch.arange(n, device=index.device)).float()


def pair_table():
	"""[OBJECT_VOCAB + 1, MAX_SUBTYPES + 1] an (object, subtype)'s row (constants.OBJECT_PAIRS), PAIR_OTHER outside it."""
	table = torch.full((c.OBJECT_VOCAB + 1, c.MAX_SUBTYPES + 1), c.PAIR_OTHER, dtype=torch.long)
	for (obj, subtype), row in c.OBJECT_PAIRS.items():
		if obj < c.OBJECT_VOCAB:
			table[obj, subtype] = row
	return table


def object_pair(table, obj, subtype):
	"""The rows (pair_table: a module's buffer) of (object, subtype) id pairs."""
	obj = torch.where((obj >= 0) & (obj < c.OBJECT_VOCAB), obj, torch.full_like(obj, c.OBJECT_VOCAB))
	subtype = torch.where((subtype >= 0) & (subtype < c.MAX_SUBTYPES), subtype, torch.full_like(subtype, c.MAX_SUBTYPES))
	return table[obj, subtype]


def bucket(kind, value, subtype):
	"""A hashed embedding row for (kind, value, subtype) id triples."""
	return torch.remainder(torch.remainder((kind + 1) * 7919 + (value + 1) * 131 + subtype.clamp(min=0) * 7, c.SUBTYPE_HASH), c.SUBTYPE_BUCKETS)


def bounded(raw, low, high, start, step):
	"""A learnable prior parameter kept within [low, high]: start when raw is 0 (where weight decay pulls it back),
	moving `step` times faster than a plain weight (model.CORRECTION_STEP), smooth everywhere."""
	offset = math.log((start - low) / (high - start))
	return low + (high - low) * torch.sigmoid(step * raw + offset)


def value_logit(gold):
	"""A value in gold as a prior logit: ~+2 for anything worth having, +2.2 for 550 gold, +3.3 for 4,000, +4.0 for
	10,000, the same below 0 for losses, and smooth through 0 (no jump between a small gain and a small loss)."""
	return OBJECT_BASE * torch.tanh(gold / BASE_GOLD) + torch.sign(gold) * torch.log1p(gold.abs() / OBJECT_SCALE)


def offer(logits, legal):
	"""What a table offers: its best legal entry's prior logit, 0 when nothing is worth anything. logits, legal
	[B, ...] -> [B]. The best, not a sum: early in a game hundreds of fogged areas are each mildly worth exploring, and
	a soft sum over them (log 1 + sum e^p - 1) came to ~6 logits from their number alone (it held END back for good)."""
	return torch.relu(logits).masked_fill(~legal, 0.0).flatten(1).amax(dim=1)


def signed_offer(logits, legal):
	"""What a table of moves offers against standing still: its best legal entry's prior logit, below 0 when every one
	is worse than staying (its prior counts the night's danger: model.tile_features, travel_prior), 0 when none is
	legal. offer's floor at 0 left that to the learned logits, which prefer spending a hero's movement: e5's games of
	2026-11-10, a hero in a town with 196 movement left took a TRAVEL whose stop was beside it (P 0.50, END 0.40), every
	TRAVEL as bad, and died there."""
	best = logits.masked_fill(~legal, -1e4).flatten(1).amax(dim=1)
	return torch.where(legal.flatten(1).any(dim=1), best, torch.zeros_like(best))


def relative_position(delta):
	"""[..., 8] features of offsets [..., 3] in tiles (x, y, level): direction at 8 and 32 tiles, Chebyshev distance at
	8, 32 and 128 tiles, the same level. Every distance in tiles: the same on any map size."""
	distance = torch.maximum(delta[..., 0].abs(), delta[..., 1].abs())
	return torch.cat(
		[signed_scales(delta[..., 0], (8, 32)), signed_scales(delta[..., 1], (8, 32)), scales(distance, (8, 32, 128)), (delta[..., 2] == 0).float().unsqueeze(-1)],
		dim=-1,
	)


# ---- armies and heroes ----

def typical_counts(counts, detailed, t):
	"""Exact counts, or the typical count of a quantity id where not detailed (what a human sees)."""
	typical = t.quantity_counts[counts.clamp(0, len(QUANTITY_COUNTS) - 1)]
	return torch.where(detailed, counts.clamp(min=0).float(), typical)


def army(creatures, counts, detailed, t):
	"""An army's creatures as seen [..., A]: (counts, its strength (count x fight value, NK2's getArmyStrength), its
	worth in gold (count x (cost + u), empire.py's), the experience for killing it (count x hit points))."""
	present = creatures >= 0
	index = vocab_index(creatures, c.CREATURE_VOCAB)
	count = typical_counts(counts, detailed.unsqueeze(-1).expand_as(counts), t) * present
	power = (count * t.fight_value[index]).sum(dim=-1)
	gold = (count * (t.creature_cost[index] + t.creature_unit[index])).sum(dim=-1)
	health = (count * t.creature_health[index]).sum(dim=-1)
	return count, power, gold, health


def hero_strength(primary, power):
	"""log of a hero's army strength x fighting strength sqrt((1 + 0.05 attack)(1 + 0.05 defense)) (NK2's
	getTotalStrength); for a town's garrison, power alone (primary 0)."""
	p = primary.clamp(min=0).float()
	return torch.log1p(power) + 0.5 * torch.log((1 + 0.05 * p[..., 0]) * (1 + 0.05 * p[..., 1]))


LS_DAYS, LS_REACH, GUARD_TURNS = 7, 16, 15  # (far_guard, e5 for the user 2026-11-28 10:09: a rival hero defends its town if it can be home before we arrive: a listed one (age 0) or a last-seen row at most LS_DAYS days old, within LS_REACH tiles (about a window radius, a day's walk) x (its age + our turns to the town); our turns counted up to GUARD_TURNS)


def last_seen_strength(x, t):
	"""(far_guard) each last-seen row's log strength [B, LAST_SEEN] (schema 23's ls_*), as a listed rival hero's: its army
	as seen (army: quantity ids where not detailed) and its attack and defense (hero_strength)."""
	return hero_strength(x["ls_primary"], army(x["ls_army_creature"], x["ls_army_count"], x["ls_detailed"], t)[1])


def _feature_guard_turns(x, pos, owner, present, age):
	"""(far_guard) the fewest turns [B, T, N] we may take to a town before rival hero n (its owner's, on its level) could
	be there: ceil(its tiles away / LS_REACH) - its age, at least 0; GUARD_TURNS + 1 where it can never count."""
	tiles = (x["t_pos"][:, :, None, :2] - pos[:, None, :, :2]).abs().amax(dim=-1)
	need = (torch.div(tiles + LS_REACH - 1, LS_REACH, rounding_mode="floor") - age[:, None, :]).clamp(min=0)
	ok = present[:, None, :] & (owner[:, None, :] == x["t_owner"][:, :, None]) & (x["t_pos"][:, :, None, 2] == pos[:, None, :, 2])
	return torch.where(ok, need, torch.full_like(need, GUARD_TURNS + 1))


def _feature_guard_by_turns(turns, power):
	"""(far_guard) the strongest guard [B, T, GUARD_TURNS + 1] at each of our turns 0..GUARD_TURNS: the largest power
	(exp of a log strength) of the heroes whose turns [B, T, N] are at most that; 0 none."""
	steps = torch.arange(GUARD_TURNS + 1, device=turns.device)
	able = turns.unsqueeze(-1) <= steps  # [B, T, N, S]
	return (able.float() * power[:, None, :, None]).amax(dim=2)


GUARD_STEEP_REACH = float(os.environ.get("ALPHA_GUARD_STEEP_REACH", "") or 4.0)  # (spec LW step 2: the readiness sigmoid's steepness a turn; fixed)
GUARD_STEEP_MEMORY = float(os.environ.get("ALPHA_GUARD_STEEP_MEMORY", "") or 2.0)  # (spec LW step 2: the memory sigmoid's steepness a day; fixed)


def _feature_guard_ready(x, pos, owner, present, age, reach):
	"""(far_guard, spec LW step 2) each rival hero's readiness [B, T, N, GUARD_TURNS + 1] to be home by our turn k:
	sigmoid(GUARD_STEEP_REACH x (k + age - (tiles - 0.5) / reach)), the hard rule's ceil(tiles / reach) - age <= k made smooth
	(tiles are whole: its edge between tiles = reach x n, in, and reach x n + 1, out); 0 where it can never count (another
	owner, another level, absent). reach: tiles a turn, a tensor (the model's guard_reach)."""
	tiles = (x["t_pos"][:, :, None, :2] - pos[:, None, :, :2]).abs().amax(dim=-1).float()
	ok = present[:, None, :] & (owner[:, None, :] == x["t_owner"][:, :, None]) & (x["t_pos"][:, :, None, 2] == pos[:, None, :, 2])
	steps = torch.arange(GUARD_TURNS + 1, device=tiles.device, dtype=tiles.dtype)
	ready = torch.sigmoid(GUARD_STEEP_REACH * (steps + age.float()[:, None, :, None] - (tiles[..., None] - 0.5) / reach))
	return ready * ok[..., None]


def guard_memory_weight(age, present, memory):
	"""(far_guard, spec LW step 2) a last-seen row's weight [B, LAST_SEEN]: sigmoid(GUARD_STEEP_MEMORY x (memory + 0.5 - age)),
	the hard rule's age <= LS_DAYS made smooth (ages are whole days: its edge between memory, in, and memory + 1, out);
	0 for an empty row. memory: days, a tensor (the model's guard_memory)."""
	return torch.sigmoid(GUARD_STEEP_MEMORY * (memory + 0.5 - age.float())) * present


def _feature_owner_unseen(x):
	"""(far_guard) [B, T]: a rival's town whose owner has no hero listed now and none in a last-seen row of at most LS_DAYS
	days: that rival's army is unknown."""
	owner = x["t_owner"][:, :, None]
	listed = (x["h_present"][:, None, :] & (x["h_owner"][:, None, :] == owner)).any(dim=-1)
	seen = (x["ls_present"][:, None, :] & (x["ls_age"][:, None, :] <= LS_DAYS) & (x["ls_owner"][:, None, :] == owner)).any(dim=-1)
	rival = x["t_present"] & (x["t_owner"] != c.OWNER_NONE) & (x["t_owner"] != c.OWNER_SELF)
	return rival & ~listed & ~seen


def _feature_visitor_is_garrison(x):
	"""(far_guard) [B, H]: a rival hero on a town's tile whose army as seen is exactly that town's garrison as seen (a hero
	in the town: VCMI shows its army as the town's), so the two are one army, counted once."""
	on = (x["h_pos"][:, :, None, :] == x["t_pos"][:, None, :, :]).all(dim=-1) & x["t_present"][:, None, :]  # [B, H, T]
	same = (x["h_army_creature"][:, :, None, :] == x["t_garrison_creature"][:, None, :, :]).all(dim=-1) & (x["h_army_count"][:, :, None, :] == x["t_garrison_count"][:, None, :, :]).all(dim=-1)
	stacked = (x["t_garrison_creature"] >= 0).any(dim=-1)[:, None, :]
	return (on & same & stacked).any(dim=-1) & x["h_present"]


def _feature_far_entry(x):
	"""(far_travel) [B, HO, T]: hero slot q of ours has a far MOVE entry onto town t this decision (the town's tile in its own
	window, legal, w_turns >= 1: ALPHA_MAP_FAR_TOWN's)."""
	hp, tp = x["h_pos"][:, :HO, None, :], x["t_pos"][:, None, :, :]
	row, column = tp[..., 1] - hp[..., 1] + c.WINDOW_RADIUS, tp[..., 0] - hp[..., 0] + c.WINDOW_RADIUS  # [B, HO, T]
	inside = (row >= 0) & (row < c.WINDOW) & (column >= 0) & (column < c.WINDOW) & (tp[..., 2] == hp[..., 2]) & (x["w_extra"][:, :HO, None] == 0) & x["h_present"][:, :HO, None]
	flat = (row.clamp(0, c.WINDOW - 1) * c.WINDOW + column.clamp(0, c.WINDOW - 1)).reshape(row.shape[0], HO, -1)
	legal = x["move_mask"][:, :HO].reshape(row.shape[0], HO, -1).gather(2, flat).reshape(row.shape).bool()
	far = x["w_turns"][:, :HO].reshape(row.shape[0], HO, -1).gather(2, flat).reshape(row.shape) >= 1
	return inside & legal & far & x["t_present"][:, None, :]


def far_guard(x, listed_strength, seen_strength, our_strength, unseen_scale=1.0, reach=None, memory=None):
	"""(far_guard) each town's guard [B, T, GUARD_TURNS + 1] as a power (exp of a log strength; 0 none), by our turns to
	it: the strongest hero of its owner that can be home before we arrive, among today's listed heroes not on its tile (its
	visitor, counted apart) and the last-seen rows at most LS_DAYS old (_feature_guard_turns); where that owner has no hero
	seen in LS_DAYS days, our own strongest hero's power at every turn (the rival taken as our equal until seen).
	listed_strength [B, H], seen_strength [B, LAST_SEEN] log strengths; our_strength [B] our strongest hero's; unseen_scale (spec LW:
	the model's unseen_guard_weight, 1 the rule as it was) times that power in the unknown branch. reach and memory (spec LW
	step 2: the model's guard_reach and guard_memory, tensors): the smooth rule, the guard at our turn k the largest power x
	readiness (x a row's memory weight), the owner unseen as 1 - the largest weight among its listed heroes (1) and rows,
	the unknown branch mixed by it; None: the hard rule as it was."""
	if reach is not None:
		return _far_guard_smooth(x, listed_strength, seen_strength, our_strength, unseen_scale, reach, memory)
	off_tile = ~(x["t_pos"][:, :, None, :] == x["h_pos"][:, None, :, :]).all(dim=-1)
	listed_present = x["h_present"] & (x["h_owner"] != c.OWNER_SELF)
	listed = torch.where(off_tile, _feature_guard_turns(x, x["h_pos"], x["h_owner"], listed_present, torch.zeros_like(x["h_owner"])), GUARD_TURNS + 1)
	seen = _feature_guard_turns(x, x["ls_pos"], x["ls_owner"], x["ls_present"] & (x["ls_age"] <= LS_DAYS), x["ls_age"])
	guard = torch.maximum(_feature_guard_by_turns(listed, torch.exp(listed_strength.float())), _feature_guard_by_turns(seen, torch.exp(seen_strength.float())))
	unknown = _feature_owner_unseen(x)[..., None]
	rival = (x["t_present"] & (x["t_owner"] != c.OWNER_NONE) & (x["t_owner"] != c.OWNER_SELF))[..., None]
	return torch.where(unknown, (torch.exp(our_strength.float()) * unseen_scale)[:, None, None].expand_as(guard), guard) * rival


def _far_guard_smooth(x, listed_strength, seen_strength, our_strength, unseen_scale, reach, memory):
	"""(spec LW step 2) far_guard by the smooth readiness and memory: see far_guard."""
	off_tile = ~(x["t_pos"][:, :, None, :] == x["h_pos"][:, None, :, :]).all(dim=-1)  # [B, T, H]
	listed_present = x["h_present"] & (x["h_owner"] != c.OWNER_SELF)
	ready_listed = _feature_guard_ready(x, x["h_pos"], x["h_owner"], listed_present, torch.zeros_like(x["h_owner"]), reach) * off_tile[..., None]
	weight = guard_memory_weight(x["ls_age"], x["ls_present"], memory)  # [B, LS]
	ready_seen = _feature_guard_ready(x, x["ls_pos"], x["ls_owner"], x["ls_present"], x["ls_age"], reach) * weight[:, None, :, None]
	guard = torch.maximum((ready_listed * torch.exp(listed_strength.float())[:, None, :, None]).amax(dim=2), (ready_seen * torch.exp(seen_strength.float())[:, None, :, None]).amax(dim=2))
	owner = x["t_owner"][:, :, None]
	listed = (x["h_present"][:, None, :] & (x["h_owner"][:, None, :] == owner)).any(dim=-1).float()
	seen = (weight[:, None, :] * (x["ls_owner"][:, None, :] == owner)).amax(dim=-1)
	rival = (x["t_present"] & (x["t_owner"] != c.OWNER_NONE) & (x["t_owner"] != c.OWNER_SELF)).float()
	unseen = ((1.0 - torch.maximum(listed, seen)) * rival)[..., None]  # [B, T, 1]
	ours = (torch.exp(our_strength.float()) * unseen_scale)[:, None, None]
	return (unseen * ours + (1.0 - unseen) * guard) * rival[..., None]


# ---- a fight's strength, several ways (the user, 2026-11-04: estimates that agree are easier to act on) ----



def army_battle(creatures, counts, detailed, t):
	"""An army's fighting numbers as seen [..., A] -> [...] each: (its damage a round, every stack's average damage x
	count; its attack, damage-weighted; its defense, hit-point-weighted), from the creatures' own stats (vocab)."""
	present = creatures >= 0
	index = vocab_index(creatures, c.CREATURE_VOCAB)
	count = typical_counts(counts, detailed.unsqueeze(-1).expand_as(counts), t) * present
	damage = count * t.creature_damage[index]
	health = count * t.creature_health[index]
	total = damage.sum(dim=-1)
	attack = (damage * t.creature_attack[index]).sum(dim=-1) / total.clamp(min=1e-6)
	defense = (health * t.creature_defense[index]).sum(dim=-1) / health.sum(dim=-1).clamp(min=1e-6)
	return total, attack, defense


def damage_modifier(difference):
	"""VCMI's damage factor for an attack of `difference` points over the defender's defense: +5% a point (at most
	+300%), -2.5% a point under it (at most -70%; game_values' constants)."""
	return 1.0 + ATTACK_STEP * difference.clamp(0.0, ATTACK_POINTS) - DEFENSE_STEP * (-difference).clamp(0.0, DEFENSE_POINTS)


def army_multiplier(attack, defense, power=None, knowledge=None, spellbook=None, step=0.0):
	"""game_values.army_multiplier of tensors: what each hero's battle attack and defense make of the army it leads, and
	its spellbook (with power, knowledge: game_values.spell_factor at step)."""
	dealt = 1.0 + ATTACK_STEP * attack.float().clamp(0.0, ATTACK_POINTS)
	spells = 1.0
	if spellbook is not None:
		spells = 1.0 + step * torch.sqrt(power.float().clamp(min=0.0) * knowledge.float().clamp(min=0.0)) * spellbook.float()
	taken = 1.0 - DEFENSE_STEP * defense.float().clamp(0.0, DEFENSE_POINTS)
	return torch.sqrt(dealt / taken) * spells


def spell_damage(x, t):
	"""Each hero's spell damage a round [B, H]: its best damage spell (DAMAGE_SPELLS, at its spell power) cast as often
	as its mana allows, at most SPELL_ROUNDS times, spread over SPELL_ROUNDS rounds. 0 without one (or what we cannot see:
	the other players' heroes' spells)."""
	device = x["h_spells"].device
	ids = constant([s[0] for s in DAMAGE_SPELLS], device, torch.long)  # (made once per device: no copy inside a CUDA graph)
	base, per_power, cost = (constant([s[k] for s in DAMAGE_SPELLS], device, torch.float32) for k in (1, 2, 3))
	known = x["h_spells"].index_select(-1, ids) > 0  # [B, H, S]
	power = x["h_primary"][..., 2].clamp(min=0).float().unsqueeze(-1)
	casts = torch.minimum(torch.floor(x["h_mana"].clamp(min=0).float().unsqueeze(-1) / cost), torch.full_like(cost, SPELL_ROUNDS))
	return ((base + per_power * power) * casts * known).amax(dim=-1) / SPELL_ROUNDS


def hero_multipliers(primary, artifacts, t):
	"""What each hero makes of the army it leads in Φ [..] (primary [.., 4], its items' included; artifacts [.., worn]):
	unled_share x army_multiplier at its attack, defense, spell power and knowledge, its spellbook (artifact SPELLBOOK
	worn), empire.hero_multiplier's."""
	spellbook = (artifacts == SPELLBOOK).any(dim=-1)
	return t.unled_share * army_multiplier(primary[..., 0], primary[..., 1], primary[..., 2], primary[..., 3], spellbook, t.spell_step)


def hopeless(ratio):
	"""How hopeless a fight is by its log strength ratio (ours over theirs) [...]: ~0 while the enemy is at most ~e times as
	strong, then a unit an e-fold more, /3 (a guard 54x our strength ~0.92), softly bounded at 2 (e^7). Smooth (the user,
	2026-11-04: a softplus at a quarter's temperature for the ramp's kink, a tanh for its bound): ~0.06 at e times."""
	ramp = 0.25 * F.softplus((-ratio - 1.0) / 0.25)
	return 6.0 * torch.tanh(ramp / 6.0) / 3.0


def strength_view(ratio):
	"""A log strength ratio as a feature [...]: itself near even, softly bounded at +-2 (e^2 times either way)."""
	return 2.0 * torch.tanh(ratio / 2.0)


def race_strength(health, damage, attack, defense, their_health, their_damage, their_attack, their_defense, spells=0.0):
	"""A fight's log strength ratio (ours over theirs) as a damage race: each side's hit points x the damage it deals a
	round (its stacks' damage at its attack against the other's defense, damage_modifier; ours plus `spells` a round),
	the square root of each (the units of log1p(army strength): an army twice as big is log 2 stronger)."""
	ours = damage * damage_modifier(attack - their_defense) + spells
	theirs = their_damage * damage_modifier(their_attack - defense)
	return 0.5 * (torch.log1p(health * ours) - torch.log1p(their_health * theirs))


def fractional_level(experience, table):
	"""A hero's level with the way to the next (game_values.fractional_level): 1500 experience -> 2.5."""
	top = table.shape[0]
	level = (experience.unsqueeze(-1) >= table).sum(dim=-1).clamp(min=1)  # table[0] = 0: level 1 at least
	low = table[(level - 1).clamp(max=top - 1)]
	high = table[level.clamp(max=top - 1)]
	way = torch.where(level < top, (experience - low) / (high - low).clamp(min=1), torch.zeros_like(experience))
	return level.float() + way.clamp(0, 1)


def next_level_gain(primary, t):
	"""What a hero's next level-up brings in Φ (empire.py skill_value) [...]: a primary point (the next past those it
	has), a secondary skill level, the level's bonus. primary [..., 4] without items."""
	points = primary.clamp(min=0).sum(dim=-1).float()
	return t.primary_point * (points - t.primary_base + 1).clamp(min=0) + t.skill_level + t.level_bonus


def skill_value(primary, skills, experience, spells, t):
	"""empire.skill_value of heroes [...]: primary [..., 4] without items, skills [..., N_SECONDARY_SKILLS] levels,
	experience [...], spells [..., N_SPELLS] in the spellbook."""
	points = primary.clamp(min=0).sum(dim=-1).float()
	extra = (points - t.primary_base).clamp(min=0)
	level = fractional_level(experience.clamp(min=0).float(), t.level_experience)
	whole = level.floor()
	levels = skills.clamp(min=0).sum(dim=-1).float()
	known = (spells.float() * t.spell_value).sum(dim=-1) if spells is not None else 0.0  # (None: without spells, main_scores')
	return t.skill_level * (levels - t.fresh_skill_levels) + t.primary_point * extra * (extra + 1) / 2 + t.level_bonus * (whole - 1).clamp(min=0) + (level - whole) * next_level_gain(primary, t) + known


def main_hero(values, present):
	"""[B, H] bool: the strongest present hero (the most skill_value; the first of equals), empire.heroes_value's."""
	best = values.masked_fill(~present, float("-inf")).argmax(dim=-1, keepdim=True)
	return (torch.arange(values.shape[-1], device=values.device) == best) & present


def _feature_primary_site_worth(x, t):
	"""(spec PS, switch primary_sites, e5 for the user 2026-11-29) what a visit to each primary site is worth to each hero of
	ours [B, HO, OBJECT_VOCAB] (gold, the vocabulary's object index): empire.skill_value (features.skill_value, the same
	function) with the site's primary points added less without (t.primary_site_points: the engine's
	rewardableOncePerHero.json), x 1 for the strongest hero (main_hero, hero_worth's) and SECONDARY_SHARE for the others,
	less the site's gold price (t.primary_site_cost); 0 for any other object and for a slot with no hero of ours.
	Computed once for each distinct point count (t.primary_site_counts) and gathered (t.primary_site_slot)."""
	values, present = own_skill_values(x, t)
	weight = torch.where(main_hero(values, present), torch.ones_like(values), torch.full_like(values, t.secondary_share))
	counts = t.primary_site_counts  # [S]
	primary = x["h_primary_base"][:, :HO].unsqueeze(2)  # [B, HO, 1, 4]
	bumped = primary + F.pad(counts.to(primary.dtype)[None, None, :, None], (0, 3))  # [B, HO, S, 4]: the points added to one (the reward reads their sum)
	grow = lambda v: v.unsqueeze(2).expand(*v.shape[:2], counts.shape[0], *v.shape[2:])  # noqa: E731
	gain = skill_value(bumped, grow(x["h_skills"][:, :HO]), grow(x["h_exp"][:, :HO]), grow(x["h_spells"][:, :HO]), t) - values.unsqueeze(-1)  # [B, HO, S]
	slot = t.primary_site_slot  # [V], -1 for no site
	worth = (weight.unsqueeze(-1) * gain).index_select(2, slot.clamp(min=0)) - t.primary_site_cost  # [B, HO, V]
	return torch.where(slot >= 0, worth, torch.zeros_like(worth)) * present.unsqueeze(-1)


def armed_share(army_gold, t, armyless=None):
	"""empire.hero_base_value's share of HERO_BASE [...] at a hero's army worth (gold at cost + u): armyless_share with
	none, 1 from armed_army on. armyless: Φ's (t.phi_armyless_share) where Φ is priced, else the stakes' t.armyless_share."""
	armyless = t.armyless_share if armyless is None else armyless
	return armyless + (1 - armyless) * (army_gold.clamp(min=0) / t.armed_army).clamp(max=1.0)


def heroes_value(values, present, armed, t, base=None):
	"""empire.heroes_value [B]: each hero's HERO_BASE (base: Φ's t.phi_hero_base where Φ is priced, else t.hero_base) at
	its armed_share (armed [B, H]), the strongest hero's skill_value (values [B, H]) in full, the others' at SECONDARY_SHARE."""
	weight = torch.where(main_hero(values, present), torch.ones_like(values), torch.full_like(values, t.secondary_share))
	return ((t.hero_base if base is None else base) * armed + weight * values).mul(present.float()).sum(dim=-1)


def own_armed(x, t, armyless=None):
	"""Our heroes' armed_share [B, HO] (their armies at cost + u, exact counts: ours)."""
	creatures = x["h_army_creature"][:, :HO]
	_, _, gold, _ = army(creatures, x["h_army_count"][:, :HO], torch.ones_like(creatures[..., 0], dtype=torch.bool), t)
	return armed_share(gold, t, armyless)


def own_skill_values(x, t):
	"""Our heroes' skill_value [B, HO] and which are present [B, HO]."""
	present = x["h_present"][:, :HO] & (x["h_owner"][:, :HO] == c.OWNER_SELF)
	return skill_value(x["h_primary_base"], x["h_skills"][:, :HO], x["h_exp"][:, :HO], x["h_spells"][:, :HO], t), present


def battle_chance(table, value):
	"""empire._chance: the battle chance (24ths) at luck or morale values [...], capped at -3..+3."""
	return constant(table, value.device)[(value.clamp(-3, 3) + 3).long()]


def speed_factors(creatures, counts, t):
	"""empire.speed_factor of armies [..., A] -> [...]: what a hero's movement makes of the army it leads,
	(MOVEMENT_POINTS_LAND at its slowest creature's speed / the fastest's) ^ speed_power; 1 for an empty army."""
	present = (creatures >= 0) & (counts > 0)
	speed = t.creature_speed[vocab_index(creatures, c.CREATURE_VOCAB)]
	slowest = torch.where(present, speed, torch.full_like(speed, len(MOVEMENT_POINTS_LAND))).amin(dim=-1)
	points = constant(MOVEMENT_POINTS_LAND, slowest.device)[slowest.clamp(0, len(MOVEMENT_POINTS_LAND) - 1).long()]
	return (points / MOVEMENT_POINTS_LAND[-1]) ** t.speed_power


def make_up_morales(creatures, counts, t):
	"""game_values.make_up_morale of armies [..., A] -> [...]: one faction +1, n of them 2 - n, none 0; any undead -1."""
	present = (creatures >= 0) & (counts > 0)
	index = vocab_index(creatures, c.CREATURE_VOCAB)
	ids = torch.arange(-1, c.FACTION_VOCAB + 1, device=creatures.device)  # (-1: a creature of no faction)
	factions = ((t.creature_faction[index].unsqueeze(-1) == ids) & present.unsqueeze(-1)).any(dim=-2).sum(dim=-1).float()
	undead = ((t.creature_undead[index] > 0) & present).any(dim=-1).float()
	return torch.where(factions == 1, 1.0, 2.0 - factions) * (factions > 0).float() - undead


def make_up_values(creatures, counts, rest, t):
	"""empire.make_up_value of armies [..., A] -> [...] (gold): the battle chance their make-up's morale (make_up_morales)
	adds over the rest of their hero's morale (rest [...]: its morale without the make-up's), within the caps,
	army_morale a 24th of the living army at cost + u."""
	from .empire import MORALE_CHANCE

	make_up = make_up_morales(creatures, counts, t)
	gained = battle_chance(MORALE_CHANCE, rest + make_up) - battle_chance(MORALE_CHANCE, rest)
	index = vocab_index(creatures, c.CREATURE_VOCAB)
	worth = counts.clamp(min=0).float() * (t.creature_cost[index] + t.creature_unit[index]) * (creatures >= 0)
	return t.army_morale * gained * (worth * t.creature_morale[index]).sum(dim=-1)


def bulk_moves(into, source):
	"""Which of an army's stacks VCMI's bulk move (CGameHandler::bulkMoveArmy: GIVE_ALL's, GATHER's) takes into another
	[..., A] bool (into, source: creature ids [..., A], -1 empty): in the source's slots' order, onto the creature's stack
	there, else into a free slot while one is left (each new creature's stack takes one), else it stays."""
	there_now = into >= 0
	free = (~there_now).sum(dim=-1)
	moved = []
	for slot in range(source.shape[-1]):
		creature = source[..., slot]
		present = creature >= 0
		there = ((into == creature.unsqueeze(-1)) & there_now).any(dim=-1)
		takes = present & ~there & (free > 0)
		moved.append(present & (there | takes))
		free = free - takes.long()
	return torch.stack(moved, dim=-1)


def bulk_kept(creatures, counts, moved, t):
	"""What VCMI's bulk move leaves its source when every stack would go (CGameHandler::bulkMoveArmy: a hero is never left
	without troops; AlphaMapAI's GIVE_ALL names the slot): one creature of the stack of the least power (AI value x count,
	CStackInstance::getPower; the first of equals in slot order) [..., A] (1.0 there); 0 elsewhere, and where some stack
	stays anyway. creatures, counts: the source's [..., A]; moved: bulk_moves' [..., A]."""
	present = (creatures >= 0) & (counts > 0)
	all_go = ((moved & present) | ~present).all(dim=-1, keepdim=True) & present.any(dim=-1, keepdim=True)
	power = torch.where(present, counts.float() * t.creature_ai_value[vocab_index(creatures, c.CREATURE_VOCAB)], torch.full_like(counts.float(), float("inf")))
	weakest = power.argmin(dim=-1, keepdim=True)
	return ((torch.arange(creatures.shape[-1], device=creatures.device) == weakest) & all_go).float()


def led_values(creatures, counts, multiplier, rest, t):
	"""What armies [..., A] count in Φ led by a hero (gold, [...]): their worth x the hero's multiplier (hero_multipliers)
	at the lead weight (lead_factor) x its movement (speed_factors), and their make-up's morale (make_up_values, over
	rest: the hero's morale without its make-up's). An exchange's or a gather's armies joined: their slots concatenated."""
	index = vocab_index(creatures, c.CREATURE_VOCAB)
	worth = (counts.clamp(min=0).float() * (t.creature_cost[index] + t.creature_unit[index]) * (creatures >= 0)).sum(dim=-1)
	return worth * lead_factor(multiplier, t) * speed_factors(creatures, counts, t) + make_up_values(creatures, counts, rest, t)


def lead_factor(multiplier, t):
	"""empire.led_multiplier: what an army counts at in Φ by its multiplier (hero_multipliers', or unled_share: unled_lead)
	at the lead weight h (t.phi_lead_weight, the learner's fill): 1 + h x (multiplier - 1); the multiplier itself at 1."""
	h = t.phi_lead_weight
	return torch.where(h == 1, multiplier, 1 + h * (multiplier - 1))


def unled_lead(t):
	"""What an army no hero leads counts at in Φ (a garrison's, a mine's): lead_factor of unled_share."""
	return lead_factor(torch.full_like(t.phi_lead_weight, t.unled_share), t)  # (a fill on the device: a CUDA graph refuses new_tensor's host copy)


def unled_loss(t):
	"""unled_lead - 1, what a stack loses into a garrison over its worth: h x (unled_share - 1), the difference taken in
	double as before (at h = 1 the same float as unled_share - 1.0)."""
	return t.phi_lead_weight * torch.full_like(t.phi_lead_weight, t.unled_share - 1.0)  # (a fill on the device, as unled_lead)


def own_make_up_values(x, t):
	"""empire.make_up_value of our heroes [B, HO]: their army's make-up's morale over the rest of their morale (h_morale
	holds the make-up's: VCMI's bonus of source ARMY)."""
	creatures, counts = x["h_army_creature"][:, :HO], x["h_army_count"][:, :HO]
	return make_up_values(creatures, counts, x["h_morale"][:, :HO].float() - make_up_morales(creatures, counts, t), t)


def boost_values(x, t):
	"""empire.boost_value of our heroes [B, HO]: what their luck and morale until the next battle add (the battle
	chance over the rest of their luck and morale, within the caps), BOOST a 24th of the army each lifts at cost + u."""
	from .empire import LUCK_CHANCE, MORALE_CHANCE

	luck, morale = x["h_luck"][:, :HO], x["h_morale"][:, :HO]
	gained_luck = battle_chance(LUCK_CHANCE, luck) - battle_chance(LUCK_CHANCE, luck - x["h_battle_luck"])
	gained_morale = battle_chance(MORALE_CHANCE, morale) - battle_chance(MORALE_CHANCE, morale - x["h_battle_morale"])
	creatures = x["h_army_creature"][:, :HO]
	index = vocab_index(creatures, c.CREATURE_VOCAB)
	worth = x["h_army_count"][:, :HO].clamp(min=0).float() * (t.creature_cost[index] + t.creature_unit[index]) * (creatures >= 0)
	return t.boost * (gained_luck * (worth * t.creature_luck[index]).sum(dim=-1) + gained_morale * (worth * t.creature_morale[index]).sum(dim=-1))


def level_gains(x, t):
	"""What each hero of ours gains in Φ for a level of experience [B, HO]: its next level-up, at its weight (the
	strongest hero's in full, the others' at SECONDARY_SHARE)."""
	values, present = own_skill_values(x, t)
	weight = torch.where(main_hero(values, present), torch.ones_like(values), torch.full_like(values, t.secondary_share))
	return weight * next_level_gain(x["h_primary_base"], t) * present


def experience_value(experience, gained, level_gain, t):
	"""What gaining experience is worth to a hero in Φ: the levels it makes at the hero's level_gains (each a level-up's
	worth: a fight's experience rarely makes more than one or two)."""
	return (fractional_level(experience + gained, t.level_experience) - fractional_level(experience, t.level_experience)) * level_gain


def hero_worth(x, t):
	"""Each hero of ours' own worth in Φ [B, HO]: HERO_BASE, its skill_value at its weight (the strongest hero's in full,
	the others' at SECONDARY_SHARE) and its artifacts."""
	values, present = own_skill_values(x, t)
	weight = torch.where(main_hero(values, present), torch.ones_like(values), torch.full_like(values, t.secondary_share))
	artifacts = torch.cat([x["h_artifacts"][:, :HO], x["h_backpack"][:, :HO]], dim=-1)
	carried = (t.artifact_price[vocab_index(artifacts, c.ARTIFACT_VOCAB)] * (artifacts >= 0)).sum(dim=-1)
	return (t.hero_base * own_armed(x, t) + weight * values + carried) * present


def tavern_worth(x, t):
	"""What hiring each hero for hire would add to Φ [B, N_TAVERN] (gold), before its price and the crowding: the
	heroes part's change (empire.heroes_value: HERO_BASE, its skills in full if they beat our strongest hero's, else at
	SECONDARY_SHARE, and ours re-weighed), the army it comes with as Φ prices a hero's (led_values: at cost + u by what it
	makes of it, army_multiplier at its primary skills, its movement and its make-up's morale) and its worn artifacts (a
	spellbook, war machines), as empire_value counts a hero of ours (its mana left out); 0 for an empty slot."""
	present = (x["g_tavern"] >= 0).float()
	_, _, army_gold, _ = army(x["g_tavern_army_creature"], x["g_tavern_army_count"], torch.ones_like(x["g_tavern_army_creature"][..., 0], dtype=torch.bool), t)
	worn = x["g_tavern_artifacts"]
	carried = (t.artifact_price[vocab_index(worn, c.ARTIFACT_VOCAB)] * (worn >= 0)).sum(dim=-1)
	theirs = skill_value(x["g_tavern_primary"], x["g_tavern_skills"], x["g_tavern_exp"], x["g_tavern_spells"], t)  # [B, N_TAVERN]
	ours, mine = own_skill_values(x, t)
	armed, theirs_armed = own_armed(x, t, t.phi_armyless_share), armed_share(army_gold, t, t.phi_armyless_share)  # (Φ's own: t.phi_*)
	before = heroes_value(ours, mine, armed, t, t.phi_hero_base).unsqueeze(-1)
	after = torch.stack([heroes_value(torch.cat([ours, theirs[:, s : s + 1]], dim=1), torch.cat([mine, torch.ones_like(mine[:, :1])], dim=1), torch.cat([armed, theirs_armed[:, s : s + 1]], dim=1), t, t.phi_hero_base) for s in range(theirs.shape[1])], dim=1)
	creatures, counts = x["g_tavern_army_creature"], x["g_tavern_army_count"].float()
	led = led_values(creatures, counts, hero_multipliers(x["g_tavern_primary"], x["g_tavern_artifacts"], t), torch.zeros_like(army_gold), t)  # (its morale: its army's make-up's alone)
	return (after - before + led + carried) * present


STOCK_FLOORS = (30.0, 20.0, 30.0, 20.0, 20.0, 20.0, 10000.0)  # (empire.STOCK_FLOORS: wood, mercury, ore, sulfur, crystal, gems, gold)
STOCK_EXCLUDED = (6, 26)  # (empire.STOCK_EXCLUDED)


def stock_thresholds(x, t):
	"""empire.stock_thresholds [B, R]: the max of STOCK_FLOORS; the most of each resource any startable building of any town
	of ours costs (not built, its required buildings built, the faction has it; the shipyard and the grail left out);
	and what buys a week's growth of every dwelling we own (in our towns: the dwelling's creature, upgraded where its
	upgrade is built, base growth x the fort line's multiplier, + half for a horde; our dwellings outside towns)."""
	to = c.OWN_TOWNS
	own = own_towns(x)
	built = x["t_built"][:, :to].bool() & own.unsqueeze(-1)  # [B, TO, NB]
	faction = vocab_index(x["t_faction"][:, :to], c.FACTION_VOCAB)
	res = t.building_resources[faction]  # [B, TO, NB, R]
	ids = torch.arange(built.shape[-1], device=built.device)
	allowed = torch.ones_like(ids, dtype=torch.bool)
	for b in STOCK_EXCLUDED:
		allowed = allowed & (ids != b)
	met = ~(t.building_requires[faction] & ~built.unsqueeze(-2)).any(dim=-1)  # [B, TO, NB]: its requirements built
	startable = t.building_exists[faction] & ~built & met & own.unsqueeze(-1) & allowed
	most = torch.where(startable.unsqueeze(-1), res, torch.zeros_like(res)).amax(dim=2).amax(dim=1)  # [B, R]
	base_c, up_c = t.dwelling_creature[faction][..., BASE_SLICE], t.dwelling_creature[faction][..., UP_SLICE]  # [B, TO, 7]
	up_built = built[..., UP_SLICE]
	has = built[..., BASE_SLICE] | up_built
	fort = _fort_multiplier(built)  # [B, TO]
	growth = t.creature_growth[vocab_index(base_c, c.CREATURE_VOCAB)] * (base_c >= 0) * has * fort.unsqueeze(-1)  # [B, TO, 7]
	level = t.horde_level[faction]  # [B, TO, NB]
	horde = ((level.unsqueeze(-1) == torch.arange(7, device=level.device)) & built.unsqueeze(-1) & (level >= 0).unsqueeze(-1)).float().sum(dim=2)  # [B, TO, 7]
	growth = growth + 0.5 * growth * horde
	grown = torch.where(up_built & (up_c >= 0), up_c, base_c)
	week = (growth.unsqueeze(-1) * t.creature_resources[vocab_index(grown, c.CREATURE_VOCAB)] * (grown >= 0).unsqueeze(-1)).sum(dim=(1, 2))
	dw_c = x["g_dwelling_creature"]
	outside = (t.creature_growth[vocab_index(dw_c, c.CREATURE_VOCAB)].unsqueeze(-1) * t.creature_resources[vocab_index(dw_c, c.CREATURE_VOCAB)] * (dw_c >= 0).unsqueeze(-1)).sum(dim=1)
	floors = constant(STOCK_FLOORS, most.device, most.dtype)  # (made once per device: a CUDA graph refuses a host copy)
	return torch.maximum(torch.maximum(floors, most), week + outside)


def stock_value(amount, threshold, floor):
	"""empire.stock_value elementwise: amount up to the threshold T, above it T + f x + (1 - f) (T/2) ln(1 + 2x/T)."""
	over = (amount - threshold).clamp(min=0)
	return torch.where(amount <= threshold, amount, threshold + floor * over + (1 - floor) * (threshold / 2) * torch.log1p(2 * over / threshold.clamp(min=1e-6)))


def stock_marginal(amount, threshold, floor):
	"""empire.stock_marginal elementwise: 1 up to the threshold, f + (1 - f) / (1 + 2x/T) above it."""
	over = (amount - threshold).clamp(min=0)
	return torch.where(amount <= threshold, torch.ones_like(amount), floor + (1 - floor) / (1 + 2 * over / threshold.clamp(min=1e-6)))


def stock_resources(x, t):
	"""Φ's resources part [B] under the stockpile discount (empire.empire_value's), the plain sum exactly at phi_stock_floor 1."""
	held = x["g_resources"].clamp(min=0).float()
	plain = (held * t.resource_price).sum(dim=-1)
	discounted = (stock_value(held, stock_thresholds(x, t), t.phi_stock_floor) * t.resource_price).sum(dim=-1)
	return torch.where(t.phi_stock_floor == 1, plain, discounted)


def stock_gain(cost, held, threshold, t):
	"""A purchase's stockpile part [...] (gold), its resources held at their threshold before it: over what it spends (cost
	[..., R]; held and threshold broadcast to it), the price less the change of Φ it makes, p (c - (V(a) - V(a - c)));
	0 while every stock stays at or under its threshold, and at phi_stock_floor 1."""
	c_ = torch.minimum(cost.clamp(min=0), held)
	lost = stock_value(held, threshold, t.phi_stock_floor) - stock_value(held - c_, threshold, t.phi_stock_floor)
	return ((c_ - lost) * t.resource_price).sum(dim=-1)


def stock_build_gain(x, t, threshold):
	"""BUILD's entries' stockpile part [B, TO, NB] (gold): each building's cost (stock_gain)."""
	faction = vocab_index(x["t_faction"][:, : c.OWN_TOWNS], c.FACTION_VOCAB)
	held = x["g_resources"].clamp(min=0).float()
	return stock_gain(t.building_resources[faction], held[:, None, None], threshold[:, None, None], t)


def stock_recruit_gain(x, t, threshold):
	"""RECRUIT's entries' stockpile part [B, TO, LV, AM] (gold): ceil(most x the entry's fraction) creatures, most what is
	for hire and affordable (the C++ Encoder's). Not in the priors: RECRUIT shows no gold figure to fold it into."""
	to = c.OWN_TOWNS
	held = x["g_resources"].clamp(min=0).float()
	creature = x["t_available_creature"][:, :to]
	cost = t.creature_resources[vocab_index(creature, c.CREATURE_VOCAB)]  # [B, TO, LV, R]
	afford = torch.where(cost > 0, torch.floor(held[:, None, None, :] / cost.clamp(min=1e-6)), torch.full_like(cost, 1e9)).amin(dim=-1)
	most = torch.minimum(x["t_available"][:, :to].clamp(min=0).float(), afford) * (creature >= 0)
	amount = torch.ceil(most.unsqueeze(-1) * constant(c.RECRUIT_FRACTIONS, most.device, most.dtype))  # [B, TO, LV, AM]
	return stock_gain(amount.unsqueeze(-1) * cost.unsqueeze(-2), held[:, None, None, None], threshold[:, None, None, None], t)


def stock_upgrade_gain(x, t, threshold):
	"""UPGRADE's entries' stockpile part [B, HD, A] (gold): the stack x its upgrade's cost difference. Not in the priors:
	UPGRADE shows no gold figure to fold it into (the upgrade rule's term only with that rule on)."""
	to = c.OWN_TOWNS
	held = x["g_resources"].clamp(min=0).float()
	stack_c = torch.cat([x["h_army_creature"][:, :HO], x["t_garrison_creature"][:, :to], x["x_creature"].unsqueeze(1)], dim=1)
	stack_n = torch.cat([x["h_army_count"][:, :HO], x["t_garrison_count"][:, :to], x["x_count"].unsqueeze(1)], dim=1).clamp(min=0).float()
	now = vocab_index(stack_c, c.CREATURE_VOCAB)
	up = t.creature_upgrade[now]
	diff = (t.creature_resources[vocab_index(up, c.CREATURE_VOCAB)] - t.creature_resources[now]).clamp(min=0) * ((stack_c >= 0) & (up >= 0)).unsqueeze(-1)
	return stock_gain(stack_n.unsqueeze(-1) * diff, held[:, None, None], threshold[:, None, None], t)


def stock_hire_gain(x, t, threshold):
	"""A hire's stockpile part [B] (gold): its 2,500 gold (stock_gain). Not in the priors (e5, 2026-11-15: at a late
	pile it would flip a hire's prior from -2.6 to about +1.7); the reward counts it."""
	held = x["g_resources"].clamp(min=0).float()
	cost = torch.zeros_like(held)
	cost[:, 6] = HERO_GOLD_COST
	return stock_gain(cost, held, threshold, t)


def rate_correction(views, t):
	"""MOVE's tile logits' addend [K, W, W] from the gain-per-movement and IRR views (rate_views'), each view's weight a
	bounded correction starting at 0 (t.rate_weights, -2..2; e5 for the user, 2026-11-15: beside pair_rate)."""
	return (views.float() * bounded(t.rate_weights, -2.0, 2.0, 0.0, t.correction_step)).sum(dim=-1)


def hire_gain(x, t, worth):
	"""What hiring each hero for hire does to our Φ [B, N_TAVERN] (gold): its worth (tavern_worth) less the hire's
	price and the crowding the extra hero adds (empire.py HERO_PENALTY x heroes^2): + for a week's hero with its army,
	- for one with a lone creature (the user, 2026-10-29)."""
	heroes = (x["h_present"][:, :HO] & (x["h_owner"][:, :HO] == c.OWNER_SELF)).sum(dim=1, keepdim=True).float()
	return worth - HERO_GOLD_COST - t.hero_penalty * (2 * heroes + 1)


# ---- our empire: Φ ----

PHI_PARTS = ("resources", "buildings", "income", "army", "for_hire", "heroes", "artifacts", "mana", "hero_penalty", "explored")
# Φ as the value head reads it: x / (x + c) at these rival values (gold), the 2-player share's own form, so its gradient
# is the share's against a rival worth c. joint1's empires: ~40k on day 1, 88k-272k at a game's end, NK2's ~400k
PHI_SCALES = (3e4, 1e5, 3e5, 1e6)


def empire_value(x, t):
	"""Our empire's value Φ in gold by empire.py's rules from the inputs: its parts [B, PHI_PARTS] and total [B], the
	ledger's to the gold (with the armies in our mines' garrisons and the creatures for hire in our dwellings outside
	towns: without them the value audit saw Φ fall when a hero left troops in a mine, which the ledger does not)."""
	own_heroes = (x["h_present"][:, :HO] & (x["h_owner"][:, :HO] == c.OWNER_SELF)).float()
	own_towns = (x["t_present"][:, : c.OWN_TOWNS] & (x["t_owner"][:, : c.OWN_TOWNS] == c.OWNER_SELF)).float()
	exact = lambda creatures: torch.ones_like(creatures[..., 0], dtype=torch.bool)  # noqa: E731 (ours: exact counts)
	_, _, hero_army, _ = army(x["h_army_creature"][:, :HO], x["h_army_count"][:, :HO], exact(x["h_army_creature"][:, :HO]), t)
	_, _, garrison, _ = army(x["t_garrison_creature"][:, : c.OWN_TOWNS], x["t_garrison_count"][:, : c.OWN_TOWNS], exact(x["t_garrison_creature"][:, : c.OWN_TOWNS]), t)
	_, _, owned, _ = army(x["g_owned_creature"], x["g_owned_count"], exact(x["g_owned_creature"]), t)
	dwelling = x["g_dwelling_creature"]
	dwelling_hire = (x["g_dwelling_count"].clamp(min=0).float() * t.creature_unit[vocab_index(dwelling, c.CREATURE_VOCAB)] * (dwelling >= 0)).sum(dim=-1)
	faction = vocab_index(x["t_faction"][:, : c.OWN_TOWNS], c.FACTION_VOCAB)
	available = x["t_available_creature"][:, : c.OWN_TOWNS]
	artifacts = torch.cat([x["h_artifacts"][:, :HO], x["h_backpack"][:, :HO]], dim=-1)
	usable_mana = torch.minimum(x["h_mana"][:, :HO].clamp(min=0), 3 * x["h_spell_cost"][:, :HO].clamp(min=0)).float()
	parts = torch.stack(
		[
			stock_resources(x, t),  # (the stockpile discount: the plain sum at its floor 1)
			((x["t_built"][:, : c.OWN_TOWNS].float() * t.building_value[faction]).sum(dim=-1) * own_towns).sum(dim=-1),
			t.income_days * (x["g_object_income"].clamp(min=0).float() * t.resource_price).sum(dim=-1),
			(hero_army * lead_factor(hero_multipliers(x["h_primary"][:, :HO], x["h_artifacts"][:, :HO], t), t) * speed_factors(x["h_army_creature"][:, :HO], x["h_army_count"][:, :HO], t) * own_heroes).sum(dim=-1)
			+ unled_lead(t) * ((garrison * own_towns).sum(dim=-1) + owned),  # (armies no hero leads: game_values.unled_share at the lead weight)
			((x["t_available"][:, : c.OWN_TOWNS].clamp(min=0).float() * t.creature_unit[vocab_index(available, c.CREATURE_VOCAB)] * (available >= 0)).sum(dim=-1) * own_towns).sum(dim=-1) + dwelling_hire,
			heroes_value(*own_skill_values(x, t), armed_share(hero_army, t, t.phi_armyless_share), t, t.phi_hero_base) + ((boost_values(x, t) + own_make_up_values(x, t)) * own_heroes).sum(dim=-1),
			((t.artifact_price[vocab_index(artifacts, c.ARTIFACT_VOCAB)] * (artifacts >= 0)).sum(dim=-1) * own_heroes).sum(dim=-1),
			(2.0 * x["h_primary"][:, :HO, 2].clamp(min=0).float() * usable_mana * own_heroes).sum(dim=-1),  # game_values.capped_mana_value
			-t.hero_penalty * own_heroes.sum(dim=-1) ** 2,
			t.explored_tile * x["g_explored"].clamp(min=0).float(),
		],
		dim=-1,
	)
	# (B2: no town of ours, every part x the no-town factor, empire.py's rule; the parts' shares phi_features reads stay)
	parts = parts * torch.where(own_towns.sum(dim=-1) == 0, t.empire_no_town, torch.ones_like(t.empire_no_town)).unsqueeze(-1)
	return parts, parts.sum(dim=-1)


def empty_as_visited(x, on):
	"""config.empty_as_visited (on: a 0-dim tensor, the model's buffer): x with TILE_VISITED_BY_HERO set in w_flags where
	TILE_EMPTY_FOR_HERO is (a visit by this hero would give nothing, by what we know: B1b, AlphaMapAI::emptyVisit) and
	m_visitors | m_empty, so every reader of "visited by this hero" reads it; the raw bits stay. Idempotent; in the graph
	(a torch.where on the buffer: no host sync). Off, or a record before schema 20 (no such bits): x's values as they are."""
	if "m_empty" not in x or "w_flags" not in x or "m_visitors" not in x:
		return x
	use = on > 0
	flags, visitors, empty = x["w_flags"], x["m_visitors"], x["m_empty"]
	out = dict(x)
	# (arithmetic, not bitwise_and / bitwise_or: ONNX opset 17 has neither; a bit added only where it is not set yet)
	add = use & bit(flags, c.TILE_EMPTY_FOR_HERO) & ~bit(flags, c.TILE_VISITED_BY_HERO)
	out["w_flags"] = flags + add.to(flags.dtype) * c.TILE_VISITED_BY_HERO
	powers = 2 ** torch.arange(c.OWN_HEROES, device=visitors.device, dtype=visitors.dtype)
	heroes = lambda mask: torch.remainder(torch.div(mask.unsqueeze(-1), powers, rounding_mode="floor"), 2) == 1  # noqa: E731
	out["m_visitors"] = visitors + ((heroes(empty) & ~heroes(visitors)).to(visitors.dtype) * powers).sum(dim=-1) * use.to(visitors.dtype)
	return out


def phi_features(parts, total):
	"""Φ as the learned layers see it, every feature bounded: x / (x + c) at PHI_SCALES (0..1) and each part's share of
	the parts' absolute sum (-1..1). Φ comes from the inputs alone: no gradient flows through it, and no weight ever
	sees its size."""
	return torch.cat([scales(total, PHI_SCALES), parts / (parts.abs().sum(dim=-1, keepdim=True) + 1000)], dim=-1)


# ---- enemies: danger and fights ----

def enemies(x, hero_strength):
	"""The other players' heroes we see: positions [B, E, 3], log strength [B, E], present [B, E]."""
	return x["h_pos"][:, HO:], hero_strength[:, HO:], x["h_present"][:, HO:] & (x["h_owner"][:, HO:] != c.OWNER_SELF)


def reach(foes, x_pos, y_pos, z_pos):
	"""How near each enemy hero is to positions [N, ...] (x, y, level), foes (enemies()) per N: [N, ..., E] reach (1 at
	its tile, 1/2 at DANGER_RANGE tiles, ~0 beyond twice that or on another level) and its log strength [N, 1.., E]."""
	pos, strength, present = foes
	shape = (x_pos.shape[0],) + (1,) * (x_pos.dim() - 1) + (present.shape[1],)
	ex, ey, ez = (pos[..., i].reshape(shape) for i in range(3))
	distance = torch.maximum((x_pos.unsqueeze(-1) - ex).abs(), (y_pos.unsqueeze(-1) - ey).abs()).float()
	near = torch.sigmoid(4 * (1 - distance / DANGER_RANGE)) * (z_pos.unsqueeze(-1) == ez) * present.reshape(shape)
	return near, strength.reshape(shape)


def town_danger(x, hero_strength, town_strength):
	"""Our towns' danger [B, OWN_TOWNS]: the most an enemy hero we see threatens one (its reach x P(it beats the
	garrison and the heroes there))."""
	def defender(index):  # [B, TO]: the log strength of a hero there, very low if none
		found = torch.gather(hero_strength, 1, index.clamp(min=0))
		return torch.where(index >= 0, found, torch.full_like(found, -30.0))

	to = c.OWN_TOWNS
	defence = log_add(log_add(town_strength[:, :to], defender(x["t_visiting"][:, :to])), defender(x["t_garrison_hero"][:, :to]))
	pos = x["t_pos"][:, :to]
	near, theirs = reach(enemies(x, hero_strength), pos[..., 0], pos[..., 1], pos[..., 2])  # [B, TO, E]
	return (near * torch.sigmoid(2 * (theirs - defence.unsqueeze(-1)))).amax(dim=-1) * (x["t_present"][:, :to] & (x["t_owner"][:, :to] == c.OWNER_SELF))


def sheltered_danger(x, hero_strength, manned, decision, hero, foes):
	"""Our towns' danger to a hero of ours inside one [K, OWN_TOWNS] (K windows; decision [K] their decisions, hero [K]
	their heroes' slots 0..OWN_HEROES, foes enemies() of their decisions): town_danger's with this hero in the town, an
	enemy hero's reach to it x P(it beats the defence: the garrison and the fort, which fights while a hero defends
	(manned: the model's town strength with it), a hero of ours in its garrison and the visitor, this hero once); and
	[K, OWN_TOWNS] whether the hero is inside it or can get in (shelter_open)."""
	to = c.OWN_TOWNS
	strength = hero_strength.index_select(0, decision)  # [K, H]

	def defender(index):  # [K, TO]: the log strength of another hero of ours there, very low if none
		index = index.index_select(0, decision)
		found = torch.gather(strength, 1, index.clamp(min=0))
		return torch.where((index >= 0) & (index != hero[:, None]), found, torch.full_like(found, -30.0))

	ours = strength.gather(1, hero[:, None])  # [K, 1]
	defence = log_add(log_add(log_add(manned[:, :to].index_select(0, decision), defender(x["t_visiting"][:, :to])), defender(x["t_garrison_hero"][:, :to])), ours)
	pos = x["t_pos"][:, :to].index_select(0, decision)
	near, theirs = reach(foes, pos[..., 0], pos[..., 1], pos[..., 2])  # [K, TO, E]
	return (near * torch.sigmoid(2 * (theirs - defence.unsqueeze(-1)))).amax(dim=-1), shelter_open(x, decision, hero)


def shelter_open(x, decision, hero):
	"""[K, OWN_TOWNS] whether a hero of ours (hero [K] its slot, of decision [K]) is behind a town's walls there: its
	garrison hero, or its visitor while no garrison hero is there (VCMI fights the visitor outside the walls first when
	there is: CGTownInstance::isBattleOutsideTown); or can get in, the visiting place free and no garrison hero (with a
	visitor there a step onto the town is a meeting, and the hero stays outside, beside it). e5's games of 2026-11-10: a
	hero at danger 0.94 stepped onto a town twice, a hero of ours inside, ended beside it both times and was killed."""
	garrison = x["t_garrison_hero"][:, : c.OWN_TOWNS].index_select(0, decision)
	visitor = x["t_visiting"][:, : c.OWN_TOWNS].index_select(0, decision)
	me = hero[:, None]
	return (garrison == me) | ((garrison < 0) & ((visitor < 0) | (visitor == me)))


DAY_RETURN_MARGIN = 1.15  # (day_return: the way back priced as the way out plus the way from here to the town, 15% for terrain asymmetry)
DAY_RETURN_STEP = 150.0  # (day_return, e5 11:06: a step costs by one end's terrain, so the walk reversed can cost up to a tile's difference more, whatever its length: a flat step on every tile but the town's own)


def town_return(x, decision, hero, extra, left, turns, tile_x, tile_y, tile_z):
	"""(switch day_return, e5 for the user 2026-11-27 10:51: the rivals do not move during our turn, so a town is exposed only
	where the hero stands at END, and town_night priced every step out of a town as the day's end) [K, W, W, OWN_TOWNS] whether
	the hero (K windows: decision [K], hero [K] its slot, extra [K] the window's w_extra) could still be inside town T tonight
	after a MOVE onto the tile: the tile reached today (w_turns 0, w_move_left >= 0), the window its own (w_extra 0; a further
	window never), T's tile in that window reached today too, shelter_open for T, T ours, and w_move_left there >=
	DAY_RETURN_MARGIN x ((h_move - left there) + (h_move - left at T's tile)) + DAY_RETURN_STEP (on every tile but T's own).
	left, turns, tile_x/y/z: [K, W, W]."""
	to = c.OWN_TOWNS
	tpos = x["t_pos"][:, :to].index_select(0, decision)  # [K, TO, 3]
	at = (tile_x.unsqueeze(-1) == tpos[:, None, None, :, 0]) & (tile_y.unsqueeze(-1) == tpos[:, None, None, :, 1]) & (tile_z.unsqueeze(-1) == tpos[:, None, None, :, 2])  # [K, W, W, TO]
	today = (turns == 0) & (left >= 0)  # [K, W, W]
	lf = left.float()
	town_left = torch.where(at & today.unsqueeze(-1), lf.unsqueeze(-1), torch.full_like(at, -1.0, dtype=lf.dtype)).amax(dim=(1, 2))  # [K, TO] (-1: not reached today in this window)
	h_move = x["h_move"][:, :HO].index_select(0, decision).gather(1, hero[:, None]).float()  # [K, 1]
	back = DAY_RETURN_MARGIN * ((h_move[:, :, None] - lf).unsqueeze(-1) + (h_move - town_left)[:, None, None, :]) + DAY_RETURN_STEP * (~at).to(lf.dtype)  # [K, W, W, TO]
	town_ok = (town_left >= 0) & shelter_open(x, decision, hero) & own_towns(x).index_select(0, decision) & (extra == 0)[:, None]  # [K, TO]
	return today.unsqueeze(-1) & (lf.unsqueeze(-1) >= back) & town_ok[:, None, None, :]


def _feature_town_stronger_rival(x, hero_strength, decision, hero, foes):
	"""(switch return_unthreatened, e5 for the user 2026-11-29: "if we are actively hiding from a stronger enemy that's ok")
	[K, OWN_TOWNS]: a listed rival hero of town_night's own set (foes: enemies() per K) on town T's level within DANGER_RANGE
	of it (reach() >= 1/2, the charge's own reach) whose log strength (hero_strength [B, H]) is above hero `hero`'s [K] of
	decision [K]. day_return's way back is not offered for such a town: the hero hides as before."""
	tpos = x["t_pos"][:, :c.OWN_TOWNS].index_select(0, decision)  # [K, TO, 3]
	near, theirs = reach(foes, tpos[..., 0], tpos[..., 1], tpos[..., 2])  # [K, TO, E], [K, 1, E]
	mine = hero_strength.index_select(0, decision).gather(1, hero[:, None])  # [K, 1]
	return ((near >= 0.5) & (theirs > mine.unsqueeze(-1))).any(dim=-1)


def town_night(x, hero_strength, manned, unmanned, stakes, decision, hero, foes, pos, last=None, sortie=False, feasible=None):
	"""What a hero of ours ending its day at pos [K, N, 3] (K: its decision, decision [K], and slot, hero [K]; foes enemies()
	of the decisions) changes in our towns' expected loss tonight [K, N] (gold; above 0 it lowers it): over our towns,
	(P(taken) as they stand - P(taken) after) x town_stakes, P the reach of the enemy heroes we see x P(it beats the
	defence). The defence: the garrison and the fort (manned while a hero is in: unmanned, the town's own strength, else),
	our other heroes there, and this one where it ends inside (shelter_open: its garrison hero, or the visitor with none)
	or stays; leaving a town takes it out of its defence. e5's v2830 trace, 2026-11-11: under the hero's night term 11 of
	21 eliminations were the last town falling with a garrison of 0-200 gold while our main army stood alive a few tiles
	away, safe where it was: the hero's term prices its own night, not the town's. last [B] or None: the stake of our only
	town at least this (e5: an emptied last town's buildings are a few thousand while losing it ends the game: our Φ)."""
	to = c.OWN_TOWNS
	strength = hero_strength.index_select(0, decision)
	visiting, garrisoned = x["t_visiting"][:, :to].index_select(0, decision), x["t_garrison_hero"][:, :to].index_select(0, decision)
	me = hero[:, None]

	def other(index):  # [K, TO]: another hero of ours there, very low if none
		found = torch.gather(strength, 1, index.clamp(min=0))
		return torch.where((index >= 0) & (index != me), found, torch.full_like(found, -30.0))

	others = log_add(other(visiting), other(garrisoned))
	other_in = ((visiting >= 0) & (visiting != me)) | ((garrisoned >= 0) & (garrisoned != me))
	m, u = manned[:, :to].index_select(0, decision), unmanned[:, :to].index_select(0, decision)
	without = log_add(torch.where(other_in, m, u), others)
	with_me = log_add(log_add(m, others), strength.gather(1, me))
	tpos = x["t_pos"][:, :to].index_select(0, decision)
	near, theirs = reach(foes, tpos[..., 0], tpos[..., 1], tpos[..., 2])  # [K, TO, E]
	taken = lambda defence: (near * torch.sigmoid(2 * (theirs - defence.unsqueeze(-1)))).amax(dim=-1)  # noqa: E731
	p_with, p_without = taken(with_me), taken(without)
	inside = (visiting == me) | (garrisoned == me)
	p_now = torch.where(inside, p_with, p_without)
	after = (pos.unsqueeze(2) == tpos.unsqueeze(1)).all(dim=-1) & shelter_open(x, decision, hero).unsqueeze(1)  # [K, N, TO]
	if feasible is not None:  # (day_return: a tile it can walk back from tonight leaves the town as with it inside: town_return [K, N, TO])
		after = after | feasible
	p_after = torch.where(after, p_with.unsqueeze(1), p_without.unsqueeze(1))
	if sortie:  # (town_sortie, e5 for the user 2026-11-27 05:19: an entry onto a listed foe's tile attacks it, and a win removes it: P(taken) after it w x the max over the other foes + (1 - w) x as before, w = sigmoid(2 x (our log strength - its)); the town's term charged the attack as leaving the town)
		q = near * torch.sigmoid(2 * (theirs - without.unsqueeze(-1)))  # [K, TO, E]
		fpos, fstr, fpres = foes
		match = (pos.unsqueeze(2) == fpos.unsqueeze(1)).all(dim=-1) & fpres.unsqueeze(1)  # [K, N, E]
		# (lean, b1 2026-11-27: the others' max per foe group [K, TO, E], read at each tile's foe, in place of [K, TO, N, E])
		same = (fpos.unsqueeze(2) == fpos.unsqueeze(1)).all(dim=-1) & fpres.unsqueeze(1) & fpres.unsqueeze(2)  # [K, E, E']
		q_group = torch.where(same.unsqueeze(1), torch.zeros_like(q).unsqueeze(2), q.unsqueeze(2)).amax(dim=-1)  # [K, TO, E]
		first = match.float().argmax(dim=-1)  # [K, N]: a tile's (first) foe; its group is the tile's foes
		q_excl = torch.where(match.any(dim=-1).unsqueeze(1), q_group.gather(2, first.unsqueeze(1).expand(-1, q.shape[1], -1)), q.amax(dim=-1, keepdim=True))  # [K, TO, N]
		f_str = (match.float() * fstr.unsqueeze(1)).amax(dim=-1)  # [K, N]
		w = torch.sigmoid(2 * (strength.gather(1, me) - f_str)) * match.any(dim=-1)  # [K, N]
		p_out = w.unsqueeze(1) * q_excl + (1 - w.unsqueeze(1)) * p_without.unsqueeze(-1)  # [K, TO, N]
		p_after = torch.where(after, p_with.unsqueeze(1), p_out.permute(0, 2, 1))
	own = own_towns(x)
	stake = stakes[:, :to]
	if last is not None:
		stake = torch.where(own & (own.sum(dim=1, keepdim=True) == 1), torch.maximum(stake, last[:, None]), stake)
	stake = (stake * own).index_select(0, decision)
	return ((p_now.unsqueeze(1) - p_after) * stake.unsqueeze(1)).sum(dim=-1)


def night_danger(x, hero_strength, manned, pos):
	"""P(a hero of ours is lost tonight) [B, HO, N] if its day ends at pos [B, HO, N, 3] (x, y, level): the enemy heroes
	we see, each one's reach there x P(it beats the hero), at the most (MOVE's danger); in a town of ours an enemy must
	beat the town's defence with the hero inside (sheltered_danger)."""
	b = pos.shape[0]
	foes = enemies(x, hero_strength)
	near, theirs = reach(foes, pos[..., 0], pos[..., 1], pos[..., 2])  # [B, HO, N, E]
	open_ground = (near * torch.sigmoid(2 * (theirs - hero_strength[:, :HO, None, None]))).amax(dim=-1)
	decision = torch.arange(b, device=pos.device).repeat_interleave(HO)
	hero = torch.arange(HO, device=pos.device).repeat(b)
	sheltered, open_ = sheltered_danger(x, hero_strength, manned, decision, hero, tuple(t.index_select(0, decision) for t in foes))
	sheltered, open_ = sheltered.reshape(b, HO, -1), open_.reshape(b, HO, -1)  # [B, HO, TO]
	own = x["t_present"][:, : c.OWN_TOWNS] & (x["t_owner"][:, : c.OWN_TOWNS] == c.OWNER_SELF)
	inside = (pos.unsqueeze(3) == x["t_pos"][:, None, None, : c.OWN_TOWNS]).all(dim=-1) & (own[:, None, :] & open_)[:, :, None, :]  # [B, HO, N, TO]
	return torch.where(inside.any(dim=-1), (inside.float() * sheltered.unsqueeze(2)).amax(dim=-1), open_ground)


STOP_RADIX = 256  # (schema 18's travel_stop: (level x 256 + y) x 256 + x + 1)


def travel_stops(x):
	"""Where today's walk toward each TRAVEL area stops ([B, HO, AREAS, 3] x, y, level) and whether that is known ([B, HO,
	AREAS]: schema 18's travel_stop; none in a record from before, or where TRAVEL is not legal)."""
	code = x["travel_stop"][:, :HO].reshape(x["travel_stop"].shape[0], HO, -1).long() - 1
	known = code >= 0
	code = code.clamp(min=0)
	return torch.stack([code % STOP_RADIX, torch.div(code, STOP_RADIX, rounding_mode="floor") % STOP_RADIX, torch.div(code, STOP_RADIX * STOP_RADIX, rounding_mode="floor")], dim=-1), known


def left_danger(x, hero_strength, town_strength):
	"""Our towns' danger once their visiting hero has left [B, OWN_TOWNS] (bundle 60's town guard): town_danger's with the
	town's own strength and a garrison hero of ours alone defending it."""
	def defender(index):
		found = torch.gather(hero_strength, 1, index.clamp(min=0))
		return torch.where(index >= 0, found, torch.full_like(found, -30.0))

	to = c.OWN_TOWNS
	defence = log_add(town_strength[:, :to], defender(x["t_garrison_hero"][:, :to]))
	pos = x["t_pos"][:, :to]
	near, theirs = reach(enemies(x, hero_strength), pos[..., 0], pos[..., 1], pos[..., 2])  # [B, TO, E]
	return (near * torch.sigmoid(2 * (theirs - defence.unsqueeze(-1)))).amax(dim=-1) * (x["t_present"][:, :to] & (x["t_owner"][:, :to] == c.OWNER_SELF))


def emptied_danger(x, hero_strength):
	"""Our towns' danger once their upper army has gone into the visitor (MULTI's GATHER) and the visitor with it
	[B, OWN_TOWNS]: an empty town's (town_danger's with no defence: an empty town's fort does not fight, town_strength).
	The upper army is the garrison hero's when one is there (VCMI's getUpperArmy), which then keeps one creature (until
	2026-11-05 counted as staying to defend at full strength)."""
	to = c.OWN_TOWNS
	pos = x["t_pos"][:, :to]
	near, theirs = reach(enemies(x, hero_strength), pos[..., 0], pos[..., 1], pos[..., 2])  # [B, TO, E]
	return (near * torch.sigmoid(2 * theirs)).amax(dim=-1) * (x["t_present"][:, :to] & (x["t_owner"][:, :to] == c.OWNER_SELF))  # (an empty town's log1p(0))


def slot_heroes(x):
	"""[B, HO] each window slot's hero token (schema 17): its own, or in a slot no hero of ours holds the hero whose
	further window it carries (w_extra h + 1). A record from before reads w_extra 0: every slot its own."""
	own = torch.arange(HO, device=x["h_present"].device).expand(x["h_present"].shape[0], HO)
	if "w_extra" not in x:
		return own
	extra = x["w_extra"]
	return torch.where(extra > 0, (extra - 1).clamp(max=HO - 1), own)


def window_heroes(x, windows):
	"""The windows' heroes and middles (schema 17), windows [K] flat window slots (decision x OWN_HEROES + slot): ([K]
	each one's hero as a flat index (decision x OWN_HEROES + hero token), [K, 3] its middle tile (x, y, level)). A
	slot's window is its own hero's, around where it stands; a further window (w_extra) is another hero's of the same
	decision, around w_extra_pos: tiles that hero reaches today outside its own window (past a gate or a monolith,
	down a long road), each a MOVE's target with the features its own window's tiles have."""
	stand = x["h_pos"][:, :HO].reshape(-1, 3).index_select(0, windows)
	if "w_extra" not in x:
		return windows, stand
	extra = x["w_extra"].reshape(-1).index_select(0, windows)
	further = extra > 0
	first = torch.div(windows, HO, rounding_mode="floor") * HO
	heroes = torch.where(further, first + (extra - 1).clamp(max=HO - 1), windows)
	middle = torch.where(further.unsqueeze(-1), x["w_extra_pos"].reshape(-1, 3).index_select(0, windows), stand)
	return heroes, middle


def windows_present(x):
	"""[B, HO] the window slots that hold a window: our heroes' own and their further ones (w_extra)."""
	present = x["h_present"][:, :HO]
	return present | (x["w_extra"] > 0) if "w_extra" in x else present


def expected_loss(ratio, has_enemy):
	"""The share of the army a won fight costs: NK2's (their strength / ours)^2, at most all of it."""
	return has_enemy * torch.exp(-2 * torch.relu(ratio))


def win_chance(ratio, sharpness):
	"""P(we win) from the log-ratio of the strengths (ours / theirs): 1/2 when even."""
	return torch.sigmoid(sharpness * ratio)


# fight_measured (e5 for the user, 2026-11-27 06:28): against a HERO-LESS army (wandering monsters, a guard, a bank, a
# garrison) P(win) and a won fight's loss share as our own battles measured them (b1_work/armygap/calfight.py: the battles
# we started, matched to the MOVE's entry, in the prior's own ratio): win = sigmoid(a + b ratio), loss = min(1, c exp(-d ratio)).
# ALPHA_FIGHT_MEASURED "a,b,c,d" overrides (a replay's); an enemy hero and a town as before
# (calfight 2026-11-27 07:28, 682 battles of every arm's full records vs NK2: P(win) from the battles the old prior gave under
# 0.6 (n 40: a 1.311, b 3.274, a little under the pooled 1.547 / 4.211; e5's rule: the lower curve), the loss share pooled (655 won)
FIGHT_MEASURED = (1.311, 3.274, 0.308, 1.000)


def fight_measured_constants():
	value = os.environ.get("ALPHA_FIGHT_MEASURED")
	return tuple(float(v) for v in value.split(",")) if value else FIGHT_MEASURED


def win_chance_measured(ratio):
	a, b, _, _ = fight_measured_constants()
	return torch.sigmoid(a + b * ratio)


def expected_loss_measured(ratio, has_enemy):
	_, _, cc, d = fight_measured_constants()
	return has_enemy * torch.minimum(torch.clamp(cc * torch.exp(-d * ratio), max=1.0), torch.exp(-2 * torch.relu(ratio)))  # (never above the old formula: e5 07:38, an easy fight not priced worse than before)


# ---- travel_exact (spec TV, the user via e5 2026-11-28 night: a target's value for a hero is one op at every distance) ----


TV_OBJECTS = int(os.environ.get("ALPHA_TV_OBJECTS", "") or 1024)  # (travel_exact: the listed objects it prices, the first ones (the list is packed, nearest first: 122 at most on the 36 x 36 maps of 25,000 decisions; a cap of 1,024 costs +3% a forward on the CPU, 8,192 +28%); a fixed shape for Apple's GPU)


def tv_objects(x):
	"""(travel_exact) the inputs travel_exact reads with the object list cut to its first TV_OBJECTS rows."""
	return {k: (v[:, :TV_OBJECTS] if k.startswith("m_") else v) for k, v in x.items()}


def _feature_object_cells(x):
	"""(travel_exact) each listed object's entrance as a whole-map cell index [B, MO] into tile_*'s L x MAP_TILES^2 (a tile a
	cell on a map up to MAP_TILES a side, a block_side x block_side block on a bigger one), -1 for none."""
	side = block_side(x)[:, None]
	pos = x["m_pos"]
	row = torch.div(pos[..., 1].clamp(min=0), side, rounding_mode="floor").clamp(max=c.MAP_TILES - 1)
	column = torch.div(pos[..., 0].clamp(min=0), side, rounding_mode="floor").clamp(max=c.MAP_TILES - 1)
	cell = (pos[..., 2].clamp(min=0, max=L - 1) * c.MAP_TILES + row) * c.MAP_TILES + column
	return torch.where((x["m_object"] >= 0) & (pos[..., 2] >= 0) & (pos[..., 2] < L), cell, torch.full_like(cell, -1))


def _feature_zone_guard(x, t):
	"""(travel_exact) the wandering monster guarding each listed object's entrance [B, MO] as (power, hit points): where the
	object is OBJECT_GUARDED (its entrance in a monster's zone, VCMI's guardingCreaturePosition), the strongest monster of
	the whole-map grid (tile_creature at typical counts) in the 3 x 3 cells around it (a monster guards its 8 neighbours);
	0 elsewhere, and 0 where the flag is set with no monster seen there (the caller's unseen guard). Third: the strongest
	monster seen in the WINDOW x WINDOW cells around the entrance on its level (MOVE's unseen guard, window_worst, anchored
	at the object), 0 where none."""
	b = x["tile_creature"].shape[0]
	creature = x["tile_creature"]
	count = typical_counts(x["tile_count"], bit(x["tile_flags"], c.TILE_EXACT_COUNT), t) * (creature >= 0)
	index = vocab_index(creature, c.CREATURE_VOCAB)
	grids = torch.stack([count * t.fight_value[index], count * t.creature_health[index]], dim=2).reshape(b * L, 2, c.MAP_TILES, c.MAP_TILES)  # ([B, L, 2, T, T]: a level a row. Until 2026-11-29 the stack was on dim 1, [B, 2, L, T, T], and the reshape read the surface's hit points as the underground's power: an underground object's guard was never seen)
	pooled, where = F.max_pool2d(grids[:, :1], 3, stride=1, padding=1, return_indices=True)  # (where: the strongest one's cell)
	power = pooled.reshape(b, L * c.MAP_TILES * c.MAP_TILES)
	health = grids[:, 1].reshape(b * L, -1).gather(1, where.reshape(b * L, -1)).reshape(b, L * c.MAP_TILES * c.MAP_TILES)  # (the hit points of the strongest one)
	rows = F.max_pool2d(grids[:, :1], (c.WINDOW, 1), stride=1, padding=(c.WINDOW_RADIUS, 0))  # (a max over a square, rows then columns)
	around = F.max_pool2d(rows, (1, c.WINDOW), stride=1, padding=(0, c.WINDOW_RADIUS)).reshape(b, L * c.MAP_TILES * c.MAP_TILES)
	cell = _feature_object_cells(x)
	guarded = bit(x["m_flags"], c.OBJECT_GUARDED) & (cell >= 0)
	at = cell.clamp(min=0)
	return power.gather(1, at) * guarded, health.gather(1, at) * guarded, around.gather(1, at) * guarded


def _feature_armed_object(x, armed_power, armed_health):
	"""(travel_exact) each listed object's garrison or revealed guards (a_*, an armed object on its entrance) [B, MO] as
	(power, hit points), 0 none; armed_power, armed_health [B, ARMED_OBJECTS] (Features.armed_*)."""
	on = (x["m_pos"].unsqueeze(2) == x["a_pos"].unsqueeze(1)).all(dim=-1) & x["a_present"].unsqueeze(1) & (x["m_object"] >= 0).unsqueeze(2)  # [B, MO, A]
	return (on.float() * armed_power.unsqueeze(1)).amax(dim=-1), (on.float() * armed_health.unsqueeze(1)).amax(dim=-1)


def _feature_object_usable(x):
	"""(travel_exact) [B, HO, MO]: hero slot h may take listed object o, MOVE's gate from the list: an object's entrance,
	not a hero, a wandering monster or a town (towns: B2's take-a-town and far_travel), not ours, not visited by us, not
	visited by hero h (bit h of m_visitors) and not empty for it (bit h of m_empty, B1b's), for a hero in the slot."""
	obj = x["m_object"]
	base = (obj >= 0) & (obj != OBJ_HERO) & (obj != OBJ_MONSTER) & (obj != OBJ_TOWN) & (x["m_owner"] != c.OWNER_SELF) & ~bit(x["m_flags"], c.OBJECT_VISITED_BY_PLAYER)
	powers = 2 ** torch.arange(HO, device=obj.device, dtype=x["m_visitors"].dtype)
	of_hero = lambda mask: torch.remainder(torch.div(mask.unsqueeze(1), powers[None, :, None], rounding_mode="floor"), 2) == 1  # noqa: E731 ([B, HO, MO])
	return base.unsqueeze(1) & ~of_hero(x["m_visitors"]) & ~of_hero(x["m_empty"]) & x["h_present"][:, :HO].unsqueeze(-1)


def _feature_sum_by_area(x, values, areas):
	"""(travel_exact) values [B, HO, MO] summed into the listed objects' TRAVEL areas [B, HO, areas] (a hero a row: a 2-D
	index_add, town_take_chance's reason)."""
	b = values.shape[0]
	index = area_index(x, x["m_pos"])
	index = torch.where((index >= 0) & (x["m_object"] >= 0), index, torch.full_like(index, areas)).repeat_interleave(HO, dim=0)  # [B HO, MO]
	flat = (index + torch.arange(b * HO, device=index.device)[:, None] * (areas + 1)).reshape(-1)
	out = values.new_zeros(b * HO * (areas + 1)).index_add(0, flat, values.reshape(-1))
	return out.reshape(b * HO, areas + 1)[:, :areas].reshape(b, HO, areas)


def town_take_chance(x, hero_strength, town_strength, sharpness, areas):
	"""B2's take-a-town chance [B, HO, areas] (e5's (a), 2026-11-13): for each hero of ours and each TRAVEL area, its
	best P(win) (win_chance at MOVE's fight sharpness) over the towns not ours there, each at its strength as MOVE's fight
	reads it (the garrison and its fort, typical counts where unseen; a hero not ours standing in it, the stronger of the
	two); 0 where the area holds none, and for a slot with no hero."""
	b = hero_strength.shape[0]
	theirs = x["t_present"] & (x["t_owner"] != c.OWNER_SELF)  # [B, T]
	inside = (x["t_pos"].unsqueeze(2) == x["h_pos"].unsqueeze(1)).all(dim=-1) & (x["h_present"] & (x["h_owner"] != c.OWNER_SELF)).unsqueeze(1)  # [B, T, H]
	defence = torch.maximum(town_strength, (inside.float() * hero_strength.unsqueeze(1)).amax(dim=-1))
	pairs = x["h_present"][:, :HO].unsqueeze(-1) & theirs.unsqueeze(1)  # [B, HO, T]
	win = win_chance(hero_strength[:, :HO].unsqueeze(-1) - defence.unsqueeze(1), sharpness) * pairs
	index = area_index(x, x["t_pos"])
	index = torch.where(theirs & (index >= 0), index, torch.full_like(index, areas)).repeat_interleave(HO, dim=0)  # [B * HO, T]
	# (a hero a row, a 2-D scatter as travel_pulls': the TorchScript exporter's 3-D scatter_reduce crashed at random)
	best = win.new_zeros(b * HO, areas + 1).scatter_reduce(1, index, win.reshape(b * HO, -1), reduce="amax", include_self=True)
	return best[:, :areas].reshape(b, HO, areas)


def fight_return(win, loss, our_army, our_hero, gain):
	"""A fight's expected return in gold: P(win) x (what winning gains - the army it costs) - P(lose) x (the whole
	army and the hero's own worth: a lost battle takes both)."""
	return win * (gain - loss * our_army) - (1 - win) * (our_army + our_hero)


def worst_guard(values, monster, guarded):
	"""For each tile in a wandering monster's zone of control (guarded), the worst value among the monsters next to it
	(stepping there starts their fight); 0 elsewhere. values, monster, guarded [K, W, W]."""
	big = 1e9
	worst = -F.max_pool2d(-torch.where(monster, values, torch.full_like(values, big)).unsqueeze(1), 3, stride=1, padding=1).squeeze(1)
	return torch.where(guarded & (worst < big / 2), worst, torch.zeros_like(worst))


def next_to_monster(monster):
	"""[K, W, W]: a wandering monster we see on the tile or next to it (worst_guard finds a guard there)."""
	return F.max_pool2d(monster.float().unsqueeze(1), 3, stride=1, padding=1).squeeze(1) > 0


def window_worst(values, monster, default):
	"""[K, W, W]: the lowest of values [K, W, W] among the window's wandering monsters we see (each window's own), default
	in a window that shows none: a guard we cannot see, as the worst fight in view."""
	big = 1e9
	low = torch.where(monster, values, torch.full_like(values, big)).flatten(1).amin(dim=1)
	return torch.where(low < big / 2, low, torch.full_like(low, default))[:, None, None].expand_as(values)


# ---- exploration and the map's blocks ----

def unexplored_around(flags, radius=SIGHT_RADIUS):
	"""The share of the map's tiles within `radius` of each window tile that we have not revealed: what stepping
	there would show. flags [K, W, W] -> [K, W, W]."""
	unrevealed = (bit(flags, c.TILE_ON_MAP) & ~bit(flags, c.TILE_REVEALED)).float().unsqueeze(1)
	return F.avg_pool2d(unrevealed, 2 * radius + 1, stride=1, padding=radius, count_include_pad=False).squeeze(1)


def block_side(x):
	"""Tiles a side of the map encoder's blocks [B]: ceil(max(width, height) / MAP_GRID)."""
	size = x["g_map"].clamp(min=1)
	return torch.div(torch.maximum(size[:, 0], size[:, 1]) + G - 1, G, rounding_mode="floor").clamp(min=1)


def centres(x, per_side):
	"""The centres in tiles [B, L * per_side^2, 3] of the map cut into per_side x per_side blocks a level."""
	b = x["g_day"].shape[0]
	span = (block_side(x) * (G // per_side)).float()
	middle = torch.arange(per_side, device=span.device).float() + 0.5
	cy, cx = torch.meshgrid(middle, middle, indexing="ij")
	levels = torch.arange(L, device=span.device).float()
	return torch.stack(
		[
			cx.reshape(1, 1, -1).expand(b, L, -1) * span[:, None, None],
			cy.reshape(1, 1, -1).expand(b, L, -1) * span[:, None, None],
			levels.reshape(1, L, 1).expand(b, L, per_side * per_side),
		],
		dim=-1,
	).reshape(b, L * per_side * per_side, 3)


# Each Obj id's class (the last row: an id past the vocab), and which classes have an OUR_ form (the next class)
CLASS_OF = torch.tensor([int(c.object_class(i)) for i in range(c.OBJECT_VOCAB)] + [int(c.ObjectClass.OTHER)])
OWNED = torch.tensor([kind in c.OWNED_CLASSES for kind in c.ObjectClass])


def object_classes(x):
	"""Each listed object's ObjectClass [B, MO] (-1 none): its type's, the OUR_ form of an owned class when it is ours,
	VISITED once we visited it."""
	obj = x["m_object"]
	kind = moved(CLASS_OF, obj.device)[vocab_index(obj, c.OBJECT_VOCAB)]
	kind = torch.where(moved(OWNED, obj.device)[kind] & (x["m_owner"] == c.OWNER_SELF), kind + 1, kind)
	kind = torch.where(bit(x["m_flags"], c.OBJECT_VISITED_BY_PLAYER), torch.full_like(kind, int(c.ObjectClass.VISITED)), kind)
	return torch.where(obj >= 0, kind, torch.full_like(kind, -1))


def object_counts(x):
	"""Each map block's count of the objects we see, by class [B, L, G, G, N_OBJECT_CLASSES], from the list of all of
	them (the engine counted them until 2026-10-28; what matters is the model's to find)."""
	b = x["m_object"].shape[0]
	kind = object_classes(x)
	side = block_side(x)
	pos = x["m_pos"].clamp(min=0)
	row = torch.div(pos[..., 1], side[:, None], rounding_mode="floor").clamp(max=G - 1)
	column = torch.div(pos[..., 0], side[:, None], rounding_mode="floor").clamp(max=G - 1)
	batch = torch.arange(b, device=pos.device)[:, None]
	cells = b * L * G * G * c.N_OBJECT_CLASSES
	index = ((((batch * L + pos[..., 2].clamp(max=L - 1)) * G + row) * G + column) * c.N_OBJECT_CLASSES + kind.clamp(min=0))
	index = torch.where((kind >= 0) & (pos[..., 2] < L), index, torch.full_like(index, cells)).reshape(-1)
	counts = torch.zeros(cells + 1, device=pos.device).index_add(0, index, torch.ones(index.shape, device=pos.device))
	return counts[:cells].reshape(b, L, G, G, c.N_OBJECT_CLASSES)


def area_contents(x, counts):
	"""Each TRAVEL area's object counts by class [B, L * TG^2, N_OBJECT_CLASSES] (counts: object_counts) and the share
	of its tiles we have not revealed [B, L * TG^2]: the 2 x 2 map blocks it is made of."""
	b = x["g_day"].shape[0]
	merge = G // TG
	objects = counts.reshape(b * L, G, G, c.N_OBJECT_CLASSES).permute(0, 3, 1, 2)
	objects = F.avg_pool2d(objects, merge) * merge * merge
	tiles = x["g_tiles"].float().reshape(b * L, G, G, c.N_GRID_COUNTS).permute(0, 3, 1, 2)
	tiles = F.avg_pool2d(tiles, merge) * merge * merge
	on_map, revealed = tiles[:, c.GridCount.ON_MAP], tiles[:, c.GridCount.REVEALED]
	hidden = ((on_map - revealed) / on_map.clamp(min=1)).reshape(b, L * TG * TG)
	return objects.permute(0, 2, 3, 1).reshape(b, L * TG * TG, c.N_OBJECT_CLASSES), torch.maximum(hidden, unseen_exits(x))


OBJ_WHIRLPOOL = 111  # (Obj::WHIRLPOOL: a teleporter that takes part of the army it carries)


def unseen_exits(x):
	"""[B, L * TG^2], 0/1: the TRAVEL areas that hold a teleporter's entrance no exit of which we have seen
	(OBJECT_UNSEEN_EXIT, schema 17; not a whirlpool, which costs troops): stepping on it shows land we know nothing of,
	a whole sight of it, so the area counts as one we have not revealed (travel_prior's land to reveal, as the entrance's
	tile is MOVE's: model.tile_features). A record from before has no such flag: none."""
	b = x["g_day"].shape[0]
	flagged = bit(x["m_flags"], c.OBJECT_UNSEEN_EXIT) & (x["m_object"] != OBJ_WHIRLPOOL)
	index = area_index(x, x["m_pos"])
	areas = L * TG * TG
	index = torch.where(flagged & (index >= 0), index, torch.full_like(index, areas))
	return torch.zeros(b, areas + 1, device=index.device).scatter_reduce(1, index, flagged.float(), reduce="amax", include_self=True)[:, :areas]


def move_rate(value, h_move, h_move_max, move_left, turns):
	"""A tile's value as gold a day [K, W, W] (e5 for the user, 2026-11-15: the gain-per-movement view): value x (the
	hero's full day's movement / the movement the move costs). The cost today is the movement it spends (h_move -
	w_move_left), at least MIN_MOVE_COST points; a tile not reached today costs its days x a full day (w_turns x
	h_move_max); one never reached (w_turns < 0) 0. h_move, h_move_max: the window's hero's [K]."""
	full = h_move_max.float().clamp(min=1)[:, None, None]
	today = move_left >= 0
	cost = torch.where(today, (h_move.float()[:, None, None] - move_left.float()).clamp(min=MIN_MOVE_COST), turns.float().clamp(min=1) * full)
	return torch.where(today | (turns >= 0), value * full / cost, torch.zeros_like(value))


MIN_MOVE_COST = 100.0  # movement points: move_rate's least cost (a step onto a neighbouring tile costs ~100)


def rate_views(rate, legal, capital, decision, b):
	"""move_rate's four bounded views [K, W, W, 4]: tanh(value_logit(rate) / 4), as the tile's other values; the rate over
	the window's best legal tile's (0..1, its negatives at 0; 0 where no legal tile has a positive rate); and the IRR (e5
	for the user, 2026-11-15: the rate over the hero's capital, hero_capital, the share of its worth it earns a day
	there, negative for a fight it loses) as tanh(2 x irr), and over the best IRR of every legal tile of every window of
	the decision (all our heroes': is this the best use of any hero now; 0..1, its negatives at 0). capital: the window's
	hero's [K]; decision: each window's decision [K], of b."""
	k = rate.shape[0]
	positive = torch.where(legal, rate.clamp(min=0), torch.zeros_like(rate))
	best = positive.reshape(k, -1).amax(dim=1)[:, None, None]
	share = torch.where(best > 0, positive / best.clamp(min=1e-6), torch.zeros_like(rate))
	irr = rate / capital[:, None, None]
	gains = positive / capital[:, None, None]
	# (each decision's best over its windows: a 2-D scatter, as travel_pulls'; the exporter's 3-D one crashed at random)
	top = gains.new_zeros(1, b).scatter_reduce(1, decision[None], gains.reshape(k, -1).amax(dim=1)[None], reduce="amax", include_self=True)[0]
	top = top.index_select(0, decision)[:, None, None]
	ratio = torch.where(top > 0, gains / top.clamp(min=1e-9), torch.zeros_like(rate))
	return torch.stack([torch.tanh(value_logit(rate) / 4), share, torch.tanh(2 * irr), ratio], dim=-1)


def hero_capital(x, f, t):
	"""Each hero of ours' capital in Φ [B, HO] (rate_views' IRR): the army it leads as Φ counts it (led_values, its
	multiplier f.hero_multiplier) and its own worth (f.hero_worth), at least MIN_CAPITAL."""
	army_c, army_n = x["h_army_creature"][:, :HO], x["h_army_count"][:, :HO].float()
	rest = x["h_morale"][:, :HO].float() - make_up_morales(army_c, army_n, t)  # (its morale without its army's make-up's)
	return (led_values(army_c, army_n, f.hero_multiplier, rest, t) + f.hero_worth[:, :HO]).clamp(min=MIN_CAPITAL)


MIN_CAPITAL = 1000.0  # gold: hero_capital's floor (a hero with nothing: its IRR stays a number)


def movement_discount(days, exponent):
	"""NK2's discount of a target's value by the days to reach it (PriorityEvaluator::evaluateMovement): 1 / (0.75 +
	days^exponent), its exponent 1.3."""
	return 1.0 / (0.75 + days.clamp(min=0) ** exponent)


# ---- our previous decision ----

# What each action type's table's first axis is (our heroes and towns are 8 each: the shapes cannot tell), and the shapes
A = c.ActionType
FIRST_AXIS = {A.MOVE: "hero", A.CAST: "hero", A.BUY: "hero", A.DISMISS: "hero", A.TRAVEL: "hero", A.BUILD: "town", A.RECRUIT: "town", A.HIRE: "town", A.ARMY: "holder", A.UPGRADE: "holder"}
TABLES = {int(t): SPECS[out].shape for t, (out, _) in HEADS.items() if t in FIRST_AXIS}


def last_actors(x):
	"""What our previous turn decision today was about (g_last_*, the model's own choice, echoed by the engine): which
	of our heroes [B, HO] and towns [B, TO] (its table's first axis; ARMY's destination holder too), 0/1."""
	kind, index = x["g_last_type"], x["g_last_index"]
	heroes = torch.zeros(kind.shape[0], c.OWN_HEROES, device=kind.device)
	towns = torch.zeros(kind.shape[0], c.OWN_TOWNS, device=kind.device)
	for t, shape in TABLES.items():
		chosen = ((kind == t) & (index >= 0)).float().unsqueeze(-1)
		axes = [torch.div(index.clamp(min=0), math.prod(shape[1:]), rounding_mode="floor")]
		if t == int(A.ARMY):  # (holder, slot, holder, amount): where the troops went too
			axes.append(torch.remainder(torch.div(index.clamp(min=0), shape[3], rounding_mode="floor"), shape[2]))
		for axis in axes:
			one = F.one_hot(axis.clamp(max=shape[0] - 1), shape[0]).float() * chosen
			if FIRST_AXIS[A(t)] == "hero":
				heroes = heroes + one
			elif FIRST_AXIS[A(t)] == "town":
				towns = towns + one
			else:  # holders: our heroes, then our towns, then the other army
				heroes, towns = heroes + one[:, : c.OWN_HEROES], towns + one[:, c.OWN_HEROES : c.OWN_HEROES + c.OWN_TOWNS]
	return heroes.clamp(max=1), towns.clamp(max=1)


# ---- Nullkiller2's brain, as features ----
# (2026-10-28, the user: "consume all the NK2 brain as ops that create features that can be easily used in the graph and
# give sane gradients".) Each is Nullkiller2's own computation (VCMI's AI/Nullkiller2) from the inputs alone, scaled to
# a few units; the model reads them through weights that start at 0, and where Nullkiller2's habit is a plain rule, as a
# prior with a learnable bounded weight (CustomFeatures)

MAX_GOLD_PRESSURE = 0.3  # nk2ai-settings.json maxGoldPressure: over it Nullkiller2 is short of gold
CITADEL, CASTLE, TOWN_HALL, CITY_HALL, CAPITOL = 8, 9, 11, 12, 13  # building ids
MAGE_GUILD_LEVELS = 5  # building ids 0..4: the mage guild's levels 1..5
SPELLBOOK = 0  # artifact id
SKILLS = (  # VCMI's secondary skill ids, in order (vocab secondary_skills)
	"pathfinding", "archery", "logistics", "scouting", "diplomacy", "navigation", "leadership", "wisdom", "mysticism", "luck", "ballistics", "eagleEye",
	"necromancy", "estates", "fireMagic", "airMagic", "waterMagic", "earthMagic", "scholar", "tactics", "artillery", "learning", "offence", "armorer",
	"intelligence", "sorcery", "resistance", "firstAid",
)
# Nullkiller2's score of each skill for a main hero and for a scout (HeroManager's SecondarySkillScoreMap); the rest 0
MAIN_SKILLS = {
	"diplomacy": 2, "logistics": 2, "earthMagic": 2, "armorer": 2, "offence": 2, "airMagic": 1, "wisdom": 1, "leadership": 1, "intelligence": 1,
	"resistance": 1, "mysticism": -1, "sorcery": -1, "estates": -1, "firstAid": -1, "learning": -1, "scholar": -1, "eagleEye": -1, "navigation": -1,
}
SCOUT_SKILLS = {"logistics": 2, "estates": 2, "pathfinding": 1, "scholar": 1}
SCHOOLS = ("fireMagic", "airMagic", "waterMagic", "earthMagic")


def skill_table(scores):
	return torch.tensor([float(scores.get(name, 0)) for name in SKILLS])


MAIN_SKILL_SCORE, SCOUT_SKILL_SCORE = skill_table(MAIN_SKILLS), skill_table(SCOUT_SKILLS)
def own_towns(x):
	return x["t_present"][:, : c.OWN_TOWNS] & (x["t_owner"][:, : c.OWN_TOWNS] == c.OWNER_SELF)


# M (the user's main-hero design, 2026-11-16; e5's spec 18:52): a hero's own score in logits, without its army
MAIN_TIERS = {"Solmyr": 8.0, "Gunnar": 2.0, "Kyrre": 2.0, "Dessa": 2.0, "Crag Hack": 2.0, "Tazar": 2.0, "Mephala": 2.0, "Deemer": 2.0, "Isra": 2.0, "Vidomina": 2.0}
MAIN_LEVEL_GOLD = 4000.0  # (a level value of 4,000 gold: one logit)


def hero_tier_table():
	"""[HERO_TYPE_VOCAB + 1] each hero type's tier (MAIN_TIERS by the vocab's names; 0 the others and the extra row)."""
	from .vocab import raw

	table = torch.zeros(c.HERO_TYPE_VOCAB + 1)
	for hero in raw()["heroes"]:
		if hero["name"] in MAIN_TIERS and 0 <= hero["id"] < c.HERO_TYPE_VOCAB:
			table[hero["id"]] = MAIN_TIERS[hero["name"]]
	return table


def hero_faction_table():
	"""[HERO_TYPE_VOCAB + 1] each hero type's faction id (the vocab's), FACTION_VOCAB where unknown (the extra row)."""
	from .vocab import raw

	ids = {f["key"]: f["id"] for f in raw()["factions"]}
	table = torch.full((c.HERO_TYPE_VOCAB + 1,), c.FACTION_VOCAB, dtype=torch.long)
	for hero in raw()["heroes"]:
		faction = ids.get(hero.get("faction"), c.FACTION_VOCAB)
		if 0 <= hero["id"] < c.HERO_TYPE_VOCAB and 0 <= faction < c.FACTION_VOCAB:
			table[hero["id"]] = faction
	return table


def our_factions(x):
	"""[B, FACTION_VOCAB + 1] bool: the factions of our towns (the extra row False)."""
	faction = vocab_index(x["t_faction"][:, : c.OWN_TOWNS], c.FACTION_VOCAB)
	have = (faction.unsqueeze(-1) == torch.arange(c.FACTION_VOCAB + 1, device=faction.device)) & own_towns(x).unsqueeze(-1)
	return have.any(dim=1) & (torch.arange(c.FACTION_VOCAB + 1, device=faction.device) < c.FACTION_VOCAB)


def level_value(primary, skills, experience, t):
	"""A hero's level value (gold) [...]: Φ's skill_value without spells less a fresh hero's (e5's spec): the primary
	points it was hired with are its points less one a level past the first (each level brings one), and their part of
	skill_value is taken off; a fresh hero's secondary skill levels are skill_value's own fresh_skill_levels. 0 at least."""
	points = primary.clamp(min=0).sum(dim=-1).float()
	whole = fractional_level(experience.clamp(min=0).float(), t.level_experience).floor()
	fresh = (points - (whole - 1).clamp(min=0) - t.primary_base).clamp(min=0)
	return (skill_value(primary, skills, experience, None, t) - t.primary_point * fresh * (fresh + 1) / 2).clamp(min=0)


def main_scores(types, primary, skills, experience, factions, t):
	"""M's own score of heroes [B, N] in logits, without their armies (the user, 2026-11-16: "computed based on the hero
	value itself, without accounting for the army"): the type's tier (MAIN_TIERS: Solmyr 8, nine heroes 2, the rest 0)
	and its learned correction (t.hero_table_values), + the town bonus (t.town_bonus_value: 0..4, 2 at the start) where
	the hero's faction is one of our towns' (factions: our_factions), + its level value / MAIN_LEVEL_GOLD."""
	idx = vocab_index(types, c.HERO_TYPE_VOCAB)
	native = factions.gather(1, t.hero_faction[idx]).float()
	return t.hero_tier[idx] + t.hero_table_values()[idx] + t.town_bonus_value() * native + level_value(primary, skills, experience, t) / MAIN_LEVEL_GOLD


def main_hire_bonus(tavern, ours, present, tavern_level):
	"""M's HIRE prior bonus [B, N_TAVERN] (e5's spec: "will this hero become our new main"): relu(the tavern hero's
	score - our best hero's) + its level value / MAIN_LEVEL_GOLD (the user: a level 10 hero's logit "would explode even if
	we have a level 11 one"); our best is 0 with no hero of ours."""
	best = ours.masked_fill(~present, float("-inf")).amax(dim=1, keepdim=True)
	best = torch.where(present.any(dim=1, keepdim=True), best, torch.zeros_like(best))
	return F.relu(tavern - best) + tavern_level / MAIN_LEVEL_GOLD


def hero_roles(x, hero_strength):
	"""Nullkiller2's main heroes [B, HO] (HeroManager::update): ours by fighting strength, the first max(towns, 1) of
	them (a bigger map adds some after day 21), at most twice the towns; the rest are scouts."""
	ours = x["h_present"][:, :HO] & (x["h_owner"][:, :HO] == c.OWNER_SELF)
	towns = own_towns(x).sum(dim=1)
	bigger = (x["g_day"] > 21).long() * torch.div(x["g_map"][:, 0], 108, rounding_mode="floor")
	mains = torch.minimum((towns + bigger).clamp(min=1), 2 * towns)
	strength = torch.where(ours, hero_strength[:, :HO], torch.full_like(hero_strength[:, :HO], -1e9))
	index = torch.arange(HO, device=strength.device)
	stronger = (strength[:, None, :] > strength[:, :, None]) | ((strength[:, None, :] == strength[:, :, None]) & (index[None, None, :] < index[None, :, None]))
	rank = (stronger & ours[:, None, :]).sum(dim=-1)
	return ours & (rank < mains[:, None])


def skill_scores(x, main, t):
	"""Nullkiller2's score of each option of a level-up [B, O] (SecondarySkillEvaluator): its table's (a main hero's or a
	scout's), +1.5 for a new skill worth 2 (or 1, when the hero has at most one upgrade left), and for a main hero +1.5
	for Wisdom past level 10 without it, +1 for a first school of magic; 0 for options that are no skill."""
	b = x["g_day"].shape[0]
	rows = torch.arange(b, device=main.device)
	hero = x["d_hero"].clamp(0, HO - 1)
	known = x["h_skills"][rows, hero]  # [B, N_SECONDARY_SKILLS], 0..3
	is_main = (main[rows, hero] & (x["d_hero"] >= 0)).unsqueeze(-1)
	skill = x["o_type"].clamp(0, c.N_SECONDARY_SKILLS - 1)
	is_skill = (x["o_kind"] == c.OptionKind.SKILL) & (x["o_type"] >= 0)
	score = torch.where(is_main, moved(MAIN_SKILL_SCORE, main.device)[skill], moved(SCOUT_SKILL_SCORE, main.device)[skill])
	new = torch.gather(known, 1, skill) == 0
	upgrades_left = ((3 - known) * (known > 0)).sum(dim=-1, keepdim=True)
	score = score + 1.5 * (new & ((score >= 2) | ((score >= 1) & (upgrades_left <= 1)))).float()
	level = torch.floor(fractional_level(x["h_exp"][rows, hero].clamp(min=0).float(), t.level_experience)).unsqueeze(-1)
	wisdom = SKILLS.index("wisdom")
	score = score + 1.5 * (is_main & (skill == wisdom) & (level > 10) & (known[:, wisdom : wisdom + 1] == 0)).float()
	schools = constant([SKILLS.index(name) for name in SCHOOLS], main.device)
	no_magic = ~(known[:, schools] > 0).any(dim=-1, keepdim=True)
	score = score + (is_main & (skill[..., None] == schools).any(dim=-1) & no_magic).float()
	return score * is_skill


def gold_pressure(x, t):
	"""Nullkiller2's gold pressure [B] (BuildAnalyzer::calculateGoldPressure): what its plans cost, the army its towns
	offer and each town's next hall, over 1 + 2 x the gold it has + a week's gold income."""
	own = own_towns(x)
	creature = x["t_available_creature"][:, : c.OWN_TOWNS]
	army = ((x["t_available"][:, : c.OWN_TOWNS].clamp(min=0).float() * t.creature_cost[vocab_index(creature, c.CREATURE_VOCAB)] * (creature >= 0)).sum(dim=-1) * own).sum(dim=-1)
	built, cost = x["t_built"][:, : c.OWN_TOWNS], t.building_cost[vocab_index(x["t_faction"][:, : c.OWN_TOWNS], c.FACTION_VOCAB)]
	hall = torch.zeros_like(army.unsqueeze(-1).expand(-1, c.OWN_TOWNS))
	for building in (CAPITOL, CITY_HALL, TOWN_HALL):  # the first hall not built (the cheapest last: it overrides)
		hall = torch.where(built[..., building], hall, cost[..., building])
	development = (hall * own).sum(dim=-1)
	gold, income = x["g_resources"][:, 6].clamp(min=0).float(), x["g_income"][:, 6].clamp(min=0).float()
	return (army + development) / (1 + 2 * gold + 7 * income)


def recruit_pause(x, pressure, town_danger):
	"""Nullkiller2 buys no army while short of gold if a town of ours has no City Hall yet and nothing threatens it
	(BuyArmyBehavior) [B], 0..1."""
	waiting = own_towns(x) & ~x["t_built"][:, : c.OWN_TOWNS, CITY_HALL] & (town_danger < 0.5)
	return torch.sigmoid(10 * (pressure - MAX_GOLD_PRESSURE)) * waiting.any(dim=1).float()


def _feature_pause_past_city(x, t, town_danger, per_town=False):
	"""(U, switch pause_past_city; the user 2026-11-26 13:5x: "don't turn the rule off but making it slightly less strong")
	the spend pause past the City Hall [B], 0..1: a town of ours with its City Hall whose hall chain can still be finished
	(hall_next marks a building) and nothing threatening it (the danger gate as recruit_pause's: defence stays exempt),
	under gold pressure read against what it saves for (a town with its City Hall: the marked building's cost, the
	Castle's or the Capitol's; one without: its hall's, as gold_pressure), x pause_share (0..1 from PAUSE_SHARE_START,
	learnable). 0.0 off."""
	if not getattr(t, "pause_past_city_on", False):
		return 0.0
	TO = c.OWN_TOWNS
	own = own_towns(x)
	built, mark = x["t_built"][:, :TO], x["hall_next"][:, :TO].float()
	cost = t.building_cost[vocab_index(x["t_faction"][:, :TO], c.FACTION_VOCAB)]
	city = built[..., CITY_HALL].bool()
	past = own & city & (mark.sum(dim=-1) > 0) & (town_danger < 0.5)
	hall = torch.zeros_like(mark[..., 0])
	for building in (CAPITOL, CITY_HALL, TOWN_HALL):  # (gold_pressure's: the first hall not built)
		hall = torch.where(built[..., building], hall, cost[..., building])
	saving = torch.where(city, (mark * cost).sum(dim=-1), hall)
	creature = x["t_available_creature"][:, :TO]
	army = ((x["t_available"][:, :TO].clamp(min=0).float() * t.creature_cost[vocab_index(creature, c.CREATURE_VOCAB)] * (creature >= 0)).sum(dim=-1) * own).sum(dim=-1)
	gold, income = x["g_resources"][:, 6].clamp(min=0).float(), x["g_income"][:, 6].clamp(min=0).float()
	pressure = (army + (saving * own).sum(dim=-1)) / (1 + 2 * gold + 7 * income)
	if per_town:  # (pause_per_town: each town by its own gate [B, TO])
		return (t.pause_share_weight() * torch.sigmoid(10 * (pressure - MAX_GOLD_PRESSURE)))[:, None] * past.float()
	return t.pause_share_weight() * torch.sigmoid(10 * (pressure - MAX_GOLD_PRESSURE)) * past.any(dim=1).float()


def pause_towns(x, t, known):
	"""(switch pause_per_town, e5 for the user 2026-11-27 06:11: the gate was per town, the pause one scalar a decision, so a
	threatened town was paused by a safe one) the pause per town [B, TO]: (recruit_pause's, U's charge pause) each by its OWN
	gate (before the City Hall: own, no City Hall, its town_danger < 0.5; past it U's `past` per town), the gold pressure as
	today (one number). With one town of ours each equals today's scalar."""
	waiting = own_towns(x) & ~x["t_built"][:, : c.OWN_TOWNS, CITY_HALL] & (known.town_danger[:, : c.OWN_TOWNS] < 0.5)
	recruit = torch.sigmoid(10 * (known.gold_pressure - MAX_GOLD_PRESSURE))[:, None] * waiting.float()
	past = _feature_pause_past_city(x, t, known.town_danger, per_town=True)
	return recruit, (recruit if isinstance(past, float) else torch.maximum(recruit, past))


def pause_charge(x, t, known):
	"""The collector of the pause the charges read (RECRUIT's offer, BUILD's entries off the hall path): recruit_pause,
	and U's past the City Hall where it is larger; with its switch off recruit_pause itself (the same tensor). The
	network's inputs and HIRE's charges keep recruit_pause (the user 2026-11-23: no pause on hires)."""
	past = _feature_pause_past_city(x, t, known.town_danger)
	return known.recruit_pause if isinstance(past, float) else torch.maximum(known.recruit_pause, past)


def build_rewards(x, t):
	"""Nullkiller2's view of each building of our towns [B, TO, N_BUILDINGS, 4] (BuildThis), scaled: half a week of the
	daily income it adds (gold); 1.5 x a week's growth of its dwelling's creature in strength (an upgraded dwelling:
	what the upgrade adds; a citadel or castle: half the town's weekly army); its cost (gold); a mage guild's level."""
	faction = vocab_index(x["t_faction"][:, : c.OWN_TOWNS], c.FACTION_VOCAB)
	strength = lambda creature: t.fight_value[vocab_index(creature, c.CREATURE_VOCAB)] * (creature >= 0)  # noqa: E731
	creature, base = t.dwelling_creature[faction], t.dwelling_base[faction]
	growth = t.creature_growth[vocab_index(creature, c.CREATURE_VOCAB)]
	army = torch.where(base >= 0, growth * (strength(creature) - strength(base)), 1.5 * growth * strength(creature))
	town_army = (x["t_growth"][:, : c.OWN_TOWNS].clamp(min=0).float() * strength(x["t_available_creature"][:, : c.OWN_TOWNS])).sum(dim=-1)
	buildings = torch.arange(c.N_BUILDINGS, device=army.device)
	army = army + ((buildings == CITADEL) | (buildings == CASTLE)).float() * town_army.unsqueeze(-1) / 2
	mage = torch.where(buildings < MAGE_GUILD_LEVELS, (buildings + 1).float() / MAGE_GUILD_LEVELS, torch.zeros_like(buildings, dtype=army.dtype))
	return torch.stack(
		[torch.log1p(3.5 * t.building_income[faction].clamp(min=0) / 1000), torch.log1p(army.clamp(min=0) / 1000), torch.log1p(t.building_cost[faction] / 1000), mage.expand_as(army)], dim=-1
	)


def upgrade_gains(x, t):
	"""What upgrading each stack of ours adds [B, HD, A, 2] (Nullkiller2's makePossibleUpgrades upgrades every stack it
	can afford, to the upgrade worth the most), scaled: its count x the strength the upgrade adds; what it costs."""
	creature = torch.cat([x["h_army_creature"][:, :HO], x["t_garrison_creature"][:, : c.OWN_TOWNS], x["x_creature"].unsqueeze(1)], dim=1)
	count = torch.cat([x["h_army_count"][:, :HO], x["t_garrison_count"][:, : c.OWN_TOWNS], x["x_count"].unsqueeze(1)], dim=1).clamp(min=0).float()
	now = vocab_index(creature, c.CREATURE_VOCAB)
	up = t.creature_upgrade[now]
	better = (creature >= 0) & (up >= 0)
	after = vocab_index(up, c.CREATURE_VOCAB)
	gain = count * (t.fight_value[after] - t.fight_value[now]) * better
	cost = count * (t.creature_cost[after] - t.creature_cost[now]).clamp(min=0) * better
	return torch.stack([torch.log1p(gain.clamp(min=0) / 1000), torch.log1p(cost / 1000)], dim=-1)


def unit_rule_upgrades(x, t, f):
	"""The upgrade rule's part of each UPGRADE's Φ gain [B, HD, A] (gold; config.unit_own_form, 0 with it off: u at the own
	form): the stack's creatures x ALPHA x the cost difference to the upgrade, at its holder's lead factor (a hero's:
	lead_factor of its multiplier x its army's movement with that stack upgraded, and the make-up's morale and the boosts
	until the next battle a gold of worth adds; a garrison's and the exchange's other army's: unled_lead), the change of
	the replica's Φ the rule adds."""
	creature = torch.cat([x["h_army_creature"][:, :HO], x["t_garrison_creature"][:, : c.OWN_TOWNS], x["x_creature"].unsqueeze(1)], dim=1)
	count = torch.cat([x["h_army_count"][:, :HO], x["t_garrison_count"][:, : c.OWN_TOWNS], x["x_count"].unsqueeze(1)], dim=1).clamp(min=0).float()
	now = vocab_index(creature, c.CREATURE_VOCAB)
	up = t.creature_upgrade[now]
	better = ((creature >= 0) & (up >= 0)).float()
	diff = (t.creature_cost[vocab_index(up, c.CREATURE_VOCAB)] - t.creature_cost[now]).clamp(min=0)
	from .empire import LUCK_CHANCE, MORALE_CHANCE

	army_c, army_n = x["h_army_creature"][:, :HO], x["h_army_count"][:, :HO]
	slots = army_c.shape[-1]
	rest = x["h_morale"][:, :HO].float() - make_up_morales(army_c, army_n, t)  # (the hero's morale without its make-up's)
	luck, morale = x["h_luck"][:, :HO], x["h_morale"][:, :HO]
	gained_luck = battle_chance(LUCK_CHANCE, luck) - battle_chance(LUCK_CHANCE, luck - x["h_battle_luck"])
	gained_morale = battle_chance(MORALE_CHANCE, morale) - battle_chance(MORALE_CHANCE, morale - x["h_battle_morale"])
	per_gold = []  # each stack upgraded alone: Φ a gold of its worth adds (led at the army's movement after it, its make-up's
	for a in range(slots):  # morale after it, the boosts until the next battle), as led_values, make_up_values, boost_values
		upgraded = army_c.clone()
		upgraded[..., a] = torch.where(up[:, :HO, a] >= 0, up[:, :HO, a], army_c[..., a])
		ui = vocab_index(upgraded[..., a], c.CREATURE_VOCAB)
		make_up = battle_chance(MORALE_CHANCE, rest + make_up_morales(upgraded, army_n, t)) - battle_chance(MORALE_CHANCE, rest)
		boosts = t.boost * (gained_luck * t.creature_luck[ui] + gained_morale * t.creature_morale[ui])
		per_gold.append(lead_factor(f.hero_multiplier, t) * speed_factors(upgraded, army_n, t) + t.army_morale * make_up * t.creature_morale[ui] + boosts)
	hero_lead = torch.stack(per_gold, dim=-1)  # [B, HO, A]
	other = unled_lead(t).expand(creature.shape[0], creature.shape[1] - HO, creature.shape[2])
	lead = torch.cat([hero_lead, other], dim=1)  # [B, HD, A]
	return count * t.empire_alpha * diff * better * lead * t.empire_unit_own


def unit_rule_build(x, t):
	"""The upgrade rule's immediate part of a dwelling upgrade's BUILD [B, TO, N_BUILDINGS] (gold; 0 with it off): the
	creatures for hire at that level become their upgrade, each gaining ALPHA x the cost difference in Φ's for-hire part
	(the user: "we improve existing un-bought creatures"); the weekly part is the production view's."""
	avail = x["t_available"][:, : c.OWN_TOWNS].clamp(min=0).float()  # [B, TO, LV]
	creature = x["t_available_creature"][:, : c.OWN_TOWNS]
	now = vocab_index(creature, c.CREATURE_VOCAB)
	up = t.creature_upgrade[now]
	ok = ((creature >= 0) & (up >= 0)).float()
	gain = avail * t.empire_alpha * (t.creature_cost[vocab_index(up, c.CREATURE_VOCAB)] - t.creature_cost[now]).clamp(min=0) * ok * t.empire_unit_own
	b, towns = gain.shape[0], gain.shape[1]
	return torch.cat([gain.new_zeros(b, towns, UP_SLICE.start), gain[..., : UP_SLICE.stop - UP_SLICE.start], gain.new_zeros(b, towns, c.N_BUILDINGS - UP_SLICE.stop)], dim=-1)


def spellbook_wanted(x, main):
	"""[B, HO] Nullkiller2 buys a spellbook for a main hero who has none (in a town with a mage guild, gold permitting:
	the BUY mask's)."""
	return main & ~(x["h_artifacts"][:, :HO] == SPELLBOOK).any(dim=-1)


# ---- Nullkiller2's plans across days, as weak pulls ----
# (2026-10-28, the user: "weak features, also make it easy to ignore them".) Each is a value in gold; the model takes it
# as a feature through weights that start at 0, and as a prior of a bounded weight that starts at half a logit and can
# fall to 0 (CustomFeatures.pull_weights)

PULL_SCALE = 5000.0  # gold: a pull's prior is its weight x tanh(gold / PULL_SCALE)


def reinforcements(x, t, town_gold):
	"""What each town of ours can give a hero that comes [B, TO] (gold): its garrison, and as much of its army for hire
	as our gold buys (Nullkiller2's BuyArmy for a main hero: howManyReinforcementsCanGet)."""
	creature = x["t_available_creature"][:, : c.OWN_TOWNS]
	for_hire = (x["t_available"][:, : c.OWN_TOWNS].clamp(min=0).float() * t.creature_cost[vocab_index(creature, c.CREATURE_VOCAB)] * (creature >= 0)).sum(dim=-1)
	gold = x["g_resources"][:, 6].clamp(min=0).float()
	return (town_gold[:, : c.OWN_TOWNS] + torch.minimum(for_hire, gold.unsqueeze(-1))) * own_towns(x)


def town_stakes(x, t, town_gold):
	"""What each town of ours is worth to us [B, TO] (gold): its buildings at cost and its garrison (DefenceBehavior)."""
	faction = vocab_index(x["t_faction"][:, : c.OWN_TOWNS], c.FACTION_VOCAB)
	buildings = (x["t_built"][:, : c.OWN_TOWNS].float() * t.building_value[faction]).sum(dim=-1)
	return (buildings + town_gold[:, : c.OWN_TOWNS]) * own_towns(x)


def hire_want(x, pressure, town_danger, kinds):
	"""Nullkiller2 hires its tavern's best hero (RecruitHeroBehavior) when we have no hero, see over 5 treasures a hero of
	ours, have a threat near or gold to spare (its hero brings an army worth over half a hire, as most do), or gold piles
	up (10,000 with a Capitol, 30,000); its priority falls with our heroes, 3 / (heroes + 1). [B] 0..1 (kinds: the listed
	objects' classes, object_classes)."""
	heroes = (x["h_present"][:, :HO] & (x["h_owner"][:, :HO] == c.OWNER_SELF)).sum(dim=1).float()
	treasures = ((kinds == c.ObjectClass.PICKUP) | (kinds == c.ObjectClass.TREASURE)).sum(dim=1).float()
	spare = 1 - torch.sigmoid(10 * (pressure - MAX_GOLD_PRESSURE))
	gold = x["g_resources"][:, 6].clamp(min=0).float()
	capitol = (own_towns(x) & x["t_built"][:, : c.OWN_TOWNS, CAPITOL]).any(dim=1).float()
	want = torch.stack(
		[
			(heroes == 0).float(), torch.sigmoid(treasures - 5 * heroes), torch.maximum(town_danger.amax(dim=1), spare),
			torch.sigmoid((gold - 10000) / 1000) * spare * capitol, torch.sigmoid((gold - 30000) / 1000) * spare,
		],
		dim=-1,
	).amax(dim=-1)
	return want * (3 / (heroes + 1)).clamp(max=1)


def trade_needs(x, t):
	"""What trading could make buildable (Nullkiller2's ResourceTrader trades toward its planned building) [B, R, 2]: the
	gold value of each resource the buildings short of resources lack (build_short: the most any lacks), and of what we
	have of it beyond what they need; scaled."""
	short = x["build_short"][:, : c.OWN_TOWNS].float()  # [B, TO, NB]
	faction = vocab_index(x["t_faction"][:, : c.OWN_TOWNS], c.FACTION_VOCAB)
	cost = t.building_resources[faction] * short.unsqueeze(-1)  # [B, TO, NB, R]
	have = x["g_resources"].clamp(min=0).float()[:, None, None, :]
	lack = torch.relu(cost - have).amax(dim=(1, 2))  # [B, R]
	spare = torch.relu(have[:, 0, 0] - cost.amax(dim=(1, 2)))
	price = t.resource_price
	return torch.stack([torch.log1p(lack * price / 1000), torch.log1p(spare * price / 1000)], dim=-1)


def market_rates(x, t):
	"""VCMI's market at our marketplaces' rate (IMarket::getOffer: its efficiency min((markets + 1) / 20, 0.5) of the
	resource prices): (give, get) [B, R (sold), R (bought)], give units sold for get units bought, as the agent trades."""
	price = t.resource_price  # [R] (VCMI's resource prices)
	efficiency = ((x["g_markets"].float() + 1.0) / 20.0).clamp(max=0.5)  # [B]
	given = price[None, :, None]  # [1, R (sold), 1]
	wanted = price[None, None, :] / efficiency[:, None, None]  # [B, 1, R (bought)]
	dearer = given > wanted
	give = torch.where(dearer, torch.ones_like(given * wanted), torch.floor(wanted / given + 0.5))  # [B, R, R]
	get = torch.where(dearer, torch.ceil(given / wanted), torch.ones_like(given * wanted))
	return give, get


def marginal_worth(x, t):
	"""(charge_linear, the user via e5 2026-11-23 09:45) what one more or one fewer unit of each resource is worth to Φ
	now [B, R] (gold): its price x stock_marginal at our stock (1 up to the resource's threshold, falling toward
	phi_stock_floor beyond it): the empire's own value of a unit, so resources held far beyond need sell first."""
	held = x["g_resources"].clamp(min=0).float()
	return t.resource_price * stock_marginal(held, stock_thresholds(x, t), t.phi_stock_floor)


ARMY_GATE_DANGER = 0.1  # (H6's gate, replay only: a town whose garrison alone faces a danger above this needs troops back)


def force_charge(t, ratio):
	"""(charge_linear) a force buy's charge in logits from its ratio (Φ's trade loss / the purchase's price): linear,
	force_loss_scale x ratio; with force_loss_convex (e5's grid, 2026-11-23 10:4x) scale x ratio x (1 + ratio): small
	trades cheaper, large ones dearer."""
	if getattr(t, "force_loss_convex_on", False):
		return t.force_loss_scale() * ratio * (1.0 + ratio)
	return t.force_loss_scale() * ratio


def trade_loss(x, t, cost):
	"""(charge_linear) what Φ loses in the trades a purchase short of resources makes [...] (gold, never below 0), cost
	[B, ..., R] the purchase's resources: trade_breakdown's first part."""
	return trade_breakdown(x, t, cost)[0]


def trade_breakdown(x, t, cost):
	"""(charge_linear) the trades a purchase short of resources makes, cost [B, ..., R]: AlphaMapAI's
	tradesFor mirrored (each resource short in turn, bought from the spare resource that gives away the least worth a
	unit bought, marginal_worth x give / get, the spares depleted as it goes; continuous lots). Returns three [...] gold
	figures, never below 0: Φ's loss (the stock_value of the units sold lost, less the stock_value the units bought add,
	each at its price: empire.empire_value's resources part); the loss on the NON-discounted units (the user via e5,
	2026-11-23 10:3x: units sold out of a stock's excess over its threshold count nothing, in any amount; each unit sold
	from below the threshold counts its full price less its share of what its sales fetched, at the bought resources'
	prices); and the market's loss at plain prices (sold less bought)."""
	R = c.N_RESOURCES
	shape = cost.shape
	b = shape[0]
	flat = cost.reshape(b, -1, R).float()
	have = x["g_resources"].clamp(min=0).float()[:, None, :]  # [B, 1, R]
	need = (flat - have).clamp(min=0.0)
	spare = (have - flat).clamp(min=0.0)
	give, get = market_rates(x, t)  # [B, R sold, R bought]
	worth = marginal_worth(x, t)  # [B, R]
	price = t.resource_price
	sold = torch.zeros_like(flat)
	bought = torch.zeros_like(flat)
	fetched = torch.zeros_like(flat)  # (by the resource sold: the plain-price worth of what its sales bought)
	ids = torch.arange(R, device=flat.device)
	for buy in range(R):
		g, q = give[:, None, :, buy], get[:, None, :, buy]  # [B, 1, R sold]
		unit = worth[:, None, :] * g / q  # [B, 1, R]: worth given away a unit bought
		for _ in range(R - 1):
			left = need[..., buy]
			usable = (spare >= g) & (ids != buy) & (left > 0).unsqueeze(-1)
			score = torch.where(usable, unit.expand_as(spare), torch.full_like(spare, float("inf")))
			best = score.argmin(dim=-1, keepdim=True)
			ok = torch.isfinite(score.gather(-1, best)).squeeze(-1)
			rate = (g.expand_as(spare).gather(-1, best) / q.expand_as(spare).gather(-1, best)).squeeze(-1)  # units sold a unit bought
			take = torch.minimum(left, spare.gather(-1, best).squeeze(-1) / rate) * ok
			spare = spare.scatter_add(-1, best, -(take * rate).unsqueeze(-1))
			sold = sold.scatter_add(-1, best, (take * rate).unsqueeze(-1))
			fetched = fetched.scatter_add(-1, best, (take * price[buy]).unsqueeze(-1))
			need = need.clone()
			need[..., buy] = left - take
			bought[..., buy] = bought[..., buy] + take
	threshold = stock_thresholds(x, t)[:, None, :]
	held = have.expand_as(flat)
	out_ = ((stock_value(held, threshold, t.phi_stock_floor) - stock_value(held - sold, threshold, t.phi_stock_floor)) * price).sum(dim=-1)
	in_ = ((stock_value(held + bought, threshold, t.phi_stock_floor) - stock_value(held, threshold, t.phi_stock_floor)) * price).sum(dim=-1)
	phi = (out_ - in_).clamp(min=0.0)
	excess = (held - threshold).clamp(min=0.0)  # (the stock's discounted part: sold first, as the agent sells the least valued first)
	plain_units = (sold - excess).clamp(min=0.0)
	share = plain_units / sold.clamp(min=1e-9)
	plain = (plain_units * price - share * fetched).clamp(min=0.0).sum(dim=-1)
	market = ((sold * price).sum(dim=-1) - (bought * price).sum(dim=-1)).clamp(min=0.0)
	return phi.reshape(shape[:-1]), plain.reshape(shape[:-1]), market.reshape(shape[:-1])


def recruit_worth(x, t, cannot):
	"""(config.recruit_offer, e5 for the user 2026-11-23 04:1x) what each RECRUIT entry buys, at Φ's own creature values
	[B, TO, LV, N_RECRUIT_AMOUNTS] (gold of worth; the targets broadcast): its creatures x (cost + u), the worth Φ prices a
	creature at (model.multi_gain's RECRUIT_ALL, the same currency as BUILD's and HIRE's). The creatures an entry buys: its
	fraction of what can be recruited (available and affordable from all our resources), rounded up (RECRUIT_FRACTIONS'
	rule); one where not one is affordable alone (cannot: the agent trades for it, purchase_trades)."""
	creatures = x["t_available_creature"][:, : c.OWN_TOWNS]
	index = vocab_index(creatures, c.CREATURE_VOCAB)
	have = x["g_resources"].clamp(min=0).float()  # [B, R]
	cost = t.creature_resources[index]  # [B, TO, LV, R]
	afford = torch.where(cost > 0, torch.floor(have[:, None, None, :] / cost.clamp(min=1e-6)), torch.full_like(cost, 1e9)).amin(dim=-1)
	available = x["t_available"][:, : c.OWN_TOWNS].clamp(min=0).float() * (creatures >= 0)
	can = torch.minimum(available, afford)
	fractions = constant(c.RECRUIT_FRACTIONS, have.device, torch.float32)
	bought = torch.ceil(can.unsqueeze(-1) * fractions)  # [B, TO, LV, AM]
	bought = torch.where(cannot.unsqueeze(-1), torch.minimum(available, torch.ones_like(available)).unsqueeze(-1).expand_as(bought), bought)
	worth = (t.creature_cost[index] + t.creature_unit[index]) * (creatures >= 0)
	return bought * worth.unsqueeze(-1)


# The start policy's purchase terms (e5 for the user, 2026-11-23 18:1x-18:28, arms A and N): each a small _feature_ function
# with its switch inside, 0 when off; one collector a place (recruit_entry_terms, build_charges, hire_charges) and hall_mark, so
# the forward gains one call each


def _idle_town(t, leaderless, danger):
	"""Army put into the garrison of a safe town of ours with no hero of ours to lead it is idle: it waits for a hero that may
	never come (the user, 2026-11-23: "this should be around 0 ... Obviously that is true only for towns not under threat").
	The logits [B, TO]: idle_weight (features.recruit_idle, 0..12 from 6, learnable) x leaderless x (1 - the town's danger).
	The danger gate is the point: this morning's ungated version (army_return) emptied garrisons and cost survival."""
	return t.idle_weight() * leaderless * (1 - danger.clamp(0, 1).float())


def _feature_idle_recruit(x, t, danger):
	"""(A1, switch recruit_idle) a RECRUIT into the garrison of a town of ours with no hero of ours there to lead it (no
	visitor, no garrisoned hero): _idle_town on each such entry [B, TO, 1, 1, N_RECRUIT_TARGETS] (the garrison target only),
	0 off."""
	if not getattr(t, "recruit_idle_on", False):
		return 0.0
	to = c.OWN_TOWNS
	leaderless = ((x["t_visiting"][:, :to] < 0) & (x["t_garrison_hero"][:, :to] < 0)).float()
	garrison = (torch.arange(c.N_RECRUIT_TARGETS, device=leaderless.device) == 0).float()
	return _idle_town(t, leaderless, danger)[:, :, None, None, None] * garrison


def _feature_idle_army(x, t, danger):
	"""(GI, switch idle_moves, e5 for the user 2026-11-23 20:54) an ARMY move from a hero of ours into the garrison of a town
	of ours with no garrisoned hero: _idle_town on each such entry [B, HD, 1, HD, 1] (never into a garrison hero, a mine's or
	a garrison object's army: garrison_cost prices those), 0 off."""
	if not getattr(t, "idle_moves_on", False):
		return 0.0
	ho, to, hd = c.OWN_HEROES, c.OWN_TOWNS, c.N_HOLDERS
	idle = _idle_town(t, (x["t_garrison_hero"][:, :to] < 0).float(), danger[:, :to])  # [B, TO]
	out = torch.zeros(idle.shape[0], hd, 1, hd, 1, device=idle.device)
	out[:, :ho, 0, ho : ho + to, 0] = idle[:, None, :]
	return out


def _feature_idle_drop(x, t, danger):
	"""(GI, switch idle_moves) DROP_SLOW and DROP_FOREIGN whose stacks go into the garrison of the town the hero visits
	(h_drop_kept; a disband is not charged), the town with no garrisoned hero: _idle_town of that town on the hero's row
	[B, HO, N_MULTI], 0 off."""
	if not getattr(t, "idle_moves_on", False):
		return 0.0
	ho, to = c.OWN_HEROES, c.OWN_TOWNS
	idle = _idle_town(t, (x["t_garrison_hero"][:, :to] < 0).float(), danger[:, :to])  # [B, TO]
	visits = (x["t_visiting"][:, :to, None] == torch.arange(ho, device=idle.device)).float()  # [B, TO, HO]: town t visited by hero h
	by_hero = (visits * idle[:, :, None]).sum(dim=1)  # [B, HO]
	kept = x["h_drop_kept"][:, :ho].float()  # [B, HO, 2]: DROP_SLOW's, DROP_FOREIGN's into a garrison
	out = torch.zeros(idle.shape[0], ho, c.N_MULTI, device=idle.device)
	out[:, :, c.MultiKind.DROP_SLOW] = by_hero * kept[:, :, 0]
	out[:, :, c.MultiKind.DROP_FOREIGN] = by_hero * kept[:, :, 1]
	return out


def _feature_take_before_leaving(x, t, danger):
	"""(T, switch recruit_take, e5 for the user 2026-11-23 18:44) a RECRUIT into a hero of ours that is in the town, any hero
	(a scout can carry it to the main hero), x (1 - the town's danger): the creatures go with a hero before it walks off
	(it left without buying on 0.73 of the days it could, H5f's eval games). Under recruit_same the hero term of recruit_prior
	is normalised away at the best legal entry; here it is added after, so it reaches the type's offer. The logits onto
	each such entry [B, TO, 1, 1, N_RECRUIT_TARGETS] (take_weight, 0..8 from 4; the hero target only), 0 off."""
	if not getattr(t, "recruit_take_on", False):
		return 0.0
	hero = (torch.arange(c.N_RECRUIT_TARGETS, device=danger.device) == 1).float()
	return (t.take_weight() * (1 - danger.clamp(0, 1).float()))[:, :, None, None, None] * hero


def own_heroes(x):
	"""Our heroes present [B, OWN_HEROES]."""
	return x["h_present"][:, : c.OWN_HEROES].bool() & (x["h_owner"][:, : c.OWN_HEROES] == c.OWNER_SELF)


def _feature_take_stronger(x, t, stronger):
	"""(G1, switch take_stronger, e5 for the user 2026-11-23 19:03) at an exchange, TAKE_BEST, TAKE_BEST_FAST and GIVE_ALL
	into the stronger hero (stronger: model.stronger_receiver [B, 2]) gain gather_weight (0..8 from 4): Nullkiller2's
	exchange, the main hero takes the best army (pickBestCreatures); a start weight on the user's word (2026-11-23: "change
	starting weights so it would just do it"); Φ agrees weakly (the stronger hero's multiplier). The engine offers TAKE_BEST
	only when it changes something (armies::takeBest); GIVE_ALL also for artifacts alone, so it gains only where the giver
	hands over more than its one kept creature. The same term on the three keeps their order. [B, TO, N_MULTI] or 0 off."""
	if not getattr(t, "take_stronger_on", False):
		return 0.0
	pair = (x["x_heroes"] - 1).clamp(min=0)  # [B, 2]: row r's receiver; its giver the other
	creatures = x["h_army_count"][:, : c.OWN_HEROES].clamp(min=0).sum(dim=-1).float()  # [B, HO] (ours: exact counts)
	gives = (creatures.gather(1, pair.flip(1)) > 1).float()
	b = pair.shape[0]
	out = torch.zeros(b, c.OWN_TOWNS, c.N_MULTI, device=pair.device)
	weight = t.gather_weight() * stronger
	out[:, :2, c.MultiKind.GIVE_ALL] = weight * gives
	out[:, :2, c.MultiKind.TAKE_BEST] = weight
	if not getattr(t, "take_best_only_on", False):  # (take_best_only, e5 2026-11-27 03:42: the gain on TAKE_BEST and GIVE_ALL alone; T's 2,323 reversals were TAKE_BEST and TAKE_BEST_FAST into the same stronger row undoing each other, the FAST one handing the slowest back)
		out[:, :2, c.MultiKind.TAKE_BEST_FAST] = weight
	return out


def _feature_bring_army(t, mover_gold, other_gold, reach, flags, ferry, fits=None):
	"""(G2, switch bring_army, e5 for the user 2026-11-23 19:03) a MOVE of the weaker of two heroes of ours onto the stronger
	one's tile reached today (w_turns 0), the pair changed since its last exchange (schema 21's TILE_PAIR_UNCHANGED off):
	bring_weight (0..2 from 1) x value_logit(the mover's army in gold), in place of the ferry pull on that tile (ferry: its
	logits there). Hired heroes keep their own armies (~2/3 of the main's at day 7) and our meetings end empty 0.68 of the
	time; a scout carrying its army to the main hero is the user's own picture (2026-11-23 18:43). Logits onto each tile
	[K, W, W] or 0 off; no TRAVEL part, no pull on the stronger hero."""
	if not getattr(t, "bring_army_on", False):
		return 0.0
	on = (other_gold > mover_gold[:, None, None]) & (reach == 0) & ~bit(flags, c.TILE_PAIR_UNCHANGED)
	bring = t.bring_weight() * value_logit(mover_gold)[:, None, None]
	if getattr(t, "bring_fits_on", False) and fits is not None:  # (bring_fits, e5 2026-11-27 03:42: by the gold of the mover's army that FITS the hero on the tile (_fits_gold's rule), on only where some fits: a scout's leftovers that cannot move pulled it back at ~+3 after every change of the main's army, 11-24's churn)
		on = on & (fits > 0)
		bring = t.bring_weight() * value_logit(fits)
	return torch.where(on, bring - ferry, torch.zeros_like(ferry))


TAVERN_ID = 5  # building id (VCMI's tavern)


def _chain_rows(x):
	"""(NCT) our towns [B, TO]: its visiting hero ours (outside the garrison), its garrison hero ours, as booleans."""
	TO, HO = c.OWN_TOWNS, c.OWN_HEROES
	ours = x["h_present"][:, :HO] & (x["h_owner"][:, :HO] == c.OWNER_SELF)
	def held(token):
		return (token >= 0) & (token < HO) & ours.gather(1, token.clamp(0, HO - 1).long())
	return held(x["t_visiting"][:, :TO]), held(x["t_garrison_hero"][:, :TO])


def _hire_worth(x, t, known):
	"""(NCT) HIRE's offer as the type head would see it were the hire legal [B]: the best offered tavern entry's prior
	(value_logit of what the hire brings, less HIRE's charges, plus the main-hero bonus where M is on) + hire_weight x
	hire_want; 0 where the tavern offers none."""
	per = value_logit(known.hire_gain)  # [B, N_TAVERN]
	charges = hire_charges(x, t, known)
	if not isinstance(charges, float):
		per = per - charges[:, 0]
	if known.get("hire_main") is not None:
		per = per + known.hire_main
	offered = x["g_tavern"] >= 0
	best = torch.where(offered, per, torch.full_like(per, -1e4)).amax(dim=-1)
	return torch.where(offered.any(dim=-1), best + t.pull_weights()[3] * known.hire_want, torch.zeros_like(best))


def _feature_swap_opens_hire(x, t, known):
	"""(NCT, switch town_chain, e5 2026-11-24 02:04 from Nullkiller2's recorded day 1) GARRISON_SWAP on a town of ours whose
	visiting slot holds a hero of ours, the garrison-hero slot empty, a tavern built, a hero offered and its price at
	hand: the facts under which the swap makes HIRE legal ("no place" otherwise). The swap is worth the hire it opens:
	HIRE's own offer there (_hire_worth) x chain_hire_weight (0..2 from 1). [B, TO, N_MULTI] or 0 off."""
	visitor, garrison = _chain_rows(x)
	TO = c.OWN_TOWNS
	afford = (x["g_resources"][:, 6].float() >= HERO_GOLD_COST) & (x["g_tavern"] >= 0).any(dim=-1)
	on = own_towns(x) & visitor & ~garrison & (x["t_garrison_hero"][:, :TO] < 0) & x["t_built"][:, :TO, TAVERN_ID] & afford[:, None]
	out = torch.zeros(on.shape[0], TO, c.N_MULTI, device=on.device)
	out[..., c.MultiKind.GARRISON_SWAP] = torch.where(on, t.chain_hire_weight() * _hire_worth(x, t, known)[:, None], torch.zeros_like(out[..., 0]))
	return out


def _fits_gold(x, t, giver, taker, less_kept=False):
	"""(NCT) the gold (cost + u) of the giver hero's army that fits the taker's [B, TO] (giver, taker: hero tokens [B, TO]):
	the stacks of a creature the taker has, and the most valuable others up to the taker's free slots. less_kept
	(bring_fits, e5 2026-11-27 03:47): less the one creature a giver keeps when all of it would go (bulk_kept, as
	multi_gain), so a one-creature scout fits 0."""
	HO = c.OWN_HEROES
	def slots(name, token):
		return x[name][:, :HO].gather(1, token.clamp(0, HO - 1).long().unsqueeze(-1).expand(-1, -1, x[name].shape[-1]))
	g_cr, g_n, v_cr = slots("h_army_creature", giver), slots("h_army_count", giver), slots("h_army_creature", taker)
	present = g_cr >= 0
	index = vocab_index(g_cr, c.CREATURE_VOCAB)
	gold = g_n.clamp(min=0).float() * (t.creature_cost[index] + t.creature_unit[index]) * present
	same = present & ((g_cr.unsqueeze(-1) == v_cr.unsqueeze(-2)) & (v_cr >= 0).unsqueeze(-2)).any(dim=-1)
	free = (v_cr < 0).sum(dim=-1, keepdim=True)
	others = present & ~same
	rank = torch.argsort(torch.argsort(torch.where(others, -gold, torch.full_like(gold, 1e9)), dim=-1), dim=-1)
	moves = same | (others & (rank < free))
	fit = (gold * moves).sum(dim=-1)
	if less_kept:
		kept = bulk_kept(g_cr, g_n, moves, t)
		fit = fit - (kept * (t.creature_cost[index] + t.creature_unit[index]) * present).sum(dim=-1)
	return fit.clamp(min=0.0)


def _feature_pile_in_town(x, t):
	"""(NCT, switch town_chain) GATHER on a town of ours with a hero of ours in its garrison slot and one visiting: the
	garrison hero's army into the visitor, as Nullkiller2 piles its armies in town before it leaves; gather_weight (0..8
	from 4) x value_logit(the gold of that army that fits the visitor). It empties itself: nothing left, nothing gained."""
	visitor, garrison = _chain_rows(x)
	TO = c.OWN_TOWNS
	on = own_towns(x) & visitor & garrison
	fit = _fits_gold(x, t, x["t_garrison_hero"][:, :TO], x["t_visiting"][:, :TO])
	out = torch.zeros(on.shape[0], TO, c.N_MULTI, device=on.device)
	out[..., c.MultiKind.GATHER] = torch.where(on, t.gather_weight() * value_logit(fit), torch.zeros_like(fit))
	return out


def _feature_swap_out(x, t, danger):
	"""(NCT, switch town_chain) GARRISON_SWAP's pure OUT rows (the garrison hero ours with movement left, the visiting
	place empty: garrison_out_rows) gain chain_out_weight (0..4 from 2) x (1 - the town's danger): the hero leaves the slot
	the same day, as Nullkiller2's does. [B, TO, N_MULTI] or 0 off."""
	TO = c.OWN_TOWNS
	afford = (x["g_resources"][:, 6].float() >= HERO_GOLD_COST) & (x["g_tavern"] >= 0).any(dim=-1)
	hire_open = x["t_built"][:, :TO, TAVERN_ID] & afford[:, None]  # (e5 02:09: never while the hire the swap opened is still on offer)
	on = t.garrison_out_rows(x) & ~hire_open
	out = torch.zeros(on.shape[0], TO, c.N_MULTI, device=on.device)
	out[..., c.MultiKind.GARRISON_SWAP] = torch.where(on, t.chain_out_weight() * (1 - danger[:, :TO]), torch.zeros_like(danger[:, :TO]))
	return out


def town_chain_terms(x, t, danger, known):
	"""(NCT) Nullkiller2's day-1 order in town as "next step" marks on actions we have: the swap that opens a hire, the
	pile, the swap out. 0 off."""
	if not getattr(t, "town_chain_on", False) or known is None:
		return 0.0
	return _feature_swap_opens_hire(x, t, known) + _feature_pile_in_town(x, t) + _feature_swap_out(x, t, danger)


def multi_entry_terms(x, t, stronger, danger, known=None):
	"""The collector of MULTI's entry terms (logits onto each entry [B, TO, N_MULTI] or 0): G1's take into the stronger hero,
	less GI's idle drops (rows: our heroes, OWN_HEROES = OWN_TOWNS), plus NCT's town chain (known: the features, for the
	hire's worth)."""
	plan, toward_out = _feature_town_plan_multi(x, t, known) if known is not None and getattr(t, "town_plan_on", False) else (0.0, None)
	if toward_out is not None:  # (town_plan e: take_stronger's bonus is not paid toward the outside hero at a gate meeting)
		stronger = stronger * (1.0 - toward_out)
	return _feature_take_stronger(x, t, stronger) - _feature_idle_drop(x, t, danger) + town_chain_terms(x, t, danger, known) + (_feature_top_army_multi(x, t, known) if known is not None else 0.0) + plan


def army_entry_terms(x, t, known):
	"""The collector of ARMY's entry terms (logits onto each entry [B, HD, A, HD, AMOUNTS] or 0): less GI's idle moves,
	less main_keeps' cost on the top hero's army into a garrison."""
	return -_feature_idle_army(x, t, known.town_danger) - _feature_main_keeps_army(x, t, known) + _feature_top_army_army(x, t, known) + _feature_town_plan_army(x, t, known)


KEEP_WEIGHT = 1.0  # (main_keeps, e5 2026-11-27 03:53: 0..4 from 1; a fixed start in the arms, not learned there)


def _top_hero(x, known):
	"""(main_keeps) the hero of ours with the largest army at the decision (f.hero_gold), a tie to the lower token: [B, HO] 1/0."""
	HO = c.OWN_HEROES
	ours = x["h_present"][:, :HO] & (x["h_owner"][:, :HO] == c.OWNER_SELF)
	gold = torch.where(ours, known.hero_gold[:, :HO], torch.full_like(known.hero_gold[:, :HO], -1.0))
	top = torch.nn.functional.one_hot(gold.argmax(dim=1), HO).to(gold.dtype)
	return top * ours.any(dim=1, keepdim=True).to(gold.dtype)


def _slot_unit_gold(x, t):
	"""Each slot of our heroes' armies [B, HO, A]: one creature's gold (cost + u), and the stack's count."""
	HO = c.OWN_HEROES
	cr, n = x["h_army_creature"][:, :HO], x["h_army_count"][:, :HO].clamp(min=0).float()
	index = vocab_index(cr, c.CREATURE_VOCAB)
	return (t.creature_cost[index] + t.creature_unit[index]) * (cr >= 0), n * (cr >= 0)


def _feature_main_keeps_army(x, t, known):
	"""(switch main_keeps, e5 for the user 2026-11-27 03:53) ARMY's entries from the top hero (_top_hero) into a town's
	garrison (no garrison hero there) cost KEEP_WEIGHT x value_logit(the worth that leaves it: the stack, half of it rounded
	up, or one creature) x (1 - the town's danger): the base's top hero put 2.8k of its army a game into garrisons, which
	the value reads as a speed gain; that army is what meets Nullkiller2's main hero. Free under threat. [B, HD, A, HD,
	AMOUNTS] logits, or 0 off."""
	if not getattr(t, "main_keeps_on", False):
		return 0.0
	HO, TO, HD = c.OWN_HEROES, c.OWN_TOWNS, c.N_HOLDERS
	unit, n = _slot_unit_gold(x, t)  # [B, HO, A]
	amounts = torch.stack([n, torch.ceil(n / 2), (n > 0).float()], dim=-1)  # [B, HO, A, AMOUNTS] (ALL, HALF, ONE)
	worth = unit.unsqueeze(-1) * amounts
	keep = (1.0 - known.town_danger[:, :TO].clamp(0.0, 1.0)) * (own_towns(x) & (x["t_garrison_hero"][:, :TO] < 0)).float()  # [B, TO]
	cost = KEEP_WEIGHT * value_logit(worth) * _top_hero(x, known)[:, :, None, None]  # [B, HO, A, AMOUNTS]
	out = torch.zeros(x["g_day"].shape[0], HD, worth.shape[2], HD, worth.shape[3], device=worth.device, dtype=worth.dtype)
	out[:, :HO, :, HO : HO + TO, :] = cost[:, :, :, None, :] * keep[:, None, None, :, None]
	return out


def main_keeps_drop_cost(x, t, known):
	"""(switch main_keeps) DROP_SLOW's and DROP_FOREIGN's cost [B, HO, 2] for the top hero where the stacks go into the
	garrison of the town it visits (h_drop_kept): KEEP_WEIGHT x value_logit(their worth) x (1 - that town's danger); 0 off."""
	HO, TO = c.OWN_HEROES, c.OWN_TOWNS
	if not getattr(t, "main_keeps_on", False):
		return torch.zeros(x["g_day"].shape[0], HO, 2, device=x["g_day"].device)
	unit, n = _slot_unit_gold(x, t)
	worth = (x["h_drop"][:, :HO].bool().float() * (unit * n).unsqueeze(2)).sum(dim=-1)  # [B, HO, 2]
	town = x["h_town"][:, :HO]
	danger = known.town_danger[:, :TO].gather(1, town.clamp(0, TO - 1).long()) * (town >= 0)  # [B, HO]
	kept = x["h_drop_kept"][:, :HO].float()
	return KEEP_WEIGHT * value_logit(worth) * (1.0 - danger.clamp(0.0, 1.0)).unsqueeze(-1) * _top_hero(x, known).unsqueeze(-1) * kept


def move_entry_terms(t, mover_gold, other_gold, reach, flags, ferry, fits=None):
	"""The collector of MOVE's prior terms (logits onto each window tile [K, W, W] or 0): G2's bring the army (fits: the
	gold of the mover's army that fits the hero on each tile [K, W, W], bring_fits)."""
	return _feature_bring_army(t, mover_gold, other_gold, reach, flags, ferry, fits)


def _hall_need(x, t):
	"""(R, hall_delay) the pending hall's exact quantities [B] each: need, the gold still to pay for the hall path to the NEXT
	hall (Town Hall, else City Hall, never the Capitol; the hall's gold + its missing prerequisites' gold) in the town of ours
	where it is smallest; daily, the gold a day that hall adds over the one below (500 a Town Hall, 1,000 a City Hall); gold
	at hand; daily gold income (at least 1); pending, whether any town of ours has a hall to go."""
	to = c.OWN_TOWNS
	faction = vocab_index(x["t_faction"][:, :to], c.FACTION_VOCAB)
	built = x["t_built"][:, :to].bool()
	gold_cost = t.building_resources[faction][..., 6].float()  # [B, TO, NB]
	def path(hall):  # (lean: the hall's own row of the faction table, in place of the [B, TO, NB, NB] gather)
		return gold_cost[:, :, hall] + ((t.building_requires[:, hall, :][faction] & ~built).float() * gold_cost).sum(dim=-1)
	no_town_hall, no_city_hall = ~built[..., TOWN_HALL], ~built[..., CITY_HALL]
	goal = own_towns(x) & (no_town_hall | no_city_hall)
	need = torch.where(no_town_hall, path(TOWN_HALL), path(CITY_HALL))
	adds = torch.where(no_town_hall, torch.full_like(need, 500.0), torch.full_like(need, 1000.0))
	need = torch.where(goal, need, torch.full_like(need, float("inf")))
	if getattr(t, "capitol_need_on", False):  # (arm K, e5 for the user 2026-11-27 05:23: past the City Hall, with no Capitol of ours anywhere and hall_next marking a building, the need is the gold of the WHOLE remaining path to the Capitol (transitive), 2,000 a day; a town short of its City Hall keeps its need; the smallest wins)
		table = t.building_requires.float()  # (lean: the closure on the faction table [F, NB, NB] once, read at each town's faction)
		closure = table
		for _ in range(6):  # (the requirement chains are short: fort, citadel, castle, the halls)
			closure = ((closure + closure @ table) > 0).float()
		capitol_path = gold_cost[:, :, CAPITOL] + ((closure[:, CAPITOL, :][faction] > 0) & ~built).float().mul(gold_cost).sum(dim=-1)
		no_capitol = ~(own_towns(x) & built[..., CAPITOL]).any(dim=1, keepdim=True)
		marked = x["hall_next"][:, :to].bool().any(dim=-1) if "hall_next" in x else torch.zeros_like(built[..., CAPITOL])
		past = own_towns(x) & ~no_town_hall & ~no_city_hall & ~built[..., CAPITOL] & no_capitol & marked
		need = torch.where(past, capitol_path, need)
		adds = torch.where(past, torch.full_like(adds, 2000.0), adds)
		goal = goal | past
	smallest, which = need.min(dim=1)
	pending = goal.any(dim=1)
	need = torch.where(pending, smallest, torch.zeros_like(smallest))
	daily = torch.where(pending, adds.gather(1, which.unsqueeze(1)).squeeze(1), torch.zeros_like(smallest))
	return need, daily, x["g_resources"][:, 6].clamp(min=0).float(), x["g_income"][:, 6].float().clamp(min=1.0), pending


def hall_delay(x, t, price):
	"""(R, hall_delay, e5 for the user 2026-11-23 21:14: the alternative cost of a gold purchase while a hall is pending) for
	purchases of gold price p (any shape [B, ...]): dip, the part of p out of the hall's need, clamp(p - max(gold - need, 0),
	0, p); lost, the hall's income lost by the days it delays the hall, dip x daily / income; 0 with no hall pending. Linear,
	nothing saturating. Returns (lost, dip, need, gold, income) broadcast to price."""
	need, daily, gold, income, pending = _hall_need(x, t)
	shape = (-1,) + (1,) * (price.dim() - 1)
	need, daily, gold, income, pending = need.view(shape), daily.view(shape), gold.view(shape), income.view(shape), pending.view(shape)
	dip = torch.minimum((price - (gold - need).clamp(min=0)).clamp(min=0), price) * pending.float()
	return dip * daily / income, dip, need, gold, income


def hall_delay_views(x, t, price):
	"""(R) the network's bounded views of the hall delay [*price.shape, 3]: lost / p; the days of delay, dip / income over 7
	(capped at 1 in the view only); the share of the need already at hand, min(gold / need, 1) (0 with no hall pending)."""
	lost, dip, need, gold, income = hall_delay(x, t, price)
	pending = need > 0
	return torch.stack([torch.where(price > 0, lost / price.clamp(min=1.0), torch.zeros_like(lost)), (dip / income / 7).clamp(max=1.0), torch.where(pending, (gold / need.clamp(min=1.0)).clamp(max=1.0), torch.zeros_like(gold)).expand_as(lost)], dim=-1)


def entry_prices(x, t, cannot):
	"""(R) the gold price of each BUILD entry [B, TO, NB], RECRUIT entry [B, TO, LV, AM] (recruit_worth's count of creatures)
	and hire [B]."""
	to = c.OWN_TOWNS
	faction = vocab_index(x["t_faction"][:, :to], c.FACTION_VOCAB)
	build = t.building_resources[faction][..., 6].float()
	creatures = x["t_available_creature"][:, :to]
	index = vocab_index(creatures, c.CREATURE_VOCAB)
	have = x["g_resources"].clamp(min=0).float()
	cost = t.creature_resources[index]
	afford = torch.where(cost > 0, torch.floor(have[:, None, None, :] / cost.clamp(min=1e-6)), torch.full_like(cost, 1e9)).amin(dim=-1)
	available = x["t_available"][:, :to].clamp(min=0).float() * (creatures >= 0)
	bought = torch.ceil(torch.minimum(available, afford).unsqueeze(-1) * constant(c.RECRUIT_FRACTIONS, have.device, torch.float32))
	bought = torch.where(cannot.unsqueeze(-1), torch.minimum(available, torch.ones_like(available)).unsqueeze(-1).expand_as(bought), bought)
	recruit = bought * (cost[..., 6] * (creatures >= 0)).unsqueeze(-1)
	return build, recruit, torch.full_like(have[:, 0], 2500.0)


def _feature_hall_delay_hire(x, t, known=None):
	"""(R, switch hall_delay_charge, off) a hire's share of the pending hall's income it delays, in the start policy: delay_weight
	(0..12 from 6, learnable) x lost / its price (2,500); no hero count anywhere (the user, 2026-11-23 21:10: "making the
	alternative cost easily seeable ... is better" than punishing more heroes). The logits off a hire [B], 0 off."""
	if not getattr(t, "hall_delay_charge_on", False):  # (its own switch, off: R's replay, 21:19, showed a flat charge removing day-1 hires; the user does not want hires punished)
		return 0.0
	price = torch.full_like(x["g_resources"][:, 6].float(), 2500.0)
	lost = hall_delay(x, t, price)[0]
	# (arm PH, e5 for the user 2026-11-27 04:23/04:27, the user's 11-24 design as worded, "making the alternative cost easily
	# seeable": the cost in the hire's own gain, in gold, no weight of ours: each tavern hero's charge is value_logit(its
	# hire_gain) - value_logit(hire_gain - lost) [B, N_TAVERN] (delay_weight unused; its parameter stays, checkpoints carry
	# it); never on day 1 (the day-1 ruling: the second hero first, the hall chain after), never for a seat with no hero of
	# ours (it must be able to rehire))
	heroes = (x["h_present"][:, : c.OWN_HEROES] & (x["h_owner"][:, : c.OWN_HEROES] == c.OWNER_SELF)).any(dim=1)
	gate = (lost * (x["g_day"] > 1).float() * heroes.float())[:, None]  # [B, 1]
	if getattr(t, "hire_danger_free_on", False):  # (hire_danger_free, e5 for the user 2026-11-27 06:11: no charge while ANY town of ours is at town_danger >= 0.5; defence stays a needed expense, the hire's own gain decides)
		threat = (own_towns(x) & (known.town_danger[:, : c.OWN_TOWNS] >= 0.5)).any(dim=1)
		gate = gate * (~threat).float()[:, None]
	gain = known.hire_gain  # [B, N_TAVERN]
	return value_logit(gain) - value_logit(gain - gate)


def _feature_spend_pause(t, pause):
	"""(N, switch spend_pause) Nullkiller2's rule that the gold goes to the hall first: BuyArmyBehavior buys no army while
	short of gold before a City Hall (recruit_pause: gold pressure, a town of ours without one, no threat), BuildingBehavior
	under gold pressure builds income buildings only, RecruitHero spends free gold only. Soft on purpose (the user,
	2026-11-23 18:25: "stronger soft penalty but still overrideable if a reward is available"): the logits off a gold
	purchase off the hall path (BUILD's entries off it; not HIRE: hire_charges), pause_weight (0..12 from 6 under the switch, learnable) x recruit_pause [B]; 0 off. RECRUIT's
	own pause stays where it was (its offer, model_v2), at this weight under the switch."""
	if not getattr(t, "spend_pause_on", False):
		return 0.0
	return t.nk2_weights()[3] * pause


def hall_mark(x, t):
	"""Each town's hall chain target (x["hall_next"], AlphaMapAI::hallNext) [B, TO, NB] as a float mark; under hall_city_only
	(H1, the user 2026-11-23: "not sure about the capitol one") through the City Hall only: a town with one marks nothing."""
	mark = x["hall_next"][:, : c.OWN_TOWNS].float()
	if getattr(t, "hall_city_only_on", False):
		mark = mark * (~x["t_built"][:, : c.OWN_TOWNS, CITY_HALL].bool()).float().unsqueeze(-1)
	return mark


def recruit_entry_terms(x, t, known):
	"""The collector of RECRUIT's entry terms (logits onto each entry [B, TO, LV, AM, TARGETS] or 0): T's take before
	leaving, less A1's idle charge."""
	return _feature_take_before_leaving(x, t, known.town_danger) - _feature_idle_recruit(x, t, known.town_danger) + _feature_top_army_recruit(x, t, known)


def build_charges(x, t, known):
	"""The collector of BUILD's entry terms (logits off each entry [B, TO, NB] or 0): the spend pause on entries off the
	hall path (hall_mark)."""
	if getattr(t, "pause_per_town_on", False):  # (pause_per_town: each town its own pause on its off-path entries)
		pause = _feature_spend_pause(t, pause_towns(x, t, known)[1])
		if isinstance(pause, float):
			return pause
		return pause[:, :, None] * (1 - hall_mark(x, t))
	pause = _feature_spend_pause(t, getattr(known, "recruit_pause_charge", known.recruit_pause))
	if isinstance(pause, float):
		return pause
	return pause[:, None, None] * (1 - hall_mark(x, t))


def _feature_pause_hire(x, t, pause):
	"""(N2, switch pause_hires, e5 for the user 2026-11-23 19:03) the spend pause on a hire once we have two heroes or more:
	Nullkiller2's RecruitHero spends free gold only (the hall's cost is locked), seen as no growth in its heroes between day 4
	and its City Hall (2.16, 2.12, 1.99 a seat at days 4, 7, 14); a first scout is never paused. The logits off a hire [B]
	(_feature_spend_pause's, under spend_pause), 0 off."""
	if not getattr(t, "pause_hires_on", False):
		return 0.0
	paused = _feature_spend_pause(t, pause)
	if isinstance(paused, float):
		return 0.0
	heroes = (x["h_present"][:, : c.OWN_HEROES] & (x["h_owner"][:, : c.OWN_HEROES] == c.OWNER_SELF)).sum(dim=1)
	return paused * (heroes >= 2).float()


def hire_charges(x, t, known):
	"""The collector of HIRE's entry terms (logits off each entry [B, 1, 1] or 0): N2's pause on a hire past the first scout.
	The plain spend pause stays off HIRE (e5 for the user, 2026-11-23 18:44): hires before a second hero equal Nullkiller2's,
	and pausing every hire cut them from 0.14 to 0.04 a player-day."""
	paused = _feature_pause_hire(x, t, known.recruit_pause)
	paused = paused if isinstance(paused, float) else paused[:, None, None]
	delay = _feature_hall_delay_hire(x, t, known)  # (PH: [B, N_TAVERN], per tavern hero, broadcast over the towns)
	delay = delay if isinstance(delay, float) else delay[:, None, :]
	return paused + delay - _feature_opening_order(x, t)


def first_day_free(x, t):
	"""(switch first_day_free, e5 for the user 2026-11-27 03:47; the user of the spending pause on day 1: "this is not good")
	RECRUIT's pause x (g_day > 1) [B]: 1 off. Only RECRUIT's offer; BUILD's off-path charge stays."""
	if not getattr(t, "first_day_free_on", False):
		return 1.0
	return (x["g_day"] > 1).float()


def _feature_opening_order(x, t):
	"""(switch opening_order, arm NCO; e5 for the user 2026-11-24 09:51, the user's allowance "manually change the weights
	... such that we will do it at the start in most cases but be able to learn to do other stuff") HIRE's entries on a town
	of ours where our hero visits and the garrison-hero slot is free (the client's opening there: ALPHA_MAP_OPENING) gain
	opening_weight (0..8) x hire_want's hero-count view sigmoid(treasures seen - 5 x our heroes): ORDER, not more hires,
	near 1 with one hero on day 1 (median 0.88), 0 at three heroes (day 14). [B, TO, 1] logits, or 0 off."""
	if not getattr(t, "opening_order_on", False):
		return 0.0
	TO, HO = c.OWN_TOWNS, c.OWN_HEROES
	ours = x["h_present"][:, :HO] & (x["h_owner"][:, :HO] == c.OWNER_SELF)
	visitor = x["t_visiting"][:, :TO]
	visited = (visitor >= 0) & (visitor < HO) & ours.gather(1, visitor.clamp(0, HO - 1).long())
	rows = own_towns(x) & visited & (x["t_garrison_hero"][:, :TO] < 0)
	kinds = object_classes(x)
	treasures = ((kinds == c.ObjectClass.PICKUP) | (kinds == c.ObjectClass.TREASURE)).sum(dim=1).float()
	view = torch.sigmoid(treasures - 5 * ours.sum(dim=1).float())
	return (t.opening_weight() * view[:, None] * rows.float())[..., None]


def days_to_afford(x, t):
	"""(batch 2's save, e5 for the user 2026-11-23) each building's days until our income pays what we lack of it
	[B, TO, N_BUILDINGS]: the shortfall at resource prices over our daily income at resource prices (g_income), at most 28."""
	faction = vocab_index(x["t_faction"][:, : c.OWN_TOWNS], c.FACTION_VOCAB)
	cost = t.building_resources[faction]  # [B, TO, NB, R]
	have = x["g_resources"].clamp(min=0).float()
	price = t.resource_price
	short = (cost - have[:, None, None, :]).clamp(min=0.0)
	income = (x["g_income"].clamp(min=0).float() * price).sum(dim=-1).clamp(min=1.0)
	return ((short * price).sum(dim=-1) / income[:, None, None]).clamp(max=28.0)


def purchase_trades(x, t):
	"""What a purchase short of resources costs Φ in the trades the agent makes for it (AlphaMapAI::payByTrades, since
	2026-11-04: building or recruiting trades for itself, the user's): (each building's [B, TO, N_BUILDINGS] where
	build_short, one creature's of each RECRUIT level [B, TO, N_LEVELS] where we cannot afford one, as the gold of worth
	lost: the resources sold at their prices less those bought, as Φ counts them; whether we cannot afford that one
	creature [B, TO, N_LEVELS]). Each resource short bought from the spare one that loses the least a unit (market_rates;
	the spare's depletion left out: the agent's plan is exact)."""
	price = t.resource_price
	give, get = market_rates(x, t)
	have = x["g_resources"].clamp(min=0).float()  # [B, R]
	unit = price[None, :, None] * give / get  # [B, R (sold), R (bought)]: what a unit bought gives away

	def lost(cost):  # cost [B, TO, K, R] -> [B, TO, K]
		mine = have[:, None, None, :]
		short, spare = (cost - mine).clamp(min=0.0), (mine - cost).clamp(min=0.0)
		usable = spare.unsqueeze(-1) >= give[:, None, None]  # [B, TO, K, R (sold), R (bought)]
		best = torch.where(usable, unit[:, None, None], torch.full_like(usable, float("inf"), dtype=unit.dtype)).amin(dim=-2)
		gold = torch.where(torch.isfinite(best) & (short > 0), short * (best - price), torch.zeros_like(short))
		return gold.sum(dim=-1).clamp(min=0.0)

	faction = vocab_index(x["t_faction"][:, : c.OWN_TOWNS], c.FACTION_VOCAB)
	creature = t.creature_resources[vocab_index(x["t_available_creature"][:, : c.OWN_TOWNS], c.CREATURE_VOCAB)]  # [B, TO, LV, R]
	needs = creature > 0
	cannot = (needs & (have[:, None, None, :] < creature)).any(dim=-1)  # (not one creature affordable alone)
	return lost(t.building_resources[faction]) * x["build_short"][:, : c.OWN_TOWNS], lost(creature) * cannot, cannot


def trade_options(x, t):
	"""Each TRADE entry's (sell, buy, TRADE_FRACTIONS) [B, R, R, F, 2] (the user, 2026-11-04: every trade is dumb unless
	it buys what could not be bought without it): what it costs Φ (the gold of worth lost: the resources sold at their
	prices less those bought; joint7's trades cost a median 900) and whether it unlocks a purchase: a building (one of
	our towns' buildings short of resources, build_short) or a creature for hire in our towns we cannot afford one of,
	either short of the one resource bought alone and affordable after it (Nullkiller2 mostly sells rare resources for
	gold: 6% of its advised trades unlocked a building, joint7 2026-11-04). The amounts as the agent's Encoder makes the
	entries: VCMI's market (IMarket::getOffer) at our marketplaces' rate, each fraction of the trades our stock of the
	resource sold allows, rounded up, at least one."""
	price = t.resource_price  # [R] (VCMI's resource prices)
	give, get = market_rates(x, t)
	have = x["g_resources"].clamp(min=0).float()  # [B, R]
	units = torch.floor(have[:, :, None] / give.clamp(min=1.0))
	trades = torch.ceil(units.unsqueeze(-1) * constant(c.TRADE_FRACTIONS, price.device, torch.float32)).clamp(min=1.0)  # [B, R, R, F]
	sold, bought = trades * give.unsqueeze(-1), trades * get.unsqueeze(-1)
	cost = sold * price[None, :, None, None] - bought * price[None, None, :, None]
	building = t.building_resources[vocab_index(x["t_faction"][:, : c.OWN_TOWNS], c.FACTION_VOCAB)]  # [B, TO, NB, R]
	creature = x["t_available_creature"][:, : c.OWN_TOWNS]
	recruit = t.creature_resources[vocab_index(creature, c.CREATURE_VOCAB)]  # [B, TO, LV, R]
	need = torch.cat([building, recruit], dim=2).permute(0, 3, 1, 2)  # [B, R, TO, NB + LV]
	wanted = torch.cat([x["build_short"][:, : c.OWN_TOWNS], (creature >= 0) & (x["t_available"][:, : c.OWN_TOWNS] > 0)], dim=2)
	short = (need > have[:, :, None, None]) & wanted[:, None]  # [B, R, TO, NB + LV]
	alone = short & (short.sum(dim=1, keepdim=True) == 1)  # short of this resource only
	covers = have[:, None, :, None, None, None] + bought[..., None, None] >= need[:, None, :, None]  # [B, R, R, F, TO, NB]
	keeps = have[:, :, None, None, None, None] - sold[..., None, None] >= need[:, :, None, None]
	unlocks = (alone[:, None, :, None] & covers & keeps).flatten(4).any(dim=-1)  # [B, R, R, F]
	# or a hero for hire in a tavern of ours we cannot pay for now and can after it (2026-11-05: a trade that buys or hires)
	gold = c.N_RESOURCES - 1
	tavern = (x["g_tavern"] >= 0).any(dim=1)  # [B]
	gold_after = have[:, gold, None, None, None] + bought * (torch.arange(c.N_RESOURCES, device=have.device) == gold)[None, None, :, None] - sold * (torch.arange(c.N_RESOURCES, device=have.device) == gold)[None, :, None, None]
	hires = (tavern & (have[:, gold] < HERO_GOLD_COST))[:, None, None, None] & (gold_after >= HERO_GOLD_COST)
	return torch.stack([cost.clamp(min=0.0), (unlocks | hires).float()], dim=-1)


def area_index(x, pos):
	"""The TRAVEL area [..] (level, row, column of TRAVEL_GRID) of map positions pos [B, .., 3], -1 off the levels."""
	side = (2 * block_side(x)).reshape((-1,) + (1,) * (pos.dim() - 2))
	row = torch.div(pos[..., 1].clamp(min=0), side, rounding_mode="floor").clamp(max=TG - 1)
	column = torch.div(pos[..., 0].clamp(min=0), side, rounding_mode="floor").clamp(max=TG - 1)
	return torch.where(pos[..., 2] < L, (pos[..., 2].clamp(min=0) * TG + row) * TG + column, torch.full_like(row, -1))


def blocked_by_guards(value, region, zone, monster, steps=c.WINDOW_RADIUS):
	"""Kill a guard, take what it blocks (Nullkiller2's ClusterBehavior) [K, W, W]: on each wandering monster's tile, the
	best object value in a region we reach only through its zone. value: the object value (gold) of each tile we cannot
	reach (an object's tile is blocked: never one of the region's); region: passable tiles we cannot reach, outside every
	zone; zone: the monsters' zones; monster: their tiles. The best value spreads from the objects through the region
	(steps hops), then onto the zone tiles next to it and the monsters they surround. (Until 2026-11-04 the values were
	taken from the region's tiles only, where no object stands: it was 0 on every tile of joint7's games.)"""
	pool = lambda v: F.max_pool2d(v.unsqueeze(1), 3, stride=1, padding=1).squeeze(1)  # noqa: E731
	best = torch.where(region | (value > 0), value.clamp(min=0), torch.zeros_like(value))
	for _ in range(steps):
		best = torch.where(region, torch.maximum(best, pool(best)), best)
	return pool(pool(best) * zone) * monster



# ---- the economy and what each building adds (e5 for the user, 2026-11-12: production a first-class quantity) ----
# Each quantity is a tiny pure function _feature_<name> returning a bounded tensor; economy_features and build_features
# collect them under ECONOMY and BUILD_ENTRY. Gold values are list prices at the shared resource prices (vocab).

ECONOMY = (
	"gold_over_pool", "pool_unbought", "gold_idle", "flow_balance", "hall_income_used", "production_built",
	"production_week_3k", "production_week_10k", "production_week_30k", "days_to_growth",
)
BUILD_ENTRY = (
	"income_add", "income_rel", "production_add", "production_rel", "payable", "unlocks", "cost_share", "crowds_out",
	"upgrade_quality", "upgrade_held", "upgrade_elsewhere", "end_of_week",
)
DWELLINGS_BASE = tuple(range(30, 37))  # BuildingID DWELL_LVL_1..7
DWELLINGS_UP = tuple(range(37, 44))  # DWELL_UP_LVL_1..7
HALLS = (10, 11, 12, 13)  # village, town, city hall, capitol
CITADEL, CASTLE_BUILDING = 8, 9
# (the same ids as slices: a list index makes a host index tensor every call, which a CUDA graph's capture refuses: deploy
# 70's first gate, 2026-11-12)
BASE_SLICE, UP_SLICE, HALL_SLICE = slice(DWELLINGS_BASE[0], DWELLINGS_BASE[-1] + 1), slice(DWELLINGS_UP[0], DWELLINGS_UP[-1] + 1), slice(HALLS[0], HALLS[-1] + 1)
ECON_NEAR = 45.0  # tiles: a stack about three days from a town, exp(-d / 45) (F3's nearness)
CAPITOL_INCOME, CITY_HALL_INCOME = 4000.0, 2000.0


def _economy_inputs(x, t):
	"""What the economy's features share: (G gold, I daily gold income, C_pool for hire in our towns, C_week next Monday's
	growth, B_today our towns' dearest legal builds not yet built today, own [B, TO], faction [B, TO]), each at list price."""
	to = c.OWN_TOWNS
	own = own_towns(x)
	faction = vocab_index(x["t_faction"][:, :to], c.FACTION_VOCAB)
	creature = x["t_available_creature"][:, :to]
	cost = t.creature_cost[vocab_index(creature, c.CREATURE_VOCAB)] * (creature >= 0)
	pool = ((x["t_available"][:, :to].clamp(min=0).float() * cost).sum(dim=-1) * own).sum(dim=-1)
	week = ((x["t_growth"][:, :to].clamp(min=0).float() * cost).sum(dim=-1) * own).sum(dim=-1)
	legal = x["build_mask"][:, :to].bool() & own.unsqueeze(-1) & (x["t_built_today"][:, :to] == 0).unsqueeze(-1)
	dearest = torch.where(legal, t.building_cost[faction], torch.zeros_like(t.building_cost[faction])).amax(dim=-1).sum(dim=-1)
	gold, income = x["g_resources"][:, 6].clamp(min=0).float(), x["g_income"][:, 6].clamp(min=0).float()
	return gold, income, pool, week, dearest, own, faction


def _feature_gold_over_pool(gold, pool):
	"""0..1: our gold against it and what our towns have for hire; 1 all gold, 0 none."""
	return gold / (gold + pool + 1000.0)


def _feature_pool_unbought(gold, pool):
	"""0..1: the share of what is for hire our gold cannot pay for; 0 we can buy it all."""
	return torch.relu(pool - gold) / (pool + 1000.0)


def _feature_gold_idle(gold, pool, dearest):
	"""0..1: gold left over after buying everything for hire and each town's dearest build; 0 none idle."""
	return torch.relu(gold - pool - dearest) / (gold + 1000.0)


def _feature_flow_balance(income, week):
	"""0..1: a week's gold income against what a week's growth costs; 1 income far above, 0 no income."""
	return 7.0 * income / (7.0 * income + week + 1000.0)


def _feature_hall_income_used(x, t, own, faction):
	"""0..1: our halls' income against one capitol and city halls everywhere else; 1 all built."""
	built = x["t_built"][:, : c.OWN_TOWNS].bool()
	halls = (t.building_income[faction][..., HALL_SLICE] * built[..., HALL_SLICE]).sum(dim=-1)
	cap = CAPITOL_INCOME + CITY_HALL_INCOME * (own.sum(dim=-1).float() - 1).clamp(min=0)
	return ((halls * own).sum(dim=-1) / cap).clamp(0.0, 1.0)


def _dwelling_week(t, faction):
	"""[B, TO, 7]: a week's list price of each level's base dwelling's growth (growth x cost of its creature)."""
	creature = t.dwelling_creature[faction][..., BASE_SLICE]
	index = vocab_index(creature, c.CREATURE_VOCAB)
	return t.creature_growth[index] * t.creature_cost[index] * (creature >= 0)


def _feature_production_built(x, t, own, faction):
	"""0..1: the week's list price of the base dwellings built, over all the levels our towns' factions have; 1 all built."""
	built = x["t_built"][:, : c.OWN_TOWNS].bool()[..., BASE_SLICE] | x["t_built"][:, : c.OWN_TOWNS].bool()[..., UP_SLICE]
	week = _dwelling_week(t, faction)
	have, could = ((week * built).sum(dim=-1) * own).sum(dim=-1), (week.sum(dim=-1) * own).sum(dim=-1)
	return have / could.clamp(min=1.0)


def _feature_production_week(week, scale):
	"""0..1: next Monday's growth at list price, half-way at scale."""
	return week / (week + scale)


def _feature_days_to_growth(x):
	"""0..1: days until the next Monday over 7; 1 it is Monday, 1/7 it is Sunday."""
	return (7.0 - torch.remainder(x["g_day"].float() - 1.0, 7.0)) / 7.0


WEEK_CLASSES = ("dwelling", "upgrade", "growth", "other")  # (BUILD's entries by what they add to the week's growth: week_correction)


def week_near(x):
	"""[B] -1 on a week's first day (Monday: the growth's), 0 on its 4th, +1 on its 7th (Sunday): (4 - 7 d) / 3, d the
	days until the next growth over 7 (_feature_days_to_growth: 1 on Monday, 1/7 on Sunday); its mean over a week 0, so
	the term shifts no balance of BUILD against the other types (e5 for the user, 2026-11-15)."""
	return (4.0 - 7.0 * _feature_days_to_growth(x)) / 3.0


def week_correction(x, t, faction):
	"""BUILD's entries' addend [B, TO, NB] (logits): week_weights[the entry's class] x week_near, the classes
	t.build_week_class's (a new dwelling, a dwelling's upgrade, a growth building: citadel, castle, a horde; every other
	building), each weight a bounded correction starting at 0 (-2..2; the user, 2026-11-15: "an input that is how many
	days we have until the next Sunday ... I want to be able to learn that new creature dwellings are getting the extra
	value on Sunday easily ... and have a reverse-ish, learnable effect on the other dwelling types")."""
	weights = bounded(t.week_weights, -2.0, 2.0, 0.0, t.correction_step)
	return weights[t.build_week_class[faction]] * week_near(x)[:, None, None].to(weights.dtype)


def economy_features(x, t):
	"""[B, len(ECONOMY)]: our economy's bounded views (each _feature_ above, ECONOMY's order); 0 with the economy off
	(t.economy_on: the model as before, bit for bit)."""
	gold, income, pool, week, dearest, own, faction = _economy_inputs(x, t)
	return t.economy_on() * torch.stack(
		[
			_feature_gold_over_pool(gold, pool), _feature_pool_unbought(gold, pool), _feature_gold_idle(gold, pool, dearest),
			_feature_flow_balance(income, week), _feature_hall_income_used(x, t, own, faction), _feature_production_built(x, t, own, faction),
			_feature_production_week(week, 3000.0), _feature_production_week(week, 10000.0), _feature_production_week(week, 30000.0),
			_feature_days_to_growth(x),
		],
		dim=-1,
	)


def _to_buildings(values, ids, device):
	"""values [..., len(ids)] laid onto the building axis [..., N_BUILDINGS] at ids (consecutive), 0 elsewhere: a pad, which
	the ONNX export traces and a CUDA graph captures (no index tensor made on the host: deploy 70's first gate)."""
	if tuple(ids) != tuple(range(ids[0], ids[0] + len(ids))):
		raise ValueError(f"_to_buildings takes consecutive ids, not {ids}")
	return F.pad(values, (ids[0], c.N_BUILDINGS - ids[0] - len(ids)))


def _fort_multiplier(built):
	"""[B, TO]: a town's growth multiplier from its fort line (a citadel +50%, a castle +50% more)."""
	return 1.0 + 0.5 * (built[..., CITADEL] | built[..., CASTLE_BUILDING]).float() + 0.5 * built[..., CASTLE_BUILDING].float()


def _production_added(x, t, faction, built):
	"""[B, TO, N_BUILDINGS]: the list price a week each building adds to its town's growth: a base dwelling its growth x
	cost x the fort's multiplier; a citadel and a castle each half the town's built base dwellings' week; a horde its
	extra growth (half its level's base growth: the engine's number is in the H3 data, not the configs; H3's are 43-67% of
	base, griffins +3 of 7, imps +8 of 15, dendroids +2 of 3) x cost where that
	level is built; an upgraded dwelling growth x (its creature's cost less the base's) only. The fort's multiplier on
	the three dwellings' parts alike (a castle doubles a level's growth, its upgraded and horde creatures' too)."""
	week = _dwelling_week(t, faction)  # [B, TO, 7]
	fort = _fort_multiplier(built).unsqueeze(-1)
	levels = built[..., BASE_SLICE] | built[..., UP_SLICE]
	half = 0.5 * (week * levels).sum(dim=-1, keepdim=True)
	up, base = t.dwelling_creature[faction][..., UP_SLICE], t.dwelling_base[faction][..., UP_SLICE]
	up_i, base_i = vocab_index(up, c.CREATURE_VOCAB), vocab_index(base, c.CREATURE_VOCAB)
	upgraded = t.creature_growth[base_i] * (t.creature_cost[up_i] - t.creature_cost[base_i]).clamp(min=0) * ((up >= 0) & (base >= 0))
	added = (
		_to_buildings(week * fort, DWELLINGS_BASE, week.device)
		+ _to_buildings(torch.cat([half, half], dim=-1), (CITADEL, CASTLE_BUILDING), week.device)
		+ _to_buildings(upgraded * fort, DWELLINGS_UP, week.device)
	)
	level = t.horde_level[faction]  # [B, TO, N_BUILDINGS]
	at = level.clamp(min=0)
	horde = 0.5 * torch.gather(week, -1, at) * torch.gather(levels.to(week.dtype), -1, at) * fort
	return torch.where(level >= 0, horde, added)


def _feature_income_add(income_added):
	"""0..1: the daily income a building adds, 3.5 days of it half-way at 3,500; 0 none."""
	v = 3.5 * income_added
	return v / (v + 3500.0)


def _feature_income_rel(income_added, income):
	"""0..1: the daily income it adds against our income with it; 0 none."""
	return income_added / (income.reshape(-1, 1, 1) + income_added + 500.0)


def _feature_production_add(production_added):
	"""0..1: the week's growth it adds at list price, half-way at 2,000; 0 none."""
	return production_added / (production_added + 2000.0)


def _feature_production_rel(production_added, week):
	"""0..1: the week's growth it adds against next Monday's with it; 0 none."""
	return production_added / (week.reshape(-1, 1, 1) + production_added + 500.0)


def _feature_payable(production_added, gold, income, cost, pool, week):
	"""0..1: how much of what it adds a week our gold can buy after paying for it and for what is already for hire and due
	Monday (a week's income in); 0 none, or it adds no growth."""
	spare = gold.reshape(-1, 1, 1) - cost + 7.0 * income.reshape(-1, 1, 1) - pool.reshape(-1, 1, 1) - week.reshape(-1, 1, 1)
	return torch.where(production_added > 0, (spare / (production_added + 1.0)).clamp(0.0, 1.0), torch.zeros_like(production_added))


def _unlock_value(t, faction, built, own_value):
	"""[B, TO, N_BUILDINGS] gold: for a building not built, the best own value among the unbuilt buildings it is a missing
	prerequisite of, each over its count of missing prerequisites (a building two steps from a capitol inherits half).
	Not within its own upgrade chain (vocab's "upgrade", transitively: a dwelling and its upgraded form, fort -> citadel ->
	castle, the halls, the mage guilds, a horde and its upgrade): an upgrade is no reason to build its base sooner, and
	passing it down lifted a top dwelling above a capitol (e5's choice (a)); other buildings' values pass (blacksmith ->
	L4, castle -> capitol, fort -> L1)."""
	requires = t.building_requires[faction] & ~t.building_family[faction]  # [B, TO, N_BUILDINGS (b'), N_BUILDINGS (b)]
	missing = t.building_requires[faction] & ~built.unsqueeze(-2) & ~built.unsqueeze(-1)  # (b' not built, needs b, b not built: counted over all it needs)
	count = missing.sum(dim=-1, keepdim=True).clamp(min=1).to(own_value.dtype)
	missing = missing & requires  # (passed down along prerequisites that are not its own upgrade)
	share = torch.where(missing, (own_value.unsqueeze(-1) / count).expand_as(missing.float()), torch.zeros((), dtype=own_value.dtype, device=own_value.device))
	return share.amax(dim=-2)


def _feature_unlocks(unlock):
	"""0..1: unlock_value's gold, half-way at 3,500; 0 it opens nothing of worth."""
	return unlock / (unlock + 3500.0)


def _feature_cost_share(cost, gold, worth):
	"""0..1: its cost against our gold and resources' worth; 1 it takes everything."""
	return (cost / (gold.reshape(-1, 1, 1) + worth.reshape(-1, 1, 1) + 1000.0)).clamp(0.0, 1.0)


def _feature_crowds_out(gold_cost, gold, pool, unbought):
	"""0..1: the share of what is for hire it leaves us unable to pay for, beyond what we cannot already; 0 none."""
	left = torch.relu(gold.reshape(-1, 1, 1) - gold_cost)
	return (torch.relu(pool.reshape(-1, 1, 1) - left) / (pool.reshape(-1, 1, 1) + 1000.0) - unbought.reshape(-1, 1, 1)).clamp(0.0, 1.0)


def _feature_upgrade_quality(t, faction):
	"""[B, TO, 7] 0..1: an upgraded dwelling's creature over its base in fight value, less 1; 0 no better."""
	up, base = t.dwelling_creature[faction][..., UP_SLICE], t.dwelling_base[faction][..., UP_SLICE]
	up_v, base_v = t.fight_value[vocab_index(up, c.CREATURE_VOCAB)], t.fight_value[vocab_index(base, c.CREATURE_VOCAB)]
	return ((up_v - base_v) / base_v.clamp(min=1.0)).clamp(0.0, 1.0) * ((up >= 0) & (base >= 0))


def _nearness(a, b):
	"""[B, N, M] exp(-tile distance / ECON_NEAR) between positions a [B, N, 3] and b [B, M, 3]; x0.25 across levels."""
	d = torch.maximum((a[:, :, None, 0] - b[:, None, :, 0]).abs(), (a[:, :, None, 1] - b[:, None, :, 1]).abs()).float()
	return torch.exp(-d / ECON_NEAR) * torch.where(a[:, :, None, 2] == b[:, None, :, 2], 1.0, 0.25)


def _feature_upgrade_held(x, t, faction):
	"""[B, TO, 7] 0..1: what upgrading the base creatures we hold would add (count x the cost difference), each stack by
	how near it is to the town (heroes' armies, garrisons, those for hire); half-way at 2,000; 0 none of them."""
	to, ho = c.OWN_TOWNS, HO
	own_h = (x["h_present"][:, :ho] & (x["h_owner"][:, :ho] == c.OWNER_SELF)).unsqueeze(-1)
	own_t = own_towns(x).unsqueeze(-1)
	creature = torch.cat([x["h_army_creature"][:, :ho], x["t_garrison_creature"][:, :to], x["t_available_creature"][:, :to]], dim=1)  # [B, HO + 2 TO, slots]
	count = torch.cat([x["h_army_count"][:, :ho].float() * own_h, x["t_garrison_count"][:, :to].float() * own_t, x["t_available"][:, :to].clamp(min=0).float() * own_t], dim=1)
	if creature.shape[-1] != count.shape[-1]:
		raise ValueError("army slots and levels differ in width")
	pos = torch.cat([x["h_pos"][:, :ho], x["t_pos"][:, :to], x["t_pos"][:, :to]], dim=1)  # [B, S, 3]
	near = _nearness(x["t_pos"][:, :to], pos)  # [B, TO, S]
	up, base = t.dwelling_creature[faction][..., UP_SLICE], t.dwelling_base[faction][..., UP_SLICE]  # [B, TO, 7]
	delta = (t.creature_cost[vocab_index(up, c.CREATURE_VOCAB)] - t.creature_cost[vocab_index(base, c.CREATURE_VOCAB)]).clamp(min=0) * ((up >= 0) & (base >= 0))
	match = (creature[:, None, None, :, :] == base[..., None, None]) & (base >= 0)[..., None, None]  # [B, TO, 7, S, slots]
	held = (match.float() * count[:, None, None]).sum(dim=-1)  # [B, TO, 7, S]
	h = (held * near[:, :, None, :]).sum(dim=-1) * delta
	return h / (h + 2000.0)


def _feature_upgrade_elsewhere(x, t, faction, built):
	"""[B, TO, 7] 0..1: the nearness of our nearest other town with the same upgraded dwelling built; 0 none."""
	to = c.OWN_TOWNS
	up = t.dwelling_creature[faction][..., UP_SLICE]  # [B, TO, 7]
	have = built[..., UP_SLICE] & own_towns(x).unsqueeze(-1)  # [B, TO, 7]
	same = (up[:, :, None, :] == up[:, None, :, :]) & have[:, None, :, :] & (up[:, :, None, :] >= 0)  # [B, TO (here), TO (there), 7]
	other = ~torch.eye(to, dtype=torch.bool, device=up.device)[None, :, :, None]
	near = _nearness(x["t_pos"][:, :to], x["t_pos"][:, :to]).unsqueeze(-1)
	return torch.where(same & other, near.expand_as(same.float()), torch.zeros((), device=up.device)).amax(dim=2)


def build_features(x, t, economy):
	"""(entry [B, TO, N_BUILDINGS, len(BUILD_ENTRY)] each building's bounded views in each town of ours, value [B, TO,
	N_BUILDINGS, 3] the fixed prior's gold parts: 3.5 days of the income it adds x (1 + pool_unbought), 1.5 x the week's
	growth it adds x payable, and the unlock share where the building's own value is 0 (a pure prerequisite: blacksmith,
	marketplace, tavern, mage guild 1, a fort yielding nothing itself)). 0 for towns not ours."""
	gold, income, pool, week, _, own, faction = _economy_inputs(x, t)
	built = x["t_built"][:, : c.OWN_TOWNS].bool()
	cost = t.building_cost[faction]
	gold_cost = t.building_resources[faction][..., 6]
	income_added = t.building_income[faction].clamp(min=0)
	production = _production_added(x, t, faction, built)
	unbought = economy[:, ECONOMY.index("pool_unbought")]
	payable = _feature_payable(production, gold, income, cost, pool, week)
	income_value = 3.5 * income_added * (1.0 + unbought.reshape(-1, 1, 1))
	production_value = 1.5 * production * payable
	unlock = _unlock_value(t, faction, built, income_value + production_value)
	worth = (x["g_resources"].clamp(min=0).float() * t.resource_price).sum(dim=-1)
	ups = [_to_buildings(view, DWELLINGS_UP, cost.device) for view in (_feature_upgrade_quality(t, faction), _feature_upgrade_held(x, t, faction), _feature_upgrade_elsewhere(x, t, faction, built))]
	end_of_week = (1.0 - economy[:, ECONOMY.index("days_to_growth")]).reshape(-1, 1, 1) * (production > 0)
	entry = torch.stack(
		[
			_feature_income_add(income_added), _feature_income_rel(income_added, income), _feature_production_add(production),
			_feature_production_rel(production, week), payable, _feature_unlocks(unlock), _feature_cost_share(cost, gold, worth),
			_feature_crowds_out(gold_cost, gold, pool, unbought), ups[0], ups[1], ups[2], end_of_week,
		],
		dim=-1,
	) * own[..., None, None] * t.economy_on()
	# (the fixed prior's unlock part only where the building is a pure prerequisite, its own value 0: a dwelling, a hall
	# or a castle inherits nothing, e5's rule, after the cascade of each dwelling inheriting the next; the entry's
	# unlocks feature reports the share for every building). pure is judged after payable: a dwelling whose growth our
	# gold cannot buy counts as a pure prerequisite, and inherits what it opens, itself 0 by the same payable (e5: acceptable)
	pure = (income_value + production_value) <= 0
	value = torch.stack([income_value, production_value, unlock * pure], dim=-1) * own[..., None, None]
	return entry, value


# ---- exposure tonight (e5 for the user, 2026-11-12: the value heads' inputs; our heroes caught on the enemy's turn
# read night danger 0.73 at the median where the control read 0.00, AUC 0.79, while the MOVE prior priced the night at a
# fifth of its other terms' span). Inputs only, no prior and no loss; 0 with the economy off (t.economy_on).

DANGER = ("exposure_heroes", "exposure_empire", "exposure_main", "army_outside", "town_exposure", "town_exposure_stake")


def _hero_stakes(f, t):
	"""[B, HO] gold: what each hero of ours loses in a lost battle, as the night prior prices it (its army, its own worth,
	its replacement's cost over a fresh hero's)."""
	return f.hero_gold[:, :HO] + f.hero_worth[:, :HO] + (HERO_GOLD_COST - t.hero_base) * t.gain(t.hero_value)


def _feature_exposure_heroes(danger, stake):
	"""0..1: our heroes' stakes at risk tonight against all their stakes; 0 none at risk."""
	return (danger * stake).sum(dim=-1) / (stake.sum(dim=-1) + 1000.0)


def _feature_exposure_empire(danger, stake, phi_total):
	"""0..1: our heroes' stakes at risk tonight against our Φ; 0 none at risk."""
	return ((danger * stake).sum(dim=-1) / (phi_total.clamp(min=0) + 1000.0)).clamp(0.0, 1.0)


def _feature_exposure_main(danger, strength, ours):
	"""0..1: tonight's danger at our strongest hero's tile; 0 none (or no hero)."""
	main = torch.where(ours, strength, torch.full_like(strength, -1e9)).argmax(dim=-1, keepdim=True)
	return torch.gather(danger * ours, -1, main).squeeze(-1)


def _feature_army_outside(gold, outside):
	"""0..1: the share of our heroes' armies (gold) standing outside our towns; 0 all inside, or no army."""
	return (gold * outside).sum(dim=-1) / gold.sum(dim=-1).clamp(min=1.0)


def _feature_town_exposure(town_danger, own):
	"""0..1: the largest danger to a town of ours; 0 none."""
	return (town_danger * own).amax(dim=-1)


def _feature_town_exposure_stake(town_danger, stakes, own, phi_total):
	"""0..1: our towns' worth at risk against our Φ; 0 none at risk."""
	return ((town_danger * stakes * own).sum(dim=-1) / (phi_total.clamp(min=0) + 1000.0)).clamp(0.0, 1.0)


def danger_features(x, t, f):
	"""[B, len(DANGER)]: how exposed our heroes and towns are tonight (each _feature_ above, DANGER's order), from what the
	features already compute: night_danger at each hero's own tile, the night prior's stakes, town_danger; 0 with the
	economy off (t.economy_on: the model as before, bit for bit)."""
	ours = x["h_present"][:, :HO] & (x["h_owner"][:, :HO] == c.OWNER_SELF)
	manned = t.town_strength(x, f.town_power, manned=True)
	danger = night_danger(x, f.hero_strength, manned, x["h_pos"][:, :HO].unsqueeze(2)).squeeze(-1) * ours  # [B, HO]
	stake = _hero_stakes(f, t) * ours
	own = own_towns(x)
	in_town = ((x["h_pos"][:, :HO].unsqueeze(2) == x["t_pos"][:, None, : c.OWN_TOWNS]).all(dim=-1) & own.bool().unsqueeze(1)).any(dim=-1)  # [B, HO]
	gold = f.hero_gold[:, :HO] * ours
	town = f.town_danger[:, : c.OWN_TOWNS]
	return t.economy_on() * torch.stack(
		[
			_feature_exposure_heroes(danger, stake), _feature_exposure_empire(danger, stake, f.phi_total), _feature_exposure_main(danger, f.hero_strength[:, :HO], ours),
			_feature_army_outside(gold, (~in_town).float()), _feature_town_exposure(town, own), _feature_town_exposure_stake(town, f.town_stakes, own, f.phi_total),
		],
		dim=-1,
	)

TOP_ARMY = 0.5  # (top_army, e5 for the user 2026-11-27 04:02: the share of the top army's change an entry's prior logit reads)


def _stacks_gold(creatures, counts, t):
	"""Each stack's gold (count x (cost + u)) [..., A] and one creature's [..., A]."""
	index = vocab_index(creatures, c.CREATURE_VOCAB)
	unit = (t.creature_cost[index] + t.creature_unit[index]) * (creatures >= 0)
	return counts.clamp(min=0).float() * unit, unit


def _top_army_state(x, t):
	"""(top_army) our heroes' armies' worth w [B, HO] (cost + u, exact counts; 0 for a slot not ours) and T, its largest [B]."""
	HO = c.OWN_HEROES
	ours = x["h_present"][:, :HO] & (x["h_owner"][:, :HO] == c.OWNER_SELF)
	gold, _ = _stacks_gold(x["h_army_creature"][:, :HO], x["h_army_count"][:, :HO], t)
	w = gold.sum(dim=-1) * ours
	return w, w.amax(dim=1)


def _top_logit(dT):
	return value_logit(TOP_ARMY * dT)


def _upper_army(x):
	"""Each town of ours' upper army (multi_gain's: its garrison hero's when one is there, else the town's) [B, TO, A] and its
	garrison hero's token [B, TO] (-1 none)."""
	TO, A = c.OWN_TOWNS, c.ARMY_SLOTS
	g = x["t_garrison_hero"][:, :TO]
	upper = g.clamp(min=0).long().unsqueeze(-1).expand(-1, -1, A)
	in_hero = (g >= 0).unsqueeze(-1)
	cr = torch.where(in_hero, x["h_army_creature"].gather(1, upper), x["t_garrison_creature"][:, :TO])
	n = torch.where(in_hero, x["h_army_count"].gather(1, upper), x["t_garrison_count"][:, :TO])
	return cr, n, g


def _feature_top_army_multi(x, t, known):
	"""(switch top_army) MULTI's entries [B, TO, N_MULTI]: + value_logit(TOP_ARMY x dT), dT the change of our largest hero
	army (_top_army_state) the entry makes. Exchange rows (x_heroes' first, second as the receiver): GIVE_ALL (the giver's
	army VCMI's bulk move takes, less the creature it keeps), TAKE_BEST and TAKE_BEST_FAST (both armies after, x_take_*);
	a town's row: GATHER (the upper army's stacks the bulk move takes into the visitor, a garrison hero's kept creature
	left); RECRUIT_ALL_HERO nothing, RECRUIT_ALL (into the garrison) pays value_logit(TOP_ARMY x the top army's gain had it
	gone into the visitor) x (1 - the town's danger) where RECRUIT_ALL_HERO is legal: where the creatures go, not whether
	to buy (a type's offer can only fall); a hero's row: DROP_SLOW and DROP_FOREIGN (the hero less what it drops), x (1 -
	the town's danger) where it goes into a garrison. 0 off."""
	b = x["g_day"].shape[0]
	HO, TO, A, M = c.OWN_HEROES, c.OWN_TOWNS, c.ARMY_SLOTS, c.N_MULTI
	out = torch.zeros(b, TO, M, device=x["g_day"].device)
	if not getattr(t, "top_army_on", False):
		return out
	w, top = _top_army_state(x, t)
	heroes = torch.arange(HO, device=w.device)
	danger = (1.0 - known.town_danger[:, :TO].clamp(0.0, 1.0))  # [B, TO]
	def top_after(changes):  # changes [B, ..., HO] added to w -> dT [B, ...]
		return (w.reshape((b,) + (1,) * (changes.dim() - 2) + (HO,)) + changes).amax(dim=-1) - top.reshape((b,) + (1,) * (changes.dim() - 2))
	# the exchange
	exchange = (x["g_kind"] == c.DecisionKind.EXCHANGE) & (x["x_heroes"] > 0).all(dim=1)
	pair = (x["x_heroes"] - 1).clamp(min=0).long()  # [B, 2]
	onehot = (pair.unsqueeze(-1) == heroes).float()  # [B, 2, HO]
	for kind, k in ((c.MultiKind.TAKE_BEST, 0), (c.MultiKind.TAKE_BEST_FAST, 1)):
		recv, _ = _stacks_gold(x["x_take_creature"][:, :, k, 0], x["x_take_count"][:, :, k, 0], t)
		other, _ = _stacks_gold(x["x_take_creature"][:, :, k, 1], x["x_take_count"][:, :, k, 1], t)
		after = torch.stack([recv.sum(-1), other.sum(-1)], dim=-1)  # [B, row, (receiver, other)]
		now = torch.einsum("bh,bph->bp", w, onehot)  # [B, 2]
		rows = []
		for r in range(2):
			change = (after[:, r, 0] - now[:, r])[:, None] * onehot[:, r] + (after[:, r, 1] - now[:, 1 - r])[:, None] * onehot[:, 1 - r]
			rows.append(top_after(change))
		out[:, :2, kind] = torch.stack(rows, dim=1) * exchange[:, None]
	pc = x["h_army_creature"][:, :HO].gather(1, pair.unsqueeze(-1).expand(-1, -1, A))
	pn = x["h_army_count"][:, :HO].gather(1, pair.unsqueeze(-1).expand(-1, -1, A))
	giver_c, giver_n = pc.flip(1), pn.flip(1)  # [B, 2, A]: row r's giver
	moved = bulk_moves(pc, giver_c)
	kept = bulk_kept(giver_c, giver_n, moved, t)
	gold, unit = _stacks_gold(giver_c, giver_n, t)
	moves = (gold * moved).sum(-1) - (unit * kept).sum(-1)  # [B, 2]
	give = torch.stack([top_after(moves[:, r, None] * onehot[:, r] - moves[:, r, None] * onehot[:, 1 - r]) for r in range(2)], dim=1)
	out[:, :2, c.MultiKind.GIVE_ALL] = give * exchange[:, None]
	# the town's rows
	visitor = x["t_visiting"][:, :TO]
	ours = x["h_present"][:, :HO] & (x["h_owner"][:, :HO] == c.OWNER_SELF)
	visited = own_towns(x) & (visitor >= 0) & (visitor < HO) & ours.gather(1, visitor.clamp(0, HO - 1).long())
	vis1 = (visitor.clamp(0, HO - 1).long().unsqueeze(-1) == heroes).float() * visited.unsqueeze(-1)  # [B, TO, HO]
	ucr, un, ghero = _upper_army(x)
	vcr = x["h_army_creature"][:, :HO].gather(1, visitor.clamp(0, HO - 1).long().unsqueeze(-1).expand(-1, -1, A))
	taken = bulk_moves(vcr, ucr)
	gkept = bulk_kept(ucr, un, taken, t) * (ghero >= 0).unsqueeze(-1).float()
	ggold, gunit = _stacks_gold(ucr, un, t)
	gathered = (ggold * taken).sum(-1) - (gunit * gkept).sum(-1)  # [B, TO]
	g1 = (ghero.clamp(0, HO - 1).long().unsqueeze(-1) == heroes).float() * (ghero >= 0).unsqueeze(-1).float()
	priced = torch.zeros_like(out)  # (the terms already logits, added after out's dT in gold is priced)
	priced[..., c.MultiKind.GATHER] = _top_logit(top_after(gathered.unsqueeze(-1) * vis1 - gathered.unsqueeze(-1) * g1)) * visited * danger  # (e5 04:23: any hero-and-town move x (1 - the town's danger), both ways)
	bought = known["recruit_hero_worth"] if "recruit_hero_worth" in known else torch.zeros_like(gathered)
	into_hero = top_after(bought.unsqueeze(-1) * vis1).clamp(min=0.0)
	where = x["multi_mask"][:, :TO, c.MultiKind.RECRUIT_ALL_HERO].bool() & visited
	priced[..., c.MultiKind.RECRUIT_ALL] = -_top_logit(into_hero) * danger * where
	# the hero's rows (OWN_HEROES = OWN_TOWNS rows)
	hgold, _ = _stacks_gold(x["h_army_creature"][:, :HO], x["h_army_count"][:, :HO], t)
	dropped = (x["h_drop"][:, :HO].bool().float() * hgold.unsqueeze(2)).sum(-1)  # [B, HO, 2]
	self1 = torch.eye(HO, device=w.device)  # [HO(row), HO]
	town = x["h_town"][:, :HO]
	hdanger = (1.0 - known.town_danger[:, :TO].clamp(0.0, 1.0).gather(1, town.clamp(0, TO - 1).long()) * (town >= 0))
	kept_drop = x["h_drop_kept"][:, :HO].float()
	for kind, j in ((c.MultiKind.DROP_SLOW, 0), (c.MultiKind.DROP_FOREIGN, 1)):
		dT = top_after(-dropped[:, :, j, None] * self1)  # [B, HO]
		factor = kept_drop[:, :, j] * hdanger + (1.0 - kept_drop[:, :, j])
		priced[:, :HO, kind] = _top_logit(dT) * factor * ours
	return _top_logit(out) + priced  # (out: the exchange's dT in gold)


def _feature_top_army_army(x, t, known):
	"""(switch top_army) ARMY's entries [B, HD, A, HD, AMOUNTS]: + value_logit(TOP_ARMY x dT) for the amount a stack moves
	(the whole, half rounded up, one creature) from a hero or a town's upper army to another: the hero it leaves less it, the
	hero it joins (a town's garrison hero for a town holder) plus it; a hero's into a town's garrison x (1 - the town's
	danger). 0 off."""
	if not getattr(t, "top_army_on", False):
		return 0.0
	HO, TO, A, HD = c.OWN_HEROES, c.OWN_TOWNS, c.ARMY_SLOTS, c.N_HOLDERS
	b = x["g_day"].shape[0]
	w, top = _top_army_state(x, t)
	heroes = torch.arange(HO, device=w.device)
	ucr, un, ghero = _upper_army(x)
	cr = torch.cat([x["h_army_creature"][:, :HO], ucr, torch.full_like(ucr[:, :1], -1)], dim=1)  # [B, HD, A]
	n = torch.cat([x["h_army_count"][:, :HO], un, torch.zeros_like(un[:, :1])], dim=1).clamp(min=0).float()
	_, unit = _stacks_gold(cr, n, t)
	amount = unit.unsqueeze(-1) * torch.stack([n, torch.ceil(n / 2), (n > 0).float()], dim=-1)  # [B, HD, A, AMOUNTS]
	hero_of = torch.cat([heroes.expand(b, HO), ghero.long(), torch.full_like(ghero[:, :1].long(), -1)], dim=1)  # [B, HD]: the hero whose army a holder is
	one = (hero_of.unsqueeze(-1) == heroes) & (hero_of >= 0).unsqueeze(-1)  # [B, HD, HO]
	one = one.float()
	change = -amount[:, :, :, None, :, None] * one[:, :, None, None, None, :] + amount[:, :, :, None, :, None] * one[:, None, None, :, None, :]  # [B, HDf, A, HDg, AM, HO]
	dT = (w[:, None, None, None, None, :] + change).amax(dim=-1) - top[:, None, None, None, None]
	logits = _top_logit(dT)
	danger = torch.ones(b, HD, device=w.device)
	danger[:, HO : HO + TO] = 1.0 - known.town_danger[:, :TO].clamp(0.0, 1.0)
	holders = torch.arange(HD, device=w.device)
	hero, town = holders < HO, (holders >= HO) & (holders < HO + TO)
	# (e5 04:23: any hero-and-town move, both directions, x (1 - the town's danger): defence is free both ways; danger
	# above holds 1 - the town's danger on the town holders, 1 elsewhere)
	to_town = (hero[:, None] & town[None, :]).float()[None, :, None, :, None]
	from_town = (town[:, None] & hero[None, :]).float()[None, :, None, :, None]
	factor = (1.0 - to_town - from_town) + to_town * danger[:, None, None, :, None] + from_town * danger[:, :, None, None, None]
	return logits * factor


def _feature_top_army_recruit(x, t, known):
	"""(switch top_army) RECRUIT's garrison-target entries [B, TO, LV, AM, TARGETS] where the hero-target entry is legal and the
	visitor's army with what it buys would raise our top army: - value_logit(TOP_ARMY x that rise) x (1 - the town's
	danger); the hero-target entries unchanged (where the creatures go, not whether to buy: the offer can only fall). 0 off."""
	if not getattr(t, "top_army_on", False):
		return 0.0
	HO, TO = c.OWN_HEROES, c.OWN_TOWNS
	w, top = _top_army_state(x, t)
	visitor = x["t_visiting"][:, :TO]
	ours = x["h_present"][:, :HO] & (x["h_owner"][:, :HO] == c.OWNER_SELF)
	visited = own_towns(x) & (visitor >= 0) & (visitor < HO) & ours.gather(1, visitor.clamp(0, HO - 1).long())
	wv = w.gather(1, visitor.clamp(0, HO - 1).long()) * visited  # [B, TO]
	bought = recruit_worth(x, t, known.recruit_short)  # [B, TO, LV, AM]
	rise = (torch.maximum(top[:, None, None, None], wv[:, :, None, None] + bought) - top[:, None, None, None]) * visited[:, :, None, None]
	legal = x["recruit_mask"][:, :TO, ..., 1].bool()
	charge = _top_logit(rise) * (1.0 - known.town_danger[:, :TO].clamp(0.0, 1.0))[:, :, None, None] * legal
	out = torch.zeros_like(x["recruit_mask"][:, :TO], dtype=charge.dtype)
	out[..., 0] = -charge
	return out


# ---- town_plan (e5 for the user 2026-11-27 04:49; requires loss_linear): the town's night against the best our heroes can do
# for that town today; what an option gives up of it is a loss on the linear scale ----

def town_plan_state(x, t, known):
	"""(switch town_plan) per town of ours [B, TO] and hero of ours [B, TO, HO], at this decision: p_now (town_night's P(taken) as
	the town stands); p_with (the hero inside it, its occupants' kept); entry (the hero's MOVE onto the town's tile legal in its
	own window AND ending inside: shelter_open); the savior S (the entering hero with the lowest p_with) and need = p_now -
	p_with(S), 0 under 0.1; the stake (town_stakes, our only town at least Φ under ALPHA_TOWN_NIGHT 2); the unit LOSS_SCALE /
	max(Φ, 20,000); the meeting (legal onto the tile, not an entry: the visiting place taken) and p_sub (the hero in the
	visiting place's stead). None off."""
	if not (getattr(t, "town_plan_on", False) and getattr(t, "loss_linear_on", False)):  # (it requires loss_linear: its costs are on the same scale)
		return None
	# (lean, b1 2026-11-27: once a forward, shared by MOVE, TRAVEL, END and the gate meeting: kept in known's instance
	# __dict__, not its items, for this x)
	cached = known.__dict__.get("_town_plan_state") if hasattr(known, "__dict__") else None
	if cached is not None and cached[0] is x:
		return cached[1]
	st = _town_plan_state(x, t, known)
	if hasattr(known, "__dict__"):
		object.__setattr__(known, "_town_plan_state", (x, st))
	return st


def _town_plan_state(x, t, known):
	HO, TO, W, R = c.OWN_HEROES, c.OWN_TOWNS, c.WINDOW, c.WINDOW_RADIUS
	b = x["g_day"].shape[0]
	heroes = torch.arange(HO, device=x["g_day"].device)
	ours = own_heroes(x)  # [B, HO]
	own = own_towns(x)  # [B, TO]
	s = known.hero_strength[:, :HO]
	m = t.town_strength(x, known.town_power, manned=True)[:, :TO]
	u = known.town_strength[:, :TO]
	vis, gar = x["t_visiting"][:, :TO].long(), x["t_garrison_hero"][:, :TO].long()

	def strength_of(tok):
		ok = (tok >= 0) & (tok < HO) & ours.gather(1, tok.clamp(0, HO - 1))
		return torch.where(ok, s.gather(1, tok.clamp(0, HO - 1)), torch.full_like(m, -30.0)), ok

	sv, vis_ours = strength_of(vis)
	sg, gar_ours = strength_of(gar)
	occ = log_add(sv, sg)
	any_occ = vis_ours | gar_ours
	tpos = x["t_pos"][:, :TO]
	near, theirs = reach(enemies(x, known.hero_strength), tpos[..., 0], tpos[..., 1], tpos[..., 2])  # [B, TO, E]

	def taken(defence):  # [B, TO] or [B, TO, HO] -> the same
		if defence.dim() == 2:
			return (near * torch.sigmoid(2 * (theirs - defence.unsqueeze(-1)))).amax(dim=-1)
		return (near.unsqueeze(2) * torch.sigmoid(2 * (theirs.unsqueeze(2) - defence.unsqueeze(-1)))).amax(dim=-1)

	defence_now = torch.where(any_occ, log_add(m, occ), u)
	q_now = near * torch.sigmoid(2 * (theirs - defence_now.unsqueeze(-1)))  # [B, TO, E] (town_sortie: each foe's part)
	p_now = taken(defence_now) * own
	occupant = ((vis.unsqueeze(-1) == heroes) & vis_ours.unsqueeze(-1)) | ((gar.unsqueeze(-1) == heroes) & gar_ours.unsqueeze(-1))  # [B, TO, HO]
	p_with = torch.where(occupant, p_now.unsqueeze(-1), taken(log_add(log_add(m, occ).unsqueeze(-1), s.unsqueeze(1))))
	# the town's tile in each hero's own window: legal there?
	hp = x["h_pos"][:, :HO]
	dx = tpos[..., 0].unsqueeze(-1) - hp[..., 0].unsqueeze(1) + R  # [B, TO, HO]
	dy = tpos[..., 1].unsqueeze(-1) - hp[..., 1].unsqueeze(1) + R
	inside_window = (dx >= 0) & (dx < W) & (dy >= 0) & (dy < W) & (tpos[..., 2].unsqueeze(-1) == hp[..., 2].unsqueeze(1))
	flat = (dy.clamp(0, W - 1) * W + dx.clamp(0, W - 1)).long()  # [B, TO, HO]
	mm = x["move_mask"][:, :HO].reshape(b, HO, W * W).bool()
	legal = mm.gather(2, flat.permute(0, 2, 1)).permute(0, 2, 1) & inside_window & ours.unsqueeze(1) & own.unsqueeze(-1)
	shelter = (gar.unsqueeze(-1) == heroes) | ((gar < 0).unsqueeze(-1) & ((vis < 0).unsqueeze(-1) | (vis.unsqueeze(-1) == heroes)))
	entry = legal & shelter & ~occupant
	best, savior = torch.where(entry, p_with, torch.full_like(p_with, 9.0)).min(dim=-1)  # [B, TO]
	need = (p_now - best).clamp(min=0.0) * entry.any(dim=-1)
	need = need * (need >= 0.1)
	stake = known.town_stakes[:, :TO]
	if getattr(t, "town_night", 0) == 2:
		stake = torch.where(own & (own.sum(dim=1, keepdim=True) == 1), torch.maximum(stake, known.phi_total[:, None]), stake)
	stake = stake * own
	unit = t.loss_scale_value() / known.phi_total.clamp(min=20000.0)  # [B]
	meeting = legal & ~shelter & ~occupant & vis_ours.unsqueeze(-1)
	p_sub = taken(log_add(log_add(m, sg).unsqueeze(-1), s.unsqueeze(1)))  # (the hero in the visiting place's stead, the garrison hero kept)
	return {"p_now": p_now, "p_with": p_with, "entry": entry, "best": best, "savior": savior, "need": need, "stake": stake, "unit": unit,
		"meeting": meeting, "p_sub": p_sub, "q_now": q_now, "vis": vis, "vis_ours": vis_ours, "gar": gar, "m": m, "sg": sg, "sv": sv, "near": near, "theirs": theirs, "any_occ": any_occ, "occ": occ}


def _feature_town_plan_hero(st):
	"""(a, d) per hero of ours [B, HO]: a, the savior's cost on its other entries, LOSS_SCALE x need x stake / Φ summed over the
	towns it is the savior of (positive: a cost); d, the gain of a hero holding a town's visiting place where an outside hero
	with the tile as a MEETING would lower P(taken) by 0.1 or more in its stead: value_logit((p_now - p_sub) x stake)."""
	HO = c.OWN_HEROES
	cost_t = st["unit"][:, None] * st["need"] * st["stake"]  # [B, TO]
	is_savior = torch.nn.functional.one_hot(st["savior"], HO).to(cost_t.dtype) * (st["need"] > 0).unsqueeze(-1).to(cost_t.dtype)  # [B, TO, HO]
	cost_h = (cost_t.unsqueeze(-1) * is_savior).sum(dim=1)
	gap = torch.where(st["meeting"], st["p_now"].unsqueeze(-1) - st["p_sub"], torch.zeros_like(st["p_sub"])).amax(dim=-1)  # [B, TO]
	gain_t = torch.where(gap >= 0.1, value_logit(gap * st["stake"]), torch.zeros_like(gap))
	holder = torch.nn.functional.one_hot(st["vis"].clamp(min=0), HO).to(gain_t.dtype) * st["vis_ours"].unsqueeze(-1).to(gain_t.dtype)
	gain_h = (gain_t.unsqueeze(-1) * holder).sum(dim=1)
	return cost_h, gain_h, cost_t, is_savior


def _feature_town_plan_gate(st):
	"""(c) per town and hero [B, TO, HO]: another hero's entry onto the town that would take the visiting place from the savior
	pays LOSS_SCALE x max(p_with(h) - p_with(S), 0) x stake / Φ (a cost); 0 where no savior is needed."""
	extra = (st["p_with"] - st["best"].unsqueeze(-1)).clamp(min=0.0)
	cost = st["unit"][:, None, None] * extra * st["stake"].unsqueeze(-1) * st["entry"] * (st["need"] > 0).unsqueeze(-1)
	return cost


def town_plan_move(x, t, known):
	"""MOVE's town_plan logits [B, HO slots, W, W] or 0: a (the savior's other entries pay, its entry onto the town as today),
	c (another hero's entry onto the town that takes the gate from the savior pays), d (the visiting place's holder gains on
	every entry: they all leave the town)."""
	st = town_plan_state(x, t, known)
	if st is None:
		return 0.0
	HO, TO, W, R = c.OWN_HEROES, c.OWN_TOWNS, c.WINDOW, c.WINDOW_RADIUS
	cost_h, gain_h, cost_t, is_savior = _feature_town_plan_hero(st)
	gate = _feature_town_plan_gate(st)  # [B, TO, HO]
	slot_hero = slot_heroes(x).long()  # [B, HO]
	ext = x["w_extra"][:, :HO] if "w_extra" in x else torch.zeros_like(slot_hero)
	centre = torch.where((ext > 0).unsqueeze(-1), x["w_extra_pos"][:, :HO] if "w_extra_pos" in x else x["h_pos"][:, :HO], x["h_pos"][:, :HO].gather(1, slot_hero.unsqueeze(-1).expand(-1, -1, 3)))
	b = slot_hero.shape[0]
	tpos = x["t_pos"][:, :TO]
	per = lambda v: v.gather(1, slot_hero)  # noqa: E731 ([B, HO] by hero -> by slot)
	slot_savior_cost = (cost_t.unsqueeze(-1) * is_savior).gather(2, slot_hero.unsqueeze(1).expand(-1, TO, -1)).permute(0, 2, 1)  # [B, slot, TO]: the cost this slot's hero carries as T's savior
	slot_gate = gate.gather(2, slot_hero.unsqueeze(1).expand(-1, TO, -1)).permute(0, 2, 1)  # [B, slot, TO]

	def onto_window(pos, values, add):  # (lean, b1 2026-11-27) values [B, slot, N] at positions pos [B, N, 3] -> [B, slot, W, W]: 2-D rows (the ONNX 3-D scatter note)
		dx = pos[:, None, :, 0] - centre[..., 0, None] + R  # [B, slot, N]
		dy = pos[:, None, :, 1] - centre[..., 1, None] + R
		inside = (dx >= 0) & (dx < W) & (dy >= 0) & (dy < W) & (pos[:, None, :, 2] == centre[..., 2, None])
		index = torch.where(inside, dy * W + dx, torch.full_like(dx, W * W)).long().reshape(b * HO, -1)
		grid = values.new_zeros(b * HO, W * W + 1)
		grid = grid.scatter_add(1, index, values.reshape(b * HO, -1)) if add else grid.scatter(1, index, values.reshape(b * HO, -1))
		return grid[:, : W * W].reshape(b, HO, W, W)

	exempt = onto_window(tpos, slot_savior_cost, True)  # (its entry onto the town it saves keeps its gain)
	if getattr(t, "day_return_on", False):  # (day_return: and its tiles it can walk back to that town from tonight, town_return; ported onto the lean window grids 2026-11-29)
		cols = torch.arange(W, device=centre.device)
		tx = (centre[..., 0, None] + cols - R)[:, :, None, :]  # [B, slot, 1, W]
		ty = (centre[..., 1, None] + cols - R)[:, :, :, None]  # [B, slot, W, 1]
		tz = centre[..., 2, None, None].expand(-1, -1, W, W)
		feasible = town_return(
			x, torch.arange(b, device=centre.device).repeat_interleave(HO), slot_hero.reshape(-1), ext.reshape(-1),
			x["w_move_left"][:, :HO].reshape(b * HO, W, W), x["w_turns"][:, :HO].reshape(b * HO, W, W),
			tx.expand(-1, -1, W, -1).reshape(b * HO, W, W), ty.expand(-1, -1, -1, W).reshape(b * HO, W, W), tz.reshape(b * HO, W, W),
		).reshape(b, HO, W, W, TO)
		at = (tx.expand(-1, -1, W, -1).unsqueeze(-1) == tpos[:, None, None, None, :, 0]) & (ty.expand(-1, -1, -1, W).unsqueeze(-1) == tpos[:, None, None, None, :, 1]) & (tz.unsqueeze(-1) == tpos[:, None, None, None, :, 2])  # [B, slot, W, W, TO]
		if getattr(t, "return_unthreatened_on", False):  # (return_unthreatened: no way back for a town a stronger listed rival is near)
			decision = torch.arange(b, device=centre.device).repeat_interleave(HO)
			foes = tuple(v.index_select(0, decision) for v in enemies(x, known.hero_strength))
			stronger = _feature_town_stronger_rival(x, known.hero_strength, decision, slot_hero.reshape(-1), foes).reshape(b, HO, TO)
			feasible = feasible & ~stronger[:, :, None, None, :]
		exempt = exempt + ((feasible & ~at).to(slot_savior_cost.dtype) * slot_savior_cost[:, :, None, None, :]).sum(dim=-1)  # (as the original's (at | feasible) x cost)
	gate_cost = onto_window(tpos, slot_gate, True)
	sortie = 0.0
	if getattr(t, "town_sortie_on", False):  # (town_sortie, e5 05:19: the savior's entry onto a listed foe's tile pays unit x max(p_e - p_with(S), 0) x stake in place of unit x need x stake, p_e = w x p_now without that foe + (1 - w) x p_now)
		# (lean, b1 2026-11-27: each listed foe's tile computed once a slot [B, slot, E] and put onto the window, in place of
		# every window tile against every foe [B, slot, W, W, E] and every town [.., TO]: the same values, the foes on one tile
		# as one group (the strongest of them, the others' parts excluded together))
		fpos = x["h_pos"][:, HO:]  # [B, E, 3]
		fpres = x["h_present"][:, HO:] & (x["h_owner"][:, HO:] != c.OWNER_SELF)
		same = (fpos.unsqueeze(2) == fpos.unsqueeze(1)).all(dim=-1) & fpres.unsqueeze(1) & fpres.unsqueeze(2)  # [B, E, E']: e' on e's tile
		fstr = known.hero_strength[:, HO:]
		f_str = torch.where(same, fstr.unsqueeze(1).expand_as(same.float()), torch.full_like(same.float(), -30.0)).amax(dim=-1)  # [B, E]
		mine = known.hero_strength[:, :HO].gather(1, slot_hero)  # [B, slot]
		w = torch.sigmoid(2 * (mine[:, :, None] - f_str[:, None, :]))  # [B, slot, E]
		q = st["q_now"]  # [B, TO, E']
		q_excl = torch.where(same.unsqueeze(1), torch.zeros_like(q).unsqueeze(2), q.unsqueeze(2)).amax(dim=-1)  # [B, TO, E]
		p_e = w.unsqueeze(-1) * q_excl.permute(0, 2, 1)[:, None] + (1 - w.unsqueeze(-1)) * st["p_now"][:, None, None, :]  # [B, slot, E, TO]
		is_sv = (cost_t.unsqueeze(-1) * is_savior > 0).gather(2, slot_hero.unsqueeze(1).expand(-1, TO, -1)).permute(0, 2, 1)  # [B, slot, TO]: this slot's hero the savior of T
		tile_cost = (st["unit"][:, None, None, None] * (p_e - st["best"][:, None, None, :]).clamp(min=0.0) * st["stake"][:, None, None, :] * is_sv[:, :, None, :]).sum(dim=-1)  # [B, slot, E]
		value = (per(cost_h)[:, :, None] - tile_cost) * fpres[:, None, :]  # (an absent foe: its index sends 0 nowhere useful; masked)
		fpos_listed = torch.where(fpres.unsqueeze(-1), fpos, torch.full_like(fpos, -(10**6)))  # (an absent foe never on the window)
		sortie = onto_window(fpos_listed, value, False)  # (the flat cost replaced by the entry's own on a foe's tile)
	return -per(cost_h)[:, :, None, None] + exempt - gate_cost + per(gain_h)[:, :, None, None] + sortie


def town_plan_travel(x, t, known):
	"""TRAVEL's town_plan logits [B, HO] (each hero's every area) or 0: a's cost on the savior, d's gain on the holder."""
	st = town_plan_state(x, t, known)
	if st is None:
		return 0.0
	cost_h, gain_h, _, _ = _feature_town_plan_hero(st)
	return gain_h - cost_h


def town_plan_end(x, t, known):
	"""(b) END's town_plan cost [B] (positive: subtracted from END's score at a turn decision): the savers' costs summed over the
	towns. 0 off."""
	st = town_plan_state(x, t, known)
	if st is None:
		return 0.0
	cost_t = st["unit"][:, None] * st["need"] * st["stake"]
	return cost_t.sum(dim=-1) * (x["g_kind"] == c.DecisionKind.TURN).to(cost_t.dtype)


def town_plan_gate_meeting(x, t, known):
	"""(e) at an EXCHANGE between a hero of ours standing in a town of ours (its visitor or garrison hero) whose p_now is 0.1 or
	more and a hero of ours outside it: the pair's rows (in, out) [B] and a function of the in-town hero's power after an entry
	[B, ...] -> the entry's cost [B, ...] (LOSS_SCALE x the rise in P(taken) x stake / Φ); None off or where no such meeting."""
	st = town_plan_state(x, t, known)
	if st is None or "x_heroes" not in x:
		return None
	HO, TO = c.OWN_HEROES, c.OWN_TOWNS
	pair = (x["x_heroes"] - 1).clamp(min=0).long()  # [B, 2]
	valid = (x["g_kind"] == c.DecisionKind.EXCHANGE) & (x["x_heroes"] > 0).all(dim=1)
	is_occ = ((st["vis"].unsqueeze(1) == pair.unsqueeze(-1)) & st["vis_ours"].unsqueeze(1)) | ((st["gar"].unsqueeze(1) == pair.unsqueeze(-1)) & ((st["gar"] >= 0) & (st["gar"] < HO)).unsqueeze(1))  # [B, 2, TO]
	hot = is_occ & (st["p_now"] >= 0.1).unsqueeze(1)
	in_row = hot.any(dim=-1)  # [B, 2]
	gate = valid & (in_row.sum(dim=1) == 1)
	if not bool(gate.any()):
		return None
	r_in = in_row.float().argmax(dim=1)  # [B]
	town = hot.gather(1, r_in[:, None, None].expand(-1, 1, TO)).squeeze(1).float().argmax(dim=1)  # [B]
	hero = pair.gather(1, r_in[:, None]).squeeze(1)  # [B]
	pick = lambda v: v.gather(1, town[:, None]).squeeze(1)  # noqa: E731
	is_vis = pick(st["vis"]) == hero
	other = torch.where(is_vis, pick(st["sg"]), pick(st["sv"]))  # (the other occupant's strength, very low if none)
	m, p_now, stake = pick(st["m"]), pick(st["p_now"]), pick(st["stake"])
	near = st["near"].gather(1, town[:, None, None].expand(-1, 1, st["near"].shape[-1])).squeeze(1)  # [B, E]
	theirs = st["theirs"][:, 0]  # [B, E] (reach's strengths are [B, 1, E], the same for every town: a gather by the town's slot threw at slot >= 1, e5 11-27 06:52)
	primary = x["h_primary"][:, :HO].gather(1, hero[:, None, None].expand(-1, 1, x["h_primary"].shape[-1])).squeeze(1)  # [B, 4]

	def cost(power_after):  # [B, ...] -> [B, ...]
		shape = power_after.shape
		pa = power_after.reshape(shape[0], -1)
		strength = hero_strength(primary[:, None, :].expand(-1, pa.shape[1], -1), pa)
		defence = log_add(log_add(m[:, None], other[:, None]), strength)  # [B, N]
		p_after = (near[:, None, :] * torch.sigmoid(2 * (theirs[:, None, :] - defence.unsqueeze(-1)))).amax(dim=-1)
		rise = (p_after - p_now[:, None]).clamp(min=0.0)
		return (st["unit"][:, None] * rise * stake[:, None] * gate[:, None]).reshape(shape)

	return {"gate": gate, "r_in": r_in, "hero": hero, "cost": cost}


def _feature_town_plan_multi(x, t, known):
	"""(e) MULTI's exchange rows [B, TO, N_MULTI]: the entries that leave the in-town hero weaker pay the town's rise in P(taken)
	(TAKE_BEST and TAKE_BEST_FAST: its army after from x_take_*; GIVE_ALL into the outside hero: the one creature it keeps).
	Logits (negative), 0 off or with no gate meeting; and the rows [B, 2] toward the outside hero (take_stronger's bonus is not
	paid there)."""
	TO, M, A = c.OWN_TOWNS, c.N_MULTI, c.ARMY_SLOTS
	b = x["g_day"].shape[0]
	out = torch.zeros(b, TO, M, device=x["g_day"].device)
	g = town_plan_gate_meeting(x, t, known)
	if g is None:
		return out, torch.zeros(b, 2, device=out.device)
	ones = torch.ones_like(x["x_take_creature"][..., 0, 0, 0, 0], dtype=torch.bool)
	rows = torch.arange(2, device=out.device)
	is_in = rows[None, :] == g["r_in"][:, None]  # [B, 2]
	for kind, k in ((c.MultiKind.TAKE_BEST, 0), (c.MultiKind.TAKE_BEST_FAST, 1)):
		cr = torch.where(is_in[..., None], x["x_take_creature"][:, :, k, 0], x["x_take_creature"][:, :, k, 1])  # [B, 2, A]: the in-town hero's army after, by the receiving row
		n = torch.where(is_in[..., None], x["x_take_count"][:, :, k, 0], x["x_take_count"][:, :, k, 1])
		_, power, _, _ = army(cr, n, ones[:, None].expand(-1, 2), t)
		out[:, :2, kind] = -g["cost"](power)
	HO = c.OWN_HEROES
	hero = g["hero"]
	hc = x["h_army_creature"][:, :HO].gather(1, hero[:, None, None].expand(-1, 1, A)).squeeze(1)
	hn = x["h_army_count"][:, :HO].gather(1, hero[:, None, None].expand(-1, 1, A)).squeeze(1)
	pair = (x["x_heroes"] - 1).clamp(min=0).long()
	oc = x["h_army_creature"][:, :HO].gather(1, pair.gather(1, (1 - g["r_in"])[:, None])[:, :, None].expand(-1, 1, A)).squeeze(1)
	given = bulk_moves(oc, hc)
	kept = bulk_kept(hc, hn, given, t)
	_, kept_power, _, _ = army(torch.where(kept > 0, hc, torch.full_like(hc, -1)), torch.where(kept > 0, torch.ones_like(hn), torch.zeros_like(hn)), ones, t)
	_, stay_power, _, _ = army(torch.where(given, torch.full_like(hc, -1), hc), torch.where(given, torch.zeros_like(hn), hn), ones, t)
	give_out = -g["cost"](kept_power + stay_power)  # (GIVE_ALL into the outside hero: what does not fit stays, and the kept creature)
	out[:, :2, c.MultiKind.GIVE_ALL] = torch.where(is_in, torch.zeros_like(give_out[:, None]).expand(-1, 2), give_out[:, None].expand(-1, 2))
	toward_out = (~is_in).float() * g["gate"][:, None].float()
	return out, toward_out


def _feature_town_plan_army(x, t, known):
	"""(e) ARMY's entries [B, HD, A, HD, AMOUNTS] from the in-town hero to the outside hero at a gate meeting pay the town's rise in
	P(taken) by the amount leaving (the stack's power x 1, half rounded up, one creature). Logits (negative), 0 off or with none."""
	g = town_plan_gate_meeting(x, t, known)
	if g is None:
		return 0.0
	HO, A, HD = c.OWN_HEROES, c.ARMY_SLOTS, c.N_HOLDERS
	b = x["g_day"].shape[0]
	hero = g["hero"]
	pair = (x["x_heroes"] - 1).clamp(min=0).long()
	outside = pair.gather(1, (1 - g["r_in"])[:, None]).squeeze(1)
	hc = x["h_army_creature"][:, :HO].gather(1, hero[:, None, None].expand(-1, 1, A)).squeeze(1)
	hn = x["h_army_count"][:, :HO].gather(1, hero[:, None, None].expand(-1, 1, A)).squeeze(1).clamp(min=0).float()
	unit_power = t.fight_value[vocab_index(hc, c.CREATURE_VOCAB)] * (hc >= 0)
	total = (unit_power * hn).sum(dim=-1)  # [B]
	moved = unit_power.unsqueeze(-1) * torch.stack([hn, torch.ceil(hn / 2), (hn > 0).float()], dim=-1)  # [B, A, AMOUNTS]
	cost = g["cost"]((total[:, None, None] - moved).clamp(min=0.0))  # [B, A, AMOUNTS]
	out = torch.zeros(b, HD, A, HD, moved.shape[-1], device=cost.device, dtype=cost.dtype)
	sel = (torch.arange(HD, device=cost.device)[None, :, None] == hero[:, None, None]) & (torch.arange(HD, device=cost.device)[None, None, :] == outside[:, None, None])  # [B, HD, HD]
	return -sel.to(cost.dtype)[:, :, None, :, None] * cost[:, None, :, None, :]
