"""The campaign model: one network for every adventure-map decision (constants.py, schema.py).

The forward pass, in order (CampaignModel.forward):
1. make_custom_features (CustomFeatures, features.py): every hand-made feature, from the raw inputs and the game's
   tables: our empire's value Φ, army strengths and worth, each window tile's value (the object we may take there + the
   expected return of the fight stepping there starts + the worth of the land it reveals, in gold) with its danger,
   our towns' danger, each TRAVEL area's value discounted by the days to it. Each fixed prior has a few learnable
   parameters that start at Nullkiller2's value, stay within a sane range and are pulled back to it by weight decay.
2. Tokens: the global state (with Φ and the question asked, if any), the heroes, the towns, the other army of a
   garrison dialog and the options of a question. Each of our heroes' windows (the map around it, 33 x 33 tiles) is
   read by convolutions and joins its hero's token; the whole map (MapEncoder: blocks with every object we see,
   convolutions down to 9 x 9 blocks) is read by each hero by direction and distance (MapReader) and summarised into
   the global token.
3. A few self-attention blocks over the tokens, with a bias by the heroes' and towns' distances in tiles (PairBias).
4. The heads: each action table scored from the tokens it is about; MOVE's tiles and TRAVEL's areas also get their
   priors and features; the action types see what MOVE and TRAVEL offer; the value heads see Φ.

Counts are what a human sees (the user, 2026-10-27: Nullkiller2's exact counts are cheating): wandering monsters,
other players' armies and the monsters of a question are VCMI's quantity ids (few, several, pack, ...) unless VCMI
shows them exactly (Visions, a detailed view); the graph turns a quantity id into a typical count. Quantities enter
scale-free: x / (x + c) at a few scales c, fractions, log-ratios; every distance is in tiles, so one model serves every
map size.
"""
import functools
from typing import NamedTuple
import math
import os

import torch
from torch import nn
from torch.nn import functional as F

from battle_model.device import constant
from battle_model.features import scales
from battle_model.layers import ActionScore, Block, masked_log_softmax, small_embedding, vocab_index, zero_output

from . import constants as c
from . import features as ft
from . import priors
from .schema import HEADS, INPUTS, OUTPUTS

HO, TO, A, W, HD = c.OWN_HEROES, c.OWN_TOWNS, c.ARMY_SLOTS, c.WINDOW, c.N_HOLDERS
MO, G, L, TG = c.MAP_OBJECTS, c.MAP_GRID, c.MAP_LEVELS, c.TRAVEL_GRID
COARSE = G // 4  # the map encoder's coarsest blocks per side (9)
# Each prior parameter's effect per unit of its weight (features.bounded). Adam moves a weight about lr a step whatever
# its gradient's size: joint1's campaign took 19,233 steps in 9.5 hours, so at 1e-4 a plain weight could move ~1.9 in
# the whole run if every step agreed, a few tenths under noise: a gain that must reach x5 could not. At 10 a log-gain
# moves ~1e-3 a step: x5 in ~1,600 consistent steps, ~50 minutes of joint1's updates. (In effect a 10x rate on these
# few scalars; the KL control still bounds every update.)
CORRECTION_STEP = 10.0
MAX_LOG_GAIN = math.log(5.0)  # the gains stay within 1/5..5 times their prior
EXPLORE_GOLD = 600.0  # Nullkiller2's score for an exploring step (600 / its explore priority, 1 at best): a sight of new land
HERO_HIRE_COST = 2500.0  # game_values.HERO_HIRE_COST: a lost hero's replacement
# A town's defence (Nullkiller2, FuzzyHelper::evaluateDanger): a garrisoned town's strength plus this much for its fort
# level (none, fort, citadel, castle): its walls, towers and moat
FORT_STRENGTH = (0.0, 0.0, 4000.0, 10000.0)
# What taking a town we see adds to Φ at least (empire.py): its village hall and fort buildings at cost (the others are
# unseen), and the village hall's income for income_days
VILLAGE_HALL, FORT_BUILDINGS, VILLAGE_HALL_INCOME = 10, (7, 8, 9), 500.0
DWELLINGS, UPGRADED_DWELLINGS = 30, 37  # VCMI's building ids of the level 1 dwelling, and of its upgrade
# A guard we cannot see (it stands in fog), in a window that shows no wandering monster: its log strength ratio (ours over
# theirs), an e-fold stronger than us (features.hopeless's onset). Where the window shows some, it is the worst of theirs
UNSEEN_GUARD_RATIO = -1.0
ARTIFACT_OBJECT = 5
PRIMARY_SITES = {41: 8, 4: 2, 23: 1, 32: 1, 51: 1, 61: 1, 47: 1, 107: 1}  # (spec PS) object id -> the primary points a visit gives, vcmi/config/objects/rewardableOncePerHero.json: Library of Enlightenment 8 (its level limiter through m_empty), Arena 2 (one of two stats), Marletto Tower, Garden of Revelation, Mercenary Camp, Star Axis 1, School of Magic and School of War 1 (for 1,000 gold)
PRIMARY_SITE_COST = {47: 1000.0, 107: 1000.0}  # (spec PS) the schools' gold price  # (Obj::ARTIFACT: a map artifact, its subtype the artifact's id)
PRIOR_SUBTYPES = 16  # subtypes 0..15 of an object may have a prior of their own (object_values.csv, bank_guards.csv)

GLOBAL_FEATURES = 7 + 4 + 3 + 3 * c.N_RESOURCES + 3 * c.N_RESOURCES + 3 + 1 + 3 + 1 + 3 + 2 + 2 * c.N_TAVERN + 3 + 3 + 1
PHI_FEATURES = len(ft.PHI_SCALES) + len(ft.PHI_PARTS)
HERO_FEATURES = 3 + 1 + 3 * c.N_PRIMARY + 2 + 1 + 3 + 1 + 1 + 1 + 3 + 1 + 6 + 1 + 3
TOWN_FEATURES = 3 + 4 + 1 + 3 + 2 + 1
OPTION_FEATURES = 3 + 3 + 1
RECRUIT_FIT = 5  # (CustomFeatures.recruit_fit: what buying a creature does to the hero's army)
QUESTION_FEATURES = 6 + 3 + 2 + RECRUIT_FIT  # (v2's option_knowledge: a question's fight on the option that fights, its join on the one that takes, the two flags; a purchase's fit)
MOVE_FEATURES = ("value", "object", "fight", "loss", "win", "explore", "danger", "defend", "move_left", "enemy", "behind", "home", "under_threat", "to_main")
CELL_FEATURES = c.N_TILE_FLAGS + 3 + 2 + 4 + 3 + 1 + len(MOVE_FEATURES)
OBJECT_FEATURES = 7 + 3 + 1
BLOCK_FEATURES = c.N_GRID_COUNTS + 2 * c.N_OBJECT_CLASSES + 2  # the tile counts, the object classes (2 scales), the block's size (2 scales)
TYPE_SUMMARY = 4  # what MOVE and TRAVEL offer, for the type head's learned part
HIRE_FEATURES = 4  # what a hire brings (features.tavern_worth at 3 scales, features.hire_gain), for the hire table's learned part


def game_tables():
	"""The game's tables the features need, as tensors (zeros or ones where the vocab is missing): per creature its fight
	value, gold cost, u (what one for hire is worth, empire.py), hit points, weekly growth and best upgrade; the resource
	prices; each faction's buildings' worth (empire.py), cost, daily income over the building it replaces, and a
	dwelling's creature (and, upgraded, the creature it upgrades); the artifacts' prices; the experience each level needs;
	each spell's worth in a spellbook, and whether each creature's luck and morale count in battle (empire.py)."""
	from game_values import RESOURCE_PRICES

	tables = {
		"fight_value": torch.ones(c.CREATURE_VOCAB + 1),
		"creature_ai_value": torch.zeros(c.CREATURE_VOCAB + 1),  # (VCMI's AI value: a stack's power, CStackInstance::getPower, is it x its count)
		"creature_cost": torch.zeros(c.CREATURE_VOCAB + 1),
		"creature_unit_cost": torch.zeros(c.CREATURE_VOCAB + 1),  # (its unupgraded form's cost: u at ALPHA 1, features.creature_unit)
		"creature_unit_cost_own": torch.zeros(c.CREATURE_VOCAB + 1),  # (its own form's: u at ALPHA 1 under the upgrade rule, empire_unit_own)
		"creature_health": torch.zeros(c.CREATURE_VOCAB + 1),
		"creature_attack": torch.zeros(c.CREATURE_VOCAB + 1),
		"creature_defense": torch.zeros(c.CREATURE_VOCAB + 1),
		"creature_damage": torch.zeros(c.CREATURE_VOCAB + 1),  # (its average damage a hit: min and max's mean)
		"creature_resources": torch.zeros(c.CREATURE_VOCAB + 1, len(RESOURCE_PRICES)),  # (its recruit cost, each resource)
		"resource_price": torch.tensor([float(v) for v in RESOURCE_PRICES.values()]),
		"building_value_base": torch.zeros(c.FACTION_VOCAB + 1, c.N_BUILDINGS),  # (at ALPHA 0; features.building_value)
		"building_unit_growth": torch.zeros(c.FACTION_VOCAB + 1, c.N_BUILDINGS),  # (a dwelling's week of u at ALPHA 1)
		"artifact_price": torch.zeros(c.ARTIFACT_VOCAB + 1),
		"level_experience": torch.tensor([0.0, 1000.0]),
		"creature_growth": torch.zeros(c.CREATURE_VOCAB + 1),
		"creature_upgrade": torch.full((c.CREATURE_VOCAB + 1,), -1, dtype=torch.long),
		"building_cost": torch.zeros(c.FACTION_VOCAB + 1, c.N_BUILDINGS),
		"building_income": torch.zeros(c.FACTION_VOCAB + 1, c.N_BUILDINGS),
		"dwelling_creature": torch.full((c.FACTION_VOCAB + 1, c.N_BUILDINGS), -1, dtype=torch.long),
		"dwelling_base": torch.full((c.FACTION_VOCAB + 1, c.N_BUILDINGS), -1, dtype=torch.long),
		"building_requires": torch.zeros(c.FACTION_VOCAB + 1, c.N_BUILDINGS, c.N_BUILDINGS, dtype=torch.bool),  # (building, a building it needs: vocab.building_requires)
		"horde_level": torch.full((c.FACTION_VOCAB + 1, c.N_BUILDINGS), -1, dtype=torch.long),
		"building_exists": torch.zeros(c.FACTION_VOCAB + 1, c.N_BUILDINGS, dtype=torch.bool),  # (the faction has it: the stock thresholds' startable)  # (a horde building: the level index it adds growth to)
		"building_family": torch.zeros(c.FACTION_VOCAB + 1, c.N_BUILDINGS, c.N_BUILDINGS, dtype=torch.bool),  # (two buildings of one upgrade chain: vocab's "upgrade", transitively)
		"building_resources": torch.zeros(c.FACTION_VOCAB + 1, c.N_BUILDINGS, len(RESOURCE_PRICES)),
		"spell_value": torch.zeros(c.N_SPELLS),
		"creature_luck": torch.zeros(c.CREATURE_VOCAB + 1),
		"creature_morale": torch.zeros(c.CREATURE_VOCAB + 1),
		"creature_faction": torch.full((c.CREATURE_VOCAB + 1,), -1, dtype=torch.long),  # (its faction's id; neutral's its own)
		"artifact_primary": torch.zeros(c.ARTIFACT_VOCAB + 1, c.N_PRIMARY),  # (what it adds to its hero's primary skills)
		"artifact_slot": torch.full((c.ARTIFACT_VOCAB + 1,), -1, dtype=torch.long),  # (the first worn slot it fits)
		"artifact_slots": torch.zeros((c.ARTIFACT_VOCAB + 1, c.N_WORN_SLOTS), dtype=torch.bool),  # (every worn slot it fits: bundle 60)
		"artifact_combination": torch.full((c.ARTIFACT_VOCAB + 1,), -1, dtype=torch.long),  # (the combination it is a part of)
		"creature_undead": torch.zeros(c.CREATURE_VOCAB + 1),
		"creature_speed": torch.zeros(c.CREATURE_VOCAB + 1),  # (its speed: the army's slowest sets its hero's movement)
	}
	try:
		from .empire import EmpireConfig, _unit, building_value
		from game_values import resources_value

		from .vocab import NO_LUCK, NO_MORALE, artifact_prices, building_requires, buildings, creature_cost, creatures, experience_table, feels, horde_levels, raw, spell_levels, town_creatures

		faction_ids = {row["key"]: row["id"] for row in raw()["factions"]}

		for creature_id, row in creatures().items():
			if 0 <= creature_id < c.CREATURE_VOCAB:
				tables["fight_value"][creature_id] = float(max(row.get("fight_value", 1), 1))
				tables["creature_ai_value"][creature_id] = float(row.get("ai_value", 0))
				tables["creature_cost"][creature_id] = float(creature_cost(creature_id))
				tables["creature_unit_cost"][creature_id] = float(_unit(creature_id, EmpireConfig(alpha=1.0, unit_own_form=False)))
				tables["creature_unit_cost_own"][creature_id] = float(_unit(creature_id, EmpireConfig(alpha=1.0, unit_own_form=True)))
				tables["creature_health"][creature_id] = float(row.get("hit_points", 0))
				tables["creature_attack"][creature_id] = float(row.get("attack", 0))
				tables["creature_defense"][creature_id] = float(row.get("defense", 0))
				tables["creature_damage"][creature_id] = 0.5 * float(row.get("damage_min", 0) + row.get("damage_max", 0))
				for k, name in enumerate(RESOURCE_PRICES):
					tables["creature_resources"][creature_id, k] = float(row.get("cost", {}).get(name, 0))
				tables["creature_growth"][creature_id] = float(row.get("growth", 0))
				tables["creature_luck"][creature_id] = float(feels(creature_id, NO_LUCK))
				tables["creature_morale"][creature_id] = float(feels(creature_id, NO_MORALE))
				tables["creature_faction"][creature_id] = faction_ids.get(row.get("faction"), -1)
				tables["creature_undead"][creature_id] = float("UNDEAD" in row.get("abilities", []))
				tables["creature_speed"][creature_id] = float(row.get("speed", 0))
		for spell, level in spell_levels().items():
			if 0 <= spell < c.N_SPELLS:
				tables["spell_value"][spell] = EmpireConfig().spell_level * level
		by_key = {row["key"]: creature_id for creature_id, row in creatures().items()}
		for creature_id, row in creatures().items():  # the upgrade worth the most (Nullkiller2's makePossibleUpgrades)
			ups = [by_key[k] for k in row.get("upgrades", []) if k in by_key and by_key[k] != creature_id and by_key[k] < c.CREATURE_VOCAB]
			if ups and 0 <= creature_id < c.CREATURE_VOCAB:
				tables["creature_upgrade"][creature_id] = max(ups, key=lambda u: creatures()[u].get("fight_value", 0))
		rows = buildings()
		for faction, building in buildings():
			if 0 <= faction < c.FACTION_VOCAB and 0 <= building < c.N_BUILDINGS:
				tables["building_exists"][faction, building] = True
				tables["building_value_base"][faction, building] = building_value(faction, building, EmpireConfig(alpha=0.0))
				tables["building_unit_growth"][faction, building] = building_value(faction, building, EmpireConfig(alpha=0.0)) - building_value(faction, building, EmpireConfig(alpha=1.0))
				row = rows[(faction, building)]
				replaced = rows.get((faction, row.get("upgrade", -1)), {})
				tables["building_cost"][faction, building] = float(resources_value(row.get("cost") or {}))
				for r, name in enumerate(RESOURCE_PRICES):
					tables["building_resources"][faction, building, r] = float((row.get("cost") or {}).get(name, 0))
				tables["building_income"][faction, building] = float(resources_value(row.get("produce") or {}) - resources_value(replaced.get("produce") or {}))
		for (faction, building), needs in building_requires().items():
			if 0 <= faction < c.FACTION_VOCAB and 0 <= building < c.N_BUILDINGS:
				for need in needs:
					if 0 <= need < c.N_BUILDINGS:
						tables["building_requires"][faction, building, need] = True
		def root(faction, building, seen=()):
			base = rows_by.get((faction, building), {}).get("upgrade", -1)
			return building if base is None or base < 0 or base in seen else root(faction, base, seen + (building,))

		rows_by = buildings()
		for (faction, building) in rows_by:
			for (other_faction, other) in rows_by:
				if other_faction == faction and 0 <= faction < c.FACTION_VOCAB and 0 <= building < c.N_BUILDINGS and 0 <= other < c.N_BUILDINGS:
					tables["building_family"][faction, building, other] = root(faction, building) == root(faction, other)
		for (faction, building), level in horde_levels().items():
			if 0 <= faction < c.FACTION_VOCAB and 0 <= building < c.N_BUILDINGS:
				tables["horde_level"][faction, building] = level
		for faction, levels in town_creatures().items():  # dwellings: level 1..7 at DWELLINGS, upgraded at UPGRADED_DWELLINGS
			for level, forms in enumerate(levels[: c.N_LEVELS]):
				if 0 <= faction < c.FACTION_VOCAB and forms:
					tables["dwelling_creature"][faction, DWELLINGS + level] = forms[0]
					if len(forms) > 1:
						tables["dwelling_creature"][faction, UPGRADED_DWELLINGS + level] = forms[1]
						tables["dwelling_base"][faction, UPGRADED_DWELLINGS + level] = forms[0]
		for artifact, price in artifact_prices().items():
			if 0 <= artifact < c.ARTIFACT_VOCAB:
				tables["artifact_price"][artifact] = float(price)
		for row in raw()["artifacts"]:
			artifact = row.get("id", -1)
			if 0 <= artifact < c.ARTIFACT_VOCAB:
				tables["artifact_primary"][artifact] = torch.tensor([float(v) for v in (row.get("primary") or [0] * c.N_PRIMARY)[: c.N_PRIMARY]])
				slots = [s for s in row.get("slots", []) if 0 <= s < c.N_WORN_SLOTS]
				if slots:
					tables["artifact_slot"][artifact] = slots[0]
					tables["artifact_slots"][artifact, slots] = True
				for part in row.get("parts", []):
					if 0 <= part < c.ARTIFACT_VOCAB:
						tables["artifact_combination"][part] = artifact
		tables["level_experience"] = torch.tensor([float(v) for v in experience_table()])
	except (ImportError, FileNotFoundError):
		pass
	return tables


def build_bias_start():
	"""[FACTION_VOCAB + 1, N_BUILDINGS]: each faction's own building's starting bias (priors/build_bias.csv: faction,
	building, bias; 0 where no row)."""
	import csv
	from pathlib import Path

	start = torch.zeros(c.FACTION_VOCAB + 1, c.N_BUILDINGS)
	path = Path(__file__).resolve().parent / "priors" / "build_bias.csv"
	if path.exists():
		for row in csv.DictReader(line for line in path.open() if not line.startswith("#")):
			faction, building = int(row["faction"]), int(row["building"])
			if 0 <= faction < c.FACTION_VOCAB and 0 <= building < c.N_BUILDINGS:
				start[faction, building] = float(row["bias"])
	return start


def flat_log_softmax(logits, mask):
	"""masked_log_softmax over all but the batch axis, in the table's shape."""
	shape = logits.shape
	return masked_log_softmax(logits.reshape(shape[0], -1), mask.reshape(shape[0], -1)).reshape(shape)


def dense(values, windows, n, b):
	"""[K, ...] per window -> [B, HO, ...]: each window at its hero's slot, zeros where no hero."""
	shape = tuple(values.shape[1:])
	return values.new_zeros((b * HO,) + shape).index_copy(0, windows[:n], values[:n]).reshape((b, HO) + shape)


class Features(dict):
	"""make_custom_features' results by name (f.name)."""

	__getattr__ = dict.__getitem__
	__setattr__ = dict.__setitem__


# The start-policy switches (each a features.<name>_on the priors read) and their presets (config.prior_preset). Their
# values live in CustomFeatures.switches, a bool buffer the weights carry (e5 for the user, 2026-11-23 12:5x: every served
# name and the training forward read the same preset), synced to the _on attributes at every load
PRESETS = {
	"h5": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True},  # (the user via e5, 2026-11-23 12:1x: the plain charge, scale starting at 15; the stored H5 games were at 10)
	"h6": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_city_only": True, "hall_delay": True},  # (arm N + the hall delay's views (zero-start, learned; its HIRE charge off): e5 for the user 2026-11-23 21:23)
	"h6c": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "hall_delay": True},  # (arm NC: h6 with the hall path past the City Hall, the Capitol's chain included)
	"h6co": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "hall_delay": True, "opening_order": True},  # (h6c + the day-1 opening's order, e5 for the user 2026-11-24 10:06: the policy stage's start with campaign.opening)
	"h6cou": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "hall_delay": True, "opening_order": True, "pause_past_city": True},  # (arm U, the user 2026-11-26 13:5x via e5: h6co + the pause past the City Hall at a share; Mac arms tree only)
	"h6coub": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "hall_delay": True, "opening_order": True, "pause_past_city": True, "pause_build_only": True},  # (arm EB, e5's, 2026-11-26 14:33: U's pause past the City Hall on BUILD's off-path entries only, RECRUIT's offer as the base's; Mac arms tree only)
	"h6coues": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "hall_delay": True, "opening_order": True, "pause_past_city": True, "pause_build_only": True, "hall_save": True, "save_past_city": True},  # (arm ES, e5's, 2026-11-26 16:21: EB + the town's daily save past the City Hall (batch 2's save entry, save_day_cost x days to afford); save_blocks_recruit off: the town still recruits; Mac arms tree only)
	"h6cof1": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "hall_delay": True, "opening_order": True, "plain_frontier_own": True},  # (arm F1, e5's, 2026-11-26 21:32: h6co with the frontier tiles out of the plain group, each its own logit; Mac arms tree only)
	"h6cof2": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "hall_delay": True, "opening_order": True, "plain_frontier_group": True},  # (arm F2, e5's: h6co with the frontier tiles their own group; Mac arms tree only)
	"h6cot": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "hall_delay": True, "opening_order": True, "take_stronger": True},  # (arm T, e5's, 2026-11-26 21:43: h6co + G1's take into the stronger at an exchange; no bring_army; Mac arms tree only)
	"h6cof1t": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "hall_delay": True, "opening_order": True, "plain_frontier_own": True, "take_stronger": True},  # (arm F1T, e5's: F1 + take_stronger; Mac arms tree only)
	"h6cotb2": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "hall_delay": True, "opening_order": True, "take_stronger": True, "take_best_only": True, "bring_army": True, "bring_two": True},  # (arm B2, e5's, 2026-11-27 03:36/03:42: h6cot with take_stronger's gain off TAKE_BEST_FAST (take_best_only) + G2's bring_army at bring_two's weight 0..4 from 2, 11-24's NCG2 on h6co; Mac arms tree only)
	"h6cotb3": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "hall_delay": True, "opening_order": True, "take_stronger": True, "take_best_only": True, "bring_army": True, "bring_two": True, "pair_plain": True, "bring_fits": True},  # (arm B3, e5's, 2026-11-27 03:42: B2 + pair_plain + bring_fits; Mac arms tree only)
	"h6cotb3d1": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "hall_delay": True, "opening_order": True, "take_stronger": True, "take_best_only": True, "bring_army": True, "bring_two": True, "pair_plain": True, "bring_fits": True, "leave_behind": True, "first_day_free": True},  # (arm D1, e5's, 2026-11-27 03:47: B3 + leave_behind + first_day_free; Mac arms tree only)
	"h6cotb3d2": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "hall_delay": True, "opening_order": True, "take_stronger": True, "take_best_only": True, "bring_army": True, "bring_two": True, "pair_plain": True, "bring_fits": True, "leave_behind": True, "first_day_free": True, "main_keeps": True},  # (arm D2, e5's, 2026-11-27 03:53: D1 + main_keeps; Mac arms tree only)
	"h6cotb3d2f": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "hall_delay": True, "opening_order": True, "take_stronger": True, "take_best_only": True, "bring_army": True, "bring_two": True, "pair_plain": True, "bring_fits": True, "leave_behind": True, "first_day_free": True, "main_keeps": True, "plain_frontier_own": True},  # (arm C, e5's, 2026-11-27 03:53: D2 + plain_frontier_own (F1); Mac arms tree only)
	"h6cotb3d2fh": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "hall_delay": True, "opening_order": True, "take_stronger": True, "take_best_only": True, "bring_army": True, "bring_two": True, "pair_plain": True, "bring_fits": True, "leave_behind": True, "first_day_free": True, "main_keeps": True, "plain_frontier_own": True, "hall_delay_charge": True},  # (C + PH, e5 05:56: the second set's arm if CNPS is stopped; Mac arms tree only)
	"h6col": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "hall_delay": True, "opening_order": True, "bring_army": True, "bring_two": True, "pair_plain": True, "bring_fits": True, "leave_behind": True, "first_day_free": True, "plain_frontier_own": True, "top_army": True},  # (arm L, e5's, 2026-11-27 04:02: C with take_stronger, take_best_only and main_keeps replaced by top_army; Mac arms tree only)
	"h6coph": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "hall_delay": True, "opening_order": True, "hall_delay_charge": True},  # (arm PH, e5 for the user 2026-11-27 04:23: h6co + the hall's alternative cost on a hire (hall_delay_charge), never on day 1, never with no hero of ours; Mac arms tree only)
	"h6cophs": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "hall_delay": True, "opening_order": True, "hall_delay_charge": True, "hall_save": True, "save_blocks_recruit": True, "first_day_free": True},  # (e5 05:28, K's replay case (c): PH + the save before the City Hall too (save_past_city off) closing RECRUIT, day 1 free; Mac arms tree only)
	"h6con": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "hall_delay": True, "opening_order": True, "loss_linear": True},  # (arm N, e5 for the user 2026-11-27 04:45: h6co + loss_linear, the user's rule of 11-23 on MOVE's and TRAVEL's net losses; Mac arms tree only)
	"h6conp": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "hall_delay": True, "opening_order": True, "loss_linear": True, "town_plan": True},  # (arm h6conp, e5 for the user 2026-11-27 04:49: N + town_plan; not in a chain until e5 decides; Mac arms tree only)
	"h6cons": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "hall_delay": True, "opening_order": True, "loss_linear": True, "town_sortie": True},  # (N + town_sortie, e5 05:19, for the sortie replay; Mac arms tree only)
	"h6conps": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "hall_delay": True, "opening_order": True, "loss_linear": True, "town_plan": True, "town_sortie": True},  # (N + town_plan + town_sortie, e5 05:19, for the sortie replay; Mac arms tree only)
	"h6cotb3d2fn": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "hall_delay": True, "opening_order": True, "take_stronger": True, "take_best_only": True, "bring_army": True, "bring_two": True, "pair_plain": True, "bring_fits": True, "leave_behind": True, "first_day_free": True, "main_keeps": True, "plain_frontier_own": True, "loss_linear": True},  # (C + N, e5 for the user 2026-11-27 05:09: C with loss_linear; replays first; Mac arms tree only)
	"h6cotb3d2fns": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "hall_delay": True, "opening_order": True, "take_stronger": True, "take_best_only": True, "bring_army": True, "bring_two": True, "pair_plain": True, "bring_fits": True, "leave_behind": True, "first_day_free": True, "main_keeps": True, "plain_frontier_own": True, "loss_linear": True, "town_sortie": True},  # (C + N + town_sortie, e5 05:19, for the sortie replay; Mac arms tree only)
	"h6cotb3d2fnp": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "hall_delay": True, "opening_order": True, "take_stronger": True, "take_best_only": True, "bring_army": True, "bring_two": True, "pair_plain": True, "bring_fits": True, "leave_behind": True, "first_day_free": True, "main_keeps": True, "plain_frontier_own": True, "loss_linear": True, "town_plan": True},  # (C + N + town_plan, e5 05:09; replays first; Mac arms tree only)
	"h6cotb3d2fnps": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "hall_delay": True, "opening_order": True, "take_stronger": True, "take_best_only": True, "bring_army": True, "bring_two": True, "pair_plain": True, "bring_fits": True, "leave_behind": True, "first_day_free": True, "main_keeps": True, "plain_frontier_own": True, "loss_linear": True, "town_plan": True, "town_sortie": True},  # (C + N + town_plan + town_sortie, e5 for the user 2026-11-27 05:19; Mac arms tree only)
	"h6cotb3d2fnpsh": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "hall_delay": True, "opening_order": True, "take_stronger": True, "take_best_only": True, "bring_army": True, "bring_two": True, "pair_plain": True, "bring_fits": True, "leave_behind": True, "first_day_free": True, "main_keeps": True, "plain_frontier_own": True, "loss_linear": True, "town_plan": True, "town_sortie": True, "hall_delay_charge": True},  # (e5 05:36: C + N + town_plan + town_sortie + PH's hire charge, ready for the second map set against base2; Mac arms tree only)
	"h6cok": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "hall_delay": True, "opening_order": True, "take_stronger": True, "take_best_only": True, "bring_army": True, "bring_two": True, "pair_plain": True, "bring_fits": True, "leave_behind": True, "first_day_free": True, "main_keeps": True, "plain_frontier_own": True, "loss_linear": True, "town_plan": True, "town_sortie": True, "hall_delay_charge": True, "pause_past_city": True, "hall_save": True, "save_past_city": True, "save_blocks_recruit": True, "capitol_need": True, "save_gate": True},  # (arm K, e5's, labelled his, 2026-11-27 05:23/05:26: C + N + town_plan + town_sortie + PH's hire charge + U's pause past the City Hall (on RECRUIT and off-path BUILD: not pause_build_only) + ES's save past the City Hall closing RECRUIT + the Capitol's whole path as the need + the save masked at town_danger >= 0.5; Mac arms tree only)
	"h6cok2": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "hall_delay": True, "opening_order": True, "take_stronger": True, "take_best_only": True, "bring_army": True, "bring_two": True, "pair_plain": True, "bring_fits": True, "leave_behind": True, "first_day_free": True, "main_keeps": True, "plain_frontier_own": True, "loss_linear": True, "town_plan": True, "town_sortie": True, "hall_delay_charge": True, "pause_past_city": True, "hall_save": True, "save_past_city": True, "save_blocks_recruit": True, "capitol_need": True, "save_gate": True, "pause_per_town": True, "hire_danger_free": True},  # (arm K2, e5's, 2026-11-27 06:11: K + pause_per_town + hire_danger_free; Mac arms tree only)
	"h6cok2fm": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "hall_delay": True, "opening_order": True, "take_stronger": True, "take_best_only": True, "bring_army": True, "bring_two": True, "pair_plain": True, "bring_fits": True, "leave_behind": True, "first_day_free": True, "main_keeps": True, "plain_frontier_own": True, "loss_linear": True, "town_plan": True, "town_sortie": True, "hall_delay_charge": True, "pause_past_city": True, "hall_save": True, "save_past_city": True, "save_blocks_recruit": True, "capitol_need": True, "save_gate": True, "pause_per_town": True, "hire_danger_free": True, "fight_measured": True},  # (arm FM, e5 07:03 / 08:07: h6cok2 + fight_measured; Mac arms tree only)
	"h6cok3": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "hall_delay": True, "opening_order": True, "take_stronger": True, "take_best_only": True, "bring_army": True, "bring_two": True, "pair_plain": True, "bring_fits": True, "leave_behind": True, "first_day_free": True, "main_keeps": True, "plain_frontier_own": True, "loss_linear": True, "town_plan": True, "town_sortie": True, "hall_delay_charge": True, "pause_past_city": True, "hall_save": True, "save_blocks_recruit": True, "capitol_need": True, "save_gate": True, "pause_per_town": True, "hire_danger_free": True},  # (arm K3, e5's, 2026-11-27 06:17: K2 with save_past_city off, the save before the City Hall too; with ALPHA_MAP_SAVE_FIRST on in its arm; Mac arms tree only)
	"h6cok3mn": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "hall_delay": True, "opening_order": True, "take_stronger": True, "take_best_only": True, "bring_army": True, "bring_two": True, "pair_plain": True, "bring_fits": True, "leave_behind": True, "first_day_free": True, "main_keeps": True, "plain_frontier_own": True, "loss_linear": True, "town_plan": True, "town_sortie": True, "hall_delay_charge": True, "pause_past_city": True, "hall_save": True, "save_blocks_recruit": True, "capitol_need": True, "save_gate": True, "pause_per_town": True, "hire_danger_free": True, "meet_no_night": True},  # (arm MN, e5 2026-11-28 12:2x: h6cok3 + meet_no_night, its own arm on K3; Mac arms tree only)
	"h6cok3fm": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "hall_delay": True, "opening_order": True, "take_stronger": True, "take_best_only": True, "bring_army": True, "bring_two": True, "pair_plain": True, "bring_fits": True, "leave_behind": True, "first_day_free": True, "main_keeps": True, "plain_frontier_own": True, "loss_linear": True, "town_plan": True, "town_sortie": True, "hall_delay_charge": True, "pause_past_city": True, "hall_save": True, "save_blocks_recruit": True, "capitol_need": True, "save_gate": True, "pause_per_town": True, "hire_danger_free": True, "fight_measured": True},  # (arm FM, e5 07:03 / 08:07: h6cok3 + fight_measured; Mac arms tree only)
	"h6cok3ft": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "hall_delay": True, "opening_order": True, "take_stronger": True, "take_best_only": True, "bring_army": True, "bring_two": True, "pair_plain": True, "bring_fits": True, "leave_behind": True, "first_day_free": True, "main_keeps": True, "plain_frontier_own": True, "loss_linear": True, "town_plan": True, "town_sortie": True, "hall_delay_charge": True, "pause_past_city": True, "hall_save": True, "save_blocks_recruit": True, "capitol_need": True, "save_gate": True, "pause_per_town": True, "hire_danger_free": True, "far_town": True},  # (arm FT, e5 for the user 2026-11-27 16:13: h6cok3 + far_town, with ALPHA_MAP_SAVE_FIRST and ALPHA_MAP_FAR_TOWN on in its arm; Mac arms tree only)
	"h6cok3ftg": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "hall_delay": True, "opening_order": True, "take_stronger": True, "take_best_only": True, "bring_army": True, "bring_two": True, "pair_plain": True, "bring_fits": True, "leave_behind": True, "first_day_free": True, "main_keeps": True, "plain_frontier_own": True, "loss_linear": True, "town_plan": True, "town_sortie": True, "hall_delay_charge": True, "pause_past_city": True, "hall_save": True, "save_blocks_recruit": True, "capitol_need": True, "save_gate": True, "pause_per_town": True, "hire_danger_free": True, "far_town": True, "far_guard": True},  # (arm LS, e5 for the user 2026-11-28: h6cok3ft + far_guard, with ALPHA_MAP_SAVE_FIRST, ALPHA_MAP_FAR_TOWN and ALPHA_MAP_LAST_SEEN on in its arm; Mac arms tree only)
	"h6cok3ftgt": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "hall_delay": True, "opening_order": True, "take_stronger": True, "take_best_only": True, "bring_army": True, "bring_two": True, "pair_plain": True, "bring_fits": True, "leave_behind": True, "first_day_free": True, "main_keeps": True, "plain_frontier_own": True, "loss_linear": True, "town_plan": True, "town_sortie": True, "hall_delay_charge": True, "pause_past_city": True, "hall_save": True, "save_blocks_recruit": True, "capitol_need": True, "save_gate": True, "pause_per_town": True, "hire_danger_free": True, "far_town": True, "far_guard": True, "far_travel": True},  # (arm LS, e5 for the user 2026-11-28 10:09: h6cok3ftg with far_guard's reach rule + far_travel; ALPHA_MAP_SAVE_FIRST, ALPHA_MAP_FAR_TOWN and ALPHA_MAP_LAST_SEEN on in its arm; Mac arms tree only)
	"h6cok3ftgtp": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "hall_delay": True, "opening_order": True, "take_stronger": True, "take_best_only": True, "bring_army": True, "bring_two": True, "pair_plain": True, "bring_fits": True, "leave_behind": True, "first_day_free": True, "main_keeps": True, "plain_frontier_own": True, "loss_linear": True, "town_plan": True, "town_sortie": True, "hall_delay_charge": True, "pause_past_city": True, "hall_save": True, "save_blocks_recruit": True, "capitol_need": True, "save_gate": True, "pause_per_town": True, "hire_danger_free": True, "far_town": True, "far_guard": True, "far_travel": True, "primary_sites": True},  # (spec PS, e5 for the user 2026-11-29: the run's h6cok3ftgt + a primary site at what its points add to this hero)
	"h6cok3ftgtdu": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "hall_delay": True, "opening_order": True, "take_stronger": True, "take_best_only": True, "bring_army": True, "bring_two": True, "pair_plain": True, "bring_fits": True, "leave_behind": True, "first_day_free": True, "main_keeps": True, "plain_frontier_own": True, "loss_linear": True, "town_plan": True, "town_sortie": True, "hall_delay_charge": True, "pause_past_city": True, "hall_save": True, "save_blocks_recruit": True, "capitol_need": True, "save_gate": True, "pause_per_town": True, "hire_danger_free": True, "far_town": True, "far_guard": True, "far_travel": True, "day_return": True, "return_unthreatened": True},  # (spec DR, e5 for the user 2026-11-29: the run's h6cok3ftgt + day_return (11-27) + no way back for a town a stronger listed rival is near)
	"h6cok3ftgtpdu": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "hall_delay": True, "opening_order": True, "take_stronger": True, "take_best_only": True, "bring_army": True, "bring_two": True, "pair_plain": True, "bring_fits": True, "leave_behind": True, "first_day_free": True, "main_keeps": True, "plain_frontier_own": True, "loss_linear": True, "town_plan": True, "town_sortie": True, "hall_delay_charge": True, "pause_past_city": True, "hall_save": True, "save_blocks_recruit": True, "capitol_need": True, "save_gate": True, "pause_per_town": True, "hire_danger_free": True, "far_town": True, "far_guard": True, "far_travel": True, "day_return": True, "return_unthreatened": True, "primary_sites": True},  # (b1 2026-11-29 for e5 16:51: the joined tree, PS + DR on 91aacf1: h6cok3ftgtdu + primary_sites)
	"h6cok3ftgtx": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "hall_delay": True, "opening_order": True, "take_stronger": True, "take_best_only": True, "bring_army": True, "bring_two": True, "pair_plain": True, "bring_fits": True, "leave_behind": True, "first_day_free": True, "main_keeps": True, "plain_frontier_own": True, "loss_linear": True, "town_plan": True, "town_sortie": True, "hall_delay_charge": True, "pause_past_city": True, "hall_save": True, "save_blocks_recruit": True, "capitol_need": True, "save_gate": True, "pause_per_town": True, "hire_danger_free": True, "far_town": True, "far_guard": True, "far_travel": True, "travel_exact": True},  # (spec TV, e5 for the user 2026-11-28 night: h6cok3ftgt + travel_exact, TRAVEL's area value per hero, object by object as MOVE's tile)
	"h6cok3ftgtxa": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "hall_delay": True, "opening_order": True, "take_stronger": True, "take_best_only": True, "bring_army": True, "bring_two": True, "pair_plain": True, "bring_fits": True, "leave_behind": True, "first_day_free": True, "main_keeps": True, "plain_frontier_own": True, "loss_linear": True, "town_plan": True, "town_sortie": True, "hall_delay_charge": True, "pause_past_city": True, "hall_save": True, "save_blocks_recruit": True, "capitol_need": True, "save_gate": True, "pause_per_town": True, "hire_danger_free": True, "far_town": True, "far_guard": True, "far_travel": True, "travel_exact": True, "artifact_price": True},  # (spec AP, e5 for the user 2026-11-29: h6cok3ftgtx + artifact_price, a map artifact at its real price where MOVE, TRAVEL and a question price it)
	"h6cok3ftgtm": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "hall_delay": True, "opening_order": True, "take_stronger": True, "take_best_only": True, "bring_army": True, "bring_two": True, "pair_plain": True, "bring_fits": True, "leave_behind": True, "first_day_free": True, "main_keeps": True, "plain_frontier_own": True, "loss_linear": True, "town_plan": True, "town_sortie": True, "hall_delay_charge": True, "pause_past_city": True, "hall_save": True, "save_blocks_recruit": True, "capitol_need": True, "save_gate": True, "pause_per_town": True, "hire_danger_free": True, "far_town": True, "far_guard": True, "far_travel": True, "meet_no_night": True},  # (b1 2026-11-28 for e5 12:17: h6cok3ftgt + meet_no_night; Mac arms tree only)
	"h6cok3d": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "hall_delay": True, "opening_order": True, "take_stronger": True, "take_best_only": True, "bring_army": True, "bring_two": True, "pair_plain": True, "bring_fits": True, "leave_behind": True, "first_day_free": True, "main_keeps": True, "plain_frontier_own": True, "loss_linear": True, "town_plan": True, "town_sortie": True, "hall_delay_charge": True, "pause_past_city": True, "hall_save": True, "save_blocks_recruit": True, "capitol_need": True, "save_gate": True, "pause_per_town": True, "hire_danger_free": True, "day_return": True},  # (arm DAY, e5 for the user 2026-11-27 10:51: h6cok3 + day_return, with ALPHA_MAP_SAVE_FIRST on in its arm; Mac arms tree only)
	"h5g": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "group_table_only": True},  # (h5 + the groups one option in the table only, if other36 picks it)
}
FAR_NIGHTS = float(os.environ.get("ALPHA_FAR_NIGHTS", "") or 3.0)  # (far_town, e5 for the user 2026-11-27 16:33 / 17:00: the nights away a far MOVE costs, per turn of the walk: 2 is there and back; 3 the margin the pre-set rule chose, passed by .001)
TILE_PARTS = ("object", "fight", "explore", "meeting", "discount", "danger_value", "night_own", "night_towns", "pulls", "safety", "entry_terms", "meeting_shift")  # (readings only: tile_features' "tile_parts", the MOVE prior's additive parts)
SWITCHES = ("recruit_offer", "move_plain_group", "travel_other_group", "army_group", "fight_group", "recruit_same", "army_return", "cast_bias", "charge_ratio", "charge_net", "hall_bonus", "hall_save", "charge_linear", "force_loss_high", "save_blocks_recruit", "save_recruit_price", "force_loss_convex", "army_return_gate", "force_loss_15", "group_table_only", "recruit_idle", "hall_city_only", "spend_pause", "recruit_take", "pause_hires", "take_stronger", "bring_army", "idle_moves", "hall_delay", "hall_delay_charge", "hall_wide", "bring_two", "town_chain", "opening_order", "pause_past_city", "pause_build_only", "save_past_city", "plain_frontier_own", "plain_frontier_group", "take_best_only", "pair_plain", "bring_fits", "leave_behind", "first_day_free", "main_keeps", "top_army", "loss_linear", "town_plan", "town_sortie", "capitol_need", "save_gate", "pause_per_town", "hire_danger_free", "fight_measured", "far_town", "far_guard", "far_travel", "meet_no_night", "travel_exact", "artifact_price", "primary_sites", "day_return", "return_unthreatened")  # (bring_two: e5 2026-11-24 01:50, arm NCG2, Mac arms tree only; the last eleven before it: e5 for the user 2026-11-23 18:1x-21:23, arms A, N, T, N2, G, GI, R and NC; appended, so an older switches buffer pads with off)


class CustomFeatures(nn.Module):
	"""Every hand-made feature of a decision (make_custom_features: features.py's functions in order), with the game's
	tables and the learnable parameters of the fixed priors. Each prior parameter starts at Nullkiller2's value (or the
	game's), stays within its range (features.bounded) and is a correction() the optimizer's weight decay pulls back:
	  object worth    gold per object (priors/object_values.csv; a town we see: what taking it adds to Φ at least, by its
	                  fort level) x a gain (global x per type, 1/5..5), + a delta (+-5,000)
	  fights          how sharply P(win) follows the strength ratio (4, 0.5..8: at 2, a 2:1 fight was lost 1 time in 5 and
	                  a lone monster at 10:1 still cost; Nullkiller2 calls 1.1:1 safe, with exact counts, while ours are
	                  often a quantity's range, ~x2.5 wide); a town's fort (Nullkiller2's +4,000 citadel, +10,000 castle
	                  of strength while it is defended, x 1/5..5); what destroying an enemy's army is worth
	                  to us (its gold x 1, 1/5..5); what losing one of our heroes costs beyond its army, levels and
	                  artifacts, which Φ prices at nothing though a dead hero collects nothing more (a hire: 2,500 gold,
	                  x 1/5..5); a creature bank's guards are what a player knows (priors/bank_guards.csv)
	  danger          what standing within an enemy hero's reach costs: its reach x P(it beats us) x what a lost battle takes
	                  (army, hero, a hire; x 1, 1/5..5), as the change from where the hero stands now
	  exploration     what a step revealing a sight of new land is worth (600 gold, x 1/20..5)
	  travel          each object class's worth in an area (x 1/5..5), the distance discount's exponent (1.3, 0.7..2) on
	                  the pathfinder's days there (travel_days)
	  buying an army  Nullkiller2 buys all it can of what strengthens its main hero, best creatures first, and a hero in
	                  its town takes the best army (BuyArmyBehavior, pickBestCreatures): RECRUIT's prior favours the
	                  largest amount (2, 0..4), the hero visiting the town (2, 0..4) and higher levels (0.4 a level, 0..1)
	  handing over    a whole stack from a town's garrison into a hero there (1.5, 0..4), and between heroes toward the
	                  stronger one (1, 0..4: Nullkiller2's main hero gathers the army), in ARMY's prior
	  plans across    weak pulls (0.5 logit, 0..2: pull_weights): a main hero toward a town of ours that can reinforce it,
	  days            any hero toward a town of ours under threat, a scout with troops toward a main hero (MOVE's tiles,
	                  TRAVEL's areas); hiring as Nullkiller2 would (HIRE); trading toward a building short of resources
	                  (TRADE); a wandering monster credited with half the best thing it blocks, as often as we win (0..1)
	  Nullkiller2's   its skill scores on a level-up's options (1 a point, 0..2: features.skill_scores); upgrading every
	  habits          stack the upgrade makes stronger (1.5, 0..4, as UPGRADE's offer too); a spellbook for a main hero
	                  without one (2, 0..4, as BUY's offer too); no army bought while short of gold before a City Hall
	                  (2, 0..4, off RECRUIT's type logit: features.recruit_pause)
	  type coupling   how much what MOVE and TRAVEL offer keeps a turn from ending (1.5, 0..4), and what MOVE offers keeps
	                  TRAVEL from walking past it (2, 0..4): Nullkiller2 always takes its best task; at 1 each, 4 of 42
	                  turns still ended and 3 of 8 TRAVELs left with a safe pile in reach (failures.py)
	  safety          Nullkiller2 never starts a fight it cannot win: a hopeless fight's tile costs MOVE 6 logits a unit of
                  hopeless (0..12; safety_weight)
  trades          what a trade loses (its gold of worth at value_logit's price, the price of every change of Φ) times 1
                  (0..2; trade_cost_weight): TRADE's prior, and a purchase trading for itself in its entry and its type's
                  offer (features.trade_options, purchase_trades)
  garrisons       what leaving our troops in a garrison not a town's (a mine's) costs in logits (4, 0..8): Φ prices
	                  them as if in the hero, so the labels never say it is dumb, which it almost always is; NK2 never
	                  does it"""

	def __init__(self):
		super().__init__()
		for name, table in game_tables().items():
			self.register_buffer(name, table, persistent=False)  # the engine's tables (vocab.json), not learned
		self.register_buffer("quantity_counts", torch.tensor(ft.QUANTITY_COUNTS, dtype=torch.float32), persistent=False)
		from .empire import EmpireConfig

		empire = EmpireConfig()
		self.income_days, self.hero_penalty, self.explored_tile = empire.income_days, empire.hero_penalty, empire.explored_tile
		from game_values import unled_share

		self.spell_step, self.unled_share = empire.spell_step, unled_share(empire.spell_step)  # (a hero's spellbook; armies no hero leads: game_values)
		self.speed_power, self.army_morale = empire.speed_power, empire.army_morale  # (a hero's army at its movement and its make-up's morale)
		for name in ("skill_level", "fresh_skill_levels", "primary_point", "primary_base", "level_bonus", "secondary_share", "boost", "armed_army"):  # (empire.py's heroes)
			setattr(self, name, getattr(empire, name))
		# (spec PS) the primary sites by the vocabulary's object index: their points' slot among the distinct counts, their gold price
		counts = sorted(set(PRIMARY_SITES.values()))
		slot = torch.full((c.OBJECT_VOCAB + 1,), -1, dtype=torch.long)  # (vocab_index: OBJECT_VOCAB for an id past it)
		cost = torch.zeros(c.OBJECT_VOCAB + 1)
		for obj_id, n in PRIMARY_SITES.items():
			at = int(vocab_index(torch.tensor([obj_id]), c.OBJECT_VOCAB)[0])
			slot[at], cost[at] = counts.index(n), PRIMARY_SITE_COST.get(obj_id, 0.0)
		self.register_buffer("primary_site_counts", torch.tensor(counts, dtype=torch.float32), persistent=False)
		self.register_buffer("primary_site_slot", slot, persistent=False)
		self.register_buffer("primary_site_cost", cost, persistent=False)
		# A hero's own base and its share with no army: the stakes' and hero_worth's, the constants as they were (e5 for the
		# user, 2026-11-15); Φ's own (empire_value, tavern_worth) in the phi_ buffers below, which the learner ramps
		from .empire import ARMYLESS_SHARE, HERO_BASE

		self.hero_base, self.armyless_share = HERO_BASE, ARMYLESS_SHARE
		scores, subtypes = priors.object_values()
		# Tables of a fixed shape, [object, subtype] (the last column: any other subtype), looked up in one gather: a
		# checkpoint keeps the priors it was trained from, and an edit of the CSVs still loads it
		subtype_score = torch.zeros(c.OBJECT_VOCAB + 1, PRIOR_SUBTYPES + 1)
		for obj, subtype, value in subtypes:
			if not 0 <= subtype < PRIOR_SUBTYPES:
				raise ValueError(f"object {obj} subtype {subtype}: past PRIOR_SUBTYPES ({PRIOR_SUBTYPES})")
			subtype_score[obj, subtype] = value
		self.register_buffer("object_score", scores)  # persistent: a checkpoint keeps the priors it was trained from
		# (features.town_night in the night term: 2, our only town at our Φ, since its paired test of 2026-11-11; ALPHA_TOWN_NIGHT
		# 0 turns it off for a test, 1 prices that town at its stakes alone)
		self.town_night = int(os.environ.get("ALPHA_TOWN_NIGHT", "2"))
		self.register_buffer("subtype_score", subtype_score)
		self.register_buffer("class_value", priors.class_values())
		guards = torch.zeros(c.OBJECT_VOCAB + 1, PRIOR_SUBTYPES + 1, 2)  # a creature bank's guards: strength, hit points
		for (obj, subtype), guard in priors.bank_guards().items():
			if 0 <= obj < c.OBJECT_VOCAB and 0 <= subtype < PRIOR_SUBTYPES:
				guards[obj, subtype] = torch.tensor(guard, dtype=torch.float32)
		self.register_buffer("bank_guard", guards, persistent=False)
		zeros = lambda *shape: nn.Parameter(torch.zeros(shape))  # noqa: E731 (every correction starts at its prior)
		self.object_gain, self.fight_sharpness, self.enemy_value, self.explore_gain, self.hero_value = zeros(), zeros(), zeros(), zeros(), zeros()
		self.danger_gain, self.garrison_penalty, self.fort_gain = zeros(), zeros(), zeros()
		self.night_gain = nn.Parameter(torch.zeros(()), requires_grad=False)  # (2026-11-10: tonight's danger in MOVE's and TRAVEL's logit priors; fixed: night_weight)
		self.meeting_gain = zeros()  # (2026-11-05: what meeting a hero of ours or entering a town of ours gains, tile_features)
		self.multi_weight = zeros()  # (2026-11-05: how far a multi-action's gain to Φ biases it: multi_prior)
		self.give_all_cost = zeros()  # (2026-11-05: what a GIVE_ALL must gain to be worth making; give_all_cost_weight)
		self.gather_risk = zeros()  # (2026-11-05: how far a GATHER's risk to its town counts; gather_risk_weight)
		self.gather_cost = zeros()  # (2026-11-05: what a GATHER into a scout loses; gather_cost_weight)
		self.disband_cost = zeros()  # (2026-11-05: what a DROP that disbands loses; disband_cost_weight)
		self.drop_scale, self.drop_sign = zeros(), zeros()  # (2026-11-05: a DROP's gain as a share of its hero's army; drop_weights)
		self.trade_waste = zeros()  # (2026-11-05: a TRADE that unlocks no purchase; trade_waste_weight)
		self.skill_weight, self.upgrade_bias, self.book_bias, self.pause_weight = zeros(), zeros(), zeros(), zeros()
		# (2026-11-15: the MOVE views' weights, features.rate_correction's)
		self.rate_weights = zeros(4)
		self.correction_step = CORRECTION_STEP
		# (2026-11-15: how far BUILD's stockpile part counts, its own term in build_prior; stock_build_weight)
		self.stock_weight = zeros()
		# (2026-11-15: BUILD's entries by class x how near the week's growth is, features.week_correction)
		self.week_weights = zeros(len(ft.WEEK_CLASSES))
		week_class = torch.full((c.FACTION_VOCAB + 1, c.N_BUILDINGS), ft.WEEK_CLASSES.index("other"), dtype=torch.long)
		week_class[:, ft.BASE_SLICE] = ft.WEEK_CLASSES.index("dwelling")
		week_class[:, ft.UP_SLICE] = ft.WEEK_CLASSES.index("upgrade")
		week_class[:, ft.CITADEL] = ft.WEEK_CLASSES.index("growth")
		week_class[:, ft.CASTLE_BUILDING] = ft.WEEK_CLASSES.index("growth")
		week_class[self.horde_level >= 0] = ft.WEEK_CLASSES.index("growth")
		self.register_buffer("build_week_class", week_class, persistent=False)  # (from the engine's tables, as the others)
		self.pull_home, self.pull_defend, self.pull_ferry, self.block_weight, self.hire_weight, self.trade_weight = (zeros() for _ in range(6))
		self.travel_exponent, self.end_coupling, self.travel_coupling = zeros(), zeros(), zeros()
		self.move_discount = zeros()  # (not a prior correction: its 0 is the old score, not a prior; move_discount_power)
		self.safety = zeros()  # (2026-11-04: Nullkiller2 never starts a fight it cannot win; safety_weight)
		self.trade_unlock, self.trade_cost = zeros(), zeros()  # (2026-11-04: TRADE's prior; trade_cost_weight. trade_unlock unused since 2026-11-05, kept: checkpoints hold it)
		self.recruit_yes = zeros()  # (2026-11-04: a dwelling's "recruit?" answered YES, as Nullkiller2 does; recruit_yes_weight)
		self.visit_yes = zeros()  # (2026-11-04: a guard's "pass?", a quest's "complete it?" answered YES, as Nullkiller2 does)
		self.select_pick = zeros()  # (2026-11-04: Nullkiller2's pick among a selection's components; select_weight)
		self.artifact_cost = zeros()  # (2026-11-04: what an artifact's move must gain to be worth making; artifact_cost_weight)
		self.recruit_all, self.recruit_hero, self.recruit_level, self.army_take, self.army_gather = zeros(), zeros(), zeros(), zeros(), zeros()
		# (schema 16, 2026-11-07: ARMY within one army and swaps, its target slot, MULTI's SPLIT_SINGLES, MERGE_ALL and
		# GARRISON_SWAP; each new option rare at the start: army_slot_priors, multi_priors_16)
		self.army_within, self.army_swap, self.slot_default, self.slot_swap, self.slot_stay = zeros(), zeros(), zeros(), zeros(), zeros()
		self.hall_bonus, self.save_day_cost = zeros(), zeros()  # (batch 2, e5 for the user 2026-11-23: hall_weights)
		self.force_loss = zeros()  # (charge_linear, the user via e5 2026-11-23 09:45: force_loss_scale)
		self.recruit_idle = zeros()  # (e5 for the user 2026-11-23 18:1x: idle_weight)
		self.stronger_take, self.bring_gain = zeros(), zeros()  # (G, e5 for the user 2026-11-23 19:03: gather_weight, bring_weight)
		self.delay_gain = zeros()  # (R, e5 for the user 2026-11-23 21:14: delay_weight)
		self.chain_hire_gain, self.chain_out_gain = zeros(), zeros()
		self.pause_share = zeros()  # (arm U, the user 2026-11-26: pause_share_weight)
		self.far_town_gain, self.far_nights, self.unseen_guard = zeros(), zeros(), zeros()
		self.guard_reach, self.guard_memory = zeros(), zeros()  # (spec LW step 2: far_guard's reach and memory, smooth: guard_reach_value, guard_memory_value)  # (spec LW, the user via e5 2026-11-28 22:1x: far_town's, far_travel's and far_guard's numbers learnable: far_town_weight, far_nights_value, unseen_guard_weight)
		self.opening_gain = zeros()  # (arm NCO, e5 2026-11-24 09:51: opening_weight)  # (NCT, e5 2026-11-24 02:04: chain_hire_weight, chain_out_weight)
		self.multi_split, self.multi_merge, self.multi_garrison = zeros(), zeros(), zeros()
		# (deploy 85, the user 2026-11-16: "going in with a minus and going out is not (trainable bias from 0?)": GARRISON_SWAP's
		# prior on the pure OUT rows, its own learned start from 0; garrison_out_rows, multi_garrison_out_start)
		self.multi_garrison_out = zeros()
		# (the fresh run, the user 2026-11-18: "let's give that option a plus to its logit as is") END's starting preference in
		# an EXCHANGE decision (never at a turn decision: the type head is shared), learned from its start
		# (exchange_close_start), switched on by config.exchange_close (exchange_close_on, set by learner.set_advice_prior
		# and carried in the weights to every server); 0 off: the model as before, bit for bit
		self.exchange_close = zeros()
		self.register_buffer("exchange_close_on", torch.zeros(()))
		# (the fresh run, config.take_best_leads) TAKE_BEST leads GIVE_ALL where both are on offer to the same receiver
		self.register_buffer("take_leads_on", torch.zeros(()))
		# M (the user's main-hero design, e5's spec 2026-11-16 18:52; ALPHA_MAIN_HERO): each hero type's learned correction to
		# its tier (ft.MAIN_TIERS) and the town bonus (0..4, 2 at the start) of main_scores; the tables as non-persistent buffers
		self.hero_table = zeros(c.HERO_TYPE_VOCAB + 1)
		self.town_bonus = zeros()
		self.chest_main_xp = zeros()  # (M: the main's chest experience bonus, chest_main_xp_value)
		# (M, the user 2026-11-16: "a positive bias if this is the main hero (like a +10 if it is), we can maybe reduce this
		# logit to -1 otherwise": the spellbook's prior, book_values)
		self.book_main, self.book_other = zeros(), zeros()
		self.register_buffer("hero_tier", ft.hero_tier_table(), persistent=False)
		self.register_buffer("hero_faction", ft.hero_faction_table(), persistent=False)
		self.swap_gain, self.swap_slot, self.last_swap = zeros(), zeros(), zeros()  # (2026-11-08: a swap priced by the power it moves: swap_priors)
		# Nullkiller2's own preference among its candidate tasks as a prior on MOVE's and TRAVEL's entries (schema 19, the
		# user's design of 2026-11-11: its knowledge as inputs and a prior, never a loss on our choices; nk_prior_weights).
		# nk_beta, nk_beta_fallback: the prior's size in logits at its best candidate, fixed (buffers the checkpoint keeps:
		# 0, the model as before; set from config.nk2_prior, nk2_prior_fallback, chosen by paired tests; ALPHA_NK2_PRIOR,
		# ALPHA_NK2_PRIOR_FALLBACK override them for such a test). The corrections: each prior's gain (x 1/4..2), and how
		# far its expected loss of army on the path (ln of the share kept) and its danger on arrival count besides (each
		# 0.25 a unit to begin with, 0..2: signs fixed, a loss never a reason to go)
		self.nk_gain, self.nk_gain_fallback, self.nk_survival, self.nk_risk = zeros(), zeros(), zeros(), zeros()
		self.register_buffer("nk_beta", torch.zeros(()))
		self.register_buffer("nk_beta_fallback", torch.zeros(()))
		# Nullkiller2's own choice at the decision as a prior (schema 19's g_nk_action, g_nk_index; nk_label_weight):
		# nk_label logits on the entry it would play now, inside its table and on its type's score (END's too), fixed
		# (config.nk2_label_prior; ALPHA_NK2_LABEL for a paired test), x a gain (1/4..2). The paired test of
		# 2026-11-11: a prior on its best candidate's entry (nk_beta 2 and 4) raised our agreement with its choice from
		# 0.29 to 0.34 and 0.36 and the score by nothing, while playing its choice outright (b1's follow test, 92% of the
		# decisions) was worth +0.29: what it scores highest is a loose proxy for what it does next
		self.nk_label_gain = zeros()
		self.register_buffer("nk_label", torch.zeros(()))
		# Following Nullkiller2's own choice at a chance (nk_follow_logs; model_v2's decide): the policy the games sample
		# is rho x (its choice) + (1 - rho) x (our own policy), exactly, in the type's and its table's log-probabilities.
		# nk_follow: rho at the start (config.nk2_follow; ALPHA_NK2_FOLLOW for a paired test; 0: off, the model as
		# before); nk_follow_shift moves its logit as the games say, down by up to 3, up by 1 at most
		# (from 0.9: 0.31..0.96; our own policy keeps a share of the samples to learn from). Unlike a prior in logits
		# (nk_label: tested 2026-11-11, +0.05 +- 0.06 at 8) it follows a trade or an army gathering as surely as a move
		# whatever our own priors make of them, and our own policy is sampled as it is wherever we do not follow
		self.nk_follow_shift = zeros()
		self.register_buffer("nk_follow", torch.zeros(()))
		# The advantage head read by our own policy (stage 2a, 2026-11-11; adv_gain_weight; model_v2's decide): adv_gain
		# logits a unit of its predicted advantage (sd units of the update's standardized advantage: soft policy
		# iteration's 1 / beta), fixed (config.adv_gain; ALPHA_ADV_GAIN for a paired test; 0: off, the model as before),
		# x a gain (1/4..2)
		self.adv_gain_shift = zeros()
		self.register_buffer("adv_gain", torch.zeros(()))
		# The town guard (bundle 60; e5's finding, 2026-11-11: at follow 0.9 we lost 100 towns in 48 games against 23 at
		# follow 0, 71 of 80 weak ones emptied by a hero of ours walking out, 50 of those our own policy's choice:
		# Nullkiller2 parks a hero in a threatened town and ours walks it out). town_guard_cost: town_guard logits a
		# unit of value_logit(the expected loss its leaving adds) on a visiting hero's MOVE and TRAVEL entries, fixed
		# (config.town_guard; ALPHA_TOWN_GUARD for a paired test; 0: off, the model as before) x a gain (1/4..2)
		self.town_guard_shift = zeros()
		self.register_buffer("town_guard", torch.zeros(()))
		# The economy and BUILD (e5 for the user, 2026-11-12; features.economy_features, build_features; config.
		# build_economy, ALPHA_BUILD_ECONOMY for a paired test; 0: off, the model as before bit for bit): BUILD's fixed
		# prior build_gain x value_logit(income_gain x the income it adds + production_gain x the growth it adds + the
		# unlock share), three gains (1/5..5, 1 at the start); each faction's own building's bias around its start
		# (priors/build_bias.csv, 0 where no row)
		self.build_income_gain, self.build_production_gain, self.build_prior_gain = zeros(), zeros(), zeros()
		self.build_faction_bias = nn.Parameter(torch.zeros(c.FACTION_VOCAB + 1, c.N_BUILDINGS))
		self.register_buffer("build_faction_start", build_bias_start(), persistent=False)
		self.register_buffer("build_economy", torch.zeros(()))
		# ALPHA (u = ALPHA x a creature's unupgraded cost, empire.py) as a buffer the weights carry, so every machine's
		# inference server reads the learner's (e5, 2026-11-12: the Mac's worker starts without the run's environment). A new
		# model takes its process's EmpireConfig (ALPHA_EMPIRE_ALPHA); the learner fills it from its own; a checkpoint from
		# before has none and keeps the start, 0.25 where nothing is set
		self.register_buffer("empire_alpha", torch.tensor(float(empire.alpha)))
		# B2's no-town factor (empire.py no_town_factor, ALPHA_EMPIRE_NO_TOWN) the same way, ALPHA's buffer's rules: our phi
		# x it while we own no town (features.empire_value) and the prior's two terms from it (town_take_gain, the last
		# town's stake: _no_town_prior); 1, as a checkpoint from before keeps its process's: none of it
		self.register_buffer("empire_no_town", torch.tensor(float(empire.no_town_factor)))
		self.register_buffer("empire_last_town", torch.zeros(()))  # (config.no_town_last_town: the last town's stake term, 0 = off)
		# Φ's hero base, its share with no army and the lead weight (empire.py's hero_base, armyless_share, lead_weight;
		# e5 for the user, 2026-11-15) the same way, ALPHA's buffer's rules: the Φ replica (features.empire_value), the
		# armies' Φ in every gain (features.led_values, unled_lead) and a hire's worth (tavern_worth) read them; the learner
		# fills them each update (config.phi_*: its ramp); a checkpoint from before keeps its process's, as before by default
		self.register_buffer("phi_hero_base", torch.tensor(float(empire.hero_base)))
		self.register_buffer("phi_armyless_share", torch.tensor(float(empire.armyless_share)))
		self.register_buffer("phi_lead_weight", torch.tensor(float(empire.lead_weight)))
		# The upgrade rule (empire.py unit_own_form: u at a creature's own form) the same way: 0 as before, the learner's fill
		self.register_buffer("empire_unit_own", torch.tensor(1.0 if empire.unit_own_form else 0.0))
		# The stockpile discount's floor (empire.py stock_floor) the same way: 1, as before; the learner's ramp fills it
		self.register_buffer("phi_stock_floor", torch.tensor(float(empire.stock_floor)))
		self.register_buffer("switches", torch.zeros(len(SWITCHES), dtype=torch.bool))  # (the start-policy switches: set_switches; a checkpoint from before: all off)
		# config.empty_as_visited (B1b's bit read as visited at the model's input: features.empty_as_visited) as a buffer the
		# weights carry, the learner's fill; 1 to begin with and in a checkpoint from before (ADDED_HEADS: the loading model's)
		self.register_buffer("empty_as_visited", torch.ones(()))
		# config.give_all_exact (e5 for the user, 2026-11-15): GIVE_ALL's shown gain with the creature VCMI's bulk move leaves
		# the giver (features.bulk_kept), the learner's fill as the others; ALPHA_GIVE_ALL_EXACT for a paired test; 0: off,
		# multi_gain as before, bit for bit
		self.register_buffer("give_all_exact", torch.zeros(()))
		override = lambda name: float(os.environ[name]) if os.environ.get(name, "") != "" else None  # noqa: E731
		self.nk_override = (override("ALPHA_NK2_PRIOR"), override("ALPHA_NK2_PRIOR_FALLBACK"), override("ALPHA_NK2_LABEL"), override("ALPHA_NK2_FOLLOW"))
		self.adv_override = override("ALPHA_ADV_GAIN")
		self.guard_override = override("ALPHA_TOWN_GUARD")
		self.economy_override = override("ALPHA_BUILD_ECONOMY")
		self.give_all_override = override("ALPHA_GIVE_ALL_EXACT")
		self.leave_override = override("ALPHA_LEAVE_WEIGHT")  # (leave_behind's weight for its sizing replay; None: LEAVE_WEIGHT)
		# M (deploy 86, the user 2026-11-16 ~20:50: "let ship these so they can train during the night"): ON by default in this
		# tree, so the trainer, the servers, the Mac worker and the exported actors all run it from the code (no line token);
		# ALPHA_MAIN_HERO=0 turns it off (the gates' off path: as before, bit for bit)
		self.main_on = override("ALPHA_MAIN_HERO") != 0.0
		self.class_gain = zeros(c.N_OBJECT_CLASSES)
		self.object_type_gain, self.object_type_delta = nn.Embedding(c.OBJECT_VOCAB + 1, 1), nn.Embedding(c.OBJECT_VOCAB + 1, 1)
		self.object_subtype_delta = nn.Embedding(c.PAIR_ROWS, 1)  # (an (object, subtype) pair's: constants.OBJECT_PAIRS)
		self.register_buffer("pairs", ft.pair_table(), persistent=False)
		for table in (self.object_type_gain, self.object_type_delta, self.object_subtype_delta):
			nn.init.zeros_(table.weight)

	def move_discount_power(self):
		"""The power of Nullkiller2's movement discount on a MOVE tile's gain (tile_features): exactly 0 at the start (the
		score as before), within -1.5..1.5, moving about as fast as a prior correction (CORRECTION_STEP)."""
		return 1.5 * torch.tanh(CORRECTION_STEP * self.move_discount)

	def set_switches(self, on):
		"""The start-policy switches: on, a collection of SWITCHES names, set in the buffer and the _on attributes (the rest off)."""
		unknown = set(on) - set(SWITCHES)
		assert not unknown, f"unknown switches {sorted(unknown)}"
		buf = self._buffers.get("switches")
		if buf is not None:
			with torch.no_grad():
				buf.copy_(torch.tensor([name in on for name in SWITCHES], dtype=torch.bool, device=buf.device))
		self.sync_switches()

	def sync_switches(self):
		"""The _on attributes from the switches buffer (nothing without it: the critic's body)."""
		buf = self._buffers.get("switches")
		if buf is None:
			return
		values = buf.detach().cpu().tolist()
		for name, value in zip(SWITCHES, values):
			setattr(self, f"{name}_on", bool(value))

	def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
		key = prefix + "switches"
		if key in state_dict and state_dict[key].shape[0] < len(SWITCHES):  # (a checkpoint from before switches were appended: the new ones off)
			old = state_dict[key]
			state_dict[key] = torch.cat([old, torch.zeros(len(SWITCHES) - old.shape[0], dtype=old.dtype, device=old.device)])
		super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
		self.sync_switches()  # (every load path: the learner's model, the inference server's, ScorerServed's policy)

	def corrections(self):
		return [
			self.object_gain, self.object_type_gain.weight, self.object_type_delta.weight, self.object_subtype_delta.weight,
			self.fight_sharpness, self.enemy_value, self.hero_value, self.danger_gain, self.meeting_gain, self.explore_gain, self.class_gain, self.travel_exponent,
			self.end_coupling, self.travel_coupling, self.garrison_penalty, self.fort_gain, self.safety, self.trade_unlock, self.trade_cost, self.recruit_yes, self.visit_yes, self.select_pick, self.artifact_cost, self.multi_weight, self.give_all_cost, self.gather_risk, self.gather_cost, self.disband_cost, self.drop_scale, self.drop_sign, self.trade_waste,
			self.recruit_all, self.recruit_hero, self.recruit_level, self.army_take, self.army_gather,
			self.hall_bonus, self.save_day_cost, self.force_loss, self.recruit_idle, self.stronger_take, self.bring_gain, self.delay_gain, self.chain_hire_gain, self.chain_out_gain, self.opening_gain, self.pause_share, self.far_town_gain, self.far_nights, self.unseen_guard, self.guard_reach, self.guard_memory,
			self.army_within, self.army_swap, self.slot_default, self.slot_swap, self.slot_stay, self.multi_split, self.multi_merge, self.multi_garrison, self.multi_garrison_out, self.hero_table, self.town_bonus, self.chest_main_xp,
			self.book_main, self.book_other,
			self.swap_gain, self.swap_slot, self.last_swap,
			self.skill_weight, self.upgrade_bias, self.book_bias, self.pause_weight,
			self.pull_home, self.pull_defend, self.pull_ferry, self.block_weight, self.hire_weight, self.trade_weight,
			self.night_gain, self.rate_weights, self.stock_weight, self.week_weights,
			self.nk_gain, self.nk_gain_fallback, self.nk_survival, self.nk_risk, self.nk_label_gain, self.nk_follow_shift,
			self.adv_gain_shift, self.town_guard_shift, self.build_income_gain, self.build_production_gain, self.build_prior_gain, self.build_faction_bias,
		]

	# ---- the bounded prior parameters ----

	@staticmethod
	def gain(raw, low=-MAX_LOG_GAIN, high=MAX_LOG_GAIN):
		"""A multiplicative correction: exp of a log-gain within [low, high], 1 at the start."""
		return torch.exp(ft.bounded(raw, low, high, 0.0, CORRECTION_STEP))

	def nk_prior_weights(self):
		"""(the logits Nullkiller2's best candidate at the plan's tier adds to its entry, a gather-tier fallback's best, a
		unit of its path's log survival, a unit of its danger on arrival): nk_beta x its gain (1/4..2, 1 at the start),
		nk_beta_fallback x its gain, and the two direct weights (0..2 from 0.25), which count only while a prior is on.
		All 0 with both betas at 0: the model as before schema 19."""
		own, own_fallback = self.nk_override[:2]
		beta = self.nk_beta if own is None else self.nk_beta.new_tensor(own)
		fallback = self.nk_beta_fallback if own_fallback is None else self.nk_beta.new_tensor(own_fallback)
		on = ((beta + fallback) > 0).to(beta.dtype)
		return (
			beta * ft.bounded(self.nk_gain, 0.25, 2.0, 1.0, CORRECTION_STEP), fallback * ft.bounded(self.nk_gain_fallback, 0.25, 2.0, 1.0, CORRECTION_STEP),
			on * ft.bounded(self.nk_survival, 0.0, 2.0, 0.25, CORRECTION_STEP), on * ft.bounded(self.nk_risk, 0.0, 2.0, 0.25, CORRECTION_STEP),
		)

	def nk_label_weight(self):
		"""The logits Nullkiller2's own choice at the decision adds to its entry and to its type's score: nk_label x its
		gain (1/4..2, 1 at the start); 0 with nk_label at 0, the model as before."""
		own = self.nk_override[2]
		size = self.nk_label if own is None else self.nk_label.new_tensor(own)
		return size * ft.bounded(self.nk_label_gain, 0.25, 2.0, 1.0, CORRECTION_STEP)

	def adv_gain_weight(self):
		"""The logits a unit of the advantage head's prediction moves our own policy by (model_v2's decide): adv_gain x its
		gain (1/4..2, 1 at the start); 0 with adv_gain at 0, the model as before."""
		size = self.adv_gain if self.adv_override is None else self.adv_gain.new_tensor(self.adv_override)
		return size * ft.bounded(self.adv_gain_shift, 0.25, 2.0, 1.0, CORRECTION_STEP)

	def town_guard_cost(self, x, f):
		"""The town guard's cost [B, OWN_HEROES] (logits, >= 0) on each hero of ours visiting a town of ours: the expected
		loss its leaving adds (left_danger less town_danger as it stands, at least 0, x the town's stakes: gold) as
		value_logit prices it, x town_guard x its gain; exactly 0 unless Nullkiller2 sees a threat to the town that
		reaches it by tomorrow (t_nk_threat: one, its fastest in 0 or 1 turns), and 0 with town_guard at 0."""
		size = self.town_guard if self.guard_override is None else self.town_guard.new_tensor(self.guard_override)
		weight = size * ft.bounded(self.town_guard_shift, 0.25, 2.0, 1.0, CORRECTION_STEP)
		to = c.OWN_TOWNS
		if "t_nk_threat" in x:
			threat = x["t_nk_threat"][:, :to]
			gate = ((threat[..., 0] > 0) & (threat[..., 1] <= 1)).float()
		else:
			gate = torch.zeros_like(f.town_danger[:, :to])
		loss = torch.relu(f.left_danger - f.town_danger[:, :to]) * f.town_stakes[:, :to] * gate  # [B, TO] gold
		visitor = x["t_visiting"][:, :to]
		heroes = torch.arange(c.OWN_HEROES, device=visitor.device)
		cost = (loss.unsqueeze(-1) * (visitor.unsqueeze(-1) == heroes).float()).sum(dim=1)  # [B, HO]
		guard = weight * ft.value_logit(cost)
		if getattr(self, "leave_behind_on", False):  # (leave_behind: on the same MOVE and TRAVEL entries and offers as the guard)
			guard = guard + self.leave_costs(x, f)[0]
		return guard

	def leave_weight(self):
		"""(leave_behind) the logits a unit of value_logit(pending) costs: LEAVE_WEIGHT, or ALPHA_LEAVE_WEIGHT (a replay's)."""
		return LEAVE_WEIGHT if self.leave_override is None else self.leave_override

	def leave_costs(self, x, f):
		"""(switch leave_behind, e5 for the user 2026-11-27 03:47; the user's ruling 11-24: "second hero and creatures onto the
		main hero on day 1, halls after ... as long as we hire before moving out") what a hero of ours visiting a town of
		ours leaves behind there, as a cost on leaving, not a bonus on the taking (BUILD keeps its place against HIRE):
		pending [B, HO] gold, the town's
		  H: where the client's opening is on offer (our hero visiting, the garrison-hero slot free, HIRE legal there), the
		     best offered tavern hero's arrival army (gold) x opening_order's hero-count view, any visitor;
		  R: on day 1, where RECRUIT_ALL_HERO is legal for the town, the worth of the creatures the gold pays for into the
		     visitor (multi_gain's); from day 2 the hall pause governs (the user rejected a buy bonus on 11-23).
		No garrison pick-up (G): it would hold scouts in town. Returns (leave_weight x value_logit(pending) [B, HO], on that
		hero's MOVE and TRAVEL entries; leave_weight x value_logit(the visitors' summed pending) [B], on END at a turn
		decision: leaving and stopping cost alike); 0 tensors off."""
		b = x["g_day"].shape[0]
		hero_cost, end_cost = torch.zeros(b, HO, device=x["g_day"].device), torch.zeros(b, device=x["g_day"].device)
		if not getattr(self, "leave_behind_on", False):
			return hero_cost, end_cost
		ours = x["h_present"][:, :HO] & (x["h_owner"][:, :HO] == c.OWNER_SELF)
		visitor = x["t_visiting"][:, :TO]
		visited = ft.own_towns(x) & (visitor >= 0) & (visitor < HO) & ours.gather(1, visitor.clamp(0, HO - 1).long())  # [B, TO]
		hire = x["hire_mask"][:, :TO].bool()  # [B, TO, N_TAVERN]
		_, _, arrival, _ = ft.army(x["g_tavern_army_creature"], x["g_tavern_army_count"], torch.ones_like(x["g_tavern_army_creature"][..., 0], dtype=torch.bool), self)  # [B, N_TAVERN]
		best = torch.where(hire, arrival[:, None, :].expand_as(hire), torch.zeros_like(hire, dtype=arrival.dtype)).amax(dim=-1)  # [B, TO]
		kinds = ft.object_classes(x)
		treasures = ((kinds == c.ObjectClass.PICKUP) | (kinds == c.ObjectClass.TREASURE)).sum(dim=1).float()
		view = torch.sigmoid(treasures - 5 * ours.sum(dim=1).float())  # (opening_order's hero-count view)
		opening = visited & (x["t_garrison_hero"][:, :TO] < 0) & hire.any(dim=-1)
		h = best * view[:, None] * opening
		buy = x["multi_mask"][:, :TO, c.MultiKind.RECRUIT_ALL_HERO].bool() & visited & (x["g_day"] == 1)[:, None]
		r = getattr(f, "recruit_hero_worth", torch.zeros_like(h)) * buy if "recruit_hero_worth" in f else torch.zeros_like(h)
		pending = h + r  # [B, TO] gold
		at = (visitor.unsqueeze(-1) == torch.arange(HO, device=visitor.device)).float() * visited.unsqueeze(-1)  # [B, TO, HO]
		per_hero = (pending.unsqueeze(-1) * at).sum(dim=1)  # [B, HO]
		weight = self.leave_weight()
		turn = (x["g_kind"] == c.DecisionKind.TURN).float()
		return weight * ft.value_logit(per_hero), weight * ft.value_logit(per_hero.sum(dim=1)) * turn

	@property
	def creature_unit(self):
		"""[CREATURE_VOCAB + 1] u: what one creature for hire is worth (ALPHA x its unupgraded form's cost; its own form's
		under the upgrade rule, empire_unit_own)."""
		return self.empire_alpha * torch.where(self.empire_unit_own > 0, self.creature_unit_cost_own, self.creature_unit_cost)

	@property
	def building_value(self):
		"""[FACTION_VOCAB + 1, N_BUILDINGS] each building's worth in Φ (empire.building_value at ALPHA)."""
		return self.building_value_base - self.empire_alpha * self.building_unit_growth

	def correction_values(self):
		"""{name: value} of the 2026-11-15 bounded corrections (the learner's log line): the MOVE views' weights, BUILD's
		stockpile weight and its four week weights."""
		rate = ft.bounded(self.rate_weights, -2.0, 2.0, 0.0, CORRECTION_STEP).tolist()
		week = ft.bounded(self.week_weights, -2.0, 2.0, 0.0, CORRECTION_STEP).tolist()
		return {**{f"r{k + 1}_move_view": v for k, v in enumerate(rate)}, "stock_weight": float(self.stock_build_weight().detach()), **{f"w{k + 1}_week_{name}": v for k, (name, v) in enumerate(zip(ft.WEEK_CLASSES, week))},
			"far_town_weight": float(self.far_town_weight().detach()), "far_nights": float(self.far_nights_value().detach()), "unseen_guard": float(self.unseen_guard_weight().detach()), "guard_reach": float(self.guard_reach_value().detach()), "guard_memory": float(self.guard_memory_value().detach()), **self.far_worth_values()}

	def far_worth_values(self):
		"""{name: value} of TRAVEL's own rule numbers (spec TW, e5 for the user 2026-11-29: "start from it AND change this
		rule a bit by training"): the exponent of the discount by days (travel_exponent: 0.7..2.0, 1.3 at the start) and
		each class's gain on an object's worth (class_gain: 1/5..5, 1 at the start; class_worth_gain: TV's worth, MOVE's
		tile and a question's reward read the same one). Both are read by the prior alone
		(b1_work/e5_readings/e5_train_safe.py: the frozen trunk's outputs do not move with them), so
		campaign.policy_train_extra may name them in the heads-only stage."""
		gains = self.gain(self.class_gain).detach().tolist()
		classes = (c.ObjectClass.PICKUP, c.ObjectClass.TREASURE, c.ObjectClass.BANK, c.ObjectClass.SKILL, c.ObjectClass.BOOST, c.ObjectClass.MINE, c.ObjectClass.DWELLING, c.ObjectClass.INFO, c.ObjectClass.OTHER)
		return {"travel_exponent": float(ft.bounded(self.travel_exponent, 0.7, 2.0, 1.3, CORRECTION_STEP).detach()), **{f"worth_{kind.name.lower()}": gains[int(kind)] for kind in classes}}

	def stock_build_weight(self):
		"""How far BUILD's stockpile part (features.stock_build_gain's value_logit) counts in its prior: a bounded
		correction within 0..2, 1 at the start (e5, 2026-11-15)."""
		return ft.bounded(self.stock_weight, 0.0, 2.0, 1.0, CORRECTION_STEP)

	def give_all_exact_on(self):
		"""1.0 where GIVE_ALL's shown gain leaves the giver VCMI's kept creature (config.give_all_exact; ALPHA_GIVE_ALL_EXACT),
		else 0.0, as a tensor: multiplied in, never branched on (economy_on's rule)."""
		size = self.give_all_exact if self.give_all_override is None else torch.full_like(self.give_all_exact, float(self.give_all_override))
		return (size > 0).to(self.give_all_exact.dtype)

	def economy_on(self):
		"""1.0 where the economy's features and BUILD's new prior are read, else 0.0, as a tensor (config.build_economy;
		ALPHA_BUILD_ECONOMY): multiplied in, never branched on (a read of the device would break the CUDA step graph)."""
		size = self.build_economy if self.economy_override is None else torch.full_like(self.build_economy, float(self.economy_override))
		return (size > 0).to(self.build_economy.dtype)

	def build_prior(self, x, f, lost=None):
		"""BUILD's fixed prior [B, TO, N_BUILDINGS] (logits): build_gain x value_logit of the gold its parts (build_features'
		value) weigh, each part by its gain, + each faction's own building's bias, + the stockpile part as its own term
		(stock_build_weight x value_logit(features.stock_build_gain): 0 at the discount's floor 1); 0 with the economy off.
		The stockpile part is not folded into the gold figure (e5, 2026-11-15): value_logit is flat where a dwelling's
		figure already sits (500+), so a folded 2.7k would add under +1 logit, against +2.2 to +3.1 as its own term.
		+ features.week_correction: each entry's class weight (week_weights, 0 at the start) x how near the week's growth
		is (-1 on Monday .. +1 on Sunday)."""
		gain = lambda raw: self.gain(raw)  # noqa: E731
		gold = gain(self.build_income_gain) * f.build_value[..., 0] + gain(self.build_production_gain) * f.build_value[..., 1] + f.build_value[..., 2]
		gold = gold + ft.unit_rule_build(x, self)  # (the upgrade rule's immediate part of a dwelling upgrade: 0 with it off)
		if lost is not None:  # (charge_net: the trades' loss in the same gold, before value_logit)
			gold = gold - lost
		stock = self.stock_build_weight() * ft.value_logit(ft.stock_build_gain(x, self, f.stock_threshold))  # (the stockpile discount's part, its thresholds before the build: 0 at its floor 1)
		faction = vocab_index(x["t_faction"][:, :TO], c.FACTION_VOCAB)
		bias = (self.build_faction_start + self.build_faction_bias)[faction]
		week = ft.week_correction(x, self, faction)  # (each class's weight x how near the week's growth is: 0 at the start)
		return (gain(self.build_prior_gain) * ft.value_logit(gold) + bias + stock + week) * self.economy_on()

	def nk_follow_logs(self):
		"""(whether following is on, log rho, log (1 - rho)): the chance our choice is Nullkiller2's own (nk_follow at the
		start, within 0.0001..0.9999; its logit moved by nk_follow_shift, down by up to 3, never up: the user, 2026-11-11,
		"we can limit it to 90%", the run line's chance a cap). The shift's -3..+1 range capped at 0: exactly the start at or above
		it (a checkpoint whose shift had risen loads at the run's chance), its gradient the uncapped shift's everywhere (at
		the start too, so it can fall; a raw pushed above the cap does nothing and the prior's decay brings it back)."""
		own = self.nk_override[3]
		start = self.nk_follow if own is None else self.nk_follow.new_tensor(own)
		chance = start.clamp(1e-4, 1.0 - 1e-4)
		moved = ft.bounded(self.nk_follow_shift, -3.0, 1.0, 0.0, CORRECTION_STEP)
		shift = moved - torch.relu(moved).detach()  # (min(moved, 0) in value; the gradient moved's everywhere, so it can fall from the cap)
		logit = torch.log(chance) - torch.log1p(-chance) + shift
		return start > 0, torch.nn.functional.logsigmoid(logit), torch.nn.functional.logsigmoid(-logit)

	def night_weight(self):
		"""How far P(lost tonight) x what a lost battle takes counts in MOVE's and TRAVEL's logit priors: the expected loss
		in gold, as a pickup's gain counts. Not learned (night_gain does not require a gradient; it stays among the
		corrections for the checkpoints' and the optimizer's names): from its deploy (2026-11-10) it fell every update,
		driven by the teacher's cross-entropy alone (push_night_gain_*, 23 updates: the teacher's -0.0054 +- 0.0008,
		below 0 in 21; the policy's credit +0.00002 +- 0.00022, no sign). Reward says nothing about this scalar at this
		horizon and Nullkiller2's choice is evidence of its own follow-through, not of our expected loss tonight (GATHER's
		pattern): learnable, it is noise plus a wrong push. What it prices is corrected by measuring P (the reading's
		calibration against kills), not by a free scalar."""
		return self.gain(self.night_gain)

	def explore_gold(self):
		"""What a step revealing a sight of new land is worth (gold)."""
		return EXPLORE_GOLD * self.gain(self.explore_gain, math.log(1 / 20), MAX_LOG_GAIN)

	def garrison_cost(self):
		"""The ARMY prior's cost, in logits, of a troop move into the other army of a garrison dialog (a mine's)."""
		return ft.bounded(self.garrison_penalty, 0.0, 8.0, 4.0, CORRECTION_STEP)

	def recruit_preference(self, danger):
		"""RECRUIT's entries' order under recruit_same (normalised to its best legal entry by the forward): recruit_prior;
		under recruit_take (T, e5 for the user 2026-11-23 18:44) without the hero term, which features.recruit_entry_terms
		adds after the normalisation instead (_feature_take_before_leaving)."""
		return self.recruit_prior(danger, with_hero=not getattr(self, "recruit_take_on", False))

	def delay_weight(self):
		"""(R, switch hall_delay_charge, off in every arm: e5 for the user 2026-11-23 21:23, the views alone) the logits a hire pays a unit of its share of the pending hall's income it delays
		(features.hall_delay_lost / its price): 0..12 from 6."""
		return ft.bounded(self.delay_gain, 0.0, 12.0, 6.0, CORRECTION_STEP)

	def gather_weight(self):
		"""(G1, switch take_stronger) the logits an exchange's take or give into the stronger hero gains: 0..8 from 4."""
		return ft.bounded(self.stronger_take, 0.0, 8.0, 4.0, CORRECTION_STEP)

	def bring_weight(self):
		"""(G2, switch bring_army) the weight on value_logit(the mover's army) of a MOVE onto a stronger hero of ours: 0..2 from 1."""
		if getattr(self, "bring_two_on", False):  # (arm NCG2, e5 2026-11-24 01:50: 0..4 from 2, so it can learn either way)
			return ft.bounded(self.bring_gain, 0.0, 4.0, 2.0, CORRECTION_STEP)
		return ft.bounded(self.bring_gain, 0.0, 2.0, 1.0, CORRECTION_STEP)

	def chain_hire_weight(self):
		"""(NCT, TEST SIZE, switch town_chain) the swap that opens a hire, at the hire's worth x this: 0..4 from 3.6 (e5
		2026-11-24 02:09: sized on the replay of our 115 day-1 rows to P(the swap) 0.82 at the median; a test, not a design)."""
		return ft.bounded(self.chain_hire_gain, 0.0, 4.0, 3.6, CORRECTION_STEP)

	def chain_out_weight(self):
		"""(NCT, TEST SIZE, switch town_chain) the garrison hero's swap out, x (1 - danger), gated off while a hire is open:
		0..8 from 6 (e5 2026-11-24 02:13: sized on NK2's recorded rows to P(swap out) 0.6 at the median; a test, not a design)."""
		return ft.bounded(self.chain_out_gain, 0.0, 8.0, 6.0, CORRECTION_STEP)

	def far_town_weight(self):
		"""(spec LW, the user 2026-11-28: "keep the 'business logic' inside the graph") how much a far town's worth counts: the
		town's gold term of a far entry onto a town not ours (far_town's MOVE, ALPHA_MAP_FAR_TOWN's 1-3 turns away, and
		far_travel's TRAVEL toward one) x this, 0.25..4 from 1 (the rule as it was); the fight's return and the night not."""
		return ft.bounded(self.far_town_gain, 0.25, 4.0, 1.0, CORRECTION_STEP)

	def far_nights_value(self):
		"""(spec LW) the nights away a far MOVE's loss counts per turn of the walk (far_town's FAR_NIGHTS, the constant it
		was): 1..6 from FAR_NIGHTS (ALPHA_FAR_NIGHTS still sets the start)."""
		return ft.bounded(self.far_nights, 1.0, 6.0, FAR_NIGHTS, CORRECTION_STEP)

	def unseen_guard_weight(self):
		"""(spec LW) a rival's town whose owner no hero of ours has seen in LS_DAYS days is guarded, in far_guard, by our
		strongest hero's power x this: 0..2 from 1 (the rival taken as our equal, the rule as it was)."""
		return ft.bounded(self.unseen_guard, 0.0, 2.0, 1.0, CORRECTION_STEP)

	def guard_reach_value(self):
		"""(spec LW step 2) far_guard's reach, tiles a turn a rival hero walks home: 8..32 from LS_REACH (16)."""
		return ft.bounded(self.guard_reach, 8.0, 32.0, float(ft.LS_REACH), CORRECTION_STEP)

	def guard_memory_value(self):
		"""(spec LW step 2) far_guard's memory, days a last-seen row counts: 2..21 from LS_DAYS (7)."""
		return ft.bounded(self.guard_memory, 2.0, 21.0, float(ft.LS_DAYS), CORRECTION_STEP)

	def opening_weight(self):
		"""(arm NCO, switch opening_order) the logits HIRE's in-town entries gain x hire_want's hero-count view: 0..8 from
		OPENING_START (sized on the replay: the opening before the first MOVE in about 0.85 of day-1 seats)."""
		return ft.bounded(self.opening_gain, 0.0, 8.0, OPENING_START, CORRECTION_STEP)

	def pause_share_weight(self):
		"""(U, switch pause_past_city) the share of its value the spend pause keeps past the City Hall: 0..1 from
		PAUSE_SHARE_START (the user's "slightly less strong"; 0.75 e5's number), learnable; ALPHA_PAUSE_SHARE (a Mac arm's
		fixed share: E100 1.0, E50 0.5) overrides it."""
		fixed = os.environ.get("ALPHA_PAUSE_SHARE", "")
		if fixed != "":
			return torch.full_like(self.pause_share, float(fixed))
		return ft.bounded(self.pause_share, 0.0, 1.0, PAUSE_SHARE_START, CORRECTION_STEP)

	def take_weight(self):
		"""(T, switch recruit_take) the logits a RECRUIT into a hero of ours in the town gains, x (1 - the town's danger): the
		recruit_hero scalar at 0..8 from 4 (under the switch; recruit_prior's own 0..4 from 2 otherwise)."""
		return ft.bounded(self.recruit_hero, 0.0, 8.0, 4.0, CORRECTION_STEP)

	def recruit_prior(self, danger, with_hero=True):
		"""RECRUIT's prior logits [B, TO, N_LEVELS, N_RECRUIT_AMOUNTS, N_RECRUIT_TARGETS] (danger: our towns' [B, TO]): all
		that can be bought, into the hero visiting the town (less so as the town is threatened: defenders stay home,
		DefenceBehavior), higher levels first (Nullkiller2's BuyArmy and pickBestCreatures)."""
		level = torch.arange(c.N_LEVELS, device=self.recruit_all.device).float()
		all_of_it = (torch.arange(c.N_RECRUIT_AMOUNTS, device=level.device) == c.N_RECRUIT_AMOUNTS - 1).float()
		hero = (torch.arange(c.N_RECRUIT_TARGETS, device=level.device) == 1).float()
		safe = (1 - danger.clamp(0, 1))[:, :, None, None, None]
		return (
			ft.bounded(self.recruit_level, 0.0, 1.0, 0.4, CORRECTION_STEP) * level[:, None, None]
			+ ft.bounded(self.recruit_all, 0.0, 4.0, 2.0, CORRECTION_STEP) * all_of_it[None, :, None]
			+ (ft.bounded(self.recruit_hero, 0.0, 4.0, 2.0, CORRECTION_STEP) * hero[None, None, :] * safe if with_hero else 0.0)
		)

	# (W1, e5 2026-11-23 21:14: in a safe town about half of ARMY's mass lands on hero -> town entries by their NUMBER, 5.6 at
	# -0.36 against 1.9 town -> hero at +0.64: the accident that garrisons our towns today; left as it is until town
	# defence has a rule of its own)
	def army_prior(self, hero_strength):
		"""ARMY's prior logits [B, HD, A, HD, N_ARMY_AMOUNTS] (hero_strength: our heroes' log strength [B, HO]): leaving
		our troops in a garrison not a town's costs (garrison_cost); a whole stack from a town's garrison into a hero
		there gains, and between heroes toward the stronger one (Nullkiller2's pickBestCreatures: the main hero gathers)."""
		device = hero_strength.device
		holders, everything = torch.arange(HD, device=device), (torch.arange(c.N_ARMY_AMOUNTS, device=device) == c.ArmyAmount.ALL)
		hero, town = holders < HO, (holders >= HO) & (holders < HO + TO)
		into_other = ((holders < c.OTHER_ARMY)[:, None] & (holders == c.OTHER_ARMY)[None, :]).float()[:, None, :, None]
		town_to_hero = (town[:, None] & hero[None, :]).float()[:, None, :, None] * everything.float()
		toward = 2 * torch.sigmoid(2 * (hero_strength[:, None, :] - hero_strength[:, :, None])) - 1  # [B, from, to]: + toward the stronger
		toward = F.pad(toward * (1 - torch.eye(HO, device=device)), (0, HD - HO, 0, HD - HO))[:, :, None, :, None] * everything.float()
		return (
			-self.garrison_cost() * into_other + ft.bounded(self.army_take, 0.0, 4.0, 1.5, CORRECTION_STEP) * town_to_hero
			+ ft.bounded(self.army_gather, 0.0, 4.0, 1.0, CORRECTION_STEP) * toward
		)

	def hall_weights(self):
		"""(batch 2, e5 for the user 2026-11-23) (the hall chain target's BUILD bonus, 2 at the start, 0..4; a save's cost a
		day until the target is affordable, 0.5 at the start, 0..2): the save entry = the target's own BUILD prior + the
		bonus - the cost x features.days_to_afford."""
		if getattr(self, "hall_city_only_on", False) or getattr(self, "hall_wide_on", False):  # (H1, e5 for the user 2026-11-23 18:21: the bonus in the middle of a wider bound, 4 at the start, learnable both ways; hall_wide (NC, 21:23): the same bound with the mark on every hall, the Capitol's chain included)
			return ft.bounded(self.hall_bonus, 0.0, 8.0, 4.0, CORRECTION_STEP), ft.bounded(self.save_day_cost, 0.0, 2.0, 0.5, CORRECTION_STEP)
		return ft.bounded(self.hall_bonus, 0.0, 4.0, 2.0, CORRECTION_STEP), ft.bounded(self.save_day_cost, 0.0, 2.0, 0.5, CORRECTION_STEP)

	def idle_weight(self):
		"""(A1, switch recruit_idle, e5 for the user 2026-11-23 18:1x) the logits a RECRUIT into the garrison of a town with no
		hero of ours to lead it pays, x (1 - the town's danger): 6 at the start, 0..12."""
		return ft.bounded(self.recruit_idle, 0.0, 12.0, 6.0, CORRECTION_STEP)

	def force_loss_scale(self):
		"""(charge_linear) the logits a force buy pays a unit of (what its trades lose of Φ / the purchase's price): LINEAR in
		that ratio (the user, 2026-11-23: no log scale on a loss), 3 at the start, 0..10."""
		if getattr(self, "force_loss_15_on", False):  # (the user via e5, 2026-11-23 11:5x: "the initial aversion to trades should be a bit stronger": start 15, 0..30)
			return ft.bounded(self.force_loss, 0.0, 30.0, 15.0, CORRECTION_STEP)
		if getattr(self, "force_loss_high_on", False):  # (H3, e5 for the user 2026-11-23 10:0x: start 10, 0..30: a choice must sit ~6 logits under the alternatives to happen less than once a game)
			return ft.bounded(self.force_loss, 0.0, 30.0, 10.0, CORRECTION_STEP)
		return ft.bounded(self.force_loss, 0.0, 10.0, 3.0, CORRECTION_STEP)

	def army_take_value(self):
		"""army_take's value in logits (a whole stack from a town's garrison into a hero there; 1.5 at the start)."""
		return ft.bounded(self.army_take, 0.0, 4.0, 1.5, CORRECTION_STEP)

	def army_slot_priors(self):
		"""Schema 16's ARMY priors (2026-11-07), each learned from where it starts: (a move within one army -5: on the
		learned part, so a decision with only those keeps ARMY's type score; an entry legal only as a swap -3; the target
		slot VCMI would have taken +4, as the encoder took it before: 93% against 4 others; a swap's slot -2; ONE's
		second half, all but one moving, -5: ONE moved one creature until now)."""
		step = CORRECTION_STEP
		return (ft.bounded(self.army_within, -10.0, 0.0, -5.0, step), ft.bounded(self.army_swap, -8.0, 2.0, -3.0, step),
			ft.bounded(self.slot_default, 0.0, 8.0, 4.0, step), ft.bounded(self.slot_swap, -6.0, 2.0, -2.0, step),
			ft.bounded(self.slot_stay, -10.0, 2.0, -5.0, step))

	def swap_priors(self):
		"""Schema 16's swaps priced by the power they move (2026-11-08: its first games swapped a whole stack into a full
		hero 12 times a game, the slot given away at random: 58% gave more AI value than they took, -106k in 35 games;
		the weakest given, +357k; and two heroes of one stack each swapped them back and forth, up to 8 times an exchange),
		each learned from where it starts: a whole stack swapping into a full army x its gain (swap_terms, per log of
		power: 1, 0..3); its slot x what it gives up beyond the best choice (-2 per log of power, -4..0); a hero's last
		stack swapped away (-6, -10..0: Nullkiller2 never does it, it keeps a creature; at -4 the shuffles' recorded
		choices still had p 0.09, from 0.50)."""
		step = CORRECTION_STEP
		return (ft.bounded(self.swap_gain, 0.0, 3.0, 1.0, step), ft.bounded(self.swap_slot, -4.0, 0.0, -2.0, step),
			ft.bounded(self.last_swap, -10.0, 0.0, -6.0, step))

	def multi_priors_16(self):
		"""Schema 16's MULTI kinds' starts [SPLIT_SINGLES, MERGE_ALL, GARRISON_SWAP], each -4 (rare until the teacher's
		or a human's labels, or their outcomes, lift them), learned."""
		step = CORRECTION_STEP
		return torch.stack([ft.bounded(raw, -10.0, 4.0, -4.0, step) for raw in (self.multi_split, self.multi_merge, self.multi_garrison)])

	def hero_table_values(self):
		"""M: each hero type's learned correction to its tier [HERO_TYPE_VOCAB + 1], 0 at the start, within -8..8."""
		return ft.bounded(self.hero_table, -8.0, 8.0, 0.0, CORRECTION_STEP)

	def book_values(self):
		"""M: the spellbook entry's prior for the main hero by own score (10 at the start, 0..12) and for any other hero of
		ours (-1 at the start, -6..2), in logits; a hero with a book has no legal entry."""
		return ft.bounded(self.book_main, 0.0, 12.0, 10.0, CORRECTION_STEP), ft.bounded(self.book_other, -6.0, 2.0, -1.0, CORRECTION_STEP)

	def book_prior(self, main):
		"""M: BUY's spellbook prior [B, HO] (book_values by f.main)."""
		on_main, other = self.book_values()
		return torch.where(main, on_main, other)

	def chest_main_xp_value(self):
		"""M: the main hero's (by own score) bonus on a Treasure Chest's experience, in logits (4.5 at the start, 0..6): over
		Nullkiller2's gold under pressure (select_weight, 2.95 live) by 1.5 on day 0; learned at the prior scalars' step."""
		return ft.bounded(self.chest_main_xp, 0.0, 6.0, 4.5, CORRECTION_STEP)

	def town_bonus_value(self):
		"""M: the town bonus of a hero native to one of our towns, 2 at the start, within 0..4."""
		return ft.bounded(self.town_bonus, 0.0, 4.0, 2.0, CORRECTION_STEP)

	def exchange_close_start(self):
		"""END's starting preference in an EXCHANGE decision (the fresh run, 2026-11-18): EXCHANGE_CLOSE_START at the start,
		within 0..6, learned at the prior scalars' step."""
		return ft.bounded(self.exchange_close, 0.0, 6.0, EXCHANGE_CLOSE_START, CORRECTION_STEP)

	def exchange_close_term(self, kind):
		"""[B]: END's score's term at each decision: exchange_close_start at an EXCHANGE decision when exchange_close_on, else
		exactly 0 (a turn decision's END, and every decision with it off)."""
		return self.exchange_close_on * (kind == c.DecisionKind.EXCHANGE).to(self.exchange_close.dtype) * self.exchange_close_start()

	def multi_garrison_out_start(self):
		"""GARRISON_SWAP's start on the pure OUT rows (deploy 85, garrison_out_rows): 0 at the start (a plain option, like
		END), within -10..4, learned at the prior scalars' step; every other GARRISON_SWAP row keeps multi_garrison's."""
		return ft.bounded(self.multi_garrison_out, -10.0, 4.0, 0.0, CORRECTION_STEP)

	@staticmethod
	def garrison_out_rows(x):
		"""GARRISON_SWAP's pure OUT towns [B, TO] (deploy 85): the town's garrison hero is ours (one of our hero tokens,
		garrisoned) with movement left, and the gate (the visitor's place, t_visiting) is empty: the swap only lets the hero
		out. No rival condition (e5 2026-11-16: leaving is priced where it belongs, in MOVE's and TRAVEL's night and the
		town's defence terms). Going in, and a swap with a visitor at the gate, are not OUT rows."""
		token = x["t_garrison_hero"][:, :TO]
		idx = token.clamp(0, HO - 1).long()
		ours = x["h_present"][:, :HO] & (x["h_owner"][:, :HO] == c.OWNER_SELF) & x["h_garrisoned"][:, :HO].bool() & (x["h_move"][:, :HO] > 0)
		return (token >= 0) & (token < HO) & ours.gather(1, idx) & (x["t_visiting"][:, :TO] < 0)

	def nk2_weights(self):
		"""The learnable weights of Nullkiller2's habits: (a skill score point, an upgrade, a wanted spellbook, the pause)."""
		bound = lambda raw, high, start: ft.bounded(raw, 0.0, high, start, CORRECTION_STEP)  # noqa: E731
		pause = bound(self.pause_weight, 12.0, 6.0) if getattr(self, "spend_pause_on", False) else bound(self.pause_weight, 4.0, 2.0)  # (spend_pause, the user 2026-11-23 18:25: a stronger soft pause, on every gold purchase off the hall path: features.spend_charges)
		return bound(self.skill_weight, 2.0, 1.0), bound(self.upgrade_bias, 4.0, 1.5), bound(self.book_bias, 4.0, 2.0), pause

	def pull_weights(self):
		"""Nullkiller2's plans across days, weak and easy to drop (the user, 2026-10-28): each a weight from 0.5 (logits a
		tanh of the gold at stake, PULL_SCALE) that can fall to 0 or rise to 2: (home: a main hero to a town of ours that can
		reinforce it, defend: to a town of ours under threat, ferry: a scout with troops to a main hero, hire, trade)."""
		weak = lambda raw: ft.bounded(raw, 0.0, 2.0, 0.5, CORRECTION_STEP)  # noqa: E731
		return weak(self.pull_home), weak(self.pull_defend), weak(self.pull_ferry), weak(self.hire_weight), weak(self.trade_weight)

	def safety_weight(self):
		"""Nullkiller2's rule as MOVE's prior: it never starts a fight it cannot win (its isSafeToVisit), so a tile whose
		fight is hopeless by every estimate (tile_features' hopeless: 1 at a guard 54x the hero's strength) costs this many
		logits a unit: 6 at the start, 0..12 (2026-11-04: with the mixer's -3 alone, joint7's heroes with less than 1,000
		gold of army still attacked 193 times in 30 games and lost 98%, the median such tile only -1.3 logits down)."""
		return ft.bounded(self.safety, 0.0, 12.0, 6.0, CORRECTION_STEP)

	def trade_cost_weight(self):
		"""The weight of what a trade loses, its gold of worth as value_logit prices every change of Φ (1 at the start,
		0..2): TRADE's prior (features.trade_options; the user, 2026-11-04: every trade is dumb unless it buys what could
		not be bought without it) and the trades a purchase short of resources makes (features.purchase_trades). joint7
		traded 135 times a game, 77% with no purchase that day, ~900 of Φ a trade at the median. 2026-11-05: at 0.5 x
		log(1 + lost / 1000), a 4,000 loss 0.8 logits against value_logit's 3.3 for a 4,000 gain, a fifth of the
		purchases traded for themselves, ~5,200 of worth each, ~150,000 a game (joint7 v1024's games). TRADE's bonus for
		a trade that unlocks a purchase (2 logits) went then too: with the purchase trading for itself at the full
		charge, TRADE and then BUILD came 2 logits cheaper than BUILD alone, and TRADE rose from 4 to 23 a game, 61% of
		them with nothing bought that day."""
		return ft.bounded(self.trade_cost, 0.0, 2.0, 1.0, CORRECTION_STEP)

	def trade_waste_weight(self):
		"""What a TRADE that unlocks no purchase (features.trade_options: a building, a creature for hire or a hero for hire
		we cannot pay for now and can after it) costs beside what it loses, in logits (5 at the start, 0..10; the user,
		2026-11-05: any trade that is not part of a buy or a hire is suspect)."""
		return ft.bounded(self.trade_waste, 0.0, 10.0, 5.0, CORRECTION_STEP)

	def recruit_yes_weight(self):
		"""What YES to a dwelling's "Would you like to recruit?" gains, in logits (4 at the start, 0..8): Nullkiller2 answers
		every unguarded yes/no YES (AIGateway::showBlockingDialog), and YES costs nothing here (the window it opens offers
		0 too: AlphaMapAI::showRecruitmentDialog). joint7 had answered NO to 467 of 481 of them with creatures for hire and
		the gold for one (2026-11-04: one player refused the same 14 Troglodytes on six days, with 1,100 to 4,100 gold)."""
		return ft.bounded(self.recruit_yes, 0.0, 8.0, 4.0, CORRECTION_STEP)

	def visit_yes_weight(self):
		"""What YES gains, in logits (4 at the start, 0..8), at a border guard ("pass?": YES removes it, we hold its key), a
		Seer's Hut's or a Quest Guard's "complete the quest?" (asked only when we can: CGSeerHut::onHeroVisit; a Quest
		Guard then lets us through) and a Tree of Knowledge's level for its price: Nullkiller2 answers them YES
		(AIGateway::showBlockingDialog: border and quest guards always). joint7 answered NO to all of the first 150
		(2026-11-04: one hero asked 53 times in 15 days at the same Quest Guard)."""
		return ft.bounded(self.visit_yes, 0.0, 8.0, 4.0, CORRECTION_STEP)

	def artifact_cost_weight(self):
		"""What an ARTIFACT move loses before what it gains, in logits (5 at the start, 0..12): a move that changes nothing
		of Φ is worse than none. The first schema-13 games handed artifacts back and forth, 460-1,417 moves a game: END's
		learned logit in an exchange sits near -3 (the model ends exchanges rarely, the 8 steps filled with what is legal),
		so a move must score under it; at 5 a move that changes nothing loses to END ~9 in 10 and a +2 sword for a main
		hero leading 20k (~900 gold of Φ) still wins ~6 in 10."""
		return ft.bounded(self.artifact_cost, 0.0, 12.0, 5.0, CORRECTION_STEP)

	def select_weight(self):
		"""What Nullkiller2's pick among a selection's components gains, in logits (3 at the start, 0..8; nk2_select)."""
		return ft.bounded(self.select_pick, 0.0, 8.0, 3.0, CORRECTION_STEP)

	def block_share(self):
		"""How much of what a wandering monster blocks counts for its fight (x P(win)): 0.5 at the start, 0..1."""
		return ft.bounded(self.block_weight, 0.0, 1.0, 0.5, CORRECTION_STEP)

	def couplings(self):
		"""(how much what the tables offer keeps a turn from ending, how much what MOVE offers holds TRAVEL back)."""
		return ft.bounded(self.end_coupling, 0.0, 4.0, 1.5, CORRECTION_STEP), ft.bounded(self.travel_coupling, 0.0, 4.0, 2.0, CORRECTION_STEP)

	@staticmethod
	def subtype_column(subtype):
		return torch.where((subtype >= 0) & (subtype < PRIOR_SUBTYPES), subtype, torch.full_like(subtype, PRIOR_SUBTYPES))

	def object_gold(self, obj, subtype, town_value=None):
		"""What visiting each object is worth in gold: Nullkiller2's score (with its subtype's where the table has one;
		a town's: town_value where given) x its gain, + its delta. Whether it may be taken is the caller's gate."""
		index = vocab_index(obj, c.OBJECT_VOCAB)
		score = self.object_score[index] + self.subtype_score[index, self.subtype_column(subtype)]
		if town_value is not None:
			score = torch.where(obj == ft.OBJ_TOWN, town_value, score)
		gain = self.gain(self.object_gain + self.object_type_gain(index).squeeze(-1))
		raw_delta = self.object_type_delta(index).squeeze(-1) + self.object_subtype_delta(ft.object_pair(self.pairs, obj, subtype)).squeeze(-1)
		return score * gain + ft.bounded(raw_delta, -5000.0, 5000.0, 0.0, CORRECTION_STEP)

	def artifact_price_shift(self, obj, subtype):
		"""(spec AP, switch artifact_price) what object_gold of a map artifact (object ARTIFACT_OBJECT; its subtype the
		artifact's id, VCMI's subID) changes by at its real price: (the artifact's price, vocab.artifact_prices as the reward
		and Φ pay it: war machines half, the spellbook its price) - object_gold's score (object_values.csv's 2,500), x
		object_gold's gain; its learned delta (object_subtype_delta) on top as before. 0 for any other object, an id past
		the vocabulary, and with the switch off. Added by the callers that price a target (tile_features, TV's worth, a
		question's reward), never inside object_gold: tile_known and map_objects, the frozen body's inputs, read that."""
		if not getattr(self, "artifact_price_on", False):
			return torch.zeros(obj.shape, device=obj.device)
		index = vocab_index(obj, c.OBJECT_VOCAB)
		score = self.object_score[index] + self.subtype_score[index, self.subtype_column(subtype)]
		known = (obj == ARTIFACT_OBJECT) & (subtype >= 0) & (subtype < c.ARTIFACT_VOCAB)
		price = self.artifact_price[subtype.clamp(min=0, max=c.ARTIFACT_VOCAB - 1)]
		gain = self.gain(self.object_gain + self.object_type_gain(index).squeeze(-1))
		return torch.where(known, (price - score) * gain, torch.zeros_like(score))


	def class_worth_gain(self, obj):
		"""(spec TW, b1's catch 2026-11-29) the gain on an object's worth by its class (class_gain: 1 at the start), for
		every caller that prices a target (TV's worth, MOVE's tile, a question's reward): one worth at every distance
		while the gain trains. 1 for a town, a hero, a wandering monster and no object (B2 and the fight price those)."""
		gain = self.gain(self.class_gain)[ft.moved(ft.CLASS_OF, obj.device)[vocab_index(obj, c.OBJECT_VOCAB)]]
		return torch.where((obj >= 0) & (obj != ft.OBJ_TOWN) & (obj != ft.OBJ_HERO) & (obj != ft.OBJ_MONSTER), gain, torch.ones_like(gain))
	def primary_site(self, obj):
		"""(spec PS) whether each object [...] is a primary site priced by its hero (the switch on): bool [...]."""
		if not getattr(self, "primary_sites_on", False):
			return torch.zeros(obj.shape, dtype=torch.bool, device=obj.device)
		return (obj >= 0) & (self.primary_site_slot[vocab_index(obj, c.OBJECT_VOCAB)] >= 0)

	def bank_guards(self, obj, subtype):
		"""A creature bank's guards as a player knows them (priors/bank_guards.csv): (expected strength, expected hit
		points), 0 for anything else."""
		guard = self.bank_guard[vocab_index(obj, c.OBJECT_VOCAB), self.subtype_column(subtype)]
		return guard[..., 0], guard[..., 1]

	# ---- make_custom_features ----

	def forward(self, x, windows):
		return self.make_custom_features(x, windows)

	def make_custom_features(self, x, windows):
		"""Every hand-made feature of a batch of decisions, in order; windows: our heroes' windows to compute (flat
		decision x OWN_HEROES + hero indices, CampaignModel.windows)."""
		f = Features()
		f.phi_parts, f.phi_total = ft.empire_value(x, self)
		f.resource_worth = self.resource_worth(x)
		f.phi = ft.phi_features(f.phi_parts, f.phi_total)
		f.hero_counts, f.hero_power, f.hero_gold, f.hero_health = ft.army(x["h_army_creature"], x["h_army_count"], x["h_detailed"], self)
		f.hero_strength = ft.hero_strength(x["h_primary"], f.hero_power)
		# What each hero of ours makes of the army it leads (Φ's: its attack, defense and spells; features.army_multiplier)
		f.hero_multiplier = ft.hero_multipliers(x["h_primary"][:, :HO], x["h_artifacts"][:, :HO], self)
		f.hero_worth = ft.hero_worth(x, self)
		if getattr(self, "primary_sites_on", False):  # (spec PS: each primary site's worth to each hero of ours, [B, HO, OBJECT_VOCAB])
			f["primary_site_worth"] = ft._feature_primary_site_worth(x, self)
		f.level_gain = ft.level_gains(x, self)
		f.town_counts, f.town_power, f.town_gold, f.town_health = ft.army(x["t_garrison_creature"], x["t_garrison_count"], x["t_detailed"], self)
		f.town_strength = self.town_strength(x, f.town_power)
		if getattr(self, "far_guard_on", False):  # (far_guard, e5 for the user 2026-11-28 10:09: each rival town's guard by our turns to it, features.far_guard)
			own = x["h_present"][:, :HO] & (x["h_owner"][:, :HO] == c.OWNER_SELF)
			strongest = torch.where(own, f.hero_strength[:, :HO], torch.full_like(f.hero_strength[:, :HO], -30.0)).amax(dim=1)
			f["far_guard"] = ft.far_guard(x, f.hero_strength, ft.last_seen_strength(x, self), strongest, self.unseen_guard_weight(), self.guard_reach_value(), self.guard_memory_value())
			f["visitor_once"] = ~ft._feature_visitor_is_garrison(x)
		# The armies' fighting numbers (features.army_battle; a hero's attack and defense add its primary skills'), and our
		# heroes' spell damage a round (features.spell_damage): tile_features' damage-race estimates of a fight
		f.hero_damage, f.hero_attack, f.hero_defense = ft.army_battle(x["h_army_creature"], x["h_army_count"], x["h_detailed"], self)
		primary = x["h_primary"].clamp(min=0).float()
		f.hero_attack, f.hero_defense = f.hero_attack + primary[..., 0], f.hero_defense + primary[..., 1]
		f.hero_spells = ft.spell_damage(x, self)
		f.town_damage, f.town_attack, f.town_defense = ft.army_battle(x["t_garrison_creature"], x["t_garrison_count"], x["t_detailed"], self)
		# The armed objects that fight a hero stepping on them (schema 11's a_*: garrisons not ours), as a human sees them
		# (a record from before: none, zeros)
		armed = torch.where(x["a_present"].unsqueeze(-1) & (x["a_count"] > 0), x["a_creature"], torch.full_like(x["a_creature"], -1))
		_, f.armed_power, f.armed_gold, f.armed_health = ft.army(armed, x["a_count"], x["a_detailed"], self)
		f.armed_damage, f.armed_attack, f.armed_defense = ft.army_battle(armed, x["a_count"], x["a_detailed"], self)
		f.town_value = self.town_value(x)
		f.town_danger = ft.town_danger(x, f.hero_strength, f.town_strength)
		f.emptied_danger = ft.emptied_danger(x, f.hero_strength)
		f.left_danger = ft.left_danger(x, f.hero_strength, f.town_strength)  # (bundle 60's town guard)
		f.map_worth, f.map_gate, f.map_monster_power = self.map_objects(x)
		f.object_counts = ft.object_counts(x)
		f.last_hero, f.last_town = ft.last_actors(x)
		# Nullkiller2's brain (features.py): its roles, skill scores, gold pressure and pause, buildings, upgrades, spellbook;
		# its plans across days as weak pulls: reinforcements in our towns, their stakes, hiring, trading toward a building
		if self.main_on:  # (M: the mains by their own scores, not their fighting strength; HIRE's bonus for a new main)
			factions = ft.our_factions(x)
			f.main_score = ft.main_scores(x["h_type"][:, :HO], x["h_primary_base"], x["h_skills"][:, :HO], x["h_exp"][:, :HO], factions, self)
			tavern_level = ft.level_value(x["g_tavern_primary"], x["g_tavern_skills"], x["g_tavern_exp"], self)
			tavern_score = ft.main_scores(x["g_tavern"], x["g_tavern_primary"], x["g_tavern_skills"], x["g_tavern_exp"], factions, self)
			ours = x["h_present"][:, :HO] & (x["h_owner"][:, :HO] == c.OWNER_SELF)
			f.hire_main = ft.main_hire_bonus(tavern_score, f.main_score, ours, tavern_level) * (x["g_tavern"] >= 0).float()
			f.army_main = ft.hero_roles(x, f.hero_strength)  # (the network's inputs keep the strongest army's hero: e5 18:52's form)
			f.main = ft.hero_roles(x, f.main_score)  # (every prior reads the new main)
		else:
			f.main = ft.hero_roles(x, f.hero_strength)
			f.army_main = f.main
		f.skill_scores = ft.skill_scores(x, f.main, self)  # (the level-up's prior: Nullkiller2's tables; M: its MAIN table for the main by own score)
		f.skill_scores_input = ft.skill_scores(x, f.army_main, self) if self.main_on else f.skill_scores  # (the network's input, v1's nk2_option: by the army's main, as before)
		f.gold_pressure = ft.gold_pressure(x, self)
		f.recruit_pause = ft.recruit_pause(x, f.gold_pressure, f.town_danger)
		f.recruit_pause_charge = ft.pause_charge(x, self, f)  # (U: the pause past the City Hall, the charges' only; off: recruit_pause)
		f.build_rewards, f.upgrade_gains, f.spellbook_wanted = ft.build_rewards(x, self), ft.upgrade_gains(x, self), ft.spellbook_wanted(x, f.main)
		f.reinforcements, f.town_stakes = ft.reinforcements(x, self, f.town_gold), ft.town_stakes(x, self, f.town_gold)
		f.town_take_gain, f.town_stakes = self._no_town_prior(x, f.phi_total, f.town_stakes)
		f.hire_want = ft.hire_want(x, f.gold_pressure, f.town_danger, ft.object_classes(x))
		f.tavern_worth = ft.tavern_worth(x, self)
		f.stock_threshold = ft.stock_thresholds(x, self)  # (the stockpile discount's thresholds, empire.stock_thresholds')
		f.hire_gain = ft.hire_gain(x, self, f.tavern_worth)  # (the stockpile part not shown (e5, 2026-11-15: at a late pile it would flip a hire from -2.6 to ~+1.7); the reward counts it)
		f.economy = ft.economy_features(x, self)
		f.build_entry, f.build_value = ft.build_features(x, self, f.economy)
		f.danger = ft.danger_features(x, self, f)
		f.trade_needs = ft.trade_needs(x, self)
		f.trade_options = ft.trade_options(x, self)
		f.build_trade, f.recruit_trade, f.recruit_short = ft.purchase_trades(x, self)
		f.area_centres = ft.centres(x, TG)
		f.travel_prior, f.travel_logits, f.travel_gold, f.travel_logits_view = self.travel_prior(x, f)
		if windows.shape[0] > 0:
			f.update(self.tile_features(x, windows, f))
		f.option_prior, f.option_features = self.option_knowledge(x, f)
		f.artifact_prior = self.artifact_prior(x, f)
		f.multi_prior = self.multi_prior(x, f)
		return f

	def question_guards(self, x, f):
		"""A question's guards (schema 11: d_guard_*; the user, 2026-11-04: a battle decided as a MOVE's fight is, an offer to
		join easy to take): the hero asked (d_hero) against them by tile_features' estimates (army, total, race, spells),
		their hopeless view and the fight's value (its experience and a guarded object's worth, the bank's reward, as often
		as we win; its losses as fight_return counts them); and what taking them is worth (at cost + u) less the join
		option's price. (the fight's features [B, 6], its prior [B]: value_logit of its value less safety x hopeless, as
		MOVE's; the join's features [B, 3], its prior [B])."""
		hero = x["d_hero"].clamp(min=0, max=HO - 1)  # (our hero asked; with none, its options carry no battle or join)

		def asked(values):  # [B] of a [B, H or HO] per-hero value
			return values.gather(1, hero.unsqueeze(1)).squeeze(1)

		guards = torch.where(x["d_guard_count"] > 0, x["d_guard_creature"], torch.full_like(x["d_guard_creature"], -1))
		_, power, gold, health = ft.army(guards, x["d_guard_count"], x["d_guard_detailed"], self)
		damage, attack, defense = ft.army_battle(guards, x["d_guard_count"], x["d_guard_detailed"], self)
		theirs = torch.log1p(power)
		ours = (asked(f.hero_health), asked(f.hero_damage), asked(f.hero_attack), asked(f.hero_defense))
		ratios = torch.stack(
			[
				torch.log1p(asked(f.hero_power)) - theirs, asked(f.hero_strength) - theirs,
				ft.race_strength(*ours, health, damage, attack, defense), ft.race_strength(*ours, health, damage, attack, defense, asked(f.hero_spells)),
			],
			dim=-1,
		)  # [B, 4]
		hopeless = ft.hopeless(ratios.amax(dim=-1))
		win = ft.win_chance(ratios[:, 1], ft.bounded(self.fight_sharpness, 0.5, 8.0, 4.0, CORRECTION_STEP))
		loss = ft.expected_loss(ratios[:, 1], torch.ones_like(win))
		obj = x["d_object"]
		if getattr(self, "fight_measured_on", False):  # (fight_measured: a wandering monster's question only; a bank's guards as before, e5 07:22)
			heroless = obj == ft.OBJ_MONSTER
			win = torch.where(heroless, ft.win_chance_measured(ratios[:, 1]), win)
			loss = torch.where(heroless, ft.expected_loss_measured(ratios[:, 1], torch.ones_like(win)), loss)
		# A bank's reward (a mine's, a dwelling's): never a monster's question's (a join; d_object the monster, or our hero
		# itself on a step into its zone, or a town: object_gold of a hero was -760, a fake loss on 41 of 69 questions)
		holds = (obj >= 0) & (obj != ft.OBJ_MONSTER) & (obj != ft.OBJ_HERO) & (obj != ft.OBJ_TOWN) & ~x["o_join"].any(dim=-1)
		worth = self.object_gold(obj, x["d_subtype"]) + self.artifact_price_shift(obj, x["d_subtype"])
		if getattr(self, "primary_sites_on", False):  # (spec PS: a primary site at what its points add to the asked hero, in place of object_gold)
			site = f["primary_site_worth"].gather(1, hero[:, None, None].expand(-1, 1, f["primary_site_worth"].shape[-1])).squeeze(1)  # [B, V]
			worth = torch.where(self.primary_site(obj), site.gather(1, vocab_index(obj, c.OBJECT_VOCAB)[:, None]).squeeze(1), worth)
		reward = worth * self.class_worth_gain(obj) * holds  # (spec AP: an artifact at its price)
		gain = ft.experience_value(asked(x["h_exp"].clamp(min=0).float()), health, asked(f.level_gain), self)
		at_stake = asked(f.hero_worth) + (HERO_HIRE_COST - self.hero_base) * self.gain(self.hero_value)
		fight = ft.fight_return(win, loss, asked(f.hero_gold), at_stake, gain) + win * reward
		price = (x["o_amount"].clamp(min=0).float() * x["o_join"]).sum(dim=-1)
		joined = gold - price
		return (
			torch.cat([ft.strength_view(ratios), hopeless.unsqueeze(-1), torch.tanh(ft.value_logit(fight) / 4).unsqueeze(-1)], dim=-1),
			ft.value_logit(fight) - self.safety_weight() * hopeless,
			torch.stack([torch.log1p(gold / 1000.0), torch.log1p(price / 1000.0), torch.tanh(ft.value_logit(joined) / 4)], dim=-1),
			ft.value_logit(joined),
		)

	def nk2_yes(self, x):
		"""What YES gains [B] where Nullkiller2 answers YES and joint7 had answered NO (2026-11-04): a dwelling's "recruit?"
		(recruit_yes_weight), a guard's "pass?", a quest's "complete it?", a Tree of Knowledge's level (visit_yes_weight);
		0 elsewhere, and wherever an option fights or takes the question's creatures."""
		obj = x["d_object"]
		plain = ~(x["o_battle"] | x["o_join"]).any(dim=-1)
		of = lambda objects: (functools.reduce(torch.logical_or, [obj == o for o in objects]) & plain).float()  # noqa: E731
		return of(ft.DWELLING_OBJECTS) * self.recruit_yes_weight() + of(ft.VISIT_OBJECTS) * self.visit_yes_weight()

	def nk2_select(self, x, f):
		"""Nullkiller2's pick among a selection's components [B, O], x select_weight (AIGateway::showBlockingDialog): the
		last one, but a Treasure Chest's gold (two components, the first a resource) for a hero not its main one or under
		gold pressure (as smooth as the pressure); 0 where no option is a component."""
		component = x["option_mask"] & (x["o_kind"] == int(c.OptionKind.COMPONENT))
		index = torch.arange(component.shape[1], device=component.device)
		count = component.sum(dim=-1, keepdim=True)
		last, first = (component & (index == count - 1)).float(), (component & (index == 0)).float()  # (AlphaMapAI lists the components first, then a NO)
		hero = x["d_hero"].clamp(0, HO - 1)
		main = (f.main.gather(1, hero.unsqueeze(1)).squeeze(1) & (x["d_hero"] >= 0)).float()
		chest = ((count.squeeze(-1) == 2) & (x["o_type"][:, 0] == int(c.ComponentType.RESOURCE))).float()
		gold = (chest * torch.maximum(1 - main, torch.sigmoid(10 * (f.gold_pressure - ft.MAX_GOLD_PRESSURE)))).unsqueeze(-1)
		pick = self.select_weight() * (gold * first + (1 - gold) * last)
		if self.main_on:  # (M, the user 2026-11-16: "maybe add a main hero bonus as well there for the xp": the main's chest experience, learned)
			pick = pick + self.chest_main_xp_value() * (chest * main).unsqueeze(-1) * last
		return pick

	def nk2_amount(self, x):
		"""Nullkiller2 buys all it can at a dwelling (AIGateway::recruitCreatures): its largest amount option [B, O], x the
		town's recruit_all weight (the same habit there: recruit_prior)."""
		amounts = x["option_mask"] & (x["o_kind"] == int(c.OptionKind.AMOUNT))
		value = torch.where(amounts, x["o_amount"], torch.full_like(x["o_amount"], -1))
		most = amounts & (value == value.amax(dim=-1, keepdim=True)) & (value > 0)
		return most.float() * ft.bounded(self.recruit_all, 0.0, 4.0, 2.0, CORRECTION_STEP)

	def multi_gain(self, x, f):
		"""What each MULTI entry does to Φ [B, TO, N_MULTI] (gold; c.MultiKind; the user, 2026-11-05: multi-actions biased
		by what they gain): RECRUIT_ALL every creature the town has for hire we can pay for, the highest level first (each
		town's from all of our resources), at its worth (cost + u) x unled_share for its cost and the u it was worth for
		hire: its worth x (unled_share - 1), a little below 0. The others as Φ prices a hero's army (features.led_values:
		its worth x the hero's multiplier x its movement, and its make-up's morale), the armies joined: RECRUIT_ALL_HERO the
		visiting hero's army with the creatures bought, less their worth; GATHER its army with what of the garrison VCMI's
		bulk move takes (features.bulk_moves: onto its creature or into a free slot), less that at unled_share and what
		it adds to the town's expected loss (gather_loss); GIVE_ALL (rows 0 and 1: the exchange's receiving hero,
		x_heroes' first and second) the receiver's army with what of the other's the bulk move takes, and the other's
		left, less both apart. The multipliers are Φ's (f.hero_multiplier: features.hero_multipliers)."""
		b = x["g_day"].shape[0]
		have = x["g_resources"][:, None, :].clamp(min=0).float().expand(b, TO, -1)  # [B, TO, R]
		creatures = x["t_available_creature"][:, :TO]  # [B, TO, LV]
		index = vocab_index(creatures, c.CREATURE_VOCAB)
		counts = x["t_available"][:, :TO].clamp(min=0).float() * (creatures >= 0)
		def recruited(into):  # (executeMulti's: the highest level first, a level the army has no slot for left out)
			cash, free = have, (into < 0).sum(dim=-1)  # [B, TO]
			worth, bought = torch.zeros(b, TO, device=have.device), []
			for level in reversed(range(c.N_LEVELS)):
				creature = creatures[:, :, level]
				cost = self.creature_resources[index[:, :, level]]  # [B, TO, R]
				afford = torch.where(cost > 0, torch.floor(cash / cost.clamp(min=1e-6)), torch.full_like(cost, 1e9)).amin(dim=-1)
				there = ((into == creature.unsqueeze(-1)) & (into >= 0)).any(dim=-1)
				fits = there | (free > 0)
				amount = torch.minimum(counts[:, :, level], afford) * fits
				free = free - ((amount > 0) & ~there).long()
				cash = cash - amount.unsqueeze(-1) * cost
				worth = worth + amount * (self.creature_cost[index[:, :, level]] + self.creature_unit[index[:, :, level]])
				bought.append(amount)
			return worth, torch.stack(bought[::-1], dim=-1)  # [B, TO], [B, TO, LV]: each level's creatures bought
		# Our heroes' armies as Φ prices them, and the hero visiting each town (at most one)
		army_c, army_n = x["h_army_creature"][:, :HO], x["h_army_count"][:, :HO].float()
		rest = x["h_morale"][:, :HO].float() - ft.make_up_morales(army_c, army_n, self)  # (each hero's morale without its army's make-up's)
		led = ft.led_values(army_c, army_n, f.hero_multiplier, rest, self)  # [B, HO]
		ours = x["h_present"][:, :HO] & (x["h_owner"][:, :HO] == c.OWNER_SELF) & ~x["h_garrisoned"][:, :HO]
		at = (x["h_town"][:, :HO].unsqueeze(-1) == torch.arange(TO, device=have.device)) & ours.unsqueeze(-1)  # [B, HO, TO]
		has, who = at.any(dim=1).float(), at.float().argmax(dim=1)  # [B, TO]
		slots = lambda v: v.gather(1, who.unsqueeze(-1).expand(-1, -1, A))  # noqa: E731 ([B, HO, A] -> the visitor's [B, TO, A])
		visitor_c, visitor_n = slots(army_c), slots(army_n)
		visitor_m, visitor_r, visitor_led = f.hero_multiplier.gather(1, who), rest.gather(1, who), led.gather(1, who)
		# The town's upper army, which RECRUIT_ALL and GATHER act on (VCMI's getUpperArmy: Encoder.cpp): its garrison hero's
		# when one is there (the town's own stacks are then empty), else the town's (until 2026-11-05 always the town's)
		garrisoned = x["t_garrison_hero"][:, :TO]  # [B, TO]: hero token, -1 none
		upper = garrisoned.clamp(min=0).unsqueeze(-1).expand(-1, -1, A)
		in_hero = (garrisoned >= 0).unsqueeze(-1)
		garrison_c = torch.where(in_hero, x["h_army_creature"].gather(1, upper), x["t_garrison_creature"][:, :TO])
		garrison_n = torch.where(in_hero, x["h_army_count"].gather(1, upper), x["t_garrison_count"][:, :TO]).float()
		worth, _ = recruited(garrison_c)  # (RECRUIT_ALL's: into the upper army)
		hero_worth, bought = recruited(visitor_c)  # (RECRUIT_ALL_HERO's: into the visitor)
		f.recruit_hero_worth = hero_worth * has  # (leave_behind's R: the worth of the creatures the gold pays for into the visitor [B, TO])
		with_recruits = ft.led_values(torch.cat([visitor_c, creatures], dim=-1), torch.cat([visitor_n, bought], dim=-1), visitor_m, visitor_r, self)
		gathered = ft.bulk_moves(visitor_c, garrison_c)  # [B, TO, A]: what of the garrison fits into the visitor (a garrison hero keeps one creature: not counted)
		with_garrison = ft.led_values(torch.cat([visitor_c, torch.where(gathered, garrison_c, torch.full_like(garrison_c, -1))], dim=-1), torch.cat([visitor_n, garrison_n * gathered], dim=-1), visitor_m, visitor_r, self)
		index = vocab_index(garrison_c, c.CREATURE_VOCAB)
		gathered_worth = (garrison_n * gathered * (self.creature_cost[index] + self.creature_unit[index]) * (garrison_c >= 0)).sum(dim=-1)  # [B, TO]
		gains = torch.zeros(b, TO, c.N_MULTI, device=have.device)
		gains[..., c.MultiKind.RECRUIT_ALL] = worth * ft.unled_loss(self)
		gains[..., c.MultiKind.RECRUIT_ALL_HERO] = (with_recruits - visitor_led - hero_worth) * has
		gains[..., c.MultiKind.GATHER] = (with_garrison - visitor_led - ft.unled_lead(self) * gathered_worth) * has - self.gather_loss(f)
		pair = x["x_heroes"] - 1  # [B, 2]: the exchange's heroes (tokens + 1; -1 none)
		p = pair.clamp(min=0)
		pair_c, pair_n = army_c.gather(1, p.unsqueeze(-1).expand(-1, -1, A)), army_n.gather(1, p.unsqueeze(-1).expand(-1, -1, A))  # [B, 2, A]
		giver_c, giver_n = pair_c.flip(1), pair_n.flip(1)  # [B, 2, A]: row r's giver's army
		given = ft.bulk_moves(pair_c, giver_c)  # (GIVE_ALL's bulk move: what fits into row r's receiver)
		none = torch.full_like(giver_c, -1)
		kept = ft.bulk_kept(giver_c, giver_n, given, self) * self.give_all_exact_on()  # [B, 2, A]: the creature the giver keeps (0: as before)
		gone = given & ~((kept > 0) & (giver_n <= 1))  # (a kept stack of one stays whole)
		joined = ft.led_values(torch.cat([pair_c, torch.where(gone, giver_c, none)], dim=-1), torch.cat([pair_n, giver_n * given - kept], dim=-1), f.hero_multiplier.gather(1, p), rest.gather(1, p), self)  # [B, 2]: row r's receiver leading its own and what came
		left = ft.led_values(torch.where(given & (kept == 0), none, giver_c), giver_n * ~given + kept, f.hero_multiplier.gather(1, p.flip(1)), rest.gather(1, p.flip(1)), self)  # (the giver's that did not fit, and the kept creature)
		both = (pair >= 0).all(dim=1).float().unsqueeze(-1)
		apart = led.gather(1, p).sum(dim=1, keepdim=True)  # [B, 1]: the two armies before
		gains[:, :2, c.MultiKind.GIVE_ALL] = (joined + left - apart) * both
		# TAKE_BEST, TAKE_BEST_FAST: the armies after as the C++ makes them (x_take_*: receiving row, variant, side), the
		# receiver's led by it, the other's by the other
		take_c, take_n = x["x_take_creature"], x["x_take_count"].float()  # [B, 2, 2, 2, A]
		hero_of = torch.stack([p, p.flip(1)], dim=-1).unsqueeze(2).expand(-1, -1, 2, -1)  # [B, 2 rows, 2 variants, 2 sides]: the hero leading each
		after = ft.led_values(take_c, take_n, f.hero_multiplier.gather(1, hero_of.reshape(b, -1)).reshape(hero_of.shape), rest.gather(1, hero_of.reshape(b, -1)).reshape(hero_of.shape), self).sum(dim=-1)  # [B, 2, 2]
		for variant, kind in enumerate((c.MultiKind.TAKE_BEST, c.MultiKind.TAKE_BEST_FAST)):
			gains[:, :2, kind] = (after[:, :, variant] - apart) * both
		# DROP_SLOW, DROP_FOREIGN (a hero of ours a row): the army without the stacks dropped (h_drop), and those at
		# unled_share in the garrison that takes them (h_drop_kept), else disbanded
		drop = x["h_drop"].float()  # [B, HO, 2, A]
		keep_c = army_c.unsqueeze(2).expand(-1, -1, 2, -1)
		kept = ft.led_values(torch.where(drop > 0, torch.full_like(keep_c, -1), keep_c), army_n.unsqueeze(2) * (1 - drop), f.hero_multiplier.unsqueeze(-1), rest.unsqueeze(-1), self)  # [B, HO, 2]
		index = vocab_index(keep_c, c.CREATURE_VOCAB)
		dropped = (army_n.unsqueeze(2) * drop * (self.creature_cost[index] + self.creature_unit[index]) * (keep_c >= 0)).sum(dim=-1)  # [B, HO, 2]: their worth
		for variant, kind in enumerate((c.MultiKind.DROP_SLOW, c.MultiKind.DROP_FOREIGN)):
			gains[:, :HO, kind] = kept[:, :, variant] - led + ft.unled_lead(self) * dropped[:, :, variant] * x["h_drop_kept"][:, :, variant].float()
		return gains

	def gather_risk_weight(self):
		"""How much of what a GATHER adds to its town's expected loss counts against it (gather_loss): 1 at the start, 0..2."""
		return ft.bounded(self.gather_risk, 0.0, 2.0, 1.0, CORRECTION_STEP)

	def gather_loss(self, f):
		"""What a GATHER adds to its town's expected loss [B, TO] (gold), at gather_risk_weight: the town without its army
		(f.emptied_danger x its buildings) less as it stands (f.town_danger x its buildings and army; an enemy that takes
		it either way takes the army too, unless its visitor has it). Nullkiller2 takes every garrison into its visitor
		(AIGateway::moveCreaturesToHero) and defends threatened towns apart (DefenceBehavior); ours took them with no
		defence: the first schema-14 games' garrisons held 21% of our armies (80% before), 31% of our towns stood empty,
		and we lost 0.13 towns a player-game (none before), 40% of them empty the day before; the eval had 28 of 48
		knocked out (19 before)."""
		stakes = f.town_stakes[:, :TO]
		risk = f.emptied_danger * (stakes - f.town_gold[:, :TO]) - f.town_danger[:, :TO] * stakes
		return self.gather_risk_weight() * risk

	def multi_weight_value(self):
		"""How far a multi-action's gain to Φ (multi_gain, as value_logit prices it) biases MULTI's entries: 1 at the start, 0..2."""
		return ft.bounded(self.multi_weight, 0.0, 2.0, 1.0, CORRECTION_STEP)

	def give_all_cost_weight(self):
		"""What a GIVE_ALL to the weaker of the exchange's two heroes (stronger_receiver) loses before what it gains, in
		logits (3 at the start, 0..8). The first schema-14 games, Φ's gain alone deciding the receiver, gave armies back
		and forth: 300 give-alls a game, their median gain 3 gold (two heroes' factors 0.022 apart at the median), 40%
		toward the hero making less of the army, a third sending it back the same day, and Nullkiller2's labels at the next
		exchange moving it back (its exchange labels ARMY 85%, from 52%). A cost on both ways instead (a give-all must gain
		to be made) left the army to troop moves: in a test game 82 of 265 exchanges made 8, the most allowed."""
		return ft.bounded(self.give_all_cost, 0.0, 8.0, 3.0, CORRECTION_STEP)

	def stronger_receiver(self, x, f):
		"""Which of GIVE_ALL's rows [B, 2] (its receiver: x_heroes' first or second) is the stronger hero, 1 or 0: the
		higher level, else the one making more of an army (Φ's factor, f.hero_multiplier), else the bigger army. The user's
		give-all is "to the strongest hero"; the level first as Nullkiller2's exchange (adviseExchange's destination: the
		higher level, else the stronger army), which names the same hero at 93% of the schema-14 games' exchanges and Φ's
		factor first at 71%."""
		pair = (x["x_heroes"] - 1).clamp(min=0)  # [B, 2]
		if self.main_on:  # (M: the higher own score; ties the more experience, then the lower token)
			score, exp = f.main_score.gather(1, pair), x["h_exp"][:, :HO].gather(1, pair).float()
			first = (score[:, 0] > score[:, 1]) | ((score[:, 0] == score[:, 1]) & ((exp[:, 0] > exp[:, 1]) | ((exp[:, 0] == exp[:, 1]) & (pair[:, 0] <= pair[:, 1]))))
			return torch.stack([first, ~first], dim=1).float()
		level = x["h_level"][:, :HO].gather(1, pair).float()
		factor, army = f.hero_multiplier.gather(1, pair), f.hero_gold[:, :HO].gather(1, pair)
		first = (level[:, 0] > level[:, 1]) | ((level[:, 0] == level[:, 1]) & ((factor[:, 0] > factor[:, 1]) | ((factor[:, 0] == factor[:, 1]) & (army[:, 0] >= army[:, 1]))))
		return torch.stack([first, ~first], dim=1).float()

	def gather_cost_weight(self):
		"""What a GATHER into a hero that is not one of our main heroes (main_visitor) loses before what it gains, in logits
		(3 at the start, 0..8): the user's armies go to the main hero. In two schema-14 test games (Arrogance, 28 days)
		scouts took half of the garrisons gathered (169k of 344k gold), and our towns stood empty (37-40% of them from day
		14)."""
		return ft.bounded(self.gather_cost, 0.0, 8.0, 3.0, CORRECTION_STEP)

	def disband_cost_weight(self):
		"""What a DROP_SLOW or DROP_FOREIGN that disbands its stacks (no garrison takes them: h_drop_kept) loses before what
		it gains, in logits (6 at the start, 0..10; the user, 2026-11-05: "we do not want to remove our creatures", a big
		minus, 5 or more): creatures destroyed. multi_gain prices the loss, but value_logit compresses it (a third of a
		hero's army about -3), and sampled at that the joint7 games of v1233-v1236 disbanded 98 times in 14 games, a median
		19% of the hero's army each time (12k gold a game), twice v1188-v1192's; at 3 (444ebfc) 5 in 12 games."""
		return ft.bounded(self.disband_cost, 0.0, 10.0, 6.0, CORRECTION_STEP)

	def drop_weights(self):
		"""DROP's prior over its gain as a share of its hero's army (drop_prior): (the share's weight, 20 at the start, 0..60:
		a 5% gain +1 logit, a 20% loss -4; the gain's sign's weight for a disband, 6 at the start, 0..12: as the disband's
		cost, so a disband that gains starts about neutral and one that loses at -12 or less). The user, 2026-11-05: a sign
		and the share, each with a trainable weight, easy to learn, to kill dumb dismisses; a disband with a positive
		value neutral, learned from real data."""
		return ft.bounded(self.drop_scale, 0.0, 60.0, 20.0, CORRECTION_STEP), ft.bounded(self.drop_sign, 0.0, 12.0, 6.0, CORRECTION_STEP)

	def drop_prior(self, x, f, gains):
		"""DROP_SLOW's and DROP_FOREIGN's prior logits [B, HO, 2] from their gains (multi_gain, gold): the gain as a share of
		the hero's army as Φ prices it led (features.led_values: what the drop loses, less what the rest wins in movement
		and morale), in -1..1, at the share's weight; and a disband (no garrison takes the stacks: h_drop_kept) pays
		disband_cost_weight and is pushed by its gain's sign at the sign's weight. At the start a disband that loses
		anything costs 12 logits or more (a fifth of the army -16), one that wins 5% of the army +1, about neutral (another
		hero would usually take the stacks better: learned from real data); a drop into a garrison its share's alone."""
		army_c, army_n = x["h_army_creature"][:, :HO], x["h_army_count"][:, :HO].float()
		rest = x["h_morale"][:, :HO].float() - ft.make_up_morales(army_c, army_n, self)
		led = ft.led_values(army_c, army_n, f.hero_multiplier, rest, self)  # [B, HO]
		share = (gains / led.clamp(min=1.0).unsqueeze(-1)).clamp(-1.0, 1.0)  # [B, HO, 2]
		disbands = 1.0 - x["h_drop_kept"][:, :HO].float()
		scale, sign = self.drop_weights()
		return scale * share + disbands * (sign * torch.sign(share) - self.disband_cost_weight())

	def main_visitor(self, x, f):
		"""Whether the hero visiting each town of ours is one of our main heroes [B, TO] (f.main: Nullkiller2's roles, by
		fighting strength), 1 or 0 (0 where none visits)."""
		ours = x["h_present"][:, :HO] & (x["h_owner"][:, :HO] == c.OWNER_SELF) & ~x["h_garrisoned"][:, :HO]
		at = (x["h_town"][:, :HO].unsqueeze(-1) == torch.arange(TO, device=ours.device)) & (ours & f.main).unsqueeze(-1)  # [B, HO, TO]
		return at.any(dim=1).float()

	def multi_prior(self, x, f):
		"""MULTI's prior logits [B, TO, N_MULTI]: what each multi-action does to Φ (multi_gain) as value_logit prices it, at
		multi_weight_value; the army sent to another than the strongest hero pays: a GIVE_ALL, TAKE_BEST or TAKE_BEST_FAST
		to the weaker hero give_all_cost_weight, a GATHER into a scout gather_cost_weight. DROP's its own (drop_prior)."""
		gains = self.multi_gain(x, f)
		prior = self.multi_weight_value() * ft.value_logit(gains)
		# (DROP rows are our heroes; one kind at a time: a list index is a CPU tensor, its copy breaks CUDA graph capture,
		# and every campaign step of daac154's went eager, 3-4x slower, 2026-11-05)
		slow, foreign = c.MultiKind.DROP_SLOW, c.MultiKind.DROP_FOREIGN
		drops = self.drop_prior(x, f, torch.stack([gains[:, :HO, slow], gains[:, :HO, foreign]], dim=-1))
		if getattr(self, "army_return_on", False):  # (batch 1c, e5 for the user 2026-11-23: a drop into a garrison priced as the hero-to-town move it is, -army_take; a disband as before)
			price = -self.army_take_value() * torch.ones_like(drops)
			if getattr(self, "army_return_gate_on", False):  # (H6, replay only: a drop into a garrison that does not cover its town's danger is free)
				needy = (f.left_danger[:, : c.OWN_TOWNS] > ft.ARMY_GATE_DANGER)  # [B, TO]
				visiting = x["t_visiting"][:, : c.OWN_TOWNS]  # [B, TO] hero tokens
				hero_need = ((visiting.unsqueeze(-1) == torch.arange(HO, device=visiting.device)) & needy.unsqueeze(-1)).any(dim=1)  # [B, HO]
				price = price * (~hero_need).to(price.dtype).unsqueeze(-1)
			drops = torch.where(x["h_drop_kept"][:, :HO].bool(), price, drops)
		drops = drops - ft.main_keeps_drop_cost(x, self, f)  # (main_keeps: the top hero's drop into a garrison costs; 0 off)
		prior[:, :HO, slow], prior[:, :HO, foreign] = drops[..., 0], drops[..., 1]
		cost = torch.zeros_like(prior)
		weaker = (1.0 - self.stronger_receiver(x, f)) * self.give_all_cost_weight()
		for kind in (c.MultiKind.GIVE_ALL, c.MultiKind.TAKE_BEST, c.MultiKind.TAKE_BEST_FAST):
			cost[:, :2, kind] = weaker
		cost[..., c.MultiKind.GATHER] = (1.0 - self.main_visitor(x, f)) * self.gather_cost_weight()
		starts = self.multi_priors_16()  # (schema 16: their own starts; one kind at a time, no index tensor: CUDA graphs)
		for i, kind in enumerate((c.MultiKind.SPLIT_SINGLES, c.MultiKind.MERGE_ALL, c.MultiKind.GARRISON_SWAP)):
			cost[..., kind] = -starts[i]
		swap = c.MultiKind.GARRISON_SWAP  # (deploy 85: the pure OUT rows' own start; the rest keep multi_garrison's)
		cost[..., swap] = torch.where(self.garrison_out_rows(x), -self.multi_garrison_out_start(), cost[..., swap])
		prior = prior - cost
		prior = prior + ft.multi_entry_terms(x, self, self.stronger_receiver(x, f), f.town_danger, f)  # (the collector of MULTI's entry terms: 0 with their switches off)
		# (config.take_best_leads, the fresh run: GIVE_ALL at most TAKE_BEST's - 1 where TAKE_BEST is legal for that receiver;
		# off: the prior as before, bit for bit)
		give, take = c.MultiKind.GIVE_ALL, c.MultiKind.TAKE_BEST
		led = (self.take_leads_on > 0) & x["multi_mask"][:, :2, take]  # [B, 2]
		capped = torch.where(led, torch.minimum(prior[:, :2, give], prior[:, :2, take] - TAKE_LEAD_MARGIN), prior[:, :2, give])
		prior = prior.clone()  # (out of place: the backward still reads TAKE_BEST's column of the prior before it)
		prior[:, :2, give] = capped
		return prior

	def artifact_prior(self, x, f):
		"""What each ARTIFACT entry does to Φ, as a prior logit [B, HO, N_ARTIFACT_POSITIONS, N_ARTIFACT_TARGETS]
		(value_logit; the user, 2026-11-04: move them to the strongest hero): an artifact's primary skills change what
		each hero makes of the army it leads (features.hero_multipliers: attack, defense, and with a spellbook spell power
		and knowledge); GIVE takes a worn one's off its hero and puts it on the
		other of the exchange (x_heroes); EQUIP wears one from the backpack in place of its slot's; ASSEMBLE turns the
		worn parts into their combination (its price over theirs, its bonuses in place of theirs). An artifact's price
		stays ours wherever it is: Φ's artifacts part moves only with an assembly."""
		ids = torch.cat([x["h_artifacts"][:, :HO], x["h_backpack"][:, :HO]], dim=-1)  # [B, HO, P]
		index = vocab_index(ids, c.ARTIFACT_VOCAB)
		present = ids >= 0
		worn = (torch.arange(ids.shape[-1], device=ids.device) < c.N_WORN_SLOTS) & present  # (a backpack artifact gives its hero nothing)
		bonus = self.artifact_primary[index] * present.unsqueeze(-1).float()  # [B, HO, P, N_PRIMARY]
		primary = x["h_primary"][:, :HO].clamp(min=0).float()  # [B, HO, N_PRIMARY]
		spellbook = (x["h_artifacts"][:, :HO] == ft.SPELLBOOK).any(dim=-1)  # [B, HO]
		army = f.hero_gold[:, :HO]

		def lead_of(skills, book):  # what an army counts at in Φ with a hero of these primary skills [.., 4] (features.hero_multipliers')
			return ft.lead_factor(self.unled_share * ft.army_multiplier(skills[..., 0], skills[..., 1], skills[..., 2], skills[..., 3], book, self.spell_step), self)

		lead = lead_of(primary, spellbook)  # [B, HO]

		def change(gained):  # [B, HO, P]: what the hero's army gains in Φ with primary skills gained [B, HO, P, N_PRIMARY]
			return army.unsqueeze(-1) * (lead_of(primary.unsqueeze(2) + gained, spellbook.unsqueeze(-1)) - lead.unsqueeze(-1))

		on = lambda values, condition: values * condition.float()  # noqa: E731
		first, second = x["x_heroes"][:, 0:1] - 1, x["x_heroes"][:, 1:2] - 1  # (tokens + 1; 0, none: -1)
		heroes = torch.arange(HO, device=ids.device).unsqueeze(0)
		partner = torch.where(heroes == first, second, torch.where(heroes == second, first, torch.full_like(heroes.expand_as(first.expand(-1, HO)), -1)))
		other = partner.clamp(min=0)
		# Where it is worn (bundle 60, AlphaMapAI's EQUIP and GIVE): a free slot it fits first, else the first it fits. Before,
		# its first slot whatever was there: a spell scroll swapped with the scroll worn there, a free misc slot beside it
		fits = self.artifact_slots[index]  # [B, HO, P, N_WORN]
		empty = (x["h_artifacts"][:, :HO] < 0).unsqueeze(2)  # [B, HO, 1, N_WORN]
		open_slot = fits & empty
		slot = torch.where(open_slot.any(dim=-1), open_slot.float().argmax(dim=-1), self.artifact_slot[index])  # [B, HO, P]
		# (the other wears it only if a slot of its there is free, else it lands in that hero's backpack, adding nothing: a
		# backpack sword counted as worn either way made giving it back a gain too, 1,049 moves in a game)
		other_empty = (x["h_artifacts"][:, :HO].gather(1, other.unsqueeze(-1).expand(-1, -1, c.N_WORN_SLOTS)) < 0).unsqueeze(2)
		wears = (fits & other_empty).any(dim=-1).float()
		their_skills = primary.gather(1, other.unsqueeze(-1).expand(-1, -1, primary.shape[-1]))  # [B, HO, N_PRIMARY]: the other hero's
		gained = army.gather(1, other).unsqueeze(-1) * (
			lead_of(their_skills.unsqueeze(2) + bonus * wears.unsqueeze(-1), spellbook.gather(1, other).unsqueeze(-1)) - lead.gather(1, other).unsqueeze(-1)
		)
		give = (change(-bonus * worn.unsqueeze(-1).float()) + gained) * (partner >= 0).unsqueeze(-1).float()
		there = x["h_artifacts"][:, :HO].gather(2, slot.clamp(min=0)) * (slot >= 0) + -1 * (slot < 0)
		replaced = self.artifact_primary[vocab_index(there, c.ARTIFACT_VOCAB)] * (there >= 0).unsqueeze(-1).float()
		equip = on(change(bonus - replaced), present & ~worn)
		combination = self.artifact_combination[index]  # [B, HO, P]
		parts = (combination.unsqueeze(-1) == combination.unsqueeze(-2)) & (combination >= 0).unsqueeze(-1) & worn.unsqueeze(-2)  # [B, HO, P, P (the parts worn)]
		parts_price = (parts.float() * self.artifact_price[index].unsqueeze(-2)).sum(dim=-1)
		parts_bonus = (parts.float().unsqueeze(-1) * bonus.unsqueeze(-3)).sum(dim=-2)  # [B, HO, P, N_PRIMARY]
		whole = self.artifact_primary[vocab_index(combination, c.ARTIFACT_VOCAB)]
		assemble = on(self.artifact_price[vocab_index(combination, c.ARTIFACT_VOCAB)] - parts_price + change(whole - parts_bonus), combination >= 0)
		return ft.value_logit(torch.stack([give, equip, assemble], dim=-1)) - self.artifact_cost_weight()  # (a move must gain to be made)

	def resource_worth(self, x):
		"""What one unit of each resource is worth to us [B, R] (schema 12's resource_worth: a purchase short of resources
		trades away what loses the least of it, AlphaMapAI's plan): VCMI's prices, the ones its market's offers come from
		and Φ counts resources at."""
		if getattr(self, "charge_linear_on", False):  # (charge_linear: the empire's own worth of a unit, so the agent sells what Φ loses least of)
			return ft.marginal_worth(x, self)
		return self.resource_price.unsqueeze(0).expand(x["g_day"].shape[0], -1)

	def recruit_fit(self, x):
		"""What buying each AMOUNT option's creatures does to the asked hero's army [B, O, RECRUIT_FIT] (the user, 2026-11-04:
		do these creatures exist in the hero, do they belong to a faction it has; 39% of the dwelling purchases had lowered
		the army's morale): the creature already in it, its faction already in it, the morale change (H3's: one faction
		+1, two 0, each more -1; undead among the living -1) / 3, a new slot taken, the slots free after / 7; 0 for an
		option that buys nothing."""
		hero = x["d_hero"].clamp(0, HO - 1).reshape(-1, 1, 1).expand(-1, 1, A)
		army = x["h_army_creature"].gather(1, hero).squeeze(1)  # [B, A]
		present = (army >= 0) & (x["h_army_count"].gather(1, hero).squeeze(1) > 0)
		creature = x["o_type"]  # [B, O]
		buys = (x["o_kind"] == int(c.OptionKind.AMOUNT)) & (x["o_amount"] > 0) & x["option_mask"]
		faction = lambda ids: self.creature_faction[vocab_index(ids, c.CREATURE_VOCAB)]  # noqa: E731
		undead = lambda ids: self.creature_undead[vocab_index(ids, c.CREATURE_VOCAB)] > 0  # noqa: E731
		has = ((army.unsqueeze(1) == creature.unsqueeze(-1)) & present.unsqueeze(1)).any(dim=-1)
		kinds = faction(army).masked_fill(~present, -2)
		has_faction = ((kinds.unsqueeze(1) == faction(creature).unsqueeze(-1)) & present.unsqueeze(1)).any(dim=-1)
		ids = torch.arange(-1, c.FACTION_VOCAB + 1, device=army.device)  # (-1: a creature of no faction)
		factions = (kinds.unsqueeze(-1) == ids).any(dim=1).sum(dim=-1, keepdim=True).float()  # [B, 1]
		after = factions + (~has_faction).float()

		def morale(n, dead, living):
			return torch.where(n == 1, 1.0, torch.where(n <= 2, 0.0, 2.0 - n)) - (dead & living).float()

		dead, living = (undead(army) & present).any(dim=-1, keepdim=True), (~undead(army) & present).any(dim=-1, keepdim=True)
		change = morale(after, dead | undead(creature), living | ~undead(creature)) - morale(factions, dead, living)
		slot = (~has).float()
		free = (A - present.sum(dim=-1, keepdim=True).float() - slot) / A
		return torch.stack([has.float(), has_faction.float(), change / 3, slot, free], dim=-1) * buys.unsqueeze(-1).float()

	def option_knowledge(self, x, f):
		"""What is known of each option of a question (the user, 2026-11-04: every expert rule its own function, gathered
		here): (its prior [B, O]: the known AI's values with their corrections, the guards' fight on the option that fights
		them and their join on the one that takes them (question_guards), Nullkiller2's YES (nk2_yes), its pick among a
		selection's components (nk2_select), its dwelling purchase (nk2_amount) and its skill scores x their weight; its
		features [B, O, QUESTION_FEATURES] for the model's zero-init weights: the fight's 6 and the join's 3 on those
		options, those two flags, and a purchase's fit with the hero's army: recruit_fit)."""
		fight, battle_prior, join, join_prior = self.question_guards(x, f)
		battle, takes = x["o_battle"].float(), x["o_join"].float()
		yes = (x["o_kind"] == int(c.OptionKind.YES)).float()
		prior = (
			battle * battle_prior.unsqueeze(1) + takes * join_prior.unsqueeze(1) + yes * self.nk2_yes(x).unsqueeze(1)
			+ self.nk2_select(x, f) + self.nk2_amount(x) + self.nk2_weights()[0] * f.skill_scores
		)
		features = torch.cat([battle.unsqueeze(-1) * fight.unsqueeze(1), takes.unsqueeze(-1) * join.unsqueeze(1), battle.unsqueeze(-1), takes.unsqueeze(-1), self.recruit_fit(x)], dim=-1)
		return prior, features

	def town_strength(self, x, power, manned=False):
		"""Each town's log strength [B, T]: its garrison's, plus its fort's while it is defended (FORT_STRENGTH x a gain):
		by a garrison, or by a hero that enters it (manned)."""
		fort = constant(FORT_STRENGTH, power.device)[x["t_fort"].clamp(0, len(FORT_STRENGTH) - 1)]
		defended = torch.ones_like(power, dtype=torch.bool) if manned else power > 0
		return torch.log1p(power + fort * self.gain(self.fort_gain) * defended)

	def _no_town_prior(self, x, phi, stakes):
		"""B2's prior, from its reward alone (empire.py no_town_factor f; the user, 2026-11-13: "a strong push from an 'I
		have no towns' to the moves that attack any town"): while we own no town, taking one pays what the rule takes,
		(1 / f - 1) x our phi now (9 x at 0.1), on top of the town's own value where the prior prices taking a town not ours
		(MOVE's object_gold, TRAVEL's towns), through the same win chance and discount [B]; losing our last town takes
		(1 - f) x our phi (0.9 x) besides the town itself, added to its stake [B, TO], only with config.no_town_last_town
		(features.empire_last_town; off: the stake as before). Our own gold only (e5: a rival's last town falling stays
		with the credit). f = 1: both nothing."""
		own = ft.own_towns(x).float()
		count, f, worth = own.sum(dim=-1), self.empire_no_town, phi.clamp(min=0)
		last = ((1 - f) * worth * (count == 1) * (self.empire_last_town > 0)).unsqueeze(-1) * own
		return (1 / f - 1) * worth * (count == 0), stakes + last

	def town_value(self, x):
		"""What taking each town adds to Φ at least [B, T]: its village hall and its fort level's buildings at cost (by
		its faction; the rest is unseen), and the village hall's income for income_days."""
		faction = vocab_index(x["t_faction"], c.FACTION_VOCAB)
		value = self.building_value[faction, VILLAGE_HALL] + self.income_days * VILLAGE_HALL_INCOME
		for level, building in enumerate(FORT_BUILDINGS, start=1):
			value = value + self.building_value[faction, building] * (x["t_fort"] >= level)
		return value

	def map_objects(self, x):
		"""The listed map objects for the map encoder: (their worth in gold, whether we may take them, wandering monsters'
		strength), each [B, MO]."""
		obj, owner, flags = x["m_object"], x["m_owner"], x["m_flags"]
		gate = (obj >= 0) & (obj != ft.OBJ_HERO) & (obj != ft.OBJ_MONSTER) & (owner != c.OWNER_SELF) & ~ft.bit(flags, c.OBJECT_VISITED_BY_PLAYER)
		creature = x["m_creature"]
		count = ft.typical_counts(x["m_count"], ft.bit(flags, c.OBJECT_EXACT_COUNT), self) * (creature >= 0)
		return self.object_gold(obj, x["m_subtype"]), gate, count * self.fight_value[vocab_index(creature, c.CREATURE_VOCAB)]

	def far_defence(self, f, decision, towns_here, heroes_here, turns):
		"""(far_guard) the log defence [..] a far entry onto a town fights: its garrison, its visitor (once: not where its army
		is the garrison's, features._feature_visitor_is_garrison) and the guard by our turns to it (features.far_guard), as
		powers summed. towns_here, heroes_here [.., T], [.., H] of the window's decisions (decision), turns [..]."""
		k = decision.shape[0]
		shape = towns_here.shape[:-1]
		garrison = (towns_here.float() * torch.exp(f.town_strength).index_select(0, decision).reshape((k,) + (1,) * (len(shape) - 1) + (-1,))).amax(dim=-1)
		visitor = (heroes_here.float() * (torch.exp(f.hero_strength) * f["visitor_once"]).index_select(0, decision).reshape((k,) + (1,) * (len(shape) - 1) + (-1,))).amax(dim=-1)
		town = towns_here.float().argmax(dim=-1)  # (the tile's town; 0 where none: the caller masks those)
		guard = f["far_guard"].index_select(0, decision)  # [K, T, GUARD_TURNS + 1]
		flat = (town * guard.shape[-1] + turns.clamp(0, ft.GUARD_TURNS)).reshape(k, -1)
		guard = guard.reshape(k, -1).gather(1, flat).reshape(shape)
		return torch.log((garrison + visitor + guard).clamp(min=1.0))

	def far_travel_value(self, x, f, value):
		"""(far_travel, e5 for the user 2026-11-28 10:09) TRAVEL's area values [B, HO, A] for the prior: an area holding a
		town not ours that the hero has no far MOVE entry onto this decision (outside its window, or over 3 turns away) is
		worth the best such town's value as far_town's MOVE prices it: the town's worth (object_gold) x the win against its
		defence (far_defence by the hero's turns to the area, with far_guard; else the larger of garrison and visitor, as a
		MOVE onto it) + the fight's return. Other areas, and an area whose town has a far MOVE entry, as they were. TRAVEL's
		discount by days and its night at travel_stop stay its own."""
		b, towns = value.shape[0], x["t_pos"].shape[1]
		rival = x["t_present"] & (x["t_owner"] != c.OWNER_SELF)  # [B, T]
		area = ft.area_index(x, x["t_pos"])  # [B, T]
		days = x["travel_days"][:, :HO].reshape(b, HO, -1)
		town_days = days.gather(2, area.clamp(min=0).unsqueeze(1).expand(b, HO, towns))  # [B, HO, T]
		turns = torch.div(town_days - 1, 100, rounding_mode="floor").clamp(0, ft.GUARD_TURNS)
		reach = rival[:, None, :] & (area >= 0)[:, None, :] & (town_days > 0) & ~ft._feature_far_entry(x)
		on = (x["h_pos"][:, None, :, :] == x["t_pos"][:, :, None, :]).all(dim=-1) & x["h_present"][:, None, :] & (x["h_owner"] != c.OWNER_SELF)[:, None, :]  # [B, T, H]
		decision = torch.arange(b, device=value.device).repeat_interleave(HO)
		if getattr(self, "far_guard_on", False) and "far_guard" in f:
			eye = torch.eye(towns, dtype=torch.bool, device=value.device)
			their = self.far_defence(f, decision, eye.expand(b * HO, towns, towns), on.unsqueeze(1).expand(b, HO, towns, on.shape[-1]).reshape(b * HO, towns, -1), turns.reshape(b * HO, towns)).reshape(b, HO, towns)
		else:
			visitor = (on.float() * f.hero_strength[:, None, :]).amax(dim=-1)
			their = torch.maximum(f.town_strength, visitor).unsqueeze(1).expand(b, HO, towns)
		ratio = f.hero_strength[:, :HO, None] - their
		sharpness = ft.bounded(self.fight_sharpness, 0.5, 8.0, 4.0, CORRECTION_STEP)
		win, loss = ft.win_chance(ratio, sharpness), ft.expected_loss(ratio, torch.ones_like(ratio))
		has_hero = on.any(dim=-1)
		their_gold = f.town_gold + (on.float() * f.hero_gold[:, None, :]).amax(dim=-1) + f.town_value * (x["t_owner"] != c.OWNER_NONE)
		their_health = f.town_health + (on.float() * f.hero_health[:, None, :]).amax(dim=-1) + ft.TOWN_XP + ft.HERO_XP * has_hero
		gain = their_gold[:, None, :] * self.gain(self.enemy_value) + ft.experience_value(x["h_exp"][:, :HO].clamp(min=0).float()[..., None], their_health[:, None, :], f.level_gain[:, :HO, None], self)
		hero = (f.hero_worth[:, :HO] + (HERO_HIRE_COST - self.hero_base) * self.gain(self.hero_value))[..., None]
		fight = ft.fight_return(win, loss, f.hero_gold[:, :HO, None], hero, gain)
		worth = self.object_gold(torch.full_like(x["t_faction"], ft.OBJ_TOWN), x["t_faction"], f.town_value + f.town_take_gain[:, None])  # [B, T]
		town = torch.where(reach, worth[:, None, :] * self.far_town_weight() * win + fight, torch.full_like(win, -1e30))  # [B, HO, T] (spec LW: the town's worth x far_town_weight, the fight's return not)
		in_area = area.unsqueeze(-1) == torch.arange(value.shape[-1], device=value.device)  # [B, T, A]
		best = torch.where(in_area.unsqueeze(1), town.unsqueeze(-1), torch.full_like(town, -1e30).unsqueeze(-1)).amax(dim=2)  # [B, HO, A]
		return torch.where(best > -1e29, best, value)

	def travel_exact_value(self, x, f, areas):
		"""(spec TV, switch travel_exact) each hero's TRAVEL area values [B, HO, areas], undiscounted, from the listed objects
		(m_*) one by one as MOVE's tile prices its object (tile_features): worth (object_gold, the bank table's reward with
		it, x the class's correction class_gain) x usable by this hero (features._feature_object_usable: MOVE's gate) x P(win)
		where it is guarded, + the fight's return there, by the same functions and weights as MOVE's: a bank's guards
		(bank_guards), the wandering monster whose zone holds the entrance (features._feature_zone_guard; flagged with none
		seen: the worst monster seen in the WINDOW x WINDOW around the entrance, else UNSEEN_GUARD_RATIO, as MOVE's unseen guard
		with no gain), the first TV_OBJECTS listed objects, its garrison or revealed guards (a_*). Towns, heroes and monsters
		add nothing here (B2's take-a-town and far_travel price towns)."""
		x = ft.tv_objects(x)  # (the first TV_OBJECTS listed objects: a fixed shape)
		obj, subtype = x["m_object"], x["m_subtype"]
		kind = ft.object_classes(x)
		worth = (self.object_gold(obj, subtype) + self.artifact_price_shift(obj, subtype)) * self.class_worth_gain(obj) * (kind >= 0)  # [B, MO] (spec AP: an artifact at its price)
		worth = worth.unsqueeze(1)  # [B, 1 or HO, MO]
		if getattr(self, "primary_sites_on", False):  # (spec PS: a primary site at what its points add to each hero, in place of object_gold)
			site = f["primary_site_worth"].gather(2, vocab_index(obj, c.OBJECT_VOCAB).unsqueeze(1).expand(-1, HO, -1)) * self.class_worth_gain(obj).unsqueeze(1)  # [B, HO, MO]
			worth = torch.where(self.primary_site(obj).unsqueeze(1), site, worth)
		usable = ft._feature_object_usable(x)  # [B, HO, MO]
		bank_power, bank_health = self.bank_guards(obj, subtype)
		bank = bank_power > 0
		zone_power, zone_health, around = ft._feature_zone_guard(x, self)
		zone = ft.bit(x["m_flags"], c.OBJECT_GUARDED) & (obj >= 0)
		unseen = zone & (zone_power <= 0) & ~bank
		armed_power, armed_health = ft._feature_armed_object(x, f.armed_power, f.armed_health)
		armed = armed_power > 0
		fights = bank | zone | armed
		theirs = torch.maximum(torch.maximum(torch.log1p(bank_power) * bank, torch.log1p(zone_power) * zone), torch.log1p(armed_power) * armed)  # [B, MO]
		ratio = f.hero_strength[:, :HO, None] - theirs[:, None, :]  # [B, HO, MO]
		unseen_ratio = torch.where(around[:, None, :] > 0, f.hero_strength[:, :HO, None] - torch.log1p(around)[:, None, :], torch.full_like(ratio, UNSEEN_GUARD_RATIO))  # (MOVE's unseen guard: the worst monster seen around, else UNSEEN_GUARD_RATIO)
		ratio = torch.where(unseen[:, None, :], unseen_ratio, ratio)
		sharpness = ft.bounded(self.fight_sharpness, 0.5, 8.0, 4.0, CORRECTION_STEP)
		live = fights[:, None, :].expand_as(ratio).float()
		win, loss = ft.win_chance(ratio, sharpness), ft.expected_loss(ratio, live)
		if getattr(self, "fight_measured_on", False):  # (a monster's zone: hero-less, as MOVE's monsters; a bank's guards and a garrison as before)
			heroless = (zone & ~bank & ~armed)[:, None, :]
			win = torch.where(heroless, ft.win_chance_measured(ratio), win)
			loss = torch.where(heroless, ft.expected_loss_measured(ratio, live), loss)
		health = torch.maximum(torch.maximum(bank_health * bank, zone_health * zone), armed_health * armed)  # [B, MO]
		gained = ft.experience_value(x["h_exp"][:, :HO].clamp(min=0).float()[..., None], health[:, None, :], f.level_gain[:, :HO, None], self)
		hero = (f.hero_worth[:, :HO] + (HERO_HIRE_COST - self.hero_base) * self.gain(self.hero_value))[..., None]
		fight = ft.fight_return(win, loss, f.hero_gold[:, :HO, None], hero, gained) * live
		take = torch.where(fights[:, None, :], win, torch.ones_like(win))
		values = usable.float() * (worth * take + fight)
		return ft._feature_sum_by_area(x, values, areas)

	def travel_prior(self, x, f):
		"""TRAVEL's prior [B, HO, L * TG^2] as the network reads it and as its logits, and each area's value in gold
		undiscounted [B, HO, L * TG^2] (model_v2's views; each hero's: B2's take-a-town term): each area's value in gold (its
		objects by class at each class's worth, the land it would reveal), discounted by the days each hero needs to get
		there (the pathfinder's, travel_days; Nullkiller2's evaluateMovement), as a logit (features.value_logit). The
		logits also count the night (2026-11-10): a TRAVEL walks on until today's movement is spent and the hero spends the
		night where it stops (schema 18's travel_stop), so what that changes in P(it is lost tonight) x what a lost battle
		takes counts in gold, undiscounted, as MOVE's night term does (night_weight; features.night_danger: in a town of
		ours the town's defence with the hero). Of joint7's 18 big heroes killed on the enemy's turn in 12 games against
		Nullkiller2 (v2728), 16 had ended their day with a TRAVEL, 10 of them out of a town of ours."""
		contents, hidden = ft.area_contents(x, f.object_counts)
		if getattr(self, "travel_exact_on", False):  # (spec TV: each hero's, object by object as MOVE's tile; the land to reveal as before)
			value = self.travel_exact_value(x, f, contents.shape[1]) + (hidden * self.explore_gold()).unsqueeze(1)  # [B, HO, A]
		else:
			value = (contents * self.class_value * self.gain(self.class_gain)).sum(dim=-1) + hidden * self.explore_gold()
		# (B2: taking a town not ours while we have none, each hero's by its best chance of winning one in the area)
		chance = ft.town_take_chance(x, f.hero_strength, f.town_strength, ft.bounded(self.fight_sharpness, 0.5, 8.0, 4.0, CORRECTION_STEP), value.shape[-1])
		value = (value if value.dim() == 3 else value.unsqueeze(1)) + f.town_take_gain[:, None, None] * chance  # [B, HO, A]
		days = (x["travel_days"][:, :HO].reshape(value.shape[0], HO, -1).float() / 100).clamp(min=0)  # (-1: not legal, masked)
		discount = ft.movement_discount(days, ft.bounded(self.travel_exponent, 0.7, 2.0, 1.3, CORRECTION_STEP))
		home, defend, ferry, _, _ = self.pull_weights()
		weights = torch.stack([home, defend, ferry])
		pulled = lambda main: (weights * torch.tanh(self.travel_pulls(x, f, value.shape[-1], main) * discount.unsqueeze(-1) / ft.PULL_SCALE)).sum(dim=-1)  # noqa: E731
		rest = pulled(f.army_main)  # (the network's input and the views: the strongest army's hero as the main)
		rest_prior = pulled(f.main) if self.main_on else rest  # (M: the logits' pulls by the new main)
		gain = value * discount
		prior_gain = self.far_travel_value(x, f, value) * discount if getattr(self, "far_travel_on", False) else gain  # (far_travel: the prior's logits only)
		if "travel_stop" not in x:
			return ft.value_logit(gain) + rest, self.other_grouped(x, ft.value_logit(gain) + rest_prior, contents, hidden), value, ft.value_logit(gain) + rest
		stops, known = ft.travel_stops(x)
		manned = self.town_strength(x, f.town_power, manned=True)
		here = ft.night_danger(x, f.hero_strength, manned, x["h_pos"][:, :HO].unsqueeze(2))  # [B, HO, 1]
		tonight = ft.night_danger(x, f.hero_strength, manned, stops)
		at_stake = f.hero_gold[:, :HO] + f.hero_worth[:, :HO] + (HERO_HIRE_COST - self.hero_base) * self.gain(self.hero_value)
		night = (here - tonight) * known * (at_stake * self.night_weight()).unsqueeze(-1)
		if self.town_night:  # (and our towns' night where the walk stops: features.town_night, ALPHA_TOWN_NIGHT=1)
			b = x["g_day"].shape[0]
			decision, hero = torch.arange(b, device=stops.device).repeat_interleave(HO), torch.arange(HO, device=stops.device).repeat(b)
			foes = tuple(t.index_select(0, decision) for t in ft.enemies(x, f.hero_strength))
			towns = ft.town_night(x, f.hero_strength, manned, f.town_strength, f.town_stakes, decision, hero, foes, stops.reshape(b * HO, -1, 3), f.phi_total if self.town_night == 2 else None).reshape(b, HO, -1)
			night = night + towns * known * self.night_weight()
		if getattr(self, "far_town_on", False):  # (far_town, e5 for the user 2026-11-27 16:13: a far town's MOVE spends the night where TRAVEL's walk stops: its night, in gold, a hero and an area each)
			f["travel_night"] = night  # [B, HO, A]
		return ft.value_logit(gain) + rest, self.other_grouped(x, self.loss_logit(prior_gain + night, f.phi_total[:, None, None]) + rest_prior, contents, hidden), value, ft.value_logit(gain + night) + rest

	def loss_logit(self, v, phi):
		"""MOVE's and TRAVEL's logit prior of a net gold value v (switch loss_linear, e5 for the user 2026-11-27 04:45, the
		user's rule of 11-23: "a loss or cost term must grow at least linearly with the loss. Gains may saturate; losses must
		not"): for v < 0, min(value_logit(v), -LOSS_SCALE x |v| / Φ), Φ our empire's value at least 20,000, so a net loss
		is never charged less than value_logit's and past a few thousand gold it grows linearly (1% of the empire at risk:
		LOSS_SCALE / 100 logits); v >= 0 as before. Off: value_logit(v), bit for bit. ALPHA_LOSS_SCALE for a replay."""
		out = ft.value_logit(v)
		if not getattr(self, "loss_linear_on", False):
			return out
		linear = -self.loss_scale_value() * v.abs() / phi.clamp(min=20000.0)
		return torch.where(v < 0, torch.minimum(out, linear), out)

	def loss_scale_value(self):
		"""(loss_linear, town_plan) LOSS_SCALE, or ALPHA_LOSS_SCALE (a replay's)."""
		return float(os.environ.get("ALPHA_LOSS_SCALE", "") or LOSS_SCALE)

	def other_grouped(self, x, logits, contents, hidden):
		"""(config.travel_other_group, e5 for the user 2026-11-23 06:1x) TRAVEL's logits [B, HO, A] with a hero's "other"
		areas (no object of any counted class, OTHER and VISITED aside, and fully revealed) counted together as one option:
		each of them less log(the number of the hero's legal ones), as move_plain_group does MOVE's plain tiles; an area with
		land to reveal keeps its own entry. Off (the attribute unset or False): the logits as they are."""
		if not getattr(self, "travel_other_group_on", False):
			return logits
		counted = torch.ones(c.N_OBJECT_CLASSES, dtype=torch.bool, device=contents.device)
		counted[int(c.ObjectClass.OTHER)] = False
		counted[int(c.ObjectClass.VISITED)] = False
		other = ((contents * counted.to(contents.dtype)).sum(dim=-1) == 0) & (hidden <= 0)  # [B, A]
		legal = x["travel_mask"][:, :HO].reshape(logits.shape).bool()
		group = other.unsqueeze(1) & legal  # [B, HO, A]
		n = group.sum(dim=-1, keepdim=True).clamp(min=1).to(logits.dtype)
		return logits - other.unsqueeze(1).to(logits.dtype) * torch.log(n)

	def travel_pulls(self, x, f, areas, main):
		"""Nullkiller2's plans across days in each hero's TRAVEL areas [B, HO, A, 3] (gold): a main hero's pull to the area of
		a town of ours that can reinforce it, any hero's to one under threat, a scout's with troops to a main hero's. main: the
		main heroes [B, HO] (f.army_main for the network's input, f.main for the logits)."""
		b = x["g_day"].shape[0]
		town_area = ft.area_index(x, x["t_pos"][:, :TO])  # [B, TO]
		def scatter(values, index):  # [B, N] gold at areas [B, N] (-1 none) -> [B, A]: the most at each area
			index = torch.where(index >= 0, index, torch.full_like(index, areas))
			out = values.new_zeros(b, areas + 1).scatter_reduce(1, index, values, reduce="amax", include_self=True)
			return out[:, :areas]
		reinforce = scatter(f.reinforcements, town_area)
		threatened = scatter(f.town_danger * f.town_stakes, town_area)
		main_area = torch.where(main, ft.area_index(x, x["h_pos"][:, :HO]), torch.full_like(main, -1, dtype=torch.long))
		mains = scatter(main.float() * 1e9, main_area).clamp(max=1)  # [B, A]: a main hero there
		scout_army = f.hero_gold[:, :HO] * (~main) * (x["h_present"][:, :HO] & (x["h_owner"][:, :HO] == c.OWNER_SELF))
		return torch.stack(
			[
				main.float().unsqueeze(-1) * reinforce.unsqueeze(1),
				threatened.unsqueeze(1).expand(b, HO, areas),
				scout_army.unsqueeze(-1) * mains.unsqueeze(1),
			],
			dim=-1,
		)

	def meeting_value(self, x, f, decision, heroes, on_tile, main, score=None):
		"""What stepping on a hero of ours (an exchange) or into a town of ours (its garrison) gains [K, W, W] (gold): the
		best the exchange or the gather there would make to Φ (the user, 2026-11-05: a meeting's expected gain, as a
		pickup's and a fight's), at least 0, priced as the actions are (features.led_values: each army at its hero's
		multiplier, movement and make-up's morale):
		  - a hero: the other's army brought to the stronger (the higher level, else the multiplier, else the army) as far
		    as VCMI's bulk move takes it (GIVE_ALL's way, features.bulk_moves), or the two joined less their slowest
		    creatures, which the other keeps (TAKE_BEST_FAST's way), over the two apart. Before (Φ v4's factors alone, 2026-11-05 morning) a hero that had handed its slow creatures over was
		    still a meeting worth making: schema 15's first games met 308 times a game, a pair up to 6 times a day;
		  - a town, for a main hero (f.main; a scout's GATHER pays gather_cost_weight): its army joined with the garrison,
		    less the garrison at unled_share and what taking it adds to the town's expected loss (gather_loss).
		Its weight learned (meeting_gain, 1 at the start)."""
		mine = x["h_present"][:, :HO] & (x["h_owner"][:, :HO] == c.OWNER_SELF)
		hero = torch.remainder(heroes, HO)  # [K]: the window's hero (heroes: its flat index, features.window_heroes)
		others = on_tile(x["h_pos"][:, :HO], mine) & (torch.arange(HO, device=hero.device) != hero[:, None, None, None])  # [K, W, W, HO]
		army_c, army_n = x["h_army_creature"][:, :HO], x["h_army_count"][:, :HO].float()  # [B, HO, A]
		rest = x["h_morale"][:, :HO].float() - ft.make_up_morales(army_c, army_n, self)  # (each hero's morale without its army's make-up's)
		led = ft.led_values(army_c, army_n, f.hero_multiplier, rest, self)  # [B, HO]
		k = heroes.shape[0]
		flat = lambda v: v.reshape((-1,) + tuple(v.shape[2:])).index_select(0, heroes)  # noqa: E731 ([B, HO, ...] -> the window's hero's [K, ...])
		mover_c, mover_n, mover_m, mover_r, mover_v = flat(army_c), flat(army_n), flat(f.hero_multiplier), flat(rest), flat(led)  # [K, A] / [K]
		other_c, other_n = army_c.index_select(0, decision), army_n.index_select(0, decision)  # [K, HO, A]
		other_m, other_r, other_v = f.hero_multiplier.index_select(0, decision), rest.index_select(0, decision), led.index_select(0, decision)  # [K, HO]
		joined_c = torch.cat([mover_c.unsqueeze(1).expand(-1, HO, -1), other_c], dim=-1)  # [K, HO, 2A]
		joined_n = torch.cat([mover_n.unsqueeze(1).expand(-1, HO, -1), other_n], dim=-1)
		mine_c, mine_n = mover_c.unsqueeze(1).expand(-1, HO, -1), mover_n.unsqueeze(1).expand(-1, HO, -1)  # [K, HO, A]
		level = x["h_level"][:, :HO].float()
		mover_l, other_l = flat(level), level.index_select(0, decision)
		mover_a, other_a = flat(f.hero_gold[:, :HO]), f.hero_gold[:, :HO].index_select(0, decision)
		mover_first = (mover_l[:, None] > other_l) | ((mover_l[:, None] == other_l) & ((mover_m[:, None] > other_m) | ((mover_m[:, None] == other_m) & (mover_a[:, None] >= other_a))))  # [K, HO]
		if score is not None:  # (M's prior: the receiver the higher own score; ties the more experience, then the lower token)
			exp = x["h_exp"][:, :HO].float()
			mover_s, other_s, mover_e, other_e = flat(score), score.index_select(0, decision), flat(exp), exp.index_select(0, decision)
			token = torch.arange(HO, device=score.device)
			mover_t = torch.remainder(heroes, HO)
			mover_first = (mover_s[:, None] > other_s) | ((mover_s[:, None] == other_s) & ((mover_e[:, None] > other_e) | ((mover_e[:, None] == other_e) & (mover_t[:, None] <= token[None, :]))))
		receiver_m = torch.where(mover_first, mover_m[:, None].expand(-1, HO), other_m)
		receiver_r = torch.where(mover_first, mover_r[:, None].expand(-1, HO), other_r)
		giver_m = torch.where(mover_first, other_m, mover_m[:, None].expand(-1, HO))
		giver_r = torch.where(mover_first, other_r, mover_r[:, None].expand(-1, HO))
		mover_first_a = mover_first.unsqueeze(-1)
		receiver_c, receiver_n = torch.where(mover_first_a, mine_c, other_c), torch.where(mover_first_a, mine_n, other_n)
		giver_c, giver_n = torch.where(mover_first_a, other_c, mine_c), torch.where(mover_first_a, other_n, mine_n)
		given = ft.bulk_moves(receiver_c, giver_c)  # (GIVE_ALL's way: what fits)
		none = torch.full_like(giver_c, -1)
		all_in = ft.led_values(torch.cat([receiver_c, torch.where(given, giver_c, none)], dim=-1), torch.cat([receiver_n, giver_n * given], dim=-1), receiver_m, receiver_r, self) + ft.led_values(
			torch.where(given, none, giver_c), giver_n * ~given, giver_m, giver_r, self
		)
		speed = self.creature_speed[vocab_index(joined_c, c.CREATURE_VOCAB)]
		present = (joined_c >= 0) & (joined_n > 0)
		slowest = torch.where(present, speed, torch.full_like(speed, 1e9)).amin(dim=-1, keepdim=True)
		slow = present & (speed == slowest) & (speed < torch.where(present, speed, torch.full_like(speed, -1.0)).amax(dim=-1, keepdim=True))  # (none when all are as slow)
		fast = ft.led_values(torch.where(slow, torch.full_like(joined_c, -1), joined_c), joined_n * ~slow, receiver_m, receiver_r, self) + ft.led_values(
			torch.where(slow, joined_c, torch.full_like(joined_c, -1)), joined_n * slow, giver_m, giver_r, self
		)
		gain = (torch.maximum(all_in, fast) - mover_v[:, None] - other_v).clamp(min=0.0)  # [K, HO]
		met = (others.float() * gain[:, None, None, :]).amax(dim=-1)
		own = x["t_present"][:, :TO] & (x["t_owner"][:, :TO] == c.OWNER_SELF)
		garrison_c, garrison_n = x["t_garrison_creature"][:, :TO].index_select(0, decision), x["t_garrison_count"][:, :TO].float().index_select(0, decision)  # [K, TO, A]
		with_garrison = ft.led_values(
			torch.cat([mover_c.unsqueeze(1).expand(-1, TO, -1), garrison_c], dim=-1), torch.cat([mover_n.unsqueeze(1).expand(-1, TO, -1), garrison_n], dim=-1), mover_m[:, None], mover_r[:, None], self
		)  # [K, TO]
		gathered = with_garrison - mover_v[:, None] - ft.unled_lead(self) * f.town_gold[:, :TO].index_select(0, decision) - self.gather_loss(f).index_select(0, decision)
		garrison = gathered.clamp(min=0.0) * flat(main.float())[:, None]  # (main: f.army_main in the tile's value the network reads, f.main in MOVE's prior)
		entered = (on_tile(x["t_pos"][:, :TO], own).float() * garrison[:, None, None, :]).amax(dim=-1)
		return (met + entered) * self.gain(self.meeting_gain)

	def plain_grouped(self, x, logits, obj, fights, on_tile, ours_here, legal, fight=None, explore=None, flags=None):
		"""(config.move_plain_group, e5 for the user 2026-11-23 05:1x) the MOVE prior's logits with a hero window's plain
		tiles (no object, no fight, no hero or town of ours on it) counted together as one option: each of them less
		log(the number of legal plain tiles in that window), so "walk to open ground" weighs what its average tile weighs
		and the tiles' own values still order them within it. Off (the attribute unset or False): the logits as they are.
		Only the prior the tables take (tile_prior): the network's readings (tile_prior_view, tile_shift) unchanged."""
		if getattr(self, "fight_group_on", False) and fight is not None:  # (batch 1a: the tiles whose fight would lose us more than it returns count as one option, each less log(their number))
			losing = fights & (fight < 0)
			k = (losing & legal.bool()).flatten(1).sum(dim=1).clamp(min=1).to(logits.dtype)
			logits = logits - losing.to(logits.dtype) * torch.log(k)[:, None, None]
		if not getattr(self, "move_plain_group_on", False):
			return logits
		own_heroes = on_tile(x["h_pos"][:, :HO], x["h_present"][:, :HO] & (x["h_owner"][:, :HO] == c.OWNER_SELF)).any(dim=-1)
		plain = (obj < 0) & ~fights & ~own_heroes & ~ours_here.any(dim=-1)
		if getattr(self, "pair_plain_on", False) and flags is not None:  # (pair_plain, e5 2026-11-27 03:42: a hero of ours that holds what the pair's last exchange left (TILE_PAIR_UNCHANGED) is plain ground, not an option of its own: its meeting term ~0, 1.4 such walks a player-day in T. The tile's object is the hero (OBJ_HERO), so obj < 0 never takes it: added here. A town of ours on it stays out (ours_here); bring_army's pull is never on such a tile, it requires the flag off)
			plain = plain | (own_heroes & (obj == ft.OBJ_HERO) & ft.bit(flags, c.TILE_PAIR_UNCHANGED) & ~fights & ~ours_here.any(dim=-1))
		own_front, group_front = getattr(self, "plain_frontier_own_on", False), getattr(self, "plain_frontier_group_on", False)
		if (own_front or group_front) and explore is not None:  # (F1 / F2, e5's arms 2026-11-26 21:32: a plain tile with land to reveal left out of the plain group)
			frontier = plain & (explore >= FRONTIER_SHARE)
			plain = plain & ~frontier
		n = (plain & legal.bool()).flatten(1).sum(dim=1).clamp(min=1).to(logits.dtype)  # [K]
		logits = logits - plain.to(logits.dtype) * torch.log(n)[:, None, None]
		if group_front and explore is not None:  # (F2: the frontier tiles their own group, "walk to reveal land", each less log(their number); F1: each keeps its own logit)
			m = (frontier & legal.bool()).flatten(1).sum(dim=1).clamp(min=1).to(logits.dtype)
			logits = logits - frontier.to(logits.dtype) * torch.log(m)[:, None, None]
		return logits

	def tile_features(self, x, windows, f):
		"""Each window tile's features [K, W, W, ...] (K windows): its value in gold (the object we may take there + the
		expected return of the fight stepping there starts + the land it reveals) and that value as the MOVE prior's
		logit; the features for ActionScore (MOVE_FEATURES) and for the window's convolutions (CELL_FEATURES)."""
		k = windows.shape[0]
		decision = torch.div(windows, HO, rounding_mode="floor")  # [K]

		def pick(name):  # [K, W, W] of a [B, HO, W, W] input
			return x[name].reshape((-1,) + tuple(x[name].shape[2:])).index_select(0, windows)

		# Each window's hero and middle tile (schema 17, features.window_heroes): its slot's own hero, around where it
		# stands, or a further window of a hero of ours around tiles it reaches today outside its own (past a gate or a
		# monolith, down a long road). Everything below is the hero's (heroes) at the window's tiles (middle), so a tile of
		# a further window is priced as one of its own window is
		heroes, middle = ft.window_heroes(x, windows)

		def ours(values):  # [K] of a [B, H] per-hero value: the window's hero
			return values[:, :HO].reshape(-1).index_select(0, heroes)

		flags = pick("w_flags")
		offsets = torch.arange(W, device=flags.device) - c.WINDOW_RADIUS
		dy, dx = torch.meshgrid(offsets, offsets, indexing="ij")
		tile_x, tile_y = middle[:, 0, None, None] + dx, middle[:, 1, None, None] + dy  # [K, W, W] (rows: y, columns: x)
		tile_z = middle[:, 2, None, None].expand_as(tile_x)

		def on_tile(pos, present):  # [K, W, W, N]: entity n of the window's decision stands on the tile
			pos, present = pos.index_select(0, decision), present.index_select(0, decision)
			return (
				(pos[:, None, None, :, 0] == tile_x.unsqueeze(-1)) & (pos[:, None, None, :, 1] == tile_y.unsqueeze(-1))
				& (pos[:, None, None, :, 2] == tile_z.unsqueeze(-1)) & present[:, None, None, :]
			)

		def of(here, values):  # [K, W, W]: the value of the entity on the tile (0 if none)
			return (here.float() * values.index_select(0, decision)[:, None, None, :]).amax(dim=-1)

		# What taking the tile's object is worth: only an object's entrance we may take (not a hero or a wandering
		# monster, not ours, not visited by us or by this hero: VCMI's own flags, what we know; nor one whose visit by this
		# hero would give nothing, by what we know: B1b's TILE_EMPTY_FOR_HERO, AlphaMapAI::emptyVisit)
		obj, subtype, owner = pick("w_object"), pick("w_subtype"), pick("w_owner")
		gate = (
			ft.bit(flags, c.TILE_VISITABLE) & (obj >= 0) & (obj != ft.OBJ_HERO) & (obj != ft.OBJ_MONSTER) & (owner != c.OWNER_SELF)
			& ~ft.bit(flags, c.TILE_VISITED_BY_PLAYER) & ~ft.bit(flags, c.TILE_VISITED_BY_HERO) & ~ft.bit(flags, c.TILE_EMPTY_FOR_HERO)
		)
		# Who we would fight there: wandering monsters, an enemy hero, a town not ours, a creature bank's guards
		heroes_here = on_tile(x["h_pos"], x["h_present"] & (x["h_owner"] != c.OWNER_SELF))
		towns_here = on_tile(x["t_pos"], x["t_present"] & (x["t_owner"] != c.OWNER_SELF))
		armed_here = on_tile(x["a_pos"], x["a_present"])  # (a garrison not ours: its battle starts there)
		town_value = of(towns_here, f.town_value + f.town_take_gain.unsqueeze(-1))  # (B2: taking one while we have none)
		worth = self.object_gold(obj, subtype, town_value) + self.artifact_price_shift(obj, subtype)
		if getattr(self, "primary_sites_on", False):  # (spec PS: a primary site at what its points add to the window's hero, in place of object_gold)
			site = f["primary_site_worth"].reshape(-1, f["primary_site_worth"].shape[-1]).index_select(0, heroes)  # [K, V]
			worth = torch.where(self.primary_site(obj), site.gather(1, vocab_index(obj, c.OBJECT_VOCAB).reshape(obj.shape[0], -1)).reshape(obj.shape), worth)
		object_gold = worth * self.class_worth_gain(obj) * gate  # (spec AP: an artifact at its price)
		creature = pick("w_creature")
		monster = creature >= 0
		index = vocab_index(creature, c.CREATURE_VOCAB)
		count = ft.typical_counts(pick("w_count"), ft.bit(flags, c.TILE_EXACT_COUNT), self) * monster
		bank_power, bank_health = self.bank_guards(obj, subtype)
		bank = gate & (bank_power > 0)
		on_hero, on_town = heroes_here.any(dim=-1), towns_here.any(dim=-1)
		has_enemy = monster | on_hero | on_town | bank | armed_here.any(dim=-1)
		their_strength = torch.maximum(
			torch.maximum(torch.log1p(count * self.fight_value[index]) * monster, torch.log1p(bank_power) * bank),
			torch.maximum(torch.maximum(of(heroes_here, f.hero_strength), of(towns_here, f.town_strength)), of(armed_here, torch.log1p(f.armed_power))),
		)
		if getattr(self, "far_guard_on", False) and "far_guard" in f:  # (far_guard, e5 for the user 2026-11-28 10:09: a far entry onto a town not ours (ALPHA_MAP_FAR_TOWN's, 1-3 turns away) fights its garrison, its visitor and the strongest hero of its owner that can be home before we arrive, together)
			far = pick("move_mask").bool() & (pick("w_turns") >= 1) & on_town
			their_strength = torch.where(far, self.far_defence(f, decision, towns_here, heroes_here, pick("w_turns")), their_strength)
		our_strength = ours(f.hero_strength)
		ratio = (our_strength[:, None, None] - their_strength) * has_enemy  # log of ours / theirs
		# What the fight takes from a rival: its hero's or garrison's army, and a town of its own (wandering monsters, banks
		# and neutral towns are nobody's)
		rival_towns = on_tile(x["t_pos"], x["t_present"] & (x["t_owner"] != c.OWNER_SELF) & (x["t_owner"] != c.OWNER_NONE))
		their_gold = of(heroes_here, f.hero_gold) + of(towns_here, f.town_gold) + of(rival_towns, f.town_value)
		their_health = (
			count * self.creature_health[index] + bank_health * bank + of(heroes_here, f.hero_health) + of(towns_here, f.town_health)
			+ of(armed_here, f.armed_health) + ft.HERO_XP * on_hero + ft.TOWN_XP * on_town
		)
		# The fight's expected return (gold): win it and gain its experience and the enemy's loss, minus what it costs
		sharpness = ft.bounded(self.fight_sharpness, 0.5, 8.0, 4.0, CORRECTION_STEP)
		loss, win = ft.expected_loss(ratio, has_enemy), ft.win_chance(ratio, sharpness)
		measured = getattr(self, "fight_measured_on", False)
		if measured:  # (fight_measured: a hero-less army as our battles measured it; an enemy hero and a town as before)
			heroless = has_enemy & ~on_hero & ~on_town & ~bank & ~armed_here.any(dim=-1)  # (a bank's guards and a garrison as before: e5 07:22, the mask by kind; no garrison battle in the calibration)
			loss = torch.where(heroless, ft.expected_loss_measured(ratio, has_enemy), loss)
			win = torch.where(heroless, ft.win_chance_measured(ratio), win)
		gain = their_gold * self.gain(self.enemy_value) + ft.experience_value(ours(x["h_exp"].clamp(min=0).float())[:, None, None], their_health, ours(f.level_gain)[:, None, None], self)
		# What a lost battle takes besides the army: the hero's worth (a fresh one's HERO_BASE and what it has gained since)
		# and the rest of a hire's price (a fresh hero's loss: a hire's 2,500, as before skills were priced)
		hero = ours(f.hero_worth) + (HERO_HIRE_COST - self.hero_base) * self.gain(self.hero_value)
		fight = ft.fight_return(win, loss, ours(f.hero_gold)[:, None, None], hero[:, None, None], gain) * has_enemy
		# Kill a guard, take what it blocks (Nullkiller2's ClusterBehavior): a wandering monster's fight counts part of the
		# best object in a region we reach only through its zone (features.blocked_by_guards), as often as we win it
		zone = ft.bit(flags, c.TILE_GUARDED)
		unreachable = pick("w_turns") < 0
		region = ft.bit(flags, c.TILE_ON_MAP) & ft.bit(flags, c.TILE_REVEALED) & ~ft.bit(flags, c.TILE_BLOCKED) & unreachable & ~zone
		behind = ft.blocked_by_guards(object_gold * unreachable, region, zone.float(), monster.float())
		fight = fight + self.block_share() * win * behind
		# Stepping into a wandering monster's zone of control starts its fight: the worst guard's
		guarded = ft.bit(flags, c.TILE_GUARDED) & ~has_enemy
		# The fight's log strength ratio (ours over theirs) where one starts, the tile's own enemy's or the worst guard's
		# next to a tile of a monster's zone (model_v2's pair features; joint7, 2026-11-03: heroes with less than 1,000
		# gold of army stepped into fights 54x their strength, 97% lost)
		fight_ratio = torch.where(guarded, ft.worst_guard(ratio, monster, guarded), ratio)
		fight = fight + ft.worst_guard(fight, monster, guarded)
		loss = torch.maximum(loss, -ft.worst_guard(-loss, monster, guarded))
		win = torch.where(guarded, ft.worst_guard(win, monster, guarded), win * has_enemy)
		# A guard we cannot see: VCMI flags a visible tile of the zone of a monster that stands in fog (its
		# guardingCreaturePosition checks only the tile), and worst_guard finds no monster next to it, so the fight was
		# worth 0 and the tile's exploration came on top (2026-11-05: 5 of joint7's 46 hopeless MOVE attacks on fight
		# tiles, heroes of 50-1,300 gold against 2,420-7,350, each with fog next to the tile). Its fight is the worst this
		# window's monsters show (an RMG zone's are of one strength), UNSEEN_GUARD_RATIO's where it shows none; no gain
		unseen = guarded & ~ft.next_to_monster(monster)
		unseen_ratio = ft.window_worst(ratio, monster, UNSEEN_GUARD_RATIO)
		unseen_loss, unseen_win = ft.expected_loss(unseen_ratio, unseen), ft.win_chance(unseen_ratio, sharpness)
		if measured:  # (an unseen guard is a monster: hero-less)
			unseen_loss, unseen_win = ft.expected_loss_measured(unseen_ratio, unseen), ft.win_chance_measured(unseen_ratio)
		fight_ratio = torch.where(unseen, unseen_ratio, fight_ratio)
		fight = torch.where(unseen, ft.fight_return(unseen_win, unseen_loss, ours(f.hero_gold)[:, None, None], hero[:, None, None], 0.0), fight)
		loss, win = torch.where(unseen, unseen_loss, loss), torch.where(unseen, unseen_win, win)
		fights = has_enemy | guarded
		# The fight in four estimates of strength (the user, 2026-11-04: several that agree are easier to act on), each a
		# log ratio ours over theirs, for this hero and for our main army (our strongest hero), where a fight starts (the
		# tile's own enemy's, or the worst guard's next to a tile of a monster's zone):
		#   army    count x fight value (Nullkiller2's getArmyStrength)
		#   total   that and the hero's attack and defense (Nullkiller2's getTotalStrength): `ratio`'s
		#   race    a damage race (features.race_strength): each side's hit points x its damage a round at its attack
		#           against the other's defense
		#   spells  the race with our best damage spell a round (features.spell_damage)
		# A creature bank's guards are known only by strength and hit points: their race is the army estimate
		monster_damage = count * self.creature_damage[index]
		monster_health = count * self.creature_health[index]
		their_army = torch.maximum(
			torch.maximum(torch.log1p(count * self.fight_value[index]) * monster, torch.log1p(bank_power) * bank),
			torch.maximum(torch.maximum(of(heroes_here, torch.log1p(f.hero_power)), of(towns_here, torch.log1p(f.town_power))), of(armed_here, torch.log1p(f.armed_power))),
		)
		their_hp = monster_health + of(heroes_here, f.hero_health) + of(towns_here, f.town_health) + of(armed_here, f.armed_health)
		their_damage = monster_damage + of(heroes_here, f.hero_damage) + of(towns_here, f.town_damage) + of(armed_here, f.armed_damage)
		their_attack = (
			monster_damage * self.creature_attack[index] + of(heroes_here, f.hero_damage * f.hero_attack) + of(towns_here, f.town_damage * f.town_attack) + of(armed_here, f.armed_damage * f.armed_attack)
		) / their_damage.clamp(min=1e-6)
		their_defense = (
			monster_health * self.creature_defense[index] + of(heroes_here, f.hero_health * f.hero_defense) + of(towns_here, f.town_health * f.town_defense) + of(armed_here, f.armed_health * f.armed_defense)
		) / their_hp.clamp(min=1e-6)
		own_slot = x["h_present"][:, :HO] & (x["h_owner"][:, :HO] == c.OWNER_SELF)
		strongest = torch.where(own_slot, f.hero_strength[:, :HO], torch.full_like(f.hero_strength[:, :HO], -1e9)).argmax(dim=1)  # [B]

		def of_main(values):  # [K] of a [B, H] per-hero value: our strongest hero's, for each window's decision
			return values[:, :HO].gather(1, strongest.unsqueeze(1)).squeeze(1).index_select(0, decision)

		def estimates(pick_hero):  # pick_hero: ours or of_main -> [K, W, W, 4] (army, total, race, spells)
			side = lambda values: pick_hero(values)[:, None, None]  # noqa: E731
			army = side(torch.log1p(f.hero_power)) - their_army
			race = ft.race_strength(side(f.hero_health), side(f.hero_damage), side(f.hero_attack), side(f.hero_defense), their_hp, their_damage, their_attack, their_defense)
			spells = ft.race_strength(side(f.hero_health), side(f.hero_damage), side(f.hero_attack), side(f.hero_defense), their_hp, their_damage, their_attack, their_defense, side(f.hero_spells))
			out = []
			for r in (army, side(f.hero_strength) - their_strength, torch.where(bank, army, race), torch.where(bank, army, spells)):
				r = r * has_enemy
				guard = torch.where(guarded, ft.worst_guard(r, monster, guarded), r)
				out.append(torch.where(unseen, ft.window_worst(r, monster, UNSEEN_GUARD_RATIO), guard))
			return torch.stack(out, dim=-1)

		this_hero, main_army = estimates(ours), estimates(of_main)
		# How hopeless the fight is by the kindest of this hero's estimates (features.hopeless: smooth; a guard 54x our
		# strength ~0.92)
		hopeless = ft.hopeless(this_hero.amax(dim=-1)) * fights
		# The land a step there shows: the tiles in sight we have not revealed; a teleporter's entrance no exit of which
		# we have seen (TILE_UNSEEN_EXIT, schema 17) shows land we know nothing of, a whole sight of it (VCMI's pathfinder
		# goes through a gate only to an exit we see, so before the flag such a gate was a tile worth nothing: nothing on
		# it, the land around it long revealed). Not a whirlpool's, which takes troops for the passage
		explore = torch.maximum(ft.unexplored_around(flags), (ft.bit(flags, c.TILE_UNSEEN_EXIT) & (obj != ft.OBJ_WHIRLPOOL)).float())
		# The object is ours only if we win the fight in front of it (a bank's guards, a monster's zone, a town's garrison)
		meeting = self.meeting_value(x, f, decision, heroes, on_tile, f.army_main)  # (the value the network reads: the strongest army's hero as the main)
		if getattr(self, "far_town_on", False):  # (spec LW: a far entry onto a town not ours (far_town's mask: legal, w_turns >= 1) has its town's worth x far_town_weight; the fight's return and the night not)
			far_entry = pick("move_mask").bool() & (pick("w_turns") >= 1) & on_town
			object_gold = torch.where(far_entry, object_gold * self.far_town_weight(), object_gold)
		value = object_gold * torch.where(fights, win, torch.ones_like(win)) + fight + explore * self.explore_gold() + meeting
		parts = {"object": object_gold * torch.where(fights, win, torch.ones_like(win)), "fight": fight, "explore": explore * self.explore_gold(), "meeting": meeting}  # (readings only: tile_parts, e5 11-27 07:38)
		meeting_shift = self.meeting_value(x, f, decision, heroes, on_tile, f.main, f.main_score) - meeting if self.main_on else None  # (M: MOVE's prior with the new main's GATHER and the exchange's receiver by own score)
		# The value as gold a day (e5 for the user, 2026-11-15; features.move_rate), and over the hero's capital (its IRR:
		# features.hero_capital): before the time discount and the danger below, model_v2's MOVE pair reads their four
		# views (rate_views) through a layer at 0 to begin with
		rate = ft.move_rate(value, ours(x["h_move"]), ours(x["h_move_max"]), pick("w_move_left"), pick("w_turns"))
		rate = ft.rate_views(rate, pick("move_mask").bool(), ours(ft.hero_capital(x, f, self)), decision, x["h_move"].shape[0])
		# That gain discounted by the time to reach the tile as Nullkiller2 discounts its targets (PriorityEvaluator::
		# evaluateMovement, as travel_prior does TRAVEL's areas): by the part of a day's movement it costs, raised to
		# move_discount_power, 0 at the start (the score as before) and 1 its full discount. Nullkiller2 scores every
		# target, near or far, as value by cost, so a pickup on the way outranks a far goal (the user, 2026-11-02: value
		# per movement cost as an op on what the model has, the old score while it is unused). The danger below stays
		# where the move ends, undiscounted
		left_now = pick("w_move_left")
		days = torch.where(
			left_now >= 0,
			(ours(x["h_move"]).float()[:, None, None] - left_now.float()).clamp(min=0) / ours(x["h_move_max"]).float().clamp(min=1)[:, None, None],
			pick("w_turns").clamp(min=1).float(),
		)
		discount = ft.movement_discount(days, ft.bounded(self.travel_exponent, 0.7, 2.0, 1.3, CORRECTION_STEP))
		value = value * discount ** self.move_discount_power()
		parts["discount"] = (discount ** self.move_discount_power()).expand_as(value)
		if meeting_shift is not None:
			meeting_shift = meeting_shift * discount ** self.move_discount_power()
		# Danger: the enemy heroes we see, their reach to the tile x P(they beat this hero); what ending the move there
		# instead of where the hero stands changes in the expected loss (army, hero, its replacement: hero); our towns'
		# danger on them
		enemies = tuple(t.index_select(0, decision) for t in ft.enemies(x, f.hero_strength))
		near, theirs = ft.reach(enemies, tile_x, tile_y, tile_z)  # [K, W, W, E]
		danger = (near * torch.sigmoid(2 * (theirs - our_strength[:, None, None, None]))).amax(dim=-1)
		# (where the hero stands: its own window's middle tile, another tile for a further window's)
		stand = x["h_pos"][:, :HO].reshape(-1, 3).index_select(0, heroes)[:, :, None, None]  # [K, 3, 1, 1]
		near_here, theirs_here = ft.reach(enemies, stand[:, 0], stand[:, 1], stand[:, 2])  # [K, 1, 1, E]
		here = (near_here * torch.sigmoid(2 * (theirs_here - our_strength[:, None, None, None]))).amax(dim=-1)[:, 0, 0]
		at_stake = (ours(f.hero_gold) + hero) * self.gain(self.danger_gain)
		danger_value = (here[:, None, None] - danger) * at_stake[:, None, None]
		value = value + danger_value
		parts["danger_value"] = danger_value
		# The night (2026-11-10): what ending the day there instead of where the hero stands changes in P(it is lost
		# tonight) x what a lost battle takes, in gold like a pickup (night_weight: 1 at the start). In a town of ours the
		# hero is not alone: an enemy must beat the town's defence with it (features.sheltered_danger), on the town's tile
		# and where the hero stands in one; elsewhere the danger above. It replaces the danger term in the logit prior
		# alone (night_value): the network's inputs (the danger feature, the prior as a feature) stay as they were, which
		# its weights were trained on. joint7's heroes killed on the enemy's turn: 2 of 130 in a town; the danger term had
		# been learned down to 0.37 of its prior, a town as dangerous as open ground, staying in one no shelter
		own_towns = x["t_present"][:, :TO] & (x["t_owner"][:, :TO] == c.OWNER_SELF)
		manned = self.town_strength(x, f.town_power, manned=True)
		sheltered, open_ = ft.sheltered_danger(x, f.hero_strength, manned, decision, torch.remainder(heroes, HO), enemies)  # [K, TO]
		in_town = on_tile(x["t_pos"][:, :TO], own_towns) & open_[:, None, None, :]  # [K, W, W, TO] (a town it can be inside: features.shelter_open)
		night = torch.where(in_town.any(dim=-1), (in_town.float() * sheltered[:, None, None, :]).amax(dim=-1), danger)
		stands_in = ((x["t_pos"][:, :TO].index_select(0, decision) == stand[:, None, :, 0, 0]).all(dim=-1) & own_towns.index_select(0, decision) & open_).float()  # [K, TO]
		night_here = torch.where(stands_in.amax(dim=-1) > 0, (stands_in * sheltered).amax(dim=-1), here)
		night_value = (night_here[:, None, None] - night) * ((ours(f.hero_gold) + hero) * self.night_weight())[:, None, None]
		parts["night_own"] = night_value
		parts["night_towns"] = torch.zeros_like(night_value)
		if self.town_night:  # (and our towns' night: features.town_night, ALPHA_TOWN_NIGHT=1)
			ends = torch.stack([tile_x, tile_y, tile_z], dim=-1).reshape(k, -1, 3)
			feasible = None
			if getattr(self, "day_return_on", False):  # (day_return, e5 for the user 2026-11-27 10:51: a tile the hero can walk back to its town from tonight is priced as the town with it inside)
				extra = x["w_extra"][:, :HO].reshape(-1).index_select(0, windows) if "w_extra" in x else torch.zeros_like(windows)
				feasible = ft.town_return(x, decision, torch.remainder(heroes, HO), extra, pick("w_move_left"), pick("w_turns"), tile_x, tile_y, tile_z).reshape(k, -1, TO)
				if getattr(self, "return_unthreatened_on", False):  # (return_unthreatened, e5 for the user 2026-11-29: hiding from a STRONGER rival stays as it is: no way back for a town one is near)
					feasible = feasible & ~ft._feature_town_stronger_rival(x, f.hero_strength, decision, torch.remainder(heroes, HO), enemies)[:, None, :]
			towns = ft.town_night(x, f.hero_strength, manned, f.town_strength, f.town_stakes, decision, torch.remainder(heroes, HO), enemies, ends, f.phi_total if self.town_night == 2 else None, sortie=getattr(self, "town_sortie_on", False) and getattr(self, "loss_linear_on", False), feasible=feasible)
			night_value = night_value + towns.reshape(k, W, W) * self.night_weight()
			parts["night_towns"] = towns.reshape(k, W, W) * self.night_weight()
		if getattr(self, "far_town_on", False) and "travel_night" in f:  # (far_town, e5 16:13: a MOVE onto the entrance of a town not ours 1-3 turns away (the client's ALPHA_MAP_FAR_TOWN mask) is priced at night where the hero stands tonight: TRAVEL's night for that hero and the tile's area, in place of the tile's own)
			far = pick("move_mask").bool() & (pick("w_turns") >= 1) & on_town  # [K, W, W]
			side = (2 * ft.block_side(x)).index_select(0, decision)[:, None, None]
			row = torch.div(tile_y.clamp(min=0), side, rounding_mode="floor").clamp(max=c.TRAVEL_GRID - 1)
			column = torch.div(tile_x.clamp(min=0), side, rounding_mode="floor").clamp(max=c.TRAVEL_GRID - 1)
			area = ((tile_z.clamp(min=0, max=c.MAP_LEVELS - 1) * c.TRAVEL_GRID + row) * c.TRAVEL_GRID + column).long()  # [K, W, W] (features.area_index's)
			tn = f["travel_night"].reshape(-1, f["travel_night"].shape[-1]).index_select(0, decision * HO + torch.remainder(heroes, HO))  # [K, A]
			far_night = tn.gather(1, area.reshape(area.shape[0], -1)).reshape(area.shape)
			far_night = torch.where(far_night < 0, self.far_nights_value() * pick("w_turns").clamp(min=1).to(far_night.dtype) * far_night, far_night)  # (e5 16:33: a far MOVE of k turns is 2k nights away from home; a loss grows with the exposure, a gain is priced once)
			night_view = night_value  # (e5 16:19: the views keep the old night on the far tiles: the arm changes the mask and the logits' night only)
			night_value = torch.where(far, far_night, night_value)
			parts["night_own"] = torch.where(far, far_night, parts["night_own"])
			parts["night_towns"] = torch.where(far, torch.zeros_like(far_night), parts["night_towns"])
		if getattr(self, "meet_no_night_on", False):  # (meet_no_night, b1 for e5 2026-11-28 12:17: a MOVE onto a tile where another hero of ours stands is a meeting: the mover stops short of it, on the tile before, and spends the night where that leaves it, not on the tile. Its night term (the danger there against where the mover stands) was a phantom: LS2F's 07r1 d49 and 10r0 d52, a hero on a gate's entrance with an enemy in reach, our hero on the exit across it, +17,718 and +4,979 gold for "ending the day" on the exit; the engine makes the meeting, the exchange ENDs, nothing changes, and the same pull picks it again (NO_EFFECT, 3 of LS2F's 3 failed actions). Such a tile's night is 0 here, the night of where the mover stands; the meeting's own term, the network's inputs and the views unchanged)
			mover = torch.remainder(heroes, HO)
			others = on_tile(x["h_pos"][:, :HO], ft.own_heroes(x)) & (torch.arange(HO, device=mover.device)[None, None, None, :] != mover[:, None, None, None])  # [K, W, W, HO]
			# (v2, b1 12:5x after the K3/FIN1 replay: in a hero's own window the mover stops on the tile before ours and sleeps next to it, so that night is about the tile's: v1's 0 everywhere took a true penalty off meetings near enemies (own-window first meetings d8+ 0.171 -> 0.238 a decision). The phantom is only where the mover stops away from the tile: a further window's (past a gate or a monolith: it stops on the entrance) or a tile next to where it stands (it does not move))
			further = (x["w_extra"][:, :HO].reshape(-1).index_select(0, windows) != 0)[:, None, None]  # [K, 1, 1]
			beside = (tile_z == stand[:, 2]) & (torch.maximum((tile_x - stand[:, 0]).abs(), (tile_y - stand[:, 1]).abs()) <= 1)  # [K, W, W]
			meet = others.any(dim=-1) & (further | beside)
			night_value = torch.where(meet, torch.zeros_like(night_value), night_value)
			parts["night_own"] = torch.where(meet, torch.zeros_like(parts["night_own"]), parts["night_own"])
			parts["night_towns"] = torch.where(meet, torch.zeros_like(parts["night_towns"]), parts["night_towns"])
		defend = (on_tile(x["t_pos"][:, :TO], own_towns).float() * f.town_danger.index_select(0, decision)[:, None, None, :]).amax(dim=-1)
		move_left = pick("w_move_left")
		left = (move_left.clamp(min=0).float() / ours(x["h_move_max"]).clamp(min=1).float()[:, None, None]).clamp(max=1) * (move_left >= 0)
		# Nullkiller2's plans across days, as weak pulls in logits (pull_weights): a main hero toward a town of ours that can
		# reinforce it, any hero toward one under threat, a scout with troops toward a main hero
		own = x["t_present"][:, :TO] & (x["t_owner"][:, :TO] == c.OWNER_SELF)
		ours_here = on_tile(x["t_pos"][:, :TO], own)
		home_weight, defend_weight, ferry_weight, _, _ = self.pull_weights()

		def pulled(main_flags):  # (the pulls' logits by these main heroes; the main heroes on each tile; the window's hero main?; the pulls)
			here = on_tile(x["h_pos"][:, :HO], main_flags)
			is_main = ours(main_flags.float())
			pulls = torch.tanh(
				torch.stack(
					[of(ours_here, f.reinforcements) * is_main[:, None, None], of(ours_here, f.town_danger * f.town_stakes), here.any(dim=-1).float() * (ours(f.hero_gold) * (1 - is_main))[:, None, None]],
					dim=-1,
				) / ft.PULL_SCALE
			)  # [K, W, W, 3]
			return (torch.stack([home_weight, defend_weight, ferry_weight]) * pulls).sum(dim=-1) - self.safety_weight() * hopeless, here, is_main, pulls

		rest, mains_here, main, pulls = pulled(f.army_main)  # (the network's input, MOVE's features, the views: the strongest army's hero as the main)
		rest_prior = pulled(f.main)[0] if self.main_on else rest  # (M: the MOVE prior's pulls by the new main)
		fits = None
		if getattr(self, "bring_fits_on", False):  # (bring_fits: the gold of the window's hero's army that fits each hero of ours, on that hero's tile [K, W, W])
			k = windows.shape[0]
			mover = torch.remainder(heroes, HO)
			xk = {n: x[n].index_select(0, decision) for n in ("h_army_creature", "h_army_count")}
			fit = ft._fits_gold(xk, self, mover[:, None].expand(k, HO), torch.arange(HO, device=mover.device)[None, :].expand(k, HO), less_kept=True)  # [K, HO]
			fit = fit * (torch.arange(HO, device=mover.device)[None, :] != mover[:, None])
			fits = (on_tile(x["h_pos"][:, :HO], ft.own_heroes(x)).float() * fit[:, None, None, :]).amax(dim=-1)
		entry_terms = ft.move_entry_terms(self, ours(f.hero_gold), of(on_tile(x["h_pos"][:, :HO], ft.own_heroes(x)), f.hero_gold[:, :HO]), pick("w_turns"), flags, ferry_weight * pulls[..., 2], fits)
		parts["safety"] = -self.safety_weight() * hopeless * torch.ones_like(value)
		parts["pulls"] = rest_prior - parts["safety"]
		parts["entry_terms"] = entry_terms * torch.ones_like(value)
		rest_prior = rest_prior + entry_terms  # (the collector of MOVE's prior terms: 0 with their switches off)
		parts["meeting_shift"] = meeting_shift if meeting_shift is not None else torch.zeros_like(value)
		prior = ft.value_logit(value) + rest  # (the network's input, as before the night term)
		value_prior = value + meeting_shift if meeting_shift is not None else value
		logits = self.loss_logit(value_prior - danger_value + night_value, f.phi_total.index_select(0, decision)[:, None, None]) + rest_prior  # (the MOVE prior's logits: tile_prior; loss_linear: a net loss charged linearly)
		view = ft.value_logit(value - danger_value + night_value) + rest if self.main_on else logits  # (model_v2's views: tile_prior_view)
		if getattr(self, "far_town_on", False) and "travel_night" in f:  # (far_town: the views as with the tile's own night)
			view = ft.value_logit(value - danger_value + night_view) + rest if self.main_on else self.loss_logit(value_prior - danger_value + night_view, f.phi_total.index_select(0, decision)[:, None, None]) + rest_prior
		# model_v2's MOVE features beside MOVE_FEATURES, relative so they keep their meaning on any map and day (the user,
		# 2026-11-04): hopeless (above); the object as a share of our Φ (log(1 + 100 x share) / 3: 1% 0.23, 10% 0.8); where
		# a fight starts, what losing it takes (the army, the hero, its replacement) and what winning it takes (the enemy's
		# loss and the experience, the object there and what a guard blocks), each a share of Φ; our town here, its danger x
		# its stakes as a share of Φ; and what this hero can take into its army here (a town's reinforcements over its own
		# army; a scout's army over the main hero's it would join)
		phi = f.phi_total.clamp(min=1000.0).index_select(0, decision)[:, None, None]
		share = lambda gold: torch.log1p(100.0 * gold.clamp(min=0) / phi) / 3  # noqa: E731
		stake = (ours(f.hero_gold) + hero)[:, None, None] * fights
		taken = (torch.where(guarded, ft.worst_guard(gain, monster, guarded), gain * has_enemy) + object_gold + behind) * fights
		reinforce = torch.log1p(of(ours_here, f.reinforcements) / (ours(f.hero_gold)[:, None, None] + 500.0)) / 3
		ferry = torch.log1p(ours(f.hero_gold)[:, None, None] * (1 - main)[:, None, None] / (of(mains_here, f.hero_gold[:, :HO]) + 500.0)) / 3 * mains_here.any(dim=-1)
		relative = torch.stack(
			[hopeless, share(object_gold), share(stake), share(taken), share(of(ours_here, f.town_danger * f.town_stakes)), torch.maximum(reinforce, ferry)], dim=-1
		)  # [K, W, W, MOVE_RELATIVE]
		move = torch.cat(
			[
				torch.stack(
					[
						torch.tanh(prior / 4), torch.tanh(ft.value_logit(object_gold) / 4), torch.tanh(ft.value_logit(fight) / 4),
						loss, win, explore, danger, defend, left, fights.float(), torch.tanh(ft.value_logit(behind) / 4),
					],
					dim=-1,
				),
				pulls,
			],
			dim=-1,
		)  # MOVE_FEATURES
		turns = pick("w_turns")
		bits = torch.stack([torch.remainder(torch.div(flags, 1 << i, rounding_mode="floor"), 2) for i in range(c.N_TILE_FLAGS)], dim=-1).float()
		cells = torch.cat(
			[
				bits,
				scales(count, (5, 20, 80)),
				(move_left >= 0).float().unsqueeze(-1),
				left.unsqueeze(-1),
				torch.stack([turns == 0, turns == 1, turns >= 2, turns < 0], dim=-1).float(),
				(torch.stack([dx, dy, torch.maximum(dx.abs(), dy.abs())], dim=-1).float() / c.WINDOW_RADIUS).expand(k, W, W, 3),
				(ratio / 5).unsqueeze(-1),
				move,
			],
			dim=-1,
		)  # CELL_FEATURES
		return {
			"tile_value": value, "tile_prior": self.plain_grouped(x, logits, obj, fights, on_tile, ours_here, pick("move_mask"), fight, explore=explore, flags=flags), "tile_prior_raw": logits, "tile_prior_view": view, "tile_night": night, "tile_shift": logits - prior, "move_features": move, "cell_features": cells, "tile_object_gold": object_gold, "tile_fight_gold": fight, "tile_fight_ratio": fight_ratio, "tile_fights": fights.float(),
			"tile_fight_win": win, "tile_fight_loss": loss, "tile_fight_behind": behind, "tile_parts": torch.stack([parts[n] for n in TILE_PARTS], dim=-1),  # (readings: the fight's parts as the prior prices them, e5 11-27 07:03)
			"tile_stacks": (monster | guarded).float(),  # (a wandering monster or its zone: model_v2's battle head)
			"move_strength": ft.strength_view(torch.cat([this_hero, main_army], dim=-1)), "move_relative": relative,  # (model_v2: MOVE_STRENGTH, MOVE_RELATIVE)
			"move_rate": rate,  # (model_v2: the MOVE pair's gain-per-movement and IRR views, MOVE_RATE)
		}


class MapEncoder(nn.Module):
	"""The whole map as a minimap: MAP_GRID x MAP_GRID blocks a level (a block features.block_side tiles a side, its size
	an input), each with its tile counts (g_tiles), its objects' counts by class (features.object_counts) and the objects
	themselves (m_*: every one we see) scattered onto it: each block's mean object and its most important one (a
	learned importance). Only the objects there are embedded: a small map's few, an XL map's thousands. A convolution pyramid reads it down to 18 x 18 (TRAVEL's areas) and 9 x 9
	blocks. Returns the coarse blocks' features [B, L * COARSE^2, dm], which are on the map, and the areas' features
	[B, L * TG^2, area_dim] (the 18 x 18 level's with its 9 x 9 block's)."""

	def __init__(self, dim, object_dim=32):
		super().__init__()
		emb = small_embedding
		self.object = emb(c.OBJECT_VOCAB + 1, object_dim)
		self.subtype = emb(c.SUBTYPE_ROWS, object_dim)
		self.owner = emb(c.OWNER_VOCAB + 1, object_dim)
		self.creature = emb(c.CREATURE_VOCAB + 1, object_dim)
		self.object_in = nn.Linear(OBJECT_FEATURES, object_dim)
		self.importance = nn.Linear(object_dim, 1)
		self.level = nn.Parameter(torch.zeros(L, 16))
		self.block_in = nn.Conv2d(BLOCK_FEATURES + 2 * object_dim + 1, 16, 1)
		self.down1 = nn.Conv2d(16, 32, 3, stride=2, padding=1)  # 36 -> 18
		self.conv1 = nn.Conv2d(32, 32, 3, padding=1)
		self.down2 = nn.Conv2d(32, dim, 3, stride=2, padding=1)  # 18 -> 9
		self.conv2 = nn.Conv2d(dim, dim, 3, padding=1)
		self.area_dim = 32 + dim

	def objects(self, x, f, rows):
		"""The vectors [P, object_dim] of the objects there (rows: their places in the flattened [B * MO] list)."""
		pick = lambda t: t.reshape((-1,) + tuple(t.shape[2:]))[rows]  # noqa: E731
		obj, owner, flags = pick(x["m_object"]), pick(x["m_owner"]), pick(x["m_flags"])
		numbers = torch.cat(
			[
				torch.stack(
					[
						ft.bit(flags, c.OBJECT_VISITED_BY_PLAYER).float(), ft.bit(flags, c.OBJECT_GUARDED).float(), ft.bit(flags, c.OBJECT_EXACT_COUNT).float(),
						(pick(x["m_visitors"]) != 0).float(), (owner == c.OWNER_SELF).float(), (owner > c.OWNER_SELF).float(), pick(f.map_gate).float(),
					],
					dim=-1,
				),
				scales(pick(f.map_monster_power), (1e3, 1e4, 1e5)),
				torch.tanh(ft.value_logit(pick(f.map_worth) * pick(f.map_gate)) / 4).unsqueeze(-1),
			],
			dim=-1,
		)
		return (
			self.object(vocab_index(obj, c.OBJECT_VOCAB)) + self.subtype(ft.bucket(obj, obj, pick(x["m_subtype"])))
			+ self.owner(vocab_index(owner, c.OWNER_VOCAB)) + self.creature(vocab_index(pick(x["m_creature"]), c.CREATURE_VOCAB)) + self.object_in(numbers)
		)

	def forward(self, x, f):
		b = x["g_day"].shape[0]
		present = x["m_object"] >= 0
		rows = torch.nonzero(present.reshape(-1)).squeeze(-1)  # the objects there: only they are embedded
		flat = self.objects(x, f, rows)
		# Each object's block: (decision, level, row, column)
		side = ft.block_side(x)
		pos = x["m_pos"].clamp(min=0)
		row = torch.div(pos[..., 1], side[:, None], rounding_mode="floor").clamp(max=G - 1)
		column = torch.div(pos[..., 0], side[:, None], rounding_mode="floor").clamp(max=G - 1)
		batch = torch.arange(b, device=pos.device)[:, None]
		cells = b * L * G * G
		index = (((batch * L + pos[..., 2].clamp(max=L - 1)) * G + row) * G + column).reshape(-1)[rows]
		weight = torch.exp(self.importance(flat).clamp(-10, 10))  # the block's most important objects count most
		zeros = flat.new_zeros(cells + 1, flat.shape[-1])
		total = zeros.index_add(0, index, flat)[:cells]
		count = flat.new_zeros(cells + 1, 1).index_add(0, index, torch.ones_like(weight))[:cells]
		weighted = zeros.index_add(0, index, flat * weight)[:cells]
		weights = flat.new_zeros(cells + 1, 1).index_add(0, index, weight)[:cells]
		tiles = x["g_tiles"].float().reshape(cells, c.N_GRID_COUNTS)
		on_map = tiles[:, c.GridCount.ON_MAP : c.GridCount.ON_MAP + 1]
		revealed = tiles[:, c.GridCount.REVEALED : c.GridCount.REVEALED + 1]
		block = side.float().repeat_interleave(L * G * G)[:, None]  # tiles a side of each block
		numbers = torch.cat(
			[
				on_map / block**2,
				revealed / on_map.clamp(min=1),
				tiles[:, c.GridCount.REVEALED + 1 :] / revealed.clamp(min=1),  # water, blocked, road: of the revealed
				scales(f.object_counts.reshape(cells, c.N_OBJECT_CLASSES), (1, 4)).flatten(-2),  # one? several?
				scales(block.squeeze(-1), (2, 8)),  # the map's scale: 1 tile a block on 36 x 36 maps, 4 on 144 x 144
			],
			dim=-1,
		)
		grid = torch.cat([numbers, total / count.clamp(min=1), weighted / weights.clamp(min=1e-6), torch.log1p(count) / 3], dim=-1)
		grid = grid.reshape(b * L, G, G, -1).permute(0, 3, 1, 2)
		hidden = F.gelu(self.block_in(grid) + self.level.repeat(b, 1)[:, :, None, None])
		hidden = F.gelu(self.down1(hidden))
		middle = hidden + self.conv1(F.gelu(hidden))  # [B * L, 32, TG, TG]
		hidden = F.gelu(self.down2(middle))
		hidden = hidden + self.conv2(F.gelu(hidden))  # [B * L, dm, COARSE, COARSE]
		valid = F.max_pool2d((on_map > 0).float().reshape(b * L, 1, G, G), G // COARSE).reshape(b, L * COARSE * COARSE) > 0
		blocks = hidden.reshape(b, L, -1, COARSE * COARSE).permute(0, 1, 3, 2).reshape(b, L * COARSE * COARSE, -1)
		areas = torch.cat([middle, F.interpolate(hidden, scale_factor=2, mode="nearest")], dim=1)  # what each area is part of
		areas = areas.reshape(b, L, self.area_dim, -1).permute(0, 1, 3, 2).reshape(b, L * TG * TG, self.area_dim)
		return blocks, valid, areas


class MapReader(nn.Module):
	"""Each of our heroes reads the map's coarse blocks by what they hold and where they lie from it: attention with a
	bias and a value term by direction and distance (features.relative_position)."""

	def __init__(self, dim, map_dim, heads=4):
		super().__init__()
		self.heads = heads
		self.q = nn.Linear(dim, dim)
		self.k = nn.Linear(map_dim, dim)
		self.v = nn.Linear(map_dim, dim)
		self.position_bias = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, heads))
		self.position_value = nn.Linear(8, dim)
		self.out = zero_output(nn.Linear(dim, dim))

	def forward(self, heroes, positions, blocks, valid, centres):
		"""heroes [B, N, d], positions [B, N, 3] -> [B, N, d] (0 at the start: out begins at 0)."""
		b, n, d = heroes.shape
		heads, dk = self.heads, d // self.heads
		relative = ft.relative_position(centres[:, None, :, :] - positions[:, :, None, :].float())  # [B, N, C, 8]
		q = self.q(heroes).reshape(b, n, heads, dk)
		k = self.k(blocks).reshape(b, -1, heads, dk)
		logits = torch.einsum("bnhd,bchd->bnhc", q, k) / math.sqrt(dk) + self.position_bias(relative).permute(0, 1, 3, 2)
		logits = logits.masked_fill(~valid[:, None, None, :], -1e4).softmax(dim=-1)  # [B, N, H, C]
		values = self.v(blocks)[:, None, :, :] + self.position_value(relative)  # [B, N, C, d]
		read = torch.einsum("bnhc,bnchd->bnhd", logits, values.reshape(b, n, -1, heads, dk)).reshape(b, n, d)
		return self.out(read)


class TravelScore(nn.Module):
	"""TRAVEL's learned logits [B, N, A] (its prior is CustomFeatures.travel_prior): for each hero and area, how its
	token matches the area's map features (a pointer), where the area lies from it (direction and distance in tiles)
	and what the area holds by itself."""

	def __init__(self, dim, area_dim):
		super().__init__()
		self.query = nn.Linear(dim, dim)
		self.key = nn.Linear(area_dim, dim)
		self.position = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 1))
		self.worth = nn.Linear(area_dim, 1)

	def forward(self, heroes, positions, areas, centres):
		relative = ft.relative_position(centres[:, None, :, :] - positions[:, :, None, :].float())  # [B, N, A, 8]
		pointer = torch.einsum("bnd,bad->bna", self.query(heroes), self.key(areas)) / math.sqrt(heroes.shape[-1])
		return pointer + self.position(relative).squeeze(-1) + self.worth(areas).squeeze(-1).unsqueeze(1)


class PairBias(nn.Module):
	"""An attention bias [B, heads, N, N] between tokens with a place on the map (heroes, towns, an option's object), by
	their offset in tiles (features.relative_position): which hero is near which town, whatever the map's size. It
	starts at 0."""

	def __init__(self, heads):
		super().__init__()
		self.net = nn.Sequential(nn.Linear(9, 16), nn.GELU(), zero_output(nn.Linear(16, heads)))

	def forward(self, positions, placed):
		both = (placed[:, :, None] & placed[:, None, :]).float().unsqueeze(-1)  # [B, N, N, 1]: query i, key j
		features = torch.cat([ft.relative_position(positions[:, None, :, :] - positions[:, :, None, :]), torch.ones_like(both)], dim=-1) * both
		return self.net(features).permute(0, 3, 1, 2)


# Parameters added since checkpoints were saved, each at 0 the model as before it existed: a checkpoint without them
# loads with them at 0 (with_added; 2026-11-02: features.move_discount, CustomFeatures.move_discount_power)
TAKE_LEAD_MARGIN = 1.0  # (config.take_best_leads: TAKE_BEST's lead over GIVE_ALL in starting preference, at least)
EXCHANGE_CLOSE_START = 1.6  # (END's starting preference in an EXCHANGE decision: set from a fresh model's dialogs, 2026-11-18)

LOSS_SCALE = 100.0  # (loss_linear, e5 2026-11-27 04:45: the logits a net loss of the whole empire's value costs MOVE's and TRAVEL's priors; 1% of it, 1 logit)
LEAVE_WEIGHT = 2.0  # (leave_behind: the logits a unit of value_logit(pending) costs; e5 2026-11-27: 0..4; sized by lsize.py on the base's 96 day-1 rows: P(the opening AND the buy before the starter's first MOVE, a race at the first decision with each on offer) 0.208 / 0.582 / 0.860 / 0.991 at 1 / 1.5 / 2 / 3; e5 wanted about 0.8)
FRONTIER_SHARE = 0.2  # (F1 / F2: a tile with explore >= this is frontier: 24 of a sight's 121 tiles unrevealed around it)
PAUSE_SHARE_START = 0.75  # (arm U: pause_share_weight's start, e5 2026-11-26)
OPENING_START = 2.0  # (opening_weight's start; e5 for the user 2026-11-24 10:06: 2, the replay's P(the opening before the first MOVE) 0.60, 25 of 36 seats; 5 was arm NCO's)
ADDED = ("features.pause_share", "features.opening_gain", "features.far_town_gain", "features.far_nights", "features.unseen_guard", "features.guard_reach", "features.guard_memory", "features.chain_hire_gain", "features.chain_out_gain", "features.army_within", "features.army_swap", "features.slot_default", "features.slot_swap", "features.slot_stay", "features.swap_gain", "features.swap_slot", "features.last_swap", "features.multi_split", "features.multi_merge", "features.multi_garrison", "features.multi_garrison_out", "features.hero_table", "features.town_bonus", "features.chest_main_xp", "features.book_main", "features.book_other", "buy_book_reset", "recruit_target_reset", "features.move_discount", "features.safety", "features.trade_unlock", "features.trade_cost", "features.recruit_yes", "features.visit_yes", "features.select_pick", "features.artifact_cost", "features.meeting_gain", "features.multi_weight", "features.give_all_cost", "features.gather_risk", "features.gather_cost", "features.disband_cost", "features.drop_scale", "features.drop_sign", "features.trade_waste", "encode_tiles.unseen_exit", "features.night_gain", "features.nk_gain", "features.nk_gain_fallback", "features.nk_survival", "features.nk_risk", "features.nk_beta", "features.nk_beta_fallback", "features.nk_label_gain", "features.nk_label", "features.nk_follow_shift", "features.nk_follow", "features.adv_gain_shift", "features.adv_gain", "features.town_guard_shift", "features.town_guard", "features.build_income_gain", "features.build_production_gain", "features.build_prior_gain", "features.build_faction_bias", "features.build_economy", "features.exchange_close", "features.exchange_close_on", "features.take_leads_on", "features.hall_bonus", "features.save_day_cost", "features.force_loss", "features.recruit_idle", "features.stronger_take", "features.bring_gain", "features.delay_gain")  # (2026-11-04: at 0, their starts: safety 6; TRADE's unlock 2, cost 0.5; YES at a dwelling, a guard, a quest 4; a selection's pick 3)
# Parts added since, by prefix: a checkpoint without them loads them as a new model starts them, heads nothing the AI
# reads depends on (their losses only: 2026-11-02, foresight.plan*, model_v2.plan_of) or layers whose output starts at 0
# (2026-11-03: model_v2's pair_fight and move_fight, the fight features; 2026-11-04: its strength estimates' pair_strength,
# the mixer (move_mix*: its direct path as the fresh model has it, Nullkiller2's rule) and the foresight's battle heads)
ADDED_HEADS = (  # (+ trade_option: TRADE's options' cost and unlock; option_flags: a question's battle and join, at 0; the question's
	# decision state, its keys' context at 0, the options' known features' weights at 0 and the components' own rows:
	# model_v2.migrate_option_head)
	"features.empire_alpha",  # (ALPHA: a checkpoint from before keeps the loading model's, its process's EmpireConfig, never 0)
	"build_loss_view.",  # (2026-11-23: the force-buy views' tiny layers, the loading model's own zero-output init)
	"features.switches",  # (2026-11-23 12:5x: the start-policy switches, all off in a checkpoint from before)
	"recruit_loss_view.",
	"hire_delay_view.",  # (R, 2026-11-23 21:1x: the hall delay's views' tiny layers, zero-output: the loading model's own init)
	"recruit_delay_view.",
	"build_delay_view.",
	"features.empire_no_town",  # (B2's no-town factor, as ALPHA: the loading model's, its process's EmpireConfig)
	"features.phi_hero_base",  # (Φ's hero base, its armyless share and the lead weight, 2026-11-15: as ALPHA, the loading model's)
	"features.phi_armyless_share",
	"features.phi_lead_weight",
	"features.give_all_exact",  # (config.give_all_exact, 2026-11-15: off, the loading model's)
	"features.rate_weights",  # (the MOVE views' corrections, 2026-11-15: 0, the loading model's)
	"features.stock_weight",  # (BUILD's stockpile weight, 2026-11-15: 0 raw = 1, the loading model's)
	"features.week_weights",  # (BUILD's week weights, 2026-11-15: 0, the loading model's)
	"features.phi_stock_floor",  # (the stockpile discount's floor, 2026-11-15: as the phi_ buffers, the loading model's)
	"features.empire_unit_own",  # (the upgrade rule, config.unit_own_form, 2026-11-15: off, the loading model's)
	"features.empire_last_town",  # (config.no_town_last_town: the loading model's, 0)
	"features.empty_as_visited",  # (config.empty_as_visited: a checkpoint from before keeps the loading model's, 1)
	"foresight.plan", "pair_fight", "move_fight", "pair_strength", "move_mix", "foresight.tiles", "foresight.outcome", "trade_option", "option_flags",
	"decision", "option_context", "option_weights", "encode_options.component", "encode_options.primary", "encode_options.resource",
	"encode_options.numbers", "build_identity", "artifact_q", "artifact_target", "encode_hero.carried", "multi_q", "multi_kind",
	"privileged",  # (2026-11-06: the privileged critic, its corrections 0 at the start)
	"army_slot", "army_stay_q",  # (schema 16: ARMY's target slot, its queries 0 at the start: its priors alone)
	"side_tile", "side_global",  # (2026-11-08: the map's block side, 0: docs/map_size_plan.md)
	"build_situational",  # (2026-11-12: BUILD's situational part on the economy's entry views, 0 at the start)
	# (schema 19, 2026-11-11: the bounded views and Nullkiller2's candidates, model_v2.CampaignModelV2.advice: every one's output 0 at the start)
	"time_reach", "view_pair", "view_mix", "view_move", "view_travel", "travel_view", "move_toward", "travel_toward", "plan_in", "nk_hero", "nk_town", "nk_global",
	"advantage.",  # (2026-11-11: the advantage head, model_v2.AdvantageHead, its weights 0 at the start)
	"aux_head.",  # (2026-11-24: the auxiliary head, model_v2.AuxHead, its weights 0 at the start)
	"fore_fight", "fore_move", "fore_answer", "fore_hero",  # (bundle 60: forecast-out, each forecast onto its own option's logit, 0 at the start)
	"nkp.",  # (2026-11-11: nk_predict's head, model_v2.NkPredictHead: a new model's weights, nothing reads it)
	"encode_global.no_town_days",  # (schema 20, B2: the global token's read of our days without a town, 0 at the start)
	"pair_today",  # (schema 21: at an exchange, the pair's exchanges today onto END's and MULTI's scores, 0 at the start)
	"pair_rate",  # (2026-11-15: the tile's value as gold a day and the hero's IRR, features.rate_views, into the MOVE pair; 0 at the start)
)
# Training-only parts rebuilt since, by prefix: a checkpoint's weights for them that the loading model lacks, or of
# another shape, are dropped, the part starting again as a new model has it (2026-11-07: the privileged critic's first
# design, privileged.pair and privileged.out, replaced by the user's)
REPLACED_HEADS = ("privileged.",)


def with_added(state_dict, own):
	"""state_dict (a checkpoint's) with the ADDED parameters it lacks at 0 and the ADDED_HEADS' it lacks as the loading
	model has them, and without the REPLACED_HEADS' it holds that the model has not as they are; own: the loading
	model's state_dict."""
	stale = [key for key, value in state_dict.items() if key.startswith(REPLACED_HEADS) and (key not in own or own[key].shape != value.shape)]
	if stale:
		state_dict = {key: value for key, value in state_dict.items() if key not in stale}
	missing = {key: torch.zeros_like(own[key]) for key in ADDED if key in own and key not in state_dict}
	missing.update({key: value.clone() for key, value in own.items() if key.startswith(ADDED_HEADS) and key not in state_dict})
	return {**state_dict, **missing} if missing else state_dict


class ArmySlots(NamedTuple):
	"""Schema 16's ARMY target slots [B, HD, A, HD, A] (from holder, slot, to holder, target slot): legal (army_slot_mask:
	a whole stack's), fit (a part of a stack's: an empty slot or its own creature's, never its own slot; legal for a part
	where a hero's last stack is not, AlphaMapAI's encodeArmyMoves), swap (another creature's: a whole stack swaps),
	default (between two armies, the slot VCMI's getSlotFor gives: its own creature's, else the first empty: where ARMY
	went before schema 16); swap_only [B, HD, A, HD]: an entry whose every legal slot is a swap."""

	legal: torch.Tensor
	fit: torch.Tensor
	swap: torch.Tensor
	default: torch.Tensor
	swap_only: torch.Tensor


def army_slots(x):
	"""The holders' slots read from the inputs: our heroes' armies, our towns' garrisons, the other army (ArmySlots)."""
	creature = torch.cat([x["h_army_creature"][:, :HO], x["t_garrison_creature"][:, :TO], x["x_creature"][:, None, :]], dim=1)  # [B, HD, A]
	legal = x["army_slot_mask"]
	source = creature[:, :, :, None, None]
	target = creature[:, None, None, :, :]
	empty = target < 0
	same = (target == source) & (source >= 0)
	eye_h, eye_a = torch.eye(HD, dtype=torch.bool, device=legal.device), torch.eye(A, dtype=torch.bool, device=legal.device)
	within = eye_h[:, None, :, None]  # [HD, 1, HD, 1]: a move within one army
	fit = (empty | same) & ~(within & eye_a[None, :, None, :])  # (its own slot: no move)
	swap = legal & ~empty & ~same
	# getSlotFor: the first slot of its own creature, else the first empty one (argmax of a 0/1 row: its first 1)
	same_any, empty_any = same.any(dim=-1), empty.any(dim=-1)
	first = torch.where(same_any, same.float().argmax(dim=-1), empty.float().argmax(dim=-1))
	default = (first[..., None] == torch.arange(A, device=legal.device)) & (same_any | empty_any)[..., None] & ~within & (legal | fit)
	return ArmySlots(legal, fit, swap, default, legal.any(dim=-1) & ~(legal & fit).any(dim=-1))


def stack_power(x, fight_value):
	"""Each holder's stacks' power [B, HD, A] (army_slots' holders: count x the creature's fight value, 0 where empty)."""
	creature = torch.cat([x["h_army_creature"][:, :HO], x["t_garrison_creature"][:, :TO], x["x_creature"][:, None, :]], dim=1)
	count = torch.cat([x["h_army_count"][:, :HO], x["t_garrison_count"][:, :TO], x["x_count"][:, None, :]], dim=1).float()
	return count * fight_value[vocab_index(creature, c.CREATURE_VOCAB)] * (creature >= 0).float()


def swap_terms(power):
	"""A whole-stack swap's terms in logs of power (stack_power [B, HD, A]), from the side of the hero in it: (gain
	[B, HD, A, HD]: a town's stack swapped into a hero against that hero's weakest stack, or a hero's stack into a town
	against that garrison's strongest, clamped to +-4, 0 between other holders; given [B, HD, A]: what each target slot
	gives up beyond the best choice, a hero's stack over its weakest, a town's under its strongest, 0 elsewhere; last
	[B, HD]: a hero of ours with a single stack, which leaves it only by a swap)."""
	logp = torch.log1p(power)
	present = power > 0
	weakest = logp.masked_fill(~present, 1e4).amin(dim=-1)
	weakest = torch.where(present.any(dim=-1), weakest, torch.zeros_like(weakest))  # [B, HD]
	strongest = logp.masked_fill(~present, 0.0).amax(dim=-1)
	holders = torch.arange(HD, device=power.device)
	hero, town = (holders < HO).float(), ((holders >= HO) & (holders < HO + TO)).float()
	into_hero = (logp[:, :, :, None] - weakest[:, None, None, :]) * (town[:, None, None] * hero[None, None, :])
	into_town = (strongest[:, None, None, :] - logp[:, :, :, None]) * (hero[:, None, None] * town[None, None, :])
	given = (logp - weakest[:, :, None]) * hero[None, :, None] + (strongest[:, :, None] - logp) * town[None, :, None]
	last = (present.sum(dim=-1) == 1).float() * hero[None, :]
	return (into_hero + into_town).clamp(-4.0, 4.0), given * present.float(), last


def army_slot_outputs(out, slots, moves, stays):
	"""ARMY's target slot outputs (schema 16): army_slot_logp [B, HD, A, HD, ARMY_SLOT_CHOICES] from the logits of the
	amount going to each slot (moves) and of all but one going there, the one staying (stays: ONE's second half),
	normalized over every slot open to some amount (train.chosen_logp and AlphaMapAI's draw renormalize over the
	amount's); the masks training renormalizes with."""
	out["army_slot_logp"] = masked_log_softmax(torch.cat([moves, stays], dim=-1), torch.cat([slots.legal | slots.fit, slots.fit], dim=-1))
	out["army_split_mask"], out["army_whole_mask"] = slots.fit, slots.legal


class CampaignModel(nn.Module):
	def __init__(self, dim=64, cell_dim=32, heads=4, layers=2):
		super().__init__()
		d, dc = dim, cell_dim
		self.dim, self.cell_dim = d, dc
		self.features = CustomFeatures()
		emb = small_embedding
		self.creature = emb(c.CREATURE_VOCAB + 1, d)
		self.hero_type = emb(c.HERO_TYPE_VOCAB + 1, d)
		self.hero_class = emb(c.HERO_CLASS_VOCAB + 1, d)
		self.artifact = emb(c.ARTIFACT_VOCAB + 1, d)
		self.faction = emb(c.FACTION_VOCAB + 1, d)
		self.owner = emb(c.OWNER_VOCAB + 1, d)
		self.kind = emb(c.N_KINDS + 1, d)
		self.object = emb(c.OBJECT_VOCAB + 1, d)
		self.subtype = emb(c.SUBTYPE_ROWS, d)
		self.sound = emb(c.SOUND_VOCAB + 1, d)
		self.option_kind = emb(len(c.OptionKind) + 1, d)
		self.global_in = nn.Linear(GLOBAL_FEATURES, d)
		self.phi_in = nn.Linear(PHI_FEATURES, d)
		self.hero_in = nn.Linear(HERO_FEATURES, d)
		self.stack_in = nn.Linear(d + 6, d)
		self.skills_in = nn.Linear(c.N_SECONDARY_SKILLS, d)
		self.spells_in = nn.Linear(c.N_SPELLS, d)
		self.town_in = nn.Linear(TOWN_FEATURES, d)
		self.built_in = nn.Linear(c.N_BUILDINGS, d)
		self.level_in = nn.Linear(d + 7, d)
		self.option_in = nn.Linear(OPTION_FEATURES, d)
		# Our previous decision today (g_last_*), from 0: its type and whether it changed anything, the hero and town it
		# was about (where a chain of actions stands, the model's to read: 2026-10-28)
		self.last_in = zero_output(nn.Linear(c.N_ACTION_TYPES + 1 + 3, d))
		self.last_hero_in, self.last_town_in = zero_output(nn.Linear(1, d)), zero_output(nn.Linear(1, d))
		# Nullkiller2's brain as features (features.py), from 0: gold pressure and its pause; a hero's role; a building's
		# rewards and cost; an upgrade's gain and cost; a level-up option's skill score
		self.nk2_global, self.nk2_hero, self.nk2_option = zero_output(nn.Linear(3, d)), zero_output(nn.Linear(1, d)), zero_output(nn.Linear(1, d))
		self.nk2_build, self.nk2_upgrade, self.nk2_trade = zero_output(nn.Linear(4, 1)), zero_output(nn.Linear(2, 1)), zero_output(nn.Linear(2, 1))
		self.other_token = nn.Parameter(torch.zeros(d))
		# Tiles
		self.cell_terrain = emb(c.TERRAIN_VOCAB + 1, dc)
		self.cell_road = emb(c.ROAD_VOCAB + 1, dc)
		self.cell_object = emb(c.OBJECT_VOCAB + 1, dc)
		self.cell_subtype = emb(c.SUBTYPE_ROWS, dc)
		self.cell_owner = emb(c.OWNER_VOCAB + 1, dc)
		self.cell_creature = emb(c.CREATURE_VOCAB + 1, dc)
		self.cell_in = nn.Linear(CELL_FEATURES, dc)
		self.conv1 = nn.Conv2d(dc, dc, 3, padding=1)
		self.conv2 = nn.Conv2d(dc, dc, 3, padding=1)
		self.cell_pool = nn.Linear(2 * dc, d)
		# The whole map
		self.map = MapEncoder(d)
		self.map_reader = MapReader(d, d, heads)
		self.map_pool = nn.Linear(2 * d, d)
		self.pair_bias = PairBias(heads)
		self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
		self.norm = nn.LayerNorm(d)
		# Heads
		self.type_head = zero_output(nn.Linear(d, c.N_ACTION_TYPES))
		with torch.no_grad():  # its bias starts at the priors (priors/action_types.csv), learned from there
			self.type_head.bias.copy_(priors.action_types())
		self.type_summary = zero_output(nn.Linear(TYPE_SUMMARY, c.N_ACTION_TYPES))  # what MOVE and TRAVEL offer, learned from 0
		self.film = nn.Linear(d, 2 * dc)
		self.move_out = nn.Linear(dc, 1)
		self.move_score = ActionScore(MOVE_FEATURES, d)
		self.travel = TravelScore(d, self.map.area_dim)
		self.cast_cell_out = nn.Linear(dc, 1)
		self.building = emb(c.N_BUILDINGS, d)
		self.build_q = nn.Linear(d, d)
		self.build_bias = nn.Parameter(torch.zeros(c.N_BUILDINGS))
		self.recruit_head = nn.Sequential(nn.Linear(2 * d + 9, d), nn.GELU(), nn.Linear(d, c.N_RECRUIT_AMOUNTS * c.N_RECRUIT_TARGETS))
		self.hire_head = nn.Sequential(nn.Linear(2 * d + 2, d), nn.GELU(), nn.Linear(d, 1))
		self.hire_worth = zero_output(nn.Linear(HIRE_FEATURES, 1))  # what a hire brings, learned from 0 (schema 7)
		self.army_src = nn.Linear(2 * d, d)
		self.army_dst = nn.Linear(d, d)
		self.army_out = nn.Sequential(nn.GELU(), nn.Linear(d, c.N_ARMY_AMOUNTS))
		self.upgrade_out = nn.Sequential(nn.GELU(), nn.Linear(d, 1))
		self.trade_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, c.N_RESOURCES * c.N_RESOURCES * c.N_TRADE_AMOUNTS))
		self.spell = emb(c.N_ADVENTURE_SPELLS, d)
		self.cast_q = nn.Linear(d, d)
		self.buy_item = emb(c.N_BUY_ITEMS, d)
		self.buy_q = nn.Linear(d, d)
		self.dismiss_out = nn.Linear(d, 1)
		self.option_q = nn.Linear(2 * d, d)
		self.value_hidden = nn.Sequential(nn.Linear(2 * d + PHI_FEATURES, d), nn.GELU())
		self.value_heads = zero_output(nn.Linear(d, c.N_VALUE_OFFSETS))  # V2, V5, V7: a readout each, none chained
		self.growth_heads = zero_output(nn.Linear(d, c.N_VALUE_OFFSETS))  # our own growth to the same days (helpers)
		self.end_head = zero_output(nn.Linear(d, 1))  # V_end: the share at the game's end (labels.end_labels)

	def load_state_dict(self, state_dict, strict=True, assign=False):
		"""A checkpoint from before schema 7 (2026-10-29, no hire_worth) is migrated: the hire table's new part starts
		at 0 (its prior: what a hire does to Φ), and the type head's learned part goes back to its priors. It was learned
		in games whose towns had neither a tavern nor a dwelling (vcmi 47c9d57eb: random maps lost their towns' default
		buildings), where building had to come first, and had drifted to BUILD +4.3 and HIRE -2.3 logits over 290 updates:
		left so, it would hold every hire back however much the hire brought. A parameter added since (ADDED) starts at 0."""
		own = self.state_dict()
		state_dict = with_added(state_dict, own)
		missing = [key for key in own if key.startswith("hire_worth.") and key not in state_dict]
		if missing:
			state_dict = dict(state_dict)
			for key in missing:
				state_dict[key] = own[key]
			state_dict["type_head.weight"] = torch.zeros_like(own["type_head.weight"])
			state_dict["type_head.bias"] = priors.action_types().to(own["type_head.bias"])
		return super().load_state_dict(state_dict, strict=strict, assign=assign)

	def prior_corrections(self):
		"""The parameters that correct a fixed prior: the optimizer's weight decay pulls them back to 0 (to the prior)."""
		return self.features.corrections()

	# ---- the whole model ----

	def forward(self, x):
		b = x["g_day"].shape[0]
		windows, n = self.windows(x)  # our heroes' windows to compute
		f = self.features(x, windows)  # make_custom_features: every hand-made feature
		hero_tokens, hero_stacks = self.hero_tokens(x, f)
		town_tokens, town_stacks, town_levels = self.town_tokens(x, f)
		cells = None
		if n > 0:  # each hero's window: convolutions over its tiles, summarised into its token
			cells = self.window_cells(x, f, windows)
			own = (ft.window_heroes(x, windows)[0] == windows).unsqueeze(-1)  # (a hero's own window: a further one, schema 17, is no summary of where it stands)
			hero_tokens = torch.cat([hero_tokens[:, :HO] + dense(self.window_summary(x, cells, windows) * own, windows, n, b), hero_tokens[:, HO:]], dim=1)
		blocks, block_valid, areas = self.map(x, f)  # the whole map: each hero reads it, the global token gets its summary
		read = self.map_reader(hero_tokens[:, :HO], x["h_pos"][:, :HO], blocks, block_valid, ft.centres(x, COARSE)) * x["h_present"][:, :HO].unsqueeze(-1)
		hero_tokens = torch.cat([hero_tokens[:, :HO] + read, hero_tokens[:, HO:]], dim=1)
		tokens, valid, other_stacks = self.all_tokens(x, f, hero_tokens, town_tokens, blocks, block_valid)
		bias = self.pair_bias(*self.token_places(x))
		for block in self.blocks:
			tokens = block(tokens, valid, bias)
		tokens = self.norm(tokens)
		return self.outputs(x, f, tokens, cells, areas, windows, n, hero_stacks, town_stacks, town_levels, other_stacks)

	# ---- tokens ----

	def stacks(self, creatures, counts):
		"""Stack embeddings [..., A, d] from creatures and their counts as seen (features.army's)."""
		present = creatures >= 0
		index = vocab_index(creatures, c.CREATURE_VOCAB)
		power = counts * self.features.fight_value[index]
		return self.stack_in(torch.cat([self.creature(index), scales(counts, (5, 20, 80)), scales(power, (1e3, 1e4, 1e5))], dim=-1)) * present.unsqueeze(-1)

	def global_token(self, x, f):
		day = x["g_day"].clamp(min=1)
		price = self.features.resource_price
		size = x["g_map"].clamp(min=1).float()
		explored = x["g_explored"].clamp(min=0).float()
		numbers = torch.cat(
			[
				ft.one_hot(torch.remainder(day - 1, 7), 7),
				ft.one_hot(torch.remainder(torch.div(day - 1, 7, rounding_mode="floor"), 4), 4),
				scales(day, (7, 28, 112)),
				scales(x["g_resources"].clamp(min=0) * price / 1000, (1, 5, 20)).flatten(-2),  # each resource's worth, in thousands
				scales(x["g_income"].clamp(min=0) * price / 1000, (0.5, 2, 8)).flatten(-2),
				size / 144,
				x["g_players"].float().unsqueeze(-1) / c.MAX_PLAYERS,
				scales(x["g_decisions_today"], (4, 16, 64)),
				(explored / (size[:, 0] * size[:, 1] * size[:, 2])).unsqueeze(-1),
				scales(explored, (500, 2000, 8000)),
				scales(x["g_markets"], (1, 3)),
				scales(x["g_tavern_level"], (2, 8)).flatten(-2),
				scales(ft.typical_counts(x["d_count"], x["d_detailed"], self.features) * (x["d_creature"] >= 0), (5, 20, 80)),
				scales(x["d_number"], (500, 2000, 8000)),
				(x["d_hero"] >= 0).float().unsqueeze(-1),
			],
			dim=-1,
		)
		tavern = self.hero_type(vocab_index(x["g_tavern"], c.HERO_TYPE_VOCAB)) * (x["g_tavern"] >= 0).unsqueeze(-1)
		d_creature = self.creature(vocab_index(x["d_creature"], c.CREATURE_VOCAB)) * (x["d_creature"] >= 0).unsqueeze(-1)
		return (
			self.global_in(numbers) + self.phi_in(f.phi) + self.kind(vocab_index(x["g_kind"], c.N_KINDS)) + self.sound(vocab_index(x["d_sound"], c.SOUND_VOCAB))
			+ self.object(vocab_index(x["d_object"], c.OBJECT_VOCAB)) + self.subtype(ft.bucket(x["d_object"], x["d_object"], x["d_subtype"]))
			+ d_creature + tavern.sum(dim=1)
			+ self.last_in(torch.cat([ft.one_hot(x["g_last_type"].clamp(-1, c.N_ACTION_TYPES - 1) + 1, c.N_ACTION_TYPES + 1), ft.one_hot(x["g_last_changed"].clamp(-1, 1) + 1, 3)], dim=-1))
			+ self.nk2_global(torch.stack([f.gold_pressure / (1 + f.gold_pressure), f.recruit_pause, f.hire_want], dim=-1))
		)

	def hero_tokens(self, x, f):
		"""Hero tokens [B, H, d] and their stacks [B, H, A, d]."""
		stacks = self.stacks(x["h_army_creature"], f.hero_counts)
		size = x["g_map"].float().clamp(min=1)
		primary = x["h_primary"].clamp(min=0).float()
		level = ft.fractional_level(x["h_exp"].clamp(min=0).float(), self.features.level_experience)
		mana, mana_max, spell_cost = x["h_mana"].clamp(min=0).float(), x["h_mana_max"].clamp(min=0).float(), x["h_spell_cost"].clamp(min=0).float()
		move, move_max = x["h_move"].clamp(min=0).float(), x["h_move_max"].clamp(min=0).float()
		numbers = torch.cat(
			[
				scales(level, (2, 8, 32)),
				(level - level.floor()).unsqueeze(-1),  # the way to the next level
				scales(primary, (2, 8, 32)).flatten(-2),
				torch.log1p(0.05 * primary[..., :2]),  # attack and defense: the fighting-strength factors
				(mana / mana_max.clamp(min=1)).unsqueeze(-1),
				scales(mana, (5, 25, 125)),
				(spell_cost > 0).float().unsqueeze(-1),
				(mana / (3 * spell_cost).clamp(min=1)).clamp(max=1).unsqueeze(-1) * (spell_cost > 0).unsqueeze(-1),  # of a 3-round battle's casts
				(move / move_max.clamp(min=1)).clamp(max=1).unsqueeze(-1),  # the share of the day's walk left
				x["h_pos"].float() / size[:, None, :],
				move_max.unsqueeze(-1) / 1500,
				x["h_boat"].float().unsqueeze(-1),
				x["h_garrisoned"].float().unsqueeze(-1),
				x["h_detailed"].float().unsqueeze(-1),
				(x["h_town"] >= 0).float().unsqueeze(-1),
				(x["h_owner"] == c.OWNER_SELF).float().unsqueeze(-1),
				x["h_present"].float().unsqueeze(-1),
				f.hero_strength.unsqueeze(-1) / 10,
				scales(f.hero_power, (1e3, 1e4, 1e5)),
			],
			dim=-1,
		)
		artifacts = torch.cat([x["h_artifacts"], x["h_backpack"]], dim=-1)
		token = (
			self.hero_type(vocab_index(x["h_type"], c.HERO_TYPE_VOCAB)) + self.hero_class(vocab_index(x["h_class"], c.HERO_CLASS_VOCAB))
			+ self.owner(vocab_index(x["h_owner"], c.OWNER_VOCAB)) + self.hero_in(numbers) + stacks.sum(dim=-2)
			+ (self.artifact(vocab_index(artifacts, c.ARTIFACT_VOCAB)) * (artifacts >= 0).unsqueeze(-1)).sum(dim=-2)
			+ self.skills_in(x["h_skills"].float() / 3) + self.spells_in(x["h_spells"].float())
			+ self.last_hero_in(F.pad(f.last_hero, (0, c.N_HEROES - HO)).unsqueeze(-1))
			+ self.nk2_hero(F.pad(f.army_main.float(), (0, c.N_HEROES - HO)).unsqueeze(-1))  # (the strongest army's hero: an input)
		)
		return token, stacks

	def town_tokens(self, x, f):
		"""Town tokens [B, T, d], garrison stacks [B, T, A, d] and level tokens [B, T, N_LEVELS, d]."""
		stacks = self.stacks(x["t_garrison_creature"], f.town_counts)
		size = x["g_map"].float().clamp(min=1)
		available = x["t_available"].clamp(min=0).float()
		level = torch.arange(c.N_LEVELS, device=available.device).float().expand_as(available) / c.N_LEVELS
		creature = x["t_available_creature"]
		levels = self.level_in(
			torch.cat([self.creature(vocab_index(creature, c.CREATURE_VOCAB)), scales(available, (5, 20, 80)), scales(x["t_growth"], (5, 20, 80)), level.unsqueeze(-1)], dim=-1)
		) * (creature >= 0).unsqueeze(-1)
		danger = torch.cat([f.town_danger, torch.zeros_like(f.town_danger)], dim=1)  # (none for the others' towns)
		numbers = torch.cat(
			[
				x["t_pos"].float() / size[:, None, :],
				ft.one_hot(x["t_fort"].clamp(0, 3), 4),
				(x["t_built_today"] > 0).float().unsqueeze(-1),
				scales(f.town_power, (1e3, 1e4, 1e5)),
				(x["t_visiting"] >= 0).float().unsqueeze(-1),
				(x["t_garrison_hero"] >= 0).float().unsqueeze(-1),
				danger.unsqueeze(-1),
			],
			dim=-1,
		)
		token = (
			self.faction(vocab_index(x["t_faction"], c.FACTION_VOCAB)) + self.owner(vocab_index(x["t_owner"], c.OWNER_VOCAB)) + self.town_in(numbers)
			+ self.built_in(x["t_built"].float()) + stacks.sum(dim=-2) + levels.sum(dim=-2)
			+ self.last_town_in(F.pad(f.last_town, (0, c.N_TOWNS - TO)).unsqueeze(-1))
		)
		return token, stacks, levels

	def options(self, x, f):
		size = x["g_map"].float().clamp(min=1)
		numbers = torch.cat([scales(x["o_amount"], (500, 2000, 8000)), x["o_pos"].float() / size[:, None, :], (x["o_type"] >= 0).float().unsqueeze(-1)], dim=-1)
		return (
			self.option_kind(vocab_index(x["o_kind"], len(c.OptionKind))) + self.subtype(ft.bucket(x["o_kind"], x["o_type"], x["o_subtype"])) + self.option_in(numbers)
			+ self.nk2_option(f.skill_scores_input.unsqueeze(-1) / 4)
		)

	def all_tokens(self, x, f, hero_tokens, town_tokens, blocks, block_valid):
		"""The transformer's tokens [B, N, d] (global, heroes, towns, the other army, options), which are there, and the
		other army's stacks."""
		valid = block_valid.unsqueeze(-1)
		map_mean = (blocks * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1)
		map_max = blocks.masked_fill(~valid, -1e4).amax(dim=1) * valid.any(dim=1)
		global_token = self.global_token(x, f) + self.map_pool(torch.cat([map_mean, map_max], dim=-1))
		other_counts, _, _, _ = ft.army(x["x_creature"], x["x_count"], torch.ones_like(x["x_creature"][:, 0], dtype=torch.bool), self.features)
		other_stacks = self.stacks(x["x_creature"], other_counts)
		other_present = (x["x_creature"] >= 0).any(dim=-1)
		other_token = (self.other_token + other_stacks.sum(dim=-2)).unsqueeze(1)
		tokens = torch.cat([global_token.unsqueeze(1), hero_tokens, town_tokens, other_token, self.options(x, f)], dim=1)
		valid = torch.cat([torch.ones_like(other_present).unsqueeze(1), x["h_present"], x["t_present"], other_present.unsqueeze(1), x["option_mask"]], dim=1)
		return tokens, valid, other_stacks

	def token_places(self, x):
		"""Each token's tile [B, N, 3] and whether it has one (heroes, towns, an option's object; not the rest)."""
		none = torch.zeros_like(x["h_pos"][:, :1])
		positions = torch.cat([none, x["h_pos"], x["t_pos"], none, x["o_pos"]], dim=1).float()
		nowhere = torch.zeros_like(x["h_present"][:, :1])
		placed = torch.cat([nowhere, x["h_present"], x["t_present"], nowhere, x["option_mask"] & (x["o_kind"] == c.OptionKind.OBJECT)], dim=1)
		return positions, placed

	# ---- windows ----

	def windows(self, x):
		"""Flat indices (decision x OWN_HEROES + window slot) of the windows to compute, our heroes' that are there (a
		player has 1-3 of its 8 slots; the windows are most of the model's compute) and their further ones (schema 17,
		features.windows_present), and how many are real: on Apple's GPU padded with copies of the first to a power of
		two (it compiles and keeps a graph, ~100 MB, for every new shape); the copies are left out of the results."""
		windows = torch.nonzero(ft.windows_present(x).reshape(-1)).squeeze(-1)
		n = windows.shape[0]
		if n > 0 and windows.device.type == "mps" and not torch.onnx.is_in_onnx_export():
			windows = torch.cat([windows, windows[:1].expand((1 << (n - 1).bit_length()) - n)])
		return windows, n

	def window_cells(self, x, f, windows):
		"""The window tiles after the convolutions [K, dc, W, W]: embeddings of what is there + its numbers (CELL_FEATURES)."""
		def pick(name):
			return x[name].reshape((-1,) + tuple(x[name].shape[2:])).index_select(0, windows)

		obj = pick("w_object")
		cell = (
			self.cell_terrain(vocab_index(pick("w_terrain"), c.TERRAIN_VOCAB)) + self.cell_road(vocab_index(pick("w_road"), c.ROAD_VOCAB))
			+ self.cell_object(vocab_index(obj, c.OBJECT_VOCAB)) + self.cell_subtype(ft.bucket(obj, obj, pick("w_subtype")))
			+ self.cell_owner(vocab_index(pick("w_owner"), c.OWNER_VOCAB)) + self.cell_creature(vocab_index(pick("w_creature"), c.CREATURE_VOCAB))
			+ self.cell_in(f.cell_features)
		)  # [K, W, W, dc]
		grid = cell.permute(0, 3, 1, 2)
		return grid + self.conv2(F.gelu(self.conv1(F.gelu(grid))))

	def window_summary(self, x, cells, windows):
		"""Each window's mean and max over its tiles on the map, as a token addition [K, d]."""
		on_map = (torch.remainder(x["w_flags"].reshape(-1, W, W).index_select(0, windows), 2) == 1).unsqueeze(1)  # TILE_ON_MAP
		mean = (cells * on_map).sum(dim=(-1, -2)) / on_map.sum(dim=(-1, -2)).clamp(min=1)
		top = cells.masked_fill(~on_map, -1e4).amax(dim=(-1, -2)) * on_map.any(dim=-1).any(dim=-1)
		return self.cell_pool(torch.cat([mean, top], dim=-1))

	# ---- the heads ----

	def outputs(self, x, f, tokens, cells, areas, windows, n, hero_stacks, town_stacks, town_levels, other_stacks):
		g = tokens[:, 0]
		heroes = tokens[:, 1 : 1 + c.N_HEROES]
		towns = tokens[:, 1 + c.N_HEROES : 1 + c.N_HEROES + c.N_TOWNS]
		other = tokens[:, 1 + c.N_HEROES + c.N_TOWNS]
		options = tokens[:, 2 + c.N_HEROES + c.N_TOWNS :]
		own_heroes, own_towns = heroes[:, :HO], towns[:, :TO]
		out = {}
		offers = self.move_and_travel(x, f, out, own_heroes, cells, areas, windows, n)
		hire_prior = self.town_actions(x, f, out, own_towns, town_levels)
		# HIRE's type gets its best legal hire's gain, signed: a hire that loses (a hero with a lone creature) holds HIRE
		# back as much as a good one pushes it (an offer, clipped at 0, let a learned taste for hiring take bad hires:
		# 10 hires, 25,000 gold, in a lost game against Nullkiller2, 2026-10-30)
		legal = x["hire_mask"].reshape(hire_prior.shape[0], -1)
		best = hire_prior.reshape(legal.shape).masked_fill(~legal, -1e4).amax(dim=1)
		offers["hire"] = torch.where(legal.any(dim=1), best, torch.zeros_like(best))
		offers["army"], offers["upgrade"] = self.army_actions(x, f, out, own_heroes, own_towns, other, hero_stacks, town_stacks, other_stacks)
		offers["buy"], offers["trade"] = self.hero_actions(x, f, out, g, own_heroes)
		self.question(x, f, out, g, heroes, options)
		self.action_types(x, f, out, g, offers)
		self.value(x, f, out, g, own_heroes, own_towns)
		out["memory"] = torch.zeros_like(x["mem"], dtype=torch.float32)  # (v1 has no memory: the contract's output, kept at 0)
		out["resource_worth"] = f.resource_worth
		out["artifact_logp"] = flat_log_softmax(f.artifact_prior, x["artifact_mask"])  # (v1: the prior only, schema 13's ARTIFACT)
		out["multi_logp"] = flat_log_softmax(f.multi_prior, x["multi_mask"])  # (v1: the prior only, schema 14's MULTI)
		slots = army_slots(x)  # (v1: schema 16's target slot from its priors only)
		_, _, default, swap, stay = self.features.army_slot_priors()
		_, slot_weight, _ = self.features.swap_priors()
		_, given, _ = swap_terms(stack_power(x, self.features.fight_value))
		moves = default * slots.default.float() + (swap + slot_weight * given[:, None, None, :, :]) * slots.swap.float()
		army_slot_outputs(out, slots, moves, moves + stay)
		return out

	def move_and_travel(self, x, f, out, own_heroes, cells, areas, windows, n):
		"""MOVE: each hero's token modulates its window; a tile's logit adds its prior (its value in gold as a logit)
		and its features' learned score. TRAVEL: each area's prior (its value discounted by the days to it) and its
		learned score. Returns what each offers [B] (features.offer), for the type head."""
		b = x["g_day"].shape[0]
		move = cast_cell = prior = own_heroes.new_zeros(b, HO, W, W)
		if n > 0:
			hero = own_heroes.reshape(b * HO, -1).index_select(0, ft.window_heroes(x, windows)[0])  # [K, d] (each window's hero)
			gamma, beta = self.film(hero).chunk(2, dim=-1)  # [K, dc]
			tile = F.gelu(cells * (1 + gamma[..., None, None]) + beta[..., None, None]).permute(0, 2, 3, 1)  # [K, W, W, dc]
			legal = x["move_mask"].reshape(-1, W, W).index_select(0, windows)
			score = self.move_out(tile).squeeze(-1) + f.tile_prior + self.move_score(f.move_features, legal, hero)
			move, cast_cell, prior = (dense(v, windows, n, b) for v in (score, self.cast_cell_out(tile).squeeze(-1), f.tile_prior))
		out["move_logp"] = flat_log_softmax(move, x["move_mask"])
		out["cast_cell_logp"] = masked_log_softmax(cast_cell.reshape(b, HO, W * W), x["cast_cell_mask"].reshape(b, HO, W * W)).reshape(b, HO, W, W)
		travel_prior = f.travel_logits.reshape(b, HO, L, TG, TG)
		travel = self.travel(own_heroes, x["h_pos"][:, :HO], areas, f.area_centres).reshape(b, HO, L, TG, TG) + travel_prior
		out["travel_logp"] = flat_log_softmax(travel, x["travel_mask"])
		both = torch.cat([prior.reshape(b, -1), travel_prior.reshape(b, -1)], dim=1), torch.cat([x["move_mask"].reshape(b, -1), x["travel_mask"].reshape(b, -1)], dim=1)
		return {"move": ft.signed_offer(prior, x["move_mask"]), "travel": ft.signed_offer(travel_prior, x["travel_mask"]), "any": ft.offer(*both)}

	def town_actions(self, x, f, out, own_towns, town_levels):
		b, d = own_towns.shape[0], self.dim
		build = self.build_q(own_towns) @ self.building.weight.t() / math.sqrt(d) + self.build_bias + self.nk2_build(f.build_rewards).squeeze(-1)
		out["build_logp"] = flat_log_softmax(build, x["build_mask"])
		available = x["t_available"][:, :TO].clamp(min=0).float()
		gold = x["g_resources"][:, 6].clamp(min=0).float()
		recruit_in = torch.cat(
			[
				own_towns.unsqueeze(2).expand(b, TO, c.N_LEVELS, d),
				town_levels[:, :TO],
				scales(available, (5, 20, 80)),
				scales(gold, (1000, 5000, 20000)).reshape(b, 1, 1, 3).expand(b, TO, c.N_LEVELS, 3),
				scales(self.features.creature_cost[vocab_index(x["t_available_creature"][:, :TO], c.CREATURE_VOCAB)] * available, (1000, 5000, 20000)),
			],
			dim=-1,
		)
		recruit = self.recruit_head(recruit_in).reshape(b, TO, c.N_LEVELS, c.N_RECRUIT_AMOUNTS, c.N_RECRUIT_TARGETS)
		out["recruit_logp"] = flat_log_softmax(recruit + self.features.recruit_prior(f.town_danger), x["recruit_mask"])
		tavern = self.hero_type(vocab_index(x["g_tavern"], c.HERO_TYPE_VOCAB))  # [B, 2, d]
		hire_in = torch.cat(
			[
				own_towns.unsqueeze(2).expand(b, TO, c.N_TAVERN, d),
				tavern.unsqueeze(1).expand(b, TO, c.N_TAVERN, d),
				scales(x["g_tavern_level"], (2, 8)).reshape(b, 1, c.N_TAVERN, 2).expand(b, TO, c.N_TAVERN, 2),
			],
			dim=-1,
		)
		# What a hire does to Φ as its prior (features.hire_gain: + for a hero with the army the week's heroes bring, - for
		# one with a lone creature), the same at every town; and the learned part of what it brings, from 0
		gain = f.hire_gain.unsqueeze(1).expand(b, TO, c.N_TAVERN)
		worth = torch.cat([scales(f.tavern_worth.clamp(min=0), (1000, 3000, 10000)), torch.tanh(f.hire_gain / 2000).unsqueeze(-1)], dim=-1)
		hire_prior = ft.value_logit(gain)
		if f.get("hire_main") is not None:  # (M)
			hire_prior = hire_prior + f.hire_main.unsqueeze(1)
		out["hire_logp"] = flat_log_softmax(self.hire_head(hire_in).squeeze(-1) + hire_prior + self.hire_worth(worth).squeeze(-1).unsqueeze(1), x["hire_mask"])
		return hire_prior

	def army_actions(self, x, f, out, own_heroes, own_towns, other, hero_stacks, town_stacks, other_stacks):
		b, d = own_heroes.shape[0], self.dim
		holders = torch.cat([own_heroes, own_towns, other.unsqueeze(1)], dim=1)  # [B, HD, d]
		holder_stacks = torch.cat([hero_stacks[:, :HO], town_stacks[:, :TO], other_stacks.unsqueeze(1)], dim=1)  # [B, HD, A, d]
		src = self.army_src(torch.cat([holders.unsqueeze(2).expand(b, HD, A, d), holder_stacks], dim=-1))  # [B, HD, A, d]
		dst = self.army_dst(holders)
		prior = self.features.army_prior(f.main_score if self.features.main_on else f.hero_strength[:, :HO])  # (CustomFeatures.army_prior: Nullkiller2's habits; M: toward the higher own score)
		out["army_logp"] = flat_log_softmax(self.army_out(src[:, :, :, None, :] + dst[:, None, None, :, :]) + prior, x["army_mask"])
		_, upgrade_weight, _, _ = self.features.nk2_weights()
		upgrade_prior = upgrade_weight * (f.upgrade_gains[..., 0] > 0).float()  # Nullkiller2 upgrades every stack it can
		out["upgrade_logp"] = flat_log_softmax(self.upgrade_out(src).squeeze(-1) + self.nk2_upgrade(f.upgrade_gains).squeeze(-1) + upgrade_prior, x["upgrade_mask"])
		# What ARMY offers, for its type: its best legal entry's prior (a whole stack from a town's garrison into a hero
		# there, or toward a stronger hero; below 0 if every legal move leaves troops behind)
		legal = x["army_mask"].reshape(b, -1)
		best = prior.expand(b, HD, A, HD, c.N_ARMY_AMOUNTS).reshape(b, -1).masked_fill(~legal, -1e4).amax(dim=1)
		upgrade_legal = x["upgrade_mask"].reshape(b, -1)
		upgrade_best = upgrade_prior.reshape(b, -1).masked_fill(~upgrade_legal, -1e4).amax(dim=1)
		return torch.where(legal.any(dim=1), best, torch.zeros_like(best)), torch.where(upgrade_legal.any(dim=1), upgrade_best, torch.zeros_like(upgrade_best))

	def hero_actions(self, x, f, out, g, own_heroes):
		"""TRADE, CAST, BUY, DISMISS; returns what BUY and TRADE offer [B] (their best legal entry's prior: a wanted
		spellbook; a trade that buys what a building short of resources lacks with what it does not need)."""
		b, d = own_heroes.shape[0], self.dim
		R = c.N_RESOURCES
		needs = torch.stack([f.trade_needs[:, None, :, 0].expand(b, R, R), f.trade_needs[:, :, None, 1].expand(b, R, R)], dim=-1)  # [B, sold, bought, 2]
		_, _, _, _, trade_weight = self.features.pull_weights()
		trade_prior = (trade_weight * ((needs[..., 0] > 0) & (needs[..., 1] > 0)).float()).unsqueeze(-1)  # [B, R, R, 1]
		trade = self.trade_head(g).reshape(b, R, R, c.N_TRADE_AMOUNTS) + self.nk2_trade(needs) + trade_prior
		out["trade_logp"] = flat_log_softmax(trade, x["trade_mask"])
		legal = x["trade_mask"].reshape(b, -1)
		best = trade_prior.expand(b, R, R, c.N_TRADE_AMOUNTS).reshape(b, -1).masked_fill(~legal, -1e4).amax(dim=1)
		trade_offer = torch.where(legal.any(dim=1), best, torch.zeros_like(best))
		out["cast_logp"] = flat_log_softmax(self.cast_q(own_heroes) @ self.spell.weight.t() / math.sqrt(d), x["cast_mask"])
		_, _, book_weight, _ = self.features.nk2_weights()
		book = (torch.arange(c.N_BUY_ITEMS, device=g.device) == c.BUY_ARTIFACTS.index(ft.SPELLBOOK)).float()
		buy_prior = (self.features.book_prior(f.main).unsqueeze(-1) if self.features.main_on else book_weight * f.spellbook_wanted.float().unsqueeze(-1)) * book  # [B, HO, N_BUY_ITEMS] (M: +10 the main, -1 another)
		out["buy_logp"] = flat_log_softmax(self.buy_q(own_heroes) @ self.buy_item.weight.t() / math.sqrt(d) + buy_prior, x["buy_mask"])
		out["dismiss_logp"] = flat_log_softmax(self.dismiss_out(own_heroes).squeeze(-1), x["dismiss_mask"])
		legal = x["buy_mask"].reshape(b, -1)
		best = buy_prior.reshape(b, -1).masked_fill(~legal, -1e4).amax(dim=1)
		return torch.where(legal.any(dim=1), best, torch.zeros_like(best)), trade_offer

	def question(self, x, f, out, g, heroes, options):
		"""The question's options, read with the hero it is about; a level-up's skills with Nullkiller2's scores as a prior."""
		b, d = g.shape[0], self.dim
		about = torch.gather(heroes, 1, x["d_hero"].clamp(min=0).reshape(b, 1, 1).expand(b, 1, d)).squeeze(1) * (x["d_hero"] >= 0).float().unsqueeze(-1)
		query = self.option_q(torch.cat([g, about], dim=-1))
		skill_weight, _, _, _ = self.features.nk2_weights()
		out["option_logp"] = masked_log_softmax((options * query.unsqueeze(1)).sum(dim=-1) / math.sqrt(d) + skill_weight * f.skill_scores, x["option_mask"])

	def action_types(self, x, f, out, g, offers):
		"""The action type: legal when its table has a legal entry (END in our turn and in an exchange). Its logits: the
		learned head (from the priors of priors/action_types.csv), a learned summary of what MOVE and TRAVEL offer (from
		0), and two couplings with the tables' priors (CustomFeatures.couplings, 1.5 and 2 at the start): what MOVE and TRAVEL
		offer holds END back (ending a turn with value left on the table is a loss), and what MOVE offers holds TRAVEL
		back (taking what is in reach first, then travelling, is never worse); and ARMY gets its table's best prior (an
		exchange whose only moves leave troops in a mine closes). None changes the odds among the other types, and no
		type is ever ruled out."""
		b = g.shape[0]
		kind = x["g_kind"]
		legal = [(kind == c.DecisionKind.TURN) | (kind == c.DecisionKind.EXCHANGE)]
		for action in list(c.ActionType)[1:]:
			legal.append(x[HEADS[action][1]].reshape(b, -1).any(dim=-1))
		summary = torch.stack([torch.tanh(offers["move"] / 4), torch.tanh(offers["travel"] / 4), (offers["move"] > 0).float(), (offers["travel"] > 0).float()], dim=-1)
		end_coupling, travel_coupling = self.features.couplings()
		types = torch.arange(c.N_ACTION_TYPES, device=g.device)
		couple = -(end_coupling * offers["any"]).unsqueeze(-1) * (types == c.ActionType.END) - (travel_coupling * offers["move"]).unsqueeze(-1) * (types == c.ActionType.TRAVEL)
		couple = couple + offers["army"].unsqueeze(-1) * (types == c.ActionType.ARMY)  # (an exchange that can only leave troops behind closes)
		# Nullkiller2's habits: an upgrade it can make, a spellbook it wants; no army while saving for a City Hall
		_, _, _, pause_weight = self.features.nk2_weights()
		couple = couple + offers["upgrade"].unsqueeze(-1) * (types == c.ActionType.UPGRADE) + offers["buy"].unsqueeze(-1) * (types == c.ActionType.BUY)
		couple = couple - (pause_weight * f.recruit_pause).unsqueeze(-1) * (types == c.ActionType.RECRUIT)
		_, _, _, hire_weight, _ = self.features.pull_weights()  # (weak pulls: hiring as Nullkiller2 would; a trade toward a building)
		couple = couple + (hire_weight * f.hire_want + offers["hire"]).unsqueeze(-1) * (types == c.ActionType.HIRE) + offers["trade"].unsqueeze(-1) * (types == c.ActionType.TRADE)
		out["type_logp"] = masked_log_softmax(self.type_head(g) + self.type_summary(summary) + couple, torch.stack(legal, dim=-1))

	def value(self, x, f, out, g, own_heroes, own_towns):
		"""The value heads, from the global token, our heroes' and towns' mean, and Φ straight in (see a pickup the
		moment it happens): V2, V5, V7, our share of all empires' value at the end of days d + 2, 5, 7, and the growth
		heads, our own value's log growth to the same days (labels.py: GROWTH_CAP), for training only, and V_end, our share
		at the game's end (training only: the update reads it, the AI never does). Each head its own
		readout, none chained (2026-10-28: a chained V7 starts as V2's answer to a shorter question, and so does V5
		two days on, which grades it; labels.ladder_targets passes what the short heads know up without that). The
		shares start at 1 / the players still in the game (the readout at 0, its prior logit(1 / players)), the growth
		at none."""
		mine = torch.cat([x["h_present"][:, :HO], x["t_present"][:, :TO]], dim=1).float().unsqueeze(-1)
		own = torch.cat([own_heroes, own_towns], dim=1)
		own_mean = (own * mine).sum(dim=1) / mine.sum(dim=1).clamp(min=1)
		hidden = self.value_hidden(torch.cat([g, own_mean, f.phi], dim=-1))
		players = x["g_players"].clamp(min=2).float()
		share_prior = -torch.log(players - 1)  # a share of 1 / players
		value_logit = self.value_heads(hidden) + share_prior.unsqueeze(-1)
		out["value_logit"] = value_logit
		out["value"] = torch.sigmoid(value_logit)
		out["growth_logit"] = self.growth_heads(hidden)
		out["end_logit"] = self.end_head(hidden).squeeze(-1) + share_prior
		out["phi"] = f.phi_total


def build_model(model_kwargs=None):
	"""The campaign model of a checkpoint's model_kwargs: v1 (CampaignModel here), or model_v2.CampaignModelV2 when its
	"architecture" says "v2" (docs/campaign_model_v2_draft.md)."""
	kwargs = dict(model_kwargs or {})
	if kwargs.pop("architecture", "v1") == "v2":
		from .model_v2 import CampaignModelV2

		return CampaignModelV2(**kwargs)
	return CampaignModel(**kwargs)


INPUT_NAMES = tuple(s.name for s in INPUTS)
OUTPUT_NAMES = tuple(s.name for s in OUTPUTS)
