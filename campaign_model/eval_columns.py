"""The scorer evals' per-game columns (e5 for the user, 2026-11-23): from our seat's TURN records, and from the game's
ledgers where the game is at hand. The records' columns are also computed afresh for an older eval's stored games
(columns_from_records), so paired readings cover evals played before a column existed.

Records' columns (our seat): RECRUIT-legal days and those with a recruit; gold at each day's last END (mean); BUILDs;
towns, object income (resources a day at their prices, gold) and the main hero's share of the army (its army's worth
over our heroes' and our towns' garrisons') at the first decision of days 15 and 29; our heroes lost (a hero present at
a day's first record and gone at the next day's, summed); MOVEs a day; each MOVE destination's class (dest_<class>).
Ledgers' columns: our army's worth and the mean rival seat's, and both towns counts, at days 8, 15, 22 and 29."""
import glob
import json
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from battle_model.layers import vocab_index

from . import constants as c

HO, W = c.OWN_HEROES, c.WINDOW
MINES, DWELL, TOWN, HERO = {53, 220}, {17, 20}, 98, 34
PICKUP = {79, 101, 82, 12, 112, 109, 39, 105, 29, 59, 86, 22, 6, 62, 5, 93, 108}
BANKS = {16, 84, 24, 85, 25, 63}
CLASSES = ("mine", "dwelling", "pickup", "fight", "rival_hero", "rival_town", "neutral_town", "own_town", "own_hero", "other_object", "plain")
DAYS = (15, 29)
LEDGER_DAYS = (8, 15, 22, 29)
KNOWN_DAYS = (8, 15, 22, 29)
COLS_VERSION = 4  # (4: score_train, the share under the run's Φ, e5 2026-11-23 12:3x) (the records' columns' version: an older game's computed again from its records; 2: restart 9's map and TRAVEL columns; 3: the garrison columns, e5 2026-11-23 11:2x)
GARRISON_DAYS = (15, 22, 29)
TRAVEL_CLASSES = ("town", "mine", "pickup", "fight", "own_town", "own_hero", "dwelling", "unrevealed", "other", "other_object")


def travel_class(counts, hidden):
	"""A TRAVEL area's class from its object counts by ObjectClass and its hidden share (the town read's, restart 9's
	grouped "other": no counted object and fully revealed)."""
	OC = c.ObjectClass
	if counts[OC.TOWN] > 0:
		return "town"
	if counts[OC.MINE] > 0:
		return "mine"
	if counts[OC.PICKUP] + counts[OC.TREASURE] > 0:
		return "pickup"
	if counts[OC.BANK] + counts[OC.MONSTER] > 0:
		return "fight"
	if counts[OC.OUR_TOWN] > 0:
		return "own_town"
	if counts[OC.OUR_HERO] > 0:
		return "own_hero"
	if counts[OC.DWELLING] > 0:
		return "dwelling"
	if hidden > 0:
		return "unrevealed"
	counted = sum(counts[k] for k in range(c.N_OBJECT_CLASSES) if k not in (OC.OTHER, OC.VISITED))
	return "other" if counted == 0 else "other_object"


def classify(obj, owner, creature, flags):
	"""Each tile's destination class index (the window inputs at it)."""
	cls = np.full(np.shape(obj), CLASSES.index("plain"))
	cls = np.where(obj >= 0, CLASSES.index("other_object"), cls)
	cls = np.where(np.isin(obj, list(PICKUP)), CLASSES.index("pickup"), cls)
	cls = np.where(np.isin(obj, list(DWELL)) & (owner != c.OWNER_SELF), CLASSES.index("dwelling"), cls)
	cls = np.where(np.isin(obj, list(MINES)) & (owner != c.OWNER_SELF), CLASSES.index("mine"), cls)
	cls = np.where(np.isin(obj, list(BANKS)) | (creature >= 0) | ((flags & c.TILE_GUARDED) > 0), CLASSES.index("fight"), cls)
	cls = np.where((obj == TOWN) & (owner == c.OWNER_NONE), CLASSES.index("neutral_town"), cls)
	cls = np.where((obj == TOWN) & (owner != c.OWNER_NONE) & (owner != c.OWNER_SELF), CLASSES.index("rival_town"), cls)
	cls = np.where((obj == TOWN) & (owner == c.OWNER_SELF), CLASSES.index("own_town"), cls)
	cls = np.where((obj == HERO) & (owner != c.OWNER_SELF), CLASSES.index("rival_hero"), cls)
	cls = np.where((obj == HERO) & (owner == c.OWNER_SELF), CLASSES.index("own_hero"), cls)
	return cls


def tables(features):
	"""(each creature's worth (cost + u) [V], each resource's price [R]) as numpy, from the model's features."""
	return (features.creature_cost + features.creature_unit).detach().cpu().numpy(), features.resource_price.detach().cpu().numpy()


def record_columns(records, worth_t, price):
	"""The records' columns of one game's seat (its TURN records, in order)."""
	from .records import decode_fields

	turn = [d for d in records if d.kind == c.DecisionKind.TURN]
	if not turn:
		return {}
	names = ("recruit_mask", "g_resources", "g_object_income", "t_owner", "t_garrison_creature", "t_garrison_count", "h_present", "h_owner", "h_garrisoned", "h_army_creature", "h_army_count",
		"w_object", "w_owner", "w_creature", "w_flags", "h_pos", "w_extra", "w_extra_pos")
	f = {k: np.asarray(v) for k, v in decode_fields(turn, names).items()}
	legal = f["recruit_mask"].reshape(len(turn), -1).any(1)
	gold = f["g_resources"][:, 6]
	days, ends, firsts = {}, {}, {}
	for i, d in enumerate(turn):
		day = days.setdefault(d.day, [False, False])
		day[0] |= bool(legal[i])
		day[1] |= d.action_type == int(c.ActionType.RECRUIT)
		if d.action_type == int(c.ActionType.END):
			ends[d.day] = float(gold[i])
		firsts.setdefault(d.day, i)
	out = {"cols_v": COLS_VERSION, "recruit_legal_days": sum(1 for v in days.values() if v[0]), "recruit_days": sum(1 for v in days.values() if v[0] and v[1]), "end_gold": float(np.mean(list(ends.values()))) if ends else float("nan"),
		"builds": sum(1 for d in turn if d.action_type == int(c.ActionType.BUILD))}

	def worth(cre, cnt):
		idx = vocab_index(torch.as_tensor(cre), c.CREATURE_VOCAB).numpy()
		return (worth_t[idx] * np.clip(cnt, 0, None) * (cre >= 0)).sum(-1)

	ours_h = f["h_present"].astype(bool) & (f["h_owner"] == c.OWNER_SELF) & ~f["h_garrisoned"].astype(bool)
	for day in DAYS:
		i = firsts.get(day)
		if i is None:
			continue
		own_t = f["t_owner"][i] == c.OWNER_SELF
		hero_w = worth(f["h_army_creature"][i], f["h_army_count"][i]) * ours_h[i]
		total = hero_w.sum() + (worth(f["t_garrison_creature"][i], f["t_garrison_count"][i]) * own_t).sum()
		out[f"towns_d{day}"] = int(own_t.sum())
		out[f"income_d{day}"] = float((f["g_object_income"][i].clip(min=0) * price).sum())
		out[f"main_share_d{day}"] = float(hero_w.max() / total) if total > 0 else float("nan")
	for day in GARRISON_DAYS:  # (the strongest town of ours' garrison worth at the day's first decision: H3's eliminations, 2026-11-23)
		i = firsts.get(day)
		if i is None:
			continue
		own_t = f["t_owner"][i] == c.OWNER_SELF
		gw = worth(f["t_garrison_creature"][i], f["t_garrison_count"][i]) * own_t
		out[f"garrison_d{day}"] = float(gw.max()) if own_t.any() else 0.0
	h2t = {"h2t_whole": 0, "h2t_part": 0, "t2h_whole": 0, "recruit_garrison": 0, "recruit_hero": 0}
	for d in turn:
		k = int(d.index)
		if d.action_type == int(c.ActionType.ARMY):
			src = k // (c.ARMY_SLOTS * c.N_HOLDERS * c.N_ARMY_AMOUNTS)
			dst = (k // c.N_ARMY_AMOUNTS) % c.N_HOLDERS
			whole = k % c.N_ARMY_AMOUNTS == int(c.ArmyAmount.ALL)
			if src < HO and HO <= dst < HO + c.OWN_TOWNS:
				h2t["h2t_whole" if whole else "h2t_part"] += 1
			elif HO <= src < HO + c.OWN_TOWNS and dst < HO and whole:
				h2t["t2h_whole"] += 1
		elif d.action_type == int(c.ActionType.RECRUIT):
			h2t["recruit_hero" if k % c.N_RECRUIT_TARGETS == 1 else "recruit_garrison"] += 1
	out.update(h2t)
	order = sorted(firsts)
	out["heroes_lost"] = int(sum(max(0, int(ours_h[firsts[a]].sum()) - int(ours_h[firsts[b]].sum())) for a, b in zip(order, order[1:])))
	moves = [i for i, d in enumerate(turn) if d.action_type == int(c.ActionType.MOVE)]
	out["moves_a_day"] = len(moves) / max(len(days), 1)
	cls = []
	for i in moves:
		slot, cell = divmod(int(turn[i].index), W * W)
		y, x = divmod(cell, W)
		if slot < f["w_object"].shape[1]:
			cls.append(int(classify(f["w_object"][i, slot, y, x], f["w_owner"][i, slot, y, x], f["w_creature"][i, slot, y, x], f["w_flags"][i, slot, y, x])))
	for k, name in enumerate(CLASSES):
		out[f"dest_{name}"] = cls.count(k) / len(cls) if cls else float("nan")
	# (e5 2026-11-23: the meeting churn's signs) MOVEs that take a hero back to a tile it stood on earlier that day; meetings
	# (a MOVE onto a hero of ours) a day, and those followed by an army step (ARMY or MULTI, any kind, before our next MOVE,
	# TRAVEL or END) against none. Records of a TURN alone (an older eval) see no exchange's own steps.
	stood, returns = {}, 0
	for j, d in enumerate(turn):
		pos = f["h_pos"][j]
		for h in range(HO):
			if ours_h[j, h]:
				stood.setdefault((d.day, h), set()).add(tuple(int(v) for v in pos[h]))
		if d.action_type != int(c.ActionType.MOVE):
			continue
		slot, cell = divmod(int(d.index), W * W)
		if slot >= HO:
			continue
		extra = int(f["w_extra"][j][slot])
		hero = slot if extra == 0 else extra - 1
		middle = pos[hero] if extra == 0 else f["w_extra_pos"][j][slot]
		y, x = divmod(cell, W)
		dest = (int(middle[0]) + x - c.WINDOW_RADIUS, int(middle[1]) + y - c.WINDOW_RADIUS, int(middle[2]))
		if dest in stood.get((d.day, hero), set()) - {tuple(int(v) for v in pos[hero])}:
			returns += 1
	out["move_returns"] = returns / len(moves) if moves else float("nan")
	meet, moved = 0, 0
	seq = list(records)
	turn_index = {id(d): k for k, d in enumerate(turn)}
	for i, d in enumerate(seq):
		k = turn_index.get(id(d))
		if k is None or d.action_type != int(c.ActionType.MOVE):
			continue
		slot, cell = divmod(int(d.index), W * W)
		y, x = divmod(cell, W)
		if slot >= f["w_object"].shape[1] or int(classify(f["w_object"][k, slot, y, x], f["w_owner"][k, slot, y, x], f["w_creature"][k, slot, y, x], f["w_flags"][k, slot, y, x])) != CLASSES.index("own_hero"):
			continue
		meet += 1
		for e in seq[i + 1 :]:
			if e.kind == c.DecisionKind.TURN and e.action_type in (int(c.ActionType.MOVE), int(c.ActionType.TRAVEL), int(c.ActionType.END)):
				break
			if e.action_type in (int(c.ActionType.ARMY), int(c.ActionType.MULTI)):
				moved += 1
				break
	# (restart 9) the map revealed and the towns not ours we know at the first decision of KNOWN_DAYS; each TRAVEL's area class
	g = {k: np.asarray(v) for k, v in decode_fields([turn[firsts[d]] for d in KNOWN_DAYS if d in firsts], ("g_tiles", "t_present", "t_owner")).items()} if any(d in firsts for d in KNOWN_DAYS) else None
	if g is not None:
		for k_, day in enumerate([d for d in KNOWN_DAYS if d in firsts]):
			tiles = g["g_tiles"][k_].astype(float)
			out[f"revealed_d{day}"] = float(tiles[..., c.GridCount.REVEALED].sum() / max(tiles[..., c.GridCount.ON_MAP].sum(), 1))
			out[f"towns_known_d{day}"] = int((g["t_present"][k_].astype(bool) & (g["t_owner"][k_] != c.OWNER_SELF)).sum())
	travels = [d for d in turn if d.action_type == int(c.ActionType.TRAVEL)]
	if travels:
		from . import features as ft
		from .records import decode_inputs

		x = {k: torch.as_tensor(np.asarray(v)) for k, v in decode_inputs(travels).items()}
		counts, hidden = ft.area_contents(x, ft.object_counts(x))
		cls = []
		for r, d in enumerate(travels):
			a = int(d.index) % (c.MAP_LEVELS * c.TRAVEL_GRID * c.TRAVEL_GRID)
			cls.append(travel_class(counts[r, a].numpy(), float(hidden[r, a])))
		for name in TRAVEL_CLASSES:
			out[f"tdest_{name}"] = cls.count(name) / len(cls)
	out["meetings_a_day"] = meet / max(len(days), 1)
	out["meetings_moved_a_day"] = moved / max(len(days), 1)
	out["meetings_idle_a_day"] = (meet - moved) / max(len(days), 1)
	return out


def ledger_columns(game, color, empire=None, days=56):
	"""The ledgers' columns: our army's worth and towns, and the mean rival seat's, at LEDGER_DAYS (a lost seat 0); with
	empire (the run's EmpireConfig: its stockpile floor) score_train, the eval's score (our share x players at the eval's
	day, evaluate.score's rule) under the TRAINING Φ instead of EVAL_EMPIRE's."""
	from .empire import EVAL_EMPIRE, STATUS_LOST, army_worth
	from .labels import COLORS

	out = {}
	if empire is not None and game.ledgers:
		from .labels import share_at, share_table

		first = game.ledgers[min(game.ledgers)]
		players = len(first.get("players", []))
		table, last = share_table(SimpleNamespace(ledgers=game.ledgers, final=getattr(game, "final", None) or []), empire)
		out["score_train"] = float(share_at(table, color, days, last) * players)
	for day in LEDGER_DAYS:
		snap = (game.ledgers or {}).get(day)
		if not snap:
			continue

		def army(p):
			stacks = [s for h in p.get("heroes", []) for s in h.get("army", [])] + list(p.get("armies", []))
			return float(army_worth([(int(a), int(n)) for a, n in stacks if a >= 0 and n > 0], EVAL_EMPIRE))

		ours = [p for p in snap["players"] if COLORS[p["color"]] == color]
		others = [p for p in snap["players"] if COLORS[p["color"]] != color]
		lost = lambda p: p.get("status") == STATUS_LOST  # noqa: E731
		if ours:
			out[f"army_ours_d{day}"] = 0.0 if lost(ours[0]) else army(ours[0])
			out[f"towns_ours_d{day}"] = 0 if lost(ours[0]) else len(ours[0].get("towns", []))
		if others:
			out[f"army_rivals_d{day}"] = float(np.mean([0.0 if lost(p) else army(p) for p in others]))
			out[f"towns_rivals_d{day}"] = float(np.mean([0 if lost(p) else len(p.get("towns", [])) for p in others]))
	# (restart 9) neutral towns taken over the game: a seat's town count rising on a day no player's fell; ours, and the mean rival seat's
	days = sorted(game.ledgers or {})
	ours_n, rivals_n, seats = 0, 0, set()
	for a, b in zip(days, days[1:]):
		pa = {p["color"]: len(p.get("towns", [])) for p in game.ledgers[a]["players"]}
		pb = {p["color"]: len(p.get("towns", [])) for p in game.ledgers[b]["players"]}
		lost = sum(max(0, pa[o] - pb.get(o, pa[o])) for o in pa)
		for col, n in pb.items():
			gained = n - pa.get(col, n)
			if COLORS[col] != color:
				seats.add(col)
			if gained > 0 and lost == 0:
				if COLORS[col] == color:
					ours_n += gained
				else:
					rivals_n += gained
	if days:
		out["neutral_taken_ours"] = ours_n
		out["neutral_taken_rivals"] = rivals_n / max(len(seats), 1)
	return out


def columns_from_records(folder, worth_t, price, empire=None, days=56):
	"""{(setup, replicate): the records' columns} for an eval folder's games (eval_games.jsonl's rows matched to their
	records by color, last day and TURN actions), cached in backfill.jsonl; rows already carrying the columns skipped."""
	folder = Path(folder)
	rows = [json.loads(line) for line in (folder / "eval_games.jsonl").read_text().splitlines() if line.strip()] if (folder / "eval_games.jsonl").exists() else []
	cache = folder / "backfill.jsonl"
	have = {}
	if cache.exists():
		for line in cache.read_text().splitlines():
			try:
				g = json.loads(line)
			except ValueError:
				continue
			have[(int(g["setup"]), int(g.get("replicate", 0)))] = g
	need = [r for r in rows if int(r.get("cols_v", 0) or 0) < COLS_VERSION and int(have.get((int(r["setup"]), int(r.get("replicate", 0))), {}).get("cols_v", 0) or 0) < COLS_VERSION]
	if need:
		recs = []
		for path in glob.glob(str(folder / "records_v*" / "game_*.pkl")):
			try:
				g = pickle.load(open(path, "rb"))
			except Exception:  # noqa: BLE001
				continue
			turn = [d for d in g["decisions"] if d.kind == c.DecisionKind.TURN]
			if turn:
				recs.append((g["color"], max(d.day for d in turn), sum(1 for d in turn if d.action_type >= 0), g["decisions"], (g.get("ledgers"), g.get("final"))))
		for r in need:
			match = [(ds, led) for col, last, n, ds, led in recs if col == r["color"] and last == r["last_day"] and n == r["turn"]]
			if len(match) == 1:
				key = (int(r["setup"]), int(r.get("replicate", 0)))
				ds, (led, final) = match[0]
				extra = ledger_columns(SimpleNamespace(ledgers=led, final=final or []), r["color"], empire, days) if led else {}
				have[key] = {**have.get(key, {}), "setup": key[0], "replicate": key[1], **record_columns(ds, worth_t, price), **extra}
		cache.write_text("".join(json.dumps(v) + "\n" for v in have.values()))
	return have
