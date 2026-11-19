"""The critic's NK2 data as a store of game-day groups (e5 for the user, 2026-11-18). A pool sample of ~15 WHOLE games
gave the critic 15 outcomes a pass, memorised inside it (its pool loss fell first -> last every pass and rose again at
the next). Here each update's NK2 rows are game-days drawn over every game in the store.

A group is one game-day: one row of every player who has a decision that day (one of the day's kept decisions, drawn),
trained, with its labels from the real outcomes alone (trust 0, as _critic_pool's); and each of those rows' rivals'
rows (privileged_rivals': a rival's last decision on a day BEFORE ours, so nothing after our decision is in it), carried
as rival-only rows (their states feed the privileged head; no loss on them). Rival indices are local to the group.

build_store: a LIST OF GAMES (the static pool's today; the on-demand NK2 games and our own replay later) into block
files of groups scattered at random, so a block holds game-days of every game. CriticStore.take: whole groups in order
until a number of trained rows; what is left of a block opens the next take; a pass of the store sees no row twice.
heldout_block: one fixed block of the same shape from the held-out games (the live held-out reading). assemble: groups
into train_critic's pool dict, "train" naming the trained rows."""
import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np

from .empire import EmpireConfig

STORE_BLOCKS = 32  # block files of a store (the static pool: ~1,000 game-days, ~6,000 rows each)


def game_groups(game, game_id, config, empire=EmpireConfig(), labels=None, rng=None, keep=1):
	"""A game's groups, one a game-day (see the module). config: share_target and outcome_share_min; labels:
	labels.LabelConfig for share_target "share". keep 2 (our own games' replay, e5 2026-11-18): each player-day's TWO
	drawn decisions kept as its choices, one drawn at each use (assemble); keep 1: the one drawn here."""
	from .labels import LabelConfig, end_labels, end_targets, growth_labels, label, ladder_targets, share_change_labels
	from .learner import privileged_rivals

	rng = rng if rng is not None else np.random.default_rng()
	n = len(game.decisions)
	if not n or not game.ledgers:
		return []
	t = share_change_labels(game, empire) if config.share_target == "change" else label(game, labels or LabelConfig(), empire)[0]
	z, real = growth_labels(game, empire), end_labels(game, empire)
	graded, grown = ladder_targets(game, t, z, {}, {}, config.outcome_share_min)
	ends = end_targets(game, real, {}, 0.0, config.outcome_share_min)
	rivals = privileged_rivals(game, np.ones(n, dtype=bool), 0, empire)
	by_day = defaultdict(lambda: defaultdict(list))
	for i, d in enumerate(game.decisions):
		by_day[d.day][d.color].append(i)
	groups = []
	for day in sorted(by_day):
		picks = [sorted(int(i) for i in rng.choice(rows, size=min(keep, len(rows)), replace=False)) for _, rows in sorted(by_day[day].items())]
		trained = [i for pick in picks for i in pick]
		rival_rows = sorted({int(r) for i in trained for r in rivals["rivals"][i] if r >= 0} - set(trained))
		order = trained + rival_rows
		local = {row: k for k, row in enumerate(order)}
		r = rivals["rivals"][trained]
		if keep > 1:  # (each player's choices: indices among the trained rows, one drawn a use)
			choices, k = [], 0
			for pick in picks:
				choices.append(list(range(k, k + len(pick))))
				k += len(pick)
		groups.append({
			"game": game_id, "day": int(day), "rows": [game.decisions[i] for i in order], "trained": len(trained),
			"targets": np.asarray(graded[trained], np.float32), "growth": np.asarray(grown[trained], np.float32), "end": np.asarray(ends[trained], np.float32),
			"share_logit": np.asarray(rivals["share_logit"][trained], np.float32), "present": np.asarray(rivals["present"][trained], np.float32),
			"rivals": np.where(r >= 0, np.vectorize(lambda x: local.get(int(x), -1))(np.maximum(r, 0)), -1).astype(np.int64),
		})
		if keep > 1:
			groups[-1]["choices"] = choices
	return groups


def choose(group, rng):
	"""A group with choices (keep 2) as one with one trained row a player, drawn now; others as they are."""
	if "choices" not in group:
		return group
	pick = [int(rng.choice(c)) for c in group["choices"]]
	rival_rows = sorted({int(r) for i in pick for r in group["rivals"][i] if r >= 0})
	order = pick + rival_rows
	local = {row: j for j, row in enumerate(order)}
	r = group["rivals"][pick]
	return {
		"game": group["game"], "day": group["day"], "rows": [group["rows"][i] for i in order], "trained": len(pick),
		**{key: group[key][pick] for key in ("targets", "growth", "end", "share_logit", "present")},
		"rivals": np.where(r >= 0, np.vectorize(lambda x: local.get(int(x), -1))(np.maximum(r, 0)), -1).astype(np.int64),
	}


def _load_game(path):
	with open(path, "rb") as f:
		game = pickle.load(f)
	return game[0] if isinstance(game, tuple) else game


def build_store(games, folder, config, empire=EmpireConfig(), labels=None, blocks=STORE_BLOCKS, seed=0):
	"""games: (game id, a Game or its pickle's path) pairs. Their groups scattered at random over `blocks` block files
	in `folder` (block_00000.pkl ..., each a run of pickled groups). Returns the store's size."""
	folder = Path(folder)
	folder.mkdir(parents=True, exist_ok=True)
	rng = np.random.default_rng(seed)
	files = [open(folder / f"block_{b:05d}.pkl", "wb") for b in range(blocks)]
	size = {"games": 0, "game_days": 0, "trained_rows": 0, "rival_rows": 0, "skipped": 0}
	try:
		for game_id, game in games:
			try:
				game = _load_game(game) if isinstance(game, (str, Path)) else game
				groups = game_groups(game, game_id, config, empire, labels, rng)
			except Exception as error:  # noqa: BLE001 (a game that does not read: the next)
				print(f"critic store: {game_id} skipped ({type(error).__name__}: {str(error)[:120]})", flush=True)
				size["skipped"] += 1
				continue
			size["games"] += 1
			for group in groups:
				pickle.dump(group, files[int(rng.integers(blocks))], protocol=pickle.HIGHEST_PROTOCOL)
				size["game_days"] += 1
				size["trained_rows"] += group["trained"]
				size["rival_rows"] += len(group["rows"]) - group["trained"]
	finally:
		for f in files:
			f.close()
	size["blocks"] = blocks
	return size


def read_block(path):
	"""A block file's groups."""
	groups = []
	with open(path, "rb") as f:
		while True:
			try:
				groups.append(pickle.load(f))
			except EOFError:
				return groups


def heldout_block(games, path, config, rows=5000, empire=EmpireConfig(), labels=None, seed=0):
	"""ONE fixed block from the held-out games: groups drawn uniformly over all of them until `rows` trained rows."""
	rng = np.random.default_rng(seed)
	every = []
	for game_id, game in games:
		game = _load_game(game) if isinstance(game, (str, Path)) else game
		every += game_groups(game, game_id, config, empire, labels, rng)
	order = rng.permutation(len(every))
	chosen, trained = [], 0
	for i in order:
		if trained >= rows:
			break
		chosen.append(every[i])
		trained += every[i]["trained"]
	with open(path, "wb") as f:
		for group in chosen:
			pickle.dump(group, f, protocol=pickle.HIGHEST_PROTOCOL)
	return {"game_days": len(chosen), "trained_rows": trained, "games": len({g["game"] for g in chosen})}


STORE_MIX_BLOCKS = 4  # the blocks a take draws from at once (a fresh block, 61 games, must not be an update's whole sample)


class CriticStore:
	"""The store's blocks read in turn into a buffer of about STORE_MIX_BLOCKS blocks' groups shuffled together (e5's
	store, 2026-11-18: a fresh block of the NK2 intake holds ~60 games; read alone it was an update's whole sample);
	take(want): whole groups until `want` trained rows; each block is read once a pass, so a pass sees no row twice;
	the folder read again at each block (fresh blocks join, retired ones are gone)."""

	def __init__(self, folder, seed=None, mix=None):
		self.folder = Path(folder)
		self.blocks = sorted(self.folder.glob("block_*.pkl"))
		assert self.blocks, f"no blocks in {folder}"
		self.rng = np.random.default_rng(seed)
		self.mix = mix or STORE_MIX_BLOCKS
		# (a random block first: a restart does not re-read the same blocks first)
		self.block, self.groups, self.position, self.passes = int(self.rng.integers(len(self.blocks))) - 1, [], 0, 0
		self.block_groups = []  # (the groups of each block read: the buffer's target size)

	def _load_next(self):
		"""The next block by name (wrapping: a pass) merged into the buffer's rest, the whole shuffled."""
		current = self.blocks[self.block] if 0 <= self.block < len(self.blocks) else None
		self.blocks = sorted(self.folder.glob("block_*.pkl")) or self.blocks
		later = [i for i, b in enumerate(self.blocks) if current is None or b.name > current.name]
		if later:
			self.block = later[0]
		else:
			self.block, self.passes = 0, self.passes + 1
		try:
			fresh = read_block(self.blocks[self.block])
		except FileNotFoundError:  # (retired between the glob and the read)
			fresh = []
		self.block_groups = (self.block_groups + [len(fresh)])[-8:]
		rest = self.groups[self.position :] + fresh
		self.groups = [rest[i] for i in self.rng.permutation(len(rest))]
		self.position = 0

	def take(self, want):
		chosen, trained, loads = [], 0, 0
		mix = min(self.mix, max(1, len(self.blocks) - 1))  # (never more blocks than the store less one: a block is not read twice into the buffer)
		while trained < want:  # (refilled once under mix - 1 blocks' groups are left: the buffer holds mix - 1 to mix blocks)
			target = (mix - 1) * (float(np.mean(self.block_groups)) if self.block_groups else 0.0)
			while (len(self.groups) - self.position < max(target, 1.0)) and loads <= mix + len(self.blocks):
				self._load_next()
				loads += 1
				target = (mix - 1) * float(np.mean(self.block_groups))
			if self.position >= len(self.groups):
				break  # (an empty store: what was taken)
			group = self.groups[self.position]
			self.position += 1
			chosen.append(group)
			trained += len(group["choices"]) if "choices" in group else group["trained"]  # (the rows it gives once chosen)
		return chosen


def assemble(groups, rivals_width=None, rng=None):
	"""Groups into train_critic's pool dict: every row (trained, then rival-only, group by group), each row's rivals as
	indices into it (-1 none), targets NaN on rival-only rows, and "train": the trained rows' indices. A group with
	choices (keep 2) gives one of each player's, drawn with rng."""
	from .model_v2 import PRIVILEGED_RIVALS

	width = rivals_width or PRIVILEGED_RIVALS
	rng = rng if rng is not None else np.random.default_rng()
	decisions, train = [], []
	parts = {"rivals": [], "present": [], "share_logit": [], "targets": [], "growth": [], "end": []}
	for g in (choose(g, rng) for g in groups):
		base, k, m = len(decisions), g["trained"], len(g["rows"])
		decisions += g["rows"]
		train += range(base, base + k)
		rivals = np.full((m, width), -1, np.int64)
		rivals[:k] = np.where(g["rivals"] >= 0, g["rivals"] + base, -1)
		present = np.zeros((m, width), np.float32)
		present[:k] = g["present"]
		share = np.zeros(m, np.float32)
		share[:k] = g["share_logit"]
		targets = np.full((m,) + g["targets"].shape[1:], np.nan, np.float32)
		targets[:k] = g["targets"]
		growth = np.full((m,) + g["growth"].shape[1:], np.nan, np.float32)
		growth[:k] = g["growth"]
		end = np.full(m, np.nan, np.float32)
		end[:k] = g["end"]
		for name, value in (("rivals", rivals), ("present", present), ("share_logit", share), ("targets", targets), ("growth", growth), ("end", end)):
			parts[name].append(value)
	if not decisions:
		return None
	return {"decisions": decisions, "train": np.asarray(train, np.int64), **{name: np.concatenate(values) for name, values in parts.items()}}



def write_block(path, groups):
	"""Groups as one block file (written whole, then renamed into place: a reader never meets half a block)."""
	path = Path(path)
	part = path.with_suffix(".part")
	with open(part, "wb") as f:
		for group in groups:
			pickle.dump(group, f, protocol=pickle.HIGHEST_PROTOCOL)
	part.rename(path)


FRESH_HELDOUT_EVERY = 10  # (every 10th arriving NK2 game set aside for the fresh held-out, by arrival: the names repeat)
FRESH_HELDOUT_ROWS = 5000  # (its trained rows, as the old pool's held-out)


def _set_aside(store, groups_by_game, rng):
	"""The fresh held-out (e5 for the user, 2026-11-18: the pool's held-out becomes a pool-against-fresh reading as the
	pool turns over): each arriving game counted (heldout_fresh_count.json); every FRESH_HELDOUT_EVERY-th one's groups
	kept in heldout_fresh_pending.pkl, never trained on, until FRESH_HELDOUT_ROWS trained rows; then heldout_fresh.pkl
	written ONCE (groups drawn uniformly, as heldout_block) and nothing set aside after. Returns (the groups to
	train on, {"set_aside": games, "written": bool})."""
	final, pending, count_path = store / "heldout_fresh.pkl", store / "heldout_fresh_pending.pkl", store / "heldout_fresh_count.json"
	if final.exists():
		return [g for groups in groups_by_game for g in groups], {"set_aside": 0, "written": False}
	arrived = json.loads(count_path.read_text())["arrived"] if count_path.exists() else 0
	train, aside, games_aside = [], [], 0
	for groups in groups_by_game:
		arrived += 1
		if arrived % FRESH_HELDOUT_EVERY == 0:
			aside.extend(groups)
			games_aside += 1
		else:
			train.extend(groups)
	held = (read_block(pending) if pending.exists() else []) + aside
	written = False
	if sum(g["trained"] for g in held) >= FRESH_HELDOUT_ROWS:
		chosen, trained = [], 0
		for i in rng.permutation(len(held)):
			if trained >= FRESH_HELDOUT_ROWS:
				break
			chosen.append(held[int(i)])
			trained += held[int(i)]["trained"]
		write_block(final, chosen)
		pending.unlink(missing_ok=True)
		written = True
	elif aside:
		write_block(pending, held)
	tmp = count_path.with_suffix(".part")
	tmp.write_text(json.dumps({"arrived": arrived}))
	tmp.rename(count_path)
	return train, {"set_aside": games_aside, "written": written}


def ingest_incoming(incoming, store, config, empire=EmpireConfig(), labels=None, rng=None, min_games=1, fresh_heldout=True):
	"""The NK2 games arrived in `incoming` (slim_*.pkl, on demand; e5 for the user, 2026-11-18) as ONE fresh block of
	the store, at this empire; the store's oldest training blocks retired to keep its game-days about as they were
	(the held-out block never); the games' files removed once their block is written. Returns what was done."""
	incoming, store = Path(incoming), Path(store)
	files = sorted(incoming.glob("slim_*.pkl")) if incoming.exists() else []
	if len(files) < min_games:
		return {"games": 0}
	rng = rng if rng is not None else np.random.default_rng()
	by_game = []
	for path in files:
		try:
			by_game.append(game_groups(_load_game(path), path.stem, config, empire, labels, rng))
		except Exception as error:  # noqa: BLE001 (a game that does not read: dropped)
			print(f"critic store: {path.name} skipped ({type(error).__name__}: {str(error)[:120]})", flush=True)
	if fresh_heldout:
		groups, aside = _set_aside(store, by_game, rng)
	else:
		groups, aside = [g for gs in by_game for g in gs], {"set_aside": 0, "written": False}
	if not groups:
		for path in files:
			path.unlink(missing_ok=True)
		return {"games": 0}
	blocks = sorted(store.glob("block_*.pkl"))
	sizes = block_sizes(store, blocks)
	before = sum(sizes[b.name] for b in blocks)
	target = store_target(store, before)
	number = max([int(b.stem.split("_")[1]) for b in blocks] + [-1]) + 1
	name = f"block_{number:05d}.pkl"
	write_block(store / name, [groups[i] for i in rng.permutation(len(groups))])
	sizes[name] = len(groups)
	total = before + len(groups)
	retired = []
	# The oldest first, by number, only while the store keeps at least its target's game-days without it (b1, 2026-11-19:
	# "as many game-days out as came in" retired WHOLE blocks until it had freed the new block's game-days, so each intake
	# took out at least what it brought and the store could only shrink: joint9's went from 42,166 game-days in 32
	# blocks to 2 blocks of ~4,500 by v70, the NK2 pool the newest ~85 games), and never the last old block
	for old in blocks:
		if len(blocks) - len(retired) <= 1 or total - sizes[old.name] < target:
			break
		total -= sizes.pop(old.name)
		old.unlink(missing_ok=True)
		retired.append(old.name)
	write_sizes(store, sizes)
	for path in files:
		path.unlink(missing_ok=True)
	return {"games": len(files), "game_days": len(groups), "block": number, "retired": retired, "store_game_days": total, "store_blocks": len(blocks) + 1 - len(retired), "heldout_fresh_set_aside": aside["set_aside"], "heldout_fresh_written": aside["written"]}


SIZES_FILE = "block_sizes.json"  # (each training block's game-days: the intake's retirement reads them, not the blocks)


def block_sizes(store, blocks):
	"""{block file name: its game-days} for `blocks`, from the store's SIZES_FILE; a block it does not list read once and
	counted (a store built before the file, or by build_store)."""
	path = Path(store) / SIZES_FILE
	try:
		known = json.loads(path.read_text()) if path.exists() else {}
	except ValueError:  # (a file cut mid-write: counted again)
		known = {}
	return {b.name: int(known[b.name]) if b.name in known else len(read_block(b)) for b in blocks}


def write_sizes(store, sizes):
	"""SIZES_FILE written whole, then renamed into place."""
	path = Path(store) / SIZES_FILE
	part = path.with_suffix(".part")
	part.write_text(json.dumps(sizes, indent=0, sort_keys=True))
	part.rename(path)


def store_target(store, before):
	"""The game-days the intake keeps the store at: its build's (meta.json's train.game_days), else what it holds now."""
	try:
		return int(json.loads((Path(store) / "meta.json").read_text())["train"]["game_days"])
	except (OSError, ValueError, KeyError, TypeError):
		return before


def add_own_block(folder, games, version, config, empire=EmpireConfig(), labels=None, rng=None, keep_updates=10):
	"""An update's own games as a replay block (two choices a player-day, real-outcome labels: game_groups' keep 2),
	the replay holding the newest `keep_updates` updates' blocks. games: (game id, Game) pairs."""
	folder = Path(folder)
	folder.mkdir(parents=True, exist_ok=True)
	rng = rng if rng is not None else np.random.default_rng()
	groups = []
	for game_id, game in games:
		try:
			groups += game_groups(game, game_id, config, empire, labels, rng, keep=2)
		except Exception as error:  # noqa: BLE001 (a game whose labels fail: not replayed)
			print(f"critic replay: {game_id} skipped ({type(error).__name__}: {str(error)[:120]})", flush=True)
	if groups:
		write_block(folder / f"block_{int(version):06d}.pkl", [groups[i] for i in rng.permutation(len(groups))])
	blocks = sorted(folder.glob("block_*.pkl"))
	for old in blocks[:-keep_updates]:
		old.unlink(missing_ok=True)
	return {"games": len(games), "game_days": len(groups), "blocks": min(len(blocks), keep_updates)}
