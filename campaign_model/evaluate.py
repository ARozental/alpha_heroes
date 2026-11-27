"""Evaluation of the campaign model against Nullkiller2 (learner.py runs it every eval_minutes): eval_games games on
fixed random maps (the same in every evaluation of every run: EVAL_SEED; 2, 3 and 4 players in turn, 36 x 36 with
the underground), our campaign model in one seat (it moves round the seats from game to game), Nullkiller2 in the
others. Our battles are played by our battle model, greedy (as the battle evals); Nullkiller2's and the wandering
monsters' by BattleAI. Each game stops when the day after eval_days begins.

	score   our share of all empires' value (empire.py) at the end of eval_days, times the number of players: 1 = as
	        much as the average player of its game, Nullkiller2s included; the mean over the games, and its standard
	        error (score_se)
	vs_previous, vs_first
	        paired: the mean over the games of this eval's score minus the previous eval's (the first eval's: the model
	        the run started with) on the same game (map, seed and seat), and its standard error. A map's and a seat's
	        luck is the same for both, so it cancels: the version-to-version difference is measured, not two noisy
	        means apart
The ledger is our AI's (one per day, of every player), so a game where we were knocked out early still has one; our
share is then 0 (labels.py).

Split evaluation (config.eval_own_games, eval_follow_games; the user, 2026-11-11): the OWN arm plays the first
eval_own_games setups with Nullkiller2's own choice hidden (ALPHA_MAP_NK2_CHOICE=0, its other inputs on: our own
policy, the score it is judged by: score_own), the FOLLOW arm the even ones among them with it shown (the run's follow
chance: score_follow, paired with OWN on those: follow_minus_own). The old score columns stay empty in such a row
(they meant every game with the choice shown); own_vs_previous pairs the OWN arm with the last evaluation that had one.
"""
import csv
import json
import random
from pathlib import Path
import shutil
import threading
import time

import numpy as np

from battle_model import play as battle_play
from battle_model import supply
from battle_model.supply import memory_allows

from . import constants as c
from .empire import EVAL_EMPIRE, EVAL_EMPIRE_VERSION, STATUS_INGAME, STATUS_LOST, empire_value
from .failures import NAMES as FAILURES, failure_counts, failure_modes
from .labels import COLORS, share_at, share_table
from .play import make_map, nk2_settings, play, time_scale, walled_in_players, window_settings

EVAL_SEED = 20261027
STATUS_WON = 2  # EPlayerStatus::WINNER
EVAL_SIZE = 36
COLUMNS = [
	"version", "epoch", "games", "score", "score_se", "vs_previous", "vs_previous_se", "vs_first", "vs_first_se", "score_d28", "score_2p", "score_3p", "score_4p", "share", "phi", "phi_nullkiller",
	"heroes", "heroes_nullkiller", "eliminated", "won", "short", "ai_errors", "failed", "seconds", *(f"failure_{k}" for k in FAILURES),
	# (the split evaluation's: the OWN arm, its choice hidden; the FOLLOW arm, shown, on a subset of OWN's setups)
	"games_own", "score_own", "score_own_se", "score_own_d28", "eliminated_own", "won_own", "phi_own", "own_vs_previous", "own_vs_previous_se",
	"games_follow", "score_follow", "score_follow_se", "score_follow_d28", "eliminated_follow", "won_follow", "follow_minus_own", "follow_minus_own_se",
	"idle_movement_own", "idle_movement_follow",  # (failures.py's idle_movement in each arm: config.schedule_action_price is judged by OWN's)
]
# (a split evaluation's row leaves these empty: they meant every game with Nullkiller2's choice shown)
SHOWN_ONLY = ("score", "score_se", "vs_previous", "vs_previous_se", "vs_first", "vs_first_se", "score_d28", "score_2p", "score_3p", "score_4p", "share", "phi", "phi_nullkiller", "heroes", "heroes_nullkiller", "eliminated", "won")


# OWN's named setup sets (config.eval_own_set). rep12 (e5 for the user, 2026-11-18): one setup of each class mod 12, so
# 3 of each residue mod 4, 4 of each player count, every seat of the 2- and 4-player games twice and once, the
# 3-player games' seats 0, 1, 2 and 0; each of the four seeds' copies 3 times; of the 12 such fixed rules (copy =
# (c // 3 + c % 3 + 3) mod 4) the one nearest the 48's mean on both 48-setup evals: v1 0.141 against 0.144, v11 0.171
# against 0.141 (every fourth, 0 mod 4: 0.000 and 0.066, its 2-player games all at seat 0 and its 4-player at seat 2)
EVAL_SETS = {"rep12": (1, 3, 11, 14, 16, 18, 29, 31, 33, 36, 44, 46)}
EVAL_SETS["close2"] = (11, 14)  # (e5 2026-11-24 01:50, arms E1: the close maps, where days 2-5 decide; Mac arms only)
EVAL_SETS["other36"] = tuple(i for i in range(48) if i not in EVAL_SETS["rep12"])  # (e5 for the user, 2026-11-23 12:3x: the adopted preset confirmed on the setups it was not chosen on)
# (the charts a named set writes: tb_filter.SET_CHARTS, served as eval_<set>/<name>; one basis a line, the old eval/
# line kept on its own)


def plan(config):
	"""[(setup index, arm)] of an evaluation's games: every setup of eval_games with Nullkiller2's choice shown ("shown");
	or, split (config.eval_own_games > 0), the first eval_own_games with it hidden ("own": 11 / 11 / 10 games of 2, 3
	and 4 players at 32, setups cycling the player counts) and eval_follow_games of those with it shown ("shown":
	within each player count every other one by our seat, 6 / 5 / 5 at 16). The same in every evaluation, so
	evaluations compare from the first split one on."""
	own, follow = int(getattr(config, "eval_own_games", 0) or 0), int(getattr(config, "eval_follow_games", 0) or 0)
	if own <= 0:
		return [(i, "shown") for i in range(config.eval_games)]
	# FOLLOW's: within each player count, OWN's setups by our seat, every other one (so the seats and the counts are
	# spread as OWN's are), the counts cut in turn from the most to `follow`
	games = setups(own)
	by_players = {n: sorted((i for i in range(own) if games[i][1] == n), key=lambda i: (COLORS.index(games[i][2]), i))[::2] for n in (2, 3, 4)}
	while sum(map(len, by_players.values())) > follow:
		longest = max(by_players, key=lambda n: (len(by_players[n]), n))
		by_players[longest].pop()
	every = max(1, int(getattr(config, "eval_own_every", 1) or 1))  # (config.eval_own_every: a fixed part of the setups)
	named = getattr(config, "eval_own_set", "") or ""
	if named:  # (config.eval_own_set: a named set, every one of its setups within eval_own_games)
		chosen = EVAL_SETS[named]
		assert max(chosen) < own, f"eval_own_set {named} needs eval_own_games > {max(chosen)}"
		own_setups = list(chosen)
	else:
		own_setups = [i for i in range(own) if i % every == 0]
	reps = max(1, int(getattr(config, "eval_own_replicates", 1) or 1))  # (config.eval_own_replicates: each OWN setup this many times, replicate 0 first)
	return [(i, "own") for _ in range(reps) for i in own_setups] + [(i, "shown") for i in sorted(i for chosen in by_players.values() for i in chosen)]


REPLICATE_STEP = 1_000_033  # (a replicate's game seeds: the setup's moved by this a replicate; its map stays the setup's)


def replicate_seed(seed, replicate):
	"""The game seed of a setup's replicate (config.eval_own_replicates): the setup's own for replicate 0 (every
	evaluation before the replicates plays exactly as it did), moved for the others; the map is always the setup's."""
	return seed if replicate <= 0 else (seed + REPLICATE_STEP * replicate) % (2**31 - 1) or 1


def replicates(arms):
	"""Each game's replicate index in plan's list: its (setup, arm)'s count among the games before it."""
	seen, out = {}, []
	for key in arms:
		out.append(seen.get(key, 0))
		seen[key] = out[-1] + 1
	return out


def eval_score(row):
	"""The evaluation's score of our own policy: the OWN arm's in a split evaluation (score_own), else the score; nan
	without one. Everything driven by the score reads this (learner's teacher weight, TensorBoard's eval/campaign)."""
	for key in ("score_own", "score"):
		try:
			value = float(row.get(key, ""))
		except (TypeError, ValueError):
			continue
		if value == value:
			return value
	return float("nan")


def arm_settings(arm):
	"""A game's own-choice switch: hidden in the OWN arm (its other inputs as nk2_settings gives them)."""
	return (("ALPHA_MAP_NK2_CHOICE", "0"),) if arm == "own" else ()


def setups(count):
	"""(seed, players, our color) of each evaluation game: the same for every run."""
	rng = random.Random(EVAL_SEED)
	games = []
	for i in range(count):
		players = (2, 3, 4)[i % 3]
		games.append((rng.randrange(1, 2**31), players, COLORS[(i // 3) % players]))
	return games


# The evaluation's maps, kept with the code: VCMI's generator is not deterministic by seed (2026-10-30: the same binary
# and seed made 3 maps in 3 runs; the PC's eval maps shared no surface tile with the Mac's, so its scores were not the
# Mac's), so every machine plays these, the Mac's set that v1-v36 were scored on
EVAL_MAPS = Path(__file__).resolve().parent / "eval_maps"
# (spec M, e5 2026-11-27 10:51: the kept maps' seats the generator walled in, read by play.walled_in_players at import: map
# name -> colours; 5 blue, 6 red, 20 green, 22 blue of the 24 setups. The kept maps stay: the series stays comparable)
WALLED_KEPT = {path.stem: tuple(walled_in_players(path)) for path in sorted(EVAL_MAPS.glob("*.vmap"))}


def live_games(games):
	"""The games whose OUR seat is not walled in by its kept map (WALLED_KEPT; a map not kept counts as live: make_map
	regenerates a walled one since spec M)."""
	return [g for g in games if str(g.get("color", "")).lower() not in WALLED_KEPT.get(str(g.get("map", "")).rsplit("/", 1)[-1], ())]


def eval_map(seed, players, config, roads=False):
	"""The game's map: the kept one (EVAL_MAPS, copied into VCMI's maps when missing or different there), else one
	generated and kept on this machine. roads (e5 / b1 2026-11-27, Mac arms only): a map with the lobby's roads, generated
	under its own name ("-roads"); the kept maps are road-less and VCMI's generator gives another map from the same seed, so
	a roads arm is NOT the kept set with roads added."""
	if roads:
		for attempt in range(5):
			name = f"Maps/alpha_random/s{config.eval_size}-p{players}-l{config.levels}-{config.water}-{seed + 1_000_003 * attempt}-roads"
			if (battle_play.USER_DIR / (name + ".vmap")).exists():
				return name
		return make_map(seed, players, config.eval_size, config.levels, config.water, roads=True)[0]
	for attempt in range(5):  # (make_map's next seeds when a player was left without a town)
		name = f"Maps/alpha_random/s{config.eval_size}-p{players}-l{config.levels}-{config.water}-{seed + 1_000_003 * attempt}"
		kept, there = EVAL_MAPS / (name.rsplit("/", 1)[-1] + ".vmap"), battle_play.USER_DIR / (name + ".vmap")
		if kept.exists():
			if not there.exists() or there.read_bytes() != kept.read_bytes():
				there.parent.mkdir(parents=True, exist_ok=True)
				shutil.copyfile(kept, there)
			return name
		if there.exists():
			return name
	return make_map(seed, players, config.eval_size, config.levels, config.water)[0]


STALLED = "killed: no log output"  # (scripts/headless.sh's status for a game silent past its stall limit)


def score(game, color, players, days, empire=EVAL_EMPIRE):
	"""One game's results for our player (color), from the snapshot at the end of `days` or the game's last (a
	knock-out ends the game for us: the end-of-game snapshot, after the day's)."""
	table, last = share_table(game, empire)
	share = share_at(table, color, days, last)
	snapshots = sorted([*game.ledgers.values(), *game.final], key=lambda s: (s["day"], bool(s.get("final"))))
	snapshot = game.ledgers.get(days + 1) or (snapshots[-1] if snapshots else {"players": []})
	ours = [p for p in snapshot["players"] if COLORS[p["color"]] == color]
	others = [p for p in snapshot["players"] if COLORS[p["color"]] != color]
	status = ours[0]["status"] if ours else STATUS_LOST  # VCMI's EPlayerStatus: in the game, lost, won
	return {
		"score": share * players,
		"score_d28": share_at(table, color, min(28, days), last) * players,
		"score_d7": share_at(table, color, min(7, days), last) * players,  # (e5 for the user, 2026-11-24 13:28: the standing at days 7 and 14 as at 28)
		"score_d14": share_at(table, color, min(14, days), last) * players,
		"players": players,
		"share": share,
		"phi": empire_value(ours[0], empire)["total"] if ours else 0.0,
		"phi_nullkiller": float(np.mean([empire_value(p, empire)["total"] for p in others])) if others else float("nan"),
		"heroes": len(ours[0]["heroes"]) if ours and status == STATUS_INGAME else 0,
		"heroes_nullkiller": float(np.mean([len(p["heroes"]) for p in others if p["status"] == STATUS_INGAME] or [0])),
		"eliminated": status == STATUS_LOST,
		"won": status == STATUS_WON,
		"short": last < days and status == STATUS_INGAME,  # cut before the end (time limit, crash): its last day stands in
		"ai_errors": sum(s.get("errors", 0) for s in game.done.values()),
		**major_battle(game, color),  # (2026-11-16: the major battle, a line a game in eval_games.jsonl)
	}


def major_whole(game, color, day, theirs, kind, worth):
	"""(e5 2026-11-26, the army gap; an eval-only reading: it changes no play and no training) both sides' whole armies on
	the ledger of the day before the major battle (the one major_battle reads for at_town): every hero's army plus every
	town's garrison at army_worth (EVAL_EMPIRE, major_ours' valuation), each side's hero count, and its largest single
	hero's army over its whole (the concentration, whether or not that hero fought). The rival: against a hero, the player
	whose hero's army that day is nearest the battle's (major_rival_by "hero"); against a town, the strongest rival by
	whole army ("strongest"). None where the ledger has nothing."""
	out = {k: None for k in ("major_whole_ours", "major_whole_theirs", "major_heroes_ours", "major_heroes_theirs", "major_top_share_ours", "major_top_share_theirs", "major_rival_by")}
	before = [d for d in sorted(game.ledgers) if d < day]
	if not before:
		return out
	players = game.ledgers[before[-1]]["players"]

	def side(p):
		heroes = [worth(h.get("army", [])) for h in p.get("heroes", [])]
		total = sum(heroes) + sum(worth(t.get("garrison", [])) for t in p.get("towns", []))
		return total, len(heroes), (max(heroes) / total if heroes and total > 0 else None)

	mine = [p for p in players if COLORS[p["color"]] == color]
	rivals = [p for p in players if COLORS[p["color"]] != color and p.get("status") != STATUS_LOST]
	if mine:
		out["major_whole_ours"], out["major_heroes_ours"], out["major_top_share_ours"] = side(mine[0])
	if rivals:
		if kind == "rival hero" and any(p.get("heroes") for p in rivals):
			rival = min((p for p in rivals if p.get("heroes")), key=lambda p: min(abs(worth(h.get("army", [])) - theirs) for h in p["heroes"]))
			out["major_rival_by"] = "hero"
		else:
			rival = max(rivals, key=lambda p: side(p)[0])
			out["major_rival_by"] = "strongest"
		out["major_whole_theirs"], out["major_heroes_theirs"], out["major_top_share_theirs"] = side(rival)
	for k in ("major_whole_ours", "major_whole_theirs"):
		out[k] = round(out[k], 1) if out[k] is not None else None
	for k in ("major_top_share_ours", "major_top_share_theirs"):
		out[k] = round(out[k], 4) if out[k] is not None else None
	return out


def major_battle(game, color):
	"""The game's major battle for our player (the user via e5, 2026-11-16: "save the major (highest value battle going by
	... harmonic mean of value from both sides)"), from its records: among our battles (game.battles[color]) against a
	rival hero or a town (a hero-less battle on a day our town count rose), the one with the highest harmonic mean 2ab/(a+b)
	of the two sides' army worth at its start (empire.army_worth at EVAL_EMPIRE): its day, kind, both armies, both
	heroes' levels (the record's), whether we attacked, won, and whether our hero stood at a town of ours (within 1 tile at
	our last decision before it: a battle's serial is the index of the first decision after it; the hero ours whose army
	of the day before is nearest the battle's). Every field None when there is no such battle; a diagnostic, never the
	game's end (any failure: all None).
	The heroes' max level (the user via e5, 2026-11-16: "we should track max hero level, looking at the end might be a
	result of a hero dying"): the highest level any hero of the player reached, a running max over the daily ledgers (dead
	heroes included): max_level_ours / max_level_theirs (the highest of the rivals') over the whole game, and
	major_max_level_ours / major_max_level_theirs over the days before the major battle's (None without one)."""
	from .empire import army_worth

	keys = ("major_day", "major_kind", "major_ours", "major_theirs", "major_level_ours", "major_level_theirs", "major_attacked", "major_won", "major_at_town", "max_level_ours", "max_level_theirs", "major_max_level_ours", "major_max_level_theirs",
		"major_whole_ours", "major_whole_theirs", "major_heroes_ours", "major_heroes_theirs", "major_top_share_ours", "major_top_share_theirs", "major_rival_by")
	empty = {k: None for k in keys}
	try:
		worth = lambda stacks: float(army_worth([(int(a), int(n)) for a, n in (stacks or []) if a >= 0 and n > 0], EVAL_EMPIRE))  # noqa: E731
		def max_levels(before=None):  # (ours, the rivals' highest): the running max over the ledgers of days < before
			mine, theirs = 0, 0
			for day in sorted(game.ledgers):
				if before is not None and day >= before:
					break
				for p in game.ledgers[day]["players"]:
					top = max((int(h.get("level", 0)) for h in p.get("heroes", [])), default=0)
					if COLORS[p["color"]] == color:
						mine = max(mine, top)
					else:
						theirs = max(theirs, top)
			return mine, theirs

		levels = dict(zip(("max_level_ours", "max_level_theirs"), max_levels()))
		ours_on = {}
		for day, snapshot in game.ledgers.items():
			mine = [p for p in snapshot["players"] if COLORS[p["color"]] == color]
			ours_on[day] = len(mine[0].get("towns", [])) if mine and mine[0].get("status") != STATUS_LOST else 0
		best = None
		for battle in game.battles.get(color, []):
			side, day = int(battle["side"]), int(battle["day"])
			heroes = battle.get("heroes") or [None, None]
			took = ours_on.get(day, 0) > ours_on.get(day - 1, ours_on.get(day, 0))
			kind = "rival hero" if len(heroes) > 1 and heroes[1 - side] else ("town" if took else None)
			if kind is None:
				continue
			a, b = worth(battle["armies"][side]), worth(battle["armies"][1 - side])
			value = 2 * a * b / (a + b) if a + b > 0 else 0.0
			if best is None or value > best[0]:
				best = (value, battle, kind, a, b)
		if best is None:
			return {**empty, **levels}
		_, battle, kind, a, b = best
		side, day = int(battle["side"]), int(battle["day"])
		heroes = battle.get("heroes") or [None, None]
		at_town = None
		before = [d for d in sorted(game.ledgers) if d < day]
		mine = [p for p in game.ledgers[before[-1]]["players"] if COLORS[p["color"]] == color] if before else []
		ours = [d for d in game.decisions if d.color == color]
		serial = int(battle["serial"])
		if mine and mine[0].get("heroes") and 0 < serial <= len(ours):
			from .records import decode_fields

			hero = min(mine[0]["heroes"], key=lambda h: abs(worth(h.get("army", [])) - a))
			x = decode_fields(ours[serial - 1 : serial], ("h_present", "h_owner", "h_type", "h_pos", "t_present", "t_owner", "t_pos"))
			own = x["h_present"][0, : c.OWN_HEROES] & (x["h_owner"][0, : c.OWN_HEROES] == c.OWNER_SELF) & (x["h_type"][0, : c.OWN_HEROES] == int(hero.get("type", -1)))
			if own.any():
				pos = x["h_pos"][0, int(np.flatnonzero(own)[0])]
				near = [max(abs(int(pos[0]) - int(t[0])), abs(int(pos[1]) - int(t[1]))) for k, t in enumerate(x["t_pos"][0]) if x["t_present"][0, k] and x["t_owner"][0, k] == c.OWNER_SELF and int(t[2]) == int(pos[2])]
				at_town = bool(near) and min(near) <= 1
		level = lambda h: int(h["level"]) if h and "level" in h else None  # noqa: E731
		whole = major_whole(game, color, day, b, kind, worth)
		return {**whole, "major_day": day, "major_kind": kind, "major_ours": round(a, 1), "major_theirs": round(b, 1), "major_level_ours": level(heroes[side]), "major_level_theirs": level(heroes[1 - side] if len(heroes) > 1 else None),
			"major_attacked": side == 0, "major_won": int(battle["winner"]) == side, "major_at_town": at_town, **levels,
			**dict(zip(("major_max_level_ours", "major_max_level_theirs"), max_levels(before=day)))}
	except Exception as error:  # noqa: BLE001
		print(f"campaign eval: the major battle's reading failed: {error!r}", flush=True)
		return empty


def count_waiting(shared, change):
	"""The eval games waiting for memory, in the trainer's supply.Shared (none: no supply, nothing to hold back)."""
	if shared is not None:
		with shared.lock:
			shared.eval_waiting.value += change


class MemoryGuard:
	"""An eval game's memory cap (config.eval_game_gb; play's watch): every supply.NK2_MEMORY_EVERY seconds the game's
	process tree (supply.tree_rss_gb); over the cap, its report into its run directory (memory_trip.txt: the map, the
	process tree, the logs' tails; supply.nk2_trip_report) and the game ended. e5, 2026-11-19 20:12: Nullkiller2's
	ResourceTrader can loop on a trade the server rejects (~350 a second, 2.8 GB in 31 s on a stage A teacher game),
	and an eval seat is the same AI."""

	def __init__(self, cap, spec, map_name):
		self.cap, self.spec, self.map_name, self.over, self.checked = float(cap), spec, map_name, None, time.monotonic()

	def __call__(self, run):
		if self.cap <= 0 or time.monotonic() - self.checked < supply.NK2_MEMORY_EVERY:
			return False
		self.checked = time.monotonic()
		held = supply.tree_rss_gb(run.process.pid)
		if held is None or held <= self.cap:
			return False
		self.over = held
		try:
			supply.nk2_trip_report(run, self.spec, self.map_name, held, self.cap, time.time() - getattr(run, "started", time.time()), name="memory_trip.txt")
		except Exception as error:  # noqa: BLE001
			print(f"campaign eval: the memory trip report failed ({type(error).__name__}: {str(error)[:160]})", flush=True)
		return True


def evaluate(config, server, battle, version, epoch, stop=None, model="current", per_game=None, replicate=0):
	"""Play the evaluation games at once; returns the eval row. server: the campaign model's inference server, model:
	the name it serves the evaluated weights under; battle: the battle learner's actors (actors.ActorPool.eval_settings:
	our battles, greedy, unrecorded); per_game (game, color) -> dict: more of each game's own columns (the move
	scorer's evals: its fallbacks and type mix from the game's records)."""
	started = time.time()
	arms = plan(config)
	reps = [r + int(replicate) for r in replicates(arms)]  # (replicate: the first replicate's index, 0 as before; the scorer's paired arms play replicate k each, e5 2026-11-23)
	games = setups(max(config.eval_games, max(i for i, _ in arms) + 1))
	results = [None] * len(arms)
	memory_out = []  # (games ended over their memory cap: MemoryGuard)
	slots = threading.Semaphore(max(1, config.eval_parallel))
	lock, playing = threading.Lock(), [0]  # (eval games playing now)

	def work(j):
		i, arm = arms[j]
		seed, players, color = games[i]
		with slots:
			# Under the memory floor as the training's games are (supply.memory_allows: the trainer's peak kept free), and
			# first to the memory freed meanwhile (supply.Shared.eval_waiting: no training game starts while one waits)
			# (one eval game always plays while supply.LAST_GAME_GB is available: the memory may be the trainer's, which only
			# games bring back)
			shared = supply.SHARED
			if not memory_allows(playing=playing[0]):
				count_waiting(shared, +1)
				try:
					while not memory_allows(playing=playing[0]) and not (stop is not None and stop.is_set()):
						time.sleep(5)
				finally:
					count_waiting(shared, -1)
			with lock:
				playing[0] += 1
			try:
				play_one(j, i, arm, seed, players, color, reps[j])
			finally:
				with lock:
					playing[0] -= 1

	def play_one(j, i, arm, seed, players, color, replicate=0):  # (j: the game's slot in this evaluation, i: its setup)
		try:
			name = eval_map(seed, players, config)  # (the setup's map, whatever the replicate)
			seed = replicate_seed(seed, replicate)  # (the game's seeds: the setup's for replicate 0)
			# A game the watchdog ended for silence is played again, then left out: it was scored at the last day it reached
			# (as a time limit's is), and at a resume the inference was not ready yet: four games killed in their first
			# minute stood in at day 1-3 (scores 0.28-0.72) and lifted v229's eval from 0.219 to 0.267 (2026-10-31)
			for attempt in range(2):
				guard = MemoryGuard(getattr(config, "eval_game_gb", 3.0), {"key": f"e{j}", "seed": seed, "players": players, "size": config.eval_size, "days": config.eval_days}, name)
				game, info = play(
					server.socket_for(j), name, config.eval_days, seed, max_seconds=config.eval_seconds * time_scale(config.eval_size), battle_ai="BattleAI", game_key=f"e{j}",
					settings=battle.eval_settings(j) + (("ALPHA_MAP_MODEL", model),) + window_settings(config) + tuple(pair for pair in nk2_settings(config) if pair[0] != "ALPHA_MAP_NK2_CHOICE" or arm != "own") + arm_settings(arm), temperature=config.eval_temperature, ours=(color,), stop=stop,
					niceness=config.eval_niceness, watch=guard,
				)
				if guard.over is not None:  # (over its memory cap: left out, counted, its run directory kept; never played again)
					memory_out.append(j)
					print(f"campaign eval: game {j} over its memory cap ({guard.over:.1f} GB > {guard.cap:g} GB): left out of the score, its run directory kept ({info.run_dir})", flush=True)
					return
				if not info.status.startswith(STALLED):
					break
				print(f"campaign eval: game {j} {info.status[:60]}" + (": played again" if not attempt else ": left out"), flush=True)
			if info.status.startswith(STALLED):
				raise RuntimeError(f"stalled twice ({info.status[:100]})")
			results[j] = {**score(game, color, players, config.eval_days), "setup": i, "arm": arm, "replicate": replicate, "seed": seed, "map": name, "color": color, "temperature": config.eval_temperature, "empire": EVAL_EMPIRE_VERSION, "seconds_limit": config.eval_seconds, "status": info.status, "seconds": round(info.seconds, 1), "failures": failure_counts(game.decisions)}
			if per_game is not None:
				try:
					results[j].update(per_game(game, color) or {})
				except Exception as error:  # noqa: BLE001 (a reading: the game is scored all the same)
					print(f"campaign eval: game {j}'s own columns not read ({type(error).__name__}: {str(error)[:200]})", flush=True)
			if info.status.startswith("stopped at day") or "exit code 0" in info.status:
				shutil.rmtree(info.run_dir, ignore_errors=True)  # (a failed game's logs are kept)
		except Exception as error:  # left out of the score, counted
			print(f"campaign eval: game {j} failed: {str(error)[:300]}", flush=True)

	threads = [threading.Thread(target=work, args=(j,), daemon=True) for j in range(len(arms))]
	for thread in threads:
		thread.start()
	for thread in threads:
		thread.join()
	if stop is not None and stop.is_set():
		# Cut by the run's stop: no row (as the battle evals). Eval 53 of joint7 (2026-11-01 15:37 CST, a restart) scored
		# its 48 games "stopped: training is over" as eliminated: 0.000, and the teacher's weight went 16.4 -> 19 by it
		print(f"campaign eval: stopped with the run after {time.time() - started:.0f}s: no row", flush=True)
		return None
	played = [r for r in results if r is not None]
	if memory_out:
		print(f"campaign eval: {len(memory_out)} game{'s' if len(memory_out) > 1 else ''} over the memory cap left out of the score (games {', '.join(str(j) for j in sorted(memory_out))}); the score is the other {len(played)} games'", flush=True)
	mean = lambda values: float(np.mean(values)) if len(values) else float("nan")  # noqa: E731
	scores = [r["score"] for r in played]
	row = {
		"version": version,
		"epoch": epoch,
		"games": len(played),
		"score": mean(scores),
		"score_se": float(np.std(scores, ddof=1) / np.sqrt(len(scores))) if len(scores) > 1 else float("nan"),
		**{f"score_{n}p": mean([r["score"] for r in played if r["players"] == n]) for n in (2, 3, 4)},
		**{key: mean([r[key] for r in played]) for key in ("score_d28", "share", "phi", "phi_nullkiller", "heroes", "heroes_nullkiller")},
		"eliminated": sum(r["eliminated"] for r in played),
		"won": sum(r["won"] for r in played),
		"short": sum(r["short"] for r in played),
		"ai_errors": sum(r["ai_errors"] for r in played),
		"failed": len(arms) - len(played),
		"memory_out": len(memory_out),  # (of the failed: over the memory cap; not an eval.csv column, the line above says it)
		"seconds": time.time() - started,
		**{f"failure_{k}": v for k, v in failure_modes(counts={k: tuple(sum(r["failures"][k][j] for r in played) for j in (0, 1)) for k in FAILURES}).items()},
		"per_game": played,  # (eval_games.jsonl)
	}
	if arms[0][1] == "own":  # (a split evaluation)
		row.update(split_row(played))
	scored = [r for r in played if r.get("arm") == "own"] if arms[0][1] == "own" else played
	live = live_games(scored)  # (spec M: beside the score over every setup, the setups whose OUR seat is not walled in; not eval.csv columns: its header unchanged)
	row["games_live"], row["score_live"], row["eliminated_live"] = len(live), mean([r["score"] for r in live]), sum(bool(r["eliminated"]) for r in live)
	return row


def split_row(played):
	"""A split evaluation's columns from its games: each arm's score (its standard error, day 28's), eliminations, wins,
	our Φ in OWN; the FOLLOW arm minus OWN, setup by setup; the old score columns empty (SHOWN_ONLY)."""
	mean = lambda values: float(np.mean(values)) if len(values) else float("nan")  # noqa: E731
	se = lambda values: float(np.std(values, ddof=1) / np.sqrt(len(values))) if len(values) > 1 else float("nan")  # noqa: E731
	out = {key: "" for key in SHOWN_ONLY}
	for arm, name in (("own", "own"), ("shown", "follow")):
		games = [r for r in played if r["arm"] == arm]
		scores = [r["score"] for r in games]
		out.update({f"score_{name}_d{d}": mean([r[f"score_d{d}"] for r in games if f"score_d{d}" in r]) for d in (7, 14)})  # (not in COLUMNS: eval.csv's header as it was; charted apart)
		out.update({f"games_{name}": len(games), f"score_{name}": mean(scores), f"score_{name}_se": se(scores), f"score_{name}_d28": mean([r["score_d28"] for r in games]),
			f"eliminated_{name}": sum(r["eliminated"] for r in games), f"won_{name}": sum(r["won"] for r in games)})
		idle = [r["failures"]["idle_movement"] for r in games if "failures" in r]
		out[f"idle_movement_{name}"] = sum(h for h, _ in idle) / sum(t for _, t in idle) if sum(t for _, t in idle) else float("nan")
	out["phi_own"] = mean([r["phi"] for r in played if r["arm"] == "own"])
	own_all = {}
	for r in played:  # (a setup's OWN score: the mean of its replicates, config.eval_own_replicates)
		if r["arm"] == "own":
			own_all.setdefault(r["setup"], []).append(r["score"])
	own = {i: float(np.mean(v)) for i, v in own_all.items()}
	diff = [r["score"] - own[r["setup"]] for r in played if r["arm"] == "shown" and r["setup"] in own]
	out["follow_minus_own"], out["follow_minus_own_se"] = mean(diff), se(diff)
	return out


from .tb_filter import SET_CHARTS  # noqa: E402,F401 (the names set_charts writes)


def set_of(games):
	"""The named set (EVAL_SETS) an evaluation's OWN games are exactly, or None."""
	own = tuple(sorted({g["setup"] for g in games if g.get("arm") == "own" and "setup" in g}))
	return next((name for name, chosen in EVAL_SETS.items() if own == tuple(sorted(chosen))), None)


def set_charts(games, chosen):
	"""SET_CHARTS' values of an evaluation's OWN games on the setups `chosen` (an earlier, larger evaluation's recomputed
	on a set's: its per-game records), or None when it lacks any of them."""
	own = {}
	for g in games:  # (every replicate of a setup: config.eval_own_replicates)
		if g.get("arm") == "own" and "setup" in g:
			own.setdefault(g["setup"], []).append(g)
	if not all(i in own for i in chosen):
		return None
	picked = [g for i in chosen for g in own[i]]
	scores = [float(g["score"]) for g in picked]
	out = {"score_own": float(np.mean(scores)), "score_own_se": float(np.std(scores, ddof=1) / np.sqrt(len(scores))),
		"score_own_d28": float(np.mean([g["score_d28"] for g in picked])), "eliminated_own": sum(bool(g["eliminated"]) for g in picked), "won_own": sum(bool(g["won"]) for g in picked)}
	for d in (7, 14):  # (games played before 2026-11-24 have none: no point)
		if all(f"score_d{d}" in g for g in picked):
			out[f"score_own_d{d}"] = float(np.mean([g[f"score_d{d}"] for g in picked]))
	for key in ("max_level_ours", "max_level_theirs", "major_won"):
		values = [float(g[key]) for g in picked if isinstance(g.get(key), (int, float, bool)) and g.get(key) == g.get(key)]
		if values:
			out[key] = sum(values) / len(values)
	return out


def write_set_charts(writer, row, earlier):
	"""A named set's evaluation (set_of) charted as campaign_eval_<set>/<chart>: the first one on the set first writes
	every earlier same-measure evaluation that played all its setups (the 48-setup ones), recomputed on them, at their
	versions; the old campaign_eval/ charts take none of its points (one basis a line)."""
	name = set_of(row.get("per_game", []))
	if name is None:
		return False
	chosen = EVAL_SETS[name]
	points = []
	if not any(set_of(games) == name for games in earlier):  # (the switch: the line's history from the evaluations that cover the set)
		for games in earlier:
			values = set_charts(games, chosen)
			if values is not None:
				points.append((int(games[0]["version"]), values))
	points.append((int(row["version"]), set_charts(row["per_game"], chosen)))
	for version, values in sorted(points, key=lambda p: p[0]):
		for key, value in values.items():
			writer.add_scalar(f"campaign_eval_{name}/{key}", value, version)
	return True


def paired(games, earlier):
	"""(mean, standard error) of this eval's score minus an earlier one's, game by game on the same setups (nan when
	fewer than 2 games match)."""
	before = {(g.get("seed"), g["map"], g["color"], g.get("arm", "shown")): g["score"] for g in earlier}
	diff = [g["score"] - before[key] for g in games if (key := (g.get("seed"), g["map"], g["color"], g.get("arm", "shown"))) in before]
	if len(diff) < 2:
		return float("nan"), float("nan")
	return float(np.mean(diff)), float(np.std(diff, ddof=1) / np.sqrt(len(diff)))


def earlier_evals(path):
	"""{eval: [game results]} of the evals already in eval_games.jsonl, in order: each eval by its number (lines from
	before it had one: by version; two evals at one version, after a resume, are two evals: 2026-10-28 review)."""
	evals = {}
	if path.exists():
		for line in path.read_text().splitlines():
			if line.strip():
				game = json.loads(line)
				evals.setdefault(game.get("eval", f"version {game['version']}"), []).append(game)
	return evals


def log(row, path, writer=None):
	"""Append the row to path (eval.csv) and each game's results to eval_games.jsonl next to it; first its paired
	differences with the previous eval and the first (vs_previous, vs_first)."""
	# (only evals that measure the same thing: another temperature's own sampling, or another version of Φ, whose shares
	# are the score, is another measure, not a change)
	measure = lambda game: (game.get("temperature", 1.0), game.get("empire", 1), game.get("seconds_limit", 240))  # noqa: E731 (a time limit that cuts games short scores them early)
	same = lambda games: measure(games[0]) == measure(row["per_game"][0]) if games and row.get("per_game") else False  # noqa: E731
	everything = list(earlier_evals(path.with_name("eval_games.jsonl")).values())
	evals = [games for games in everything if same(games)]
	split = any(g.get("arm") == "own" for g in row.get("per_game", []))  # (a split evaluation: an OWN arm among its games)
	if not split:
		row["vs_previous"], row["vs_previous_se"] = paired(row.get("per_game", []), evals[-1]) if evals else (float("nan"), float("nan"))
		row["vs_first"], row["vs_first_se"] = paired(row.get("per_game", []), evals[0]) if evals else (float("nan"), float("nan"))
	else:  # (OWN against the last evaluation that had an OWN arm)
		owned = [games for games in evals if any(g.get("arm") == "own" for g in games)]
		ours = [g for g in row.get("per_game", []) if g.get("arm") == "own"]
		row["own_vs_previous"], row["own_vs_previous_se"] = paired(ours, owned[-1]) if owned else (float("nan"), float("nan"))
	with path.with_name("eval_games.jsonl").open("a") as f:
		for game in row.get("per_game", []):
			f.write(json.dumps({"eval": len(everything) + 1, "version": row["version"], **game}) + "\n")
	new = not path.exists()
	with path.open("a", newline="") as f:
		if new:
			csv.writer(f).writerow(COLUMNS)
		csv.writer(f).writerow([round(row[k], 5) if isinstance(row.get(k, ""), float) else row.get(k, "") for k in COLUMNS])
	if writer is not None:
		on_set = write_set_charts(writer, row, evals)  # (a named set's: its own charts, the old ones without its points)
		for key in ("score_own_d7", "score_own_d14", "score_live", "eliminated_live"):  # (outside COLUMNS: the csv's header unchanged)
			if isinstance(row.get(key), float) and row[key] == row[key]:
				writer.add_scalar(f"campaign_eval/{key}", row[key], row["version"])
		for key in COLUMNS[2:]:
			if not on_set and isinstance(row.get(key), (int, float)) and row[key] == row[key]:
				writer.add_scalar(f"campaign_eval/{key}", row[key], row["version"])
		# TensorBoard's eval tab: the top-level scores only, eval/battle beside this (battle_model/train.py EVAL_TAB);
		# self-play training never shows there. Our own policy's score (eval_score: OWN's in a split evaluation)
		writer.add_scalar("eval/campaign", eval_score(row), row["version"])
		# (the tracked set's per-game means: the highest levels, ours and the rivals', and the major battle won)
		for key in ("max_level_ours", "max_level_theirs", "major_won"):
			values = [float(game[key]) for game in row.get("per_game", []) if isinstance(game.get(key), (int, float, bool)) and game.get(key) == game.get(key)]
			if values and not on_set:
				writer.add_scalar(f"campaign_eval/{key}", sum(values) / len(values), row["version"])
		if split:
			writer.add_scalar("eval/campaign_follow", row["score_follow"], row["version"])
		writer.flush()
	if split:
		print(
			f"campaign eval {row['version']:4d}  OWN (its choice hidden) {row['score_own']:.3f} ± {row['score_own_se']:.3f} on {row['games_own']} games (day 7: {row.get('score_own_d7', float('nan')):.3f}, day 14: {row.get('score_own_d14', float('nan')):.3f}, day 28: {row['score_own_d28']:.3f}), eliminated {row['eliminated_own']}, won {row['won_own']}"
			f"  FOLLOW (shown) {row['score_follow']:.3f} ± {row['score_follow_se']:.3f} on {row['games_follow']}, eliminated {row['eliminated_follow']}, won {row['won_follow']}"
			f"  follow - own on the same setups {row['follow_minus_own']:+.3f} ± {row['follow_minus_own_se']:.3f}  OWN vs the previous OWN {row['own_vs_previous']:+.3f} ± {row['own_vs_previous_se']:.3f}"
			f"  live seats {row.get('score_live', float('nan')):.3f} on {row.get('games_live', 0)}, eliminated {row.get('eliminated_live', 0)}"
			f"  short {row['short']}  failed {row['failed']}  {row['seconds']:.0f}s",
			flush=True,
		)
		return
	print(
		f"campaign eval {row['version']:4d}  SCORE {row['score']:.3f} ± {row['score_se']:.3f} (1 = an average player; Nullkiller2 elsewhere; day 28: {row['score_d28']:.3f})"
		f"  paired: vs the previous eval {row['vs_previous']:+.3f} ± {row['vs_previous_se']:.3f}, vs the first {row['vs_first']:+.3f} ± {row['vs_first_se']:.3f}"
		f"  Φ ours {row['phi']:.0f} vs Nullkiller2 {row['phi_nullkiller']:.0f}  heroes {row['heroes']:.2f} vs {row['heroes_nullkiller']:.2f}"
		f"  eliminated {row['eliminated']}  live seats {row.get('score_live', float('nan')):.3f} on {row.get('games_live', 0)}, eliminated {row.get('eliminated_live', 0)}  short {row['short']}  failed {row['failed']}  {row['seconds']:.0f}s",
		flush=True,
	)
