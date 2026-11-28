"""The critic's Nullkiller2 games as a stream (the user, 2026-11-19: "there shouldn't be a pool at all! the IterableDataset
should hold code to make them on the fly" ... "each game should only be used once"). supply.Games' kind "nk2" plays an
all-Nullkiller2 game (AlphaTeacherAI records every seat's requests as our decisions), slims it (slim) and checks its
decision-history inputs (history_problem) where it played, here or on a remote slot; the learner labels it at its own
empire (critic_store.game_groups: one game-day a group) and puts its groups into an NK2Stream, which hands each group out
exactly once (take: a group leaves the buffer as it is taken; a buffer under its floor gives a short take, never a repeat).
The first heldout_games games are set aside, never trained on, sampled once to heldout_rows trained rows and saved, so a
restart reads the same held-out (its chart one line on one basis)."""
import os
import pickle
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np

from . import constants as c
from .records import PARTNER

SLIM_PER_DAY = 2  # decisions kept a player-day, drawn uniformly (the pool's slim_nk2b rule: heroes with movement spent)
# The history gate (2026-11-18: 102 games from an old AlphaMapAI build had every decision-history input at its default and
# poisoned the critic; b1_work/j9/check_slim.py): these must vary within a game, these must not be -1 on every row, and
# every listed column sits inside the ranges our own rows and the pool's showed
MUST_VARY = ("g_last_index", "g_decisions_today")  # (not g_kind: a game can hold turn decisions only)
NOT_ALL_EMPTY = ("g_last_changed", "g_last_type")  # (never -1 on every row; constant 1 is a real game's)
RANGES = {
	"g_last_changed": (-1, 1), "g_last_type": (-1, 20), "g_last_index": (-1, 20000), "g_decisions_today": (0, 300),
	"g_kind": (0, 10), "t_built_today": (0, 1), "x_heroes": (0, 16), "x_take_creature": (-1, 400),
}
MIN_DECISIONS = 20


def partner_pairs(decisions):
	"""The pairs [(s, s')] of a game whose client kept each drawn TURN record's next (RECORD_PARTNER): s a TURN record,
	s' the same player's next TURN record in the game's order with nothing of that player's turn between, and its true
	next: that day's next (today + 1: the recorder counts every matched TURN record, kept or not), or flagged a partner
	and the next day's first (today 0). A partner whose kept record was replaced later in its day pairs with nothing."""
	out, last = [], {}
	for i, d in enumerate(decisions):
		if d.kind != c.DecisionKind.TURN:
			continue
		j = last.get(d.color)
		if j is not None:
			s = decisions[j]
			if (d.day == s.day and d.today == s.today + 1) or (d.day == s.day + 1 and d.today == 0 and d.flags & PARTNER):
				out.append((j, i))
		last[d.color] = i
	return out


def slim(game, rng, pairs=False):
	"""The game with its decisions cut to SLIM_PER_DAY drawn uniformly from each player-day's (one where the day has one),
	in the game's order; its ledgers (the labels) and everything else as they were. rng: a random.Random. pairs
	(campaign.stage "scorer", the move scorer's step 1.2; e5 for the user, 2026-11-22): each drawn TURN decision keeps
	the same player's next TURN decision as well (that day's, else its first of the next day), the scorer's s and s'
	(critic_store.pair_groups); the draw itself as without (the same rng calls)."""
	if pairs and any(d.flags & PARTNER for d in game.decisions):  # (the client's draw kept each record's next: ALPHA_MAP_TEACHER_PAIRS; nothing drawn again here)
		game.pair_next = partner_pairs(game.decisions)
		return game
	days = {}
	for d in game.decisions:
		days.setdefault((d.color, d.day), []).append(d)
	picked = {id(d) for group in days.values() for d in rng.sample(group, min(SLIM_PER_DAY, len(group)))}
	if pairs:
		following, nxt = {}, {}
		for d in reversed(game.decisions):  # (each decision's same-player next TURN decision, in the game's order)
			nxt[id(d)] = following.get(d.color)
			if d.kind == c.DecisionKind.TURN:
				following[d.color] = d
		drawn = [d for d in game.decisions if id(d) in picked and d.kind == c.DecisionKind.TURN and nxt[id(d)] is not None]
		picked |= {id(nxt[id(d)]) for d in drawn}
		pairs_kept = [(d, nxt[id(d)]) for d in drawn]
	game.decisions = [d for d in game.decisions if id(d) in picked]
	if pairs:  # (the pairs as indices into the slimmed decisions: a decision and its true next, whatever lies between)
		at = {id(d): i for i, d in enumerate(game.decisions)}
		game.pair_next = [(at[id(a)], at[id(b)]) for a, b in pairs_kept]
	if hasattr(game, "all_decisions"):
		game.all_decisions = game.decisions
	return game


def history_problem(game):
	"""Why a game's decision-history inputs cannot be trusted (the reason), or None. Decodes only the columns it reads."""
	from .records import decode_fields

	if len(game.decisions) < MIN_DECISIONS:
		return f"only {len(game.decisions)} decisions"
	x = decode_fields(game.decisions, tuple(sorted(set(MUST_VARY) | set(NOT_ALL_EMPTY) | set(RANGES))))
	for name in MUST_VARY:
		if float(np.asarray(x[name], dtype=np.float64).std()) == 0.0:
			return f"{name} constant ({float(np.asarray(x[name]).ravel()[0]):g})"
	for name in NOT_ALL_EMPTY:
		if bool((np.asarray(x[name], dtype=np.float64) == -1).all()):
			return f"{name} empty (-1) on every row"
	for name, (low, high) in RANGES.items():
		v = np.asarray(x[name], dtype=np.float64)
		if v.size and (v.min() < low or v.max() > high):
			return f"{name} outside [{low}, {high}] ({v.min():g}..{v.max():g})"
	return None


# (config.nk2_buffer_carry) set by joint.py's SIGINT / SIGTERM handler: a planned stop, after which the NK2 buffer may be
# carried over the restart. Never after a crash: a record that crashed the trainer would come back at every restart
PLANNED_STOP = threading.Event()
CARRY_FILE = "nk2_buffer_carry.pkl"  # (in the run's campaign folder)


class NK2Stream:
	"""The learner's NK2 games, in memory: put(key, groups) a labelled game as it arrives (the first heldout_games into
	the held-out, the rest into the buffer), take(rows) whole groups drawn at random until rows trained rows, each removed
	from the buffer as it is taken. Thread-safe (the supply's thread puts, the update takes)."""

	def __init__(self, heldout_games=150, heldout_rows=5000, floor_games=125, heldout_path=None, seed=None, daily_heldout_path=None):
		self.heldout_games, self.heldout_rows, self.floor_games = int(heldout_games), int(heldout_rows), int(floor_games)
		self.heldout_path = Path(heldout_path) if heldout_path else None
		self.rng = np.random.default_rng(seed)
		self.lock = threading.Lock()
		self.buffer, self.in_buffer = [], Counter()  # groups; groups of each game still in the buffer
		self.buffer_rows = 0  # (the buffer's trained rows: room_rows)
		self.pending, self.heldout = {}, None  # the held-out's games while it fills; its groups once fixed
		self.games_seen, self.group_counts = 0, []  # (games put; groups a game, for the floor in groups)
		self.counts = Counter()  # since the last reading: games in, dropped by the history check, held out
		self.read_at = time.time()
		self.last = {}
		if self.heldout_path is not None and self.heldout_path.exists():  # (a restart: the same held-out, never drawn again)
			with open(self.heldout_path, "rb") as f:
				self.heldout = pickle.load(f)
		elif self.heldout_games <= 0:  # (none wanted: every game to the buffer)
			self.heldout = []
		# A second held-out for the critic's daily heads (config.critic_days; e5 2026-11-19 20:33): the first held-out kept
		# as it is for the 2/5/7/end series, this one from the next heldout_games games, with their daily labels
		self.daily_heldout_path = Path(daily_heldout_path) if daily_heldout_path else None
		self.daily_pending, self.daily_heldout = {}, None
		if self.daily_heldout_path is None or self.heldout_games <= 0:
			self.daily_heldout = []
		elif self.daily_heldout_path.exists():
			with open(self.daily_heldout_path, "rb") as f:
				self.daily_heldout = pickle.load(f)

	def put(self, key, groups):
		"""A labelled game's groups (critic_store.game_groups'): the held-out's while it fills, else the buffer's."""
		with self.lock:
			self.games_seen += 1
			self.group_counts = (self.group_counts + [len(groups)])[-200:]
			if self.heldout is None:
				self.pending[key] = groups
				self.counts["held_out"] += 1
				if len(self.pending) >= self.heldout_games:
					self._fix_heldout()
				return
			if self.daily_heldout is None:
				self.daily_pending[key] = groups
				self.counts["held_out"] += 1
				if len(self.daily_pending) >= self.heldout_games:
					self.daily_heldout, self.daily_pending = self._draw(self.daily_pending, self.daily_heldout_path), {}
				return
			self.buffer.extend(groups)
			self.buffer_rows += sum(int(g["trained"]) for g in groups)
			self.in_buffer[key] += len(groups)
			self.counts["games_in"] += 1

	def save_buffer(self, path, version):
		"""(config.nk2_buffer_carry; the user, 2026-11-20: NK2 games only, never our own) the buffer's games-days written
		to `path` whole or not at all (a .tmp renamed): what a planned stop leaves untrained, for the next start to take
		once. (games, groups) written."""
		path = Path(path)
		with self.lock:
			state = {"buffer": list(self.buffer), "in_buffer": dict(self.in_buffer), "buffer_rows": int(self.buffer_rows), "group_counts": list(self.group_counts),
				"version": int(version), "written": time.time()}
		tmp = path.with_name(path.name + ".tmp")
		with open(tmp, "wb") as f:
			pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
		os.replace(tmp, path)
		return len(state["in_buffer"]), len(state["buffer"])

	def load_buffer(self, path):
		"""The carried buffer back, AT MOST ONCE: the file is renamed (claimed) before it is read, so a crash from then on
		loses its games and never replays them; it is deleted once read. None without a file, else (games, groups, the
		version it followed)."""
		path = Path(path)
		if not path.exists():
			return None
		claimed = path.with_name(f"{path.name}.read-{time.time_ns()}")
		os.replace(path, claimed)
		try:
			with open(claimed, "rb") as f:
				state = pickle.load(f)
		finally:
			claimed.unlink(missing_ok=True)
		with self.lock:
			self.buffer.extend(state["buffer"])
			self.buffer_rows += int(state["buffer_rows"])
			self.in_buffer.update(state["in_buffer"])
			self.group_counts = (list(state["group_counts"]) + self.group_counts)[-200:]
		return len(state["in_buffer"]), len(state["buffer"]), int(state.get("version", -1))

	def over_memory(self, message):
		"""A game ended over its memory cap (supply.Runner.nk2; counted, never trained on)."""
		with self.lock:
			self.counts["over_memory"] += 1
			self.last["over_memory_message"] = str(message)[:200]

	def dropped(self, reason):
		"""A game the history check refused (counted, never trained on)."""
		with self.lock:
			self.counts["dropped"] += 1
			self.last["dropped_reason"] = str(reason)[:120]
			self.window_reasons = (getattr(self, "window_reasons", []) + [str(reason)[:160]])[-10:]  # (since the last reading: the stream line says them, e5 2026-11-20)

	def _fix_heldout(self):
		"""The held-out from the pending games: whole groups drawn until heldout_rows trained rows, saved (whole or not at
		all) so a restart reads it as it is."""
		self.heldout, self.pending = self._draw(self.pending, self.heldout_path), {}

	def heldout_from_buffer(self):
		"""(the move scorer's phase 2, 2026-11-22: a carried buffer over the cap starts no game, and a held-out that waits
		for new games never fills) the held-out from the buffer's own games: heldout_games whole games' groups, taken out of
		the buffer (never trained on), drawn to heldout_rows as a filled one is; the number of games used, 0 with none."""
		with self.lock:
			if self.heldout is not None or not self.buffer:
				return 0
			by_game = {}
			for g in self.buffer:
				by_game.setdefault(g["game"], []).append(g)
			chosen = list(by_game)[: self.heldout_games]
			taken = {k: by_game[k] for k in chosen}
			keep = set(chosen)
			self.buffer = [g for g in self.buffer if g["game"] not in keep]
			self.buffer_rows = sum(g["trained"] for g in self.buffer)
			for k in chosen:
				self.in_buffer.pop(k, None)
			self.heldout = self._draw(taken, self.heldout_path)
			return len(chosen)

	def _draw(self, pending, path):
		"""Whole groups of the pending games drawn until heldout_rows trained rows, saved to path (whole or not at all)."""
		every = [g for groups in pending.values() for g in groups]
		chosen, rows = [], 0
		for i in self.rng.permutation(len(every)):
			if rows >= self.heldout_rows:
				break
			chosen.append(every[i])
			rows += every[i]["trained"]
		if path is not None:
			part = path.with_suffix(".part")
			with open(part, "wb") as f:
				pickle.dump(chosen, f, protocol=pickle.HIGHEST_PROTOCOL)
			part.rename(path)
		return chosen

	def room_rows(self):
		"""About the trained rows a take may have now: the buffer's above its floor (floor_games' groups at the mean
		groups a game, each at the buffer's mean trained rows a group)."""
		with self.lock:
			if not self.buffer:
				return 0
			per_game = float(np.mean(self.group_counts)) if self.group_counts else 0.0
			room = len(self.buffer) - int(round(self.floor_games * per_game))
			return int(max(0, room) * self.buffer_rows / len(self.buffer))

	def buffer_games(self):
		"""Distinct games with a group still in the buffer (a game partly taken counts whole)."""
		with self.lock:
			return len(self.in_buffer)

	def buffer_size(self):
		"""The buffer in games: its groups over the mean groups a game (the floor's and the cap's unit: a game partly taken
		counts as the part left, so the cap can never hold the buffer where the floor leaves no whole take)."""
		with self.lock:
			return self._size()

	def _size(self):
		per_game = float(np.mean(self.group_counts)) if self.group_counts else 0.0
		return len(self.buffer) / per_game if per_game > 0 else 0.0

	def take(self, rows, keep_floor=True):
		"""Whole groups drawn uniformly from the buffer until `rows` trained rows (a group's own drawn rows), each removed
		as it is taken: a group is served once and never again. keep_floor: at most what leaves floor_games' groups in
		the buffer (a starved buffer gives a short take, never a repeat)."""
		with self.lock:
			before = round(self._size(), 1)
			per_game = float(np.mean(self.group_counts)) if self.group_counts else 0.0
			room = len(self.buffer) - (int(round(self.floor_games * per_game)) if keep_floor else 0)
			chosen, taken, keep = [], 0, np.ones(len(self.buffer), dtype=bool)
			if room > 0 and rows > 0:
				for i in self.rng.permutation(len(self.buffer)):
					if taken >= rows or len(chosen) >= room:
						break
					chosen.append(self.buffer[i])
					keep[i] = False
					taken += self.buffer[i]["trained"]
			self.buffer_rows -= taken
			for g in chosen:
				self.in_buffer[g["game"]] -= 1
				if self.in_buffer[g["game"]] <= 0:
					del self.in_buffer[g["game"]]
			self.buffer = [g for g, k in zip(self.buffer, keep) if k]
			self.last.update(buffer_games_before=before, buffer_games_after=round(self._size(), 1), rows_taken=taken, rows_wanted=int(rows), groups_taken=len(chosen))
			return chosen

	def take_games(self, rows, keep_floor=True):
		"""(config.critic_whole_games, e5 for the user 2026-11-24 16:29: a game in exactly one critic step) whole GAMES drawn
		uniformly from the buffer, every group of each, until `rows` trained rows; each removed as taken (served once).
		keep_floor: at most what leaves floor_games games in the buffer."""
		with self.lock:
			before = round(self._size(), 1)
			by_game = {}
			for i, g in enumerate(self.buffer):
				by_game.setdefault(g["game"], []).append(i)
			games = list(by_game)
			room = len(games) - (int(self.floor_games) if keep_floor else 0)
			chosen, taken, keep = [], 0, np.ones(len(self.buffer), dtype=bool)
			if room > 0 and rows > 0:
				for j in self.rng.permutation(len(games)):
					if taken >= rows or len({g["game"] for g in chosen}) >= room:
						break
					for i in by_game[games[j]]:
						chosen.append(self.buffer[i])
						keep[i] = False
						taken += self.buffer[i]["trained"]
			self.buffer_rows -= taken
			for g in chosen:
				self.in_buffer[g["game"]] -= 1
				if self.in_buffer[g["game"]] <= 0:
					del self.in_buffer[g["game"]]
			self.buffer = [g for g, k in zip(self.buffer, keep) if k]
			self.last.update(buffer_games_before=before, buffer_games_after=round(self._size(), 1), rows_taken=taken, rows_wanted=int(rows), groups_taken=len(chosen))
			return chosen

	def reading(self):
		"""The stream since the last reading (the log line's and the charts'): games in, dropped by the history check,
		held out, games a minute, the buffer before and after the last take, its rows taken and wanted; then reset."""
		with self.lock:
			now = time.time()
			minutes = max((now - self.read_at) / 60.0, 1e-6)
			out = {
				"nk2_games_in": self.counts["games_in"], "nk2_dropped": self.counts["dropped"], "nk2_over_memory": self.counts["over_memory"], "nk2_held_out": self.counts["held_out"],
				"nk2_games_per_minute": (self.counts["games_in"] + self.counts["held_out"] + self.counts["dropped"]) / minutes,
				"nk2_buffer_before": self.last.get("buffer_games_before", round(self._size(), 1)), "nk2_buffer_after": self.last.get("buffer_games_after", round(self._size(), 1)),
				"nk2_rows_taken": self.last.get("rows_taken", 0), "nk2_rows_wanted": self.last.get("rows_wanted", 0),
				"nk2_heldout_ready": self.heldout is not None, "nk2_heldout_games_pending": len(self.pending),
			}
			self.counts, self.read_at = Counter(), now
			self.reasons_read, self.window_reasons = getattr(self, "window_reasons", []), []  # (the reading's drops, their reasons: not charted)
			return out
