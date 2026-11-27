"""Games of the campaign model: a random map from VCMI's generator (water and the underground on), every player
AlphaMapAI asking the inference server (family "campaign"), or (an evaluation) some players Nullkiller2; battles
played by a battle AI (retreats and surrenders are the battle AI's decisions, not the campaign model's). The AIs stop
at a day cap and the game is killed as soon as each of our players still in it has sent its last records;
scripts/headless.sh caps its time and disk.

	.venv/bin/python -m campaign_model.play --days 5 --seed 1
"""
import argparse
import json
import os
import random
import socket
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from battle_model import play as battle_play

from . import constants as c
from .records import collect

ROOT = battle_play.ROOT
USER_DIR = battle_play.USER_DIR
MAP_DIR = "Maps/alpha_random"
COLORS = ("RED", "BLUE", "TAN", "GREEN", "ORANGE", "PURPLE", "TEAL", "PINK")
STATUS_INGAME = 0


@dataclass
class GameInfo:
	map_name: str
	template: str
	seconds: float
	status: str  # how the game ended
	run_dir: str
	run_mb: float  # the run directory (logs) on disk
	host: str = ""  # the machine that played it (socket.gethostname(); "" in a GameInfo from before the field, 2026-11-14)


def cpu_list(text):
	"""A CPU list ("2-23", "0,1", "4-7,10") as its CPUs in order; [] for ""."""
	cpus = []
	for part in str(text or "").replace(" ", "").split(","):
		if not part:
			continue
		if "-" in part:
			lo, hi = part.split("-", 1)
			cpus += list(range(int(lo), int(hi) + 1))
		else:
			cpus.append(int(part))
	return cpus


def client_cpu_settings(config, slot):
	"""(config.nk2_client_cpus) a slot's client kept on one CPU of the list (the slot's, round), as a game's environment."""
	cpus = cpu_list(getattr(config, "nk2_client_cpus", ""))
	return (("ALPHA_CLIENT_CPUS", str(cpus[slot % len(cpus)])),) if cpus else ()


def teacher_keep_settings(config, seed):
	"""(config.nk2_teacher_keep) the teacher client's draw of r records a player-day as a game's environment: r, the
	draw's seed (the game's: each player's own stream in the client) and the shadow test's switch; () with r 0."""
	r = int(getattr(config, "nk2_teacher_keep", 0) or 0)
	if r <= 0:
		return ()
	return (("ALPHA_MAP_TEACHER_KEEP", str(r)), ("ALPHA_MAP_TEACHER_SEED", str(int(seed) * 7919 + 23)), ("ALPHA_MAP_TEACHER_SHADOW", "1" if getattr(config, "nk2_teacher_shadow", False) else "0"),
		("ALPHA_MAP_TEACHER_LIGHT", "1" if getattr(config, "nk2_teacher_light", False) else "0"),
		("ALPHA_MAP_TEACHER_PAIRS", "1" if getattr(config, "stage", "joint") == "scorer" else "0"))  # (the move scorer: each kept TURN record with its next, RECORD_PARTNER)


def nk2_settings(config, seed=None):
	"""Schema 19's switch as a game's environment (a tuple of pairs, for play's settings): Nullkiller2's view as the
	model's inputs (config.nk2_inputs) with its gather advice (ALPHA_MAP_GATHER_ADVICE); a training game (its seed given) goes without it at config.nk2_input_dropout,
	drawn from its seed (the same game the same way on every machine). With its view on, whether its own choice is
	among it (ALPHA_MAP_NK2_CHOICE): a training game hides it at 1 - config.nk2_choice_games, drawn from its seed apart
	(another stream than the dropout's); an evaluation (seed None) shows it. The game's environment: every player of a
	game alike."""
	import random

	on = config.nk2_inputs and (seed is None or random.Random(int(seed) * 7919 + 19).random() >= config.nk2_input_dropout)
	if not on:
		return (("ALPHA_MAP_NK2_INPUTS", "0"),)
	shown = seed is None or random.Random(int(seed) * 7907 + 59).random() < getattr(config, "nk2_choice_games", 1.0)
	# (with its view as inputs its gather advice too, whatever nk2_gather_weight: without it its visit again of a town
	# matches none of our entries, and its army gathering never reaches the inputs)
	return (("ALPHA_MAP_NK2_INPUTS", "1"), ("ALPHA_MAP_GATHER_ADVICE", "1"), ("ALPHA_MAP_NK2_CHOICE", "1" if shown else "0"))


def choice_hidden(game):
	"""Whether a game was played with Nullkiller2's own choice hidden from the inputs (ALPHA_MAP_NK2_CHOICE=0: its players'
	summaries' advice "choice_shown" 0); False when any shows it, or none says (a game from before the switch, or
	without the inputs)."""
	said = [summary.get("advice", {}).get("choice_shown") for summary in (game.done or {}).values() if isinstance(summary, dict)]
	said = [value for value in said if value is not None]
	return bool(said) and not any(said)


def window_settings(config):
	"""Schema 17's switches as a game's environment (a tuple of pairs, for play's settings): the further windows a hero
	may have and whether the entrances with no exit seen are flagged (config.further_windows, config.unseen_exits;
	Encoder.cpp reads them once a game). Every game of a run gets the same: a model taught with one and judged with the
	other would see inputs it never trained on."""
	return (("ALPHA_MAP_FURTHER_WINDOWS", str(int(config.further_windows))), ("ALPHA_MAP_UNSEEN_EXITS", "1" if config.unseen_exits else "0"),
		("ALPHA_MAP_EXCHANGE_ACTIONS", str(int(getattr(config, "exchange_actions", 8)))),  # (the fresh run's one action a meeting: 1; 8 as before)
		("ALPHA_MAP_TAKE_MORALE", f"{float(getattr(config, 'take_morale', 1.0)):g}"),  # (the fresh run's morale at half in TAKE_BEST: 0.5; 1 as before)
		("ALPHA_MAP_OPENING", "1" if getattr(config, "opening", False) else "0"))  # (the day-1 opening, arm NCO: HIRE with our hero visiting, a garrison hero's moves; never in a teacher game: the client's teacher flag)


def players_without_a_town(path):
	"""The players of a generated map (.vmap) with no starting town: the generator sometimes leaves one out (template
	8SM0f gave red none), and such a player is out at once (and red's loss ended the whole game)."""
	import re
	import zipfile

	text = zipfile.ZipFile(path).read("header.json").decode()
	header = json.loads(re.sub(r",(\s*[}\]])", r"\1", re.sub(r"//[^\n]*", "", text)))
	return sorted(color for color, player in header.get("players", {}).items() if not player.get("mainTown"))


WALLED_TILES = 100  # (walled_in_players: a main town that reaches fewer tiles on foot, with no shipyard or boat there)
_MAP_REMOVED = ("monster", "randomMonster", "resource", "randomResource", "artifact", "randomArtifact", "treasureChest", "campfire", "pandoraBox", "spellScroll", "seaChest", "flotsam", "shipwreckSurvivor", "oceanBottle", "grail", "hero", "randomHero", "prison", "heroPlaceholder")
_MAP_TELEPORT = ("monolithTwoWay", "monolithOneWayEntrance", "monolithOneWayExit", "subterraneanGate", "whirlpool")


def _vmap_json(z, name):
	"""One of a .vmap's JSON files (VCMI's: comment lines, trailing commas)."""
	import re

	text = "\n".join(line for line in z.read(name).decode().split("\n") if not line.strip().startswith("//"))
	return json.loads(re.sub(r",(\s*[}\]])", r"\1", text))


def _map_kind(o):
	t = o.get("type", "")
	return next((k for k in _MAP_REMOVED + _MAP_TELEPORT if t.startswith(k)), t)


def _mask_tiles(o):
	"""(x, y, char) of an object's mask characters that are not empty; the mask's bottom-right corner is the object's (x, y)."""
	mask = (o.get("template") or {}).get("mask") or []
	return [(o["x"] - (len(line) - 1 - col), o["y"] - (len(mask) - 1 - row), ch.upper()) for row, line in enumerate(mask) for col, ch in enumerate(line) if ch != "0"]


def walled_in_players(path, limit=WALLED_TILES):
	"""(e5 2026-11-27 10:51, spec M: the generator walls some seats in, 0.11 of s36 maps) the colours of a generated map (.vmap)
	whose main town reaches fewer than limit tiles ON FOOT and has no shipyard or boat on that land: a flood over land (8
	neighbours) from the free tiles beside the town's gate; rock, water and objects' blocking masks (B, H) stop it, as do
	visitable objects that stay (mines, dwellings, towns ...); monsters and pickups are walked through (a fight or a visit
	removes them); teleporters join their partners (two-way monoliths of a subtype, one-way entrances to their exits, a
	subterranean gate to the nearest gate on the other level). Islands (a shipyard or boat on the land) are the game and stay."""
	import zipfile
	from collections import deque

	z = zipfile.ZipFile(path)
	header, objects = _vmap_json(z, "header.json"), _vmap_json(z, "objects.json")
	objects = list(objects.values()) if isinstance(objects, dict) else objects
	levels = [_vmap_json(z, "surface_terrain.json")] + ([_vmap_json(z, "underground_terrain.json")] if "underground_terrain.json" in z.namelist() else [])
	height, width = len(levels[0]), len(levels[0][0])
	blocked, visit = set(), {}
	for o in objects:
		for x, y, ch in _mask_tiles(o):
			if ch in ("B", "H"):
				blocked.add((x, y, o["l"]))
			elif ch in ("A", "T"):
				visit[(x, y, o["l"])] = o
	tele = [p for p, o in visit.items() if _map_kind(o) in _MAP_TELEPORT]

	def land(p):
		return levels[p[2]][p[1]][p[0]][:2] not in ("rc", "wt")

	def partners(p):
		o, k = visit[p], _map_kind(visit[p])
		if k == "subterraneanGate":
			return sorted((q for q in tele if _map_kind(visit[q]) == k and q[2] != p[2]), key=lambda q: abs(q[0] - p[0]) + abs(q[1] - p[1]))[:1]
		if k == "monolithTwoWay":
			return [q for q in tele if q != p and _map_kind(visit[q]) == k and visit[q].get("subtype") == o.get("subtype")]
		if k == "monolithOneWayEntrance":
			return [q for q in tele if _map_kind(visit[q]) == "monolithOneWayExit" and visit[q].get("subtype") == o.get("subtype")]
		return []

	def on_foot(starts):  # (the tiles reached, whether a shipyard or boat stands on that land)
		seen, queue, boats = set(starts), deque(starts), False
		while queue:
			x, y, l = queue.popleft()
			for dx in (-1, 0, 1):
				for dy in (-1, 0, 1):
					q = (x + dx, y + dy, l)
					if (dx, dy) == (0, 0) or not (0 <= q[0] < width and 0 <= q[1] < height) or q in seen or q in blocked or not land(q):
						continue
					o = visit.get(q)
					k = _map_kind(o) if o else None
					if o is None or k in _MAP_REMOVED:
						seen.add(q)
						queue.append(q)
					elif k in _MAP_TELEPORT:
						seen.add(q)
						for e in partners(q):
							if e not in seen:
								seen.add(e)
								queue.append(e)
					elif k in ("shipyard", "boat"):
						boats = True
		return seen, boats

	walled = []
	for color, player in sorted(header.get("players", {}).items()):
		main = player.get("mainTown")
		towns = [o for o in objects if _map_kind(o) in ("town", "randomTown") and (o.get("options") or {}).get("owner") == color]
		if main:
			towns = [o for o in towns if (o["x"], o["y"], o["l"]) == (main["x"], main["y"], main["l"])] or towns
		if not towns:
			continue
		o = towns[0]
		gates = [(x, y, o["l"]) for x, y, ch in _mask_tiles(o) if ch in ("A", "T")]
		starts = [(gx + dx, gy + dy, l) for gx, gy, l in gates for dx in (-1, 0, 1) for dy in (0, 1) if 0 <= gx + dx < width and 0 <= gy + dy < height]
		starts = [p for p in starts if p not in blocked and p not in visit and land(p)]
		tiles, boats = on_foot(starts)
		if len(tiles) < limit and not boats:
			walled.append(color)
	return walled


def time_scale(size):
	"""A game's time limit's factor for a map size a side: its area in the model's blocks (1 up to 36 x 36, 16 on 144 x
	144: docs/map_size_plan.md), the day caps the same."""
	side = max(1, -(-int(size) // c.MAP_GRID))
	return side * side


def make_map(seed, players=2, size=36, levels=2, water="random", attempts=5, cpus="", roads=False):
	"""Write a random map into the VCMI user data folder; returns (map name, template). A map where a player has no
	starting town is generated again from the next seed (seed + 1000003 x attempt). cpus (a CPU list, Linux): the
	generator kept on them (taskset; the same map), the pinned clients' whole list. Never ONE CPU: the generator's main
	thread spins waiting for jobs only TBB's worker threads run, and TBB starts none on a one-CPU mask."""
	for attempt in range(attempts):
		this_seed = seed + 1_000_003 * attempt
		name = f"{MAP_DIR}/s{size}-p{players}-l{levels}-{water}-{this_seed}" + ("-roads" if roads else "")  # (roads: the tool's 8th argument, the lobby's three road types; e5 / b1 2026-11-27: every generated map of ours was road-less; its own name, never over a road-less one)
		out = USER_DIR / (name + ".vmap")
		out.parent.mkdir(parents=True, exist_ok=True)
		env = {**os.environ, "VCMI_USER_DIR": str(battle_play._map_builder_dir())}
		command = [str(ROOT / "build" / "bin" / "alpha_make_random_map"), str(out), str(this_seed), str(size), str(players), str(levels), water] + (["", "roads"] if roads else [])
		command = ["nice", "-n", "10"] + command  # (the games' own nice: e5 2026-11-20, the generator showed at nice 0 beside them; the same map)
		if cpus and shutil.which("taskset"):  # (else it inherits the loader worker's CPUs: the trainer's, under campaign.learner_cpus)
			command = ["taskset", "-c", str(cpus)] + command
		result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=120)
		if result.returncode != 0 or not out.exists():
			raise RuntimeError(f"generating the map failed:\n{result.stdout[-1500:]}\n{result.stderr[-1500:]}")
		template = result.stdout.rsplit("template ", 1)[-1].strip().rstrip(")") if "template " in result.stdout else "?"
		if not players_without_a_town(out) and not walled_in_players(out):  # (spec M, e5 2026-11-27: a seat walled in by the map, made again too)
			return name, template
		out.unlink(missing_ok=True)
	raise RuntimeError(f"{attempts} maps from seed {seed} ({players} players, {size}x{size}) each left a player without a town or walled in")


def ledgers(messages):
	"""The ledger snapshots received so far; one that cannot be read (cut off as its game was killed) is left out."""
	snapshots = []
	for key, payloads in list(messages.items()):
		if key.endswith(":ledger"):
			for payload in list(payloads):
				try:
					snapshots.append(json.loads(payload))
				except (json.JSONDecodeError, UnicodeDecodeError):
					pass
	return snapshots


def finished(messages, days, ours=None):
	"""Each of our players (ours: their colors; None: every player) has sent its last records: all of them (the game
	ended for them), or, once a day past the cap has begun, every one still in the game."""
	daily = [s for s in ledgers(messages) if not s.get("final")]
	if not daily:
		return False
	done = {key.split(":")[-2] for key in list(messages) if key.endswith(":done")}
	players = {COLORS[p["color"]] for p in daily[0]["players"]} if ours is None else set(ours)
	if players <= done:
		return True
	latest = max(daily, key=lambda s: s["day"])
	playing = {COLORS[p["color"]] for p in latest["players"] if p["status"] == STATUS_INGAME} & players
	return latest["day"] > days and playing <= done


def latest_day(messages):
	"""The day of the newest daily ledger."""
	return max((s["day"] for s in ledgers(messages) if not s.get("final")), default=0)


def run_dir_of(pid):
	runs = sorted((ROOT / "runtime" / "runs").glob(f"*-{pid}-*"))
	return runs[-1] if runs else None


def directory_mb(path):
	return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) / 2**20 if path else 0.0


class GameRun:
	"""One game started in the background: what play() does, in steps, so a caller can do other things meanwhile (the
	data workers of battle_model/supply.py hand the game's battles on as they end). poll() says whether it is over (and
	ends its process then); result() gives (records.Game, GameInfo) once it is. The arguments are play()'s."""

	def __init__(self, socket_path, map_name, days, seed, max_seconds=170, max_mb=300, battle_ai="BattleAI", game_key="g0", settings=(), niceness=0, temperature=1.0, ours=None, our_battle_ai="AlphaBattleAI", neutral_ai="BattleAI", difficulty=None, teacher=False):
		self.server = battle_play.RecordServer()
		self.map_name, self.days, self.ours = map_name, days, ours
		env = dict(os.environ)
		ai = {"adventureEnemyAI": "AlphaMapAI", "adventureAlliedAI": "AlphaMapAI", "combatEnemyAI": battle_ai, "combatAlliedAI": battle_ai, "combatNeutralAI": neutral_ai}
		if ours is not None:
			ai.update(adventureEnemyAI="Nullkiller2", adventureAlliedAI="Nullkiller2")
		if teacher:  # every player Nullkiller2, its turn requests recorded as our decisions (agents/AlphaMapAI/Teacher.cpp)
			ai.update(adventureEnemyAI="AlphaTeacherAI", adventureAlliedAI="AlphaTeacherAI")
		env.update(
			ALPHA_MAP_INFERENCE_SOCKET=str(socket_path),
			ALPHA_MAP_RECORD_SOCKET=str(self.server.path),
			ALPHA_MAP_RECORD_FORMAT="2",  # each decision compressed apart, kept as it comes (records.py)
			ALPHA_MAP_GAME_KEY=game_key,
			ALPHA_MAP_REQUIRE_MODEL="1",  # (a game the model cannot play ends: AlphaMapAI.h, never played on with every turn ended unasked)
			ALPHA_MAP_DAYS=str(days),
			ALPHA_MAP_TEMPERATURE=str(temperature),
			SETTINGS=json.dumps({"server": {"seed": seed}, "ai": ai, **({"general": {"lastDifficulty": int(difficulty)}} if difficulty is not None else {})}),
		)
		for i, color in enumerate(COLORS):
			env[f"ALPHA_MAP_SEED_{color}"] = str(seed * 101 + i)
			env.pop(f"VCMI_BATTLE_AI_{color}", None)
			env.pop(f"VCMI_ADVENTURE_AI_{color}", None)
			if ours is not None and color in ours:
				env[f"VCMI_ADVENTURE_AI_{color}"] = "AlphaMapAI"  # (a vcmi patch: one game seats different AIs)
				env[f"VCMI_BATTLE_AI_{color}"] = our_battle_ai
		env.update(dict(settings))
		command = [str(ROOT / "scripts" / "headless.sh"), map_name, str(max_seconds), str(max_mb), "60"]
		if niceness:
			command = ["nice", "-n", str(niceness)] + command  # (nice execs the script: the same process id)
		self.started = time.time()
		self.process = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
		self.status = "the game ended"

	def poll(self, stop=None):
		"""Whether the game is over: its process ended, every one of our players has sent its last records (the process
		is then ended), or stop (an Event) is set (training is over)."""
		if self.process.poll() is not None:
			return True
		if finished(self.server.records, self.days, self.ours):
			self.status = f"stopped at day {latest_day(self.server.records)}"
		elif stop is not None and stop.is_set():
			self.status = "stopped: training is over"
		else:
			return False
		self.process.terminate()  # headless.sh kills the client on its way out
		return True

	def terminate(self):
		"""Ends the game now (a worker stopping): its result still reads what came in."""
		if self.process.poll() is None:
			self.status = "stopped: the worker is stopping"
			self.process.terminate()

	def result(self):
		"""(records.Game, GameInfo) of the game poll() said was over; closes its record server."""
		output = self.process.communicate(timeout=60)[0]
		seconds = time.time() - self.started
		if self.status == "the game ended":
			self.status = next((line.split(":", 1)[1].strip() for line in output.splitlines() if line.startswith("status:")), "the game ended")
		time.sleep(0.3)  # what the last connections still carry
		messages = self.server.drain()
		self.server.__exit__(None, None, None)
		run = run_dir_of(self.process.pid)
		game = collect(messages)
		return game, GameInfo(self.map_name, "", seconds, self.status, str(run), directory_mb(run), socket.gethostname())


def play(socket_path, map_name, days, seed, max_seconds=170, max_mb=300, battle_ai="BattleAI", game_key="g0", settings=(), niceness=0, temperature=1.0, ours=None, our_battle_ai="AlphaBattleAI", stop=None, neutral_ai="BattleAI", difficulty=None, teacher=False, watch=None):
	"""Play one game against the inference server at socket_path; returns (records.Game, GameInfo).

	battle_ai plays the players' battles, neutral_ai the wandering monsters' (the game's AI, as in a real game; the
	monsters cannot flee, so AlphaBattleAI's stalemate retreat never ends a battle where ours keep away: joint2,
	2026-10-29, battles of 1000+ decisions, mostly DEFEND and MOVE, ~0.4 MB of record each, killed 30-50% of the
	campaign games through the stall watchdog); settings: more environment (e.g. the battle AI's
	inference server and record keys). ours: None (every player is our AI), or the colors that are, the others
	Nullkiller2 with battle_ai while ours fight with our_battle_ai (an evaluation). stop: an Event that ends the game
	early (training is over). difficulty: the game's (VCMI's 0 easy .. 4 impossible; None: the settings' default, 1), the
	AI players' resource bonus grows with it. teacher: every player is Nullkiller2, recorded (campaign_model/teacher.py)."""
	run = GameRun(socket_path, map_name, days, seed, max_seconds, max_mb, battle_ai, game_key, settings, niceness, temperature, ours, our_battle_ai, neutral_ai, difficulty, teacher)
	while not run.poll(stop):
		time.sleep(0.25)
		if watch is not None and watch(run):  # (watch(run) True: the game ended now, e.g. evaluate's memory guard)
			run.terminate()
			break
	return run.result()


def main():
	from .train import serve_model

	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("--days", type=int, default=5)
	parser.add_argument("--seed", type=int, default=1)
	parser.add_argument("--players", type=int, default=0, help="0: 2 to 4 at random")
	parser.add_argument("--size", type=int, default=36)
	parser.add_argument("--checkpoint", default="")
	args = parser.parse_args()
	players = args.players or random.Random(args.seed).randint(2, 4)
	map_name, template = make_map(args.seed, players, args.size)
	with serve_model(args.checkpoint) as (model, server):
		game, info = play(server.socket_path, map_name, args.days, args.seed, max_seconds=170 * time_scale(args.size))
	info.template = template
	print(info)
	print(f"{len(game.decisions)} decisions, ledgers for days {sorted(game.ledgers)}, done {game.done}")


if __name__ == "__main__":
	main()
