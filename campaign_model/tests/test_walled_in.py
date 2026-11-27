"""Spec M (e5 2026-11-27 10:51): play.walled_in_players flags the seats a generated map walls in. The kept eval maps flag
exactly 5 blue, 6 red, 20 green, 22 blue (e5's scan); hand-made maps for each stop rule: rock, water, an object's blocking
mask, and a two-way monolith pair that opens the way; a shipyard on the land makes it an island (not flagged); the
evaluation's live setups leave those four out."""
import json
import zipfile

from campaign_model import evaluate as E
from campaign_model import play

GRASS, ROCK, WATER = "gr", "rc", "wt"


def write_map(path, rows, objects, size=None):
	"""rows: strings, '.' grass, 'R' rock, '~' water; a blue town whose one-tile gate is at its (x, y) (mask 'A')."""
	height, width = len(rows), len(rows[0])
	terrain = [[{"." : GRASS, "R": ROCK, "~": WATER}[ch] + "0_" for ch in line] for line in rows]
	blank = [[ROCK + "0_" for _ in range(width)] for _ in range(height)]
	header = {"players": {"blue": {"mainTown": {"x": objects[0]["x"], "y": objects[0]["y"], "l": 0}}}}
	with zipfile.ZipFile(path, "w") as z:
		z.writestr("header.json", json.dumps(header))
		z.writestr("surface_terrain.json", json.dumps(terrain))
		z.writestr("underground_terrain.json", json.dumps(blank))
		z.writestr("objects.json", json.dumps({f"o{i}": o for i, o in enumerate(objects)}))


def town(x, y):
	return {"type": "town", "subtype": "castle", "x": x, "y": y, "l": 0, "options": {"owner": "blue"}, "template": {"mask": ["A"]}}


def obj(kind, x, y, mask="A", subtype=None, l=0):
	return {"type": kind, "subtype": subtype, "x": x, "y": y, "l": l, "template": {"mask": [mask]}}


def flagged(tmp_path, rows, objects, limit):
	path = tmp_path / "m.vmap"
	write_map(path, rows, objects)
	return play.walled_in_players(path, limit=limit)


def test_kept_maps():
	flags = {i: [] for i in range(24)}
	for i, (seed, players, color) in enumerate(E.setups(24)):
		for attempt in range(5):
			f = E.EVAL_MAPS / f"s36-p{players}-l2-random-{seed + 1_000_003 * attempt}.vmap"
			if f.exists():
				flags[i] = play.walled_in_players(f)
				break
	assert {i: v for i, v in flags.items() if v} == {5: ["blue"], 6: ["red"], 20: ["green"], 22: ["blue"]}


def test_live_setups_leave_the_walled_seats_out():
	games = []
	for i, (seed, players, color) in enumerate(E.setups(24)):
		for attempt in range(5):
			name = f"s36-p{players}-l2-random-{seed + 1_000_003 * attempt}"
			if (E.EVAL_MAPS / (name + ".vmap")).exists():
				games.append({"setup": i, "map": "Maps/alpha_random/" + name, "color": color, "score": 1.0, "eliminated": False})
	assert sorted(g["setup"] for g in games if g not in E.live_games(games)) == [5, 6, 22]


OPEN = ["." * 12] * 12


def test_rock_stops(tmp_path):
	rows = ["....R.......", "....R.......", "....R.......", "RRRRR.......", *["." * 12] * 8]
	assert flagged(tmp_path, rows, [town(1, 1)], limit=30) == ["blue"]
	assert flagged(tmp_path, OPEN, [town(1, 1)], limit=30) == []


def test_water_stops(tmp_path):
	rows = ["....~.......", "....~.......", "....~.......", "~~~~~.......", *["." * 12] * 8]
	assert flagged(tmp_path, rows, [town(1, 1)], limit=30) == ["blue"]


def test_shipyard_makes_an_island(tmp_path):
	rows = ["....~.......", "....~.......", "....~.......", "~~~~~.......", *["." * 12] * 8]
	assert flagged(tmp_path, rows, [town(1, 1), obj("shipyard", 3, 0)], limit=30) == []


def test_blocking_mask_stops(tmp_path):
	walls = [obj("mountain", x, 3, "B") for x in range(5)] + [obj("mountain", 4, y, "B") for y in range(3)]
	assert flagged(tmp_path, OPEN, [town(1, 1), *walls], limit=30) == ["blue"]


def test_monolith_pair_opens_the_way(tmp_path):
	rows = ["....R.......", "....R.......", "....R.......", "RRRRR.......", *["." * 12] * 8]
	pair = [obj("monolithTwoWay", 2, 2, "A", subtype=1), obj("monolithTwoWay", 9, 9, "A", subtype=1)]
	assert flagged(tmp_path, rows, [town(1, 1), *pair], limit=30) == []
	other = [obj("monolithTwoWay", 2, 2, "A", subtype=1), obj("monolithTwoWay", 9, 9, "A", subtype=2)]
	assert flagged(tmp_path, rows, [town(1, 1), *other], limit=30) == ["blue"]


def test_monsters_and_pickups_are_walked_through(tmp_path):
	rows = ["....R.......", "....R.......", "....R.......", "RRRR........", *["." * 12] * 8]
	assert flagged(tmp_path, rows, [town(1, 1), obj("monster", 4, 3)], limit=30) == []
	assert flagged(tmp_path, rows, [town(1, 1), obj("mine", 4, 3)], limit=30) == ["blue"]
