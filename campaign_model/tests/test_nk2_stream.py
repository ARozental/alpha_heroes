"""The critic's NK2 stream (campaign_model/nk2_stream.py; the user, 2026-11-19: "each game should only be used once"):
the slim rule, the history check, every group out of the stream exactly once, a starved buffer's short take, the
held-out fixed from the first games and the same after a restart."""
import dataclasses
import random

import numpy as np

from campaign_model import constants as c
from campaign_model.nk2_stream import NK2Stream, history_problem, slim
from campaign_model.schema import empty_inputs
from campaign_model.tests.test_critic_store import small_game
from campaign_model.tests.test_model import encoded


def test_slim_keeps_two_decisions_a_player_day_drawn_at_random_in_the_games_order_and_the_ledgers():
	game = small_game(days=6, per_day=5)
	ledgers = dict(game.ledgers)
	kept = slim(game, random.Random(3))
	per_day = {}
	for d in kept.decisions:
		per_day[(d.color, d.day)] = per_day.get((d.color, d.day), 0) + 1
	assert set(per_day.values()) == {2} and len(per_day) == 12
	assert [(d.day, d.color) for d in kept.decisions] == sorted(((d.day, d.color) for d in kept.decisions), key=lambda t: (t[0], ["RED", "BLUE"].index(t[1])))
	assert kept.ledgers == ledgers
	again = slim(small_game(days=6, per_day=5), random.Random(3))
	assert [d.today for d in again.decisions] == [d.today for d in kept.decisions]  # (seeded: the same draw)
	one = slim(small_game(days=3, per_day=1), random.Random(3))
	assert len(one.decisions) == 6  # (a day of one decision keeps it)


def game_with_history(n=30, empty=False, constant_index=False):
	"""A game of n decisions whose inputs carry the decision-history columns: varying (a real game's), every one -1
	(empty), or one constant."""
	x = empty_inputs(n)
	for b in range(n):
		x["g_last_changed"][b] = -1 if empty else b % 2
		x["g_last_type"][b] = -1 if empty else b % 5
		x["g_last_index"][b] = 7 if constant_index else b
		x["g_decisions_today"][b] = b % 9
	game = small_game(days=15, per_day=1)
	game.decisions = [dataclasses.replace(d, inputs=encoded(x, i % n)) for i, d in enumerate(game.decisions[:n])]
	return game


def test_the_history_check_refuses_empty_or_constant_history_and_short_games():
	assert history_problem(game_with_history()) is None
	assert "g_last_changed empty" in history_problem(game_with_history(empty=True))
	assert "g_last_index constant" in history_problem(game_with_history(constant_index=True))
	assert "only" in history_problem(game_with_history(n=10))


def groups_of(key, n, trained=3):
	return [{"game": key, "day": d, "trained": trained, "id": f"{key}/{d}"} for d in range(n)]


def test_every_group_comes_out_exactly_once_and_the_held_out_never():
	stream = NK2Stream(heldout_games=5, heldout_rows=30, floor_games=0, seed=1)
	games = {f"g{i}": groups_of(f"g{i}", 10 + i % 7) for i in range(60)}
	for key, groups in games.items():
		stream.put(key, groups)
	held = {g["id"] for g in stream.heldout}
	assert held and all(g["game"] in {"g0", "g1", "g2", "g3", "g4"} for g in stream.heldout) and sum(g["trained"] for g in stream.heldout) >= 30
	served = []
	while True:
		taken = stream.take(40, keep_floor=False)
		if not taken:
			break
		served += [g["id"] for g in taken]
	buffered = {g["id"] for key, groups in games.items() if key not in {"g0", "g1", "g2", "g3", "g4"} for g in groups}
	assert len(served) == len(set(served))  # (none twice)
	assert set(served) == buffered  # (every one of the buffer's, once)
	assert not set(served) & held and stream.buffer_games() == 0


def test_a_starved_buffer_gives_a_short_take_never_a_repeat():
	stream = NK2Stream(heldout_games=0, floor_games=10, seed=2)  # (no held-out: every game to the buffer)
	for i in range(12):
		stream.put(f"g{i}", groups_of(f"g{i}", 10))
	first = stream.take(10**6)
	assert 0 < len(first) <= 20  # (what leaves 10 games' groups: 2 games' worth)
	reading = stream.reading()
	assert reading["nk2_rows_taken"] == 3 * len(first) and reading["nk2_rows_wanted"] == 10**6 and reading["nk2_buffer_before"] == 12
	assert stream.take(10**6) == []  # (under its floor: nothing, not the same groups again)
	stream.put("g12", groups_of("g12", 10))
	again = stream.take(10**6)
	assert {g["id"] for g in again}.isdisjoint({g["id"] for g in first})


def test_the_held_out_is_fixed_from_the_first_games_saved_and_the_same_after_a_restart(tmp_path):
	path = tmp_path / "nk2_heldout.pkl"
	stream = NK2Stream(heldout_games=3, heldout_rows=12, floor_games=0, heldout_path=path, seed=3)
	for i in range(3):
		stream.put(f"g{i}", groups_of(f"g{i}", 8))
	assert path.exists() and stream.buffer_games() == 0
	stream.put("g3", groups_of("g3", 8))
	assert stream.buffer_games() == 1
	again = NK2Stream(heldout_games=3, heldout_rows=12, floor_games=0, heldout_path=path, seed=99)
	assert [g["id"] for g in again.heldout] == [g["id"] for g in stream.heldout]
	again.put("g4", groups_of("g4", 8))  # (a restart's first game goes to the buffer: the held-out is never drawn again)
	assert again.buffer_games() == 1 and [g["id"] for g in again.heldout] == [g["id"] for g in stream.heldout]
	stream.dropped("g_last_index constant (7)")
	assert stream.reading()["nk2_dropped"] == 1
