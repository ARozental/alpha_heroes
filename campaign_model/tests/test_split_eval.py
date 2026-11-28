"""The split evaluation (config.eval_own_games, eval_follow_games; the user, 2026-11-11): its arms' setups and the
own-choice switch each game gets, the row's columns (the old score columns empty, OWN's and FOLLOW's apart, their
pairing), what reads the score (evaluate.eval_score: OWN's), and an old eval.csv taking the new columns."""
import csv
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

import campaign_model.evaluate as evaluate
from campaign_model.config import CampaignConfig
from campaign_model.evaluate import COLUMNS, SHOWN_ONLY, eval_score, plan, setups

SPLIT = dict(eval_games=48, eval_own_games=32, eval_follow_games=16)


def test_the_arms_setups_are_fixed_spread_and_follow_is_a_subset_of_own():
	assert plan(CampaignConfig(eval_games=48)) == [(i, "shown") for i in range(48)]  # (unsplit: as before)
	arms = plan(CampaignConfig(**SPLIT))
	assert arms == plan(CampaignConfig(**SPLIT)) and len(arms) == 48  # (the same every evaluation; 48 games as before)
	own, follow = [i for i, a in arms if a == "own"], [i for i, a in arms if a == "shown"]
	assert own == list(range(32)) and len(follow) == 16 and set(follow) <= set(own) and len(set(follow)) == 16
	games = setups(48)
	assert sorted(Counter(games[i][1] for i in own).values()) == [10, 11, 11]
	assert sorted(Counter(games[i][1] for i in follow).values()) == [5, 5, 6]
	assert max(Counter(games[i][2] for i in follow).values()) <= 8  # (our seat spread, not one colour's)


def fake_evaluation(monkeypatch, config):
	"""evaluate.evaluate with its games faked (each game's settings kept, every score 0)."""
	seen = {}

	def play(socket, name, days, seed, settings, game_key, **kwargs):
		seen[game_key] = dict(settings), list(settings)
		return SimpleNamespace(decisions=[], done={}), SimpleNamespace(status="stopped at day 57", seconds=1.0, run_dir="/nonexistent")

	monkeypatch.setattr(evaluate, "play", play)
	monkeypatch.setattr(evaluate, "eval_map", lambda seed, players, config: f"Maps/x{seed}")
	monkeypatch.setattr(evaluate, "memory_allows", lambda **kwargs: True)
	arms = plan(config)

	def score(game, color, players, days, empire=None):
		return {"score": 0.0, "score_d28": 0.0, "players": players, "share": 0.0, "phi": 1.0, "phi_nullkiller": 1.0, "heroes": 1, "heroes_nullkiller": 1.0, "eliminated": False, "won": False, "short": False, "ai_errors": 0}

	monkeypatch.setattr(evaluate, "score", score)
	server = SimpleNamespace(socket_for=lambda j: f"s{j}")
	battle = SimpleNamespace(eval_settings=lambda j: (("ALPHA_BATTLE_SLOT", str(j)),))
	row = evaluate.evaluate(config, server, battle, version=7, epoch=1)
	return row, seen, arms


def test_each_game_gets_its_arms_switch_once(monkeypatch):
	config = CampaignConfig(nk2_inputs=True, eval_parallel=8, **SPLIT)
	row, seen, arms = fake_evaluation(monkeypatch, config)
	assert len(seen) == 48 and row["games"] == 48 and row["failed"] == 0
	for j, (i, arm) in enumerate(arms):
		settings, pairs = seen[f"e{j}"]
		assert [name for name, _ in pairs].count("ALPHA_MAP_NK2_CHOICE") == 1
		assert settings["ALPHA_MAP_NK2_CHOICE"] == ("0" if arm == "own" else "1") and settings["ALPHA_MAP_NK2_INPUTS"] == "1"
	assert {g["arm"] for g in row["per_game"]} == {"own", "shown"}
	assert all(row[key] == "" for key in SHOWN_ONLY) and row["games_own"] == 32 and row["games_follow"] == 16
	unsplit, seen, _ = fake_evaluation(monkeypatch, CampaignConfig(nk2_inputs=True, eval_games=6, eval_parallel=6))
	assert all(settings["ALPHA_MAP_NK2_CHOICE"] == "1" for settings, _ in seen.values()) and "score_own" not in unsplit and np.isfinite(unsplit["score"])


def game(setup, arm, score, seed=None):
	return {"setup": setup, "arm": arm, "seed": seed if seed is not None else 1000 + setup, "map": f"m{setup}", "color": "RED", "score": score, "score_d28": score / 2, "phi": 10.0 * score, "eliminated": score == 0, "won": score > 2}


def split_row(version, own_scores, follow_scores):
	played = [game(i, "own", s) for i, s in enumerate(own_scores)] + [game(i, "shown", s) for i, s in follow_scores.items()]
	row = {"version": version, "epoch": 1, "games": len(played), "short": 0, "ai_errors": 0, "failed": 0, "seconds": 9.0, **{f"failure_{k}": 0.0 for k in evaluate.FAILURES}, "per_game": played}
	row.update(evaluate.split_row(played))
	return row


def test_the_rows_arms_their_pairing_and_the_score_read(tmp_path):
	path = tmp_path / "eval.csv"
	first = split_row(1, [0.5, 1.0, 0.0, 1.5], {0: 0.9, 2: 0.4})
	assert first["score_own"] == pytest.approx(0.75) and first["score_follow"] == pytest.approx(0.65)
	assert first["follow_minus_own"] == pytest.approx(((0.9 - 0.5) + (0.4 - 0.0)) / 2) and first["eliminated_own"] == 1
	with_idle = [dict(g, failures={"idle_movement": (1, 4) if g["arm"] == "own" else (3, 4)}) for g in first["per_game"]]
	assert evaluate.split_row(with_idle)["idle_movement_own"] == pytest.approx(0.25) and evaluate.split_row(with_idle)["idle_movement_follow"] == pytest.approx(0.75)
	evaluate.log(first, path)
	second = split_row(2, [0.7, 1.2, 0.1, 1.4], {0: 1.0, 2: 0.5})
	evaluate.log(second, path)
	rows = list(csv.DictReader(path.open()))
	assert all(rows[-1][key] == "" for key in SHOWN_ONLY)  # (the old score columns: empty, never a different measure under their name)
	assert float(rows[-1]["own_vs_previous"]) == pytest.approx(np.mean([0.2, 0.2, 0.1, -0.1]))  # (OWN against the previous OWN only)
	assert eval_score(rows[-1]) == pytest.approx(float(rows[-1]["score_own"]))  # (what reads the score: OWN's)
	assert eval_score({"score": "0.6", "score_own": ""}) == pytest.approx(0.6) and np.isnan(eval_score({"score": ""}))


def test_an_old_eval_csv_takes_the_new_columns(tmp_path):
	from battle_model.train import upgrade_csv

	path = tmp_path / "eval.csv"
	old = COLUMNS[: COLUMNS.index("games_own")]
	with path.open("w", newline="") as f:
		writer = csv.writer(f)
		writer.writerow(old)
		writer.writerow([3120 if name == "version" else 0.75 if name == "score" else 0 for name in old])
	upgrade_csv(path, COLUMNS)
	evaluate.log(split_row(3200, [0.5, 1.0], {0: 0.8}), path)
	rows = list(csv.DictReader(path.open()))
	assert list(rows[0]) == COLUMNS and rows[0]["score_own"] == "" and float(rows[0]["score"]) == 0.75
	assert eval_score(rows[0]) == pytest.approx(0.75) and eval_score(rows[1]) == pytest.approx(0.75)


def test_an_eval_game_over_its_memory_cap_is_ended_left_out_counted_and_its_run_directory_kept(monkeypatch, tmp_path, capsys):
	"""(e5, 2026-11-19 20:12) Nullkiller2's seat can loop on a rejected trade and balloon: the eval's games get the NK2
	stream's memory guard (config.eval_game_gb): over it, the game's report written, the game ended, left out of the
	score and counted (row["memory_out"], within "failed"), its run directory kept, and a line saying so."""
	from battle_model import supply

	runs, reports = {}, []

	def play(socket, name, days, seed, settings, game_key, watch=None, **kwargs):
		run = SimpleNamespace(process=SimpleNamespace(pid=int(game_key[1:])), started=0.0)
		ended = watch is not None and any(watch(run) for _ in range(3))
		runs[game_key] = tmp_path / game_key
		runs[game_key].mkdir(exist_ok=True)
		status = "killed: ended by its watch" if ended else "stopped at day 57"
		return SimpleNamespace(decisions=[], done={}), SimpleNamespace(status=status, seconds=1.0, run_dir=str(runs[game_key]))

	monkeypatch.setattr(evaluate, "play", play)
	monkeypatch.setattr(evaluate, "eval_map", lambda seed, players, config: f"Maps/x{seed}")
	monkeypatch.setattr(evaluate, "memory_allows", lambda **kwargs: True)
	monkeypatch.setattr(supply, "NK2_MEMORY_EVERY", 0.0)
	monkeypatch.setattr(supply, "tree_rss_gb", lambda pid: 2.8 if pid == 3 else 0.2)  # (game e3 balloons)
	monkeypatch.setattr(supply, "nk2_trip_report", lambda game, spec, map_name, held, cap, seconds, name="": reports.append((spec["key"], round(held, 1), cap, name)))

	def score(game, color, players, days, empire=None):
		return {"score": 0.5, "score_d28": 0.5, "players": players, "share": 0.5, "phi": 1.0, "phi_nullkiller": 1.0, "heroes": 1, "heroes_nullkiller": 1.0, "eliminated": False, "won": False, "short": False,
			"ai_errors": 0, "failures": {k: (0, 0) for k in evaluate.FAILURES}}

	monkeypatch.setattr(evaluate, "score", score)
	server = SimpleNamespace(socket_for=lambda j: f"s{j}")
	battle = SimpleNamespace(eval_settings=lambda j: (("ALPHA_BATTLE_SLOT", str(j)),))
	row = evaluate.evaluate(CampaignConfig(eval_games=6, eval_parallel=6, eval_game_gb=2.0), server, battle, version=7, epoch=1)
	out = capsys.readouterr().out
	assert row["games"] == 5 and row["failed"] == 1 and row["memory_out"] == 1 and row["score"] == 0.5
	assert reports == [("e3", 2.8, 2.0, "memory_trip.txt")]
	assert runs["e3"].exists() and not runs["e0"].exists()  # (the ended game's directory kept; a finished one's removed)
	assert "game 3 over its memory cap (2.8 GB > 2 GB): left out of the score" in out and "1 game over the memory cap left out of the score (games 3)" in out
	row = evaluate.evaluate(CampaignConfig(eval_games=6, eval_parallel=6, eval_game_gb=0.0), server, battle, version=8, epoch=1) if not runs.clear() else None
	assert row["games"] == 6 and row["memory_out"] == 0  # (0: no cap)


def test_replicates_play_each_rep12_setup_on_its_map_with_moved_seeds_and_replicate_0_unchanged(monkeypatch):
	"""(config.eval_own_replicates; e5, 2026-11-22) rep12 x3 = 36 OWN games: each setup three times, on its own map,
	replicate 0 with the setup's seed exactly as every evaluation before, the others with moved seeds; the rep12 charts
	average every replicate."""
	base = dict(eval_games=48, eval_own_games=48, eval_own_every=4, eval_own_set="rep12", eval_follow_games=0, eval_parallel=36)
	assert plan(CampaignConfig(**base)) == [(i, "own") for i in evaluate.EVAL_SETS["rep12"]]  # (1: as before)
	maps, seeds = {}, {}

	def play(socket, name, days, seed, settings, game_key, **kwargs):
		seeds[game_key] = (name, seed)
		return SimpleNamespace(decisions=[], done={}), SimpleNamespace(status="stopped at day 57", seconds=1.0, run_dir="/nonexistent")

	monkeypatch.setattr(evaluate, "play", play)
	monkeypatch.setattr(evaluate, "eval_map", lambda seed, players, config: maps.setdefault(seed, f"Maps/x{seed}"))
	monkeypatch.setattr(evaluate, "memory_allows", lambda **kwargs: True)
	scores = iter(range(1000))
	monkeypatch.setattr(evaluate, "score", lambda game, color, players, days, empire=None: {"score": float(next(scores)), "score_d28": 0.0, "players": players, "share": 0.0, "phi": 1.0, "phi_nullkiller": 1.0, "heroes": 1, "heroes_nullkiller": 1.0, "eliminated": False, "won": False, "short": False, "ai_errors": 0})
	config = CampaignConfig(**base, eval_own_replicates=3)
	arms = plan(config)
	assert len(arms) == 36 and Counter(i for i, _ in arms) == {i: 3 for i in evaluate.EVAL_SETS["rep12"]}
	assert evaluate.replicates(arms) == [0] * 12 + [1] * 12 + [2] * 12
	row = evaluate.evaluate(config, SimpleNamespace(socket_for=lambda j: f"s{j}"), SimpleNamespace(eval_settings=lambda j: ()), version=7, epoch=1)
	games = setups(48)
	per = row["per_game"]
	assert len(per) == 36 and row["games_own"] == 36
	for g in per:
		setup_seed = games[g["setup"]][0]
		assert g["map"] == f"Maps/x{setup_seed}"  # (the setup's map for every replicate)
		assert (g["seed"] == setup_seed) == (g["replicate"] == 0)  # (replicate 0: the setup's own seed)
	assert len({(g["setup"], g["seed"]) for g in per}) == 36  # (no two games of a setup share their seeds)
	assert evaluate.set_of(per) == "rep12"
	charts = evaluate.set_charts(per, evaluate.EVAL_SETS["rep12"])
	assert charts["score_own"] == pytest.approx(np.mean([g["score"] for g in per]))  # (every replicate counted)
