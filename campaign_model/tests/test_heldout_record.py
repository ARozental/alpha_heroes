"""The fresh held-out's record (e5 2026-11-22): nk2_arrived keeps each held-out game's map, seed, players and size while
the held-out fills and writes nk2_heldout_games.json once it is fixed; games after it are not recorded."""
import json
import threading
from collections import Counter
from types import SimpleNamespace

import numpy as np

import campaign_model.scorer as scorer_module
from campaign_model.learner import CampaignLearner
from campaign_model.nk2_stream import NK2Stream


def test_heldout_games_recorded(tmp_path, monkeypatch):
	monkeypatch.setattr(scorer_module, "pair_groups", lambda game, key, *a, **k: [{"game": key, "trained": 2, "rows": [0, 1]}])
	stream = NK2Stream(heldout_games=2, heldout_rows=100, floor_games=0, heldout_path=tmp_path / "nk2_heldout.pkl")
	me = SimpleNamespace(nk2_stream=stream, config=SimpleNamespace(stage="scorer", nk2_keep_games=0), empire=None, out=tmp_path, version=7, lock=threading.Lock(), nk2_hosts=Counter())
	for n, seed in enumerate((11, 22, 33), 1):
		CampaignLearner.nk2_arrived(me, {"key": f"w0_n0_{n}_000123", "game": object(), "map": f"Maps/alpha_random/s36-p2-l2-random-{seed}", "seed": seed, "players": 2, "size": 36})
	assert stream.heldout is not None and len(stream.buffer) == 1
	rec = json.loads((tmp_path / "nk2_heldout_games.json").read_text())
	assert [g["seed"] for g in rec["games"]] == [11, 22] and rec["games"][0]["key"] == "w0_n0_1_000123" and rec["games"][0]["map"].endswith("-11")


def test_fresh_heldout_in_the_second_slot(tmp_path, monkeypatch):
	"""config.nk2_heldout_fresh: the first held-out (seen seeds) fixed, the next games fill the second slot
	(nk2_heldout_fresh.pkl), recorded; the buffer gets the games after it; games may start over the cap while it fills."""
	import pickle

	monkeypatch.setattr(scorer_module, "pair_groups", lambda game, key, *a, **k: [{"game": key, "trained": 2, "rows": [0, 1]}])
	pickle.dump([{"game": "w0_n0_1", "trained": 2, "rows": [0, 1]}], open(tmp_path / "nk2_heldout.pkl", "wb"))
	stream = NK2Stream(heldout_games=2, heldout_rows=100, floor_games=0, heldout_path=tmp_path / "nk2_heldout.pkl", daily_heldout_path=tmp_path / "nk2_heldout_fresh.pkl")
	stream.buffer = [{"game": f"old{i}", "trained": 2} for i in range(500)]
	stream.group_counts = [1] * 10  # (a group a game: 500 games in the buffer, over the cap)
	cfg = SimpleNamespace(stage="scorer", nk2_keep_games=0, nk2_heldout_fresh=True, nk2_buffer_cap_games=300)
	me = SimpleNamespace(nk2_stream=stream, config=cfg, empire=None, out=tmp_path, version=7, lock=threading.Lock(), nk2_hosts=Counter())
	for n, seed in enumerate((11, 22, 33), 1):
		if n == 1:
			assert stream.daily_heldout is None and stream.buffer_size() > 300 and CampaignLearner.nk2_room(me)  # (over the cap, filling: games start)
		CampaignLearner.nk2_arrived(me, {"key": f"w0_n0_{n}_000123", "game": object(), "map": f"m-{seed}", "seed": seed, "players": 2, "size": 36})
	assert {g["game"] for g in stream.daily_heldout} == {"w0_n0_1_000123", "w0_n0_2_000123"} and (tmp_path / "nk2_heldout_fresh.pkl").exists()
	assert len(stream.heldout) == 1 and stream.buffer[-1]["game"] == "w0_n0_3_000123"
	rec = json.loads((tmp_path / "nk2_heldout_games.json").read_text())
	assert [g["seed"] for g in rec["games"]] == [11, 22]
