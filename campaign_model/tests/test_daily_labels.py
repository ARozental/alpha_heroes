"""The critic's daily heads' labels (config.critic_days; e5 for the user, 2026-11-19 20:33): the share's and the log
value's change to the end of day +0..+D; days 2, 5, 7 bit for bit today's labels; a day past a game's real end takes
the final result, a day past a game stopped at its cap stays unknown; the groups and the pool carry them; the NK2
stream's second held-out for them, the first kept as it is."""
import dataclasses

import numpy as np
import pytest

from campaign_model import constants as c
from campaign_model.critic_store import DAILY_KEYS, assemble, choose, game_groups
from campaign_model.labels import daily_offsets, growth_labels, share_change_labels
from campaign_model.nk2_stream import NK2Stream
from campaign_model.records import Game
from campaign_model.tests.test_critic_store import CHANGE, small_game
from campaign_model.tests.test_labels import decision, snapshot

DAYS = 28


def test_the_daily_labels_at_days_two_five_seven_are_todays_labels_bit_for_bit():
	game = small_game(days=12, per_day=2)
	daily_t, daily_z = share_change_labels(game, offsets=daily_offsets(DAYS)), growth_labels(game, offsets=daily_offsets(DAYS))
	assert daily_t.shape == (len(game.decisions), DAYS + 1) and daily_z.shape == daily_t.shape
	view = [c.VALUE_OFFSETS.index(k) for k in (2, 5, 7)]
	assert np.array_equal(daily_t[:, [2, 5, 7]], share_change_labels(game)[:, view], equal_nan=True)
	assert np.array_equal(daily_z[:, [2, 5, 7]], growth_labels(game)[:, view], equal_nan=True)


def test_a_day_past_the_real_end_takes_the_final_result_and_past_a_cap_stays_unknown():
	ended = Game(ledgers={1: snapshot(1, 1000, 1000), 2: snapshot(2, 1000, 1000)}, final=[{**snapshot(2, 4000, 1000, blue_status=1), "final": True}])
	ended.decisions = [decision("RED", 1)]
	t = share_change_labels(ended, offsets=daily_offsets(DAYS))
	assert np.isfinite(t).all() and (t[0, 2:] == t[0, -1]).all()  # (the end stands for every later day)
	capped = Game(ledgers={d: snapshot(d, 1000 * d, 1000) for d in range(1, 8)})  # (stopped: no player out)
	capped.decisions = [decision("RED", 2)]
	t, z = share_change_labels(capped, offsets=daily_offsets(DAYS)), growth_labels(capped, offsets=daily_offsets(DAYS))
	last = max(capped.ledgers) - 1
	known = [k for k in range(DAYS + 1) if 2 + k <= last]
	assert np.isfinite(t[0, known]).all() and np.isnan(t[0, max(known) + 1:]).all() and np.isnan(z[0, max(known) + 1:]).all()


def test_the_groups_and_the_pool_carry_the_daily_labels_and_an_older_group_reads_nan():
	game = small_game(days=12, per_day=2)
	daily = dataclasses.replace(CHANGE, critic_days=DAYS)
	plain, groups = game_groups(game, "g", CHANGE, rng=np.random.default_rng(1)), game_groups(game, "g", daily, rng=np.random.default_rng(1))
	assert all(not set(DAILY_KEYS) & set(g) for g in plain)
	for g in groups:
		assert g["targets_daily"].shape == (g["trained"], DAYS + 1)
		assert np.array_equal(g["targets_daily"][:, [2, 5, 7]], g["targets"], equal_nan=True)  # (no ladder in these: today's grades are the labels)
		assert np.array_equal(g["growth_daily"][:, [2, 5, 7]], g["growth"], equal_nan=True)
	pool = assemble(groups[:3] + plain[3:5], rng=np.random.default_rng(0))
	k = sum(g["trained"] for g in groups[:3])
	assert pool["targets_daily"].shape == (len(pool["decisions"]), DAYS + 1)
	assert np.isfinite(pool["targets_daily"][pool["train"][:k]]).any() and np.isnan(pool["targets_daily"][pool["train"][k:]]).all()
	kept = game_groups(game, "g", daily, rng=np.random.default_rng(1), keep=2)
	assert all(set(DAILY_KEYS) <= set(choose(g, np.random.default_rng(2))) for g in kept)
	assert "targets_daily" not in assemble(plain, rng=np.random.default_rng(0))
	with pytest.raises(ValueError, match="share_target"):
		game_groups(game, "g", dataclasses.replace(daily, share_target="share"))


def test_the_stream_fills_a_second_held_out_for_the_daily_heads_after_the_first_and_keeps_both(tmp_path):
	from campaign_model.tests.test_nk2_stream import groups_of

	first, second = tmp_path / "nk2_heldout.pkl", tmp_path / "nk2_heldout_daily.pkl"
	stream = NK2Stream(heldout_games=3, heldout_rows=12, floor_games=0, heldout_path=first, seed=3)
	for i in range(3):
		stream.put(f"g{i}", groups_of(f"g{i}", 8))
	old = [g["id"] for g in stream.heldout]
	daily = NK2Stream(heldout_games=3, heldout_rows=12, floor_games=0, heldout_path=first, seed=5, daily_heldout_path=second)
	assert [g["id"] for g in daily.heldout] == old and daily.daily_heldout is None
	for i in range(3, 6):
		daily.put(f"g{i}", groups_of(f"g{i}", 8))
	assert second.exists() and daily.buffer_games() == 0 and {g["game"] for g in daily.daily_heldout} <= {"g3", "g4", "g5"}
	daily.put("g6", groups_of("g6", 8))
	assert daily.buffer_games() == 1
	again = NK2Stream(heldout_games=3, heldout_rows=12, floor_games=0, heldout_path=first, seed=9, daily_heldout_path=second)
	assert [g["id"] for g in again.daily_heldout] == [g["id"] for g in daily.daily_heldout] and [g["id"] for g in again.heldout] == old
	assert NK2Stream(heldout_games=3, heldout_rows=12, floor_games=0, heldout_path=first).daily_heldout == []  # (none wanted)
