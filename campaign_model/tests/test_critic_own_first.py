"""config.critic_own_first (e5 2026-11-25 21:32, "own first"): in joint_mix, when the share's wanted own games exceed the
games kept for the critic, every kept game is taken and the NK2 take shrinks to hold the share (own x (1 - s) / s NK2
games' worth, at most nk2_rows, at least a tenth of it); off, the take and the wanted count as before."""
import threading
from types import SimpleNamespace

from campaign_model.config import CampaignConfig
from campaign_model.learner import OWN_FIRST_NK2_FLOOR, CampaignLearner

ROWS_A_GAME = 141  # (the live takes of 2026-11-25: 136-147 trained rows an NK2 game)


def _stream(games=300, room=None):
	"""An NK2 buffer of `games` games, one group a game at ROWS_A_GAME trained rows (the mean _mix_want reads)."""
	buffer = [{"game": f"n{i}", "trained": ROWS_A_GAME} for i in range(games)]
	return SimpleNamespace(lock=threading.Lock(), buffer=buffer, buffer_rows=games * ROWS_A_GAME, group_counts=[1.0] * 50, heldout=[{}],
		room_rows=lambda: games * ROWS_A_GAME if room is None else room)


def _learner(on, share, own_games, room=None):
	config = CampaignConfig(stage="joint_mix", nk2_rows=12000, critic_own_first=on)
	stash = [[{"game": f"o{i}", "trained": 110}] for i in range(own_games)]
	return SimpleNamespace(config=config, nk2_stream=_stream(room=room), joint_stash_groups=stash, own_share_now=share, version=2053)


def _take(lr):
	"""The critic step's two lines: the NK2 rows wanted, then whole NK2 games until that many rows, then the own take."""
	rows, lr.own_first_cut = CampaignLearner._nk2_take_rows(lr)
	n = -(-rows // ROWS_A_GAME)
	nk2 = [{"game": f"n{i}", "trained": ROWS_A_GAME} for i in range(n)]
	own, line = CampaignLearner._joint_own_take(lr, nk2)
	return rows, len({g["game"] for g in own}), line


def test_off_is_the_take_as_before():
	for share, own in ((0.15, 15), (0.15, 20), (0.25, 20), (0.15, 8), (0.5, 1)):
		lr = _learner(False, share, own)
		rows, taken, line = _take(lr)
		G = -(-12000 // ROWS_A_GAME)
		want = max(1, int(round(G * share / (1 - share))))
		assert rows == 12000 and taken == min(want, own) and "own first" not in line
		assert len(lr.joint_stash_groups) == own - taken


def test_on_at_015_with_its_games_is_as_off():
	for own in (15, 20):  # (15: _joint_stash keeps the wanted 15 of an update's 20; 20: games kept from before)
		on, off = _learner(True, 0.15, own), _learner(False, 0.15, own)
		r_on, t_on, l_on = _take(on)
		r_off, t_off, l_off = _take(off)
		assert (r_on, t_on) == (r_off, t_off) == (12000, 15)
		assert l_on.startswith(l_off) and "(not cut)" in l_on


def test_on_at_025_takes_all_20_and_60_nk2_games():
	lr = _learner(True, 0.25, 20)
	rows, taken, line = _take(lr)
	assert rows == 20 * 3 * ROWS_A_GAME and taken == 20  # (8,460 rows: 60 NK2 games' worth)
	assert "(cut)" in line and "the share by games taken 0.250" in line


def test_a_short_own_supply_shrinks_the_nk2_take():
	lr = _learner(True, 0.15, 8)  # (the 100th update's held-out renewal leaves 8 games)
	rows, taken, _ = _take(lr)
	assert taken == 8 and rows == int(round(8 * 0.85 / 0.15 * ROWS_A_GAME))  # (~45 games' worth, 6,392 rows)


def test_the_floor():
	lr = _learner(True, 0.5, 1)
	rows, taken, _ = _take(lr)
	assert rows == int(12000 * OWN_FIRST_NK2_FLOOR) and taken == 1


def test_critic_ready_judges_the_take_wanted():
	assert not CampaignLearner.critic_ready(_learner(False, 0.25, 20, room=9000))  # (off: a whole 12,000)
	assert CampaignLearner.critic_ready(_learner(True, 0.25, 20, room=9000))  # (on: 8,460 wanted)
	assert not CampaignLearner.critic_ready(_learner(True, 0.25, 20, room=8000))
	assert not CampaignLearner.critic_ready(_learner(True, 0.15, 15, room=9000))  # (not cut: 12,000 as off)


def test_other_stages_never_cut():
	lr = _learner(True, 0.25, 20)
	lr.config = CampaignConfig(stage="critic_mix", nk2_rows=12000, critic_own_first=True)
	assert CampaignLearner._nk2_take_rows(lr) == (12000, False)
