"""The belly (campaign_model/belly.py; the user, 2026-11-19 20:42): Poisson day weights with the end at exactly
belly_end_share and smooth in B; the ruler R(B); the rule that moves B only on the critic's own readings (still
improving: never; flat: one step after `patience` windows; a step whose old days' ruler then rises: back, and a
cool-down; its state through a restart); the belly's loss on today's scale."""
import numpy as np
import pytest
import torch

from campaign_model.belly import BellyRule, belly_max, belly_weights, ninety_day, ruler

DAYS = 28


def test_the_weights_sum_to_one_the_end_takes_exactly_its_share_and_move_smoothly_with_b():
	for b in (1.0, 2.0, 3.0, 4.5, 7.0, 15.0):
		w, end = belly_weights(b, DAYS, 0.10)
		assert len(w) == DAYS + 1 and sum(w) + end == pytest.approx(1.0) and end == pytest.approx(0.10)
		last = max(k for k, v in enumerate(w) if v > 0)
		assert last == ninety_day(b) and all(v == 0 for v in w[last + 1:])  # (the straddling day the last with weight)
	w3, _ = belly_weights(3.0, DAYS)
	assert int(np.argmax(w3)) in (2, 3) and w3[0] < 0.06  # (B 3: the peak at days 2-3, day 0 ~5%)
	grid = np.arange(2.0, 6.0, 0.01)
	rows = np.array([belly_weights(b, DAYS)[0] for b in grid])
	assert np.abs(np.diff(rows, axis=0)).max() < 0.01  # (no jump when the 90% day changes)
	w40, end40 = belly_weights(40.0, DAYS)  # (mass past the last day: to the end)
	assert end40 > 0.5 and sum(w40) + end40 == pytest.approx(1.0)


def test_belly_max_is_the_largest_step_whose_ninety_day_is_inside():
	top = belly_max(DAYS, 0.10, 0.25)
	assert ninety_day(top) <= DAYS < ninety_day(top + 0.25) and top > 15


def test_the_ruler_is_the_weighted_unexplained_share_and_skips_unknown_days():
	ones = {"share": [1.0] * (DAYS + 1), "growth": [1.0] * (DAYS + 1), "end": 1.0}
	assert ruler(ones, 3.0, DAYS, 0.10, 0.5) == pytest.approx(1.0)
	half = {"share": [0.5] * (DAYS + 1), "growth": [0.5] * (DAYS + 1), "end": 1.0}
	assert ruler(half, 3.0, DAYS, 0.10, 0.5) == pytest.approx(0.9 * 0.5 + 0.1)
	gaps = {"share": [0.5] * 3 + [float("nan")] * (DAYS - 2), "growth": [0.5] * 3 + [float("nan")] * (DAYS - 2), "end": 1.0}
	assert ruler(gaps, 3.0, DAYS, 0.10, 0.5) == pytest.approx(0.9 * 0.5 + 0.1)  # (the known days renormalized)


def window(rule, readings, n=None):
	"""One window of identical updates; the move's line or None."""
	line = None
	for _ in range(n or rule.window):
		line = rule.observe(readings) or line
	return line


def flat(level=0.8, early=None):
	"""Readings: every output at `level`, the days 0..4 at `early` if given (the old belly's days)."""
	share = [level] * (DAYS + 1)
	if early is not None:
		share[:5] = [early] * 5
	return {"share": share, "growth": list(share), "end": level}


def test_still_improving_never_moves():
	rule = BellyRule(belly=3.0, days=DAYS, window=4)
	level = 0.9
	for _ in range(30):
		assert window(rule, flat(level)) is None
		level *= 0.99  # (1% better each window: a new best every time)
	assert rule.belly == 3.0 and rule.moves == []


def test_flat_takes_one_step_after_patience_windows_and_no_more_before_the_next_patience():
	rule = BellyRule(belly=3.0, days=DAYS, window=4, patience=5)
	assert window(rule, flat()) is None  # (the first window: the best)
	for _ in range(4):
		assert window(rule, flat()) is None
	line = window(rule, flat())
	assert line and "UP 3.00 -> 3.25" in line and rule.belly == 3.25 and rule.prev == 3.0
	for _ in range(4):  # (flat at the new B: no second step before another five windows)
		assert window(rule, flat()) is None
	assert rule.belly == 3.25


def test_a_step_whose_old_days_ruler_rises_goes_back_with_a_cool_down():
	rule = BellyRule(belly=3.0, days=DAYS, window=4, patience=5, cooldown=20)
	for _ in range(6):
		window(rule, flat())
	assert rule.belly == 3.25 and rule.k_best == pytest.approx(ruler(flat(), 3.0, DAYS, 0.10, 0.5))
	assert window(rule, flat(early=0.85)) is None  # (the old days 6% worse: one window, not yet)
	line = window(rule, flat(early=0.85))
	assert line and "DOWN 3.25 -> 3.00" in line and rule.belly == 3.0 and rule.cool == 20 and rule.prev is None
	for _ in range(19):  # (the cool-down: flat, but no UP)
		assert window(rule, flat(early=0.85)) is None
	assert rule.belly == 3.0


def test_the_rules_state_survives_a_restart_mid_window():
	rule = BellyRule(belly=3.0, days=DAYS, window=4, patience=5)
	for _ in range(5):
		window(rule, flat())
	rule.observe(flat())
	rule.observe(flat())  # (two updates into the sixth window)
	again = BellyRule(**rule.state())
	assert again.state() == rule.state()
	assert window(again, flat(), n=2) and again.belly == 3.25  # (the window completes after the restart and steps)
	assert BellyRule(belly=0.5, days=DAYS).belly == 0.5 and BellyRule(belly=1.0, days=DAYS, step=0.25, floor=1.0).top >= 1.0


def test_the_bellys_loss_is_a_weighted_mean_on_todays_scale():
	"""Every output at the same excess loss L: the belly's loss is L, as today's (the per-head mean over its 3 + 3 g + 1
	weighted heads) is: one scale."""
	from campaign_model.train import critic_loss

	n, k = 8, DAYS + 1
	t = torch.full((n, k), 0.5)
	logit = torch.full((n, k), 0.7)  # (the same miss on every head)
	phi = torch.full((n,), 1000.0)
	growth_abs = torch.log(phi).unsqueeze(-1).expand(n, k).clone()  # (no growth: the scaled target 0.5)
	end, ev = torch.full((n,), 0.5), torch.ones(n)
	out = {"value_logit": logit[:, :3], "growth_logit": logit[:, :3], "end_logit": torch.full((n,), 0.7), "value_daily_logit": logit, "growth_daily_logit": logit}
	ones3, onesk = torch.ones(n, 3), torch.ones(n, k)
	today = critic_loss(out, phi, t[:, :3], ones3, growth_abs[:, :3], ones3, end, ev, None, 0.5)
	belly = belly_weights(3.0, DAYS)
	ours = critic_loss(out, phi, t[:, :3], ones3, growth_abs[:, :3], ones3, end, ev, None, 0.5, daily=(t, onesk, growth_abs, onesk), belly=belly)
	assert float(ours) == pytest.approx(float(today), rel=1e-5)
	far = onesk.clone()
	far[:, 4:] = 0  # (only days 0-3 known: the known days renormalized, the scale the same)
	assert float(critic_loss(out, phi, t[:, :3], ones3, growth_abs[:, :3], ones3, end, ev, None, 0.5, daily=(t, far, growth_abs, far), belly=belly)) == pytest.approx(float(today), rel=1e-5)
