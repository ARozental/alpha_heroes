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


def test_the_belly_credit_weights_each_known_day_as_the_critic_and_renormalizes_a_row_short_of_days():
	from campaign_model.train import belly_credit

	n, k = 5, DAYS + 1
	parts = torch.zeros(n, k)
	parts[:, 3] = 1.0  # (a gain on day 3 alone)
	parts[1, 6:] = float("nan")  # (near a capped end: days 6.. unknown)
	parts[2] = float("nan")  # (nothing known)
	end = np.array([0.0, 0.0, 2.0, 0.0, float("nan")], dtype=np.float32)
	stats = {}
	a, comps = belly_credit(parts, end, 3.0, 0.10, stats)
	w, end_w = belly_weights(3.0, DAYS, 0.10)
	assert float(a[0]) == pytest.approx(w[3])  # (every day and the end known: weight w_3 on the day-3 gain)
	assert float(a[2]) == pytest.approx(2.0)  # (no day known: the end alone, renormalized)
	assert float(a[4]) == pytest.approx(w[3] / sum(w))  # (no end: the days renormalized)
	assert stats["credit_belly_weights"][:3] == [round(v, 4) for v in w[:3]] and stats["credit_belly_end_weight"] == pytest.approx(end_w)
	assert len(stats["credit_belly_rms"]) == k + 1 and torch.allclose(comps[0].sum(), a[0])


def test_an_update_in_belly_mode_credits_our_rows_by_the_daily_heads_reads_and_gates_per_day(capsys):
	"""config.credit_belly with a daily critic: the credit from our rows' daily labels less the critic's daily baselines at
	the learner's B, the readings (weights, each day's rms share, the gate's table per weighted day); at the first update
	with credit_gate, a weighted day over credit_gate_ratio stops the run before any step."""
	import copy

	from campaign_model import constants as c
	from campaign_model.config import CampaignConfig
	from campaign_model.critic import Critic, critic_kwargs, critic_optimizer
	from campaign_model.model import build_model
	from campaign_model.model_v2 import PRIVILEGED_RIVALS
	from campaign_model.tests.test_critic import SMALL
	from campaign_model.tests.test_model_v2 import rich_inputs
	from campaign_model.tests.test_train import decisions_for
	from campaign_model.train import CreditGateError, model_kwargs, ppo_update

	cfg = CampaignConfig(**SMALL, critic_net=True, batch_size=4, passes=1, critic_batch=4, value_weight=0.0, privileged_critic=False, credit="schedule", critic_days=DAYS, credit_belly=True)
	torch.manual_seed(4)
	policy = build_model(model_kwargs(cfg))
	critic = Critic(**critic_kwargs(cfg, model_kwargs(cfg)))
	n = 12
	x = rich_inputs(n, seed=4)
	decisions = decisions_for(policy.eval(), x)
	rng = np.random.default_rng(4)
	targets = rng.uniform(0.3, 0.7, (n, c.N_VALUE_OFFSETS)).astype(np.float32)
	growth = (np.log(1000.0) + rng.normal(0, 0.3, (n, c.N_VALUE_OFFSETS))).astype(np.float32)
	daily_t = rng.uniform(0.3, 0.7, (n, DAYS + 1)).astype(np.float32)
	daily_z = (np.log(1000.0) + rng.normal(0, 0.3, (n, DAYS + 1))).astype(np.float32)
	daily_t[:3, 10:] = np.nan
	none = {"rivals": np.full((n, PRIVILEGED_RIVALS), -1, np.int64), "present": np.zeros((n, PRIVILEGED_RIVALS), np.float32), "share_logit": np.zeros(n, np.float32)}
	decode = lambda rows: {k: v[rows] for k, v in x.items()}  # noqa: E731

	def run(config, gate=False, model=None, trust=1.0):
		m = model if model is not None else copy.deepcopy(policy)
		crit = {"module": copy.deepcopy(critic), "optimizer": None, "rows": np.array([0, 3, 5], dtype=np.int64), **none, "pool": None}
		crit["optimizer"] = critic_optimizer(crit["module"], config)
		return m, ppo_update(m, torch.optim.Adam(m.parameters(), lr=1e-3), decisions, targets, None, config, decode=decode, growth=growth, growth_real=growth, labels=targets,
			critic=crit, daily_real=(daily_t, daily_z), belly_value=3.0, credit_gate=gate, share_trust=trust)[0]

	_, metrics = run(cfg)
	assert metrics["credit_belly"] == 3.0 and metrics["credit_belly_last_day"] == 5 and len(metrics["credit_belly_rms"]) == DAYS + 2
	gate = metrics["credit_belly_gate"]
	assert [row[0] for row in gate] == [0, 1, 2, 3, 4, 5] and all(len(row[2]) == 6 for row in gate)
	assert "credit_share2_var_ratio" not in metrics  # (the four points off: horizons replaced)
	before = copy.deepcopy(policy)
	with pytest.raises(CreditGateError, match="belly"):
		run(dataclasses_replace(cfg, credit_gate_ratio=0.0, credit_gate_min_games=1), gate=True, model=before)
	assert all(torch.equal(a, b) for a, b in zip(before.parameters(), policy.parameters()))  # (stopped before any step)
	out = capsys.readouterr().out
	assert "campaign belly credit gate" in out and "campaign belly credit readings" in out and "fit(beta)" in out  # (the per-day readings beside the bootstrap gate)
	# (e5 for the user, 2026-11-21) the daily heads' fit on our rows each update, the learner's belly trust's; with no
	# trust measured (share_trust None), the first update's from its own rows: 12 rows a day, under the minimum: the floor
	assert len(metrics["value_parts_daily"]) == DAYS + 1 and metrics["value_rows_daily"][12] == n - 3
	_, first = run(cfg, trust=None)
	assert first["credit_belly_first_trust"] == cfg.trust_floor and first["credit_belly_first_ev"] != first["credit_belly_first_ev"]
	assert "the first trust 0.400" in capsys.readouterr().out


def test_the_belly_trust_reads_the_weighted_days_never_v5_or_v7():
	"""(e5 for the user, 2026-11-21) under credit_belly the share baseline's trust is the critic's daily heads' explained
	variance on our rows at the belly's weights (days outside the belly and the end left out), over trust_full_ev,
	floored, slowly averaged; V5 / V7's fit never enters. Unmeasured: credit_trust None (ppo_update reads its own rows);
	the first update's trust from its own rows, a weighted day with too few known rows left out, else the floor."""
	from types import SimpleNamespace

	from campaign_model.config import CampaignConfig
	from campaign_model.learner import CampaignLearner
	from campaign_model.train import belly_ev, belly_first_trust, belly_value_parts

	w = belly_weights(3.5, DAYS)[0]
	assert w[7] == 0.0 and w[6] > 0
	evs = [0.2] * 7 + [-5.0] * (DAYS - 6)  # (day 7 on: badly fit, weight 0)
	assert belly_ev(evs, w) == pytest.approx(0.2)
	assert belly_ev([None] * (DAYS + 1), w) is None
	assert belly_ev([0.1, None, 0.3] + [0.0] * (DAYS - 2), [1.0, 1.0, 1.0] + [0.0] * (DAYS - 2)) == pytest.approx(0.2)
	parts = [(0.8, 1.0)] * (DAYS + 1)  # (each day explains 0.2)
	assert belly_first_trust(parts, [500] * (DAYS + 1), w, 0.4, 0.4) == (pytest.approx(0.5), pytest.approx(0.2))
	assert belly_first_trust(parts, [500] * (DAYS + 1), w, 0.4, 0.6)[0] == 0.6  # (floored)
	assert belly_first_trust(parts, [10] * (DAYS + 1), w, 0.4, 0.4) == (0.4, None)  # (too few rows: the floor)
	logits = torch.zeros(50, DAYS + 1)
	targets = np.full((50, DAYS + 1), 0.5, np.float32)
	targets[:, 0] = np.linspace(0.3, 0.7, 50)
	targets[:20, 3] = np.nan
	fit, rows = belly_value_parts(logits, targets)
	assert rows[3] == 30 and fit[0][0] == pytest.approx(fit[0][1]) and fit[0][1] > 0  # (a constant forecast explains nothing)

	cfg = CampaignConfig(credit_belly=True, critic_days=DAYS)
	learner = SimpleNamespace(config=cfg, belly_rule=BellyRule(belly=3.5, days=DAYS), value_ev=[-3.0, -3.0], trust_ema=None, belly_pool=None, belly_ev=None, belly_trust_ema=None)
	assert CampaignLearner.credit_trust(learner) is None and CampaignLearner.trust(learner) == 0.0
	CampaignLearner._note_belly_ev(learner, {"value_parts_daily": [(0.7, 1.0)] * 7 + [(9.0, 1.0)] * (DAYS - 6)})
	assert learner.belly_ev == pytest.approx(0.3)  # (days 0-6 only: day 7 on, explaining -8, weigh nothing)
	assert CampaignLearner.trust(learner) == pytest.approx(0.75) and CampaignLearner.credit_trust(learner) == pytest.approx(0.75)  # (0.3 / trust_full_ev 0.4; V5 / V7's -3 nowhere)
	CampaignLearner._note_belly_ev(learner, {"value_parts_daily": [(0.9, 1.0)] * (DAYS + 1)})
	assert 0.1 < learner.belly_ev < 0.3 and learner.belly_trust_ema == pytest.approx(0.98 * 0.75 + 0.02 * CampaignLearner.trust_today(learner))
	off = SimpleNamespace(config=CampaignConfig(critic_days=DAYS), belly_rule=learner.belly_rule, value_ev=[0.2, 0.3], trust_ema=None, belly_ev=0.39, belly_trust_ema=None)
	assert CampaignLearner.trust(off) == pytest.approx(0.5)  # (credit_belly off: V5 / V7 as before, the worse 0.2 / 0.4)


def dataclasses_replace(cfg, **kw):
	import dataclasses

	return dataclasses.replace(cfg, **kw)


def test_our_own_rows_daily_labels_train_the_critics_daily_heads_and_stage_policy_holds_b():
	"""Stage C's need (e5, 2026-11-20): our rows' daily labels reach the critic's own steps (a day inside the belly moves
	on our rows alone, no pool); and with the critic frozen (campaign.stage "policy") the rule is fed nothing: B held."""
	import copy
	from types import SimpleNamespace

	from campaign_model import constants as c
	from campaign_model.config import CampaignConfig
	from campaign_model.critic import Critic, critic_kwargs, critic_optimizer
	from campaign_model.learner import CampaignLearner
	from campaign_model.model import build_model
	from campaign_model.model_v2 import PRIVILEGED_RIVALS
	from campaign_model.tests.test_critic import SMALL
	from campaign_model.tests.test_model_v2 import rich_inputs
	from campaign_model.tests.test_train import decisions_for
	from campaign_model.train import model_kwargs, ppo_update

	cfg = CampaignConfig(**SMALL, critic_net=True, batch_size=4, passes=1, critic_batch=4, value_weight=0.0, privileged_critic=False, credit="schedule", critic_days=DAYS)
	torch.manual_seed(6)
	policy, critic = build_model(model_kwargs(cfg)), Critic(**critic_kwargs(cfg, model_kwargs(cfg)))
	n = 8
	x = rich_inputs(n, seed=6)
	decisions = decisions_for(policy.eval(), x)
	rng = np.random.default_rng(6)
	targets = rng.uniform(0.3, 0.7, (n, c.N_VALUE_OFFSETS)).astype(np.float32)
	growth = (np.log(1000.0) + rng.normal(0, 0.3, (n, c.N_VALUE_OFFSETS))).astype(np.float32)
	daily = (rng.uniform(0.2, 0.8, (n, DAYS + 1)).astype(np.float32), (np.log(1000.0) + rng.normal(0, 0.5, (n, DAYS + 1))).astype(np.float32))
	none = {"rivals": np.full((n, PRIVILEGED_RIVALS), -1, np.int64), "present": np.zeros((n, PRIVILEGED_RIVALS), np.float32), "share_logit": np.zeros(n, np.float32)}
	crit = {"module": critic, "optimizer": critic_optimizer(critic, cfg), "rows": np.array([0, 3, 5], dtype=np.int64), **none, "pool": None, "belly": belly_weights(3.0, DAYS), "belly_value": 3.0}
	before = copy.deepcopy(critic.head.direct.weight.detach())
	ppo_update(policy, torch.optim.Adam(policy.parameters(), lr=1e-3), decisions, targets, None, cfg, decode=lambda rows: {k: v[rows] for k, v in x.items()},
		growth=growth, growth_real=growth, labels=targets, critic=crit, daily_real=daily)
	moved = (critic.head.direct.weight.detach() - before).abs().sum(dim=1)
	assert float(moved[[0, 1, 3]].min()) > 0 and float(moved[12]) == 0.0  # (days 0, 1, 3 on our rows; day 12 outside the belly)
	rule = BellyRule(belly=3.0, days=DAYS, window=2)
	learner = SimpleNamespace(belly_rule=rule, version=5)
	readings = {"critic_belly_readings": {"share": [0.8] * (DAYS + 1), "growth": [0.8] * (DAYS + 1), "end": 0.5}}
	CampaignLearner.belly_observe(learner, dict(readings), judge=False)
	assert rule.pending["end"] == []  # (stage policy: held)
	CampaignLearner.belly_observe(learner, dict(readings), judge=True)
	assert len(rule.pending["end"]) == 1


def test_a_window_counts_updates_when_the_held_outs_are_read_every_fifth_update():
	"""(config.critic_heldout_every 5) the window is 20 UPDATES with 4 readings, judged on their medians; an update without
	a reading is counted, nothing kept; a window with no reading is passed over; the count survives a restart."""
	rule = BellyRule(belly=3.0, days=DAYS, window=20, patience=5)
	for u in range(20):
		rule.observe(flat() if u % 5 == 4 else None)
	assert rule.windows == 1 and rule.best is not None and rule.count == 0
	for u in range(7):
		rule.observe(flat() if u % 5 == 4 else None)
	again = BellyRule(**rule.state())
	assert again.count == 7 and len(again.pending["end"]) == 1
	for u in range(20):
		rule.observe(None)  # (13 more updates end the window with its one reading; the next 7 begin another)
	assert rule.windows == 2
	empty = BellyRule(belly=3.0, days=DAYS, window=4)
	for _ in range(4):
		empty.observe(None)
	assert empty.windows == 0 and empty.best is None  # (no reading: not judged)


def test_the_ridge_reads_what_position_explains_out_of_fold_and_skill_is_the_critics_share_of_the_rest():
	"""ridge_r2_daily: a day whose change position explains reads a high out-of-fold R^2, a noise day ~0; r2_days in real
	units; skill = (R^2 critic - R^2 ridge) / (1 - R^2 ridge)."""
	from campaign_model.train import r2_days, ridge_r2_daily

	rng = np.random.default_rng(3)
	n, k = 600, 4
	X = rng.normal(size=(n, 14))
	games = np.array([f"g{i % 60}" for i in range(n)], dtype=object)
	share = np.stack([2 * X[:, 2] + rng.normal(0, 0.5, n), rng.normal(size=n), X[:, 3] + rng.normal(0, 1, n), rng.normal(size=n)], axis=1)
	valid = np.ones((n, k))
	ridge = ridge_r2_daily(X, games, np.arange(n), share, share, valid, valid)
	assert ridge["share"][0] > 0.9 and abs(ridge["share"][1]) < 0.05 and 0.3 < ridge["share"][2] < 0.7
	critic_r2 = r2_days(share, share * 0.0 + share[:, :1] * 0, valid)  # (a critic forecasting 0 everywhere: R^2 <= 0)
	assert all(r <= 0.01 for r in critic_r2)
	c, r = 0.5, 0.2
	assert (c - r) / (1 - r) == pytest.approx(0.375)


def test_a_held_rule_never_steps_up_and_the_hold_is_never_saved():
	"""config.belly_hold (the user, 2026-11-20 19:29): held, the same flat windows that step B up move nothing; the
	rule's state carries no hold (each start sets it from the line), and a restored, unheld rule steps up as before."""
	rule = BellyRule(belly=3.5, days=DAYS, window=4, patience=5, hold=True)
	for _ in range(12):
		assert window(rule, flat()) is None
	assert rule.belly == 3.5 and rule.stale >= 5
	assert "hold" not in rule.state()
	again = BellyRule(**rule.state())
	assert again.hold is False
	line = window(again, flat())
	assert line and "UP 3.50 -> 3.75" in line


def test_the_belly_gate_judges_each_cell_by_its_spread_over_games_and_reads_the_weighted_total(capsys):
	"""(e5 for the user, 2026-11-21: the 1.2 gate was a coin flip on one draw) each weighted day's share and growth cells
	resampled over games: the value equals var(real - baseline) / var(real) on all rows; a cell stops the run only
	when its 5th percentile is over the line (a clearly noisier baseline does; a draw near the line does not); a day
	known in too few games is printed and not judged; the weighted total combines the days as the credit does."""
	from campaign_model.train import CreditGateError, belly_gate_bootstrap

	rng = np.random.default_rng(3)
	weights = belly_weights(3.5, 8)[0]  # (days 0..6 weighted)
	n_games, per = 120, 40
	games = np.repeat(np.arange(n_games), per)
	n, K = games.size, len(weights)
	game_effect = rng.normal(0, 1, (n_games, K))[games]
	real_s = game_effect + rng.normal(0, 1, (n, K))
	f_s = 0.5 * real_s + rng.normal(0, 0.5, (n, K))  # (a good share forecast)
	real_g = game_effect + rng.normal(0, 1, (n, K))
	f_g = 0.5 * real_g + rng.normal(0, 0.5, (n, K))
	f_g[:, 3] = rng.normal(0, 0.7, n) * real_g[:, 3].std()  # (day 3's growth forecast: noise of 0.7 the real's spread, taken whole: ratio ~1.5)
	real_g[:, 6] = np.where(games < 10, real_g[:, 6], np.nan)  # (day 6 known in 10 games only)
	f_g[:, 6] = rng.normal(0, 3, n)  # (awful, but too few games to judge)
	w_mix = np.full(n, 0.3)
	rows, total = belly_gate_bootstrap(real_s, f_s, real_g, f_g, w_mix, weights, games, 0.4, 0.4, "none", 1.2)
	cell = {(name, k): (v, p5, p95, n_rows, g, judged) for name, k, w, v, p5, p95, n_rows, g, judged in rows}
	assert len(rows) == 14
	x, f = real_s[:, 1], f_s[:, 1]
	assert cell[("share", 1)][0] == pytest.approx(np.var(x - 0.4 * f) / np.var(x), rel=1e-9)
	x, f = real_g[:, 2], f_g[:, 2]
	assert cell[("growth", 2)][0] == pytest.approx(np.var(x - f) / np.var(x), rel=1e-9)
	assert cell[("growth", 3)][1] > 1.2 and cell[("share", 1)][2] < 1.0  # (clearly noisier; clearly cleaner)
	assert cell[("growth", 6)][4] == 10 and not cell[("growth", 6)][5]  # (10 games: not judged)
	with pytest.raises(CreditGateError, match="growth day 3"):
		belly_gate_bootstrap(real_s, f_s, real_g, f_g, w_mix, weights, games, 0.4, 0.4, "none", 1.2, check=True)
	out = capsys.readouterr().out
	assert "NOT JUDGED: under 30 games" in out and "THE WEIGHTED TOTAL" in out
	# a cell whose single draw is over the line but whose spread is not: no stop
	near = f_g.copy()
	near[:, 3] = 0.25 * real_g[:, 3] + rng.normal(0, 0.83, n_games)[games] * real_g[:, 3].std()  # (a game-level error: the ratio ~1.25, wide over 40 games)
	small = games < 40
	rows2, _ = belly_gate_bootstrap(real_s[small], f_s[small], real_g[small], near[small], w_mix[small], weights, games[small], 0.4, 0.4, "none", 1.2)
	v, p5 = next((v, p5) for name, k, w, v, p5, p95, *_ in rows2 if (name, k) == ("growth", 3))
	assert p5 < 1.2 < v  # (one draw over the line, its spread across it)
	belly_gate_bootstrap(real_s[small], f_s[small], real_g[small], near[small], w_mix[small], weights, games[small], 0.4, 0.4, "none", 1.2, check=True)  # (no stop)
	# the weighted total as the credit's days part: rows' known days at the belly's weights, w(day) between the two
	num_r = num_s = den = 0.0
	ok = np.isfinite(real_s) & np.isfinite(f_s) & np.isfinite(real_g) & np.isfinite(f_g)
	wk = np.asarray(weights)[None, :]
	res = w_mix[:, None] * (real_s - 0.4 * f_s) + (1 - w_mix[:, None]) * (real_g - f_g)
	real = w_mix[:, None] * real_s + (1 - w_mix[:, None]) * real_g
	num_s, num_r, den = (np.where(ok, wk * res, 0).sum(1), np.where(ok, wk * real, 0).sum(1), np.where(ok, wk, 0).sum(1))
	have = den > 0
	assert total[0] == pytest.approx(np.var(num_s[have] / den[have]) / np.var(num_r[have] / den[have]), rel=1e-9)
	assert total[1] <= total[0] <= total[2] and total[4] == n_games
	none, _ = belly_gate_bootstrap(real_s, f_s, real_g, f_g, w_mix, weights, games, 0.4, 0.4, "all", 1.2, check=True)  # (all fitted: nothing judged, no stop)
	assert not any(r[-1] for r in none)
