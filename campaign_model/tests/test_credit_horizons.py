"""The credit of four points (config.credit_horizons; e5 for the user, 2026-11-19: "ensuring equal effects is the
minimum"): each horizon's terms against today's 7-day credit, the calibrated baselines (config.credit_calibrated), the
four points' mix and its components, the update's readings (each point's share of the policy term's gradient)."""
import copy
from dataclasses import replace

import numpy as np
import pytest
import torch

from campaign_model import constants as c
from campaign_model.config import CampaignConfig
from campaign_model.model_v2 import CampaignModelV2
from campaign_model.tests.test_credit_segments import labels
from campaign_model.tests.test_model_v2 import decisions_for, rich_inputs
from campaign_model.train import GROWTH_CAP, SHARE_CHANGE_CAP, calibrated_baseline, four_point, horizon_terms, make_optimizer, ppo_update, share_baseline

CONFIG = CampaignConfig(batch_size=4, passes=1, model_architecture="v2", credit="schedule", share_target="change")


def test_the_calibrated_baseline_is_least_squares_with_beta_in_0_1_and_never_adds_variance():
	g = torch.Generator().manual_seed(1)
	f = torch.randn(4000, generator=g)
	real = 0.3 * f + torch.randn(4000, generator=g)
	b, alpha, beta = calibrated_baseline(real, f)
	assert beta == pytest.approx(0.3, abs=0.05) and float((real - b).var()) <= float(real.var())
	wide = 4.0 * f  # (a forecast swinging 4x: the trust's 0.4 would add variance, the fit does not)
	_, _, beta_wide = calibrated_baseline(real, wide)
	assert beta_wide == pytest.approx(0.3 / 4.0, abs=0.02)
	assert float((real - 0.4 * wide).var()) > float(real.var()) > float((real - calibrated_baseline(real, wide)[0]).var())
	b_anti, alpha_anti, beta_anti = calibrated_baseline(real, -f)
	assert beta_anti == 0.0 and torch.allclose(b_anti, torch.full_like(real, float(real.mean())))
	real_nan = real.clone()
	real_nan[:10] = float("nan")
	b_nan, _, _ = calibrated_baseline(real_nan, f)
	assert torch.isfinite(b_nan).all()


def test_uncalibrated_the_7_day_point_is_todays_credit_and_the_readings_are_there():
	n = 40
	targets, growth = labels(n, seed=3)
	targets[5, 1:] = np.nan
	growth[6, 2] = np.nan
	value_k, growth_k = torch.randn(n, c.N_VALUE_OFFSETS), torch.randn(n, c.N_VALUE_OFFSETS)
	log_phi = torch.randn(n) * 0.1
	share, grow, stats = horizon_terms(targets, growth, value_k, growth_k, log_phi, 0.4)
	real7 = torch.from_numpy(targets[:, -1]) * 2 * SHARE_CHANGE_CAP - SHARE_CHANGE_CAP
	predicted7 = torch.sigmoid(value_k[:, -1]) * 2 * SHARE_CHANGE_CAP - SHARE_CHANGE_CAP
	today_share = real7 - share_baseline(real7, predicted7, 0.4)
	today_grow = (torch.from_numpy(growth[:, -1]) - log_phi).clamp(-GROWTH_CAP, GROWTH_CAP) - (torch.sigmoid(growth_k[:, -1]) * 2 * GROWTH_CAP - GROWTH_CAP)
	both = torch.isfinite(today_share)
	assert torch.allclose(share[:, 2][both], today_share[both], atol=1e-5) and torch.equal(torch.isfinite(share[:, 2]), both)
	known = torch.isfinite(today_grow)
	assert torch.allclose(grow[:, 2][known], today_grow[known], atol=1e-5)
	assert not torch.isfinite(share[5, 1:]).any() and torch.isfinite(share[5, 0])
	for name in ("share", "growth"):
		for h in (2, 5, 7):
			for what in ("alpha", "beta", "var_ratio", "rho", "s"):
				assert f"credit_{name}{h}_{what}" in stats
	assert stats["credit_share7_beta"] == 0.4 and stats["credit_growth7_beta"] == 1.0 and stats["credit_growth7_alpha"] == 0.0
	_, _, calibrated = horizon_terms(targets, growth, value_k, growth_k, log_phi, 0.4, calibrated=True)
	assert all(0.0 <= calibrated[f"credit_{t}{h}_beta"] <= 1.0 for t in ("share", "growth") for h in (2, 5, 7))
	assert all(calibrated[f"credit_{t}{h}_var_ratio"] <= 1.0 + 1e-4 for t in ("share", "growth") for h in (2, 5, 7))


def test_four_points_each_standardized_at_their_weights_rows_keep_their_known_points():
	g = torch.Generator().manual_seed(2)
	parts = torch.randn(50, 3, generator=g) * torch.tensor([1.0, 3.0, 10.0])  # (three spreads: the points enter alike)
	parts[0, 1:] = float("nan")  # (near the game's end: the 2-day point alone)
	parts[1] = float("nan")
	end = np.random.default_rng(3).standard_normal(50).astype(np.float32) * 5
	end[1] = np.nan  # (no point at all: no credit)
	advantage, components = four_point(parts, end, (0.25, 0.25, 0.25, 0.25))
	assert not torch.isfinite(advantage[1]) and torch.isfinite(advantage[0])
	z2 = (parts[:, 0][torch.isfinite(parts[:, 0])] - parts[:, 0][torch.isfinite(parts[:, 0])].mean()) / (parts[:, 0][torch.isfinite(parts[:, 0])].std() + 1e-8)
	assert torch.isclose(advantage[0], (0.25 * z2[0] + 0.25 * components[0, 3] / components[0, 3] * float((end[0] - np.nanmean(end)) / np.nanstd(end, ddof=1))) / 0.5, atol=1e-3)
	rows = torch.isfinite(advantage)
	assert torch.allclose(components[rows].sum(dim=1), advantage[rows], atol=1e-6)
	full = rows & torch.isfinite(parts).all(dim=1)
	spreads = components[full].std(dim=0)
	assert float(spreads.max() / spreads.min()) < 1.5  # (equal weights: the points' terms alike in spread whatever their units)
	only_two, _ = four_point(parts, end, (1.0, 0.0, 0.0, 0.0))
	z = torch.full((50,), float("nan"))
	known = torch.isfinite(parts[:, 0])
	z[known] = z2
	assert torch.allclose(only_two[known], z[known], atol=1e-5)


def update(model, decisions, x, config):
	torch.manual_seed(7)
	m = copy.deepcopy(model)
	optimizer = make_optimizer(m, config)
	n = len(decisions)
	targets, growth = labels(n)
	metrics, _ = ppo_update(m, optimizer, decisions, targets, None, config, decode=lambda rows: {k: v[rows] for k, v in x.items()}, advantages=np.zeros(n, np.float32),
		growth=growth, growth_real=growth, labels=targets)
	return m, metrics


@pytest.fixture(scope="module")
def setup():
	torch.manual_seed(5)
	model = CampaignModelV2(dim=32, cell_dim=8, layers=1)
	x = rich_inputs(8, seed=6)
	return model, x, decisions_for(model.eval(), x)


def test_off_changes_nothing_and_on_reports_each_points_gradient_share(setup):
	model, x, decisions = setup
	plain, off = update(model, decisions, x, CONFIG)
	assert not any(k.startswith("credit_") for k in off)
	moved, on = update(model, decisions, x, replace(CONFIG, credit_horizons=True))
	shares = [on[f"credit_grad_share_{p}"] for p in ("2", "5", "7", "end")]
	assert all(np.isfinite(s) and s >= 0 for s in shares) and sum(shares) == pytest.approx(1.0)
	assert shares[3] == 0.0  # (no end labels here: the end point is never known)
	assert {"credit_share2_var_ratio", "credit_growth7_beta", "credit_point_2_sd", "credit_point_7_known"} <= set(on)
	assert {"credit_share2_n", "credit_abs_adv_all4", "credit_abs_adv_fewer", "credit_rows_all4_share", "credit_point_end_known"} <= set(on)  # (e5's readings: the sample size, item 5)
	assert any(not torch.equal(a, b) for (_, a), (_, b) in zip(plain.named_parameters(), moved.named_parameters()))
	_, calibrated = update(model, decisions, x, replace(CONFIG, credit_horizons=True, credit_calibrated=True))
	assert all(0.0 <= calibrated[f"credit_share{h}_beta"] <= 1.0 for h in (2, 5, 7))


def test_the_credit_gate_prints_every_term_and_stops_an_uncalibrated_baseline_that_adds_variance(setup, capsys):
	"""(e5, 2026-11-19) the policy's first update, before any step: rho, s and the variance ratio of the six terms;
	uncalibrated, a ratio over credit_gate_ratio stops the run; calibrated, it cannot (its ratio is at most 1)."""
	from campaign_model.train import CreditGateError, credit_gate_check

	stats = {f"credit_{t}{h}_{w}": 0.5 for t in ("share", "growth") for h in (2, 5, 7) for w in ("rho", "s", "var_ratio", "beta")}
	credit_gate_check(stats, calibrated=False)
	assert capsys.readouterr().out.count(" rho ") == 6
	stats["credit_growth5_var_ratio"] = 11.6
	with pytest.raises(CreditGateError, match="growth5"):
		credit_gate_check(stats, calibrated=False)
	credit_gate_check(stats, calibrated=True)  # (printed, not stopped)
	model, x, decisions = setup
	torch.manual_seed(7)
	m = copy.deepcopy(model)
	n = len(decisions)
	targets, growth = labels(n)
	before = [p.detach().clone() for p in m.parameters()]
	config = replace(CONFIG, credit_horizons=True, credit_gate_ratio=0.0)  # (any ratio over 0: the gate stops it)
	with pytest.raises(CreditGateError):
		ppo_update(m, make_optimizer(m, config), decisions, targets, None, config, decode=lambda rows: {k: v[rows] for k, v in x.items()}, advantages=np.zeros(n, np.float32),
			growth=growth, growth_real=growth, labels=targets, credit_gate=True)
	assert all(torch.equal(a, b) for a, b in zip(before, m.parameters()))  # (before any step)


def test_the_gate_reads_the_share_terms_at_the_trust_the_run_will_use(capsys):
	"""(e5's review, item 1) at the first update the trust is 0 and the share terms' ratio reads 1 by construction; from
	the second the trust is at least trust_floor: the gate reads 1 - 2 t rho s + t^2 s^2 at t = max(trust, floor)."""
	from campaign_model.train import CreditGateError, credit_gate_check

	stats = {f"credit_{t}{h}_{w}": v for t in ("share", "growth") for h in (2, 5, 7) for w, v in (("rho", 0.3), ("s", 0.4), ("var_ratio", 0.9), ("beta", 1.0))}
	for h in (2, 5, 7):
		stats[f"credit_share{h}_var_ratio"], stats[f"credit_share{h}_beta"] = 1.0, 0.0  # (the first update: trust 0)
	credit_gate_check(stats, calibrated=False, share_trust=0.0, trust_floor=0.4)  # (the smoke's sizes: 1 - .096 + .0256 = .93)
	assert stats["credit_share2_var_ratio_at_trust"] == pytest.approx(1 - 2 * 0.4 * 0.3 * 0.4 + 0.16 * 0.16)
	assert "(at trust 0.40: 0.93)" in capsys.readouterr().out
	stats["credit_share5_rho"], stats["credit_share5_s"] = 0.2, 3.0  # (an NK2-trained critic's wide forecasts)
	with pytest.raises(CreditGateError, match=r"share5 \(ratio 1.96\)"):
		credit_gate_check(stats, calibrated=False, share_trust=0.0, trust_floor=0.4)
	credit_gate_check(stats, calibrated=True, share_trust=0.0, trust_floor=0.4)  # (calibrated: no trust in it, no stop)


def test_credit_calibrated_is_a_mode_and_the_staged_lines_words_still_parse():
	"""(e5 for the user, 2026-11-19 19:11) "none", "growth", "all"; the earlier flag's true/false read as all/none, so a
	staged line's campaign.credit_calibrated=false still parses (with_overrides of a str field keeps the word)."""
	from battle_model.train import TrainConfig, with_overrides
	from campaign_model.train import calibration_mode

	assert [calibration_mode(v) for v in (False, True, None, "false", "TRUE", "none", "growth", "All", "0", "1")] == ["none", "all", "none", "none", "all", "none", "growth", "all", "none", "all"]
	with pytest.raises(ValueError, match="credit_calibrated"):
		calibration_mode("growht")
	assert CampaignConfig().credit_calibrated == "none"
	for word, mode in (("false", "none"), ("true", "all"), ("growth", "growth")):
		config = with_overrides(TrainConfig(), [f"campaign.credit_calibrated={word}"])
		assert calibration_mode(config.campaign.credit_calibrated) == mode


def test_mode_growth_fits_the_growth_terms_only_and_every_mode_reads_the_fit():
	"""Mode "growth": the growth terms by calibrated_baseline (beta in [0, 1], ratio at most 1), the share terms on the
	trust as in "none". In every mode each term reads fit_beta and fit_ratio on its own rows: the fit's 1 - rho^2 when
	beta is inside [0, 1], and equal to the run's own beta and ratio where the mode fits that term."""
	n = 400
	targets, growth = labels(n, seed=5)
	g = torch.Generator().manual_seed(4)
	value_k, growth_k = torch.randn(n, c.N_VALUE_OFFSETS, generator=g), torch.randn(n, c.N_VALUE_OFFSETS, generator=g) * 3.0
	log_phi = torch.zeros(n)
	runs = {mode: horizon_terms(targets, growth, value_k, growth_k, log_phi, 0.4, calibrated=mode) for mode in ("none", "growth", "all")}
	for h in (2, 5, 7):
		none, grow_only, every = (runs[m][2] for m in ("none", "growth", "all"))
		for stats in (none, grow_only, every):  # (the fit's readings whatever the mode, the same rows: the same numbers)
			for t in ("share", "growth"):
				assert stats[f"credit_{t}{h}_fit_beta"] == pytest.approx(none[f"credit_{t}{h}_fit_beta"])
				assert stats[f"credit_{t}{h}_fit_ratio"] == pytest.approx(none[f"credit_{t}{h}_fit_ratio"], abs=1e-6)
				assert stats[f"credit_{t}{h}_fit_ratio"] <= 1.0 + 1e-5
		assert grow_only[f"credit_share{h}_beta"] == 0.4 and grow_only[f"credit_share{h}_var_ratio"] == pytest.approx(none[f"credit_share{h}_var_ratio"])
		assert grow_only[f"credit_growth{h}_beta"] == pytest.approx(none[f"credit_growth{h}_fit_beta"]) and none[f"credit_growth{h}_beta"] == 1.0
		assert grow_only[f"credit_growth{h}_var_ratio"] == pytest.approx(none[f"credit_growth{h}_fit_ratio"], abs=1e-5)
		assert every[f"credit_share{h}_var_ratio"] == pytest.approx(none[f"credit_share{h}_fit_ratio"], abs=1e-5)
		rho, beta = none[f"credit_growth{h}_rho"], none[f"credit_growth{h}_fit_beta"]
		if 0.0 < beta < 1.0:
			assert none[f"credit_growth{h}_fit_ratio"] == pytest.approx(1.0 - rho * rho, abs=0.01)
	assert torch.equal(torch.isfinite(runs["growth"][0]), torch.isfinite(runs["none"][0])) and torch.allclose(runs["growth"][0].nan_to_num(), runs["none"][0].nan_to_num())


def test_the_gate_in_mode_growth_gates_the_share_terms_and_prints_the_fit(capsys):
	"""Mode "growth": the share terms gated at max(trust, floor) as in "none"; every term printed with its fit."""
	from campaign_model.train import CreditGateError, credit_gate_check

	stats = {f"credit_{t}{h}_{w}": v for t in ("share", "growth") for h in (2, 5, 7) for w, v in (("rho", 0.3), ("s", 0.4), ("var_ratio", 0.9), ("beta", 1.0), ("fit_beta", 0.75), ("fit_ratio", 0.91))}
	credit_gate_check(stats, calibrated="growth", share_trust=0.0, trust_floor=0.4)
	out = capsys.readouterr().out
	assert "the growth terms calibrated" in out and out.count("(if fitted: beta 0.75 ratio 0.91)") == 6 and "(at trust 0.40: 0.93)" in out
	stats["credit_share5_rho"], stats["credit_share5_s"] = 0.2, 3.0
	with pytest.raises(CreditGateError, match=r"share5 \(ratio 1.96\).*credit_calibrated=growth"):
		credit_gate_check(stats, calibrated="growth", share_trust=0.0, trust_floor=0.4)
	credit_gate_check(stats, calibrated="all", share_trust=0.0, trust_floor=0.4)  # (all six fitted: printed, never stopped)
