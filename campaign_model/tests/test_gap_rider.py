"""The play's per-update instrument (e5 for the user, 2026-11-22 12:23: "something to track that can go up or down every
step, not only on our rare evals"): readings only. train.gap_readings (the belly credit's growth part by day before any
standardizing, each game-player weighted equally), each pass's policy loss, learner.phi_days_row; the columns finite on
a CPU update, and the update's weights bit-identical with the readings and with them replaced by nothing."""
import copy

import numpy as np
import pytest
import torch

DAYS = 28


def test_the_game_player_mean_weights_each_game_player_equally():
	from campaign_model.train import game_player_mean

	x = np.array([1.0, 1.0, 1.0, 4.0, np.nan])
	players = np.array([0, 0, 0, 1, 1])
	mean, se, n = game_player_mean(x, players)
	assert mean == pytest.approx(2.5) and n == 2 and se == pytest.approx(np.std([1.0, 4.0], ddof=1) / np.sqrt(2))
	assert game_player_mean(np.full(3, np.nan), np.arange(3))[2] == 0


def test_phi_at_days_reads_the_players_still_in_at_each_day():
	from campaign_model.learner import phi_days_row
	from campaign_model.records import Game
	from campaign_model.tests.test_labels import snapshot

	# the end of day d is the snapshot of day d + 1; blue knocked out (gold 0) from day 15's end on
	game = Game(ledgers={d: snapshot(d, 1000 * d, 1000 if d <= 15 else 0, blue_status=0 if d <= 15 else 1) for d in range(1, 24)})
	row = phi_days_row([(game, None)], __import__("campaign_model.empire", fromlist=["EmpireConfig"]).EmpireConfig())
	assert row["phi_d7_players"] == 2 and row["phi_d14_players"] == 2 and row["phi_d21_players"] == 1 and row["phi_d28_players"] == 0
	assert row["phi_d7"] == pytest.approx((8000 + 1000) / 2) and row["phi_d21"] == pytest.approx(22000) and row["phi_d28"] != row["phi_d28"]


def _setup():
	from campaign_model import constants as c
	from campaign_model.config import CampaignConfig
	from campaign_model.critic import Critic, critic_kwargs
	from campaign_model.model import build_model
	from campaign_model.model_v2 import PRIVILEGED_RIVALS
	from campaign_model.tests.test_critic import SMALL
	from campaign_model.tests.test_model_v2 import rich_inputs
	from campaign_model.tests.test_train import decisions_for
	from campaign_model.train import model_kwargs

	cfg = CampaignConfig(**SMALL, critic_net=True, batch_size=4, passes=2, critic_batch=4, value_weight=0.0, privileged_critic=False, credit="schedule", critic_days=DAYS, credit_belly=True, stage="policy")
	torch.manual_seed(4)
	policy = build_model(model_kwargs(cfg))
	critic = Critic(**critic_kwargs(cfg, model_kwargs(cfg)))
	n = 12
	x = rich_inputs(n, seed=4)
	decisions = decisions_for(policy.eval(), x)
	rng = np.random.default_rng(4)
	data = {
		"targets": rng.uniform(0.3, 0.7, (n, c.N_VALUE_OFFSETS)).astype(np.float32),
		"growth": (np.log(1000.0) + rng.normal(0, 0.3, (n, c.N_VALUE_OFFSETS))).astype(np.float32),
		"daily_t": rng.uniform(0.3, 0.7, (n, DAYS + 1)).astype(np.float32),
		"daily_z": (np.log(1000.0) + rng.normal(0, 0.3, (n, DAYS + 1))).astype(np.float32),
	}
	data["daily_t"][:3, 10:] = np.nan
	none = {"rivals": np.full((n, PRIVILEGED_RIVALS), -1, np.int64), "present": np.zeros((n, PRIVILEGED_RIVALS), np.float32), "share_logit": np.zeros(n, np.float32)}
	streams = (np.array([0] * 4 + [1] * 4 + [9] * 4, dtype=np.int64), np.array(list(range(4)) * 3, dtype=np.int64))
	return cfg, policy, critic, x, decisions, data, none, streams


def _run(cfg, policy, critic, x, decisions, data, none, streams):
	from campaign_model.critic import critic_optimizer
	from campaign_model.train import ppo_update

	torch.manual_seed(11)
	np.random.seed(11)
	m = copy.deepcopy(policy)
	crit = {"module": copy.deepcopy(critic), "optimizer": None, "rows": np.array([0, 3, 5], dtype=np.int64), **none, "pool": None, "frozen": True}
	crit["optimizer"] = critic_optimizer(crit["module"], cfg)
	metrics = ppo_update(m, torch.optim.Adam(m.parameters(), lr=1e-3), decisions, data["targets"], None, cfg, decode=lambda rows: {k: v[rows] for k, v in x.items()},
		growth=data["growth"], growth_real=data["growth"], labels=data["targets"], critic=crit, daily_real=(data["daily_t"], data["daily_z"]), belly_value=3.5, share_trust=0.4, streams=streams)[0]
	return m, metrics


def test_the_instruments_columns_are_finite_on_a_cpu_update_and_change_no_weight(monkeypatch):
	from campaign_model import train
	from campaign_model.learner import GAP_METRICS

	setup = _setup()
	with_rider, metrics = _run(*setup)
	for name in GAP_METRICS:
		if name == "policy_loss_pass3":  # (passes=2 here)
			assert metrics[name] != metrics[name]
			continue
		assert name in metrics and np.isfinite(metrics[name]), name
	assert metrics["gap_game_players"] == 3
	# the gap is the real growth less the forecast, day by day, at the same weighting
	assert metrics["growth_gap_d2"] == pytest.approx(metrics["real_growth_d2"] - metrics["forecast_d2"], abs=1e-5)  # (d_grow in float32)
	monkeypatch.setattr(train, "gap_readings", lambda *a, **k: {})
	without, bare = _run(*setup)
	assert "growth_gap_d0" not in bare
	assert all(torch.equal(a, b) for a, b in zip(with_rider.state_dict().values(), without.state_dict().values()))
