"""config.batch_by_game / game_equal_weight (the user, 2026-11-24 12:1x: "What I'm against is having the same game in
multiple backprops"): train.game_order's groups (every game in one step, every decision at most once, the left-out rows
a run's odd last alone, each game's weight equal), and ppo_update with it: one pass, one step a group, every decision
decoded once, and at rate 0 the K steps' gradients sum (each at its group's share of the rows) to one step over every
game's."""
import copy

import numpy as np
import torch

from campaign_model import constants as c
from campaign_model.config import CampaignConfig
from campaign_model.model_v2 import CampaignModelV2
from campaign_model.tests.test_model_v2 import _KeptGradient, decisions_for, rich_inputs
from campaign_model.train import game_order, ppo_update


def synthetic(seed=0, games=20):
	rng = np.random.default_rng(seed)
	stream, position = [], []
	for g in range(games):
		for color in range(int(rng.integers(2, 5))):
			n = int(rng.integers(50, 900))
			stream += [g * 8 + color] * n
			position += list(range(n))
	perm = rng.permutation(len(stream))
	return np.array(stream)[perm], np.array(position)[perm]


def test_game_order_puts_every_game_in_one_step_and_every_decision_once():
	stream, position = synthetic()
	np.random.seed(1)
	order, bounds, splits, weight, stats = game_order(stream, position, 8, 2, 512, 4, equal_weight=True)
	game = stream // 8
	live = weight > 0  # (the pads: copies at weight 0)
	assert len(set(order[live].tolist())) == int(live.sum()) and set(order[~live].tolist()) <= set(order[live].tolist())  # (every decision at most once; a pad a copy)
	runs = len(np.unique(stream))
	assert len(stream) - int(live.sum()) == stats["left_out"] <= runs and stats["pads"] == int((~live).sum())  # (left out: at most a run's one odd last row)
	seen = {}
	for j, (a, b) in enumerate(bounds):
		for g in set(game[order[a:b]].tolist()):
			assert seen.setdefault(g, j) == j  # (a game in one step only)
		assert splits[j][0][0] == 0 and splits[j][-1][1] == b - a and all(e - s == 512 for s, e in splits[j])  # (every micro-batch full)
		for s, e in splits[j]:  # (each micro-batch step-major: step 1 of a sequence is the next record of the same player)
			rows = order[a + s : a + e].reshape(2, -1)
			assert (stream[rows[0]] == stream[rows[1]]).all() and (position[rows[1]] == position[rows[0]] + 1).all()
		w, gg = weight[a:b], game[order[a:b]]
		totals = [float(w[gg == g].sum()) for g in set(gg.tolist())]
		assert max(totals) - min(totals) < 1e-3 and abs(float(w[w > 0].mean()) - 1.0) < 1e-5
	assert len(seen) == len(set(game.tolist()))


def fixture(n=48):
	torch.manual_seed(5)
	x = rich_inputs(n, 9)
	x["g_kind"][:] = c.DecisionKind.TURN
	x["mem"][:] = np.random.default_rng(10).integers(-c.MEMORY_SCALE // 2, c.MEMORY_SCALE // 2, x["mem"].shape)
	games = 4
	streams = (np.repeat(np.arange(games) * 8, n // games), np.tile(np.arange(n // games), games))
	start = CampaignModelV2(dim=32, cell_dim=8, layers=1)
	with torch.no_grad():
		for p in start.parameters():
			p.add_(0.05 * torch.randn_like(p))
	decisions = decisions_for(start.eval(), x)
	targets = np.full((n, c.N_VALUE_OFFSETS), 0.6, dtype=np.float32)
	advantages = np.linspace(-1, 1, n).astype(np.float32)
	return x, streams, start, decisions, targets, advantages


def run(batch_size, x, streams, start, decisions, targets, advantages, **extra):
	m = copy.deepcopy(start)
	optimizer = _KeptGradient(m.parameters())
	decoded = []

	def decode(rows):
		decoded.append(np.asarray(rows).copy())
		return {k: v[rows] for k, v in x.items()}

	np.random.seed(3)
	torch.manual_seed(0)
	config = CampaignConfig(batch_size=batch_size, micro_batches=2, passes=3, memory_steps=2, model_architecture="v2", target_kl=0.0, grad_clip=1e9, batch_by_game=True, **extra)
	metrics, _ = ppo_update(m, optimizer, decisions, targets, None, config, decode=decode, advantages=advantages, streams=streams)
	return optimizer.kept, metrics, decoded


def test_one_pass_one_step_a_group_and_every_decision_decoded_once():
	x, streams, start, decisions, targets, advantages = fixture()
	kept, metrics, decoded = run(16, x, streams, start, decisions, targets, advantages)
	n = len(decisions)
	assert len(kept) == max(1, round(n / 16)) == metrics["steps"]  # (one pass: K steps, not 3 x)
	stepped = np.concatenate(decoded)
	in_steps = stepped[len(stepped) - (n + metrics.get("pads", 8)) :]  # (the prepass decodes every row first; the steps' rows then, pads among them)
	assert set(in_steps.tolist()) == set(range(n))  # (every decision stepped: 4 games of 12 rows, even runs, none left out)


def test_at_rate_0_the_steps_sum_to_one_step_over_every_game():
	x, streams, start, decisions, targets, advantages = fixture()
	n = len(decisions)
	split, _, decoded = run(16, x, streams, start, decisions, targets, advantages)
	whole, _, _ = run(64, x, streams, start, decisions, targets, advantages)  # (K = 1: every game in one step)
	assert len(whole) == 1 and len(split) == 3
	rows = [12 * 2, 12, 12]  # (game_groups: 4 games of 12 rows into 3 groups, the first takes two)
	names = [name for name, _ in start.named_parameters()]
	total = [sum(r / n * step[i] for r, step in zip(sorted(rows, reverse=True), split)) for i in range(len(names))]
	a = torch.cat([g.reshape(-1) for g in total])
	b = torch.cat([g.reshape(-1) for g in whole[0]])
	assert float(b.norm()) > 0 and float((a - b).norm() / b.norm()) < 1e-5


def test_off_is_the_passes_as_before():
	x, streams, start, decisions, targets, advantages = fixture()
	kept = []
	for flag in (None, False):
		m = copy.deepcopy(start)
		optimizer = _KeptGradient(m.parameters())
		np.random.seed(3)
		torch.manual_seed(0)
		extra = {} if flag is None else {"batch_by_game": False}
		config = CampaignConfig(batch_size=16, micro_batches=2, passes=2, memory_steps=2, model_architecture="v2", target_kl=0.0, grad_clip=1e9, **extra)
		ppo_update(m, optimizer, decisions, targets, None, config, decode=lambda rows: {k: v[rows] for k, v in x.items()}, advantages=advantages, streams=streams)
		kept.append(optimizer.kept)
	assert len(kept[0]) == len(kept[1]) > 3
	assert all(torch.equal(a, b) for s0, s1 in zip(*kept) for a, b in zip(s0, s1))


def test_the_grad_split_probe_reads_two_cosines():
	x, streams, start, decisions, targets, advantages = fixture()
	_, metrics, _ = run(16, x, streams, start, decisions, targets, advantages, grad_split_probe=True)
	assert metrics["steps"] == 3


def test_a_policy_mark_resets_the_policys_adam_alone():
	from types import SimpleNamespace

	from campaign_model.learner import reset_optimizers

	model = CampaignModelV2(dim=32, cell_dim=8, layers=1)
	critic_opt = object()
	learner = SimpleNamespace(model=model, config=CampaignConfig(model_architecture="v2"), critic=object(), critic_optimizer=critic_opt, optimizer=None, lr_scale=0.5, optimizers_reset="")
	reset_optimizers(learner, "policy:bygame1")
	assert learner.critic_optimizer is critic_opt and learner.optimizer is not None and learner.lr_scale == 1.0 and learner.optimizers_reset == "policy:bygame1"


def run_with_labels(x, streams, start, decisions, targets, advantages, pad, monkeypatch, anomaly=False, minibatch_counts=False):
	"""One by_game update (game_equal_weight, the foresight's labels and the auxiliary head's on) with train.PAD_PARTIAL = pad."""
	from campaign_model import train as train_mod
	from campaign_model.tests.test_aux_head import fake_foresight

	monkeypatch.setattr(train_mod, "PAD_PARTIAL", pad)
	m = copy.deepcopy(start)
	m.aux_optimizer = torch.optim.SGD(m.aux_head.parameters(), lr=0.0)
	optimizer = _KeptGradient([p for n, p in m.named_parameters() if not n.startswith("aux_head.")])
	n = len(decisions)
	label = np.zeros((n, 4), np.float32)
	label[:, 0] = np.linspace(-0.5, 0.5, n)
	fore = {**fake_foresight(decisions, x), "aux": label}
	np.random.seed(3)
	torch.manual_seed(0)
	config = CampaignConfig(batch_size=16, micro_batches=2, passes=1, memory_steps=2, model_architecture="v2", target_kl=0.0, grad_clip=1e9, batch_by_game=True, game_equal_weight=True, foresight_weight=0.01, foresight_minibatch_counts=minibatch_counts)
	with torch.autograd.set_detect_anomaly(anomaly):
		metrics, _ = ppo_update(m, optimizer, decisions, targets, None, config, decode=lambda rows: {k: v[rows] for k, v in x.items()}, advantages=advantages, streams=streams, foresight=fore)
	aux_grad = [p.grad.detach().clone() for p in m.aux_head.parameters()]
	return optimizer.kept, metrics, aux_grad


import pytest  # noqa: E402


@pytest.mark.parametrize("minibatch_counts", [False, True])
def test_the_padded_last_micro_batch_is_the_unpadded_step_exactly(monkeypatch, minibatch_counts):
	x, streams, start, decisions, targets, advantages = fixture()
	np.random.seed(1)
	order, bounds, splits, weight, stats = game_order(np.asarray(streams[0]), np.asarray(streams[1]), 8, 2, 8, 3, equal_weight=True)
	assert stats["pads"] > 0 and all(e - s == 8 for parts in splits for s, e in parts)  # (every micro-batch full: no eager step by its shape)
	padded, m_pad, aux_pad = run_with_labels(x, streams, start, decisions, targets, advantages, True, monkeypatch, minibatch_counts=minibatch_counts)
	plain, m_plain, aux_plain = run_with_labels(x, streams, start, decisions, targets, advantages, False, monkeypatch, minibatch_counts=minibatch_counts)
	assert len(padded) == len(plain) == 3
	for a_step, b_step in zip(padded, plain):
		a = torch.cat([g.reshape(-1) for g in a_step]); b = torch.cat([g.reshape(-1) for g in b_step])
		assert float(b.norm()) > 0 and float((a - b).norm() / b.norm()) < 1e-6
	a = torch.cat([g.reshape(-1) for g in aux_pad]); b = torch.cat([g.reshape(-1) for g in aux_plain])
	assert float((a - b).norm() / b.norm().clamp(min=1e-12)) < 1e-6  # (the auxiliary head's last step's gradient too)
	for key in ("policy", "value", "entropy", "kl", "foresight", "clip_fraction"):
		if key in m_plain and isinstance(m_plain[key], float):
			assert abs(m_pad[key] - m_plain[key]) <= 1e-6 * max(1.0, abs(m_plain[key])), (key, m_pad[key], m_plain[key])
	for key in [k for k in m_plain if k.startswith("aux_ev_") or k.startswith("aux_mean_")]:
		assert (m_pad[key] != m_pad[key] and m_plain[key] != m_plain[key]) or abs(m_pad[key] - m_plain[key]) < 1e-6, key


def test_the_padded_step_has_no_nan_or_inf_under_anomaly_detection(monkeypatch):
	x, streams, start, decisions, targets, advantages = fixture()
	kept, metrics, aux = run_with_labels(x, streams, start, decisions, targets, advantages, True, monkeypatch, anomaly=True)
	assert all(torch.isfinite(g).all() for step in kept for g in step) and all(torch.isfinite(g).all() for g in aux)
	assert all(np.isfinite(v) for k, v in metrics.items() if k in ("policy", "value", "entropy", "kl", "foresight") and isinstance(v, float))


def test_padded_groups_are_window_balanced_and_the_pads_move_with_their_rows():
	from campaign_model.train import balance_order  # noqa: F401 (the re-deal game_order calls)

	stream, position = synthetic(seed=2)
	windows = np.random.default_rng(4).integers(1, 9, len(stream))
	np.random.seed(5)
	plain = game_order(stream, position, 8, 2, 64, 4, equal_weight=True)
	np.random.seed(5)
	order, bounds, splits, weight, stats = game_order(stream, position, 8, 2, 64, 4, equal_weight=True, windows=windows, budget=64 * 3)
	live = weight > 0
	assert stats["pads"] > 0 and sorted(order[live].tolist()) == sorted(plain[0][plain[3] > 0].tolist())  # (the same rows, re-dealt)
	game = stream // 8
	for (a, b), parts in zip(bounds, splits):
		for s, e in parts:
			rows, w = order[a + s : a + e].reshape(2, -1), weight[a + s : a + e].reshape(2, -1)
			assert (stream[rows[0]] == stream[rows[1]]).all() and (position[rows[1]] == position[rows[0]] + 1).all()
			assert ((w[0] > 0) == (w[1] > 0)).all()  # (a sequence's two rows both live or both pads)
		gg, ww = game[order[a:b]], weight[a:b]
		totals = [float(ww[gg == g].sum()) for g in set(gg[ww > 0].tolist())]
		assert max(totals) - min(totals) < 1e-3
	over = lambda o, bnds: sum(int(windows[o[a + s : a + e]].reshape(2, -1).sum(axis=1).max() * 2 > 64 * 3) for (a, b), parts in zip(bnds, splits) for s, e in parts)  # noqa: E731
	assert over(order, bounds) <= over(plain[0], plain[1])  # (the re-deal never adds micro-batches over the budget)


def test_no_autograd_graph_outlives_an_update(monkeypatch):
	"""(e5 2026-11-24 16:31, B) after a batch_by_game update on the CPU (every step eager there), with the foresight labels,
	the auxiliary head and the per-term gradients on every step: no live tensor holds a grad_fn (a Python-visible graph
	kept past its micro-batch would keep the parameters' AccumulateGrad nodes, and the next step graph's capture, bound
	to the eager step's stream)."""
	import gc

	def graphs():
		gc.collect()
		return {id(o) for o in gc.get_objects() if isinstance(o, torch.Tensor) and o.grad_fn is not None}

	x, streams, start, decisions, targets, advantages = fixture()
	before = graphs()
	run_with_labels(x, streams, start, decisions, targets, advantages, True, monkeypatch, minibatch_counts=True)
	assert not graphs() - before


def test_the_critics_read_graphs_are_let_go_after_its_update(monkeypatch, capsys):
	"""(e5 2026-11-24 17:18) joint_mix: the critic's read graphs (its _read_graphs) dropped after the critic's update, the
	cache emptied; nothing done off CUDA."""
	from types import SimpleNamespace

	from campaign_model.learner import CampaignLearner

	critic = SimpleNamespace(_read_graphs=object())
	learner = SimpleNamespace(device=torch.device("cpu"), critic=critic)
	CampaignLearner._joint_release_critic_graphs(learner)
	assert "_read_graphs" in critic.__dict__
	learner.device = SimpleNamespace(type="cuda")
	calls = []
	monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: calls.append("sync"))
	monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("empty"))
	monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 0)
	CampaignLearner._joint_release_critic_graphs(learner)
	assert "_read_graphs" not in critic.__dict__ and calls == ["sync", "empty"] and "read graphs released" in capsys.readouterr().out


def test_a_frozen_critics_batch_takes_nothing_from_the_nk2_stream(monkeypatch):
	"""(e5 2026-11-24 17:55) joint_mix / policy: the policy update's critic batch is frozen and never trains on a pool, so
	it takes no NK2 rows (they were taken and dropped every policy update); critic_mix still takes its rows."""
	from types import SimpleNamespace

	from campaign_model.learner import CampaignLearner

	monkeypatch.setattr(CampaignLearner, "heldout_due", lambda self: False)
	monkeypatch.setattr(CampaignLearner, "daily_heldout_batch", lambda self: None)
	taken = []
	stream = SimpleNamespace(take=lambda want, keep_floor=True: taken.append(want) or [], heldout=None)
	parts = [{"rivals": np.zeros((2, 3), np.int64), "present": np.zeros((2, 3), np.float32), "share_logit": np.zeros(2, np.float32)}]
	for stage, expect in (("joint_mix", []), ("policy", []), ("critic_mix", [12000])):
		taken.clear()
		learner = SimpleNamespace(critic=object(), critic_optimizer=object(), nk2_stream=stream, nk2_heldout_batch=None,
			config=CampaignConfig(model_architecture="v2", stage=stage, nk2_rows=12000))
		batch = CampaignLearner._critic_batch(learner, parts, [0, 1])
		assert taken == expect and batch["pool"] is None, (stage, taken)
