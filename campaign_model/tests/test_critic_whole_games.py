"""config.critic_whole_games (e5 for the user, 2026-11-24 16:29: a game in exactly one critic step): nk2_stream.take_games
takes whole games only and keeps the floor in games; train_critic's steps are groups of whole games at equal weight, so at
rate 0 the steps' gradients, each at its share of the games, sum to one step over every game's."""
import copy
import dataclasses

import numpy as np
import pytest
import torch

from campaign_model.config import CampaignConfig
from campaign_model.critic import Critic, critic_kwargs
from campaign_model.tests.test_critic import SMALL
from campaign_model.tests.test_model_v2 import rich_inputs
from campaign_model.train import model_kwargs

DAYS = 28


class _Kept(torch.optim.SGD):
	"""Moves nothing; keeps each step's gradient."""

	def __init__(self, params):
		super().__init__(params, lr=0.0)
		self.kept = []

	def step(self, closure=None):
		self.kept.append(torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).detach().reshape(-1).clone() for g in self.param_groups for p in g["params"]]))


def groups_of(games=4, days=8):
	from campaign_model.critic_store import game_groups
	from campaign_model.tests.test_critic_store import CHANGE, small_game
	from campaign_model.tests.test_model import encoded

	x = rich_inputs(days, seed=5)
	return [g for i in range(games) for g in game_groups(small_game(days=days, inputs=[encoded(x, b) for b in range(days)]), f"g{i}", dataclasses.replace(CHANGE, critic_days=DAYS), rng=np.random.default_rng(i))]


def test_take_games_takes_whole_games_and_keeps_the_floor_in_games():
	from campaign_model.nk2_stream import NK2Stream

	stream = NK2Stream(heldout_games=0, heldout_rows=0, floor_games=1)
	groups = groups_of(games=4)
	for key in sorted({g["game"] for g in groups}):
		stream.put(key, [g for g in groups if g["game"] == key])
	per_game = {k: sum(1 for g in groups if g["game"] == k) for k in {g["game"] for g in groups}}
	taken = stream.take_games(10**9)
	got = {}
	for g in taken:
		got[g["game"]] = got.get(g["game"], 0) + 1
	assert len(got) == 3 and all(got[k] == per_game[k] for k in got)  # (whole games; one game left: the floor)
	assert {g["game"] for g in stream.buffer} == set(per_game) - set(got)


def run(cfg, pool, critic):
	from campaign_model.belly import belly_weights
	from campaign_model.train import train_critic

	cm = copy.deepcopy(critic)
	opt = _Kept(cm.parameters())
	crit = {"module": cm, "optimizer": opt, "pool": pool, "pool_heldout": None, "pool_heldout_daily": None, "oom": {"retries": 0}, "stream_reading": True,
		"belly": belly_weights(3.0, DAYS, 0.10), "belly_value": 3.0}
	torch.manual_seed(11)
	np.random.seed(11)
	none = torch.zeros(0, dtype=torch.long)
	metrics = train_critic(cm, crit, cfg, none, *([None] * 12), lambda chunks: iter(()), None, torch.device("cpu"), head_scale={"var": None, "ramp": 1.0})
	metrics["test_oom_retries"] = crit["oom"].get("retries", 0)
	return opt.kept, metrics


def test_equal_games_steps_sum_to_one_step_over_every_game():
	from campaign_model.critic_store import assemble

	groups = groups_of(games=4)
	pool = assemble(groups, rng=np.random.default_rng(0))
	trained = len(pool["train"])
	base = dict(**SMALL, critic_net=True, critic_batch=4, critic_days=DAYS, grad_clip=1e9, critic_whole_games=True, critic_game_equal_weight=True)
	torch.manual_seed(2)
	critic = Critic(**critic_kwargs(CampaignConfig(**base), model_kwargs(CampaignConfig(**base))))
	split, m_split = run(CampaignConfig(**base, critic_step_rows=max(1, trained // 2)), pool, critic)
	whole, m_whole = run(CampaignConfig(**base, critic_step_rows=10**6), pool, critic)
	assert len(whole) == 1 == m_whole["critic_whole_steps"] and len(split) == m_split["critic_whole_steps"] == 2
	assert m_split["critic_rows_pool"] == m_whole["critic_rows_pool"] == trained  # (every row once)
	games_a_step = m_split["critic_whole_games_steps"]
	assert sum(games_a_step) == 4  # (every game in exactly one step)
	total = sum(g / 4 * step for g, step in zip(games_a_step, split))
	assert float(whole[0].norm()) > 0 and float((total - whole[0]).norm() / whole[0].norm()) < 1e-5


def test_a_critic_mark_resets_the_critics_adam_alone():
	"""(the whole-game switch) a "critic:" mark makes the critic's Adam again and leaves the policy's optimizer and the KL
	control's lr_scale as they were."""
	from types import SimpleNamespace

	from campaign_model.learner import reset_optimizers

	cfg = CampaignConfig(**SMALL, critic_net=True, critic_days=DAYS)
	critic = Critic(**critic_kwargs(cfg, model_kwargs(cfg)))
	policy_opt, critic_opt = object(), object()
	learner = SimpleNamespace(model=None, config=cfg, critic=critic, critic_optimizer=critic_opt, optimizer=policy_opt, lr_scale=0.5, optimizers_reset="")
	reset_optimizers(learner, "critic:whole1")
	assert learner.optimizer is policy_opt and learner.lr_scale == 0.5 and learner.critic_optimizer is not critic_opt and learner.optimizers_reset == "critic:whole1"


@pytest.mark.parametrize("equal", [False, True])
def test_an_out_of_memory_chunk_is_halved_and_the_step_is_the_same(monkeypatch, equal):
	"""(e5 16:38, item 3) a chunk out of the GPU's memory is retried as two halves of whole games inside the same step:
	the step's gradient as without the fault."""
	from campaign_model import train as train_mod
	from campaign_model.critic_store import assemble

	pool = assemble(groups_of(games=4), rng=np.random.default_rng(0))
	base = dict(**SMALL, critic_net=True, critic_batch=10**6, critic_days=DAYS, grad_clip=1e9, critic_whole_games=True, critic_step_rows=10**6, critic_game_equal_weight=equal)
	torch.manual_seed(2)
	critic = Critic(**critic_kwargs(CampaignConfig(**base), model_kwargs(CampaignConfig(**base))))
	clean, _ = run(CampaignConfig(**base), pool, critic)
	real, calls = train_mod.critic_loss, {"n": 0}

	def faulty(*a, **k):
		calls["n"] += 1
		if calls["n"] == 1:
			raise torch.OutOfMemoryError("test")
		return real(*a, **k)

	monkeypatch.setattr(train_mod, "CRITIC_OOM_FLOOR", 1)
	monkeypatch.setattr(train_mod, "critic_loss", faulty)
	faulted, m = run(CampaignConfig(**base), pool, critic)
	assert m["test_oom_retries"] == 1
	assert len(faulted) == len(clean) == 1 and float((faulted[0] - clean[0]).norm() / clean[0].norm()) < 1e-5


def test_rows_weighted_a_step_in_chunks_is_the_step_at_once_and_every_row_once():
	"""(e5 16:54: whole games a step, each row as today) a step's chunks, each at the step's known counts, accumulate to the
	gradient of the step's loss on all its rows at once; every row once, every game in one step; the row weights 1.0."""
	from campaign_model.critic_store import assemble

	pool = assemble(groups_of(games=4), rng=np.random.default_rng(0))
	trained = len(pool["train"])
	base = dict(**SMALL, critic_net=True, critic_days=DAYS, grad_clip=1e9, critic_whole_games=True, critic_step_rows=10**6)
	torch.manual_seed(2)
	critic = Critic(**critic_kwargs(CampaignConfig(**base), model_kwargs(CampaignConfig(**base))))
	chunked, m_chunked = run(CampaignConfig(**base, critic_batch=5), pool, critic)
	once, m_once = run(CampaignConfig(**base, critic_batch=10**6), pool, critic)
	assert len(chunked) == len(once) == 1 and m_chunked["critic_whole_row_weight_max"] == 1.0
	assert m_chunked["critic_rows_pool"] == m_once["critic_rows_pool"] == trained
	assert float((chunked[0] - once[0]).norm() / once[0].norm()) < 1e-5
	split, m_split = run(CampaignConfig(**{**base, "critic_step_rows": max(1, trained // 2)}, critic_batch=5), pool, critic)
	assert len(split) == 2 and sum(m_split["critic_whole_games_steps"]) == 4 and m_split["critic_rows_pool"] == trained
	shares = [rows / trained for rows in (trained // 2, trained - trained // 2)]  # (this fixture: every head known on the same share of each step's rows, so exact)
	total = sum(w * g for w, g in zip(shares, split))
	assert float((total - once[0]).norm() / once[0].norm()) < 1e-5


def test_off_the_take_is_todays_bit_for_bit():
	"""critic_whole_games off: train_critic's steps as before the switch existed (the same seeds, the same gradients)."""
	from campaign_model.critic_store import assemble

	pool = assemble(groups_of(games=3), rng=np.random.default_rng(0))
	base = dict(**SMALL, critic_net=True, critic_batch=4, critic_days=DAYS, grad_clip=1e9)
	torch.manual_seed(2)
	critic = Critic(**critic_kwargs(CampaignConfig(**base), model_kwargs(CampaignConfig(**base))))
	a, _ = run(CampaignConfig(**base), pool, critic)
	b, _ = run(CampaignConfig(**base, critic_whole_games=False, critic_game_equal_weight=True, critic_step_rows=7), pool, critic)
	assert len(a) == len(b) > 1 and all(torch.equal(x, y) for x, y in zip(a, b))


def test_no_game_in_two_takes_and_a_carried_buffer_holds_only_untaken_games(tmp_path):
	"""(e5 16:54) a game take_games took is gone from the buffer for good: a second take and a buffer carried over a
	restart (save_buffer, load_buffer) never hand it out again."""
	from campaign_model.nk2_stream import NK2Stream

	stream = NK2Stream(heldout_games=0, heldout_rows=0, floor_games=0)
	groups = groups_of(games=6)
	for key in sorted({g["game"] for g in groups}):
		stream.put(key, [g for g in groups if g["game"] == key])
	first = {g["game"] for g in stream.take_games(40)}
	stream.save_buffer(tmp_path / "carry.pkl", 1)
	again = NK2Stream(heldout_games=0, heldout_rows=0, floor_games=0)
	again.load_buffer(tmp_path / "carry.pkl")
	second = {g["game"] for g in again.take_games(10**9)}
	assert first and second and not first & second and first | second == {g["game"] for g in groups}
	assert not again.buffer and not again.in_buffer and again.buffer_rows == 0
