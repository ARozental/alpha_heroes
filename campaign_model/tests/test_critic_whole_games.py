"""config.critic_whole_games (e5 for the user, 2026-11-24 16:29: a game in exactly one critic step): nk2_stream.take_games
takes whole games only and keeps the floor in games; train_critic's steps are groups of whole games at equal weight, so at
rate 0 the steps' gradients, each at its share of the games, sum to one step over every game's."""
import copy
import dataclasses

import numpy as np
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
	return opt.kept, metrics


def test_whole_game_steps_sum_to_one_step_over_every_game():
	from campaign_model.critic_store import assemble

	groups = groups_of(games=4)
	pool = assemble(groups, rng=np.random.default_rng(0))
	trained = len(pool["train"])
	base = dict(**SMALL, critic_net=True, critic_batch=4, critic_days=DAYS, grad_clip=1e9, critic_whole_games=True)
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
