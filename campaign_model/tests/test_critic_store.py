"""The critic's game-day store (campaign_model/critic_store.py; e5 for the user, 2026-11-18): rivals inside the group at
the rival's last earlier-day row, rival-only rows never in a step, blocks over many games, a pass sees each group once."""
import copy
import dataclasses

import numpy as np
import torch

from campaign_model import constants as c
from campaign_model.config import CampaignConfig
from campaign_model.critic_store import CriticStore, assemble, build_store, game_groups, read_block
from campaign_model.learner import privileged_rivals
from campaign_model.records import Game
from campaign_model.tests.test_labels import decision, snapshot

CHANGE = CampaignConfig(share_target="change")


def small_game(days=6, per_day=2, inputs=None):
	"""RED and BLUE, `per_day` turn decisions each a day; their only asset gold."""
	decisions = []
	for day in range(1, days + 1):
		for color in ("RED", "BLUE"):
			for today in range(per_day):
				d = decision(color, day, today)
				if inputs is not None:
					d = dataclasses.replace(d, inputs=inputs[len(decisions) % len(inputs)])
				decisions.append(d)
	return Game(decisions=decisions, ledgers={d: snapshot(d, 1000 + 150 * d, 1000 + 40 * d) for d in range(1, days + 4)}, days=days)


def test_a_groups_rivals_are_inside_it_at_the_rivals_last_earlier_day_row():
	game = small_game()
	full = privileged_rivals(game, np.ones(len(game.decisions), dtype=bool), 0)
	groups = game_groups(game, "g", CHANGE, rng=np.random.default_rng(1))
	assert [g["day"] for g in groups] == list(range(1, 7))
	index = {id(d): i for i, d in enumerate(game.decisions)}
	for g in groups:
		assert g["trained"] == 2 and {d.color for d in g["rows"][: g["trained"]]} == {"RED", "BLUE"}
		for k in range(g["trained"]):
			i = index[id(g["rows"][k])]
			for slot, r in enumerate(g["rivals"][k]):
				want = full["rivals"][i, slot]
				if want < 0:
					assert r == -1
				else:
					assert r >= g["trained"] and g["rows"][r] is game.decisions[want] and g["rows"][r].day < g["day"]


def test_rival_only_rows_never_reach_a_step():
	from campaign_model.critic import Critic, critic_kwargs, critic_optimizer
	from campaign_model.model import build_model
	from campaign_model.tests.test_critic import SMALL, _update_setup
	from campaign_model.tests.test_model import encoded
	from campaign_model.tests.test_model_v2 import rich_inputs
	from campaign_model.train import model_kwargs, ppo_update

	cfg, policy, critic, decisions, targets, decode, none = _update_setup(seed=31)
	x = rich_inputs(8, seed=31)
	game = small_game(inputs=[encoded(x, b) for b in range(8)])
	pool = assemble(game_groups(game, "g", CHANGE, rng=np.random.default_rng(2)))
	assert len(pool["train"]) < len(pool["decisions"])
	rival_only = np.setdiff1d(np.arange(len(pool["decisions"])), pool["train"])
	filled = copy.deepcopy({k: v for k, v in pool.items() if k != "decisions"})
	filled["decisions"] = pool["decisions"]
	filled["targets"][rival_only] = 0.9  # (were a rival-only row stepped on, this would move the critic)
	filled["end"][rival_only] = 0.9
	results = []
	for sample in (pool, filled):
		torch.manual_seed(9)
		np.random.seed(9)
		pol, crt = copy.deepcopy(policy), copy.deepcopy(critic)
		crit = {"module": crt, "optimizer": critic_optimizer(crt, cfg), "rows": np.array([0, 3, 5], dtype=np.int64), **none, "pool": sample}
		metrics, _ = ppo_update(pol, torch.optim.Adam(pol.parameters(), lr=1e-3), decisions, targets, None, cfg, decode=decode, advantages=np.linspace(-1, 1, len(decisions)).astype(np.float32), critic=crit)
		results.append((crt, metrics))
	assert results[0][1]["critic_rows_pool"] == len(pool["train"])
	for (name, a), (_, b) in zip(results[0][0].named_parameters(), results[1][0].named_parameters()):
		assert torch.equal(a, b), name


def test_a_block_spans_many_games_and_a_pass_hands_out_every_group_once(tmp_path):
	games = [(f"g{i}", small_game(days=3, per_day=2)) for i in range(300)]
	size = build_store(games, tmp_path, CHANGE, blocks=2, seed=4)
	assert size["games"] == 300 and size["game_days"] == 900 and size["trained_rows"] == 1800
	for path in sorted(tmp_path.glob("block_*.pkl")):
		assert len({g["game"] for g in read_block(path)}) >= 100
	store = CriticStore(tmp_path, seed=5)
	taken, takes = [], 0
	while len(taken) < size["game_days"]:  # (a pass: the first game_days groups handed out, from a random first block)
		taken += store.take(120)
		takes += 1
	one_pass = [(g["game"], g["day"]) for g in taken[: size["game_days"]]]
	assert len(set(one_pass)) == len(one_pass) == size["game_days"]
	assert sum(g["trained"] for g in taken[: size["game_days"]]) == size["trained_rows"]
	assert takes >= 8  # (whole groups to each take's quota, the rest of a block opening the next)


def test_the_learner_takes_game_days_to_its_share_and_refuses_a_store_of_another_empire(tmp_path):
	import dataclasses
	from types import SimpleNamespace

	from campaign_model.critic_store import heldout_block
	from campaign_model.empire import EmpireConfig
	from campaign_model.learner import CampaignLearner, store_empire_matches

	games = [(f"g{i}", small_game(days=4)) for i in range(40)]
	build_store(games, tmp_path, CHANGE, blocks=3, seed=6)
	heldout_block(games[:5], tmp_path / "heldout.pkl", CHANGE, rows=12, seed=7)
	meta = {"empire": dataclasses.asdict(EmpireConfig())}
	learner = SimpleNamespace(
		critic=None, critic_optimizer=None, config=CampaignConfig(critic_pool_share=0.8), critic_pool_files=[],
		critic_store=CriticStore(tmp_path, seed=8), critic_store_heldout=assemble(read_block(tmp_path / "heldout.pkl")), critic_store_meta=meta, empire=EmpireConfig(),
	)
	parts = [{"rivals": np.full((10, 3), -1), "present": np.zeros((10, 3), np.float32), "share_logit": np.zeros(10, np.float32)}]
	batch = CampaignLearner._critic_batch(learner, parts, list(range(10)))
	assert len(batch["pool"]["train"]) >= 40 and batch["pool_heldout"] is learner.critic_store_heldout
	assert store_empire_matches(meta, EmpireConfig()) and not store_empire_matches(meta, dataclasses.replace(EmpireConfig(), no_town_factor=0.3))
	learner.empire = dataclasses.replace(EmpireConfig(), no_town_factor=0.3)
	batch = CampaignLearner._critic_batch(learner, parts, list(range(10)))
	assert batch["pool"] is None and batch["pool_heldout"] is None
