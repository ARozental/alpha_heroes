"""The auxiliary head (model_v2.AuxHead, aux_head.py, config.aux_head; the user 2026-11-24): its labels (the strongest
hero's components and the income, to the END of the turn), off the contract, its own optimizer, and an update with it
leaves every other weight exactly as an update without it while the head learns a planted label."""
import copy
from types import SimpleNamespace

import numpy as np
import torch

from campaign_model import constants as c
from campaign_model.aux_head import aux_of, end_rows, labels_from
from campaign_model.config import CampaignConfig
from campaign_model.model_v2 import N_AUX, CampaignModelV2
from campaign_model.tests.test_advantage_head import CLIPS, tensors
from campaign_model.tests.test_model_v2 import decisions_for, rich_inputs
from campaign_model.foresight import ACTION_TARGETS
from campaign_model.model_v2 import AREAS
from campaign_model.train import make_optimizer, parameter_groups, ppo_update


def test_end_rows_are_the_seats_last_turn_decision_of_the_day():
	turn, ex = int(c.DecisionKind.TURN), int(c.DecisionKind.EXCHANGE)
	d = lambda color, day, kind=turn: SimpleNamespace(color=color, day=day, kind=kind)  # noqa: E731
	rows = [d(0, 1), d(1, 1), d(0, 1, ex), d(0, 1), d(1, 1), d(0, 2), d(0, 2, ex)]
	assert end_rows(rows).tolist() == [3, 4, 3, 3, 4, 5, 6]


def test_labels_take_the_top_hero_at_each_moment_and_clip():
	# two heroes: now the first is top (total 3000: creatures 2000, worth 500, artifacts 0, base 500); at the end the
	# second holds both armies (creatures 3000) and the first nothing
	parts = torch.tensor([[[2000.0, 500.0, 0.0], [1000.0, 200.0, 0.0]], [[0.0, 500.0, 0.0], [3000.0, 200.0, 0.0]]])
	total = parts.sum(-1) + 500.0
	income = torch.tensor([1000.0, 3000.0])
	got = labels_from(parts, total, income, torch.tensor([1, 1]))
	assert torch.allclose(got[0], torch.tensor([(3000 - 2000) / 3000, (200 - 500) / 3000, 0.0, 1.0]))  # (income +200% clipped to 1)
	assert torch.equal(got[1], torch.zeros(N_AUX))  # (the END row itself: no change)


def setup(n=16, seed=6):
	torch.manual_seed(5)
	model = CampaignModelV2(dim=32, cell_dim=8, layers=1)
	x = rich_inputs(n, seed=seed)
	return model, x, decisions_for(model.eval(), x)


def test_off_the_contract_and_out_of_the_policys_optimizer():
	model, x, _ = setup(4)
	with torch.no_grad():
		out = model.eval()(tensors(x))
	assert not any(name.startswith("aux_") for name in out)
	assert not any(name.startswith("aux_head.") for members in parameter_groups(model).values() for name, _ in members)
	model.aux_outputs = True
	with torch.no_grad():
		out = model(tensors(x))
	b = x["g_day"].shape[0]
	assert out["aux_type"].shape == (b, len(c.ActionType), N_AUX)
	assert out["aux_move"].shape == out["move_logp"].shape + (N_AUX,) and out["aux_travel"].shape == out["travel_logp"].shape + (N_AUX,)
	assert all(float(out[k].abs().max()) == 0.0 for k in ("aux_type", "aux_move", "aux_travel"))


def fake_foresight(decisions, x):
	n = len(decisions)
	return {
		"move": np.random.default_rng(0).normal(size=(n, ACTION_TARGETS)).astype(np.float32), "move_mask": np.array([d.action_type == c.ActionType.MOVE for d in decisions]),
		"move_battle": np.ones(n, bool), "move_at": np.array([(d.index // (c.WINDOW * c.WINDOW), (d.index // c.WINDOW) % c.WINDOW, d.index % c.WINDOW) if d.action_type == c.ActionType.MOVE else (0, 0, 0) for d in decisions], np.int64),
		"move_win": np.random.default_rng(2).integers(0, 2, n).astype(np.float32), "move_stake": np.random.default_rng(3).random(n).astype(np.float32),
		"move_offer": np.random.default_rng(4).integers(0, 2, n).astype(bool),
		"answer": np.zeros((n, ACTION_TARGETS), np.float32), "answer_mask": np.array([d.action_type < 0 for d in decisions]), "answer_battle": np.zeros(n, bool),
		"option": np.array([max(d.index, 0) if d.action_type < 0 else 0 for d in decisions], np.int64),
		"hero": np.zeros((n, c.OWN_HEROES, 2), np.float32), "hero_mask": x["h_present"][:, : c.OWN_HEROES].copy(), "hero_alive": x["h_present"][:, : c.OWN_HEROES].copy(),
		"turn": np.zeros((n, 1 + c.N_RESOURCES), np.float32), "turn_mask": np.ones((n, 1 + c.N_RESOURCES), bool),
		"plan": np.random.default_rng(1).integers(0, AREAS + 1, (n, c.OWN_HEROES)), "plan_mask": x["h_present"][:, : c.OWN_HEROES].copy(),
	}


def update(model, decisions, x, config, foresight, aux):
	torch.manual_seed(7)
	optimizer = make_optimizer(model, config)
	model.aux_optimizer = torch.optim.Adam(model.aux_head.parameters(), lr=1e-2) if aux else None
	n = len(decisions)
	targets = (0.5 + 0.05 * np.random.default_rng(0).standard_normal((n, c.N_VALUE_OFFSETS))).astype(np.float32)
	advantages = np.random.default_rng(3).standard_normal(n).astype(np.float32)
	metrics, _ = ppo_update(model, optimizer, decisions, targets, None, config, decode=lambda rows: {k: v[rows] for k, v in x.items()}, advantages=advantages, clips=CLIPS, foresight=foresight)
	return metrics


def test_the_update_with_it_moves_its_weights_alone_and_it_learns():
	model, x, decisions = setup()
	config = CampaignConfig(batch_size=8, passes=1, model_architecture="v2", credit="schedule", share_target="change")
	n = len(decisions)
	# a planted label: the creatures' share 0.5 on every choice of the type of the first decision, 0 elsewhere
	action = np.array([d.action_type for d in decisions])
	label = np.zeros((n, N_AUX), np.float32)
	label[action == action[0], 0] = 0.5
	with_head, without = copy.deepcopy(model), copy.deepcopy(model)
	fore = fake_foresight(decisions, x)
	update(without, decisions, x, config, fore, aux=False)
	metrics = update(with_head, decisions, x, config, {**fore, "aux": label}, aux=True)
	other = [(k, a, b) for (k, a), (_, b) in zip(with_head.state_dict().items(), without.state_dict().items()) if not k.startswith("aux_head.")]
	assert all(torch.equal(a, b) for _, a, b in other), [k for k, a, b in other if not torch.equal(a, b)][:5]
	assert float(with_head.aux_head.types.weight.detach().abs().max()) > 0  # (the head moved)
	assert "aux_ev_creatures_all" in metrics
	for _ in range(30):
		metrics = update(with_head, decisions, x, config, {**fore, "aux": label}, aux=True)
	with torch.no_grad():
		with_head.aux_outputs = True
		out = with_head.eval()(tensors(x))
		with_head.aux_outputs = False
	got = aux_of(out, torch.from_numpy(action), torch.tensor([d.index for d in decisions]))
	assert float((got[:, 0] - torch.from_numpy(label[:, 0])).abs().mean()) < float(torch.from_numpy(label[:, 0]).abs().mean())
	assert metrics["aux_ev_creatures_all"] > 0.3
