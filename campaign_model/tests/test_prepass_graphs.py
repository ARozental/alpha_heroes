"""config.critic_prepass_graphs (e5 2026-11-24 18:50): the policy update's prepass reads the critic's trunk through a
recorded graph (CUDA only); off, or off CUDA, the update bit for bit as before; the graphed trunk's outputs are the
trunk's; a recording that fails falls back to the eager trunk inside Graphs, never the update's end."""
import copy

import numpy as np
import torch

from campaign_model import graphs as graphs_mod
from campaign_model.critic import critic_optimizer
from campaign_model.tests.test_critic import _update_setup
from campaign_model.tests.test_model_v2 import rich_inputs, tensors
from campaign_model.train import CriticPrepassTrunk, make_optimizer, ppo_update, prepass_graphs


def run(cfg, policy, critic, decisions, targets, decode, none):
	p, c = copy.deepcopy(policy), copy.deepcopy(critic)
	torch.manual_seed(9)
	np.random.seed(9)
	crit = {"module": c, "optimizer": critic_optimizer(c, cfg), "rows": np.array([0, 3, 5], dtype=np.int64), **none, "pool": None, "frozen": True}
	metrics, _ = ppo_update(p, make_optimizer(p, cfg), decisions, targets, None, cfg, decode=decode, advantages=np.linspace(-1, 1, len(decisions)).astype(np.float32), critic=crit)
	return p, metrics


def test_the_prepass_trunk_gives_the_critics_trunk_outputs():
	cfg, policy, critic, *_ = _update_setup(seed=23)
	critic.eval()
	x = tensors(rich_inputs(6, seed=3))
	link, hidden, phi = critic.trunk(x)
	out = CriticPrepassTrunk(critic)(x)
	assert torch.equal(out["link"], link) and torch.equal(out["hidden"], hidden) and torch.equal(out["phi"], phi)


def test_off_and_off_cuda_the_update_is_todays_bit_for_bit():
	import dataclasses

	cfg, policy, critic, decisions, targets, decode, none = _update_setup(seed=23)
	assert prepass_graphs(critic, dataclasses.replace(cfg, critic_prepass_graphs=True), torch.device("cpu"), object()) is None  # (not CUDA)
	off, m_off = run(cfg, policy, critic, decisions, targets, decode, none)
	on, m_on = run(dataclasses.replace(cfg, critic_prepass_graphs=True), policy, critic, decisions, targets, decode, none)
	assert all(torch.equal(a, b) for a, b in zip(off.state_dict().values(), on.state_dict().values()))
	assert m_off["kl"] == m_on["kl"] if "kl" in m_off else True


def test_a_checked_graph_whose_recording_fails_reads_the_eager_trunk(monkeypatch, capsys):
	"""Graphs with always_check: a recording that raises (here: no CUDA) leaves the entry None and the read eager."""
	cfg, policy, critic, *_ = _update_setup(seed=23)
	critic.eval()
	g = graphs_mod.Graphs(CriticPrepassTrunk(critic))
	g.always_check = True
	x = tensors(rich_inputs(6, seed=3))
	got = g.eval(x, None, None)
	link, hidden, phi = critic.trunk(x)
	assert torch.allclose(got["hidden"], hidden) and torch.allclose(got["link"], link) and "no first-pass graph" in capsys.readouterr().out


def test_the_graph_branch_gives_the_eager_prepass_states(monkeypatch, capsys):
	"""The prepass's graph branch (forced on the CPU, where Graphs' recording fails and reads eagerly inside it) gives the
	update the same states as the eager branch: the update moves the policy as the eager one, to float rounding."""
	import dataclasses

	from campaign_model import train as train_mod

	cfg, policy, critic, decisions, targets, decode, none = _update_setup(seed=23)
	off, _ = run(cfg, policy, critic, decisions, targets, decode, none)

	def forced(cm, config, device, policy_graphs):
		g = graphs_mod.Graphs(CriticPrepassTrunk(cm))
		g.always_check = True
		return g

	monkeypatch.setattr(train_mod, "prepass_graphs", forced)
	on, _ = run(dataclasses.replace(cfg, critic_prepass_graphs=True), policy, critic, decisions, targets, decode, none)
	assert "no first-pass graph" in capsys.readouterr().out
	assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(off.state_dict().values(), on.state_dict().values()))
