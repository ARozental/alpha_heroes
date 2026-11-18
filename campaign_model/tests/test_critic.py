"""The separate critic network (config.critic_net, campaign_model/critic.py; the user, 2026-11-18): off, the model as
before; on, the policy's choices the same at the same weights, the two networks' losses isolated from each other, no
critic weight in what is served, the NK2 pool's rows reaching the critic alone, and its loss falling on its rows."""
import copy

import numpy as np
import torch

from campaign_model import constants as c
from campaign_model.config import CampaignConfig
from campaign_model.critic import Critic, critic_kwargs, critic_optimizer, rival_extra
from campaign_model.model import build_model
from campaign_model.model_v2 import PRIVILEGED_RIVALS, CampaignModelV2
from campaign_model.tests.test_model_v2 import rich_inputs
from campaign_model.tests.test_train import decisions_for
from campaign_model.train import critic_loss, model_kwargs, ppo_update

SMALL = dict(model_architecture="v2", model_dim=32, model_cell_dim=8, model_layers=1, share_target="change")


def tensors(x):
	return {k: torch.as_tensor(v) for k, v in x.items()}


def test_off_has_no_link_map_and_link_map_comes_last():
	assert "link_map" not in model_kwargs(CampaignConfig(**SMALL))
	assert model_kwargs(CampaignConfig(**SMALL, critic_net=True))["link_map"] is True
	torch.manual_seed(1)
	off = CampaignModelV2(dim=32, cell_dim=8, layers=1, share_target="change")
	torch.manual_seed(1)
	on = CampaignModelV2(dim=32, cell_dim=8, layers=1, share_target="change", link_map=True)
	a, b = off.state_dict(), on.state_dict()
	assert set(b) - set(a) == {"link_map.weight", "link_map.bias"}
	assert all(torch.equal(a[k], b[k]) for k in a)  # (created last: every other weight's draw as before)


def test_on_the_policys_choices_are_the_same_at_the_same_weights():
	torch.manual_seed(2)
	off = CampaignModelV2(dim=32, cell_dim=8, layers=1, share_target="change").eval()
	on = CampaignModelV2(dim=32, cell_dim=8, layers=1, share_target="change", link_map=True).eval()
	on.load_state_dict({**on.state_dict(), **off.state_dict()})
	on.link_outputs = True
	x = tensors(rich_inputs(8, seed=2))
	with torch.no_grad():
		a, b = off(x), on(x)
	for k in a:
		if torch.is_tensor(a[k]):
			assert torch.equal(a[k], b[k]), k
	assert "link_pred" in b and b["link_pred"].shape == (8, 3 * 32)


def test_the_two_networks_losses_reach_their_own_weights_alone():
	cfg = CampaignConfig(**SMALL, critic_net=True)
	torch.manual_seed(3)
	policy = build_model(model_kwargs(cfg))
	policy.link_outputs = True
	critic = Critic(**critic_kwargs(cfg, model_kwargs(cfg)))
	x = tensors(rich_inputs(6, seed=3))
	# the critic's loss: no gradient on any policy weight
	link, hidden, phi = critic.trunk(x)
	r = torch.zeros(6, PRIVILEGED_RIVALS, dtype=torch.long)
	mask = torch.ones(6, PRIVILEGED_RIVALS)
	out = critic.outputs(critic.head(hidden, hidden[r], mask, torch.zeros(6), rival_extra(phi, phi[r], mask)), torch.zeros(6))
	targets = torch.full((6, c.N_VALUE_OFFSETS), 0.7)
	loss = critic_loss(out, phi, targets, torch.ones_like(targets), None, None, torch.full((6,), 0.4), torch.ones(6), None, 1.0)
	loss.backward()
	assert all(p.grad is None for p in policy.parameters())
	# (its head's output layers start at 0, as PrivilegedCritic's: the head learns at the first step, the body from the
	# second, when the head passes a gradient back)
	assert any(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in critic.head.parameters())
	with torch.no_grad():
		critic.head.direct.weight.normal_(0.0, 0.01)
	critic.zero_grad(set_to_none=True)
	link, hidden, phi = critic.trunk(x)
	out = critic.outputs(critic.head(hidden, hidden[r], mask, torch.zeros(6), rival_extra(phi, phi[r], mask)), torch.zeros(6))
	critic_loss(out, phi, targets, torch.ones_like(targets), None, None, torch.full((6,), 0.4), torch.ones(6), None, 1.0).backward()
	assert all(p.grad is None for p in policy.parameters())
	assert any(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in critic.body.parameters())
	critic.zero_grad(set_to_none=True)
	# the policy's loss and the link loss: no gradient on any critic weight
	target = critic.trunk(x)[0].detach()
	pout = policy(x)
	link_loss = ((pout["link_pred"] - target) ** 2).mean()
	(link_loss + pout["type_logp"].clamp(min=-1e4).sum() * 0.0 + pout["value_logit"].sum() * 0.0).backward()
	assert all(p.grad is None for p in critic.parameters())
	assert policy.link_map.weight.grad is not None and bool(policy.link_map.weight.grad.abs().sum() > 0)


def test_what_is_served_holds_no_critic_weight():
	cfg = CampaignConfig(**SMALL, critic_net=True)
	kwargs = model_kwargs(cfg)
	policy = build_model(kwargs)
	critic = Critic(**critic_kwargs(cfg, kwargs))
	served = build_model(kwargs)  # (an inference server's model: the run's model_kwargs, the policy's state loaded strict)
	served.load_state_dict(policy.state_dict())
	critic_ids = {id(p) for p in critic.parameters()}
	assert not any(id(p) in critic_ids for p in policy.parameters())
	assert not any(k.startswith(("body.", "head.")) for k in policy.state_dict())


def _update_setup(seed=4, n=8):
	cfg = CampaignConfig(**SMALL, critic_net=True, batch_size=4, passes=1, critic_batch=4, value_weight=0.0, privileged_critic=False)
	torch.manual_seed(seed)
	policy = build_model(model_kwargs(cfg))
	critic = Critic(**critic_kwargs(cfg, model_kwargs(cfg)))
	x = rich_inputs(n, seed=seed)
	decisions = decisions_for(policy.eval(), x)
	targets = np.random.default_rng(seed).uniform(0.2, 0.8, (n, c.N_VALUE_OFFSETS)).astype(np.float32)
	decode = lambda rows: {k: v[rows] for k, v in x.items()}  # noqa: E731
	none = {"rivals": np.full((n, PRIVILEGED_RIVALS), -1, np.int64), "present": np.zeros((n, PRIVILEGED_RIVALS), np.float32), "share_logit": np.zeros(n, np.float32)}
	return cfg, policy, critic, decisions, targets, decode, none


def _run(cfg, policy, critic, decisions, targets, decode, none, pool):
	torch.manual_seed(9)
	np.random.seed(9)
	optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)
	crit = {"module": critic, "optimizer": critic_optimizer(critic, cfg), "rows": np.array([0, 3, 5], dtype=np.int64), **none, "pool": pool}
	metrics, _ = ppo_update(policy, optimizer, decisions, targets, None, cfg, decode=decode, advantages=np.linspace(-1, 1, len(decisions)).astype(np.float32), critic=crit)
	return metrics


def test_an_update_with_the_critic_runs_and_the_pool_reaches_the_critic_alone():
	cfg, policy, critic, decisions, targets, decode, none = _update_setup()
	p0, c0 = copy.deepcopy(policy), copy.deepcopy(critic)
	m_plain = _run(cfg, policy, critic, decisions, targets, decode, none, None)
	assert np.isfinite(m_plain["link_loss"]) and m_plain["link_loss"] > 0 and m_plain["critic_rows_own"] == 3
	assert np.isfinite(m_plain["critic_loss_own_first"]) and m_plain["critic_rows_pool"] == 0
	n = len(decisions)
	pool = {"decisions": decisions, "decode": decode, **{k: v.copy() for k, v in none.items()}, "targets": targets, "growth": np.full((n, c.N_VALUE_OFFSETS), np.nan, np.float32), "end": np.full(n, 0.3, np.float32)}
	policy2, critic2 = p0, c0
	m_pool = _run(cfg, policy2, critic2, decisions, targets, decode, none, pool)
	assert m_pool["critic_rows_pool"] == n and np.isfinite(m_pool["critic_loss_pool_first"])
	# the pool's rows: never in the policy's loss or the link loss (the same policy step either way), the critic's alone
	for (name, a), (_, b) in zip(policy.named_parameters(), policy2.named_parameters()):
		assert torch.equal(a, b), name
	assert any(not torch.equal(a, b) for a, b in zip(critic.parameters(), critic2.parameters()))


def test_the_critics_loss_falls_on_its_rows():
	cfg = CampaignConfig(**SMALL, critic_net=True)
	torch.manual_seed(5)
	critic = Critic(**critic_kwargs(cfg, model_kwargs(cfg)))
	opt = critic_optimizer(critic, cfg)
	x = tensors(rich_inputs(8, seed=5))
	targets = torch.from_numpy(np.random.default_rng(5).uniform(0.1, 0.9, (8, c.N_VALUE_OFFSETS)).astype(np.float32))
	r = torch.zeros(8, PRIVILEGED_RIVALS, dtype=torch.long)
	mask = torch.zeros(8, PRIVILEGED_RIVALS)
	losses = []
	for _ in range(30):
		_, h, phi = critic.trunk(x)
		out = critic.outputs(critic.head(h, h[r].detach(), mask, torch.zeros(8), rival_extra(phi, phi[r], mask)), torch.zeros(8))
		loss = critic_loss(out, phi, targets, torch.ones_like(targets), None, None, torch.full((8,), 0.4), torch.ones(8), None, 1.0)
		opt.zero_grad()
		loss.backward()
		opt.step()
		losses.append(float(loss))
	assert losses[-1] < losses[0] and all(np.isfinite(losses))


def test_running_out_of_gpu_memory_halves_the_critics_work_and_keeps_the_update(monkeypatch):
	"""(e5, 2026-11-18: 8 prepass chunks and a 512-row batch ran out of the GPU's memory on every update, each update's
	games dropped) The critic's prepass and its steps, out of memory once each, halve and retry the same update."""
	import campaign_model.train as T

	cfg, policy, critic, decisions, targets, decode, none = _update_setup(seed=7)
	monkeypatch.setattr(T, "CRITIC_PREPASS_CHUNKS", 8)
	monkeypatch.setattr(T, "CRITIC_OOM_FLOOR", 1)
	trunk = critic.trunk
	failed = {"prepass": False, "step": False}

	def flaky(x):
		rows = next(iter(x.values())).shape[0]
		if torch.is_grad_enabled() and not failed["step"] and rows >= 2:
			failed["step"] = True
			raise torch.OutOfMemoryError("forced (a critic step)")
		if not torch.is_grad_enabled() and not failed["prepass"] and rows >= 4:
			failed["prepass"] = True
			raise torch.OutOfMemoryError("forced (the prepass)")
		return trunk(x)

	monkeypatch.setattr(critic, "trunk", flaky)
	metrics = _run(cfg, policy, critic, decisions, targets, decode, none, None)
	assert failed["prepass"] and failed["step"]
	assert metrics["critic_oom_retries"] >= 2 and np.isfinite(metrics["link_loss"]) and np.isfinite(metrics["critic_loss_own_last"])


def test_the_critics_day_starts_are_the_same_in_big_calls_and_after_running_out_of_gpu_memory():
	"""critic_day_starts at 512 rows a call (was 64) and with the GPU's memory running out once: the same forecasts as
	at 2 rows a call."""
	import dataclasses
	import threading

	from campaign_model.empire import EmpireConfig
	from campaign_model.learner import critic_day_starts
	from campaign_model.records import Game
	from campaign_model.tests.test_labels import snapshot
	from campaign_model.tests.test_model import encoded

	cfg = CampaignConfig(**SMALL, critic_net=True)
	torch.manual_seed(11)
	policy = build_model(model_kwargs(cfg)).eval()
	critic = Critic(**critic_kwargs(cfg, model_kwargs(cfg))).eval()
	with torch.no_grad():
		critic.head.direct.weight.normal_(0.0, 0.05)
	games = []
	for g in range(2):
		x = rich_inputs(12, seed=30 + g)
		decisions = [dataclasses.replace(d, inputs=encoded(x, b), kind=int(c.DecisionKind.TURN), color=("RED", "BLUE")[b % 2], day=1 + b // 2) for b, d in enumerate(decisions_for(policy, x))]
		games.append(Game(decisions=decisions, ledgers={d: snapshot(d, 1000 + 300 * d, 1000) for d in range(1, 10)}, days=6))
	small = critic_day_starts(critic, games, threading.Lock(), EmpireConfig(), batch=2)
	big = critic_day_starts(critic, games, threading.Lock(), EmpireConfig())
	trunk, failed = critic.trunk, {"once": False}

	def flaky(x):
		if not failed["once"] and next(iter(x.values())).shape[0] >= 4:
			failed["once"] = True
			raise torch.OutOfMemoryError("forced (the day starts)")
		return trunk(x)

	critic.trunk = flaky
	oom = {"retries": 0}
	import campaign_model.train as T

	floor, T.CRITIC_OOM_FLOOR = T.CRITIC_OOM_FLOOR, 1
	try:
		halved = critic_day_starts(critic, games, threading.Lock(), EmpireConfig(), oom=oom)
	finally:
		T.CRITIC_OOM_FLOOR = floor
	assert failed["once"] and oom["retries"] >= 1
	assert any(small)

	def same(one, other, where):
		if isinstance(one, dict):
			assert one.keys() == other.keys(), where
			for key in one:
				same(one[key], other[key], f"{where}/{key}")
		elif isinstance(one, tuple):  # ((row, shares [3], growth [3], log Phi, V_end, prior) a player-day)
			assert len(one) == len(other), where
			for k, (u, v) in enumerate(zip(one, other)):
				same(u, v, f"{where}[{k}]")
		else:
			np.testing.assert_allclose(np.asarray(one, dtype=np.float64), np.asarray(other, dtype=np.float64), rtol=1e-4, atol=1e-5, err_msg=where)

	for g, (a, b, h) in enumerate(zip(small, big, halved)):
		same(a, b, f"game {g} big")
		same(a, h, f"game {g} halved")
