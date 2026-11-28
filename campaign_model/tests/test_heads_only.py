"""The heads-only step (config.policy_heads_only; the user, 2026-11-22 09:05, e5's design 09:06/09:12)."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from campaign_model import heads_only
from campaign_model.config import CampaignConfig
from campaign_model.critic import POLICY_ONLY, Critic, critic_kwargs, critic_optimizer
from campaign_model.learner import CampaignLearner, policy_from_critic
from campaign_model.model import build_model
from campaign_model.tests.test_critic import SMALL, _update_setup
from campaign_model.tests.test_model_v2 import rich_inputs
from campaign_model.tests.test_model_v2 import tensors
from campaign_model.train import make_optimizer, model_kwargs, parameter_groups, ppo_update


def _trained_critic(cfg, seed):
	torch.manual_seed(seed)
	critic = Critic(**critic_kwargs(cfg, model_kwargs(cfg)))
	with torch.no_grad():  # (a trained critic: its body moved off any init)
		for p in critic.body.parameters():
			p.add_(0.01 * torch.randn_like(p))
	return critic


def test_the_frozen_set_holds_everything_the_critics_trunk_uses_and_no_policy_head():
	"""What the critic's outputs reach (a backward of critic.trunk's) is frozen; POLICY_HEADS' modules get no gradient there."""
	cfg = CampaignConfig(**SMALL, critic_net=True)
	critic = _trained_critic(cfg, 5)
	policy = build_model(model_kwargs(cfg))
	frozen = set(heads_only.frozen_names(policy))
	critic.eval()
	link, hidden, phi = critic.trunk(tensors(rich_inputs(8, seed=5)))
	(link.float().sum() + hidden.float().sum() + 1e-6 * phi.float().sum()).backward()
	used = {k for k, p in critic.body.named_parameters() if p.grad is not None and bool((p.grad != 0).any())}
	assert used and used <= frozen
	assert not any(k.split(".")[0] in heads_only.POLICY_HEADS for k in used)
	assert all(k.startswith("link_map.") or k.split(".")[0] not in POLICY_ONLY for k in frozen)
	assert {"link_map.weight", "link_map.bias"} <= frozen
	# the policy's own heads and the second pass train
	assert "type_bias" not in frozen and not any(k.startswith(("again_block.", "foresight.", "decision.", "advantage.")) for k in frozen)


def test_the_optimizer_leaves_the_frozen_set_out():
	cfg = CampaignConfig(**SMALL, critic_net=True)
	policy = build_model(model_kwargs(cfg))
	f, fp, t, tp = heads_only.freeze(policy)
	names = set(heads_only.frozen_names(policy))
	assert f == len(names) and t == sum(1 for _ in policy.parameters()) - f and fp + tp == sum(p.numel() for p in policy.parameters())
	assert all(not p.requires_grad for n, p in policy.named_parameters() if n in names)
	grouped = {n for group in parameter_groups(policy).values() for n, _ in group}
	assert not grouped & names and len(grouped) == t - sum(1 for n, _ in policy.named_parameters() if n.startswith("aux_head."))  # (the auxiliary head: its own optimizer)
	opt = make_optimizer(policy, cfg)
	held = {id(p) for g in opt.param_groups for p in g["params"]}
	assert all(id(p) not in held for n, p in policy.named_parameters() if n in names)
	assert "corrections" not in {g["name"] for g in opt.param_groups}  # (the features' corrections all frozen: the group empty, left out)


def test_a_heads_only_update_moves_no_frozen_tensor_and_the_link_reads_zero():
	cfg, policy, critic, decisions, targets, decode, none = _update_setup(seed=23)
	with torch.no_grad():
		for p in critic.body.parameters():
			p.add_(0.01 * torch.randn_like(p))
	policy_from_critic(policy, critic)
	policy.link_before_again = True  # (the link at the critic's point: config.link_before_again, the stage-2 line's)
	heads_only.freeze(policy)
	names = heads_only.frozen_names(policy)
	before = heads_only.tensors_hash(policy.state_dict(), names)
	p0, c0 = copy.deepcopy(policy), copy.deepcopy(critic)
	torch.manual_seed(9)
	np.random.seed(9)
	crit = {"module": critic, "optimizer": critic_optimizer(critic, cfg), "rows": np.array([0, 3, 5], dtype=np.int64), **none, "pool": None, "frozen": True}
	metrics, _ = ppo_update(policy, make_optimizer(policy, cfg), decisions, targets, None, cfg, decode=decode, advantages=np.linspace(-1, 1, len(decisions)).astype(np.float32), critic=crit)
	assert heads_only.tensors_hash(policy.state_dict(), names) == before
	assert all(torch.equal(a, b) for (n, a), (_, b) in zip(policy.state_dict().items(), p0.state_dict().items()) if n in set(names))
	assert any(not torch.equal(a, b) for (n, a), (_, b) in zip(policy.named_parameters(), p0.named_parameters()) if n not in set(names))
	assert all(torch.equal(a, b) for (_, a), (_, b) in zip(critic.named_parameters(), c0.named_parameters()))
	assert np.isfinite(metrics["link_loss"]) and metrics["link_loss"] < 1e-6  # (the policy's state at the link point is the critic's)


def test_the_gradient_check_reads_nan_with_no_shared_layer_to_read():
	from campaign_model.foresight import gradient_check

	cfg = CampaignConfig(**SMALL, critic_net=True)
	policy = build_model(model_kwargs(cfg)).eval()
	heads_only.freeze(policy)
	out = policy(tensors(rich_inputs(4, seed=3)))
	main = out["type_logp"].float().nan_to_num(0.0, neginf=0.0).sum()
	read = gradient_check(policy, main, main * 0.5, {"policy": main}, prefix="grad_raw_")
	assert all(np.isnan(v) for v in read.values()) and "grad_raw_policy" in read


def test_heads_only_outside_stage_policy_stops_the_run():
	model = build_model(model_kwargs(CampaignConfig(**SMALL, critic_net=True)))
	learner = SimpleNamespace(model=model)
	with pytest.raises(SystemExit):
		CampaignLearner._freeze_heads_only(learner, CampaignConfig(**SMALL, critic_net=True, policy_heads_only=True, stage="joint"))
	CampaignLearner._freeze_heads_only(learner, CampaignConfig(**SMALL, critic_net=True, policy_heads_only=True, stage="policy", policy_body_from_critic=True))
	assert learner.heads_only[0] == len(heads_only.frozen_names(model))
	CampaignLearner._freeze_heads_only(learner, CampaignConfig(**SMALL, critic_net=True))
	assert learner.heads_only is None


def test_a_heads_only_resume_loads_the_trained_sets_moments_and_leaves_the_frozen_set_out():
	"""The restart path (learner.__init__ on resume: build, freeze, make the optimizer, load_optimizer by name): the
	trained tensors' Adam moments come back exactly, no frozen tensor enters the optimizer, the frozen set's hash holds."""
	from campaign_model.train import load_optimizer

	cfg = CampaignConfig(**SMALL, critic_net=True)
	torch.manual_seed(3)
	a = build_model(model_kwargs(cfg))
	heads_only.freeze(a)
	opt = make_optimizer(a, cfg)
	out = a(tensors(rich_inputs(4, seed=3)))
	out["type_logp"].float().nan_to_num(0.0, neginf=0.0).sum().backward()
	opt.step()
	saved = {"model": copy.deepcopy(a.state_dict()), "optimizer": copy.deepcopy(opt.state_dict())}
	b = build_model(model_kwargs(cfg))
	b.load_state_dict(saved["model"])
	heads_only.freeze(b)
	opt_b = make_optimizer(b, cfg)
	load_optimizer(opt_b, b, saved["optimizer"], saved["model"].keys())
	names = set(heads_only.frozen_names(b))
	ids = {id(p): n for n, p in b.named_parameters()}
	held = {ids[id(p)] for g in opt_b.param_groups for p in g["params"]}
	assert not held & names and held == {n for n, p in b.named_parameters() if n not in names and not n.startswith("aux_head.")}  # (the auxiliary head: its own optimizer)
	moments_a = {n: opt.state[p]["exp_avg"] for n, p in a.named_parameters() if p in opt.state}
	moments_b = {ids[id(p)]: opt_b.state[p]["exp_avg"] for g in opt_b.param_groups for p in g["params"] if p in opt_b.state}
	assert moments_a and set(moments_a) == set(moments_b) and all(torch.equal(moments_a[n], moments_b[n]) for n in moments_a)
	assert heads_only.tensors_hash(b.state_dict(), names) == heads_only.tensors_hash(saved["model"], names)
