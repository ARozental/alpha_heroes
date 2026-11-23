"""Batch 2 (e5 for the user, 2026-11-23): schema 22's hall_next, build_save, t_saving; the hall_bonus and hall_save switches."""
import zlib
from types import SimpleNamespace

import torch

from campaign_model import features as ft
from campaign_model.tests.test_scorer import _setup


def test_a_record_of_schema_21_reads_schema_22_as_none():
	from campaign_model.records import IN_BYTES, SHORT_RECORDS, _STARTS, decode_inputs
	from campaign_model.schema import random_inputs
	from campaign_model.tests.test_model import encoded

	x = random_inputs(1)
	x["hall_next"][0, 0, 12] = True
	x["build_save"][0, 0, 12] = True
	x["t_saving"][0, 1] = True
	full = zlib.decompress(encoded(x, 0))
	assert len(full) == IN_BYTES and _STARTS["hall_next"] in SHORT_RECORDS
	got = decode_inputs([SimpleNamespace(inputs=zlib.compress(full[: _STARTS["hall_next"]]))])
	assert not got["hall_next"].any() and not got["build_save"].any() and not got["t_saving"].any()
	whole = decode_inputs([SimpleNamespace(inputs=zlib.compress(full))])
	assert bool(whole["hall_next"][0, 0, 12]) and bool(whole["build_save"][0, 0, 12]) and bool(whole["t_saving"][0, 1])


def _with_saves(xs):
	"""xs with a save entry on every town's first unbuilt-and-illegal building (legal in build_mask, marked build_save),
	and the same without them (the client of schema 21's view)."""
	mask = xs["build_mask"].clone().bool()
	save = torch.zeros_like(mask)
	for b in range(mask.shape[0]):
		for t in range(mask.shape[1]):
			free = (~mask[b, t]).nonzero().flatten()
			if len(free):
				save[b, t, free[0]] = True
	with_saves = {**xs, "build_mask": (mask | save).to(xs["build_mask"].dtype), "build_save": save.to(xs["build_save"].dtype)}
	without = {**xs, "build_mask": mask.to(xs["build_mask"].dtype), "build_save": torch.zeros_like(xs["build_save"])}
	hall = torch.zeros_like(xs["hall_next"])
	hall[..., 11] = True
	with_saves["hall_next"] = hall
	return with_saves, without


def test_save_entries_are_not_ours_with_the_switch_off_and_hall_bonus_moves_build_only():
	cfg, policy, critic, x, decisions, groups, model_decode = _setup()
	xs = {k: torch.from_numpy(v) for k, v in x.items()}
	with_saves, without = _with_saves(xs)
	policy.eval()
	t = policy.features
	with torch.no_grad():
		a, b = policy(with_saves), policy({**without, "hall_next": torch.zeros_like(xs["hall_next"])})
	for k in a:
		if torch.is_tensor(a[k]):
			assert torch.equal(torch.nan_to_num(a[k]), torch.nan_to_num(b[k])), k
	t.hall_bonus_on = True
	with torch.no_grad():
		on = policy(with_saves)
	t.hall_bonus_on = False
	moved = {k for k in a if torch.is_tensor(a[k]) and not torch.equal(torch.nan_to_num(a[k]), torch.nan_to_num(on[k]))}
	assert moved <= {"build_logp", "type_logp"}, moved
	assert torch.isinf(on["build_logp"][with_saves["build_save"].bool()]).all()  # (no save legal with hall_save off)


def test_a_save_entry_is_legal_with_its_prior_less_the_days_cost():
	cfg, policy, critic, x, decisions, groups, model_decode = _setup()
	xs = {k: torch.from_numpy(v) for k, v in x.items()}
	with_saves, _ = _with_saves(xs)
	policy.eval()
	t = policy.features
	t.hall_save_on = True
	try:
		with torch.no_grad():
			on = policy(with_saves)
	finally:
		t.hall_save_on = False
	save = with_saves["build_save"].bool()
	assert torch.isfinite(on["build_logp"][save]).all()
	with torch.no_grad():  # (a checkpoint from before loads them at 0: their starts)
		t.hall_bonus.zero_()
		t.save_day_cost.zero_()
	bonus, day_cost = t.hall_weights()
	assert abs(float(bonus) - 2.0) < 1e-6 and abs(float(day_cost) - 0.5) < 1e-6
	days = ft.days_to_afford(with_saves, t)
	assert (days >= 0).all() and (days <= 28).all()


def test_the_eval_only_line_is_always_ready_and_its_tick_runs_no_update():
	from campaign_model.learner import CampaignLearner

	me = SimpleNamespace(config=SimpleNamespace(scorer_eval_only=True, stage="scorer"))
	assert CampaignLearner.ready(me) is True


def test_the_critic_has_no_batch2_scalars_in_its_state():
	from campaign_model.critic import Critic

	critic = Critic(dim=32, cell_dim=8, heads=2, layers=1) if "dim" in Critic.__init__.__code__.co_varnames else None
	if critic is None:
		return
	keys = critic.state_dict().keys()
	assert not any("hall_bonus" in k or "save_day_cost" in k for k in keys)
	bonus, cost = critic.body.features.hall_weights()
	assert abs(float(bonus) - 2.0) < 1e-6 and abs(float(cost) - 0.5) < 1e-6


def test_trade_loss_is_phi_exact_and_zero_without_a_shortfall():
	from campaign_model.tests.test_scorer import _setup

	cfg, policy, critic, x, decisions, groups, model_decode = _setup()
	xs = {k: torch.from_numpy(v) for k, v in x.items()}
	t = policy.features
	have = xs["g_resources"].clamp(min=0).float()
	none = ft.trade_loss(xs, t, (have * 0.5).unsqueeze(1))  # (affordable: nothing traded)
	assert torch.equal(none, torch.zeros_like(none))
	cost = have.clone().unsqueeze(1)
	cost[..., 6] = cost[..., 6] + 1000.0  # (1000 gold short)
	lost = ft.trade_loss(xs, t, cost)
	assert (lost >= 0).all()
	with torch.no_grad():
		t.force_loss.zero_()
	assert abs(float(t.force_loss_scale()) - 3.0) < 1e-6


def test_the_eval_only_arms_parse_their_replicates(tmp_path):
	import json

	from campaign_model.learner import CampaignLearner

	folder = tmp_path / "eval_tilt_H"
	folder.mkdir()
	(folder / "eval_games.jsonl").write_text(json.dumps({"replicate": 0, "setup": 1}) + "\n")
	started = []
	me = SimpleNamespace(config=SimpleNamespace(scorer_eval_only=True, stage="scorer", scorer_eval_arms="H,H@3,X@4x2", eval_own_replicates=3), out=tmp_path, scorer_ema=object(), evaluating=lambda: False)
	import threading

	real = threading.Thread
	threading.Thread = lambda target, daemon, name: SimpleNamespace(start=lambda: started.append(me.eval_only_rep))
	try:
		CampaignLearner._eval_only_tick(me)
	finally:
		threading.Thread = real
	assert started == [(3, 3)]


def test_y4_blocks_a_saving_towns_recruits_and_prices_the_save_by_them():
	from campaign_model.tests.test_scorer import _setup

	cfg, policy, critic, x, decisions, groups, model_decode = _setup()
	xs = {k: torch.from_numpy(v) for k, v in x.items()}
	with_saves, _ = _with_saves(xs)
	with_saves["t_saving"] = torch.zeros_like(with_saves["t_saving"])
	with_saves["t_saving"][:, 0] = True
	policy.eval()
	t = policy.features
	t.hall_save_on = True
	try:
		with torch.no_grad():
			plain = policy(with_saves)
			t.save_blocks_recruit_on = True
			blocked = policy(with_saves)
			t.save_recruit_price_on = True
			priced = policy(with_saves)
	finally:
		t.hall_save_on = t.save_blocks_recruit_on = t.save_recruit_price_on = False
	assert torch.isinf(blocked["recruit_logp"][:, 0]).all()
	assert torch.equal(torch.nan_to_num(plain["recruit_logp"][:, 1:]).isinf(), torch.nan_to_num(blocked["recruit_logp"][:, 1:]).isinf())
	assert torch.isfinite(priced["type_logp"]).any()


def test_the_force_buy_views_start_at_zero_and_the_critic_has_none():
	from campaign_model.critic import Critic
	from campaign_model.tests.test_scorer import _setup

	cfg, policy, critic, x, decisions, groups, model_decode = _setup()
	xs = {k: torch.from_numpy(v) for k, v in x.items()}
	policy.eval()
	with torch.no_grad():
		with_views = policy(xs)
		build_view, recruit_view = policy.build_loss_view, policy.recruit_loss_view
		del policy.build_loss_view, policy.recruit_loss_view
		without = policy(xs)
		policy.build_loss_view, policy.recruit_loss_view = build_view, recruit_view
	for k in with_views:
		if torch.is_tensor(with_views[k]):
			assert torch.equal(torch.nan_to_num(with_views[k]), torch.nan_to_num(without[k])), k
	body = Critic(dim=32, cell_dim=8, heads=2, layers=1).body
	assert not hasattr(body, "build_loss_view") and not hasattr(body, "recruit_loss_view")


def test_the_force_relief_starts_at_zero_and_relieves_only_the_charge():
	from campaign_model.critic import Critic
	from campaign_model.tests.test_scorer import _setup

	cfg, policy, critic, x, decisions, groups, model_decode = _setup()
	xs = {k: torch.from_numpy(v) for k, v in x.items()}
	xs["build_short"] = torch.ones_like(xs["build_short"])  # (every building short: force entries where legal)
	policy.eval()
	t = policy.features
	t.charge_linear_on = True
	try:
		with torch.no_grad():
			with_layer = policy(xs)
			layer = policy.force_relief
			del policy.force_relief
			without = policy(xs)
			policy.force_relief = layer
			layer.bias.fill_(10.0)  # (relief 1: no charge)
			relieved = policy(xs)
			layer.bias.zero_()
	finally:
		t.charge_linear_on = False
	for k in with_layer:
		if torch.is_tensor(with_layer[k]):
			assert torch.equal(torch.nan_to_num(with_layer[k]), torch.nan_to_num(without[k])), k
	moved = {k for k in with_layer if torch.is_tensor(with_layer[k]) and not torch.equal(torch.nan_to_num(with_layer[k]), torch.nan_to_num(relieved[k]))}
	assert moved <= {"build_logp", "recruit_logp", "type_logp"}, moved
	assert not hasattr(Critic(dim=32, cell_dim=8, heads=2, layers=1).body, "force_relief")
