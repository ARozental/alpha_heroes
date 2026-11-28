"""The critic's daily heads (config.critic_days; e5 for the user, 2026-11-19 20:33): one output matrix share +0..+D,
growth +0..+D and V_end, every existing consumer reading the view at days 2, 5, 7; a checkpoint of today's seven
outputs migrated with V2 V5 V7 G2 G5 G7 V_end bit for bit and Adam's moments with their rows; the daily loss a mean
over the known days at today's three heads' size; the head weights' view; critic_progress.csv's header extended."""
import copy
import dataclasses

import numpy as np
import pytest
import torch

from campaign_model.config import CampaignConfig
from campaign_model.critic import VIEW_DAYS, Critic, critic_kwargs, critic_optimizer, daily_source, load_critic, rival_extra
from campaign_model.model_v2 import PRIVILEGED_RIVALS
from campaign_model.tests.test_critic import SMALL, tensors
from campaign_model.tests.test_model_v2 import rich_inputs
from campaign_model.train import GROWTH_CAP, critic_loss, daily_part, model_kwargs, stream_head_weights

DAYS = 28


def heads_of(critic, x):
	"""The privileged head's outputs and the free head's on x (no gradient)."""
	with torch.no_grad():
		_, h, p = critic.trunk(x)
		n = h.shape[0]
		r = torch.zeros(n, PRIVILEGED_RIVALS, dtype=torch.long)
		mask, sl = torch.ones(n, PRIVILEGED_RIVALS), torch.linspace(-1, 1, n)
		raw = critic.head(h, h[r], mask, sl, rival_extra(p, p[r], mask))
		return critic.outputs(raw, sl), critic.free(h)


def trained_old(seed=13):
	"""A critic of today's seven outputs with every head weight moved and its Adam moments (two steps)."""
	cfg = CampaignConfig(**SMALL, critic_net=True)
	torch.manual_seed(seed)
	old = Critic(**critic_kwargs(cfg, model_kwargs(cfg)))
	with torch.no_grad():
		for q in list(old.head.parameters()) + list(old.free.parameters()):
			q.add_(torch.randn_like(q) * 0.05)
	opt = critic_optimizer(old, cfg)
	x = tensors(rich_inputs(4, seed=seed))
	for _ in range(2):
		out, free = heads_of_grad(old, x)
		(out["value_logit"].square().sum() + out["growth_logit"].sum() + out["end_logit"].sum() + free["value_logit"].sum() + free["growth_logit"].square().sum()).backward()
		opt.step()
		opt.zero_grad()
	return cfg, old, opt, x


def heads_of_grad(critic, x):
	_, h, p = critic.trunk(x)
	n = h.shape[0]
	r = torch.zeros(n, PRIVILEGED_RIVALS, dtype=torch.long)
	mask, sl = torch.ones(n, PRIVILEGED_RIVALS), torch.linspace(-1, 1, n)
	return critic.outputs(critic.head(h, h[r], mask, sl, rival_extra(p, p[r], mask)), sl), critic.free(h)


def test_a_seven_output_checkpoint_migrates_with_the_view_bit_for_bit_and_adams_moments_with_their_rows():
	cfg, old, opt, x = trained_old()
	before, before_free = heads_of(old, x)
	daily_cfg = dataclasses.replace(cfg, critic_days=DAYS)
	new = Critic(**critic_kwargs(daily_cfg, model_kwargs(daily_cfg)))
	assert new.days == DAYS and new.head.direct.out_features == 2 * (DAYS + 1) + 1
	new, new_opt, added = load_critic(new, daily_cfg, copy.deepcopy(old.state_dict()), copy.deepcopy(opt.state_dict()))
	assert added == []
	after, after_free = heads_of(new, x)
	# The weights are copied bit for bit; the outputs agree to float32 rounding only: a wider matmul sums in another
	# order (the privileged head's 59 outputs against 7, the free head's 29 against 3), so 1e-6, not equality
	src = daily_source(DAYS)
	old_state, new_state = old.state_dict(), new.state_dict()
	k = DAYS + 1
	assert torch.equal(new_state["head.direct.weight"][[2, 5, 7, k + 2, k + 5, k + 7, 2 * k]], old_state["head.direct.weight"])
	assert torch.equal(new_state["free.value_heads.weight"][[2, 5, 7]], old_state["free.value_heads.weight"]) and torch.equal(new_state["free.growth_heads.bias"][[2, 5, 7]], old_state["free.growth_heads.bias"])
	close = lambda a, b: torch.allclose(a, b, rtol=0.0, atol=1e-6)  # noqa: E731
	for key in ("value_logit", "growth_logit", "end_logit"):  # (the view and V_end)
		assert close(after[key], before[key]), key
		if key != "end_logit":
			assert close(after_free[key], before_free[key]), key
	for d in range(DAYS + 1):  # (every day its source's copy)
		assert close(after["value_daily_logit"][:, d], before["value_logit"][:, src[d]])
		assert close(after["growth_daily_logit"][:, d], before["growth_logit"][:, src[d]])
		assert close(after_free["value_daily_logit"][:, d], before_free["value_logit"][:, src[d]])
	assert [src[k] for k in VIEW_DAYS] == [0, 1, 2] and src[:9] == [0, 0, 0, 0, 1, 1, 2, 2, 2]
	names = [n for n, _ in new.named_parameters()]
	order = {id(q): n for n, q in new.named_parameters()}
	index = {order[id(q)]: i for i, q in enumerate(q for g in new_opt.param_groups for q in g["params"])}
	direct = new_opt.state_dict()["state"][index["head.direct.weight"]]["exp_avg"]
	old_direct = opt.state_dict()["state"][index["head.direct.weight"]]["exp_avg"]
	assert torch.equal(direct[[2, 5, 7]], old_direct[:3]) and torch.equal(direct[[k + 2, k + 5, k + 7]], old_direct[3:6]) and torch.equal(direct[2 * k], old_direct[6])
	assert torch.equal(direct[k + 20], old_direct[5]) and float(direct[:k].abs().sum()) > 0  # (a far day's moments: G7's)
	assert "head.direct.weight" in names
	again, _, none = load_critic(Critic(**critic_kwargs(daily_cfg, model_kwargs(daily_cfg))), daily_cfg, copy.deepcopy(new.state_dict()), copy.deepcopy(new_opt.state_dict()))
	assert none == [] and torch.equal(heads_of(again, x)[0]["value_daily_logit"], after["value_daily_logit"])  # (the daily checkpoint: as it is)
	with pytest.raises(RuntimeError):  # (strict: a mismatched checkpoint is refused, never half-loaded)
		load_critic(Critic(**critic_kwargs(daily_cfg, model_kwargs(daily_cfg))), daily_cfg, {k: v for k, v in old.state_dict().items() if not k.startswith("head.dense")}, copy.deepcopy(opt.state_dict()))


def test_the_view_needs_days_two_five_seven_and_a_plain_critic_has_no_daily_outputs():
	cfg = CampaignConfig(**SMALL, critic_net=True)
	with pytest.raises(ValueError, match="view"):
		Critic(**{**critic_kwargs(cfg, model_kwargs(cfg)), "days": 5})
	plain, _ = heads_of(Critic(**critic_kwargs(cfg, model_kwargs(cfg))), tensors(rich_inputs(2, seed=1)))
	assert "value_daily_logit" not in plain and plain["value_logit"].shape[1] == 3


def test_the_daily_loss_is_todays_size_when_every_day_reads_the_same():
	"""Every day's targets and logits a copy of one horizon's: the daily loss equals today's on three such heads (its
	mean over the known days at three heads' size); a day with no row neither counts nor dilutes."""
	n, k = 6, DAYS + 1
	g = torch.Generator().manual_seed(3)
	t1, l1 = torch.rand(n, 1, generator=g), torch.randn(n, 1, generator=g)
	gr1, gl1 = torch.randn(n, 1, generator=g) * 0.3, torch.randn(n, 1, generator=g)
	phi = torch.full((n,), 1000.0)
	end, ev = torch.rand(n, generator=g), torch.ones(n)
	view = {"value_logit": l1.expand(n, 3), "growth_logit": gl1.expand(n, 3), "end_logit": torch.randn(n, generator=g)}
	daily = {**view, "value_daily_logit": l1.expand(n, k), "growth_daily_logit": gl1.expand(n, k)}
	growth_abs = torch.log(phi).unsqueeze(-1) + gr1
	ones3, onesk = torch.ones(n, 3), torch.ones(n, k)
	today = critic_loss(view, phi, t1.expand(n, 3), ones3, growth_abs.expand(n, 3), ones3, end, ev, None, 0.5)
	labels = (t1.expand(n, k), onesk, growth_abs.expand(n, k), onesk)
	assert float(critic_loss(daily, phi, t1.expand(n, 3), ones3, growth_abs.expand(n, 3), ones3, end, ev, None, 0.5, daily=labels)) == pytest.approx(float(today), rel=1e-6)
	gaps = onesk.clone()
	gaps[:, 20:] = 0  # (days 20.. unknown on every row)
	labels_gaps = (t1.expand(n, k), gaps, growth_abs.expand(n, k), gaps)
	assert float(critic_loss(daily, phi, t1.expand(n, 3), ones3, growth_abs.expand(n, 3), ones3, end, ev, None, 0.5, daily=labels_gaps)) == pytest.approx(float(today), rel=1e-6)
	losses = torch.arange(k, dtype=torch.float32)
	assert float(daily_part(losses, onesk, torch.ones(k))) == pytest.approx(3 * float(losses.mean()))


def test_the_stream_head_weights_give_each_day_one_and_the_view_reads_days_two_five_seven():
	cfg = dataclasses.replace(CampaignConfig(**SMALL, critic_net=True), critic_days=DAYS)
	n, k = 50, DAYS + 1
	g = torch.Generator().manual_seed(5)
	spread = torch.linspace(0.02, 0.3, k)  # (a far day's targets spread wider)
	pool_t = {"targets_daily": (0.5 + torch.randn(n, k, generator=g) * spread).clamp(0, 1), "share_daily_valid": torch.ones(n, k),
		"growth_daily": torch.log(torch.full((n, k), 1000.0)) + torch.randn(n, k, generator=g) * spread * 3, "growth_daily_valid": torch.ones(n, k),
		"end": torch.rand(n, generator=g), "end_valid": torch.ones(n)}
	head_w, var, weights = stream_head_weights(pool_t, torch.full((n,), 1000.0), np.arange(n), {"ramp": 1.0}, cfg, "cpu")
	assert head_w["w:share_daily"].shape == (k,) and head_w["w:growth_daily"].shape == (k,) and head_w["w:share"].shape == (3,)
	assert torch.equal(head_w["w:share"], head_w["w:share_daily"][list(VIEW_DAYS)]) and torch.equal(head_w["w:growth"], head_w["w:growth_daily"][list(VIEW_DAYS)])
	assert float(head_w["w:share_daily"][0]) > float(head_w["w:share_daily"][-1])  # (the wider day weighted less)


def test_the_critic_progress_header_grows_in_place_and_the_rows_stay(tmp_path):
	from types import SimpleNamespace

	from campaign_model import learner as L

	learner = SimpleNamespace(out=tmp_path, version=1)
	old = L.CRITIC_PROGRESS[: L.CRITIC_PROGRESS.index("nk2_over_memory") + 1]
	path = tmp_path / "critic_progress.csv"
	path.write_text(",".join(("version", "time", "seconds") + old) + "\n" + ",".join(["0", "1", "2"] + ["0.5"] * len(old)) + "\n")
	L.write_critic_progress(learner, {"critic_fixed_daily_pool_mean": 0.25}, 3.0)
	lines = path.read_text().splitlines()
	assert lines[0] == ",".join(("version", "time", "seconds") + L.CRITIC_PROGRESS) and len(lines) == 3
	assert lines[1].split(",")[3] == "0.5" and lines[2].split(",")[3 + L.CRITIC_PROGRESS.index("critic_fixed_daily_pool_mean")] == "0.25"


def test_a_critic_only_update_with_daily_heads_trains_them_on_the_streams_daily_labels_and_reads_the_second_held_out(tmp_path, capsys):
	"""campaign.stage "critic" with config.critic_days: the stream's games labelled daily, the first game to the old
	held-out, the second to the daily one; an update trains the daily heads (far days move, not only the view), reads
	both held-outs (the daily one: each day's unexplained share, their means, the fixed daily ruler), writes the daily
	columns, and the head weights carry each day; the policy unmoved."""
	import threading
	from types import SimpleNamespace

	from campaign_model.empire import EmpireConfig
	from campaign_model.learner import CampaignLearner, body_from_policy
	from campaign_model.model import build_model
	from campaign_model.nk2_stream import NK2Stream
	from campaign_model.tests.test_critic_store import small_game
	from campaign_model.tests.test_model import encoded
	from campaign_model.tests.test_nk2_stream import Recorder

	cfg = CampaignConfig(**SMALL, critic_net=True, critic_batch=4, nk2_stream=True, stage="critic", nk2_rows=8, nk2_floor_games=1, nk2_heldout_games=1, nk2_heldout_rows=4, head_scale=True, critic_days=DAYS)
	torch.manual_seed(5)
	policy = build_model(model_kwargs(cfg))
	critic = Critic(**critic_kwargs(cfg, model_kwargs(cfg)))
	body_from_policy(critic, policy)
	stream = NK2Stream(1, 4, 1, heldout_path=tmp_path / "nk2_heldout.pkl", seed=1, daily_heldout_path=tmp_path / "nk2_heldout_daily.pkl")
	from campaign_model.belly import BellyRule

	learner = SimpleNamespace(config=cfg, critic=critic, critic_optimizer=critic_optimizer(critic, cfg), model=policy, version=0, device=torch.device("cpu"), model_lock=threading.Lock(),
		out=tmp_path, writer=Recorder(), nk2_stream=stream, nk2_heldout_batch=None, nk2_heldout_daily_batch=None, empire=EmpireConfig(), labels=None,
		belly_rule=BellyRule(belly=cfg.belly_start, days=DAYS, window=3))
	learner._save = lambda path: None
	x = rich_inputs(8, seed=5)
	for i in range(5):
		CampaignLearner.nk2_arrived(learner, {"key": f"g{i}", "game": small_game(days=12, inputs=[encoded(x, b) for b in range(8)]), "host": "pc"})
	assert stream.heldout and stream.daily_heldout and "targets_daily" in stream.daily_heldout[0]
	p0 = copy.deepcopy(policy.state_dict())
	before = copy.deepcopy(critic.head.direct.weight.detach())
	assert CampaignLearner.step(learner, 0)
	k = DAYS + 1
	moved = (critic.head.direct.weight.detach() - before).abs().sum(dim=1)
	assert float(moved[[0, 1, 3]].min()) > 0  # (days 0, 1, 3: daily heads off the view, inside the belly, moved)
	assert float(moved[9]) == 0.0  # (day 9: no weight at B = 3, the belly's 90% day is 5: untrained until B reaches it)
	assert all(torch.equal(v, p0[name]) for name, v in policy.state_dict().items())
	assert len(learner.head_var["share_daily"]) == k and len(learner.head_var["growth_daily"]) == k
	rows = (tmp_path / "critic_progress.csv").read_text().splitlines()
	last = dict(zip(rows[0].split(","), rows[-1].split(",")))
	for key in ("critic_fixed_daily_pool_mean", "critic_fixed_daily_pool_heldout_daily", "critic_unexplained_pool_heldout_daily", "critic_heads/unexplained_Vdays_heldout_daily"):
		assert np.isfinite(float(last[key])), key
	assert np.isfinite(float(last["critic_fixed_six_pool_heldout"]))  # (the old held-out's series goes on)
	tags = learner.writer.tags
	assert {"critic_days/share_heldout_daily_00", "critic_days/growth_heldout_daily_02", "critic/fixed_daily_pool", "critic/unexplained_pool_heldout_daily"} <= set(tags)
	assert "critic_heads/unexplained_Vdays_heldout_daily" in tags and "critic_heads/unexplained_V2_heldout" in tags
	# (the belly: the user's charts, the rule fed, its line; through the TB filter under the same names)
	from campaign_model.tb_filter import tracked

	for name in ("poisson_parameter", "total_loss_heldout", "total_loss_visible_heldout", "all_days_heldout", "all_days_visible_heldout"):
		assert f"critic/{name}" in tags and tracked(f"critic/{name}") == f"critic/{name}", name
	assert tags["critic/poisson_parameter"][-1][1] == 3.0 and np.isfinite(tags["critic/total_loss_heldout"][-1][1])  # (a toy game's near-constant days: any finite value)
	assert len(learner.belly_rule.pending["end"]) == 1 and tracked("critic_days/share_heldout_daily_03") == "critic_days/share_heldout_daily_03"
	assert np.isfinite(float(last["critic_total_loss_heldout"])) and float(last["critic_poisson_parameter"]) == 3.0
	# (the skill reading: its ridge fitted on the first daily read and saved beside the held-out, the chart under its name)
	assert any(line.startswith("campaign critic seconds: taken ") for line in capsys.readouterr().out.splitlines())
	assert "critic_skill_beyond_obvious_heldout" in last and tracked("critic/skill_beyond_obvious_heldout") == "critic/skill_beyond_obvious_heldout"  # (a toy held-out under 30 rows a day: nan, not charted)
	assert (tmp_path / "nk2_heldout_daily_ridge.json").exists() and len(learner.ridge_daily["share"]) == DAYS + 1  # (V2..Vend by name go on)


def test_a_progress_file_whose_rows_do_not_fit_its_header_is_kept_apart_and_a_new_one_begun(tmp_path):
	"""(b1, 2026-11-20) joint10's file had a 28-field header over rows of 29 and 48 fields: extending its header in place
	would mislabel them; such a file is renamed critic_progress_upto_v<last>.csv and a new one begun."""
	from types import SimpleNamespace

	from campaign_model import learner as L

	learner = SimpleNamespace(out=tmp_path, version=9)
	path = tmp_path / "critic_progress.csv"
	old = ["version", "time", "seconds"] + ["x"] * 25
	path.write_text(",".join(old) + "\n" + ",".join(["7"] + ["1"] * 28) + "\n" + ",".join(["8"] + ["1"] * 47) + "\n")
	L.write_critic_progress(learner, {"critic_poisson_parameter": 3.25}, 2.0)
	kept = tmp_path / "critic_progress_upto_v8.csv"
	assert kept.exists() and len(kept.read_text().splitlines()) == 3
	lines = path.read_text().splitlines()
	assert lines[0] == ",".join(("version", "time", "seconds") + L.CRITIC_PROGRESS) and len(lines) == 2 and lines[1].split(",")[0] == "9"
	assert L.CRITIC_PROGRESS.index("critic_fixed_six_pool_mean") > L.CRITIC_PROGRESS.index("nk2_over_memory")  # (every column ever added after the ones before it)


def test_the_critic_paths_wire_decode_gives_the_numpy_decodes_inputs_and_states(monkeypatch):
	"""campaign.critic_wire_decode (e5's profile, 2026-11-20: the numpy decode the update's wall): the bytes as recorded,
	cut and converted (records.inputs_on_device), equal decode_inputs' field for field, and pool_states' states with it
	equal those without (forced on here on the CPU: on CUDA by converts_on_device)."""
	from campaign_model import train
	from campaign_model.critic_store import assemble, game_groups
	from campaign_model.records import decode_inputs, decode_wire, inputs_on_device
	from campaign_model.tests.test_critic_store import CHANGE, small_game
	from campaign_model.tests.test_model import encoded

	x = rich_inputs(8, seed=5)
	game = small_game(days=6, inputs=[encoded(x, b) for b in range(8)])
	rows = game.decisions[:6]
	a, b = decode_inputs(rows), inputs_on_device(torch.from_numpy(np.asarray(decode_wire(rows))))
	assert set(a) == set(b) and all(np.array_equal(a[k], b[k].numpy()) and str(torch.from_numpy(a[k]).dtype) == str(b[k].dtype) for k in a)
	cfg = CampaignConfig(**SMALL, critic_net=True)
	torch.manual_seed(2)
	critic = Critic(**critic_kwargs(cfg, model_kwargs(cfg))).eval()
	pool = assemble(game_groups(game, "g", dataclasses.replace(CHANGE, critic_days=DAYS), rng=np.random.default_rng(1)), rng=np.random.default_rng(0))
	plain = train.pool_states(critic, pool, torch.device("cpu"), cfg)
	monkeypatch.setattr(train, "converts_on_device", lambda device: True)
	monkeypatch.setattr(train, "wire_for", lambda decisions, device: torch.from_numpy(np.asarray(decode_wire(decisions))))
	wired = train.pool_states(critic, pool, torch.device("cpu"), dataclasses.replace(cfg, critic_wire_decode=True))
	assert getattr(wired[3], "convert", None) is not None and getattr(plain[3], "convert", None) is None
	assert torch.equal(plain[1], wired[1]) and torch.equal(plain[2], wired[2])


def test_off_the_streams_reading_updates_only_the_rivals_rows_get_states_and_the_update_is_the_same():
	"""config.critic_stream_reading_every (e5 for the user, 2026-11-20): pool_states with `full` gives the same Phi on
	every row (phi_only = the trunk's) and the same states on the rows read (the rivals'); an update off its reading
	updates moves the critic as one with the reading, from the same pool and seeds (the steps read only the rivals'
	states, the head weights only Phi), and makes no before-step reading."""
	from campaign_model.belly import belly_weights
	from campaign_model.critic_store import assemble, game_groups
	from campaign_model.tests.test_critic_store import CHANGE, small_game
	from campaign_model.tests.test_model import encoded
	from campaign_model.train import pool_states, train_critic

	x = rich_inputs(8, seed=5)
	cfg = CampaignConfig(**SMALL, critic_net=True, critic_batch=4, critic_days=DAYS)
	torch.manual_seed(2)
	critic = Critic(**critic_kwargs(cfg, model_kwargs(cfg)))
	groups = [g for i in range(3) for g in game_groups(small_game(days=8, inputs=[encoded(x, b) for b in range(8)]), f"g{i}", dataclasses.replace(CHANGE, critic_days=DAYS), rng=np.random.default_rng(i))]
	pool = assemble(groups, rng=np.random.default_rng(0))
	full = np.zeros(len(pool["decisions"]), dtype=bool)
	referenced = np.asarray(pool["rivals"])[pool["train"]]
	full[referenced[referenced >= 0]] = True
	assert 0 < full.sum() < len(full) and not full[pool["train"]].any()
	critic.eval()
	_, h_all, phi_all, _, _ = pool_states(critic, pool, torch.device("cpu"), cfg)
	_, h_some, phi_some, _, _ = pool_states(critic, pool, torch.device("cpu"), cfg, full=full)
	assert torch.allclose(phi_all, phi_some, rtol=1e-5) and torch.allclose(h_all[full], h_some[full], atol=1e-5) and float(h_some[~full].abs().sum()) == 0.0
	results = []
	for reading in (True, False):
		cm = copy.deepcopy(critic)
		opt = critic_optimizer(cm, cfg)
		crit = {"module": cm, "optimizer": opt, "pool": pool, "pool_heldout": None, "pool_heldout_daily": None, "oom": {"retries": 0}, "stream_reading": reading,
			"belly": belly_weights(3.0, DAYS, 0.10), "belly_value": 3.0}
		torch.manual_seed(11)
		np.random.seed(11)
		none = torch.zeros(0, dtype=torch.long)
		metrics = train_critic(cm, crit, cfg, none, *([None] * 12), lambda chunks: iter(()), None, torch.device("cpu"), head_scale={"var": None, "ramp": 1.0})
		results.append((cm, metrics))
	(with_reading, m_with), (without, m_without) = results
	assert "critic_unexplained_pool" in m_with and "critic_unexplained_pool" not in m_without and m_without["critic_rows_pool_states"] == int(full.sum())
	assert m_with["head_weights"] == m_without["head_weights"] or all(np.allclose(m_with["head_weights"][k], m_without["head_weights"][k], rtol=1e-5) for k in m_with["head_weights"])
	for (name, a), (_, b) in zip(with_reading.state_dict().items(), without.state_dict().items()):
		assert torch.allclose(a, b, atol=1e-6), name
	assert any(not torch.equal(a, b) for a, b in zip(critic.state_dict().values(), without.state_dict().values()))  # (the update moved it)


def test_the_critics_fused_adamw_makes_plain_adamws_update_to_float_rounding():
	"""config.critic_fused_adam (e5 for the user, 2026-11-20): from the same weights and gradients, 3 steps of the fused
	AdamW (a fresh one, and one loaded from a plain one's state through load_critic) give plain AdamW's weights within float
	rounding (the bound printed); off, the loaded groups are as before."""
	from campaign_model.critic import load_critic

	cfg = CampaignConfig(**SMALL, critic_net=True)
	torch.manual_seed(4)
	base = Critic(**critic_kwargs(cfg, model_kwargs(cfg)))
	plain_opt = critic_optimizer(base, cfg)
	for p in base.parameters():
		p.grad = torch.randn_like(p) * 1e-3
	plain_opt.step()  # (a state to load)
	saved_c, saved_o = copy.deepcopy(base.state_dict()), copy.deepcopy(plain_opt.state_dict())
	grads = [[torch.randn_like(p) * 1e-3 for p in base.parameters()] for _ in range(3)]
	results = {}
	for name, fused in (("plain", False), ("fused", True)):
		c2 = Critic(**critic_kwargs(cfg, model_kwargs(cfg)))
		cfg2 = dataclasses.replace(cfg, critic_fused_adam=fused)
		c2, opt, _ = load_critic(c2, cfg2, copy.deepcopy(saved_c), copy.deepcopy(saved_o))  # (a copy each: the load keeps the state's tensors, the steps change them in place)
		assert all(bool(g.get("fused")) == fused for g in opt.param_groups)
		for step in grads:
			for p, g in zip(c2.parameters(), step):
				p.grad = g.clone()
			opt.step()
		results[name] = [p.detach().clone() for p in c2.parameters()]
	worst = max(float((a - b).abs().max()) for a, b in zip(results["plain"], results["fused"]))
	scale = max(float(a.abs().max()) for a in results["plain"])
	print(f"fused against plain AdamW, 3 steps: largest difference {worst:.2e} (weights up to {scale:.2e})")
	assert worst <= 1e-6 * max(scale, 1.0)


def test_the_critics_graphed_reads_give_the_eager_reads_states(monkeypatch):
	"""config.critic_graphs (G1, e5 for the user 2026-11-20): pool_states through Graphs (here a stand-in that runs the
	recorded model eagerly with the same budget and prepare, the real CUDA graph's first replay is checked against eager
	in graphs.Graphs.eval) gives the eager read's states, Phi and players; whole chunks at the window budget (or every slot
	when a chunk needs more), the last partial chunk eager, counted; chunk_windows equals records.heroes_in's count."""
	from campaign_model import train
	from campaign_model.critic_store import assemble, game_groups
	from campaign_model.graphs import window_budget
	from campaign_model.records import decode_wire, heroes_in
	from campaign_model.tests.test_critic_store import CHANGE, small_game
	from campaign_model.tests.test_model import encoded

	x = rich_inputs(8, seed=5)
	cfg = CampaignConfig(**SMALL, critic_net=True, critic_wire_decode=True)
	torch.manual_seed(2)
	critic = Critic(**critic_kwargs(cfg, model_kwargs(cfg))).eval()
	groups = [g for i in range(2) for g in game_groups(small_game(days=8, inputs=[encoded(x, b) for b in range(8)]), f"g{i}", dataclasses.replace(CHANGE, critic_days=DAYS), rng=np.random.default_rng(i))]
	pool = assemble(groups, rng=np.random.default_rng(0))
	wire = torch.from_numpy(np.asarray(decode_wire(pool["decisions"])))
	assert train.chunk_windows(wire) == int(heroes_in(wire.numpy()).sum())

	class StandIn:
		def __init__(self, model):
			self.model = model

		def eval(self, inputs, budget=None, prepare=None):
			with torch.no_grad(), window_budget(self.model, budget):
				out = self.model(prepare(inputs))
			self.model.fixed_windows = False
			return out

	monkeypatch.setattr(train, "converts_on_device", lambda device: True)
	monkeypatch.setattr(train, "wire_for", lambda decisions, device: torch.from_numpy(np.asarray(decode_wire(decisions))))
	monkeypatch.setattr(train.Graphs, "usable", staticmethod(lambda model, device: True))
	monkeypatch.setattr(train, "Graphs", type("G", (), {"usable": staticmethod(lambda model, device: True), "__new__": lambda cls, model: StandIn(model)}))
	eager = train.pool_states(critic, pool, torch.device("cpu"), dataclasses.replace(cfg, critic_graphs=False), players=True, chunk=4)
	graphed = train.pool_states(critic, pool, torch.device("cpu"), dataclasses.replace(cfg, critic_graphs=True, window_budget=4.0), players=True, chunk=4)
	counts = critic.__dict__.pop("_read_counts")
	m = len(pool["decisions"])
	assert counts["budget"] + counts["every_slot"] == m // 4 and counts["eager"] == (1 if m % 4 else 0)
	for a, b in zip(eager[1:3], graphed[1:3]):
		assert torch.allclose(a, b, atol=1e-5)
	assert torch.equal(eager[5], graphed[5])
	assert critic.body.fixed_windows is False and critic.body.window_budget is None


def test_the_critic_reads_a_narrowed_pool_as_the_wide_one(monkeypatch):
	"""config.nk2_narrow: pool_states on a pool whose records are narrow (its chunks copied and converted narrow: wire_for,
	inputs_on_device by the width) gives the wide pool's states and Phi exactly."""
	from campaign_model import train
	from campaign_model.critic_store import assemble, game_groups
	from campaign_model.records import narrow_record
	from campaign_model.tests.test_critic_store import CHANGE, small_game
	from campaign_model.tests.test_model import encoded

	x = rich_inputs(8, seed=5)
	for name in x:
		if np.asarray(x[name]).dtype.kind in "iu":
			x[name] = np.clip(np.asarray(x[name]), -1, 3)
	game = small_game(days=6, inputs=[encoded(x, b) for b in range(8)])
	cfg = CampaignConfig(**SMALL, critic_net=True, critic_wire_decode=True)
	torch.manual_seed(2)
	critic = Critic(**critic_kwargs(cfg, model_kwargs(cfg))).eval()
	pool = assemble(game_groups(game, "g", dataclasses.replace(CHANGE, critic_days=DAYS), rng=np.random.default_rng(1)), rng=np.random.default_rng(0))
	narrow = dict(pool, decisions=[dataclasses.replace(d, inputs=narrow_record(d.inputs)[0]) for d in pool["decisions"]])
	assert all(d.inputs[:2] == b"N1" for d in narrow["decisions"])
	monkeypatch.setattr(train, "converts_on_device", lambda device: True)
	wide = train.pool_states(critic, pool, torch.device("cpu"), cfg)
	thin = train.pool_states(critic, narrow, torch.device("cpu"), cfg)
	assert torch.equal(wide[1], thin[1]) and torch.equal(wide[2], thin[2])


def test_the_card_cache_reads_and_trains_as_the_decoded_rows(monkeypatch):
	"""config.critic_card_cache (with nk2_narrow): a pool read from its rows on the card (pool["card_wire"]) gives the
	decoded read's states; an update whose steps take the trained rows kept on the card from the states pass moves the
	critic as one that decodes them again, from the same pool and seeds."""
	from campaign_model import train
	from campaign_model.belly import belly_weights
	from campaign_model.critic_store import assemble, game_groups
	from campaign_model.records import decode_wire_narrow, narrow_record
	from campaign_model.tests.test_critic_store import CHANGE, small_game
	from campaign_model.tests.test_model import encoded

	x = rich_inputs(8, seed=5)
	for name in x:
		if np.asarray(x[name]).dtype.kind in "iu":
			x[name] = np.clip(np.asarray(x[name]), -1, 3)
	cfg = CampaignConfig(**SMALL, critic_net=True, critic_batch=4, critic_days=DAYS, critic_wire_decode=True, nk2_narrow=True)
	torch.manual_seed(2)
	critic = Critic(**critic_kwargs(cfg, model_kwargs(cfg)))
	groups = [g for i in range(3) for g in game_groups(small_game(days=8, inputs=[encoded(x, b) for b in range(8)]), f"g{i}", dataclasses.replace(CHANGE, critic_days=DAYS), rng=np.random.default_rng(i))]
	pool = assemble(groups, rng=np.random.default_rng(0))
	pool["decisions"] = [dataclasses.replace(d, inputs=narrow_record(d.inputs)[0]) for d in pool["decisions"]]
	monkeypatch.setattr(train, "converts_on_device", lambda device: True)
	critic.eval()
	plain = train.pool_states(critic, pool, torch.device("cpu"), cfg)
	carded = dict(pool, card_wire=torch.from_numpy(decode_wire_narrow(pool["decisions"])))
	cached = train.pool_states(critic, carded, torch.device("cpu"), cfg)
	assert torch.equal(plain[1], cached[1]) and torch.equal(plain[2], cached[2])
	results = []
	for cache in (False, True):
		cm = copy.deepcopy(critic)
		crit = {"module": cm, "optimizer": critic_optimizer(cm, cfg), "pool": pool, "pool_heldout": None, "pool_heldout_daily": None, "oom": {"retries": 0}, "belly": belly_weights(3.0, DAYS, 0.10), "belly_value": 3.0}
		torch.manual_seed(11)
		np.random.seed(11)
		metrics = train.train_critic(cm, crit, dataclasses.replace(cfg, critic_card_cache=cache), torch.zeros(0, dtype=torch.long), *([None] * 12), lambda chunks: iter(()), None, torch.device("cpu"), head_scale={"var": None, "ramp": 1.0})
		results.append((cm, metrics))
	(off, m_off), (on, m_on) = results
	assert m_on.get("critic_card_take") == 1.0 and "critic_card_take" not in m_off
	for (name, a), (_, b) in zip(off.state_dict().items(), on.state_dict().items()):
		assert torch.allclose(a, b, atol=1e-6), name


def test_pacing_sleeps_only_with_slack_and_spreads_it_evenly(monkeypatch):
	"""config.critic_pace (S4; e5's even spreading, 2026-11-20): no pacer without a reading or with no slack; with slack,
	after each unit it sleeps the slack left over the units left, recomputed each time: (0.9 x the games' period - the
	work) / points while the work runs as the last update's did, less when the work runs slower, never more than
	PACE_MOST_S; the pacer counts what it slept."""
	from types import SimpleNamespace

	from campaign_model import learner as L

	clock, slept = [1000.0], []
	monkeypatch.setattr(L.time, "time", lambda: clock[0])
	monkeypatch.setattr(L.time, "sleep", lambda s: (slept.append(s), clock.__setitem__(0, clock[0] + s)))
	me = SimpleNamespace(config=CampaignConfig(critic_pace=True))
	assert L.CampaignLearner.pacer(me) is None
	me.pace_last = ((60.0, 90.0), 100.0, 100)  # (60 games a minute, 90 an update: 90 s a cycle; 100 s of work: no slack)
	assert L.CampaignLearner.pacer(me) is None
	me.pace_last = ((60.0, 90.0), 41.0, 100)  # (0.9 x 90 - 41 = 40 s over 100 units: 0.4 s each while each unit takes 0.41 s)
	pace = L.CampaignLearner.pacer(me)
	for _ in range(3):
		clock[0] += 0.41  # (a unit's work, as estimated)
		pace()
	assert slept == [pytest.approx(0.4)] * 3 and pace.points == 3 and pace.slept == pytest.approx(1.2)
	slept.clear()
	pace = L.CampaignLearner.pacer(me)
	start = clock[0]
	for _ in range(70):
		clock[0] += 1.2  # (the work slower than estimated: 84 s in all, more than the target's 81 s)
		pace()
	assert clock[0] - start <= 84.0 + 81.0 - 41.0 and pace.points == 70  # (the sleeps stop once the cycle's time is used: never more than the slack planned)
	assert slept[-1] == 0.0 or len(slept) < 70
	slept.clear()
	me.pace_last = ((60.0, 90.0), 41.0, 100)  # (units of unequal work: 80 fast ones then 20 slow, 41 s in all as estimated)
	pace = L.CampaignLearner.pacer(me)
	start = clock[0]
	for k in range(100):
		clock[0] += 0.1 if k < 80 else 1.65  # (80 x 0.1 + 20 x 1.65 = 41 s)
		pace()
	assert clock[0] - start == pytest.approx(81.0, abs=0.6) and max(slept) <= L.PACE_MOST_S  # (the update ends at the target: 0.9 x 90 s)
	slept.clear()
	me.pace_last = ((60.0, 90.0), 1.0, 10)  # (80 s of slack over 10 units: 8 s each, held to the ceiling)
	pace = L.CampaignLearner.pacer(me)
	pace()
	assert slept == [L.PACE_MOST_S]
	me.config = CampaignConfig(critic_pace=True, nk2_floor_games=125)
	me.pace_last = ((60.0, 90.0), 41.0, 100)
	me.nk2_last_reading = {"nk2_buffer_before": 215.0, "nk2_buffer_after": 126.0}  # (the take left the buffer at its floor: the trainer waits)
	assert L.CampaignLearner.pacer(me) is not None
	me.nk2_last_reading = {"nk2_buffer_before": 288.0, "nk2_buffer_after": 201.0}  # (games waiting: the trainer the wall, no pacing)
	assert L.CampaignLearner.pacer(me) is None
	me.config = CampaignConfig()
	assert L.CampaignLearner.pacer(me) is None


def test_a_resumed_critic_takes_the_lines_rates_not_the_saved_ones():
	"""(e5 for the user, 2026-11-21: "train the critic (stage 1) with 4e-6") torch's load_state_dict brings each group's
	saved rate back; load_critic sets them from the line: the body at critic_lr, both heads at critic_head_lr (0: the
	value group's learning_rate x value_lr_factor, as before), fused or not; the moments as saved."""
	from campaign_model.critic import critic_rates, load_critic, rates_line

	cfg = CampaignConfig(**SMALL, critic_net=True, critic_lr=2e-5, learning_rate=1e-5, value_lr_factor=2.0)
	torch.manual_seed(5)
	base = Critic(**critic_kwargs(cfg, model_kwargs(cfg)))
	opt = critic_optimizer(base, cfg)
	assert [g["lr"] for g in opt.param_groups] == [2e-5, 2e-5, 2e-5]
	for p in base.parameters():
		p.grad = torch.randn_like(p) * 1e-3
	opt.step()
	saved_c, saved_o = copy.deepcopy(base.state_dict()), copy.deepcopy(opt.state_dict())
	for fused in (False, True):
		slow = dataclasses.replace(cfg, critic_lr=4e-6, critic_head_lr=4e-6, critic_fused_adam=fused)
		c2, o2, _ = load_critic(Critic(**critic_kwargs(cfg, model_kwargs(cfg))), slow, copy.deepcopy(saved_c), copy.deepcopy(saved_o))
		assert {g["name"]: g["lr"] for g in o2.param_groups} == {"critic_body": 4e-6, "critic_head": 4e-6, "critic_free": 4e-6}
		assert rates_line(o2) == "critic_body 4e-06, critic_head 4e-06, critic_free 4e-06"
		first = next(iter(o2.state.values()))
		assert torch.equal(first["exp_avg_sq"], next(iter(opt.state.values()))["exp_avg_sq"])  # (Adam's moments as saved)
	assert critic_rates(cfg) == {"critic_body": 2e-5, "critic_head": 2e-5, "critic_free": 2e-5}  # (critic_head_lr 0: as before)
	_, same, _ = load_critic(Critic(**critic_kwargs(cfg, model_kwargs(cfg))), cfg, copy.deepcopy(saved_c), copy.deepcopy(saved_o))
	assert [g["lr"] for g in same.param_groups] == [2e-5, 2e-5, 2e-5]
