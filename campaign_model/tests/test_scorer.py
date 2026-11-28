"""The move scorer, step 1.2 (scorer.py; the user via e5, 2026-11-22): pairs from a slimmed game; the critic frozen
(its hash, no gradient on any frozen tensor); its targets invariant to the previous action's inputs; the scales saved
and restored; an update finite, and the held-out reading falling over updates on a small fixed batch (the loss reaches
the modules)."""
import copy
import random

import numpy as np
import pytest
import torch

DAYS = 28


def _setup(n=24):
	from campaign_model import heads_only
	from campaign_model.config import CampaignConfig
	from campaign_model.critic import Critic, critic_kwargs
	from campaign_model.learner import policy_from_critic
	from campaign_model.model import build_model
	from campaign_model.model_v2 import PRIVILEGED_RIVALS
	from campaign_model.tests.test_critic import SMALL
	from campaign_model.tests.test_model_v2 import rich_inputs
	from campaign_model.tests.test_train import decisions_for
	from campaign_model.train import model_kwargs

	cfg = CampaignConfig(**SMALL, critic_net=True, critic_days=DAYS, critic_batch=8, critic_take_chunk=8, scorer_micro=4, stage="scorer", scorer_lr=3e-3)
	torch.manual_seed(4)
	policy = build_model(model_kwargs(cfg))
	critic = Critic(**critic_kwargs(cfg, model_kwargs(cfg))).eval()
	for p in critic.parameters():  # (a critic that is not all zeros: its outputs move with its inputs)
		with torch.no_grad():
			p.add_(torch.randn_like(p) * 0.02)
	policy_from_critic(policy, critic)
	for p in critic.parameters():
		p.requires_grad_(False)
	heads_only.freeze(policy)
	x = rich_inputs(n, seed=4)
	decisions = decisions_for(policy.eval(), x)  # (Decision.today = its row in x)
	for d in decisions:
		d.kind = 0  # (every row a TURN decision: the pairs (2j, 2j + 1))
	rng = np.random.default_rng(4)
	groups = []
	for j in range(0, n - 1, 2):
		rows = [decisions[j], decisions[j + 1]]
		groups.append({"game": "g", "day": 1, "rows": rows, "trained": 2, "pair": True,
			"targets": np.full((2, 3), np.nan, np.float32), "growth": np.full((2, 3), np.nan, np.float32), "end": np.full(2, np.nan, np.float32),
			"share_logit": np.zeros(2, np.float32), "present": np.zeros((2, PRIVILEGED_RIVALS), np.float32), "rivals": np.full((2, PRIVILEGED_RIVALS), -1, np.int64),
			"targets_daily": rng.uniform(0.3, 0.7, (2, DAYS + 1)).astype(np.float32), "growth_daily": (np.log(1000.0) + rng.normal(0, 0.3, (2, DAYS + 1))).astype(np.float32)})
	model_decode = lambda ds: {k: torch.from_numpy(v[[d.today for d in ds]]) for k, v in x.items()}  # noqa: E731
	return cfg, policy, critic, x, decisions, groups, model_decode


def _pool(groups, x, change=None):
	from campaign_model.critic_store import assemble

	pool = assemble(groups, rng=np.random.default_rng(0))
	xs = {k: v.copy() for k, v in x.items()}
	if change:
		change(xs)
	pool["decode"] = lambda rows: {k: v[[pool["decisions"][i].today for i in rows]] for k, v in xs.items()}
	return pool


def test_same_day_next_pairs_only_the_next_turn_decision_of_that_day():
	from campaign_model.records import Decision
	from campaign_model.scorer import same_day_next

	mk = lambda color, day, today, kind=0: Decision(color, day, kind, today, 1, 1, 0, -1, 0.0, (0.5,) * 3, 0, b"")  # noqa: E731
	ds = [mk("RED", 1, 0), mk("BLUE", 1, 0), mk("RED", 1, 1), mk("RED", 1, 2, kind=2), mk("RED", 1, 3), mk("RED", 2, 0)]
	nxt = same_day_next(ds)
	assert nxt.tolist() == [2, -1, -1, -1, -1, -1]  # (RED's 1 -> 3 skips a today: no pair; the day's last has none; a question none)


def test_slim_with_pairs_keeps_each_drawn_turn_decisions_next():
	from campaign_model.nk2_stream import slim
	from campaign_model.records import Decision, Game

	ds = [Decision("RED", day, 0, k, 1, 1, 0, -1, 0.0, (0.5,) * 3, 0, b"") for day in (1, 2) for k in range(6)]
	plain = slim(Game(decisions=list(ds)), random.Random(3))
	paired = slim(Game(decisions=list(ds)), random.Random(3), pairs=True)
	kept = {id(d) for d in paired.decisions}
	assert {id(d) for d in plain.decisions} <= kept
	for d in plain.decisions:  # (each drawn one's next TURN decision kept: that day's next, else the next day's first)
		i = ds.index(d)
		if i + 1 < len(ds):
			assert id(ds[i + 1]) in kept


def test_the_targets_ignore_the_previous_actions_inputs():
	from campaign_model.scorer import critic_targets

	cfg, policy, critic, x, decisions, groups, _ = _setup()
	a, va, _ = critic_targets(critic, _pool(groups, x), torch.device("cpu"), cfg)

	def other(xs):
		xs["g_last_type"] = (xs["g_last_type"] + 3) % 10
		xs["g_last_changed"] = 1 - np.abs(xs["g_last_changed"])

	b, vb, _ = critic_targets(critic, _pool(groups, x, other), torch.device("cpu"), cfg)
	assert va.all() and np.array_equal(va, vb) and np.allclose(a, b, atol=0, rtol=0)
	assert np.abs(a).sum() > 0  # (the critic moves between the pair's states: the targets are not all 0)


def test_an_update_leaves_the_critic_and_the_frozen_set_alone_and_the_heldout_falls():
	from campaign_model import heads_only
	from campaign_model.scorer import Scales, StateTap, critic_hash, heldout_set, scorer_for, train_scorer, trained_set

	cfg, policy, critic, x, decisions, groups, model_decode = _setup()
	dev = torch.device("cpu")
	hash0 = critic_hash(critic)
	frozen = heads_only.frozen_names(policy)
	fhash0 = heads_only.tensors_hash(policy.state_dict(), frozen)
	scorer = scorer_for(policy)
	tap = StateTap(policy)
	scales = Scales()
	pool = _pool(groups, x)
	reach = trained_set(policy, scorer, tap, [pool["decisions"][i] for i in np.asarray(pool["train"])[0::2]][:4], dev, decode=model_decode)
	assert reach and not (set(reach) & set(frozen))  # (the loss reaches policy tensors, none of the frozen set)
	params = list(scorer.parameters()) + [p for _, p in policy.named_parameters() if p.requires_grad]
	opt = torch.optim.Adam(params, lr=cfg.scorer_lr)
	held = heldout_set(critic, groups, scales, cfg, dev, decode=_pool(groups, x)["decode"])
	readings = []
	for _ in range(20):
		m = train_scorer(policy, scorer, tap, opt, _pool(groups, x), held, scales, critic, cfg, dev, decode=model_decode)
		assert np.isfinite(m["scorer_loss"]) and np.isfinite(m["scorer_heldout"]["unexplained"]) and np.isfinite(m["scorer_fresh"]["unexplained"])
		readings.append(m["scorer_heldout"]["unexplained"])
		for name, p in policy.named_parameters():
			if name in frozen:
				assert p.grad is None, name  # (no gradient ever reaches a frozen tensor)
		assert all(p.grad is None for p in critic.parameters())
	assert critic_hash(critic) == hash0 and heads_only.tensors_hash(policy.state_dict(), frozen) == fhash0
	assert readings[-1] < 0.75 * readings[0], readings  # (it learns this batch over 20 updates: the loss reaches the modules)
	tap.close()


def test_the_scales_are_saved_and_restored_and_weigh_each_pair_kind_by_its_own_variance():
	from campaign_model.scorer import OUTPUTS, Scales

	rng = np.random.default_rng(0)
	kind = np.array([0] * 200 + [1] * 200)
	t = np.concatenate([rng.normal(0, 0.5, (200, OUTPUTS)), rng.normal(0, 4.0, (200, OUTPUTS))])  # (the night's pairs 8x wider)
	ok = np.ones_like(t, dtype=bool)
	s = Scales()
	s.observe(t, ok, kind)
	y, w = s.scaled(t, ok, kind)
	s.note_mean(y, ok, kind)
	# each kind pulls equally a row: the weighted variance of the scaled targets is the same in both kinds
	v0, v1 = (w[kind == 0] * y[kind == 0] ** 2).mean(), (w[kind == 1] * y[kind == 1] ** 2).mean()
	assert v0 == pytest.approx(v1, rel=0.05) and v0 == pytest.approx(1.0, rel=0.1)
	r = Scales(copy.deepcopy(s.state()))
	assert np.allclose(r.scale(), s.scale()) and np.allclose(r.kind_scale(), s.kind_scale()) and np.allclose(r.mean(), s.mean())
	s.n[:] = 10**9
	s.observe(t, ok, kind)
	assert s.frozen is not None and s.frozen_kind is not None
	r = Scales(s.state())
	assert np.allclose(r.scale(), np.asarray(s.frozen)) and np.allclose(r.kind_scale(), np.asarray(s.frozen_kind))


def test_game_pairs_keep_the_recorded_true_next_same_day_or_the_next_days_first():
	from campaign_model.records import Decision, Game
	from campaign_model.scorer import game_pairs

	mk = lambda day, today, kind=0, color="RED": Decision(color, day, kind, today, 1, 1, 0, -1, 0.0, (0.5,) * 3, 0, b"")  # noqa: E731
	ds = [mk(1, 0), mk(1, 1), mk(1, 4), mk(2, 0), mk(2, 3), mk(3, 1)]
	game = Game(decisions=ds)
	game.pair_next = [(0, 1), (2, 3), (4, 5), (1, 2)]  # (same day; the day's last to the next day's first; a next day not its first; a gap)
	assert game_pairs(game) == [(0, 1), (2, 3)]
	del game.pair_next
	assert game_pairs(game) == [(0, 1)]  # (an older worker's game: the same-day pairs alone)


def test_a_next_day_pair_moves_the_share_anchor_by_the_real_day_and_reads_the_same_calendar_day():
	from campaign_model.labels import GROWTH_CAP, PHI_FLOOR, SHARE_CHANGE_CAP
	from campaign_model.scorer import DAYS, critic_targets, neutral_adjust, pool_today
	from campaign_model.train import critic_outputs, pool_states

	cfg, policy, critic, x, decisions, groups, _ = _setup()
	groups[0]["rows"][1].day = 2  # (the first pair's s' on the next day)
	groups[0]["rows"][1].today = 0
	pool = _pool(groups[:3], x)
	target, valid, nd = critic_targets(critic, pool, torch.device("cpu"), cfg)
	assert nd.tolist() == [True, False, False]
	p2 = dict(pool)
	p2["adjust"] = neutral_adjust(pool_today(pool))
	with torch.no_grad():
		t, hidden, phi, _, m, _ = pool_states(critic, p2, torch.device("cpu"), cfg, players=True, chunk=8)
		out = critic_outputs(critic, hidden, phi, t["rivals"], t["mask"], t["share_logit"].float())
	f = (torch.sigmoid(out["value_daily_logit"].double()) * 2 * SHARE_CHANGE_CAP - SHARE_CHANGE_CAP).numpy()
	g = (torch.sigmoid(out["growth_daily_logit"].double()) * 2 * GROWTH_CAP - GROWTH_CAP).numpy()
	lp = np.log(np.maximum(phi.double().numpy(), PHI_FLOOR))
	tr = np.asarray(pool["train"])
	s, s2 = tr[0], tr[1]
	real0 = float(pool["targets_daily"][s, 0]) * 2 * SHARE_CHANGE_CAP - SHARE_CHANGE_CAP
	z0 = float(pool["growth_daily"][s, 0])
	assert target[0, 0] == pytest.approx(real0 - f[s, 0])
	assert target[0, 3] == pytest.approx(real0 + f[s2, 2] - f[s, 3])
	assert target[0, DAYS] == pytest.approx(min(max(z0 - lp[s], -GROWTH_CAP), GROWTH_CAP) - g[s, 0])
	assert target[0, DAYS + 4] == pytest.approx(lp[s2] - lp[s] + g[s2, 3] - g[s, 4])
	a, b = tr[2], tr[3]  # (a same-day pair: each day k against itself)
	assert target[1, 2] == pytest.approx(f[b, 2] - f[a, 2]) and target[1, DAYS + 2] == pytest.approx(lp[b] - lp[a] + g[b, 2] - g[a, 2])


def test_partner_pairs_take_the_clients_kept_records_and_their_flagged_nexts():
	from campaign_model.nk2_stream import partner_pairs, slim
	from campaign_model.records import PARTNER, Decision, Game

	mk = lambda day, today, flags=0, kind=0, color="RED": Decision(color, day, kind, today, 1, 1, 0, -1, 0.0, (0.5,) * 3, flags, b"")  # noqa: E731
	ds = [mk(1, 3), mk(1, 4, PARTNER), mk(1, 9), mk(1, 10, PARTNER), mk(1, 1, 0, 2, "BLUE"),  # (two kept a day, each with its next)
		mk(1, 17), mk(2, 0, PARTNER),  # (the day's last kept: its partner the next day's first)
		mk(2, 5), mk(2, 8, PARTNER),  # (an orphan partner: its own kept record was replaced; 5 -> 8 no pair)
		mk(3, 2), mk(5, 0, PARTNER)]  # (a day skipped: no pair)
	assert partner_pairs(ds) == [(0, 1), (2, 3), (5, 6)]
	game = slim(Game(decisions=list(ds)), random.Random(1), pairs=True)
	assert len(game.decisions) == len(ds) and game.pair_next == [(0, 1), (2, 3), (5, 6)]  # (nothing drawn again here)
	plain = slim(Game(decisions=[mk(1, k) for k in range(10)]), random.Random(1), pairs=True)
	assert len(plain.decisions) < 10  # (an older client's game, no partner flags: drawn here as before)


def test_the_served_scorer_plays_its_top_allowed_legal_option_and_the_policy_elsewhere():
	from campaign_model import constants as c
	from campaign_model.scorer import OUTPUTS, ScorerServed, Scales, served_state

	cfg, policy, critic, x, decisions, groups, model_decode = _setup()
	served = ScorerServed(copy.deepcopy(policy)).eval()
	with torch.no_grad():
		for p in served.scorer.parameters():
			p.normal_(0, 0.5)
	scales = Scales()
	allowed = np.zeros(len(c.ActionType), dtype=bool)
	allowed[[int(c.ActionType.END), int(c.ActionType.MOVE), int(c.ActionType.BUILD)]] = True
	state = served_state(served.policy, served.scorer, scales, allowed)
	fresh = ScorerServed(copy.deepcopy(policy))
	assert sorted(fresh.state_dict()) == sorted(state)  # (the server's build takes exactly the learner's state)
	fresh.load_state_dict(state)
	fresh.eval()
	xs = {k: torch.from_numpy(v) for k, v in x.items()}
	with torch.no_grad():
		plain = policy.eval()(xs)
		out = fresh(xs)
	turn = xs["g_kind"] == c.DecisionKind.TURN
	for b in range(len(decisions)):
		if not bool(turn[b]):
			continue
		tl = out["type_logp"][b]
		legal = torch.isfinite(plain["type_logp"][b]) & torch.as_tensor(allowed)
		if legal.any():
			chosen = int(torch.argmax(tl))
			assert torch.isfinite(tl).sum() == 1 and bool(legal[chosen]) and float(tl[chosen]) == 0.0  # (one-hot on an allowed legal type)
			if chosen == int(c.ActionType.MOVE):
				mv = out["move_logp"][b].reshape(-1)
				assert torch.isfinite(mv).sum() == 1 and bool(torch.isfinite(plain["move_logp"][b].reshape(-1))[int(torch.argmax(mv))])
		else:
			assert torch.equal(tl, plain["type_logp"][b])  # (no allowed legal option: the policy's own)
	assert torch.equal(out["option_logp"], plain["option_logp"])  # (a question: the policy's own)


def test_arm_pairs_take_each_flagged_turn_decision_and_its_next():
	from campaign_model.records import ARM_N, ARM_R, ARM_S, Decision, Game
	from campaign_model.scorer import arm_pairs

	mk = lambda day, today, flags=0, kind=0, color="RED": Decision(color, day, kind, today, 1, 1, 0, -1, 0.0, (0.5,) * 3, flags, b"")  # noqa: E731
	ds = [mk(1, 0), mk(1, 1, ARM_S), mk(1, 2, kind=2), mk(1, 2), mk(1, 0, ARM_R, color="BLUE"), mk(2, 0, color="BLUE"), mk(3, 5, ARM_N), mk(6, 0)]
	assert arm_pairs(Game(decisions=ds)) == [(1, 3, "S"), (4, 5, "R")]  # (a question skipped; the null arm's next three days on: none)


def test_the_averaged_weights_follow_at_their_decay_and_are_put_back_after_a_read():
	from campaign_model.scorer import Ema

	w = torch.nn.Parameter(torch.zeros(3))
	e = Ema({"w": w}, decay=0.9)
	with torch.no_grad():
		w.fill_(1.0)
	e.update()
	assert torch.allclose(e.shadow["w"], torch.full((3,), 0.1))  # (0.9 x 0 + 0.1 x 1)
	with e.applied():
		assert torch.allclose(w, torch.full((3,), 0.1))  # (the average in place for a read)
	assert torch.allclose(w, torch.ones(3))  # (the live weights back)
	r = Ema({"w": w}, decay=0.9, state=e.state())
	assert torch.allclose(r.shadow["w"], e.shadow["w"])  # (restored from the checkpoint's)


def test_own_rows_weighted_to_their_loss_share():
	"""(e5 for the user, 2026-11-22 22:1x) the pool's last pairs as own steps: their per-row weight set from the pre-step
	losses so they carry min(0.25, 5 x their row share) of the loss, capped at 5; the realized share measured, near the
	target on the first pass."""
	from campaign_model.scorer import Scales, StateTap, scorer_for, train_scorer

	cfg, policy, critic, x, decisions, groups, model_decode = _setup()
	dev = torch.device("cpu")
	torch.manual_seed(0)
	scorer = scorer_for(policy)
	for p in scorer.parameters():
		p.data.normal_(0, 0.02)  # (predictions off 0: every row's loss above 0)
	tap = StateTap(policy)
	opt = torch.optim.SGD([p for p in scorer.parameters()], lr=0.0)  # (no step moves: the realized share is the pre-step one)
	pool = _pool(groups, x)
	n = len(np.asarray(pool["train"])[0::2])
	own = max(1, n // 10)
	m = train_scorer(policy, scorer, tap, opt, pool, None, Scales(), critic, cfg, dev, decode=model_decode, own_kinds=["D"] * own)
	L = min(0.25, 5 * own / n)
	assert abs(m["scorer_own_target_share"] - L) < 1e-9 and 0 < m["scorer_own_weight"] <= 5.0
	if m["scorer_own_weight"] < 5.0:
		assert abs(m["scorer_own_loss_share"] - L) < 0.02, m
	m0 = train_scorer(policy, scorer, tap, opt, _pool(groups, x), None, Scales(), critic, cfg, dev, decode=model_decode)
	assert "scorer_own_loss_share" not in m0 and m0["scorer_own_weight"] == 1.0
	tap.close()


def test_merit_rule_unchanged_state_reads_zero_overnight_untrained_and_end_served_at_zero():
	"""(TARGETS_VERSION 4, rule "merit", e5 for the user 2026-11-22 23:2x) the day count held at s's on both rows and the
	previous action hidden: a pair whose s' is s exactly reads 0 on every output; train_scorer trains no overnight pair
	(the scales never see one; read for the record); the served END score exactly 0 and END scored even when not allowed,
	every other type's score as before."""
	import dataclasses

	from campaign_model import constants as c
	from campaign_model.scorer import Scales, StateTap, critic_targets, s_rows_inputs, scorer_for, served_parts, train_scorer

	cfg, policy, critic, x, decisions, groups, model_decode = _setup()
	cfg = dataclasses.replace(cfg, scorer_target_rule="merit")
	dev = torch.device("cpu")
	same = copy.deepcopy(groups[0])
	same["rows"] = [same["rows"][0], copy.copy(same["rows"][0])]
	gs = [same] + copy.deepcopy(groups[1:])
	for g in gs[1:4]:  # (three overnight pairs: s' the next day's)
		g["rows"][1] = copy.copy(g["rows"][1])
		g["rows"][1].day = g["rows"][0].day + 1
	pool = _pool(gs, x)
	target, valid, nd = critic_targets(critic, pool, dev, cfg)
	first = np.asarray(pool["train"])[0::2]
	k = [j for j, i in enumerate(first) if pool["decisions"][i] is same["rows"][0]][0]
	assert np.allclose(target[k], 0.0, atol=1e-12), target[k]
	assert nd.sum() == 3
	scorer = scorer_for(policy)
	tap = StateTap(policy)
	scales = Scales()
	opt = torch.optim.SGD([p for p in scorer.parameters()], lr=0.0)
	m = train_scorer(policy, scorer, tap, opt, _pool(gs, x), None, scales, critic, cfg, dev, decode=model_decode)
	assert float(np.asarray(scales.kn)[1].sum()) == 0.0 and float(np.asarray(scales.kn)[0].sum()) > 0  # (no overnight pair trained or scaled)
	assert m["scorer_merit_overnight"][1] == 3 and "nk2" in m["scorer_merit_by_type"]
	with torch.no_grad():
		for p in scorer.parameters():
			p.normal_(0, 0.5)
	allowed = torch.zeros(len(c.ActionType), dtype=torch.bool)
	allowed[[int(c.ActionType.MOVE), int(c.ActionType.BUILD)]] = True
	xs = {k_: torch.from_numpy(v) for k_, v in x.items()}
	scale = torch.ones(15)
	with torch.no_grad():
		_, ts0, legal0, _ = served_parts(policy.eval(), scorer, tap, xs, scale, allowed)
		_, ts1, legal1, _ = served_parts(policy.eval(), scorer, tap, xs, scale, allowed, end_zero=True)
	end = int(c.ActionType.END)
	assert float(ts0[:, end].abs().max()) > 0 and torch.equal(ts1[:, end], torch.zeros_like(ts1[:, end]))
	others = [t for t in range(len(c.ActionType)) if t != end]
	assert torch.equal(ts0[:, others], ts1[:, others]) and torch.equal(legal0[:, others], legal1[:, others])
	assert torch.equal(legal1[:, end], torch.isfinite(policy.eval()(xs)["type_logp"][:, end])) and not bool(legal0[:, end].any())
	tap.close()


def test_move_entries_tilt_keeps_the_prior_type_bit_for_bit_and_changes_only_move():
	"""(restart 6, e5 for the user 2026-11-23) scorer_tilt "move_entries": the served type log-probabilities equal the
	prior's bit for bit at any gain; between arm W (gain 500) and arm P (a vanishing gain) only MOVE's entry table differs."""
	from campaign_model import constants as c
	from campaign_model.scorer import ScorerServed, Scales, served_state

	cfg, policy, critic, x, decisions, groups, model_decode = _setup()
	src = ScorerServed(copy.deepcopy(policy)).eval()
	with torch.no_grad():
		for p in src.scorer.parameters():
			p.normal_(0, 0.5)
	allowed = np.ones(len(c.ActionType), dtype=bool)
	xs = {k: torch.from_numpy(v) for k, v in x.items()}
	outs = {}
	for arm, gain in (("W", 500.0), ("P", 1e-6)):
		m = ScorerServed(copy.deepcopy(policy))
		m.load_state_dict(served_state(src.policy, src.scorer, Scales(), allowed, gain, end_zero=True, tilt="move_entries"))
		with torch.no_grad():
			outs[arm] = m.eval()(xs)
	with torch.no_grad():
		plain = policy.eval()(xs)
	for arm in "WP":
		assert torch.equal(outs[arm]["type_logp"], plain["type_logp"])
	differ = [k for k in outs["W"] if torch.is_tensor(outs["W"][k]) and not torch.equal(outs["W"][k], outs["P"][k])]
	assert differ == ["move_logp"], differ
	assert torch.allclose(torch.nan_to_num(outs["P"]["move_logp"], neginf=-1e9), torch.nan_to_num(plain["move_logp"], neginf=-1e9), atol=1e-4)


def _recruit_inputs(x, creature, gold, available):
	"""Rows 0..: RECRUIT legal at town 0 level 0 (every amount, both targets), its creature and count, our gold."""
	x = {k: v.copy() for k, v in x.items()}
	x["recruit_mask"][:] = False
	x["recruit_mask"][:, 0, 0] = True
	x["t_available_creature"][:, 0, 0] = creature
	x["t_available"][:, 0, 0] = available
	x["g_resources"][:, 6] = gold
	return x


def test_recruit_offer_off_is_identical_and_on_changes_only_the_type():
	"""(config.recruit_offer, e5 for the user 2026-11-23) off (the attribute unset or False): the forward bit for bit as
	before; on: only the type log-probabilities move (every table the same), RECRUIT's up where a recruit buys worth; the
	worth: the creatures an entry buys x (cost + u), its fraction of the affordable rounded up, one when none is."""
	from campaign_model import constants as c
	from campaign_model import features as ft

	cfg, policy, critic, x, decisions, groups, model_decode = _setup()
	t = policy.features
	creature = int(next(i for i in range(1, c.CREATURE_VOCAB) if float(t.creature_cost[i]) > 0 and float(t.creature_resources[i].sum()) == float(t.creature_resources[i, 6])))
	price = float(t.creature_resources[creature, 6])
	xr = _recruit_inputs(x, creature, gold=price * 10 + 1, available=25)
	xs = {k: torch.from_numpy(v) for k, v in xr.items()}
	policy.eval()
	with torch.no_grad():
		base = policy(xs)
		t.recruit_offer_on = False
		off = policy(xs)
		t.recruit_offer_on = True
		on = policy(xs)
		cannot = torch.zeros(len(xr["g_day"]), c.OWN_TOWNS, c.N_LEVELS, dtype=torch.bool)
		worth = ft.recruit_worth(xs, t, cannot)
	t.recruit_offer_on = False
	for k in base:
		if torch.is_tensor(base[k]):
			assert torch.equal(base[k], off[k]), k
	moved = [k for k in base if torch.is_tensor(base[k]) and not torch.equal(base[k], on[k])]
	assert moved == ["type_logp"], moved
	turn = xs["g_kind"] == c.DecisionKind.TURN
	r = int(c.ActionType.RECRUIT)
	assert bool((on["type_logp"][turn, r] > base["type_logp"][turn, r]).all())
	unit = float(t.creature_cost[creature] + t.creature_unit[creature])
	assert torch.allclose(worth[0, 0, 0], torch.tensor([3.0, 5.0, 8.0, 10.0]) * unit)  # (10 affordable of 25: ceil(10 x 0.25, 0.5, 0.75, 1))
	cannot[:, 0, 0] = True
	assert torch.allclose(ft.recruit_worth(xs, t, cannot)[0, 0, 0], torch.full((4,), unit))


def test_arm_r_served_differs_from_p_only_in_the_type():
	"""(restart 7) arm R's served state (recruit_offer on) against arm P's: the same served path; only type_logp differs."""
	from campaign_model import constants as c
	from campaign_model.scorer import ScorerServed, Scales, served_state

	cfg, policy, critic, x, decisions, groups, model_decode = _setup()
	t = policy.features
	creature = int(next(i for i in range(1, c.CREATURE_VOCAB) if float(t.creature_cost[i]) > 0))
	xs = {k: torch.from_numpy(v) for k, v in _recruit_inputs(x, creature, 5000, 20).items()}
	allowed = np.ones(len(c.ActionType), dtype=bool)
	outs = {}
	for arm in "RP":
		m = ScorerServed(copy.deepcopy(policy))
		m.load_state_dict(served_state(policy, m.scorer, Scales(), allowed, 1e-6, end_zero=True, tilt="move_entries", recruit_offer=(arm == "R")))
		with torch.no_grad():
			outs[arm] = m.eval()(xs)
	differ = [k for k in outs["R"] if torch.is_tensor(outs["R"][k]) and not torch.equal(outs["R"][k], outs["P"][k])]
	assert differ == ["type_logp"], differ


def test_move_plain_group_off_is_identical_and_on_moves_only_move_and_type():
	"""(config.move_plain_group, e5 for the user 2026-11-23) off (unset or False): every output bit for bit; on: only the
	MOVE table and the type log-probabilities move; arm X's served state against P's the same."""
	from campaign_model import constants as c
	from campaign_model.scorer import ScorerServed, Scales, served_state

	cfg, policy, critic, x, decisions, groups, model_decode = _setup()
	xs = {k: torch.from_numpy(v) for k, v in x.items()}
	t = policy.features
	policy.eval()
	with torch.no_grad():
		base = policy(xs)
		t.move_plain_group_on = False
		off = policy(xs)
		t.move_plain_group_on = True
		on = policy(xs)
	t.move_plain_group_on = False
	for k in base:
		if torch.is_tensor(base[k]):
			assert torch.equal(base[k], off[k]), k
	moved = sorted(k for k in base if torch.is_tensor(base[k]) and not torch.equal(base[k], on[k]))
	assert set(moved) <= {"move_logp", "type_logp"} and "move_logp" in moved, moved
	allowed = np.ones(len(c.ActionType), dtype=bool)
	outs = {}
	for arm in "XP":
		m = ScorerServed(copy.deepcopy(policy))
		m.load_state_dict(served_state(policy, m.scorer, Scales(), allowed, 1e-6, end_zero=True, tilt="move_entries", recruit_offer=(arm == "X"), move_plain_group=(arm == "X")))
		with torch.no_grad():
			outs[arm] = m.eval()(xs)
	differ = sorted(k for k in outs["X"] if torch.is_tensor(outs["X"][k]) and not torch.equal(outs["X"][k], outs["P"][k]))
	assert set(differ) <= {"move_logp", "type_logp"}, differ


def test_travel_other_group_off_is_identical_and_on_moves_only_travel_and_type():
	"""(config.travel_other_group, e5 for the user 2026-11-23) off (unset or False): every output bit for bit; on: only
	the TRAVEL table and the type log-probabilities can move."""
	cfg, policy, critic, x, decisions, groups, model_decode = _setup()
	xs = {k: torch.from_numpy(v) for k, v in x.items()}
	t = policy.features
	policy.eval()
	with torch.no_grad():
		base = policy(xs)
		t.travel_other_group_on = False
		off = policy(xs)
		t.travel_other_group_on = True
		on = policy(xs)
	t.travel_other_group_on = False
	for k in base:
		if torch.is_tensor(base[k]):
			assert torch.equal(base[k], off[k]), k
	moved = sorted(k for k in base if torch.is_tensor(base[k]) and not torch.equal(base[k], on[k]))
	assert set(moved) <= {"travel_logp", "type_logp"}, moved


def test_batch1_switches_off_identical_and_on_only_their_tables():
	"""(batch 1, e5 for the user 2026-11-23) each of army_group, fight_group, recruit_same, army_return, cast_bias,
	charge_ratio: off (unset or False) every output bit for bit; on, only the outputs it may touch move."""
	cfg, policy, critic, x, decisions, groups, model_decode = _setup()
	xs = {k: torch.from_numpy(v) for k, v in x.items()}
	t = policy.features
	policy.eval()
	allowed = {"army_group": {"army_logp", "type_logp"}, "fight_group": {"move_logp", "type_logp"}, "recruit_same": {"recruit_logp", "type_logp"},
		"army_return": {"army_logp", "multi_logp", "type_logp"}, "cast_bias": {"type_logp"}, "charge_ratio": {"build_logp", "recruit_logp", "type_logp"},
		"charge_net": {"build_logp", "recruit_logp", "type_logp"},
		"charge_linear": {"build_logp", "recruit_logp", "type_logp", "resource_worth"},
		"force_loss_high": {"build_logp", "recruit_logp", "type_logp"},
		"save_blocks_recruit": {"recruit_logp", "type_logp"},
		"save_recruit_price": {"build_logp", "type_logp"},
		"army_return_gate": {"army_logp", "multi_logp", "type_logp"},
		"force_loss_15": {"build_logp", "recruit_logp", "type_logp"}}
	with torch.no_grad():
		base = policy(xs)
	for name, may in allowed.items():
		with torch.no_grad():
			setattr(t, f"{name}_on", False)
			off = policy(xs)
			setattr(t, f"{name}_on", True)
			on = policy(xs)
		setattr(t, f"{name}_on", False)
		for k in base:
			if torch.is_tensor(base[k]):
				assert torch.equal(base[k], off[k]), (name, k)
		moved = {k for k in base if torch.is_tensor(base[k]) and not torch.equal(base[k], on[k])}
		assert moved <= may, (name, moved)
