"""The S-day / M-day arms (PREPARED, e5 2026-11-22 19:4x): every TURN step of a day kind is an arm pair; S-day pairs go
to the own-step ring (every 10th S-day to the ruler), an update takes min(share x pairs, the ring's) once each; the
arms line reads S-day against M-day."""
import threading
import torch
from types import SimpleNamespace

import numpy as np

import campaign_model.learner as L
import campaign_model.scorer as S
from campaign_model import constants as c
from campaign_model.learner import CampaignLearner
from campaign_model.records import ARM_MDAY, ARM_SDAY, Decision

TURN, MOVE, ARMY, END = int(c.DecisionKind.TURN), int(c.ActionType.MOVE), int(c.ActionType.ARMY), int(c.ActionType.END)


def d(day, today, action, flags, color="RED"):
	return Decision(color, day, TURN, today, 1, action, 0, -1, 0.0, (0.5,) * 3, flags, b"")


def test_day_kind_pairs():
	"""Every step of an S-day pairs with its next (the day's last with the next day's first); an M-day's alike."""
	ds = [d(3, 0, MOVE, ARM_SDAY), d(3, 1, ARMY, ARM_SDAY), d(3, 2, END, ARM_SDAY), d(4, 0, MOVE, 0), d(4, 1, MOVE, ARM_MDAY), d(4, 2, END, ARM_MDAY), d(5, 0, MOVE, 0)]
	found = S.arm_pairs(SimpleNamespace(decisions=ds))
	assert [(i, j, a) for i, j, a in found] == [(0, 1, "D"), (1, 2, "D"), (2, 3, "D"), (4, 5, "M"), (5, 6, "M")]


def test_own_ring_held_and_take(monkeypatch):
	monkeypatch.setattr(L, "decode_fields", lambda rows, names: {"h_present": np.ones((len(rows), 1), bool), "h_owner": np.ones((len(rows), 1)), "h_army_creature": np.zeros((len(rows), 1, 7)), "h_army_count": np.arange(len(rows)).reshape(-1, 1, 1) % 3 * np.ones((1, 1, 7))})
	me = SimpleNamespace(config=SimpleNamespace(scorer_own_ring=50, scorer_own_share=0.25))
	groups = [{"rows": [d(day, i, MOVE, ARM_SDAY)], "map": "m"} for day in range(1, 41) for i in range(3)]
	CampaignLearner._own_steps_in(me, groups)
	st = me.scorer_own_stats
	assert st["days"] == 40 and st["steps"] == 120 and st["distinct"] == 120  # (3 steps a day, 3 distinct states each)
	assert len(me.scorer_own_held) == 3 * st["held_days"] and len(me.scorer_own) == 50  # (the ring capped at the newest 50)
	taken = CampaignLearner._own_take(me, 100)
	assert len(taken) == 25 and len(me.scorer_own) == 50 and me.scorer_own_drawn == 25  # (0.25 x 100 drawn, the ring kept: rows reused while supply is thin)
	assert len({id(g) for g in taken}) == 25
	assert CampaignLearner._own_take(SimpleNamespace(config=SimpleNamespace(scorer_own_share=0.0), scorer_own=list(range(9))), 100) == []


class W:
	def add_scalar(self, *a):
		pass


def test_day_kinds_line(monkeypatch):
	g = lambda day, today, a: {"rows": [d(day, today, a, ARM_SDAY), d(day, today + 1, MOVE, ARM_SDAY)], "map": "m-1"}  # noqa: E731
	groups = [g(3, 0, ARMY), g(3, 1, ARMY), g(3, 2, MOVE), g(4, 0, MOVE)]
	monkeypatch.setattr(S, "arm_values", lambda *a, **k: (np.array([0.01, -0.01, 0.02, 0.005]), np.array([ARMY, ARMY, MOVE, MOVE]), np.zeros(4, bool)))
	monkeypatch.setattr(S, "fell_back", lambda *a, **k: np.zeros(0, bool))
	monkeypatch.setattr(L, "decode_fields", lambda rows, names: {"h_present": np.ones((len(rows), 1), bool), "h_owner": np.ones((len(rows), 1)), "h_garrisoned": np.zeros((len(rows), 1), bool), "h_move": np.ones((len(rows), 1))})
	me = SimpleNamespace(lock=threading.Lock(), scorer_arm_queue=[(groups, ["D", "D", "D", "M"], "g")], scorer_arm={a: [] for a in "SRNDM"}, writer=W(), scorer_allowed=["END", "MOVE", "ARMY"],
		scorer_type_counts={MOVE: 999, ARMY: 999}, version=1, critic=None, device=None, config=None, model=None, ARM_KEEP=2000, ARM_KEEP_DAY=20000)
	line = CampaignLearner._read_arms(me)
	day = next(x for x in line.split("\n") if "day kinds" in x)
	assert "D: 1 days, TURN steps a day 3.0, the day's total +0.0200" in day and "M: 1 days, TURN steps a day 1.0, the day's total +0.0050" in day
	assert "D's step mean by type ARMY +0.0000 (2) MOVE +0.0200 (1)" in day


def test_phase21_ramp_and_guard(monkeypatch):
	"""The play share: +0.01 an update to 0.25 whatever the loop; past it only while the S-days' steps a day (5-update mean)
	are under 64; the guard (the never-seen held-out's same-day fit 5-update mean > its first-five level + 0.05) halves the
	own share once and holds the ramp; the share handed to the supply's shared value."""
	from battle_model import supply as supply_module

	import campaign_model.heads_only as H

	shared = SimpleNamespace(sday_share=SimpleNamespace(value=-1.0))
	monkeypatch.setattr(supply_module, "SHARED", shared)
	monkeypatch.setattr(S, "critic_hash", lambda critic: "h")
	monkeypatch.setattr(H, "tensors_hash", lambda state, names: "f")
	cfg = SimpleNamespace(scorer_sday_share=0.10, scorer_sday_step=0.01, scorer_sday_free=0.25, scorer_sday_loop=64.0, scorer_guard_rise=0.05)
	day_rows = lambda steps: [(0.0, ARMY, False, ("m", "RED", day, i), False, i, 1) for day in range(3) for i in range(steps)]  # noqa: E731
	me = SimpleNamespace(config=cfg, scorer_arm={"D": day_rows(256), "M": []}, writer=W(), version=1, critic=None, scorer_critic_hash="h", model=SimpleNamespace(state_dict=lambda: {}), scorer_frozen_names=[], scorer_frozen_hash="f")
	for _ in range(20):
		me.scorer_arm_new_de = 1
		CampaignLearner._phase21(me, {"sameday_unexplained": 0.70})
	assert abs(me.scorer_phase["share"] - 0.25) < 1e-9 and abs(shared.sday_share.value - 0.25) < 1e-9  # (to the free cap, held: 256 steps a day)
	me.scorer_arm["D"] = day_rows(40)
	for _ in range(6):
		me.scorer_arm_new_de = 1
		CampaignLearner._phase21(me, {"sameday_unexplained": 0.70})
	assert me.scorer_phase["share"] > 0.25  # (under 64 steps a day: past the cap)
	held = me.scorer_phase["share"]
	for _ in range(5):
		me.scorer_arm_new_de = 1
		CampaignLearner._phase21(me, {"sameday_unexplained": 0.80})  # (the fit worse by 0.10: the guard)
	assert me.scorer_phase["guard_on"] and me.scorer_phase["own_factor"] == 0.5
	assert me.scorer_phase["share"] <= held + 0.04  # (held once the guard is on)


def test_sampled_gain_set_on_own_rows(monkeypatch):
	"""(restart 2) config.scorer_entropy > 0: the gain bisected on the update's own-step rows (the NK2 pool's without any),
	from the averaged weights; 0 (the argmax) with the target 0."""
	import contextlib

	import torch

	seen = {}

	def parts(model, scorer, tap, x, scale, allowed, end_zero=False):
		seen["n"] = x
		return ("parts",)

	monkeypatch.setattr(S, "served_parts", parts)
	monkeypatch.setattr(S, "s_rows_inputs", lambda rows, device: len(rows))
	monkeypatch.setattr(S, "gain_for_entropy", lambda p, target, **k: 0.5 * target)
	monkeypatch.setattr(S, "served_entropy", lambda *a, **k: torch.tensor([2.0]))
	monkeypatch.setattr(S, "allowed_types", lambda counts: np.ones(14, bool))
	me = SimpleNamespace(config=SimpleNamespace(scorer_entropy=2.0), scorer_type_counts={}, device=torch.device("cpu"), scorer_scales=SimpleNamespace(scale=lambda: np.ones(15)),
		model=SimpleNamespace(train=lambda flag: None), scorer=None, scorer_tap=None, scorer_ema=SimpleNamespace(applied=lambda: contextlib.nullcontext()))
	own = [{"rows": [d(3, i, ARMY, ARM_SDAY)]} for i in range(5)]
	pool0 = {"decisions": [d(3, i, MOVE, 0) for i in range(8)], "train": np.arange(8)}
	CampaignLearner._set_gain(me, own, pool0)
	assert me.scorer_gain == 1.0 and me.scorer_gain_rows == "nk2"  # (no E rows: NK2's, never D's)
	pool = {"decisions": [d(3, i, MOVE, 0) for i in range(8)], "train": np.arange(8)}
	CampaignLearner._set_gain(me, [], pool)
	assert me.scorer_gain_rows == "nk2" and seen["n"] == 4  # (the pairs' s rows: every other trained row)
	me.config.scorer_entropy = 0.0
	CampaignLearner._set_gain(me, own, pool)
	assert me.scorer_gain == 0.0


def test_entry_tables_argmax_and_ties():
	"""(restart 2 (b)) at gain 0 a scored table whose entries all tie keeps the policy's own table (its heads still 0: as
	before them); one whose entries differ goes one-hot at the best; MOVE one-hot as before."""
	import torch

	T = len(c.ActionType)
	b = 2
	type_logp = torch.full((b, T), float("-inf"))
	type_logp[:, [0, ARMY]] = torch.log(torch.tensor([0.5, 0.5]))
	army_logp = torch.log(torch.tensor([[0.2, 0.3, 0.5], [0.2, 0.3, 0.5]]))
	out = {"type_logp": type_logp, "army_logp": army_logp}
	type_score = torch.zeros(b, T)
	type_score[:, ARMY] = 1.0
	legal = torch.isfinite(type_logp)
	es = torch.tensor([[0.0, 0.0, 0.0], [0.0, 2.0, 0.0]])  # (row 0: a tie; row 1: entry 1 best)
	tlp, tables = S.sampled_logits(out, type_score, legal, {ARMY: (es, torch.ones(b, 3, dtype=torch.bool), "army_logp")}, 0.0)
	assert int(tlp[0].argmax()) == ARMY and int(tlp[1].argmax()) == ARMY
	assert torch.equal(tables["army_logp"][0], army_logp[0])  # (a tie: the policy's own)
	assert torch.isfinite(tables["army_logp"][1]).sum() == 1 and int(tables["army_logp"][1].argmax()) == 1


def test_optimizers_step_both():
	import torch

	a, b2 = torch.nn.Parameter(torch.ones(1)), torch.nn.Parameter(torch.ones(1))
	opt = S.Optimizers(torch.optim.SGD([a], lr=1.0), torch.optim.SGD([b2], lr=1.0), None)
	(a + b2).sum().backward()
	opt.step()
	assert float(a) == 0.0 and float(b2) == 0.0
	opt.zero_grad()
	assert a.grad is None and b2.grad is None


def test_restart2_split_gate_and_names(monkeypatch):
	"""(restart 2) with D days capped (scorer_dcap 64): the share rises past 0.25 with D held at 0.125 of player-days
	(split 0.125 / share) while the D gate (capped < 0.2, steps < 48) fails, half and half once it holds; the served
	"scorer" the argmax (gain 0) and "scorer_sampled" the gain."""
	from battle_model import supply as supply_module

	import campaign_model.heads_only as H

	shared = SimpleNamespace(sday_share=SimpleNamespace(value=-1.0), dsplit=SimpleNamespace(value=0.5))
	monkeypatch.setattr(supply_module, "SHARED", shared)
	monkeypatch.setattr(S, "critic_hash", lambda critic: "h")
	monkeypatch.setattr(H, "tensors_hash", lambda state, names: "f")
	cfg = SimpleNamespace(scorer_sday_share=0.24, scorer_sday_step=0.01, scorer_sday_free=0.25, scorer_sday_loop=64.0, scorer_guard_rise=0.05, scorer_dcap=64, scorer_dgate_capped=0.2, scorer_dgate_steps=48.0, scorer_dshare_max=0.125, scorer_entropy=0.5)
	day_rows = lambda kind_steps: [(0.0, ARMY, False, ("m", "RED", day, i), False, i, 1) for day in range(4) for i in range(kind_steps)]  # noqa: E731
	me = SimpleNamespace(config=cfg, scorer_arm={"D": day_rows(63), "E": day_rows(10), "M": []}, writer=W(), version=1, critic=None, scorer_critic_hash="h", model=SimpleNamespace(state_dict=lambda: {}), scorer_frozen_names=[], scorer_frozen_hash="f")
	for _ in range(5):
		me.scorer_arm_new_de = 1
		CampaignLearner._phase21(me, {"sameday_unexplained": 0.7})
	assert me.scorer_phase["share"] > 0.25 and abs(shared.dsplit.value - 0.125 / me.scorer_phase["share"]) < 1e-9  # (every D day at the cap: the gate fails, D held at 0.125)
	me.scorer_arm["D"] = day_rows(30)
	for _ in range(6):
		me.scorer_arm_new_de = 1
		CampaignLearner._phase21(me, {"sameday_unexplained": 0.7})
	held = me.scorer_phase["share"]
	CampaignLearner._phase21(me, {"sameday_unexplained": 0.7})  # (no new scorer-day rows: held)
	assert me.scorer_phase["share"] == held
	assert shared.dsplit.value == 0.5  # (the gate holds: half and half)
	served = {}
	me2 = SimpleNamespace(config=cfg, scorer_type_counts={}, scorer_gain=3.0, scorer_ema=None, model=None, scorer=None, scorer_scales=None, version=7, server=SimpleNamespace(set_model=lambda name, v, state: served.__setitem__(name, float(state["gain"]))))
	monkeypatch.setattr(S, "allowed_types", lambda counts: np.ones(14, bool))
	monkeypatch.setattr(S, "served_state", lambda model, scorer, scales, allowed, gain=0.0, end_zero=False: {"gain": __import__("torch").as_tensor(float(gain))})
	CampaignLearner._serve_scorer(me2)
	assert served == {"scorer": 0.0, "scorer_sampled": 3.0}
	me2.scorer_gain = 0.0  # (before the first bisection: served all the same, at a vanishing gain)
	CampaignLearner._serve_scorer(me2)
	assert served["scorer_sampled"] == float(__import__("torch").as_tensor(1e-6, dtype=__import__("torch").float32))


def test_gain_capped_and_said(monkeypatch):
	"""(e5 2026-11-22 23:4x) scorer_gain_max: g = min(the bisection's, the cap); the bisection's value kept for the line,
	the realized entropy read at the capped gain."""
	import campaign_model.scorer as S
	from types import SimpleNamespace
	from contextlib import nullcontext

	monkeypatch.setattr(S, "served_parts", lambda *a, **k: ("parts",))
	monkeypatch.setattr(S, "s_rows_inputs", lambda rows, device: len(rows))
	monkeypatch.setattr(S, "gain_for_entropy", lambda p, target, **k: 1011.0)
	seen = []
	monkeypatch.setattr(S, "served_entropy", lambda *a, **k: (seen.append(a[-1]), torch.tensor([0.9]))[1])
	monkeypatch.setattr(S, "allowed_types", lambda counts: np.ones(14, bool))
	for cap, want in ((250.0, 250.0), (0.0, 1011.0)):
		seen.clear()
		me = SimpleNamespace(config=SimpleNamespace(scorer_entropy=0.5, scorer_gain_max=cap, scorer_target_rule="merit"), scorer_type_counts={}, device=torch.device("cpu"),
			scorer_scales=SimpleNamespace(scale=lambda: np.ones(15)), model=SimpleNamespace(train=lambda f: None), scorer=None, scorer_tap=None, scorer_ema=SimpleNamespace(applied=nullcontext))
		CampaignLearner._set_gain(me, [{"rows": [object()], "own_kind": "E"}], None)
		assert me.scorer_gain == want and seen == [want]
		assert (me.scorer_gain_capped == 1011.0) if cap else (me.scorer_gain_capped is None)


def test_hold_slots_keeps_that_many_campaign_slots_free(monkeypatch, tmp_path):
	"""(e5 2026-11-22 23:5x) hold_campaign = n: a campaign game starts only while fewer than ceiling - n play; a hold at
	or over the ceiling (the old "every slot") starts none; 0 holds nothing."""
	from battle_model import supply as supply_module

	monkeypatch.setattr(supply_module, "memory_allows", lambda shared=None, playing=None: True)
	V = lambda v: SimpleNamespace(value=v)  # noqa: E731
	for hold, playing, starts in ((4, 10, False), (4, 9, True), (1_000_000, 0, False), (0, 13, True)):
		shared = SimpleNamespace(hold_campaign=V(hold), lock=threading.Lock(), local={"campaign": V(playing)}, remote={"campaign": V(0)}, ceilings={"campaign": 14}, eval_waiting=V(0))
		me = SimpleNamespace(shared=shared, kind="campaign", run_dir=tmp_path, cpu_slot=None, _claim_cpu=lambda: None)
		got = supply_module.Games.place(me)
		assert (got == ("here", None)) == starts, (hold, playing, got)


def test_sampled_eval_waits_for_own_rows_then_every(monkeypatch):
	"""(e5 2026-11-22 23:5x) scorer_eval_sampled: no eval before scorer_eval_first_own updates with own rows since this
	start; then the sampled one, and the next only scorer_eval_every updates later."""
	ran = []
	monkeypatch.setattr(CampaignLearner, "_scorer_eval", lambda self, which: ran.append(which) or {"ok": 1})
	from battle_model import supply as supply_module

	monkeypatch.setattr(supply_module, "SHARED", SimpleNamespace(hold_campaign=SimpleNamespace(value=0)))
	cfg = SimpleNamespace(scorer_eval_every=20, scorer_eval_sampled=True, scorer_eval_first_own=5, scorer_eval_hold_arms=True, scorer_eval_hold_slots=4)
	me = SimpleNamespace(config=cfg, scorer_eval_state={"prior_ok": True, "last": 100, "scorer_ok": True}, scorer_updates=230, scorer_own_updates_here=4, evaluating=lambda: False, scorer_gain=250.0)
	CampaignLearner._maybe_scorer_eval(me)
	assert ran == [] and not hasattr(me, "evaluation")
	me.scorer_own_updates_here = 5
	CampaignLearner._maybe_scorer_eval(me)
	me.evaluation.join(5)
	assert ran == ["sampled"] and me.scorer_eval_state["sampled_last"] == 230
	me.scorer_updates = 249
	CampaignLearner._maybe_scorer_eval(me)
	assert ran == ["sampled"]
	me.scorer_updates = 250
	CampaignLearner._maybe_scorer_eval(me)
	me.evaluation.join(5)
	assert ran == ["sampled", "sampled"]


def test_e_gate_this_starts_days_only(monkeypatch):
	"""(e5 2026-11-22 23:5x) the E gate over the E days read in this start only: 5-update means of their TURN steps a day
	(< 48) and ARMY share (< 0.30); the window's older long ARMY days left out."""
	A, M = int(c.ActionType.ARMY), int(c.ActionType.MOVE)
	old = [(0.0, A, False, ("g0", 0, d)) for d in range(3) for _ in range(64)]
	new = [(0.0, A if i < 2 else M, False, ("g1", 0, d)) for d in range(4) for i in range(10)]
	me = SimpleNamespace(scorer_arm={"E": old + new}, scorer_e_here={("g1", 0, d) for d in range(4)}, config=SimpleNamespace(scorer_dcap=64))
	ph = {}
	for k in range(5):
		line = CampaignLearner._e_gate_reading(me, ph, None, None)
		assert ("HOLDS" in line) == (k == 4), line
	assert "E days since this start 4, 10.0 TURN steps a day, ARMY 0.20" in line


def test_tilt_arms_alternate_on_one_replicate_then_pair(monkeypatch, tmp_path):
	"""(restart 6) scorer_eval_tilt_arms: W first, then P, each on replicate tilt_n // 2; the next only scorer_eval_every
	later; a pair's W - P printed from the two folders' games."""
	import json

	ran = []
	monkeypatch.setattr(CampaignLearner, "_scorer_eval", lambda self, which: ran.append((which, int(self.scorer_eval_state.get("tilt_n", 0)) // 2)) or {"ok": 1})
	from battle_model import supply as supply_module

	monkeypatch.setattr(supply_module, "SHARED", SimpleNamespace(hold_campaign=SimpleNamespace(value=0)))
	cfg = SimpleNamespace(scorer_eval_every=20, scorer_eval_sampled=True, scorer_eval_tilt_arms=True, scorer_eval_first_own=5, scorer_eval_hold_arms=True, scorer_eval_hold_slots=4)
	me = SimpleNamespace(config=cfg, scorer_eval_state={}, scorer_updates=230, scorer_own_updates_here=5, evaluating=lambda: False, scorer_gain=500.0)
	for upd in (230, 250, 270, 290):
		me.scorer_updates = upd
		CampaignLearner._maybe_scorer_eval(me)
		me.evaluation.join(5)
	assert ran == [("W", 0), ("P", 0), ("W", 1), ("P", 1)]
	for arm, score in (("W", 0.3), ("P", 0.1)):
		d = tmp_path / f"eval_tilt_{arm}"
		d.mkdir()
		d.joinpath("eval_games.jsonl").write_text("\n".join(json.dumps({"setup": s, "replicate": r, "score": score + 0.01 * s, "last_day": 30, "types": {"RECRUIT": 5}, "turn": 300, "days_played": 30}) for s in (1, 2, 3) for r in (0, 1)))
	lines = []
	monkeypatch.setattr("builtins.print", lambda *a, **k: lines.append(" ".join(map(str, a))))
	CampaignLearner._tilt_pairs(SimpleNamespace(out=tmp_path))
	assert "6 pairs over 3 setups" in lines[-1] and "score +0.2000 +- 0.0000" in lines[-1], lines[-1]


def test_rp_schedule_and_pairs_with_backfill(monkeypatch, tmp_path):
	"""(restart 7) scorer_eval_rp: R r0, P r1, R r1, P r2; the pairs R - P read a folder's backfill.jsonl for the columns
	its older games lack."""
	import json

	ran = []
	monkeypatch.setattr(CampaignLearner, "_scorer_eval", lambda self, which: ran.append(which) or {"ok": 1})
	from battle_model import supply as supply_module

	monkeypatch.setattr(supply_module, "SHARED", SimpleNamespace(hold_campaign=SimpleNamespace(value=0)))
	cfg = SimpleNamespace(scorer_eval_every=10, scorer_eval_sampled=True, scorer_eval_rp=True, scorer_eval_tilt_arms=False, scorer_eval_first_own=5, scorer_eval_hold_arms=True, scorer_eval_hold_slots=4)
	me = SimpleNamespace(config=cfg, scorer_eval_state={"tilt_n": 2}, scorer_updates=330, scorer_own_updates_here=5, evaluating=lambda: False, scorer_gain=1e-6)
	reps = []
	for upd in (330, 340, 350, 360):
		me.scorer_updates = upd
		n = int(me.scorer_eval_state.get("rp_n", 0))
		CampaignLearner._maybe_scorer_eval(me)
		me.evaluation.join(5)
		reps.append(n // 2 if ran[-1] == "R" else (n + 1) // 2)
	assert ran == ["R", "P", "R", "P"] and reps == [0, 1, 1, 2]
	for arm, score, gold in (("R", 0.3, 900.0), ("P", 0.1, 100.0)):
		d = tmp_path / f"eval_tilt_{arm}"
		d.mkdir()
		rows = [{"setup": s, "replicate": 0, "score": score, "last_day": 30, "eliminated": False, "types": {"RECRUIT": 5, "BUILD": 4}, "turn": 300, "days_played": 30} for s in (1, 2)]
		if arm == "R":
			rows = [{**r, "recruit_legal_days": 20, "recruit_days": 10, "end_gold": gold} for r in rows]
		else:
			d.joinpath("backfill.jsonl").write_text("\n".join(json.dumps({"setup": s, "replicate": 0, "recruit_legal_days": 20, "recruit_days": 5, "end_gold": gold}) for s in (1, 2)))
		d.joinpath("eval_games.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
	lines = []
	monkeypatch.setattr("builtins.print", lambda *a, **k: lines.append(" ".join(map(str, a))))
	CampaignLearner._tilt_pairs(SimpleNamespace(out=tmp_path), "R", "P")
	assert "recruit_day_share +0.2500" in lines[-1] and "end_gold +800.0000" in lines[-1] and "score +0.2000" in lines[-1], lines[-1]


def test_xpr_order_skips_played_and_ledger_columns(monkeypatch, tmp_path):
	"""(restart 8) the X/P/R order: X r0, P r1 (skipped when played), X r1, R r1, P r2 ...; ledger_columns: our army and
	towns against the mean rival seat's at days 8, 15, 22, 29."""
	import json

	from campaign_model import eval_columns
	from campaign_model.records import Game

	ran = []
	monkeypatch.setattr(CampaignLearner, "_scorer_eval", lambda self, which: ran.append((which, L.XPR_ORDER[int(self.scorer_eval_state.get("xpr_n", 0))][1])) or {"ok": 1})
	from battle_model import supply as supply_module

	monkeypatch.setattr(supply_module, "SHARED", SimpleNamespace(hold_campaign=SimpleNamespace(value=0)))
	(tmp_path / "eval_tilt_P").mkdir()
	(tmp_path / "eval_tilt_P" / "eval_games.jsonl").write_text(json.dumps({"setup": 1, "replicate": 1}) + "\n")
	cfg = SimpleNamespace(scorer_eval_every=5, scorer_eval_sampled=True, scorer_eval_xpr=True, scorer_eval_rp=False, scorer_eval_tilt_arms=False, scorer_eval_first_own=5, scorer_eval_hold_arms=True, scorer_eval_hold_slots=4)
	me = SimpleNamespace(config=cfg, scorer_eval_state={}, scorer_updates=400, scorer_own_updates_here=5, evaluating=lambda: False, scorer_gain=1e-6, out=tmp_path)
	for upd in (400, 405, 410, 415):
		me.scorer_updates = upd
		CampaignLearner._maybe_scorer_eval(me)
		me.evaluation.join(5)
	assert ran == [("X", 0), ("X", 1), ("R", 1), ("P", 2)], ran
	snap = lambda day, ours_n, theirs_n: {"day": day, "players": [{"color": 0, "status": 0, "heroes": [{"army": [[1, ours_n]]}], "towns": [{}]}, {"color": 1, "status": 0, "heroes": [{"army": [[1, theirs_n]]}], "towns": [{}, {}]}]}  # noqa: E731
	g = Game(ledgers={8: snap(8, 10, 30), 15: snap(15, 20, 20)})
	cols = eval_columns.ledger_columns(g, "RED")
	assert cols["towns_ours_d8"] == 1 and cols["towns_rivals_d8"] == 2.0 and abs(cols["army_rivals_d8"] / cols["army_ours_d8"] - 3.0) < 1e-6 and "army_ours_d22" not in cols
	assert eval_columns.classify(np.array([53, -1, 98, 34]), np.array([0, 0, 1, 1]), np.array([-1, -1, -1, -1]), np.array([0, 0, 0, 0])).tolist() == [0, 10, 7, 8]


def test_x2_order_skips_played(monkeypatch, tmp_path):
	"""(restart 9) X r1 (skipped when played), X2 r0, X2 r1, then P, X, X2 a replicate."""
	import json

	ran = []
	monkeypatch.setattr(CampaignLearner, "_scorer_eval", lambda self, which: ran.append((which, L.X2_ORDER[int(self.scorer_eval_state.get("x2_n", 0))][1])) or {"ok": 1})
	from battle_model import supply as supply_module

	monkeypatch.setattr(supply_module, "SHARED", SimpleNamespace(hold_campaign=SimpleNamespace(value=0)))
	(tmp_path / "eval_tilt_X").mkdir()
	(tmp_path / "eval_tilt_X" / "eval_games.jsonl").write_text(json.dumps({"setup": 1, "replicate": 1}) + "\n")
	cfg = SimpleNamespace(scorer_eval_every=4, scorer_eval_sampled=True, scorer_eval_x2=True, scorer_eval_xpr=True, scorer_eval_rp=False, scorer_eval_tilt_arms=False, scorer_eval_first_own=0, scorer_eval_hold_arms=True, scorer_eval_hold_slots=4)
	me = SimpleNamespace(config=cfg, scorer_eval_state={"sampled_last": 370}, scorer_updates=374, scorer_own_updates_here=0, evaluating=lambda: False, scorer_gain=1e-6, out=tmp_path)
	for upd in (374, 378, 382, 386, 390):
		me.scorer_updates = upd
		CampaignLearner._maybe_scorer_eval(me)
		me.evaluation.join(5)
	assert ran == [("X2", 0), ("X2", 1), ("P", 2), ("X", 2), ("X2", 2)], ran


def test_e_switches_only_on_the_sampled_state(monkeypatch):
	"""(e5 2026-11-23 06:2x) scorer_e_switches: the served "scorer_sampled" carries the named switches, "scorer" (D days,
	the S arm) none."""
	served = {}
	monkeypatch.setattr(S, "allowed_types", lambda counts: np.ones(14, bool))
	monkeypatch.setattr(S, "served_state", lambda model, scorer, scales, allowed, gain=0.0, end_zero=False, **k: {"gain": torch.as_tensor(float(gain)), "recruit_offer": torch.as_tensor(False), "move_plain_group": torch.as_tensor(False), "travel_other_group": torch.as_tensor(False)})
	cfg = SimpleNamespace(scorer_entropy=0.5, scorer_tilt="move_entries", scorer_entry_gain=500.0, scorer_target_rule="merit", scorer_e_switches="recruit_offer, move_plain_group")
	me = SimpleNamespace(config=cfg, scorer_type_counts={}, scorer_gain=500.0, scorer_ema=None, model=None, scorer=None, scorer_scales=None, version=7,
		server=SimpleNamespace(set_model=lambda name, v, state: served.__setitem__(name, {k: bool(t) for k, t in state.items() if k != "gain"})))
	CampaignLearner._serve_scorer(me)
	pick = lambda d: {k: d[k] for k in ("recruit_offer", "move_plain_group", "travel_other_group")}  # noqa: E731
	assert pick(served["scorer_sampled"]) == {"recruit_offer": True, "move_plain_group": True, "travel_other_group": False}
	assert pick(served["scorer"]) == {"recruit_offer": False, "move_plain_group": False, "travel_other_group": False}
