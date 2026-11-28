"""The arms' no-ops (e5 2026-11-22): each arm row carries its own record's NO_EFFECT flag; the reading gives each arm's
no-op share of the same-day rows and the gaps with and without them; a measurement game counts its followed advice that
changed nothing (ARMY apart)."""
import threading
from types import SimpleNamespace

import numpy as np

import campaign_model.scorer as S
from campaign_model import constants as c
from campaign_model.learner import CampaignLearner
from campaign_model.records import ADVICE, ARM_N, NO_EFFECT, Decision

TURN, ARMY, MOVE = int(c.DecisionKind.TURN), int(c.ActionType.ARMY), int(c.ActionType.MOVE)


def d(day, today, action, index, flags, advice=None):
	return Decision("RED", day, TURN, today, 1, action, index, -1, 0.0, (0.5,) * 3, flags, b"", advice)


class W:
	def add_scalar(self, *a):
		pass


def test_noop_shares_and_gaps(monkeypatch):
	groups = [{"rows": [d(3, 1, MOVE, 4, 0), d(3, 2, MOVE, 4, 0)], "map": "m-1"}, {"rows": [d(4, 1, ARMY, 9, NO_EFFECT), d(4, 2, MOVE, 1, 0)], "map": "m-1"},
		{"rows": [d(5, 1, MOVE, 2, 0), d(5, 2, MOVE, 2, 0)], "map": "m-1"}, {"rows": [d(6, 1, MOVE, 3, 0), d(6, 2, MOVE, 3, 0)], "map": "m-1"}]
	monkeypatch.setattr(S, "arm_values", lambda *a, **k: (np.array([0.02, -0.03, 0.01, 0.00]), np.array([MOVE, ARMY, MOVE, MOVE]), np.zeros(4, bool)))
	monkeypatch.setattr(S, "fell_back", lambda *a, **k: np.zeros(4, bool))
	import campaign_model.learner as L

	def fields(rows, names):  # (4 hero slots: ours with 2, 0, 1, 3 movers; a garrisoned and a rival's never count)
		n = len(rows)
		present = np.ones((n, 4), bool)
		owner = np.tile([c.OWNER_SELF, c.OWNER_SELF, c.OWNER_SELF, 2], (n, 1))
		garrisoned = np.zeros((n, 4), bool)
		garrisoned[:, 2] = True
		move = np.array([[5, 5, 5, 5], [0, 0, 5, 5], [5, 0, 0, 5], [5, 5, 0, 5]][:n])
		return {"h_present": present, "h_owner": owner, "h_garrisoned": garrisoned, "h_move": move}

	monkeypatch.setattr(L, "decode_fields", fields)
	me = SimpleNamespace(lock=threading.Lock(), scorer_arm_queue=[(groups, ["S", "N", "S", "N"], "g")], scorer_arm={"S": [(0.5, MOVE, False, ("old",))], "R": [], "N": []}, writer=W(),
		scorer_allowed=["END", "MOVE", "ARMY"], scorer_type_counts={MOVE: 999, ARMY: 999}, version=1, critic=None, device=None, config=None, model=None, ARM_KEEP=2000,
		scorer_follow_failed={"games": 2, "followed": 40, "failed": 6, "failed_army": 4})
	line = CampaignLearner._read_arms(me)
	noops = next(x for x in line.split("\n") if "arms' no-ops" in x)
	assert "N 0.500 of 2" in noops and "S 0.000 of 2" in noops  # (the S row kept from before the flag: left out of the share)
	assert "S-N with them +0.03000" in noops and "without +0.01500" in noops  # (with: S .015 - N -.015; without the N no-op: .015 - .000)
	assert "3.0 a game (0.150 of 40 followed, ARMY 2.0 a game) over 2 games" in line
	against = next(x for x in line.split("\n") if "types against N" in x)
	assert "S ARMY same-day +nan" in against  # (no S ARMY row here)
	assert "N ARMY same-day -0.03000" in against and "MOVE only same-day: S +0.17667" in against


def test_followed_advice_failures_counted(monkeypatch):
	monkeypatch.setattr(S, "arm_pairs", lambda game: [])
	ds = [d(1, 0, ARMY, 7, ADVICE | NO_EFFECT, (ARMY, 7, -1)), d(1, 1, MOVE, 3, ADVICE, (MOVE, 3, 5)), d(1, 2, MOVE, 4, ADVICE | NO_EFFECT, (MOVE, 9, 5)),  # (the last: not the advice)
		d(1, 3, MOVE, 4, ADVICE | NO_EFFECT | ARM_N, (MOVE, 4, 5))]  # (an arm's: not counted)
	me = SimpleNamespace(config=None, empire=None, out=None, lock=threading.Lock())
	CampaignLearner._arm_game(me, "k", SimpleNamespace(decisions=ds), SimpleNamespace(status="stopped at day 2"), "m")
	assert me.scorer_follow_failed == {"games": 1, "followed": 2, "failed": 1, "failed_army": 1}


def test_scorer_eval_schedule(monkeypatch):
	"""config.scorer_eval_every: the prior-only baseline first, then the scorer at once, then every N scorer updates."""
	calls = []
	monkeypatch.setattr(CampaignLearner, "_scorer_eval", lambda self, which: calls.append(which) or {"score": 0.1})
	me = SimpleNamespace(config=SimpleNamespace(scorer_eval_every=20), scorer_updates=70, evaluation=None)
	me.evaluating = lambda: me.evaluation is not None and me.evaluation.is_alive()
	for u in (70, 70, 71, 89, 90, 91, 110):
		me.scorer_updates = u
		CampaignLearner._maybe_scorer_eval(me)
		me.evaluation.join() if me.evaluation is not None else None
	assert calls == ["scorer", "prior", "scorer", "scorer"], calls  # (70 the scorer first, 70 the baseline, 90, 110)


def test_failed_baseline_tried_again(monkeypatch):
	"""A baseline that fails is not marked done: tried again (two tries at most), the scorer's evals not held by it."""
	calls = []

	def fake(self, which):
		calls.append(which)
		if which == "prior":
			raise RuntimeError("Expected all tensors to be on the same device")
		return {"score": 0.1}

	monkeypatch.setattr(CampaignLearner, "_scorer_eval", fake)
	me = SimpleNamespace(config=SimpleNamespace(scorer_eval_every=20, scorer_eval_hold_arms=False), scorer_updates=1, evaluation=None)
	me.evaluating = lambda: me.evaluation is not None and me.evaluation.is_alive()
	for u in (1, 2, 3, 23):
		me.scorer_updates = u
		CampaignLearner._maybe_scorer_eval(me)
		me.evaluation.join() if me.evaluation is not None else None
	assert calls == ["scorer", "prior", "prior", "scorer"], calls  # (the scorer first; the baseline's two failing tries; 23 >= 1 + 20)


def test_arms_recomputed_after_a_targets_change(tmp_path, monkeypatch, capsys):
	"""scorer_arm_recompute: the window emptied, every stored game's arm pairs read again under the new rule, the old
	rule's same-day means printed once for the same rows; the flag cleared."""
	import pickle

	import campaign_model.learner as L

	(tmp_path / "arm_pairs").mkdir()
	g1 = [{"rows": [d(3, 1, MOVE, 4, 0), d(3, 2, MOVE, 4, 0)], "map": "m-1"}, {"rows": [d(4, 1, MOVE, 5, 0), d(4, 2, MOVE, 1, 0)], "map": "m-1"}]
	pickle.dump({"groups": g1, "arms": ["S", "N"]}, open(tmp_path / "arm_pairs" / "w1_c1_1.pkl", "wb"))
	seen_rules = []

	def values(critic, groups, arms, device, config, rule=None):
		seen_rules.append(rule)
		v = np.array([0.01, -0.01]) if rule is None else np.array([0.05, -0.05])
		return v, np.array([MOVE, MOVE]), np.zeros(2, bool)

	monkeypatch.setattr(S, "arm_values", values)
	monkeypatch.setattr(S, "fell_back", lambda *a, **k: np.zeros(1, bool))
	monkeypatch.setattr(L, "decode_fields", lambda rows, names: {"h_present": np.ones((len(rows), 1), bool), "h_owner": np.ones((len(rows), 1)), "h_garrisoned": np.zeros((len(rows), 1), bool), "h_move": np.ones((len(rows), 1))})
	me = SimpleNamespace(lock=threading.Lock(), scorer_arm_queue=[], scorer_arm={"S": [(9.0, MOVE, False, ("stale",))], "R": [], "N": []}, writer=W(), out=tmp_path,
		scorer_allowed=["END", "MOVE"], scorer_type_counts={MOVE: 999}, version=1, critic=None, device=None, config=SimpleNamespace(scorer_target_rule="neutral_own_today"), model=None, ARM_KEEP=2000,
		scorer_arm_recompute=True)
	CampaignLearner._read_arms(me)
	out = capsys.readouterr().out
	assert not me.scorer_arm_recompute and [r[0] for r in me.scorer_arm["S"]] == [0.01] and [r[0] for r in me.scorer_arm["N"]] == [-0.01]  # (the stale row gone)
	assert "recomputed from 1 stored games" in out and "S-N +0.02000" in out and "the old rule (neutral) on the same rows" in out and "S-N +0.10000" in out
	assert "neutral" in seen_rules and None in seen_rules


def test_scorer_eval_reads_a_split_row(tmp_path, monkeypatch, capsys):
	"""A split evaluation's row (evaluate.split_row: the old score columns "", score_own set): the line reads score_own,
	the row is saved to eval_scorer/eval.csv before any line, the per-game fallbacks and types averaged (2026-11-22 19:23:
	the first scorer eval's games were lost to row['score'] == '')."""
	import contextlib

	import campaign_model.evaluate as E
	import campaign_model.scorer as Sc
	from campaign_model.evaluate import SHOWN_ONLY

	games = [{"score": 0.2, "players": 2, "replicate": 0, "arm": "own", "setup": 1, "eliminated": 0, "won": 0, "turn": 100, "fallback": 2, "types": {"MOVE": 60, "ARMY": 30, "END": 10}, "early_end": 3, "days_played": 20},
		{"score": 0.4, "players": 3, "replicate": 1, "arm": "own", "setup": 1, "eliminated": 1, "won": 0, "turn": 50, "fallback": 0, "types": {"MOVE": 40, "END": 10}, "early_end": 1, "days_played": 10}]
	row = {**{k: "" for k in SHOWN_ONLY}, "version": 5, "epoch": 3, "games": 2, "failed": 0, "score_own": 0.3, "score_own_se": 0.1, "per_game": games}
	monkeypatch.setattr(E, "evaluate", lambda *a, **k: dict(row))
	logged = []
	monkeypatch.setattr(E, "log", lambda r, path, writer=None: logged.append(path))
	monkeypatch.setattr(Sc, "served_state", lambda *a, **k: {})
	ema = SimpleNamespace(applied=lambda: contextlib.nullcontext())
	me = SimpleNamespace(model_lock=threading.Lock(), version=5, scorer_type_counts={MOVE: 999, ARMY: 999}, server=SimpleNamespace(set_model=lambda *a: None), battle=SimpleNamespace(pin_eval=lambda: 1),
		scorer_ema=ema, model=None, scorer=None, scorer_scales=None, config=None, stop=None, scorer_updates=3, out=tmp_path, writer=W())
	out = CampaignLearner._scorer_eval(me, "scorer")
	text = capsys.readouterr().out
	assert out is not None and logged and logged[0] == tmp_path / "eval_scorer" / "eval.csv"
	assert "score 0.3000 +- 0.1000 over 2 games" in text and "2p 0.200 3p 0.400" in text and "fallbacks (a type it may not choose: the policy's own) 2 (0.0133; a game's mean 0.0100)" in text
	assert "MOVE 0.667" in text and "ARMY 0.200" in text and "FAILURE" not in text
	assert "campaign scorer eval's loop (the served scorer): TURN decisions a day 5.0" in text  # (150 decisions over 30 days played)
