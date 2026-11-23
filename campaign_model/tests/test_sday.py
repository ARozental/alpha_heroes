"""The S-day / M-day arms (PREPARED, e5 2026-11-22 19:4x): every TURN step of a day kind is an arm pair; S-day pairs go
to the own-step ring (every 10th S-day to the ruler), an update takes min(share x pairs, the ring's) once each; the
arms line reads S-day against M-day."""
import threading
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
	assert len(taken) == 25 and len(me.scorer_own) == 25  # (0.25 x 100, the newest, each once)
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
