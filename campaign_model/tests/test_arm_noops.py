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
	me = SimpleNamespace(lock=threading.Lock(), scorer_arm_queue=[(groups, ["S", "N", "S", "N"], "g")], scorer_arm={"S": [(0.5, MOVE, False, ("old",))], "R": [], "N": []}, writer=W(),
		scorer_allowed=["END", "MOVE", "ARMY"], scorer_type_counts={MOVE: 999, ARMY: 999}, version=1, critic=None, device=None, config=None, model=None, ARM_KEEP=2000,
		scorer_follow_failed={"games": 2, "followed": 40, "failed": 6, "failed_army": 4})
	line = CampaignLearner._read_arms(me)
	noops = next(x for x in line.split("\n") if "arms' no-ops" in x)
	assert "N 0.500 of 2" in noops and "S 0.000 of 2" in noops  # (the S row kept from before the flag: left out of the share)
	assert "S-N with them +0.03000" in noops and "without +0.01500" in noops  # (with: S .015 - N -.015; without the N no-op: .015 - .000)
	assert "3.0 a game (0.150 of 40 followed, ARMY 2.0 a game) over 2 games" in noops


def test_followed_advice_failures_counted(monkeypatch):
	monkeypatch.setattr(S, "arm_pairs", lambda game: [])
	ds = [d(1, 0, ARMY, 7, ADVICE | NO_EFFECT, (ARMY, 7, -1)), d(1, 1, MOVE, 3, ADVICE, (MOVE, 3, 5)), d(1, 2, MOVE, 4, ADVICE | NO_EFFECT, (MOVE, 9, 5)),  # (the last: not the advice)
		d(1, 3, MOVE, 4, ADVICE | NO_EFFECT | ARM_N, (MOVE, 4, 5))]  # (an arm's: not counted)
	me = SimpleNamespace(config=None, empire=None, out=None, lock=threading.Lock())
	CampaignLearner._arm_game(me, "k", SimpleNamespace(decisions=ds), SimpleNamespace(status="stopped at day 2"), "m")
	assert me.scorer_follow_failed == {"games": 1, "followed": 2, "failed": 1, "failed_army": 1}
