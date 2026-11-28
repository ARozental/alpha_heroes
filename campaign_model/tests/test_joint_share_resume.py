"""The share schedule over a restart (joint_mix, 2026-11-25): the NK2 held-out's last reading is kept in the checkpoint's
joint_mix state and taken back, so a step due before the next held-out read is judged on it, not on nan (the Mac
rehearsal of 2026-11-25 21:28: "held at 0.150 (policy update 128; the NK2 held-out nan" and the raise lost)."""
import math
from types import SimpleNamespace

import torch

from campaign_model.learner import CampaignLearner


def _learner(saved, policy_updates=128):
	lr = SimpleNamespace(critic=torch.nn.Linear(2, 2), joint_saved=saved, policy_updates=policy_updates, own_share_now=0.15, mix_baselines={"nk2": 0.8021})
	config = SimpleNamespace(stage="joint_mix", critic_ema_decay=0.98, critic_own_share_every=27, critic_own_share_step=0.05, critic_own_share_max=0.5, critic_own_game_share=0.10)
	lr.config = config
	CampaignLearner._joint_setup(lr, config)
	return lr


def test_state_keeps_the_last_reading():
	lr = _learner({"ema": None, "last_raise": 100})
	lr.joint_last_nk2 = 0.8016
	assert CampaignLearner._joint_state(lr)["last_nk2"] == 0.8016


def test_resume_steps_on_the_kept_reading():
	saved = {"ema": {}, "last_raise": 100, "last_nk2": 0.8016}
	lr = _learner(saved)
	assert lr.joint_last_nk2 == 0.8016
	CampaignLearner._joint_schedule(lr)
	assert abs(lr.own_share_now - 0.20) < 1e-9 and lr.joint_last_raise == 128


def test_an_old_checkpoint_waits_for_a_reading():
	"""(e5 21:45) written before the fix (no last_nk2): the due step is not judged on nan and its interval not spent;
	the first call with a reading steps."""
	lr = _learner({"ema": {}, "last_raise": 100})
	assert math.isnan(getattr(lr, "joint_last_nk2", float("nan")))
	CampaignLearner._joint_schedule(lr)
	assert lr.own_share_now == 0.15 and lr.joint_last_raise == 100
	lr.policy_updates = 129
	CampaignLearner._joint_schedule(lr)
	assert lr.own_share_now == 0.15 and lr.joint_last_raise == 100
	lr.joint_last_nk2, lr.policy_updates = 0.8016, 131
	CampaignLearner._joint_schedule(lr)
	assert abs(lr.own_share_now - 0.20) < 1e-9 and lr.joint_last_raise == 131


def test_a_saved_nan_waits_too():
	lr = _learner({"ema": {}, "last_raise": 100, "last_nk2": float("nan")})
	CampaignLearner._joint_schedule(lr)
	assert lr.own_share_now == 0.15 and lr.joint_last_raise == 100


def test_no_baseline_waits():
	lr = _learner({"ema": {}, "last_raise": 100, "last_nk2": 0.8016})
	lr.mix_baselines = {}
	CampaignLearner._joint_schedule(lr)
	assert lr.own_share_now == 0.15 and lr.joint_last_raise == 100


def test_a_real_hold_still_spends_the_interval():
	lr = _learner({"ema": {}, "last_raise": 100, "last_nk2": 0.8300})  # (over the baseline 0.8021 + 0.02)
	CampaignLearner._joint_schedule(lr)
	assert lr.own_share_now == 0.15 and lr.joint_last_raise == 128
	lr = _learner({"ema": {}, "last_raise": 100, "last_nk2": 0.8016})
	lr.own_share_now = 0.5  # (at its max)
	CampaignLearner._joint_schedule(lr)
	assert lr.own_share_now == 0.5 and lr.joint_last_raise == 128


def test_the_waiting_line_once(capsys):
	lr = _learner({"ema": {}, "last_raise": 100})
	CampaignLearner._joint_schedule(lr)
	lr.policy_updates = 129
	CampaignLearner._joint_schedule(lr)
	assert capsys.readouterr().out.count("the share step is due, not judged") == 1
