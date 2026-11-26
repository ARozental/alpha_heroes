"""campaign.lr_scale_max caps the KL control's scale from the update's start (2026-11-25): a resumed run carries the
checkpoint's lr_scale (2.25 on joint10m), which the cap bounded only when the control raised it, so a line-only restart
at lr_scale_max=1 ran its first update at 2.25 x learning_rate. Under the cap nothing changes."""
import torch

from campaign_model.tests.test_batch_by_game import fixture
from campaign_model.config import CampaignConfig
from campaign_model.train import ppo_update


def _update(lr_scale, cap):
	x, streams, start, decisions, targets, advantages = fixture()
	optimizer = torch.optim.SGD(start.parameters(), lr=0.0)
	config = CampaignConfig(batch_size=48, micro_batches=2, passes=1, memory_steps=2, model_architecture="v2", target_kl=0.001, lr_scale_max=cap, learning_rate=1e-4, grad_clip=1e9, batch_by_game=True)
	metrics, scale = ppo_update(start, optimizer, decisions, targets, None, config, decode=lambda rows: {k: v[rows] for k, v in x.items()}, advantages=advantages, streams=streams, lr_scale=lr_scale)
	return metrics, scale, optimizer.param_groups[0]["lr"]


def test_a_scale_over_the_cap_is_capped_from_the_first_step(capsys):
	metrics, scale, lr = _update(2.25, 1.0)
	assert abs(lr - 1e-4) < 1e-12 and abs(metrics["learning_rate"] - 1e-4) < 1e-12 and scale <= 1.0
	assert "capped at 1" in capsys.readouterr().out


def test_under_the_cap_nothing_changes(capsys):
	metrics, scale, lr = _update(2.25, 2.25)
	assert abs(lr - 2.25e-4) < 1e-12 and abs(metrics["learning_rate"] - 2.25e-4) < 1e-12
	assert "capped" not in capsys.readouterr().out
