"""learner.release_pinned (e5 2026-11-26): the cached pinned host blocks emptied at an update's phase boundaries change only
where staging lives, never what the update computes. On CUDA: ppo_update on the same rows, once plain and once with the
host cache emptied before it and after every staged batch (harder than the learner's three boundaries); the loss parts,
every gradient and the rows each step read are equal (exactly when two plain runs are; else within two plain runs'
own difference). Without CUDA: a no-op, the reading nan. For GATE T, the trainer stopped (no GPU work beside the
learner)."""
import copy
import math

import numpy as np
import pytest
import torch

from campaign_model import learner as L
from campaign_model import train as T
from campaign_model.config import CampaignConfig
from campaign_model.tests.test_batch_by_game import fixture
from campaign_model.tests.test_model_v2 import _KeptGradient

REAL_PREFETCHED = T._prefetched  # (the module's own, wrapped afresh in each run)


def test_without_cuda_a_no_op():
	assert L.release_pinned(torch.device("cpu")) is False and L.release_pinned(None) is False
	if not torch.cuda.is_available():
		assert math.isnan(L.pinned_gb())


def _run(release, monkeypatch):
	device = torch.device("cuda")
	x, streams, start, decisions, targets, advantages = fixture()
	m = copy.deepcopy(start).to(device)
	optimizer = _KeptGradient(m.parameters())
	seen = []

	def decode(rows):
		seen.append(np.asarray(rows).copy())
		return {k: v[rows] for k, v in x.items()}

	real = REAL_PREFETCHED

	def prefetched(*a, **k):
		for item in real(*a, **k):
			if release:
				L.release_pinned(device)  # (after each staged batch: the blocks of the ones before freed, in-flight ones kept)
			yield item

	monkeypatch.setattr(T, "_prefetched", prefetched)
	np.random.seed(3)
	torch.manual_seed(0)
	torch.cuda.manual_seed_all(0)
	config = CampaignConfig(batch_size=48, micro_batches=2, passes=1, memory_steps=2, model_architecture="v2", target_kl=0.0, grad_clip=1e9, batch_by_game=True)
	if release:
		L.release_pinned(device)
	metrics, _ = T.ppo_update(m, optimizer, decisions, targets, None, config, decode=decode, advantages=advantages, streams=streams, device=device)
	grads = [[g.detach().cpu().clone() if g is not None else None for g in step] for step in optimizer.kept]
	return metrics, grads, seen


def _gap(a, b):
	(ma, ga, ra), (mb, gb, rb) = a, b
	assert len(ra) == len(rb) and all(np.array_equal(p, q) for p, q in zip(ra, rb)), "the rows read differ"
	gap = 0.0
	for key in ("policy", "entropy", "kl"):
		if key in ma:
			gap = max(gap, abs(float(ma[key]) - float(mb[key])))
	assert len(ga) == len(gb)
	for sa, sb in zip(ga, gb):
		for x_, y_ in zip(sa, sb):
			if x_ is not None:
				gap = max(gap, float((x_ - y_).abs().max()))
	return gap


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only: run in GATE T with the trainer stopped")
def test_release_changes_nothing_the_update_computes(monkeypatch):
	plain, plain2 = _run(False, monkeypatch), _run(False, monkeypatch)
	noise = _gap(plain, plain2)  # (the card's own run-to-run difference: 0 when its kernels are deterministic here)
	released = _run(True, monkeypatch)
	gap = _gap(plain, released)
	assert gap <= noise, (gap, noise)
	assert L.pinned_gb() == L.pinned_gb()  # (a reading on CUDA)
