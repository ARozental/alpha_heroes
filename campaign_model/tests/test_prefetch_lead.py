"""ALPHA_PREFETCH_LEAD (e5 2026-11-24 19:00): the prefetcher keeps at most `lead` host-to-card copies outstanding (the
oldest copy's event waited on), so the caching host allocator's pinned blocks stay about threads + 1 + lead; the
batches themselves unchanged."""
import numpy as np
import torch

from campaign_model import train as T


class _Event:
	log, made = [], 0

	def __init__(self):
		self.n, _Event.made = _Event.made, _Event.made + 1
		_Event.log.append(("made", self.n))

	def record(self):
		_Event.log.append(("record", self.n))

	def synchronize(self):
		_Event.log.append(("wait", self.n))


def test_the_bound_waits_on_the_oldest_copy_past_its_lead():
	_Event.log, _Event.made = [], 0
	bound = T.LeadBound(2, make_event=_Event)
	for _ in range(5):
		bound.copied()
	waits = [n for kind, n in _Event.log if kind == "wait"]
	assert waits == [0, 1, 2] and bound.waits == 3 and len(bound.events) == 2


def test_lead_zero_records_nothing():
	_Event.log = []
	bound = T.LeadBound(0, make_event=_Event)
	for _ in range(5):
		bound.copied()
	assert _Event.log == [] and bound.waits == 0


def test_the_batches_are_the_same_with_and_without_the_lead(monkeypatch):
	data = np.arange(40 * 3, dtype=np.float32).reshape(40, 3)
	batches = [np.arange(i, min(i + 7, 40)) for i in range(0, 40, 7)]
	decode = lambda rows: {"x": data[rows]}  # noqa: E731
	got = {}
	for lead in ("", "2"):
		monkeypatch.setenv("ALPHA_PREFETCH_LEAD", lead)
		got[lead] = [(rows.tolist(), x["x"].clone()) for rows, x in T._prefetched(batches, decode, torch.device("cpu"))]
	assert len(got[""]) == len(got["2"]) == len(batches)
	assert all(a[0] == b[0] and torch.equal(a[1], b[1]) for a, b in zip(got[""], got["2"]))
