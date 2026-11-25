"""graphs.side_stream (the card leak of 2026-11-24): every recording's warm-up on the same stream of the process, so the
cuBLAS workspace PyTorch keeps for each (handle, stream) is made once, not once a recording."""
import torch

from campaign_model import graphs


def test_one_warm_up_stream_a_device(monkeypatch):
	made = []

	class FakeStream:
		def __init__(self):
			made.append(self)

	monkeypatch.setattr(graphs, "_SIDE_STREAMS", {})
	monkeypatch.setattr(torch.cuda, "Stream", FakeStream)
	monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
	first = graphs.side_stream()
	assert graphs.side_stream() is first and graphs.side_stream() is first and len(made) == 1
	monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
	assert graphs.side_stream() is not first and len(made) == 2


def test_no_recording_makes_a_stream_of_its_own():
	"""The two recording sites (Graphs.eval, StepGraph._record) take side_stream's; nothing else in the module constructs one."""
	import inspect

	source = inspect.getsource(graphs)
	assert source.count("torch.cuda.Stream()") == 1 and source.count("side = side_stream()") == 2
