"""(e5 2026-11-24 17:55) the supply's status line: each kind's games against its ceiling, the permits, the memory gate's
inputs and verdict, an eval waiting, the drain file."""
import threading
from pathlib import Path
from types import SimpleNamespace

from battle_model import supply


def test_the_status_line_names_each_kind_the_permits_and_the_memory_gate(capsys, tmp_path):
	v = lambda x: SimpleNamespace(value=x)  # noqa: E731
	shared = SimpleNamespace(lock=threading.Lock(), local={"campaign": v(3), "nk2": v(2)}, remote={"campaign": v(1), "nk2": v(0)}, permits=v(4), eval_waiting=v(0),
		ceilings={"campaign": 14, "nk2": 6}, trainer=None, peak=v(9.0))
	supply.Supply._status_line(SimpleNamespace(shared=shared, run_dir=Path(tmp_path)))
	out = capsys.readouterr().out
	assert "campaign 3 here + 1 remote of 14, nk2 2 here + 0 remote of 6" in out and "permits 4" in out and f"floor {supply.MEMORY_FLOOR_GB}" in out and "drain False" in out
