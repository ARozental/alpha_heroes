"""supply.memory_allows: a game starts only while the memory available, less the trainer's way back to its recent peak,
is over the floor (joint7 was stopped at 1.06 GB on 2026-11-01: games let in at the trainer's low point between
updates)."""

import multiprocessing

from battle_model import supply


def shared_at(monkeypatch, available, rss, peak):
	shared = supply.Shared(multiprocessing.get_context("spawn"), {"campaign": 4})
	shared.peak.value = peak
	monkeypatch.setattr(supply, "available_gb", lambda: available)
	monkeypatch.setattr(supply, "process_gb", lambda pid, field: rss)
	return shared


def test_the_trainers_way_back_to_its_recent_peak_is_kept_free(monkeypatch):
	# 12 GB available, the trainer at 9 of its recent 14 GB: 7 GB left for games, over the floor
	assert supply.memory_allows(shared_at(monkeypatch, available=12.0, rss=9.0, peak=14.0))
	# the floor plus 4.5 looks free, but the trainer takes 5 back at its next update: half a GB under the floor
	assert not supply.memory_allows(shared_at(monkeypatch, available=supply.MEMORY_FLOOR_GB + 4.5, rss=9.0, peak=14.0))
	# at its peak nothing is owed
	assert supply.memory_allows(shared_at(monkeypatch, available=supply.MEMORY_FLOOR_GB, rss=14.0, peak=14.0))


def test_a_fresh_trainer_owes_nothing_yet(monkeypatch):
	# after a restart (no peak sampled yet), the floor alone: the games bring back what it held
	assert supply.memory_allows(shared_at(monkeypatch, available=15.0, rss=3.9, peak=0.0))


def test_unknown_memory_never_holds_games_back(monkeypatch):
	assert supply.memory_allows(shared_at(monkeypatch, available=None, rss=9.0, peak=14.0))


def test_one_game_of_a_kind_always_plays_over_the_last_game_level(monkeypatch):
	# the trainer at its peak holding what only games would free: 4 GB is under the floor, but with none playing one
	# starts (13:38-15:00 CST on 2026-11-01 no game could, and the trainer waited for games)
	shared = shared_at(monkeypatch, available=4.0, rss=13.0, peak=13.5)
	assert not supply.memory_allows(shared, playing=1)
	assert supply.memory_allows(shared, playing=0)
	assert not supply.memory_allows(shared_at(monkeypatch, available=3.0, rss=13.0, peak=13.5), playing=0)


def test_an_eval_waiting_for_memory_holds_training_games_back_but_never_the_last(tmp_path, monkeypatch):
	shared = shared_at(monkeypatch, available=12.0, rss=9.0, peak=9.0)
	games = supply.Games("campaign", None, tmp_path, [], [], shared, token=None)
	assert games.place() == ("here", None)  # nothing waits: it starts
	shared.eval_waiting.value = 1
	assert games.place() is None  # an eval game waits: the freed memory is its first
	shared.local["campaign"].value = 0
	assert games.place() == ("here", None)  # but a kind's last game always plays (the trainer waits for games)
	(tmp_path / "drain").touch()
	shared.local["campaign"].value, shared.eval_waiting.value = 0, 0
	assert games.place() is None  # draining: nothing starts


def test_the_permits_are_counted_again_with_no_game_event(monkeypatch):
	# the trap of 2026-11-01 15:58: the update took the waiting games while none played; no game event came again
	import threading
	import time

	s = supply.Supply.__new__(supply.Supply)
	s.stop, calls = threading.Event(), []
	s.allow = lambda: calls.append(1)
	monkeypatch.setattr(supply, "PERMITS_EVERY", 0.01)
	thread = threading.Thread(target=s._keep_allowing, daemon=True)
	thread.start()
	time.sleep(0.2)
	s.stop.set()
	thread.join(timeout=1)
	assert len(calls) >= 5 and not thread.is_alive()


def test_the_memory_census_counts_what_the_trainer_holds():
	import threading
	from types import SimpleNamespace

	import numpy as np
	import torch

	assert supply.held_bytes({"a": np.zeros(1000, np.float32), "b": [torch.zeros(10, dtype=torch.float64), b"xyz"]}) == 4000 + 80 + 3
	s = supply.Supply.__new__(supply.Supply)
	s.campaign = SimpleNamespace(lock=threading.Lock(), finished=[(SimpleNamespace(decisions=[SimpleNamespace(inputs=b"x" * 2**20)] * 3), None)], label_futures={})
	s.pool = SimpleNamespace(lock=threading.Lock(), buffer=[{"decisions": 7, "data": {"x": np.zeros(2**18, np.float32)}}])
	line = s.memory_census(5.0, by_type=True)
	assert "campaign waiting 1 games, 3 decisions, inputs 3 MB" in line and "battle buffer 1 battles, 7 decisions, 1 MB" in line and "objects " in line


def test_a_remote_slot_waits_only_for_the_last_game_level(tmp_path, monkeypatch):
	# the trainer's peak kept free puts the floor out of reach (6 GB available, 4 owed): a game here waits, the Mac's
	# (its worker here exists already) plays; under LAST_GAME_GB it waits too
	shared = shared_at(monkeypatch, available=6.0, rss=9.0, peak=13.0)
	shared.local["campaign"].value = 3
	games = supply.Games("campaign", None, tmp_path, [], [], shared, token=None, listener=object())
	monkeypatch.setattr(games, "_accept_slot", lambda: "conn")
	assert games.place() == ("remote", "conn")
	monkeypatch.setattr(supply, "available_gb", lambda: 3.0)
	assert games.place() is None


def test_the_runs_forkserver_preloads_what_a_worker_imports(tmp_path):
	"""(2026-11-03) battle_model.forkserver.context: the first pool to start a process starts the forkserver (the
	labeler's at a resume, before the loaders), and its processes come with fork_preload's modules imported, torch
	among them (the PC's forkserver preloaded nothing: the labeler's pool started it before Supply set the preload)."""
	import subprocess
	import sys
	from pathlib import Path

	script = tmp_path / "pool.py"
	script.write_text(
		"import concurrent.futures, os, sys\n"
		"from battle_model import forkserver\n"
		"def loaded():\n"
		"    return 'battle_model.fork_preload' in sys.modules and 'torch' in sys.modules, os.environ.get('OPENBLAS_NUM_THREADS')\n"
		"if __name__ == '__main__':\n"
		"    with concurrent.futures.ProcessPoolExecutor(1, mp_context=forkserver.context()) as pool:\n"
		"        print(pool.submit(loaded).result())\n"
	)
	root = Path(__file__).resolve().parents[2]
	result = subprocess.run([sys.executable, str(script)], cwd=root, env={**__import__("os").environ, "PYTHONPATH": str(root)}, capture_output=True, text=True, timeout=300)
	assert result.stdout.strip().splitlines()[-1] == "(True, '1')", result.stdout + result.stderr[-2000:]


def owners(line):
	"""{"<type> in <holder>": GB} from a "trainer heap owners:" line."""
	held = line.split("held by them", 1)[1].split(": ", 1)[1].rsplit(" (", 1)[0]
	return {name: float(value) for name, value in (part.rsplit(" ", 1) for part in held.split(", "))}


def test_the_heap_census_names_what_holds_the_bytes():
	"""(2026-11-14: the trainer's ~2.2 GB since deploy 77's restart) supply.heap_census: the arrays' data at their base, the
	bytes, the CPU tensors' storage, each once, by holder (a dict an instance refers to named by its class). In any process
	(the PC runs it after the whole suite: other tests' objects alive), so at least these bytes, by name."""
	import gc

	import numpy as np
	import torch

	class Holder:
		pass

	h = Holder()
	h.array = np.ones(2**26, dtype=np.uint8)  # 64 MB
	h.view = h.array[10:]  # (its base: counted once)
	h.blob = b"x" * 2**26
	h.inside = {"a": np.ones(2**26, dtype=np.uint8)}  # (a dict it refers to: tracked from Python 3.14 on, untracked before)
	t = torch.ones(2**24, dtype=torch.float32)  # 64 MB of storage
	keep = [h, t, t[5:]]
	line = supply.heap_census(gc.get_objects(), top=200).splitlines()[-1]
	found = owners(line)
	assert line.startswith("trainer heap owners: ") and found.get("ndarray in Holder", 0) >= 0.12 and found.get("bytes in Holder", 0) >= 0.06 and found.get("tensor storage (cpu)", 0) >= 0.06, line
	assert keep


def test_the_heap_census_reads_an_instance_dict_made_and_tracked():
	"""(Python 3.14 keeps every dict tracked; a materialized __dict__, which 3.11 may leave untracked) the holder still named."""
	import gc

	import numpy as np

	class Owner:
		pass

	o = Owner()
	o.data = np.ones(2**26, dtype=np.uint8)
	o.more = {"x": 1, "y": [1, 2]}  # (a tracked dict among its attributes)
	vars(o)  # (the __dict__ made)
	found = owners(supply.heap_census(gc.get_objects(), top=200).splitlines()[-1])
	assert found.get("ndarray in Owner", 0) >= 0.06, found


def test_the_census_line_carries_the_heap_lines_every_types_census():
	"""Supply.memory_census with by_type: its one line, then the heap's (heap_census; on Linux malloc's split first)."""
	import threading
	from types import SimpleNamespace

	self = SimpleNamespace(campaign=None, pool=SimpleNamespace(lock=threading.Lock(), buffer=[{"decisions": 3, "data": None}]))
	out = supply.Supply.memory_census(self, 4.2, by_type=True).splitlines()
	assert out[0].startswith("trainer memory: rss 4.20 GB; ") and "objects " in out[0] and out[-1].startswith("trainer heap owners: "), out
	assert len(supply.Supply.memory_census(self, 4.2).splitlines()) == 1


def test_a_campaign_game_is_followed_by_a_small_item_here_and_relayed(tmp_path, monkeypatch):
	"""(e5, 2026-11-14: the loader's feeder thread keeps the last item it sent, a whole game's pickle, until the next one)
	Games.__iter__ yields {"kind": "handed"} after each campaign game, played here or relayed, and after a lost one; a
	battle worker's items are as before; the trainer's _route ignores it."""
	import threading
	from types import SimpleNamespace

	class FakeRunner:
		def __init__(self, *args, **kwargs):
			self.campaign_socket, self.battle_socket = None, None

		def sample_campaign(self, rng, index, n):
			return {"key": f"c{n}"}

		def sample_battle(self, rng, index, n):
			return {"key": f"b{n}"}

		def campaign(self, spec, stop):
			if spec["key"] == "c2":
				raise RuntimeError("lost")
			yield {"kind": "battle", "key": spec["key"]}
			yield {"kind": "campaign", "key": spec["key"]}

		def battle(self, spec, keep_record=False):
			yield {"kind": "battle", "key": spec["key"]}

		def close(self):
			pass

	monkeypatch.setattr(supply, "Runner", FakeRunner)
	monkeypatch.setattr(supply, "relay", lambda conn, spec: iter([{"kind": "campaign", "key": spec["key"], "relayed": True}]))
	monkeypatch.setattr(supply, "trim_memory", lambda: None)
	stop = threading.Event()
	for kind, where in (("campaign", "here"), ("campaign", "remote"), ("battle", "here")):
		stop.clear()
		shared = SimpleNamespace(stop=stop, version=SimpleNamespace(value=0), credit=None)
		games = supply.Games.__new__(supply.Games)
		games.kind, games.config, games.run_dir, games.shared, games.link = kind, SimpleNamespace(seed=0, campaign=SimpleNamespace(seed=0)), tmp_path, shared, None
		games.battle_sockets, games.campaign_sockets = ["b"], []
		games.permits_left, games.permit, games.take_server, games.release_server = (lambda: True), (lambda: True), (lambda: None), (lambda slot: None)
		games.place, games.release = (lambda: (where, object() if where == "remote" else None)), (lambda where, conn: None)
		items = []
		for item in games:
			items.append(item)
			if len(items) >= 7:
				stop.set()
		kinds = [i["kind"] for i in items]
		if kind == "battle":
			assert kinds == ["battle"] * 7, kinds
		elif where == "here":
			assert kinds[:6] == ["battle", "campaign", "handed", "failed", "handed", "battle"], kinds  # (game 1, the lost game 2, game 3)
		else:
			assert kinds[:4] == ["campaign", "handed", "campaign", "handed"], kinds
	routed = SimpleNamespace(stats={}, pool=None, campaign=None)
	supply.Supply._route(routed, {"kind": "handed"})  # (ignored: no branch, nothing counted)


def test_the_pool_workers_start_their_trimmer():
	"""(2026-11-14) the loaders' workers (supply._worker_init) and the labels' processes (their pool's initializer) start
	forkserver.start_trimmer: on Linux a daemon thread, elsewhere nothing."""
	import sys

	from battle_model import forkserver
	from campaign_model.labeler import Labeler

	thread = forkserver.start_trimmer(seconds=3600)
	assert (thread is not None and thread.daemon and thread.is_alive()) if sys.platform.startswith("linux") else thread is None
	labeler = Labeler(workers=1)
	try:
		assert labeler.pool._initializer is forkserver.start_trimmer
	finally:
		labeler.pool.shutdown()


def test_the_host_cache_is_emptied_where_it_must_be(monkeypatch):
	"""Deploy 86y (e5, 2026-11-17): the CUDA caching host allocator's free blocks are emptied on the trainer's memory tick
	(Supply._watch_trainer, after trim_memory) and after each battle update (train.py, beside MPS's empty_cache), as the
	campaign learner empties them at its own update's end; a no-op without CUDA."""
	import inspect
	import threading
	from types import SimpleNamespace

	import torch

	calls = []
	monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
	monkeypatch.setattr(torch._C, "_host_emptyCache", lambda: calls.append(1), raising=False)
	monkeypatch.setattr(torch.cuda, "host_memory_stats", lambda: {"reserved_bytes.current": 0}, raising=False)
	before = supply.HOST_CACHE_EMPTIED[0]
	assert supply.empty_host_cache() and calls == [1] and supply.HOST_CACHE_EMPTIED[0] == before + 1
	# the tick: one pass of the watcher, the census due
	s = supply.Supply.__new__(supply.Supply)
	s.campaign = None
	s.pool = SimpleNamespace(lock=threading.Lock(), buffer=[])
	s.shared = SimpleNamespace(peak=SimpleNamespace(value=0.0))
	stop = threading.Event()
	s.stop = stop
	monkeypatch.setattr(supply, "process_gb", lambda pid, key: 4.0)
	monkeypatch.setattr(supply, "trim_memory", lambda: None)
	monkeypatch.setattr(stop, "wait", lambda t: stop.set())  # (one pass, then stop)
	s._watch_trainer()
	assert calls == [1, 1]
	# after a battle update: the call sits in the update's end, CUDA only
	from battle_model import train

	source = inspect.getsource(train.train)
	assert 'if device.type == "cuda":  # (deploy 86y' in source and "empty_host_cache()" in source
	monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
	assert not supply.empty_host_cache() and calls == [1, 1]
