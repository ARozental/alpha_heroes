"""The critic's NK2 stream (campaign_model/nk2_stream.py; the user, 2026-11-19: "each game should only be used once"):
the slim rule, the history check, every group out of the stream exactly once, a starved buffer's short take, the
held-out fixed from the first games and the same after a restart."""
import dataclasses
import pickle
import random

import numpy as np
import pytest

from campaign_model import constants as c
from campaign_model.nk2_stream import NK2Stream, history_problem, slim
from campaign_model.schema import empty_inputs
from campaign_model.tests.test_critic_store import small_game
from campaign_model.tests.test_model import encoded


def test_slim_keeps_two_decisions_a_player_day_drawn_at_random_in_the_games_order_and_the_ledgers():
	game = small_game(days=6, per_day=5)
	ledgers = dict(game.ledgers)
	kept = slim(game, random.Random(3))
	per_day = {}
	for d in kept.decisions:
		per_day[(d.color, d.day)] = per_day.get((d.color, d.day), 0) + 1
	assert set(per_day.values()) == {2} and len(per_day) == 12
	assert [(d.day, d.color) for d in kept.decisions] == sorted(((d.day, d.color) for d in kept.decisions), key=lambda t: (t[0], ["RED", "BLUE"].index(t[1])))
	assert kept.ledgers == ledgers
	again = slim(small_game(days=6, per_day=5), random.Random(3))
	assert [d.today for d in again.decisions] == [d.today for d in kept.decisions]  # (seeded: the same draw)
	one = slim(small_game(days=3, per_day=1), random.Random(3))
	assert len(one.decisions) == 6  # (a day of one decision keeps it)


def game_with_history(n=30, empty=False, constant_index=False):
	"""A game of n decisions whose inputs carry the decision-history columns: varying (a real game's), every one -1
	(empty), or one constant."""
	x = empty_inputs(n)
	for b in range(n):
		x["g_last_changed"][b] = -1 if empty else b % 2
		x["g_last_type"][b] = -1 if empty else b % 5
		x["g_last_index"][b] = 7 if constant_index else b
		x["g_decisions_today"][b] = b % 9
	game = small_game(days=15, per_day=1)
	game.decisions = [dataclasses.replace(d, inputs=encoded(x, i % n)) for i, d in enumerate(game.decisions[:n])]
	return game


def test_the_history_check_refuses_empty_or_constant_history_and_short_games():
	assert history_problem(game_with_history()) is None
	assert "g_last_changed empty" in history_problem(game_with_history(empty=True))
	assert "g_last_index constant" in history_problem(game_with_history(constant_index=True))
	assert "only" in history_problem(game_with_history(n=10))


def groups_of(key, n, trained=3):
	return [{"game": key, "day": d, "trained": trained, "id": f"{key}/{d}"} for d in range(n)]


def test_every_group_comes_out_exactly_once_and_the_held_out_never():
	stream = NK2Stream(heldout_games=5, heldout_rows=30, floor_games=0, seed=1)
	games = {f"g{i}": groups_of(f"g{i}", 10 + i % 7) for i in range(60)}
	for key, groups in games.items():
		stream.put(key, groups)
	held = {g["id"] for g in stream.heldout}
	assert held and all(g["game"] in {"g0", "g1", "g2", "g3", "g4"} for g in stream.heldout) and sum(g["trained"] for g in stream.heldout) >= 30
	served = []
	while True:
		taken = stream.take(40, keep_floor=False)
		if not taken:
			break
		served += [g["id"] for g in taken]
	buffered = {g["id"] for key, groups in games.items() if key not in {"g0", "g1", "g2", "g3", "g4"} for g in groups}
	assert len(served) == len(set(served))  # (none twice)
	assert set(served) == buffered  # (every one of the buffer's, once)
	assert not set(served) & held and stream.buffer_games() == 0


def test_a_starved_buffer_gives_a_short_take_never_a_repeat():
	stream = NK2Stream(heldout_games=0, floor_games=10, seed=2)  # (no held-out: every game to the buffer)
	for i in range(12):
		stream.put(f"g{i}", groups_of(f"g{i}", 10))
	first = stream.take(10**6)
	assert 0 < len(first) <= 20  # (what leaves 10 games' groups: 2 games' worth)
	reading = stream.reading()
	assert reading["nk2_rows_taken"] == 3 * len(first) and reading["nk2_rows_wanted"] == 10**6 and reading["nk2_buffer_before"] == 12
	assert stream.take(10**6) == []  # (under its floor: nothing, not the same groups again)
	stream.put("g12", groups_of("g12", 10))
	again = stream.take(10**6)
	assert {g["id"] for g in again}.isdisjoint({g["id"] for g in first})


def test_the_held_out_is_fixed_from_the_first_games_saved_and_the_same_after_a_restart(tmp_path):
	path = tmp_path / "nk2_heldout.pkl"
	stream = NK2Stream(heldout_games=3, heldout_rows=12, floor_games=0, heldout_path=path, seed=3)
	for i in range(3):
		stream.put(f"g{i}", groups_of(f"g{i}", 8))
	assert path.exists() and stream.buffer_games() == 0
	stream.put("g3", groups_of("g3", 8))
	assert stream.buffer_games() == 1
	again = NK2Stream(heldout_games=3, heldout_rows=12, floor_games=0, heldout_path=path, seed=99)
	assert [g["id"] for g in again.heldout] == [g["id"] for g in stream.heldout]
	again.put("g4", groups_of("g4", 8))  # (a restart's first game goes to the buffer: the held-out is never drawn again)
	assert again.buffer_games() == 1 and [g["id"] for g in again.heldout] == [g["id"] for g in stream.heldout]
	stream.dropped("g_last_index constant (7)")
	assert stream.reading()["nk2_dropped"] == 1 and stream.reasons_read == ["g_last_index constant (7)"]  # (the line says why, e5 2026-11-20)
	assert stream.reading()["nk2_dropped"] == 0 and stream.reasons_read == []


def nk2_runner(tmp_path, monkeypatch, game, status="stopped at day 56"):
	"""A supply.Runner whose GameRun is a stand-in that ends at once with `game` (and records how it was made)."""
	from types import SimpleNamespace

	from pathlib import Path

	from battle_model import supply
	from battle_model.train import TrainConfig
	from campaign_model import play as campaign_play

	made = {}

	class FakeRun:
		def __init__(self, *args, **kwargs):
			made.update(kwargs, args=args)

		def poll(self, stop=None):
			return True

		def result(self):
			return game, SimpleNamespace(status=status, run_dir=str(tmp_path / "run"))

		def terminate(self):
			pass

	monkeypatch.setattr(campaign_play, "GameRun", FakeRun)
	monkeypatch.setattr(campaign_play, "make_map", lambda seed, players, size, levels, water, cpus="": made.__setitem__("map_cpus", cpus) or ("Maps/alpha_random/nk2-test", None))
	return supply.Runner(TrainConfig(), tmp_path, None, None, None, "w0"), made


def history_game(per_day=3):
	"""Two players, 15 days, per_day decisions each a day, history columns varying: a game that passes the check."""
	x = empty_inputs(8)
	for b in range(8):
		x["g_last_changed"][b], x["g_last_type"][b], x["g_last_index"][b], x["g_decisions_today"][b] = b % 2, b % 5, b, b % 9
	return small_game(days=15, per_day=per_day, inputs=[encoded(x, b) for b in range(8)])


def test_an_nk2_game_is_played_as_teacher_with_our_settings_slimmed_checked_and_yielded(tmp_path, monkeypatch):
	runner, made = nk2_runner(tmp_path, monkeypatch, history_game())
	spec = runner.sample_nk2(random.Random(1), 0, 1)
	assert spec["kind"] == "nk2" and spec["days"] == 56
	items = list(runner.nk2(spec))
	assert [i["kind"] for i in items] == ["nk2"] and items[0]["key"] == spec["key"]
	import socket

	assert items[0]["host"] == socket.gethostname()  # (where it played: the stream's games by machine)
	per_day = {}
	for d in items[0]["game"].decisions:
		per_day[(d.color, d.day)] = per_day.get((d.color, d.day), 0) + 1
	assert set(per_day.values()) == {2}  # (slimmed where it played)
	assert made["teacher"] is True and made["battle_ai"] == "BattleAI"
	settings = dict(made["settings"])
	assert {"ALPHA_MAP_FURTHER_WINDOWS", "ALPHA_MAP_UNSEEN_EXITS", "ALPHA_MAP_NK2_INPUTS"} <= set(settings)  # (its inputs encoded as ours are)


def test_an_nk2_game_failing_the_history_check_or_unfinished_is_a_counted_failure(tmp_path, monkeypatch):
	empty = small_game(days=15, per_day=3, inputs=[encoded(empty_inputs(1), 0)])  # (every history column at its default)
	runner, _ = nk2_runner(tmp_path, monkeypatch, empty)
	items = list(runner.nk2(runner.sample_nk2(random.Random(2), 0, 1)))
	assert len(items) == 1 and items[0]["kind"] == "failed" and items[0]["what"] == "nk2" and items[0]["check"]
	runner, _ = nk2_runner(tmp_path, monkeypatch, history_game(), status="time limit (3600 s)")
	items = list(runner.nk2(runner.sample_nk2(random.Random(3), 0, 1)))
	assert len(items) == 1 and items[0]["kind"] == "failed" and not items[0].get("check")


def test_the_supply_routes_nk2_games_and_their_failures_to_the_learner():
	from collections import Counter
	from types import SimpleNamespace

	from pathlib import Path

	from battle_model import supply

	got = []
	learner = SimpleNamespace(nk2_arrived=lambda item: got.append(("in", item["key"])), nk2_failed=lambda item: got.append(("failed", item["message"])))
	fake = SimpleNamespace(stats=Counter(), campaign=learner, pool=None)
	supply.Supply._route(fake, {"kind": "nk2", "key": "n1", "game": None})
	supply.Supply._route(fake, {"kind": "failed", "what": "nk2", "message": "game n2: the history check: x", "check": True})
	assert got == [("in", "n1"), ("failed", "game n2: the history check: x")] and fake.stats["nk2_games"] == 1


class Recorder:
	def __init__(self):
		self.tags = {}

	def add_scalar(self, tag, value, step=None):
		self.tags.setdefault(tag, []).append((step, value))


def test_a_critic_only_update_trains_the_critic_alone_on_stream_rows_taken_once(tmp_path):
	"""campaign.stage "critic" (e5 for the user, 2026-11-19, stage A): ready when a whole take is above the floor; a step
	trains the critic on the stream's rows (no own rows), reads the fixed held-out, moves no policy weight, saves, writes
	critic_progress.csv and the critic/ and nk2_stream/ charts; the takes never share a group; a starved stream: no step."""
	import copy
	import threading
	from types import SimpleNamespace

	import torch

	from campaign_model.config import CampaignConfig
	from campaign_model.critic import Critic, critic_kwargs, critic_optimizer
	from campaign_model.empire import EmpireConfig
	from campaign_model.learner import CampaignLearner, body_from_policy
	from campaign_model.model import build_model
	from campaign_model.tests.test_critic import SMALL
	from campaign_model.tests.test_model_v2 import rich_inputs
	from campaign_model.train import model_kwargs

	cfg = CampaignConfig(**SMALL, critic_net=True, critic_batch=4, nk2_stream=True, stage="critic", nk2_rows=8, nk2_floor_games=1, nk2_heldout_games=1, nk2_heldout_rows=4, head_scale=True)
	torch.manual_seed(5)
	policy = build_model(model_kwargs(cfg))
	critic = Critic(**critic_kwargs(cfg, model_kwargs(cfg)))
	body_from_policy(critic, policy)
	stream = NK2Stream(1, 4, 1, heldout_path=tmp_path / "nk2_heldout.pkl", seed=1)
	learner = SimpleNamespace(config=cfg, critic=critic, critic_optimizer=critic_optimizer(critic, cfg), model=policy, version=0, device=torch.device("cpu"), model_lock=threading.Lock(),
		out=tmp_path, writer=Recorder(), nk2_stream=stream, nk2_heldout_batch=None, empire=EmpireConfig(), labels=None)
	saved = []
	learner._save = lambda path: saved.append(path.name)
	assert not CampaignLearner.ready(learner)  # (no held-out yet)
	x = rich_inputs(8, seed=5)
	for i in range(4):
		CampaignLearner.nk2_arrived(learner, {"key": f"g{i}", "game": small_game(days=4, inputs=[encoded(x, b) for b in range(8)]), "host": "pc" if i % 2 else "mac"})
	assert dict(learner.nk2_hosts) == {"pc": 2, "mac": 2}
	taken, take = [], stream.take
	stream.take = lambda rows, keep_floor=True: (lambda got: (taken.append({id(g) for g in got}), got)[1])(take(rows, keep_floor))
	p0, c0 = copy.deepcopy(policy.state_dict()), copy.deepcopy(critic.state_dict())
	steps = 0
	while CampaignLearner.ready(learner):
		assert CampaignLearner.step(learner, 0)
		steps += 1
	assert steps == 2 and learner.version == 2 and saved == ["checkpoint_latest.pt"] * 2
	assert not taken[0] & taken[1]  # (no group in two takes)
	assert not CampaignLearner.step(learner, 0)  # (starved: no step, no repeat)
	assert all(torch.equal(v, p0[k]) for k, v in policy.state_dict().items())
	assert any(not torch.equal(v, c0[k]) for k, v in critic.state_dict().items())
	assert learner.head_var is not None
	tags = learner.writer.tags
	assert {"critic/loss_pool", "critic/loss_visible_pool", "critic/loss_pool_heldout", "critic/loss_visible_pool_heldout"} <= set(tags)
	assert {f"critic/fixed_{p}_{h}{s}" for p in ("six", "end") for h in ("", "visible_") for s in ("pool", "pool_heldout")} <= set(tags)  # (the fixed-weight ruler)
	assert not any(t.startswith("critic/") and "own" in t for t in tags)  # (no own rows: no own readings)
	assert "nk2_stream/rows_taken" in tags
	rows = (tmp_path / "critic_progress.csv").read_text().splitlines()
	header = rows[0].split(",")
	assert len(rows) == 3 and header[:3] == ["version", "time", "seconds"]
	last = dict(zip(header, rows[-1].split(",")))
	assert last["version"] == "2" and float(last["critic_rows_pool"]) >= 8 and np.isfinite(float(last["critic_loss_pool_heldout"]))


def test_the_stream_never_parks_while_a_critic_update_waits_and_a_partly_taken_game_counts_as_its_part():
	"""(the smoke of 2026-11-19: at the cap in whole games the rows above the floor were less than a take; the pull parked,
	the learner waited, nothing moved) the buffer in games is its groups over the mean groups a game; in stage "critic" the
	pull is never parked while the learner waits for a whole take."""
	from types import SimpleNamespace

	from campaign_model.config import CampaignConfig
	from campaign_model.learner import CampaignLearner

	cfg = CampaignConfig(stage="critic", critic_net=True, nk2_stream=True, nk2_rows=40, nk2_floor_games=2, nk2_buffer_cap_games=3, nk2_heldout_games=0)
	stream = NK2Stream(heldout_games=0, floor_games=2, seed=3)
	learner = SimpleNamespace(config=cfg, nk2_stream=stream)
	for i in range(3):
		stream.put(f"g{i}", groups_of(f"g{i}", 10))
	assert stream.buffer_size() == 3.0
	assert not CampaignLearner.critic_ready(learner) and CampaignLearner.nk2_room(learner)  # (30 rows above the floor, a take 40: not parked)
	stream.put("g3", groups_of("g3", 10))
	assert CampaignLearner.critic_ready(learner) and not CampaignLearner.nk2_room(learner)  # (a take ready, over the cap: parked)
	taken = stream.take(30)
	assert len(taken) == 10 and stream.buffer_size() == 3.0 and stream.buffer_games() == 4  # (partly taken games: their part)
	joint = SimpleNamespace(config=CampaignConfig(critic_net=True, nk2_stream=True, nk2_buffer_cap_games=3, nk2_heldout_games=0), nk2_stream=stream)
	assert not CampaignLearner.nk2_room(joint)  # (the joint stage takes what is there: parked at the cap)


def test_a_process_trees_memory_is_read_the_same_on_linux_and_macos():
	import os
	import subprocess
	import sys

	from battle_model.supply import tree_rss_gb

	child = subprocess.Popen([sys.executable, "-c", "import time; x = bytearray(80 * 2**20); time.sleep(30)"])
	try:
		import time

		time.sleep(1.5)
		alone, tree = tree_rss_gb(child.pid), tree_rss_gb(os.getpid())
		assert alone is not None and alone > 0.07  # (its 80 MB)
		assert tree >= alone  # (this process and everything under it, the child among them)
	finally:
		child.kill()
	assert tree_rss_gb(10**7) is None  # (no such process)


def test_an_nk2_game_over_its_memory_cap_is_ended_and_counted_with_its_run_kept(tmp_path, monkeypatch):
	"""(joint10, 2026-11-19 14:52: a few NK2 games grew ~4-5 GB each in 90 s and the memory guard stopped the run)"""
	from types import SimpleNamespace

	from pathlib import Path

	from battle_model import supply
	from battle_model.train import TrainConfig
	from campaign_model import play as campaign_play

	ended = []

	class Runaway:
		def __init__(self, *args, **kwargs):
			self.process = SimpleNamespace(pid=4242)
			self.server = SimpleNamespace(records={"t1:ledger#3": b"x" * 2048, "t1:RED:7": b"y" * 4096})

		def poll(self, stop=None):
			return False  # (never ends by itself)

		def result(self):
			return history_game(), SimpleNamespace(status="stopped: the worker is stopping", run_dir=str(tmp_path / "run"))

		def terminate(self):
			ended.append(True)

	monkeypatch.setattr(campaign_play, "GameRun", Runaway)
	monkeypatch.setattr(campaign_play, "make_map", lambda seed, players, size, levels, water, cpus="": ("Maps/alpha_random/nk2-test", None))
	monkeypatch.setattr(supply, "NK2_MEMORY_EVERY", 0.0)
	monkeypatch.setattr(supply, "tree_rss_gb", lambda pid: 5.0 if pid == 4242 else None)
	from battle_model import play as battle_play

	run = tmp_path / "run"
	(run / "logs").mkdir(parents=True)
	(run / "logs" / "VCMI_Client_log.txt").write_text("\n".join(f"client line {i}" for i in range(500)))
	(run / "logs" / "VCMI_Server_log.txt").write_text("server says hello")
	monkeypatch.setattr(campaign_play, "run_dir_of", lambda pid: run)
	monkeypatch.setattr(battle_play, "USER_DIR", tmp_path / "user")
	(tmp_path / "user" / "Maps" / "alpha_random").mkdir(parents=True)
	(tmp_path / "user" / "Maps" / "alpha_random" / "nk2-test.vmap").write_bytes(b"MAP")
	runner = supply.Runner(TrainConfig(), tmp_path, None, None, None, "w0")
	items = list(runner.nk2(runner.sample_nk2(random.Random(4), 0, 1)))
	assert len(items) == 1 and items[0]["kind"] == "failed" and items[0]["what"] == "nk2" and not items[0].get("check")
	assert "over 2 GB of memory (5.0 GB" in items[0]["message"] and str(tmp_path / "run") in items[0]["message"] and ended
	assert items[0]["over_memory"]
	report = (run / "nk2_trip.txt").read_text()
	assert "over 2 GB (5.00 GB)" in report and "seed" in report and "records received: 2 messages" in report and "the newest keys: t1:ledger#3, t1:RED:7" in report
	assert "client line 499" in report and "client line 299" not in report and "server says hello" in report  # (the last 200 lines)
	assert (run / "map.vmap").read_bytes() == b"MAP"  # (the map kept, to replay the game alone)
	from types import SimpleNamespace as NS

	from campaign_model.learner import CampaignLearner

	stream = NK2Stream(heldout_games=0)
	CampaignLearner.nk2_failed(NS(nk2_stream=stream), items[0])
	assert stream.reading()["nk2_over_memory"] == 1


def test_our_own_game_over_its_memory_cap_is_ended_its_records_used_and_its_run_kept(tmp_path, monkeypatch):
	"""(e5, 2026-11-19: the same guard for the campaign kind, stages B-D) campaign.campaign_game_gb (3 GB: joint9's
	clients 0.23 GB on average): over it the game is ended, a failed item says so (its run directory kept, memory_trip.txt
	in it) and its records up to then still come as the game, as any failed game's."""
	from types import SimpleNamespace

	from pathlib import Path

	from battle_model import supply
	from battle_model.train import TrainConfig
	from campaign_model import play as campaign_play

	run = tmp_path / "run"
	(run / "logs").mkdir(parents=True)

	class Runaway:
		def __init__(self, *args, **kwargs):
			self.process, self.started = SimpleNamespace(pid=4343), 0.0
			self.server = SimpleNamespace(records={})

		def poll(self, stop=None):
			return False

		def result(self):
			return SimpleNamespace(done={}, decisions=[]), SimpleNamespace(status="stopped: the worker is stopping", run_dir=str(run))

		def terminate(self):
			pass

	monkeypatch.setattr(campaign_play, "GameRun", Runaway)
	monkeypatch.setattr(campaign_play, "make_map", lambda seed, players, size, levels, water: ("Maps/alpha_random/own-test", None))
	monkeypatch.setattr(campaign_play, "run_dir_of", lambda pid: run)
	monkeypatch.setattr(supply, "NK2_MEMORY_EVERY", 0.0)
	monkeypatch.setattr(supply, "tree_rss_gb", lambda pid: 3.4 if pid == 4343 else None)
	runner = supply.Runner(TrainConfig(), tmp_path, None, "unused.sock", None, "w0")
	runner.records = SimpleNamespace()
	monkeypatch.setattr(runner, "campaign_settings", lambda key, seed: ())
	monkeypatch.setattr(runner, "_battles", lambda key: iter(()))
	spec = {"kind": "campaign", "key": "w0_c0_1", "players": 2, "size": 36, "seed": 7, "days": 28, "map": None}
	items = list(runner.campaign(spec))
	assert [i["kind"] for i in items] == ["failed", "campaign"]
	assert "killed: over 3 GB of memory (3.4 GB)" in items[0]["message"] and items[0]["run_dir"] == str(run)
	assert "over 3 GB (3.40 GB)" in (run / "memory_trip.txt").read_text()


def test_with_the_narrow_row_an_nk2_games_kept_records_are_narrowed_where_it_played_and_their_inputs_unchanged(tmp_path, monkeypatch):
	"""config.nk2_narrow (e5 for the user, 2026-11-20): the yielded game's records are narrow (records.narrow_record), each
	one's inputs those of the record as it came, the records that stayed wide counted (wide_rows); off: as before."""
	import dataclasses

	from campaign_model.records import decode_inputs, is_narrow

	runner, _ = nk2_runner(tmp_path, monkeypatch, history_game())
	spec = runner.sample_nk2(random.Random(1), 0, 1)
	plain = list(runner.nk2(spec))[0]
	assert plain["wide_rows"] == 0 and not any(is_narrow(d) for d in plain["game"].decisions)
	runner, _ = nk2_runner(tmp_path, monkeypatch, history_game())
	runner.config = dataclasses.replace(runner.config, campaign=dataclasses.replace(runner.config.campaign, nk2_narrow=True))
	item = list(runner.nk2(spec))[0]
	assert item["wide_rows"] == 0 and all(is_narrow(d) for d in item["game"].decisions)
	a, b = decode_inputs(plain["game"].decisions), decode_inputs(item["game"].decisions)
	assert all(np.array_equal(a[k], b[k]) for k in a)


def test_a_slots_nk2_client_is_kept_on_its_cpu_when_the_list_is_set(tmp_path, monkeypatch):
	"""config.nk2_client_cpus (e5 for the user, 2026-11-20): the game's environment says ALPHA_CLIENT_CPUS = the CPU it
	claimed when placed here (runner.cpu_slot, a position in the list; never the worker's number: with nk2_remote any
	worker plays here, b1's fix); no claim or an empty list: no such setting (free, as before)."""
	import dataclasses

	from campaign_model.play import cpu_list

	assert cpu_list("2-5,9") == [2, 3, 4, 5, 9] and cpu_list("") == []
	runner, made = nk2_runner(tmp_path, monkeypatch, history_game())
	spec = runner.sample_nk2(random.Random(1), 0, 1)
	list(runner.nk2(spec))
	assert "ALPHA_CLIENT_CPUS" not in dict(made["settings"])
	runner, made = nk2_runner(tmp_path, monkeypatch, history_game())
	runner.config = dataclasses.replace(runner.config, campaign=dataclasses.replace(runner.config.campaign, nk2_client_cpus="2-23"))
	runner.name = "w3"
	runner.cpu_slot = 21
	list(runner.nk2(spec))
	assert dict(made["settings"])["ALPHA_CLIENT_CPUS"] == "23"
	assert made["map_cpus"] == "2-23"  # (the map's generator on the clients' CPUs, never one: it spins forever there)
	runner.cpu_slot = None
	list(runner.nk2(spec))
	assert "ALPHA_CLIENT_CPUS" not in dict(made["settings"])


def test_local_nk2_games_claim_distinct_cpus_and_free_them(monkeypatch):
	"""Games.place claims the first free CPU of campaign.nk2_client_cpus for a game here (shared across the workers),
	release frees it: 30 workers (20 here, 10 remote) never put two local games on one CPU (b1, 2026-11-20)."""
	import multiprocessing
	import types

	from pathlib import Path

	from battle_model import supply

	monkeypatch.setattr(supply, "memory_allows", lambda shared, playing: True)
	shared = supply.Shared(multiprocessing.get_context("spawn"), {"nk2": 20})
	config = types.SimpleNamespace(campaign=types.SimpleNamespace(nk2_client_cpus="2-23", nk2_remote=0))
	workers = []
	for _ in range(30):
		g = supply.Games.__new__(supply.Games)
		g.shared, g.kind, g.config, g.run_dir, g.listener = shared, "nk2", config, Path("/nonexistent"), None
		workers.append(g)
	rng, here = random.Random(0), set()
	for _ in range(5000):
		g = rng.choice(workers)
		if id(g) in here:
			g.release("here", None)
			here.discard(id(g))
		elif g.place() is not None:
			here.add(id(g))
		slots = [w.cpu_slot for w in workers if id(w) in here]
		assert None not in slots and len(slots) == len(set(slots)) and len(slots) <= 20
		assert sum(shared.cpus_held[:22]) == len(slots)


def _carry_stream(tmp_path, games=3, days=4):
	from campaign_model.nk2_stream import NK2Stream

	stream = NK2Stream(heldout_games=0, floor_games=0)
	for g in range(games):
		stream.put(f"nk2-{g}", [{"game": f"nk2-{g}", "day": d, "trained": 2, "rows": [f"nk2-{g}-{d}"]} for d in range(days)])
	return stream


def test_the_nk2_buffer_is_carried_over_a_planned_stop_at_most_once(tmp_path, monkeypatch):
	"""config.nk2_buffer_carry (e5 for the user, 2026-11-20): save_buffer writes the buffer whole, load_buffer takes it
	back into a new stream exactly; the file is claimed (renamed) before it is read, so a second start finds nothing and a
	crash while reading loses the games, never replays them."""
	import pickle as pickle_module

	from campaign_model import nk2_stream as S

	stream = _carry_stream(tmp_path)
	path = tmp_path / S.CARRY_FILE
	assert stream.save_buffer(path, 700) == (3, 12) and path.exists()
	fresh = S.NK2Stream(heldout_games=0, floor_games=0)
	assert fresh.load_buffer(path) == (3, 12, 700)
	assert [g["rows"] for g in fresh.buffer] == [g["rows"] for g in stream.buffer] and fresh.buffer_rows == stream.buffer_rows and dict(fresh.in_buffer) == dict(stream.in_buffer)
	assert not path.exists() and not list(tmp_path.glob("*.read-*"))
	assert S.NK2Stream(heldout_games=0, floor_games=0).load_buffer(path) is None  # (taken once: never again)
	stream.save_buffer(path, 701)
	monkeypatch.setattr(pickle_module, "load", lambda f: (_ for _ in ()).throw(RuntimeError("a crash while reading")))
	crashed = S.NK2Stream(heldout_games=0, floor_games=0)
	with pytest.raises(RuntimeError):
		crashed.load_buffer(path)
	monkeypatch.undo()
	assert not path.exists() and not list(tmp_path.glob("*.read-*")) and not crashed.buffer  # (lost, never replayed)
	assert S.NK2Stream(heldout_games=0, floor_games=0).load_buffer(path) is None


def test_the_carry_writes_only_the_nk2_stream_and_only_at_a_planned_stop_never_our_own_games(tmp_path):
	"""The user (2026-11-20): "we should carry it for NK2 games only, not for self play ever". CampaignLearner.carry_nk2
	writes the NK2 stream's buffer alone, and only after a planned stop (PLANNED_STOP); our own games' spool (finished/),
	the eval games and the held-outs are left as they were; take_carried_nk2 reads it into a resumed run's stream once,
	and a fresh run (or the carry off) deletes it unread."""
	from types import SimpleNamespace

	from campaign_model import nk2_stream as S
	from campaign_model.learner import CampaignLearner

	spool = tmp_path / "finished"
	spool.mkdir()
	(spool / "1-own.pkl").write_bytes(b"our own self-play game")
	(tmp_path / "eval_games.pkl").write_bytes(b"an eval game")
	before = {p.name: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
	me = SimpleNamespace(config=SimpleNamespace(nk2_buffer_carry=True), out=tmp_path, version=700, nk2_stream=_carry_stream(tmp_path), spool=spool,
		finished=[("own game", {})])
	S.PLANNED_STOP.clear()
	CampaignLearner.carry_nk2(me)  # (a crash: no planned stop)
	assert not (tmp_path / S.CARRY_FILE).exists()
	S.PLANNED_STOP.set()
	try:
		CampaignLearner.carry_nk2(me)
	finally:
		S.PLANNED_STOP.clear()
	with open(tmp_path / S.CARRY_FILE, "rb") as f:
		state = pickle.load(f)
	assert {g["game"] for g in state["buffer"]} == {"nk2-0", "nk2-1", "nk2-2"} and set(state["in_buffer"]) == {"nk2-0", "nk2-1", "nk2-2"}
	assert {p.name: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file() and p.name != S.CARRY_FILE} == before  # (nothing else written or changed)
	again = SimpleNamespace(config=SimpleNamespace(nk2_buffer_carry=True), out=tmp_path, nk2_stream=S.NK2Stream(heldout_games=0, floor_games=0))
	CampaignLearner.take_carried_nk2(again, resume=True)
	assert len(again.nk2_stream.buffer) == 12 and not (tmp_path / S.CARRY_FILE).exists()
	assert {p.name: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before  # (the own games' spool untouched by the read too)
	S.PLANNED_STOP.set()
	try:
		CampaignLearner.carry_nk2(me)
	finally:
		S.PLANNED_STOP.clear()
	fresh = SimpleNamespace(config=SimpleNamespace(nk2_buffer_carry=True), out=tmp_path, nk2_stream=S.NK2Stream(heldout_games=0, floor_games=0))
	CampaignLearner.take_carried_nk2(fresh, resume=False)  # (a fresh run: deleted unread)
	assert not fresh.nk2_stream.buffer and not (tmp_path / S.CARRY_FILE).exists()
	assert "nk2" in "nk2_buffer_carry"  # (the setting is named for the NK2 stream: config.py)
	from campaign_model.config import CampaignConfig

	assert CampaignConfig().nk2_buffer_carry is False
