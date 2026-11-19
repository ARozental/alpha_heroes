"""The critic's game-day store (campaign_model/critic_store.py; e5 for the user, 2026-11-18): rivals inside the group at
the rival's last earlier-day row, rival-only rows never in a step, blocks over many games, a pass sees each group once."""
import copy

import pytest
import dataclasses

import numpy as np
import torch

from campaign_model import constants as c
from campaign_model.config import CampaignConfig
from campaign_model.critic_store import CriticStore, assemble, build_store, game_groups, read_block
from campaign_model.learner import privileged_rivals
from campaign_model.records import Game
from campaign_model.tests.test_labels import decision, snapshot

CHANGE = CampaignConfig(share_target="change")


def small_game(days=6, per_day=2, inputs=None):
	"""RED and BLUE, `per_day` turn decisions each a day; their only asset gold."""
	decisions = []
	for day in range(1, days + 1):
		for color in ("RED", "BLUE"):
			for today in range(per_day):
				d = decision(color, day, today)
				if inputs is not None:
					d = dataclasses.replace(d, inputs=inputs[len(decisions) % len(inputs)])
				decisions.append(d)
	return Game(decisions=decisions, ledgers={d: snapshot(d, 1000 + 150 * d, 1000 + 40 * d) for d in range(1, days + 4)}, days=days)


def test_a_groups_rivals_are_inside_it_at_the_rivals_last_earlier_day_row():
	game = small_game()
	full = privileged_rivals(game, np.ones(len(game.decisions), dtype=bool), 0)
	groups = game_groups(game, "g", CHANGE, rng=np.random.default_rng(1))
	assert [g["day"] for g in groups] == list(range(1, 7))
	index = {id(d): i for i, d in enumerate(game.decisions)}
	for g in groups:
		assert g["trained"] == 2 and {d.color for d in g["rows"][: g["trained"]]} == {"RED", "BLUE"}
		for k in range(g["trained"]):
			i = index[id(g["rows"][k])]
			for slot, r in enumerate(g["rivals"][k]):
				want = full["rivals"][i, slot]
				if want < 0:
					assert r == -1
				else:
					assert r >= g["trained"] and g["rows"][r] is game.decisions[want] and g["rows"][r].day < g["day"]


def test_rival_only_rows_never_reach_a_step():
	from campaign_model.critic import Critic, critic_kwargs, critic_optimizer
	from campaign_model.model import build_model
	from campaign_model.tests.test_critic import SMALL, _update_setup
	from campaign_model.tests.test_model import encoded
	from campaign_model.tests.test_model_v2 import rich_inputs
	from campaign_model.train import model_kwargs, ppo_update

	cfg, policy, critic, decisions, targets, decode, none = _update_setup(seed=31)
	x = rich_inputs(8, seed=31)
	game = small_game(inputs=[encoded(x, b) for b in range(8)])
	pool = assemble(game_groups(game, "g", CHANGE, rng=np.random.default_rng(2)))
	assert len(pool["train"]) < len(pool["decisions"])
	rival_only = np.setdiff1d(np.arange(len(pool["decisions"])), pool["train"])
	filled = copy.deepcopy({k: v for k, v in pool.items() if k != "decisions"})
	filled["decisions"] = pool["decisions"]
	filled["targets"][rival_only] = 0.9  # (were a rival-only row stepped on, this would move the critic)
	filled["end"][rival_only] = 0.9
	results = []
	for sample in (pool, filled):
		torch.manual_seed(9)
		np.random.seed(9)
		pol, crt = copy.deepcopy(policy), copy.deepcopy(critic)
		crit = {"module": crt, "optimizer": critic_optimizer(crt, cfg), "rows": np.array([0, 3, 5], dtype=np.int64), **none, "pool": sample}
		metrics, _ = ppo_update(pol, torch.optim.Adam(pol.parameters(), lr=1e-3), decisions, targets, None, cfg, decode=decode, advantages=np.linspace(-1, 1, len(decisions)).astype(np.float32), critic=crit)
		results.append((crt, metrics))
	assert results[0][1]["critic_rows_pool"] == len(pool["train"])
	for (name, a), (_, b) in zip(results[0][0].named_parameters(), results[1][0].named_parameters()):
		assert torch.equal(a, b), name


def test_a_block_spans_many_games_and_a_pass_hands_out_every_group_once(tmp_path):
	games = [(f"g{i}", small_game(days=3, per_day=2)) for i in range(300)]
	size = build_store(games, tmp_path, CHANGE, blocks=2, seed=4)
	assert size["games"] == 300 and size["game_days"] == 900 and size["trained_rows"] == 1800
	for path in sorted(tmp_path.glob("block_*.pkl")):
		assert len({g["game"] for g in read_block(path)}) >= 100
	store = CriticStore(tmp_path, seed=5)
	taken, takes = [], 0
	while len(taken) < size["game_days"]:  # (a pass: the first game_days groups handed out, from a random first block)
		taken += store.take(120)
		takes += 1
	one_pass = [(g["game"], g["day"]) for g in taken[: size["game_days"]]]
	assert len(set(one_pass)) == len(one_pass) == size["game_days"]
	assert sum(g["trained"] for g in taken[: size["game_days"]]) == size["trained_rows"]
	assert takes >= 8  # (whole groups to each take's quota, the rest of a block opening the next)


def test_the_learner_takes_game_days_to_its_share_and_refuses_a_store_of_another_empire(tmp_path):
	import dataclasses
	from types import SimpleNamespace

	from campaign_model.critic_store import heldout_block
	from campaign_model.empire import EmpireConfig
	from campaign_model.learner import CampaignLearner, store_empire_matches

	games = [(f"g{i}", small_game(days=4)) for i in range(40)]
	build_store(games, tmp_path, CHANGE, blocks=3, seed=6)
	heldout_block(games[:5], tmp_path / "heldout.pkl", CHANGE, rows=12, seed=7)
	meta = {"empire": dataclasses.asdict(EmpireConfig())}
	learner = SimpleNamespace(
		critic=None, critic_optimizer=None, config=CampaignConfig(critic_pool_share=0.8), critic_pool_files=[],
		critic_store=CriticStore(tmp_path, seed=8), critic_store_heldout=assemble(read_block(tmp_path / "heldout.pkl")), critic_store_meta=meta, empire=EmpireConfig(),
	)
	parts = [{"rivals": np.full((10, 3), -1), "present": np.zeros((10, 3), np.float32), "share_logit": np.zeros(10, np.float32)}]
	batch = CampaignLearner._critic_batch(learner, parts, list(range(10)))
	assert len(batch["pool"]["train"]) >= 40 and batch["pool_heldout"] is learner.critic_store_heldout
	assert store_empire_matches(meta, EmpireConfig()) and not store_empire_matches(meta, dataclasses.replace(EmpireConfig(), no_town_factor=0.3))
	learner.empire = dataclasses.replace(EmpireConfig(), no_town_factor=0.3)
	batch = CampaignLearner._critic_batch(learner, parts, list(range(10)))
	assert batch["pool"] is None and batch["pool_heldout"] is None


def test_own_replay_groups_keep_two_choices_and_a_use_draws_one_with_its_rivals():
	from campaign_model.critic_store import choose

	game = small_game(days=5, per_day=3)
	groups = game_groups(game, "own", CHANGE, rng=np.random.default_rng(3), keep=2)
	full = privileged_rivals(game, np.ones(len(game.decisions), dtype=bool), 0)
	index = {id(d): i for i, d in enumerate(game.decisions)}
	seen = set()
	for g in groups:
		assert g["trained"] == 4 and [len(c) for c in g["choices"]] == [2, 2]
		for draw in range(6):
			one = choose(g, np.random.default_rng(draw))
			assert one["trained"] == 2 and {d.color for d in one["rows"][:2]} == {"RED", "BLUE"}
			for k in range(2):
				i = index[id(one["rows"][k])]
				seen.add(i)
				for slot, r in enumerate(one["rivals"][k]):
					want = full["rivals"][i, slot]
					assert (r == -1) if want < 0 else (one["rows"][r] is game.decisions[want])
	assert len(seen) > 10  # (both choices of a player-day met over the draws)


def test_v_end_labels_follow_end_labels_real_at_the_cap_none_at_a_time_limit():
	"""(e5's correction, 2026-11-18) a game that reached its day cap: its rows carry their share at the cap; a game
	stopped by the time limit before its cap: no V_end label."""
	capped = small_game(days=4)
	capped.days = 4
	stopped = small_game(days=4)
	stopped.days = 30
	for game, labelled in ((capped, True), (stopped, False)):
		for g in game_groups(game, "g", CHANGE, rng=np.random.default_rng(5), keep=2):
			assert bool(np.all(np.isfinite(g["end"]))) == labelled


def test_incoming_games_become_a_fresh_block_and_retire_the_oldest_never_the_held_out(tmp_path):
	import pickle

	from campaign_model.critic_store import heldout_block, ingest_incoming

	store, incoming = tmp_path / "store", tmp_path / "incoming"
	games = [(f"g{i}", small_game(days=3)) for i in range(30)]
	build_store(games, store, CHANGE, blocks=3, seed=9)
	heldout_block(games[:3], store / "heldout.pkl", CHANGE, rows=6, seed=10)
	before = sorted(p.name for p in store.glob("block_*.pkl"))
	assert ingest_incoming(incoming, store, CHANGE) == {"games": 0}  # (nothing in: nothing done, no wait)
	incoming.mkdir()
	for i in range(12):
		with open(incoming / f"slim_new{i}.pkl", "wb") as f:
			pickle.dump(small_game(days=3), f)
	done = ingest_incoming(incoming, store, CHANGE, rng=np.random.default_rng(11), fresh_heldout=False)
	after = sorted(p.name for p in store.glob("block_*.pkl"))
	assert done["games"] == 12 and done["game_days"] == 36 and f"block_{done['block']:05d}.pkl" in after
	assert done["retired"] and all(r in before for r in done["retired"]) and done["retired"][0] == before[0]
	assert (store / "heldout.pkl").exists() and not list(incoming.glob("slim_*.pkl"))
	fresh = read_block(store / f"block_{done['block']:05d}.pkl")
	assert {g["game"] for g in fresh} == {f"slim_new{i}" for i in range(12)}


def test_the_intake_keeps_the_store_at_its_builds_game_days_whatever_the_blocks_sizes(tmp_path):
	"""(b1, 2026-11-19) The intake retired whole blocks until it had freed what came in, so the store only shrank (joint9:
	42,166 game-days to ~4,500 in 2 blocks by v70). 30 intakes of uneven size (e5's test) now leave it at its build's
	size or above it by less than one block, every time, the sizes file matching the blocks."""
	import json
	import pickle

	from campaign_model.critic_store import SIZES_FILE, ingest_incoming

	store, incoming = tmp_path / "store", tmp_path / "incoming"
	size = build_store([(f"g{i}", small_game(days=3)) for i in range(30)], store, CHANGE, blocks=3, seed=9)
	(store / "meta.json").write_text(json.dumps({"train": size}))
	target = size["game_days"]
	incoming.mkdir()
	rng, k = np.random.default_rng(5), 0
	for _ in range(30):
		for _ in range(int(rng.integers(1, 31))):  # (3 to 90 game-days an intake, against the built blocks' ~30)
			with open(incoming / f"slim_n{k}.pkl", "wb") as f:
				pickle.dump(small_game(days=3), f)
			k += 1
		done = ingest_incoming(incoming, store, CHANGE, rng=np.random.default_rng(k), fresh_heldout=False)
		blocks = sorted(store.glob("block_*.pkl"))
		counted = {b.name: len(read_block(b)) for b in blocks}
		total = sum(counted.values())
		assert done["store_game_days"] == total and done["store_blocks"] == len(blocks)
		assert total >= target  # (never ratcheted under the build's size)
		assert total - counted[blocks[0].name] < target or len(blocks) <= 2  # (within one block of it: no old block kept it could spare)
		assert json.loads((store / SIZES_FILE).read_text()) == counted


def test_the_own_replay_keeps_the_newest_updates_and_the_store_reads_new_blocks(tmp_path):
	from campaign_model.critic_store import add_own_block

	for version in range(1, 14):
		add_own_block(tmp_path, [(f"v{version}g{i}", small_game(days=3)) for i in range(3)], version, CHANGE, rng=np.random.default_rng(version), keep_updates=10)
	names = sorted(p.name for p in tmp_path.glob("block_*.pkl"))
	assert names == [f"block_{v:06d}.pkl" for v in range(4, 14)]
	store = CriticStore(tmp_path, seed=1)
	taken = assemble(store.take(40), rng=np.random.default_rng(2))
	assert len(taken["train"]) >= 40 and len({d.day for d in taken["decisions"]}) >= 2
	add_own_block(tmp_path, [("v14g0", small_game(days=3))], 14, CHANGE, rng=np.random.default_rng(14), keep_updates=10)
	games = set()
	for _ in range(30):
		games |= {g["game"] for g in store.take(40)}
	assert "v14g0" in games


def test_with_a_replay_the_critics_own_steps_take_its_rows_and_the_policy_is_untouched():
	from campaign_model.critic import critic_optimizer
	from campaign_model.tests.test_critic import _update_setup
	from campaign_model.tests.test_model import encoded
	from campaign_model.tests.test_model_v2 import rich_inputs
	from campaign_model.train import ppo_update

	cfg, policy, critic, decisions, targets, decode, none = _update_setup(seed=41)
	x = rich_inputs(8, seed=41)
	replay = assemble(game_groups(small_game(inputs=[encoded(x, b) for b in range(8)]), "own", CHANGE, rng=np.random.default_rng(1), keep=2), rng=np.random.default_rng(2))
	results = []
	for sample in (None, replay):
		torch.manual_seed(9)
		np.random.seed(9)
		pol, crt = copy.deepcopy(policy), copy.deepcopy(critic)
		crit = {"module": crt, "optimizer": critic_optimizer(crt, cfg), "rows": np.array([0, 3, 5], dtype=np.int64), **none, "pool": None, "replay": sample}
		metrics, _ = ppo_update(pol, torch.optim.Adam(pol.parameters(), lr=1e-3), decisions, targets, None, cfg, decode=decode, advantages=np.linspace(-1, 1, len(decisions)).astype(np.float32), critic=crit)
		results.append((pol, crt, metrics))
	assert "critic_rows_own_replay" not in results[0][2] and results[1][2]["critic_rows_own_replay"] == len(replay["train"])
	assert np.isfinite(results[1][2]["link_loss"]) and results[1][2]["link_loss"] == pytest.approx(results[0][2]["link_loss"])
	for (name, a), (_, b) in zip(results[0][0].named_parameters(), results[1][0].named_parameters()):
		assert torch.equal(a, b), name  # (the replay reaches the critic alone)
	assert any(not torch.equal(a, b) for a, b in zip(results[0][1].parameters(), results[1][1].parameters()))


def test_the_learner_writes_replay_blocks_uses_them_from_the_second_and_takes_in_nk2_games(tmp_path):
	import pickle
	from types import SimpleNamespace

	from campaign_model.empire import EmpireConfig
	from campaign_model.learner import CampaignLearner, critic_replay_store, feed_critic_replay, feed_critic_store

	replay_dir, store_dir, incoming = tmp_path / "replay", tmp_path / "store", tmp_path / "in"
	build_store([(f"g{i}", small_game(days=3)) for i in range(20)], store_dir, CHANGE, blocks=2, seed=3)
	config = CampaignConfig(share_target="change", critic_replay=str(replay_dir), critic_incoming=str(incoming), critic_store=str(store_dir), critic_pool_share=0.5)
	learner = SimpleNamespace(config=config, critic=object(), critic_optimizer=None, version=7, empire=EmpireConfig(), labels=None, critic_pool_files=[], critic_store=CriticStore(store_dir, seed=4), critic_store_heldout=None, critic_store_meta={"empire": __import__("dataclasses").asdict(EmpireConfig())})
	assert feed_critic_replay(learner, [small_game(days=3) for _ in range(4)])["game_days"] == 12
	assert critic_replay_store(learner) is None  # (one block: this update's own rows, as without it)
	learner.version = 8
	feed_critic_replay(learner, [small_game(days=3) for _ in range(4)])
	assert critic_replay_store(learner) is not None
	parts = [{"rivals": np.full((10, 3), -1), "present": np.zeros((10, 3), np.float32), "share_logit": np.zeros(10, np.float32)}]
	batch = CampaignLearner._critic_batch(learner, parts, list(range(10)))
	assert len(batch["replay"]["train"]) >= 10 and len(batch["pool"]["train"]) >= 10
	incoming.mkdir()
	for i in range(3):
		with open(incoming / f"slim_n{i}.pkl", "wb") as f:
			pickle.dump(small_game(days=3), f)
	done = feed_critic_store(learner)
	assert done["games"] == 3 and not list(incoming.glob("*.pkl"))
	assert feed_critic_store(learner) == {"games": 0}


def test_a_fresh_block_of_few_games_is_mixed_with_the_others_in_every_take(tmp_path):
	"""(9i, 2026-11-18: a fresh NK2 block held 61 games' 3,117 game-days; read alone it was an update's sample)"""
	from campaign_model.critic_store import STORE_MIX_BLOCKS, write_block

	build_store([(f"g{i}", small_game(days=3)) for i in range(240)], tmp_path, CHANGE, blocks=6, seed=12)
	fresh = []
	for i in range(4):  # (4 long games: one block's worth of game-days from 4 games)
		fresh += game_groups(small_game(days=30), f"fresh{i}", CHANGE, rng=np.random.default_rng(i))
	write_block(tmp_path / "block_00099.pkl", fresh)
	store = CriticStore(tmp_path, seed=13)
	for _ in range(40):
		groups = store.take(60)
		share = sum(g["game"].startswith("fresh") for g in groups) / len(groups)
		assert share < 2.0 / STORE_MIX_BLOCKS + 0.2, share  # (never one block's games alone)
	taken = []
	store = CriticStore(tmp_path, seed=14)
	while store.passes == 0:
		taken += [(g["game"], g["day"]) for g in store.take(30)]
	assert len(set(taken)) == len(taken)  # (a pass: no game-day twice)


def test_the_replay_rings_length_is_a_setting(monkeypatch, tmp_path):
	"""(e5, 2026-11-18: if too few own games fitted harder cause the spikes, the ring grows to ~40 updates) config.
	critic_replay_updates reaches add_own_block's keep_updates; 10 by default."""
	from types import SimpleNamespace

	import campaign_model.critic_store as store
	from campaign_model.config import CampaignConfig
	from campaign_model.learner import feed_critic_replay

	seen = []
	monkeypatch.setattr(store, "add_own_block", lambda *a, keep_updates, **k: seen.append(keep_updates) or {"games": 1, "game_days": 1, "blocks": 1})
	for config, want in ((CampaignConfig(critic_replay=str(tmp_path)), 10), (CampaignConfig(critic_replay=str(tmp_path), critic_replay_updates=40), 40)):
		feed_critic_replay(SimpleNamespace(config=config, critic=object(), version=7, empire=None), [object()])
		assert seen[-1] == want


def test_every_tenth_arriving_game_is_set_aside_until_the_fresh_held_out_is_written_once(tmp_path, monkeypatch):
	"""(e5 for the user, 2026-11-18) the fresh NK2 games' held-out: every 10th arriving game by an arrival count kept
	across intakes (names repeat), never in a training block; at FRESH_HELDOUT_ROWS trained rows it is written ONCE as
	heldout_fresh.pkl, and nothing is set aside after."""
	import pickle

	import campaign_model.critic_store as cs

	per = sum(g["trained"] for g in cs.game_groups(small_game(days=3), "x", CHANGE, rng=np.random.default_rng(0)))
	monkeypatch.setattr(cs, "FRESH_HELDOUT_ROWS", 2 * per + 1)  # (written at the 3rd game set aside)
	store, incoming = tmp_path / "store", tmp_path / "incoming"
	build_store([(f"g{i}", small_game(days=3)) for i in range(30)], store, CHANGE, blocks=3, seed=9)
	incoming.mkdir()
	trained_names, written_at = set(), None
	for intake in range(4):  # (12 games an intake, the same names each time: 48 arrivals)
		for i in range(12):
			with open(incoming / f"slim_{i:03d}.pkl", "wb") as f:
				pickle.dump(small_game(days=3), f)
		done = cs.ingest_incoming(incoming, store, CHANGE, rng=np.random.default_rng(intake))
		block = read_block(store / f"block_{done['block']:05d}.pkl")
		trained_names |= {(intake, g["game"]) for g in block}
		if done["heldout_fresh_written"]:
			written_at = intake
	# arrivals 10, 20, 30 set aside (intake 0: the 10th; 1: the 8th; 2: the 6th), written at the third
	assert written_at == 2
	assert (0, "slim_009") not in trained_names and (1, "slim_007") not in trained_names and (2, "slim_005") not in trained_names
	assert (3, "slim_003") in trained_names and (3, "slim_009") in trained_names  # (after it is written: nothing set aside)
	held = read_block(store / "heldout_fresh.pkl")
	assert sum(g["trained"] for g in held) >= 2 * per + 1 and not (store / "heldout_fresh_pending.pkl").exists()
	assert not list(store.glob("block_*fresh*"))  # (never a training block: CriticStore's glob does not see it)


def test_the_learner_reads_the_fresh_held_out_once_the_intake_writes_it(tmp_path, monkeypatch):
	"""(e5 for the user, 2026-11-18) feed_critic_store: the intake's heldout_fresh_written: the block read at once,
	every update's batch carries it from then on (learner.critic_store_heldout_fresh)."""
	from types import SimpleNamespace

	import campaign_model.critic_store as cs
	from campaign_model.config import CampaignConfig
	from campaign_model.learner import feed_critic_store

	store = tmp_path / "store"
	store.mkdir()
	groups = cs.game_groups(small_game(days=3), "slim_1", CHANGE, rng=np.random.default_rng(0))
	cs.write_block(store / "heldout_fresh.pkl", groups)
	monkeypatch.setattr(cs, "ingest_incoming", lambda *a, **k: {"games": 5, "game_days": 15, "block": 40, "retired": [], "heldout_fresh_set_aside": 1, "heldout_fresh_written": True})
	one = SimpleNamespace(config=CampaignConfig(critic_incoming=str(tmp_path / "in"), critic_store=str(store)), critic_store=object(), empire=None)
	feed_critic_store(one)
	assert one.critic_store_heldout_fresh is not None and len(one.critic_store_heldout_fresh["decisions"]) >= len(groups)
