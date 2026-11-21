"""A finished campaign game is on disk until the update that trained on it is checkpointed, and a resumed learner drops
the rest (never carried over a restart: the user, 2026-11-20); the battles not trained on yet are saved at the stop and taken back."""

import threading
from types import SimpleNamespace

from battle_model.actors import ActorPool
from campaign_model.learner import CampaignLearner, unspool


def learner(tmp_path):
	spooled = CampaignLearner.__new__(CampaignLearner)
	spooled.spool, spooled.finished, spooled.version, spooled.labeler, spooled.label_futures = tmp_path, [], 0, None, {}
	return spooled


def test_our_own_finished_games_are_never_carried_over_a_restart(tmp_path, capsys):
	# (the user, 2026-11-20: "we should carry it for NK2 games only, not for self play ever") a stop drops the games
	# still waiting for their update; the resumed run trains on none of them and says how many it dropped
	first = learner(tmp_path)
	games = [SimpleNamespace(decisions=[SimpleNamespace(inputs=b"x") for _ in range(n)]) for n in (3, 5, 7)]
	for game in games:
		first._spool_game(game, {"key": len(game.decisions)})
	unspool(games[:1])  # trained on (its update checkpointed)
	(tmp_path / "123-cut.tmp").write_bytes(b"cut off")  # a write cut by the stop
	# the run stops; the next process of it:
	resumed = learner(tmp_path)
	resumed._drop_spool(resume=True)
	assert resumed.finished == [] and resumed.label_futures == {}
	assert not list(tmp_path.glob("*.pkl")) and not list(tmp_path.glob("*.tmp"))
	assert "2 finished games of our own from before the stop dropped" in capsys.readouterr().out
	fresh = learner(tmp_path)  # (a fresh run: the same, silently)
	fresh._spool_game(SimpleNamespace(decisions=[SimpleNamespace(inputs=b"y")]), {"key": 1})
	fresh._drop_spool(resume=False)
	assert not list(tmp_path.glob("*.pkl")) and capsys.readouterr().out == ""


def test_the_battle_buffer_survives_a_stop(tmp_path):
	def pool():
		p = ActorPool.__new__(ActorPool)
		p.lock, p.buffer = threading.Condition(), []
		return p

	before = pool()
	before.buffer = [{"data": [1, 2], "decisions": 2, "source": "real", "version": 4}]
	before.save_buffer(tmp_path / "battle-buffer.pt")
	after = pool()
	after.buffer = [{"data": [3], "decisions": 1, "source": "generated", "version": 5}]
	after.load_buffer(tmp_path / "battle-buffer.pt")
	assert [b["decisions"] for b in after.buffer] == [2, 1]
	assert not (tmp_path / "battle-buffer.pt").exists()


def test_a_waiting_games_inputs_live_on_disk_only(tmp_path):
	from campaign_model.learner import label_source, restore_inputs, strip_inputs

	spooled = learner(tmp_path)
	game = SimpleNamespace(decisions=[SimpleNamespace(inputs=bytes([i]) * 100) for i in range(4)])
	spooled._spool_game(game, {"key": 1})
	assert label_source(game) == game.spool_path  # the labeler reads it from the spool
	strip_inputs(game)
	assert all(d.inputs is None for d in game.decisions)
	assert restore_inputs(game) and [d.inputs for d in game.decisions] == [bytes([i]) * 100 for i in range(4)]
	assert restore_inputs(game)  # (nothing to do the second time)
	unspooled = SimpleNamespace(decisions=[SimpleNamespace(inputs=b"x")])
	strip_inputs(unspooled)  # no spool file: the inputs stay
	assert unspooled.decisions[0].inputs == b"x" and label_source(unspooled) is unspooled


def test_the_cards_cache_is_kept_in_the_critic_and_policy_stages_only(monkeypatch):
	# (e5 for the user, 2026-11-21: the card's memory fixed in stage 2 too) critic_keep_cache keeps the cache after the
	# policy's update (ppo_update's end, the learner's) as after the critic's; the peak's statistics reset either way
	from types import SimpleNamespace

	import torch

	from campaign_model.train import gpu_held, keeps_cache

	assert keeps_cache(SimpleNamespace(critic_keep_cache=True, stage="critic")) and keeps_cache(SimpleNamespace(critic_keep_cache=True, stage="policy"))
	assert not keeps_cache(SimpleNamespace(critic_keep_cache=True, stage="joint")) and not keeps_cache(SimpleNamespace(critic_keep_cache=False, stage="policy"))
	calls = []
	monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 3 * 2**20)
	monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device: calls.append("reset"))
	monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("empty"))
	cuda = SimpleNamespace(type="cuda")
	assert gpu_held(cuda, release=True, empty=False) == 3.0 and calls == ["reset"]
	assert gpu_held(cuda, release=True) == 3.0 and calls == ["reset", "reset", "empty"]
