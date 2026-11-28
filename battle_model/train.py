"""Training loop: play battles against a fixed opponent, learn from them with PPO (or from a search, search_simulations), repeat.

	.venv/bin/python -m battle_model.train [--epochs N] [--run NAME] [--resume] [--set games_per_side=8 ppo.entropy_weight=0.02 ...]
	.venv/bin/python -m battle_model.train --follow NAME   # mirror a running run's progress.csv into TensorBoard
	.venv/bin/tensorboard --logdir runtime/train            # then open http://localhost:6006

Each epoch:
  1. the model, exported to ONNX, plays the epoch's battles in VCMI on the CPU (C++ battle AI), in a background
     thread (Producer) while the previous epoch trains: playing and training overlap (prefetch),
  2. play games_per_side battles per scenario side, all in parallel (we attack with sides[0], we defend
     with sides[1]), with VCMI's seed fixed per side, so only our own (sampled) choices differ between
     the battles of a side and between epochs. With opponent=self (self-play) our model plays both sides
     of games_per_side battles, half with each side's seed, and learns from both sides' records,
  3. turn the records into training examples (data.py) and update the model with PPO (losses.py), on the GPU
     when there is one (device),
  4. log both battles' rewards and outcomes to <run dir>/progress.csv and TensorBoard
     (<run dir>/tensorboard/<start time>: one folder per start, so a restarted run never mixes with old
     data a running TensorBoard still holds in memory). The records only ever exist in memory
     (play.RecordServer); keep_records also writes them to <run dir>/records for debugging.
  5. every eval_every epochs (and before the first), an eval round, not trained on: greedy battles (the most
     likely action, no sampling) against eval_opponent (BattleAI), one per side on each of eval_seeds fixed
     random VCMI seeds (the same in every round and every run). Next to each, the eval opponent's own result
     on the same seed and side (it plays both sides, once per run): vs_baseline = our reward minus its
     reward, seed by seed, the fairest measure of strength (the scenario favours the attacker: BattleAI
     never wins its defence against itself). Logged to <run dir>/eval.csv and under eval/ in TensorBoard.

Rewards are logged on the -1..1 scale (reward.to_scale: -1 = worst possible, +1 = best possible), the
raw reward next to them.

Warning signs, logged every epoch. The lr 3e-4 run learned to win the attack, then forgot it; these
showed it coming:
  signal_ratio     median |m| / sqrt(v) in Adam's state: near 0 the recent gradients cancel out, and
                   Adam's normalised steps are mostly noise. It halved around each collapse.
  weight_change    how far the weights moved this epoch. Adam keeps it ~constant even when nothing is
                   left to learn: that drift is what forgets.
  approx_kl, clip_fraction   how far each epoch's update moved the policy (PPO's usual checks)
  advantage_std, value_error per side: how much there is to learn, how wrong V is

The first test: the untrained model should lose in epoch 1, and the model should overfit this fixed
scenario and win by epoch 1000. If it needs more, something is probably wrong. Nothing here may depend
on the seeds being fixed: the same training has to work on real, ever-different battles.
"""
import argparse
import copy
import functools
import itertools
import csv
import json
import os
import random
import shutil
import threading
import time
from collections import Counter, deque
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from campaign_model.config import CampaignConfig

from . import generator, play, rules
from .data import collate, credit_check, length_weight, make_dataloader, summarize, widened  # noqa: F401 (make_dataloader: the Producer's path)
from .distributions import log_prob
from .export import export, verify
from .device import sync, use_fused
from .optim import SignalShare, calibrated_clips, clip_gradients, clip_settings, moments_by_name, signal_fraction, stale_clips
from .losses import FORESIGHT_PARTS, AdvantageConfig, PPOConfig, foresight_loss, ppo_loss, search_loss, value_excess, weighted_mean
from .constants import N_ACTION_TYPES, ActionType
from .model import VALUE_PRIOR_GAIN, VALUE_PRIOR_KINDS, VALUE_PRIOR_STEP, build_model
from .trace import trace
from .reward import Outcome, RewardConfig, to_scale

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class TrainConfig:
	scenario: str = str(ROOT / "battle_model" / "scenarios" / "castle_vs_inferno.json")
	# Random battles instead of `scenario`: every training battle is a new one drawn by battle_model/generator.py, and
	# the eval battles are a fixed set of eval_scenarios generated two-sided battles (hero vs hero, sieges), each
	# played from both sides by us and by the eval opponent (the eval opponent's own results: eval_baseline)
	generator: bool = False
	eval_scenarios: int = 10
	eval_neutral_scenarios: int = 0  # generator evals: also this many battles against wandering monsters, from both sides
	eval_hard_scenarios: int = 8  # generator evals: also this many hard cases (generator.HARD_KINDS in turn), both sides
	eval_real_scenarios: int = 0  # generator evals: also the first this many battles of real games (REAL_EVAL), both sides
	eval_castle_seeds: int = 0  # generator evals: also castle_vs_inferno (`scenario`) on this many EVAL_SEEDS: regressions
	eval_extra_opponents: tuple = ("MMAI",)  # also evaluated against these (eval_<name>.csv, TensorBoard eval_<name>/)
	eval_workers: int = 12  # battle processes of an eval (play_eval; with actors the learner and the actors go on meanwhile)
	# Training in updates from many battles at once (actors.py, supply.py) instead of epochs of games_per_side battles:
	# an "epoch" is then one update of decisions_per_update decisions, taken from the actors' buffer
	actors: bool = False
	generated_actors: int = 10  # generated battles played at once here, at most: this machine's ceiling (supply.py; the loader's workers)
	# How far the games run ahead of the learners, in updates' worth of decisions (supply.py): generated battles waiting,
	# campaign games finished and in flight. 2: a worker never idles through one update, and nothing older waits
	ahead: float = 2.0
	# Loader workers kept for other machines' game slots (worker.py --slots; remote_port): each plays a remote game at a
	# time once this machine's games are at their ceiling. 0: this machine's games only
	remote_slots: int = 0
	real_games: int = 0  # (real_games.py, unused since 2026-10-30: training against the game's AI is out)
	real_share: float = 0.5
	# fixed_mix: each update's share of campaign battles is real_share, the rest generated (league: self-play, past
	# versions), and neither fills the other's share until it has been short FILL_AFTER (actors.py); the generated
	# actors play only their share. Off: the generated fill what the campaign leaves short (the learner never waits)
	fixed_mix: bool = False
	real_keep: float = 1.0  # the share of the campaign games' battles the battle learner gets (the rest skipped in supply._battles, before prepare)
	game_share: float = 0.125  # at most this share of an update from any one game
	max_record_age: int = 3  # model versions: older records are dropped
	buffer_decisions: int = 16000  # at most this many decisions wait in the buffer (the oldest go first)
	decisions_per_update: int = 3200  # ~60 battles: each gradient over many outcomes (800, ~15 battles, was the noisy v14-11h)
	# Each side's decisions trained on, drawn at random once its credit is known (supply.prepare); 0: all of them. A
	# battle's decisions share its outcome, so it is one sample, not ~50: k a side (both sides of a self-play battle,
	# the winner's and the loser's) makes an update's decisions as many outcomes (the user, 2026-10-31: "only taking one
	# example from every battle ... battles are much cheaper than campaigns"), at ~50/k times the battles an update
	examples_per_battle: int = 0
	# A battle counts as at most ~this many decisions (data.length_weight: each decision's weight x 1 / (1 + (n - 1) /
	# scale), n its battle's decisions trained on; e5, 2026-11-10: by decision count an update's gradient rested on ~4
	# games for the value, ~14 for the policy, long stand-offs holding most of it). 0: off. The planned value 30
	battle_length_scale: float = 0.0
	signal_share: bool = True  # the honest signal reading (optim.SignalShare), a diagnostic
	# Time instead of epochs: stop after run_hours (0: after `epochs`), the linear learning rate following the time;
	# an eval every eval_minutes (0: every eval_every epochs); the rate ends at lr_final_fraction of learning_rate
	run_hours: float = 0.0
	eval_minutes: float = 0.0
	lr_final_fraction: float = 0.0
	# Generated battles: our current model against itself, against a past version of itself (a self-play blind spot that
	# only the current version shares cannot last), and against a fixed AI (league_ais; none: we train against ourselves)
	league: tuple = (0.85, 0.15, 0.0)
	league_ais: tuple = ("BattleAI",)
	inference: str = "server"  # actors: "server" (one process runs the model for every game, live weights) or "onnx" (actors.py)
	inference_device: str = "auto"  # the server's: "auto" = CUDA if there is one, else the CPU; or e.g. "cpu", "cuda"
	inference_threads: int = 1  # each server process's torch threads on the CPU (more threads barely help at small batches)
	inference_processes: int = 0  # server processes; 0: one on a GPU, a fifth of the cores on the CPU
	# The server's batch wait (inference.BATCH_WAIT): milliseconds a batch waits for more requests after its first. On a
	# Windows GPU beside the trainer, 10-15 cut the trainer's loss to it from 54% to ~40% of its steps (2026-10-30)
	inference_batch_wait_ms: float = 0.0
	# The trainer's float32 matmuls on CUDA as TF32 (10-bit mantissa, fp32 accumulation: ~1e-3 relative error, under the
	# updates' gradient noise and the value heads' spread of ~0.03); torch's default is full fp32
	tf32: bool = False
	# The share of the GPU's memory this process may hold (torch.cuda.set_per_process_memory_fraction; 0: no cap). On a
	# Windows GPU the driver never fails an allocation past the card: it spills to the machine's RAM and the GPU crawls
	# (2026-11-01: 31.2 GB on the 5090 and 7.9 GB spilled, a ~7-minute campaign update not done in 30). Under a cap
	# the allocator frees its cached blocks and retries before it fails, so the cache gives memory back instead of
	# growing past the card, and only a real shortage shows up, as an out-of-memory error
	cuda_memory_fraction: float = 0.0
	# Inference served by other machines instead of a server here: "battle=tcp:host:port,...;campaign=tcp:host:port,..."
	# (a worker's --local --serve: its servers get this run's weights from the hub, remote.py). Every game here asks them;
	# no GPU process but the trainer's (inference.ModelStore). Empty: a server process here
	inference_endpoints: str = ""
	# Workers on other machines (remote.py, worker.py): they connect to this port (0: none), play with this machine's
	# inference servers over the network and send their records here; remote_token: their shared secret (empty: the
	# file runtime/remote-token, made here on the first run)
	remote_port: int = 0
	remote_token: str = ""
	run: str = "castle_vs_inferno"
	epochs: int = 1000
	opponent: str = "BattleAI"  # who we train against; "self" (play.SELF_PLAY): our model on both sides, learning from both
	ai: str = "AlphaBattleAI"  # play.Game.ai
	eval_every: int = 10  # epochs between eval rounds against eval_opponent; 0 = none
	eval_opponent: str = "BattleAI"
	eval_seeds: int = 16  # greedy eval battles per side, each on its own fixed random seed (EVAL_SEEDS)
	game_seeds: tuple = (1, 2)  # VCMI seed of the attack battles and of the defence battles: fixed, so the test is about learning, not luck
	games_per_side: int = 8  # battles per side per epoch, played in parallel; 1 (~40 decisions an update) was far too noisy
	# Give every battle its own random VCMI seed instead of game_seeds (dice, obstacles and the opponent's
	# choices differ): learning a strategy rather than one battle.
	random_seeds: bool = False
	learning_rate: float = 1e-4  # Adam; 3e-4 (the usual PPO default) learned and then forgot this scenario
	# Adam's second-moment decay: 0.999 averages ~1,000 steps' squared gradients. With few large steps (accumulate) that is
	# hours, and the scale of each weight's step lags the gradients' (2026-10-31, the battle model's 3-6 steps an update:
	# 0.99, ~100 steps). Set again after a checkpoint's optimizer is loaded (its saved betas would win)
	adam_beta2: float = 0.999
	lr_schedule: str = "constant"  # "linear": decay to 0 at the last epoch, as standard PPO does; Adam's steps stay ~lr even when the gradients are only noise
	ppo_passes: int = 2  # optimisation passes over each epoch's decisions; PPO reuses its data a few times
	batch_size: int = 256  # minibatch of decisions: on the GPU 1.15 ms a decision at 512, 1.8 at 64 (2026-10-26)
	# Minibatches an optimizer step averages its gradient over (accumulated: the GPU holds one minibatch at a time). The
	# battle model's steps of 256 decisions were mostly noise once it played well (signal_ratio ~0.12 and falling, its
	# eval flat at ~+0.09 for ~1,100 updates, 2026-10-31): the user's call, ~10x the batch at a third of the rate (1e-5)
	accumulate: int = 1
	grad_clip: float = 0.5  # max gradient norm, the usual PPO value
	# Clipping by parameter group (docs/optimizer_plan.md step 6; optim.clip_gradients, BATTLE_GROUPS): each group at its
	# median norm over the first grad_clip_calibration optimizer steps (the one clip meanwhile; kept in the checkpoint),
	# then all times grad_clip / the total's median, the scale Adam's moments were built at. grad_clip_groups
	# ("trunk:0.3,priors:0.1,values:2,typical:2.5") sets them by hand instead. False: the one clip at grad_clip
	grad_clip_by_group: bool = True
	grad_clip_calibration: int = 200
	grad_clip_groups: tuple = ()
	grad_clip_since: int = 0  # clips calibrated before this epoch are measured again (a deploy's recalibration; 0: kept)
	# The critic on its own timescale (step 1, 2026-11-06; the user's OK above the 3e-5 cap for the value heads): the
	# value heads' parameters (ValueHeads and the strengths' direct path into them, BATTLE_GROUPS "values") at
	# learning_rate x this. No teacher or balancer here: the critic's one handicap was the shared rate
	value_lr_factor: float = 10.0
	value_lr_kl: bool = False  # the KL control's lr_scale scales the values' group too (False: the policy's KL never moves them)
	# The value's own phase (aux_value.py; 2026-11-10, Phasic Policy Gradient's auxiliary phase): after each battle update
	# (in the time the trainer waits for battles), up to aux_steps steps of aux_batch decisions from a replay of the last
	# aux_replay_age versions' battles (aux_per_battle decisions spread over each, at most aux_replay_decisions), on
	# value_loss + aux_kl_weight x KL(policy as the phase starts || now), its own Adam, each group at its rate x
	# aux_lr_factor (the user's cap on the trunk holds), at most aux_seconds; never beside a campaign update
	# (aux_allowed). Its readings in the next update's row (aux_*). Off: False
	aux_value: bool = False
	aux_steps: int = 8
	aux_batch: int = 512
	aux_seconds: float = 20.0
	aux_kl_weight: float = 10.0  # (tests: 3.6e-3 of KL on a fixed batch against 2.4e-2 without, the value's loss as low)
	aux_kl_max: float = 3e-4  # a phase that moved the policy more on its held-out battles is undone (aux_rejected): ~10 PPO updates' KL
	aux_lr_factor: float = 1.0
	aux_replay_decisions: int = 20_000
	aux_replay_age: int = 8
	aux_per_battle: int = 5
	# The trunk's momentum (docs/optimizer_plan.md step 5, the battle's since 2026-11-06): Adam's beta1 for the trunk group
	# (the priors' and the values' stay 0.9). The battle trunk's gradient read as pure noise a step (signal fraction ~0,
	# since 8797125 cut accumulate 24 -> 2: 512 decisions a step): at 0.95 each step's direction averages ~20 steps,
	# ~10k decisions, and the noise part of a step shrinks ~30% (pure noise |m| / sqrt(v): 0.23 at 0.9, 0.16 at 0.95)
	trunk_beta1: float = 0.95
	# KL control, so the step size does not hang on a hand-picked learning rate: an update stops its steps once its KL
	# (old against new policy) passes 1.5x target_kl; then the learning rate's scale is cut by 1.5, and raised by 1.5
	# after an update that took all its steps and ended under half of target_kl (within 0.1..lr_scale_max). The KL is the mean
	# of the last KL_WINDOW minibatches' (k3), nearest the update's end: a mean over all its steps counts the first ones,
	# where the policy has hardly moved, and kept raising the rate (to 7.5x within 11 updates, ending in 1-2-step updates);
	# one minibatch's is noise (2026-10-28 review: 15% of v15-window's updates stopped early, 99% of them with a mean KL
	# under half the stop line, and each stop cut the rate). 0 = off. With a fixed
	# rate, v15-base-lr2 (2e-4, 3200-decision updates) went from KL 0.008 to 0.03-0.09 as its policy sharpened, its
	# entropy rose and its evals fell.
	target_kl: float = 0.015
	# The user's rule (2026-10-26): stability over speed, never above learning_rate (1e-4: 2e-4 went unstable), so the
	# KL control only lowers the rate and raises it back up to where it started
	lr_scale_max: float = 1.0
	checkpoint_every: int = 0  # also keep checkpoint_<epoch>.pt every this many epochs; 0 = only checkpoint_latest.pt
	# The evals (and the checkpoints' "average") use a running average of the weights over updates (WeightAverage),
	# decaying by this per update (0.99: ~100 updates, ~1 h); 0: the evals use the trained weights. The battle policy's
	# gradient is noise-level (gradient_study.py, 2026-10-28: an update's direction no more alike than pure noise's), so
	# each update's step is mostly noise and the weights walk; their average cancels the walk and keeps what the signal
	# moves. eval_live: also evaluate the trained weights against eval_opponent (eval_live.csv) and log the paired
	# difference average - live on the same battles (eval/average_minus_live): the test of the average
	# Off since 2026-10-29: in joint2 the average scored below the trained weights in all 5 paired evals (pooled -0.0075
	# +- 0.0025) and idled shooters 2-3x as often (3315: 0.25/0.49 against 0.15): averaging the weights of a walk is not
	# the walk's average policy
	weight_average: float = 0.0
	eval_live: bool = True
	attempts: int = 3  # tries per epoch when a battle fails or stalls before the run stops
	keep_records: bool = False  # also write every battle record to <run dir>/records (debugging; ~0.3 MB a decision on disk)
	device: str = "auto"  # where torch trains: "auto" = the GPU (cuda, Apple mps) if there is one, else "cpu"; the CPU plays the battles
	# Play the next epoch's battles while this epoch trains (Producer): the battles are then one update older than the
	# model they train, which PPO handles (each record holds the probabilities of the model that played it)
	prefetch: bool = True
	# > 0: the training battles search every decision with this many simulations (Gumbel AlphaZero, C++) and the
	# policy learns the search's improved policy (losses.search_loss) instead of PPO's; eval stays greedy, no search
	search_simulations: int = 0
	model_architecture: str = "v3"  # "v3": model.BattleModel; "v2": model_v2.BattleModelV2; "v1": model_v1.BattleModelV1
	model_dim: int = 64
	model_layers: int = 2
	model_mask_features: bool = False  # v1 only: BattleModelV1(mask_features=...)
	model_chain_final_value: bool = False  # v1 only: BattleModelV1(chain_final_value=...)
	model_kill_rule: bool = True  # v1 only: BattleModelV1(kill_rule=...)
	seed: int = 0  # the model's initial weights
	# A new run that goes on from another run's checkpoint (its weights, optimizer, epoch numbering, KL control and
	# league snapshots; its eval baselines when the eval sets are the same), evaluated first
	init_from: str = ""
	# The battle model frozen (the user, 2026-11-18: a fresh campaign run beside a battle model that does not train): no
	# battle updates (the loop takes the campaign games' battles and drops them, only calling the campaign's step, check
	# and evals), no generated battles (supply.py: no battle loader, here or on remote slots), no battle evals or battle
	# checkpoints. The weights stay those of init_from (or the resumed checkpoint) bit for bit.
	battle_frozen: bool = False
	reward: RewardConfig = field(default_factory=RewardConfig)
	advantage: AdvantageConfig = field(default_factory=AdvantageConfig)
	ppo: PPOConfig = field(default_factory=PPOConfig)
	# The campaign model trained alongside (campaign_model/learner.py; campaign.games > 0, with actors): its games'
	# battles are this run's real battles (real_share), its updates take turns with ours, its own optimizer
	campaign: CampaignConfig = field(default_factory=CampaignConfig)


def _parse_item(text):
	"""A tuple item of an override: an int, a float, else the text (e.g. an AI's name)."""
	for kind in (int, float):
		try:
			return kind(text)
		except ValueError:
			pass
	return text


def with_overrides(config, assignments):
	"""config with "name=value" assignments applied; "ppo.name", "advantage.name", "reward.name", "campaign.name" set
	the sub-configs."""
	for assignment in assignments:
		key, value = assignment.split("=", 1)
		target, name = key.split(".", 1) if "." in key else (None, key)
		owner = getattr(config, target) if target else config
		kind = {f.name: f.type for f in fields(owner)}[name]
		kind = {"int": int, "float": float, "str": str, "bool": lambda v: v.lower() in ("1", "true", "yes"), "tuple": lambda v: tuple(_parse_item(x) for x in v.split(",") if x)}.get(getattr(kind, "__name__", kind), kind)
		owner = replace(owner, **{name: kind(value)})
		config = replace(config, **{target: owner}) if target else owner
	return config


def machine_overrides(path):
	"""A machine config's settings (configs/machines/<machine>/<case>.toml: how many games, actors and servers this
	machine runs, never what is learned) as with_overrides assignments: top-level keys set TrainConfig fields, a table its
	sub-config ([campaign] -> campaign.NAME)."""
	import tomllib

	def text(value):
		if isinstance(value, bool):
			return str(value).lower()
		if isinstance(value, list):
			return ",".join(map(str, value))
		return str(value)

	assignments = []
	for key, value in tomllib.loads(Path(path).read_text()).items():
		if isinstance(value, dict):
			assignments += [f"{key}.{name}={text(item)}" for name, item in value.items()]
		else:
			assignments.append(f"{key}={text(value)}")
	return assignments


TRAIN_ROOT = ROOT / "runtime" / "train"


def run_dir(config, new=False):
	"""The folder of run config.run: <start time>-<name> (e.g. 20261023-1412-selfplay), so that sorting runs by name
	(TensorBoard, ls) sorts them by time. An existing run is the newest folder with that name (or exactly that
	folder name); new=True makes a new one."""
	if not new:
		if (TRAIN_ROOT / config.run).is_dir():
			return TRAIN_ROOT / config.run
		matches = sorted(TRAIN_ROOT.glob(f"????????-????-{config.run}"))
		if matches:
			return matches[-1]
	return TRAIN_ROOT / f"{time.strftime('%Y%m%d-%H%M')}-{config.run}"


# The share of an update's gradient that other battles repeat, raw and as applied (optim.SignalShare), and the games an
# update's gradient rests on by its decisions' weights and by their count ((sum)^2 / sum of squares over its games)
SIGNAL_COLUMNS = (*(f"signal_share_{g}" for g in ("trunk", "priors", "values")), *(f"signal_share_applied_{g}" for g in ("trunk", "priors", "values")), "games_by_weight", "games_by_decisions")
AUX_COLUMNS = ("aux_steps", "aux_seconds", "aux_value_loss", "aux_kl", "aux_grad_cosine", "aux_trunk_move", "aux_excess_before", "aux_excess_after", "aux_fresh_change", "aux_kl_held_out", "aux_kl_check", "aux_skipped", "aux_rejected", "aux_failed", "aux_replay_decisions")

# Action types whose share of each side's decisions is logged every epoch (actions_<side>/<type> in TensorBoard)
ACTION_KINDS = ("WAIT", "DEFEND", "MOVE", "MELEE", "SHOOT", "HERO_SPELL", "CREATURE_SPELL", "RETREAT", "SURRENDER")


COLUMNS = [
	"epoch", "attack_reward", "attack_outcome", "defence_reward", "defence_outcome", "mean_reward", "attack_raw_reward", "defence_raw_reward", "attack_win_rate", "defence_win_rate",
	"decisions", "rounds", "policy_loss", "value_loss", "value_loss_fresh", "value_loss_fresh_real", "value_loss_fresh_generated", "entropy", "below_floor", "approx_kl", "clip_fraction", "signal_ratio", "weight_change",
	"attack_advantage_std", "defence_advantage_std", "attack_advantage_scale", "defence_advantage_scale", "attack_value_error", "defence_value_error", "seconds", "wait_seconds", "train_seconds", "data_seconds", "prepass_seconds", "steps_seconds", "publish_seconds",
] + [f"{side}_share_{kind.lower()}" for side in ("attack", "defence") for kind in ACTION_KINDS] + [
	f"{side}_{name}" for side in ("attack", "defence") for name in ("value_ev", "credit_own_lost", "credit_killed")
] + ["real_share", "games_in_update", "buffer_decisions", "record_age", "actor_failures", "dropped_stale", "dropped_overflow", "battles_here", "battles_remote", "games_here", "games_remote", "game_permits", "games_in_flight", "learning_rate", "ppo_steps", "update_kl", "outcome_share", "round_head_weight"] + [
	f"train_{name}" for name in ("escape_while_ahead", "shooter_not_shooting", "worthless_cast", "cast_skipped_on_loss")
] + [f"value_gain_{kind}" for kind in VALUE_PRIOR_KINDS] + [f"foresight_{k}" for k in FORESIGHT_PARTS] + [
	"grad_trunk_main", "grad_trunk_foresight", "grad_trunk_cosine", "grad_dead_share",
	# docs/optimizer_plan.md (2026-11-06): each BATTLE_GROUPS group's gradient norm before the clip (the update's steps'
	# median), the share of steps its clip bound, the share of its gradient that is signal (optim.signal_fraction), and
	# the values' rate
	"grad_norm", *(f"grad_norm_{g}" for g in ("trunk", "priors", "values")), *(f"clip_bound_{g}" for g in ("trunk", "priors", "values")),
	"signal_fraction", *(f"signal_fraction_{g}" for g in ("trunk", "priors", "values")), "value_learning_rate", "clipped_by_group",
	# The value's own phase after the previous update (config.aux_value; aux_value.AuxValuePhase.run's readings)
	*AUX_COLUMNS,
	*SIGNAL_COLUMNS, "value_loss_fresh_weighted", "entropy_weighted",
]  # progress.csv. Per side, over its games_per_side battles: mean reward (-1..1 scale), mean raw reward (reward
# units), win rate, outcome (its name for one battle, else counts like "WIN:3 LOSS:5"), mean advantage std and value
# error. decisions: all decisions of the epoch; rounds: attack + defence battle rounds, averaged over the games.

# progress.csv column -> TensorBoard tag
# The value loss in the eval tab too (the user, 2026-10-29: it should go down over time), though it is training's: every
# update's battles under the model as the update starts, before it trains on them, all the heads weighted as the loss
# weights them, above the labels' own entropy (losses.value_excess: 0 = V predicts every label exactly)
VALUE_LOSS_TAB = "eval/battle_value_loss"
TENSORBOARD_TAGS = {
	**{f"train_{name}": f"train_failures/{name}" for name in ("escape_while_ahead", "shooter_not_shooting", "worthless_cast", "cast_skipped_on_loss")},
	**{name: f"actors/{name}" for name in ("real_share", "games_in_update", "buffer_decisions", "record_age", "actor_failures", "dropped_stale", "dropped_overflow")},
	**{name: f"supply/{name}" for name in ("battles_here", "battles_remote", "games_here", "games_remote", "game_permits", "games_in_flight")},
	"learning_rate": "stability/learning_rate",
	"ppo_steps": "stability/ppo_steps",  # fewer than the passes' when the KL control stopped the update
	"update_kl": "stability/update_kl",
	"outcome_share": "stability/outcome_share",  # the window credit's share of the real outcome (by V's quality)
	"round_head_weight": "stability/round_head_weight",  # V2's share of what the policy maximizes (by V's quality)
	**{f"value_gain_{kind}": f"priors/value_gain_{kind}" for kind in VALUE_PRIOR_KINDS},  # each value prior's learned gain (model.ActionHeads.value_prior)
	**{f"foresight_{k}": f"foresight/{k}" for k in FORESIGHT_PARTS},  # model.Foresight's losses (BCE): falling = it learns
	# Gradient health (trunk_gradients): the trunk's gradient norm from the PPO losses and from the foresight's, how much
	# they agree (cosine; strongly negative = they fight), and the share of parameters no loss reaches
	**{name: f"gradients/{name[5:]}" for name in ("grad_trunk_main", "grad_trunk_foresight", "grad_trunk_cosine", "grad_dead_share")},
	**{name: f"stability/{name}" for name in ("grad_norm", "signal_fraction", "value_learning_rate", "clipped_by_group", *(f"{kind}_{g}" for kind in ("grad_norm", "clip_bound", "signal_fraction") for g in ("trunk", "priors", "values")))},
	**{f"{side}_share_{kind.lower()}": f"actions_{side}/{kind.lower()}" for side in ("attack", "defence") for kind in ACTION_KINDS},
	**{f"{side}_{name}": f"credit_{side}/{name}" for side in ("attack", "defence") for name in ("value_ev", "credit_own_lost", "credit_killed")},
	"mean_reward": "reward/mean", "attack_reward": "reward/attack", "defence_reward": "reward/defence",
	"attack_raw_reward": "raw_reward/attack", "defence_raw_reward": "raw_reward/defence",
	"attack_win_rate": "won/attack", "defence_win_rate": "won/defence",
	"policy_loss": "loss/policy", "value_loss": "loss/value", "value_loss_fresh": VALUE_LOSS_TAB, "value_loss_fresh_real": VALUE_LOSS_TAB + "_real", "value_loss_fresh_generated": VALUE_LOSS_TAB + "_generated", "entropy": "loss/entropy", "below_floor": "loss/entropy_below_floor",
	"signal_ratio": "stability/signal_ratio", "weight_change": "stability/weight_change", "approx_kl": "stability/approx_kl", "clip_fraction": "stability/clip_fraction",
	**{name: f"aux/{name[4:]}" for name in AUX_COLUMNS},  # the value's own phase (config.aux_value)
	**{name: f"signal/{name}" for name in SIGNAL_COLUMNS},  # optim.SignalShare, games_by_weight
	"value_loss_fresh_weighted": VALUE_LOSS_TAB + "_weighted",  # (with battle_length_scale's weights; the plain series keeps the old ones)
	"entropy_weighted": "loss/entropy_weighted",
	"attack_advantage_std": "advantage_std/attack", "defence_advantage_std": "advantage_std/defence", "attack_advantage_scale": "advantage_scale/attack", "defence_advantage_scale": "advantage_scale/defence",
	"attack_value_error": "value_error/attack", "defence_value_error": "value_error/defence",
	"decisions": "battle/decisions", "rounds": "battle/rounds", "seconds": "time/epoch_seconds",
	"wait_seconds": "time/waiting_for_battles_seconds", "train_seconds": "time/training_seconds",
	# training_seconds' parts: the update's decisions collated onto the device, the passes before the steps (facts, the
	# KL anchor, the fresh value loss), the PPO steps, the new weights published to the actors
	**{f"{part}_seconds": f"time/{part}_seconds" for part in ("data", "prepass", "steps", "publish")},
}


EVAL_COLUMNS = [
	"epoch", "total_score", "attack_win_rate", "defence_win_rate", "attack_reward", "defence_reward", "mean_reward", "attack_outcome", "defence_outcome",
	"attack_vs_baseline", "defence_vs_baseline", "mean_vs_baseline", "attack_baseline_reward", "defence_baseline_reward", "seconds",
	"attack_army_kept", "attack_army_killed", "defence_army_kept", "defence_army_killed",
	"attack_baseline_army_kept", "attack_baseline_army_killed", "defence_baseline_army_kept", "defence_baseline_army_killed",
	"escape_while_ahead", "shooter_not_shooting", "worthless_cast", "cast_skipped_on_loss",
	"score_generated", "score_neutrals", "score_real", "score_castle", "score_hard",  # one a set of EVAL_SETS
	"score_balanced", "score_worst",  # the sets' mean (each alike) and the worst set
	"score_generated_se", "score_neutrals_se", "score_real_se", "score_castle_se", "score_hard_se",  # their standard errors
	"failed_battles",  # left out: they failed every attempt (play_eval)
]  # eval.csv, greedy battles per side: win rate, mean reward -1..1, outcomes; and minus the eval opponent's own reward on
# the same seeds. army_kept / army_killed: shares of our army kept and of the enemy's lost (data.BattleSummary), ours
# and the eval opponent's on the same seeds: the same whatever the reward's definition. total_score: THE measure of a
# model, the mean zero-sum reward (reward.py) of all eval battles, attack and defence: -1..1, higher is better

# The eval battles' VCMI seeds: fixed random numbers, the same for every eval round of every run
_eval_rng = random.Random(20261023)
EVAL_SEEDS = tuple(_eval_rng.randrange(1, 2**31) for _ in range(256))


# TensorBoard's eval tab holds the top-level scores only (the user, 2026-10-29): eval/battle (here, evaluate_now: the
# battle model against the eval opponents) and eval/campaign (campaign_model/evaluate.py: against Nullkiller2), and
# each model's training value loss (VALUE_LOSS_TAB, campaign_model/learner.py); the rest of an eval goes under
# eval_<opponent>/ and eval_details/
EVAL_TAB = "eval/battle"


def log_eval_tensorboard(writer, row, opponent=""):
	"""An eval row as TensorBoard scalars under eval_<opponent>/ (EVAL_TAB is the mean over the opponents, evaluate_now),
	or eval_details/ for a run with a single, unnamed opponent (whose total is EVAL_TAB)."""
	epoch = int(row["epoch"])
	prefix = f"eval_{opponent}" if opponent else "eval_details"
	if opponent:
		writer.add_scalar(f"{prefix}/total_score", float(row["total_score"]), epoch)
	else:  # (one opponent: its score is the total)
		writer.add_scalar(EVAL_TAB, float(row["total_score"]), epoch)
	for kind, score in row.get("hard_kinds", {}).items():
		writer.add_scalar(f"{prefix}/hard/{kind}", float(score), epoch)
	for column in (*(f"score_{k}" for k in EVAL_SETS), *(f"score_{k}_se" for k in EVAL_SETS), "score_balanced", "score_worst", "escape_while_ahead", "shooter_not_shooting", "worthless_cast", "cast_skipped_on_loss"):
		if row.get(column) not in (None, "") and row[column] == row[column]:  # skip nan: a set or a case that never came up
			writer.add_scalar(f"{prefix}/{column}", float(row[column]), epoch)
	for name in ("attack", "defence", "mean"):
		if name != "mean":
			writer.add_scalar(f"{prefix}/won/{name}", float(row[f"{name}_win_rate"]), epoch)
		writer.add_scalar(f"{prefix}/reward/{name}", float(row[f"{name}_reward"]), epoch)
		writer.add_scalar(f"{prefix}/vs_baseline/{name}", float(row[f"{name}_vs_baseline"]), epoch)
		if name != "mean":
			for measure in ("army_kept", "army_killed"):
				writer.add_scalar(f"{prefix}/{measure}/{name}", float(row[f"{name}_{measure}"]), epoch)
				writer.add_scalar(f"{prefix}/{measure}_vs_baseline/{name}", float(row[f"{name}_{measure}"]) - float(row[f"{name}_baseline_{measure}"]), epoch)
	writer.flush()


def log_tensorboard(writer, row, self_play=False):
	"""One epoch's progress row as TensorBoard scalars; empty columns are skipped. In self-play the mean reward of
	the two sides is left out: one side's win is the other's loss, so it is flat whatever the model learns."""
	epoch = int(row["epoch"])
	for column, tag in TENSORBOARD_TAGS.items():
		if self_play and column == "mean_reward":
			continue
		if row.get(column) not in (None, ""):
			value = float(row[column])
			if value == value:  # not nan: a case that never came up in this update
				writer.add_scalar(tag, value, epoch)
	for name in ("attack", "defence"):
		if row.get(f"{name}_win_rate") in (None, ""):  # runs from before win rates were logged
			writer.add_scalar(f"won/{name}", float(row[f"{name}_outcome"] == "WIN"), epoch)
	writer.flush()


def outcome_text(summaries):
	"""One battle: its outcome's name; several: counts, e.g. "WIN:3 LOSS:5"."""
	if len(summaries) == 1:
		return summaries[0].outcome.name
	counts = Counter(s.outcome.name for s in summaries)
	return " ".join(f"{name}:{n}" for name, n in sorted(counts.items()))


def signal_ratio(optimizer):
	"""Median over all weights of |m| / sqrt(v) in Adam's state (1 = the gradients always agree, 0 = they cancel out).

	m and v are bias-corrected as in Adam's step (each group's betas); without it the ratio is ~3 on the first step.
	"""
	ratios = []
	for group in optimizer.param_groups:
		beta1, beta2 = group["betas"]
		for p in group["params"]:
			state = optimizer.state.get(p, {})
			if "exp_avg" in state:
				step = float(state["step"])
				m = state["exp_avg"].flatten() / (1 - beta1**step)
				v = state["exp_avg_sq"].flatten() / (1 - beta2**step)
				ratios.append(m.abs() / (v.sqrt() + 1e-12))
	return float(torch.cat(ratios).median()) if ratios else float("nan")


# The battle model's parameter groups (docs/optimizer_plan.md's battle side), each an Adam group of its own, named: the
# value heads' (at value_lr_factor x the rate), the prior-initialised rule and value parameters', the trunk the rest
BATTLE_GROUPS = ("trunk", "priors", "values")
BATTLE_VALUE_MODULES = ("values.", "value_strength.")
BATTLE_PRIORS = ("actions.escape_rules", "actions.escape_ahead", "actions.escape_strong", "actions.spell_mastery", "actions.spell_value", "actions.creature_spell_value", "actions.value_gains", "actions.type_head.bias", "actions.type_rules.weight", "actions.type_strength.weight", "actions.spell_head.bias")


SIGNAL_CONTEXT = ("battle_length_scale", "game_share", "examples_per_battle", "real_share", "fixed_mix", "league", "league_ais", "opponent", "grad_clip", "grad_clip_by_group", "grad_clip_groups", "grad_clip_since")


def signal_context(config):
	"""What the battle gradient's meaning depends on, for optim.SignalShare's state: the weighting and the battles' mix
	(SIGNAL_CONTEXT), the clip (the reading is of the clipped gradient) and every field of the reward, the credit and the
	losses (a field added later joins by itself); a deploy that changes one starts the reading cold."""
	context = {name: repr(getattr(config, name)) for name in SIGNAL_CONTEXT}
	for part in ("reward", "advantage", "ppo"):
		context.update({f"{part}.{f.name}": repr(getattr(getattr(config, part), f.name)) for f in fields(getattr(config, part))})
	return context


class GamesRestedOn:
	"""games_rested_on as a diagnostic (e5's review, 2026-11-10): an error gives (nan, nan), one "games_rested_on:
	FAILURE" line, and the reading off for the run; never an update's end."""

	def __init__(self):
		self.on = True

	def __call__(self, items, length_scale=0.0):
		if not self.on:
			return float("nan"), float("nan")
		try:
			return games_rested_on(items, length_scale)
		except Exception as error:  # noqa: BLE001
			print(f"games_rested_on: FAILURE ({type(error).__name__}: {str(error)[:200]}): the reading off for the run", flush=True)
			self.on = False
			return float("nan"), float("nan")


def games_rested_on(items, length_scale=0.0):
	"""(by weight, by decisions): (sum of W_g)^2 / sum of W_g^2 over an update's games, W_g a game's decisions' summed
	weight as the update weighs them (data's "weight" x length_weight, as supply.assemble) or their count: how many games
	the update's gradient rests on (e5, 2026-11-10: 33 by weight on a stop's buffer of 98 games, 68 at scale 30)."""
	by_weight, by_count = Counter(), Counter()
	for item in items:
		data = item.get("data")
		if not data:
			continue
		weight = np.asarray(data.get("weight", np.ones(item["decisions"])), dtype=np.float64) * length_weight(item["decisions"], length_scale)
		by_weight[item["game"]] += float(weight.sum())
		by_count[item["game"]] += item["decisions"]
	share = lambda d: (sum(d.values()) ** 2 / sum(v * v for v in d.values())) if d and sum(d.values()) > 0 else float("nan")  # noqa: E731
	return share(by_weight), share(by_count)


def battle_parameter_groups(model):
	"""{group: [(name, parameter)]} over BATTLE_GROUPS, each parameter in one, in the model's order."""
	groups = {name: [] for name in BATTLE_GROUPS}
	for name, p in model.named_parameters():
		prior = name in BATTLE_PRIORS or (name.startswith("actions.rules.") and name.endswith(".linear"))
		groups["values" if name.startswith(BATTLE_VALUE_MODULES) else "priors" if prior else "trunk"].append((name, p))
	return groups


def battle_group_lr(group, config, lr_scale=1.0, schedule=1.0):
	"""A group's rate: learning_rate x the schedule's and the KL control's scales; the values' x value_lr_factor (with
	lr_scale only with config.value_lr_kl)."""
	if group.get("name") == "values":
		return config.learning_rate * config.value_lr_factor * schedule * (lr_scale if config.value_lr_kl else 1.0)
	return config.learning_rate * schedule * lr_scale


def make_optimizer(model, config):
	"""Adam over battle_parameter_groups' groups, each named, its parameters' names kept (load_optimizer matches moments
	by them), beta2 config.adam_beta2, the trunk's beta1 config.trunk_beta1."""
	groups = [{"params": params, "name": name, "betas": (config.trunk_beta1 if name == "trunk" else 0.9, config.adam_beta2)} for name, params in battle_parameter_groups(model).items() if params]
	optimizer = torch.optim.Adam(groups, lr=config.learning_rate)
	for group in optimizer.param_groups:
		group["lr"] = battle_group_lr(group, config)
	return optimizer


def flat_weights(model):
	return torch.cat([p.detach().flatten() for p in model.parameters()])


def follow(run, poll_seconds=10, idle_minutes=10):
	"""Mirror a run's progress.csv into its TensorBoard folder until no new epoch arrives for idle_minutes."""
	out = run_dir(TrainConfig(run=run))
	writer = SummaryWriter(out / "tensorboard" / ("follow-" + time.strftime("%Y%m%d-%H%M%S")))
	logged, idle_since = 0, time.time()
	while time.time() - idle_since < idle_minutes * 60:
		rows = list(csv.DictReader((out / "progress.csv").open()))
		for row in rows[logged:]:
			log_tensorboard(writer, row)
		if len(rows) > logged:
			logged, idle_since = len(rows), time.time()
		time.sleep(poll_seconds)
	writer.close()


def play_with_retries(games, model_path, record_root, config, label):
	"""play.play with up to config.attempts tries (a battle can fail or stall); the records (in memory).

	record_root: where to also write them for debugging (config.keep_records), or None."""
	for attempt in range(1, config.attempts + 1):
		try:
			if record_root:
				shutil.rmtree(record_root, ignore_errors=True)
			return play.play(games, model_path, record_root)
		except RuntimeError as error:  # a battle failed or stalled; its runner folder is kept for debugging
			print(f"{label}: attempt {attempt} failed: {str(error)[:300]}", flush=True)
			if attempt == config.attempts:
				raise


def play_in_groups(games, model_path, config, label):
	"""play_with_retries for many battles, games_per_side at a time (as many VCMI processes as a training epoch)."""
	n = config.games_per_side
	return [r for i in range(0, len(games), n) for r in play_with_retries(games[i : i + n], model_path, None, config, label)]


class EvalStopped(Exception):
	"""An eval round left unfinished: the run is stopping (play_eval's stop)."""


def play_eval(games, model_path, config, label, stop=None, reduce=None):
	"""The records of the eval battles, played on config.eval_workers persistent battle processes (play.BattleProcess:
	a VCMI start-up per 50 battles, not one per battle as play_in_groups), new ones each eval. Game i goes to worker
	i % eval_workers, so every eval plays the same battles in the same processes in the same order. A battle that
	fails or stalls is retried once in a new process, then left out (an eval stopped the run when
	one battle stalled every time). Returns (the games played, their records). stop (threading.Event): once set, no
	new battle starts and EvalStopped is raised. reduce(i, records): what is kept of game i's records, as each is
	played (eval_round: its summary and failure counts; the full records of an eval round were ~5-6 GB in the trainer)."""
	model_path = Path(model_path).resolve()  # VCMI runs in build/bin: paths must be absolute
	n = min(config.eval_workers, len(games))
	results, errors = [None] * len(games), []

	def work(worker):
		process = play.BattleProcess()
		try:
			for i in range(worker, len(games), n):
				if stop is not None and stop.is_set():
					break
				for attempt in range(1, min(config.attempts, 2) + 1):  # greedy: a battle that stalls once mostly stalls again
					try:
						results[i] = process.play(games[i], model_path)
						if reduce is not None:
							results[i] = reduce(i, results[i])
						break
					except RuntimeError as error:
						print(f"{label}: battle {i}, attempt {attempt} failed: {str(error)[:300]}", flush=True)
		except BaseException as error:  # re-raised below, in the calling thread
			errors.append(error)
		finally:
			process.close()

	threads = [threading.Thread(target=work, args=(w,), daemon=True) for w in range(n)]
	for thread in threads:
		thread.start()
	for thread in threads:
		thread.join()
	if errors:
		raise errors[0]
	if stop is not None and stop.is_set():
		raise EvalStopped(label)
	played = [i for i, records in enumerate(results) if records is not None]
	if len(played) < len(games):
		print(f"{label}: left out {len(games) - len(played)} battles that failed every attempt: {[games[i].map for i in range(len(games)) if results[i] is None]}", flush=True)
	return [games[i] for i in played], [r for i in played for r in results[i]]


GENERATED_ROOT = ROOT / "runtime" / "generated"  # generated scenarios of running training epochs, deleted after each
EVAL_GENERATOR_SEED = 20261025  # the generated eval battles: the same for every run


def generated_games(scenarios, label, config, our_sides=(0,), **game):
	"""Games of generated scenarios: each written to GENERATED_ROOT/<run>/<label>_<i>.json and built into its map.
	our_sides: the sides we play in each (with SELF_PLAY: (0,), both are ours). Returns (games, files to delete)."""
	folder = GENERATED_ROOT / config.run
	folder.mkdir(parents=True, exist_ok=True)
	games, files = [], []
	for i, scenario in enumerate(scenarios):
		path = folder / f"{label}_{i}.json"
		path.write_text(json.dumps(scenario))
		name = play.build_map(path, variant=config.run)
		files += [path, play.USER_DIR / (name + ".vmap")]
		games += [play.Game(str(path), our_side=side, game_seed=scenario["seed"], ai=config.ai, map=name, **game) for side in our_sides]
	return games, files


def eval_scenarios(config):
	"""The generated eval battles, drawn from EVAL_GENERATOR_SEED: the first config.eval_scenarios two-sided ones,
	then the first config.eval_neutral_scenarios against wandering monsters (both ordinary battles: the same as before
	the generator had hard cases), then config.eval_hard_scenarios hard cases; each is played from both sides."""
	cfg, w = generator.load_config(), generator.world()
	rng, two_sided, neutral = random.Random(EVAL_GENERATOR_SEED), [], []
	while len(two_sided) < config.eval_scenarios or len(neutral) < config.eval_neutral_scenarios:
		scenario = generator.sample_type(rng, cfg, w)
		if "neutrals" in scenario and len(neutral) < config.eval_neutral_scenarios:
			neutral.append(scenario)
		elif "neutrals" not in scenario and len(two_sided) < config.eval_scenarios:
			two_sided.append(scenario)
	kinds, hard_rng = sorted(generator.HARD_KINDS), random.Random(EVAL_GENERATOR_SEED + 1)
	hard = [generator.HARD_KINDS[kinds[i % len(kinds)]](hard_rng, cfg, w) for i in range(config.eval_hard_scenarios)]
	return two_sided + neutral + hard


REAL_EVAL = ROOT / "battle_model" / "scenarios" / "real_eval.json"  # battles of real games (real_games.py --collect)
_generated_eval = {}  # run -> its eval games (the maps are built once a run)


def _generated_eval_games(config):
	key = (config.run, config.eval_opponent)
	if key not in _generated_eval:
		real = json.loads(REAL_EVAL.read_text())[: config.eval_real_scenarios] if config.eval_real_scenarios else []
		castle = [{**json.loads(Path(config.scenario).read_text()), "seed": seed, "_about": "castle_vs_inferno"} for seed in EVAL_SEEDS[: config.eval_castle_seeds]]
		_generated_eval[key] = generated_games(eval_scenarios(config) + real + castle, f"eval_{config.eval_opponent}", config, our_sides=(0, 1), opponent=config.eval_opponent, temperature=0.0)[0]
	return _generated_eval[key]


def eval_name(config, main_opponent):
	"""The eval files' suffix of an opponent: none for the main one."""
	return "" if config.eval_opponent == main_opponent else f"_{config.eval_opponent}"


EVAL_SETS = ("generated", "neutrals", "real", "castle", "hard")
# Greedy evals: a shooter that could shoot at full damage and did not is a failure of the model or of the metric
# above this share (the user, 2026-10-28: 0.99+ shooting is the aim with no sampling noise; 0.95 is fine in training)
SHOOTER_IDLE_LIMIT = 0.01


def eval_set(game):
	"""Which eval set a game is of: real battles, castle_vs_inferno, generated against neutrals, other generated."""
	about = play.scenario_of(game.scenario).get("_about", "")
	return "real" if about.startswith("real") else "castle" if about.startswith("castle") else "hard" if about.startswith("hard") else "neutrals" if about.startswith("hero_vs_neutrals") else "generated"


@functools.lru_cache(maxsize=1)
def _creature_tables():
	return rules.creature_tables()


def _no_distance_penalty():
	return _creature_tables()["no_distance_penalty"].numpy()


def full_shot(t, i):
	"""Whether the acting unit of decision i (record tensors t) can shoot something at full damage: a legal target
	within rules.SHOOTING_PENALTY_DISTANCE hexes (either of its hexes), or it has no distance penalty."""
	shooter = int(t["g_active_unit"][i])
	creature = int(t["u_creature"][i, shooter])
	if 0 <= creature < len(_no_distance_penalty()) - 1 and _no_distance_penalty()[creature]:
		return True
	legal = np.asarray(t["m_shoot_target"][i], dtype=bool)
	if not legal.any():
		return False
	here = torch.as_tensor(int(t["u_hex"][i, shooter]))
	hexes, rears = torch.as_tensor(np.asarray(t["u_hex"][i], dtype=np.int64)), torch.as_tensor(np.asarray(t["u_rear_hex"][i], dtype=np.int64))
	near = (rules.hex_distance(here, hexes) <= rules.SHOOTING_PENALTY_DISTANCE) | ((rears >= 0) & (rules.hex_distance(here, rears) <= rules.SHOOTING_PENALTY_DISTANCE))
	return bool((near.numpy() & legal).any())


def melee_escapes(t, rows, actions):
	"""[len(rows)] for MOVE decisions rows of a record (tensors t): the move takes the acting unit to a hex where less
	of the enemy army could attack it in melee in its coming turn than where it stood (features.threat_maps'
	melee_threat_value), the hex it left being within some enemy's melee reach: a shooter kiting."""
	from . import features as F
	from .schema import INPUTS

	index = np.asarray(rows)
	x = {s.name: torch.from_numpy(np.asarray(t[s.name])[index].astype(np.int64) if s.dtype == "int64" else np.asarray(t[s.name])[index]) for s in INPUTS}
	with torch.no_grad():
		b = F.read_battle(x, _creature_tables())
		maps, _ = F.threat_maps(b, *F.distance_maps(b))
	threat = maps[..., F.HEX_FEATURES.index("melee_threat_value")].numpy()  # [n, H]
	here = threat[np.arange(len(index)), np.asarray(t["u_hex"])[index, np.asarray(t["g_active_unit"])[index]].clip(min=0)]
	there = np.array([threat[k, a["hex"]] if a.get("hex", -1) >= 0 else here[k] for k, a in enumerate(actions)])
	return (here > 0) & (there < here)


def failure_modes(records=None, counts=None):
	"""failure_counts' shares, each 0..1 (nan when it never came up), of records or of counts summed over records."""
	if counts is None:
		counts = failure_counts(records)
	return {name: round(hit / n, 4) if n else float("nan") for name, (hit, n) in counts.items()}


def add_failure_counts(total, counts):
	"""total += counts (failure_counts of other records); total may be empty."""
	for name, (hit, n) in counts.items():
		total[name] = [total.get(name, [0, 0])[0] + hit, total.get(name, [0, 0])[1] + n]
	return total


IDLE_KINDS = {"shooter_idle_defend": ActionType.DEFEND, "shooter_idle_move": ActionType.MOVE, "shooter_idle_wait": ActionType.WAIT}  # (failure_counts' split of shooter_not_shooting)


def failure_counts(records):
	"""Signs of dumb play in a set of battle records (eval), {name: [times, chances]} (failure_modes: their shares):
	escape_while_ahead    retreats and surrenders while our value head thought we were winning (V > 0)
	shooter_not_shooting  of a shooter's decisions where it can shoot at full damage (a legal target within 10 hexes, or
	                      no distance penalty), those that waste it (2026-10-29, the user): it defends; it moves without
	                      escaping melee (a move off a hex enemies could reach in melee next turn to one fewer of them can
	                      is kiting: 38% of the idle moves at 3792); it waits and its next decision that round can no
	                      longer shoot at full damage (waiting, then shooting at full damage, is common and fine; a wait
	                      when only a half-damage shot was there is no failure). Defending while blocked is none (it
	                      cannot shoot then). Before, a unit's whole round counted, kiting included
	shooter_idle_defend, shooter_idle_move, shooter_idle_wait   the same chances, those wasted by defending, by moving
	                      (not escaping melee) and by waiting (2026-11-07: which kind rose from epoch 8500; they add up
	                      to shooter_not_shooting; the eval line's, no column)
	worthless_cast        hero casts at a unit or hex that lose us value (predicted value < 0: e.g. a Frost Ring on our own
	                      stacks); 0 is no sign: buffs, debuffs and summons change no health when cast (Slow, Shield)
	cast_skipped_on_loss  in battles we lost, the share of the rounds our hero could cast in (one of our decisions had a
	                      hero spell legal) where it cast nothing: a hero that died early counts only the rounds it was
	                      there for (the share of mana left unspent counted those too)"""
	from .data import summarize
	counts = {name: [0, 0] for name in ("escape_while_ahead", "shooter_not_shooting", "worthless_cast", "cast_skipped_on_loss", *IDLE_KINDS)}
	for r in records:
		t = r.tensors
		full = [bool(t["m_type"][i, ActionType.SHOOT]) and full_shot(t, i) for i in range(len(r.actions))]
		chances = [i for i in range(len(r.actions)) if full[i]]
		moves = [i for i in chances if r.actions[i]["type"] == ActionType.MOVE]
		escaped = dict(zip(moves, melee_escapes(t, moves, [r.actions[i] for i in moves]))) if moves else {}
		for i in chances:
			kind = r.actions[i]["type"]
			if kind == ActionType.WAIT:  # judged by what it left: the unit's next decision this round
				later = next((j for j in range(i + 1, len(r.actions)) if int(t["g_round"][j]) == int(t["g_round"][i]) and int(t["g_active_unit"][j]) == int(t["g_active_unit"][i])), None)
				wasted = later is not None and not full[later]
			else:
				wasted = kind == ActionType.DEFEND or (kind == ActionType.MOVE and not escaped[i])
			counts["shooter_not_shooting"][0] += wasted
			counts["shooter_not_shooting"][1] += 1
			for name, which in IDLE_KINDS.items():
				counts[name][0] += wasted and kind == which
				counts[name][1] += 1
		for i, a in enumerate(r.actions):
			kind = a["type"]
			if kind in (ActionType.RETREAT, ActionType.SURRENDER):
				counts["escape_while_ahead"][0] += float(t["value"][i, -1]) > 0
				counts["escape_while_ahead"][1] += 1
			if kind == ActionType.HERO_SPELL and a["spell"] >= 0:
				sign = 1.0 if int(t["g_our_side"][i]) == 0 else -1.0  # the values are the attacker's gain minus the defender's
				chosen = sign * float(t["s_unit_value"][i, a["spell"], a["target_unit"]]) if a["target_unit"] >= 0 else sign * float(t["s_hex_value"][i, a["spell"], a["target_hex"]]) if a["target_hex"] >= 0 else None
				if chosen is not None:
					counts["worthless_cast"][0] += chosen < 0
					counts["worthless_cast"][1] += 1
		if summarize(r.events).outcome == Outcome.LOSS:
			could, cast = set(), set()
			for i, a in enumerate(r.actions):
				if t["m_type"][i, ActionType.HERO_SPELL]:
					could.add(int(t["g_round"][i]))
				if a["type"] == ActionType.HERO_SPELL:
					cast.add(int(t["g_round"][i]))
			counts["cast_skipped_on_loss"][0] += len(could - cast)
			counts["cast_skipped_on_loss"][1] += len(could)
	return counts


def eval_games(config, battle_map):
	"""The eval battles: greedy, one per side on each of the first config.eval_seeds EVAL_SEEDS (generator: each
	eval scenario from both sides)."""
	if config.generator:
		return list(_generated_eval_games(config))
	return [
		play.Game(config.scenario, our_side=side, opponent=config.eval_opponent, game_seed=seed, temperature=0.0, ai=config.ai, map=battle_map)
		for side in (0, 1)
		for seed in EVAL_SEEDS[: config.eval_seeds]
	]


def eval_baseline(model, out, battle_map, config, suffix=""):
	"""The eval opponent's own results on the eval battles (it plays our side too: ALPHA_BATTLE_DELEGATE),
	{(side, seed): (reward, army kept, army killed)}; computed once per run, kept in <run dir>/eval_baseline<suffix>.csv."""
	path = out / f"eval_baseline{suffix}.csv"
	games = eval_games(config, battle_map)
	if path.exists():
		rows = {(int(r["side"]), int(r["seed"])): (float(r["reward"]), float(r.get("army_kept") or "nan"), float(r.get("army_killed") or "nan")) for r in csv.DictReader(path.open())}
		if all((g.our_side, g.game_seed) in rows for g in games):
			return rows
	model_path = out / "eval.onnx"
	export(cpu_copy(model), model_path)  # loaded but not used: the delegate plays
	games, records = play_eval([replace(g, settings=(("ALPHA_BATTLE_DELEGATE", config.eval_opponent),)) for g in games], model_path, config, "eval baseline")
	summaries = {(g.our_side, g.game_seed): summarize(r.events) for g, r in zip(games, records)}
	rows = {key: (s.reward, s.army_kept, s.army_killed) for key, s in summaries.items()}
	with path.open("w", newline="") as f:
		writer = csv.writer(f)
		writer.writerow(["side", "seed", "reward", "army_kept", "army_killed"])
		writer.writerows([side, seed, *(round(v, 6) for v in values)] for (side, seed), values in rows.items())
	return rows


KL_WINDOW = 4  # minibatches whose mean KL the KL control judges an update by (TrainConfig.target_kl)


def eval_round(model, epoch, out, battle_map, config, baseline, name="", stop=None):
	"""Play the eval battles against config.eval_opponent with the current model; the eval.csv row."""
	started = time.time()
	model_path = out / "eval.onnx"
	cpu = cpu_copy(model)
	export(cpu, model_path)
	verify(cpu, model_path, seeds=(epoch,), batch_sizes=(2,))  # the eval plays this file, training the torch model: the same?
	games = [g for g in eval_games(config, battle_map) if (g.our_side, g.game_seed) in baseline]  # (one the baseline failed has none)
	# Each battle's record reduced as it is played to its summary and failure counts (the full ones of a round, ~200
	# battles, were held to the end: the trainer 5 -> 11.8 GB in eval 7925, 2026-11-01 20:39 CST), full only for the
	# first few of each side (the traces: the first one played)
	keep = {i for side in (0, 1) for i in [k for k, g in enumerate(games) if g.our_side == side][:3]}
	played, reduced = play_eval(games, model_path, config, f"eval {epoch}", stop, reduce=lambda i, records: [(summarize(r.events), failure_counts([r]), r if i in keep else None) for r in records])
	failed, games = len(games) - len(played), played
	summaries = [summary for summary, _, _ in reduced]
	traces = [next((r for g, (_, _, r) in zip(games, reduced) if g.our_side == side and r is not None), None) for side in (0, 1)]
	write_traces(out, epoch, f"vs_{config.eval_opponent}_greedy{name}", [r for r in traces if r is not None])  # the first seed's
	row = {"epoch": epoch}
	rewards, baselines = [], []
	for side, name in ((0, "attack"), (1, "defence")):
		ours = [(g, s) for g, s in zip(games, summaries) if g.our_side == side]
		reward = [s.reward for _, s in ours]
		base = [baseline[(side, g.game_seed)][0] for g, _ in ours]
		mean = lambda values: round(sum(values) / len(values), 4)
		row[f"{name}_army_kept"], row[f"{name}_army_killed"] = mean([s.army_kept for _, s in ours]), mean([s.army_killed for _, s in ours])
		row[f"{name}_baseline_army_kept"] = mean([baseline[(side, g.game_seed)][1] for g, _ in ours])
		row[f"{name}_baseline_army_killed"] = mean([baseline[(side, g.game_seed)][2] for g, _ in ours])
		rewards += reward
		baselines += base
		row[f"{name}_win_rate"] = round(sum(s.outcome == Outcome.WIN for _, s in ours) / len(ours), 4)
		row[f"{name}_reward"] = round(sum(reward) / len(reward), 4)
		row[f"{name}_outcome"] = outcome_text([s for _, s in ours])
		row[f"{name}_baseline_reward"] = round(sum(base) / len(base), 4)
		row[f"{name}_vs_baseline"] = round((sum(reward) - sum(base)) / len(reward), 4)
	row["mean_reward"] = round(sum(rewards) / len(rewards), 4)
	row["total_score"] = row["mean_reward"]
	# The score of each eval set (our reward minus the eval opponent's own on the same battles): a gain on one must not
	# hide a loss on another
	by_set = {}
	for g, s in zip(games, summaries):
		key = eval_set(g)
		by_set.setdefault(key, []).append(s.reward - baseline[(g.our_side, g.game_seed)][0])
	for key in EVAL_SETS:
		row[f"score_{key}"] = round(sum(by_set[key]) / len(by_set[key]), 4) if key in by_set else float("nan")
		row[f"score_{key}_se"] = round(float(np.std(by_set[key], ddof=1) / np.sqrt(len(by_set[key]))), 4) if len(by_set.get(key, ())) > 1 else float("nan")  # its noise
	# The goal is to win every set, not a good average (the user, 2026-10-27): each set counted alike, and the worst
	sets = [row[f"score_{key}"] for key in EVAL_SETS if row[f"score_{key}"] == row[f"score_{key}"]]
	row["score_balanced"] = round(sum(sets) / len(sets), 4) if sets else float("nan")
	# Each trick of the hard set on its own (generator.HARD_KINDS; TensorBoard eval_<opponent>/hard/<kind>, not a column)
	kinds = {}
	for g, s in zip(games, summaries):
		about = play.scenario_of(g.scenario).get("_about", "")
		if about.startswith("hard"):
			kinds.setdefault(about.split()[1].rstrip(",:"), []).append(s.reward - baseline[(g.our_side, g.game_seed)][0])
	row["hard_kinds"] = {k: round(sum(v) / len(v), 4) for k, v in sorted(kinds.items())}
	row["score_worst"] = round(min(sets), 4) if sets else float("nan")
	row["mean_vs_baseline"] = round((sum(rewards) - sum(baselines)) / len(rewards), 4)
	counts = failure_counts([])  # (every name, as over no record)
	for _, part, _ in reduced:
		add_failure_counts(counts, part)
	row.update(failure_modes(counts=counts))
	row["failed_battles"] = failed
	row["seconds"] = round(time.time() - started, 1)
	row["rewards"] = {(g.our_side, g.game_seed, eval_set(g)): s.reward for g, s in zip(games, summaries)}  # (not a column: for paired comparisons)
	return row


def upgrade_csv(path, columns):
	"""Rewrite a log written by an older version with the current columns (missing ones empty), so a resumed run appends cleanly."""
	with path.open(newline="") as f:
		reader = csv.DictReader(f)
		if reader.fieldnames == columns:
			return
		rows = list(reader)
	with path.open("w", newline="") as f:
		writer = csv.DictWriter(f, columns, extrasaction="ignore")
		writer.writeheader()
		writer.writerows({c: row.get(c, "") for c in columns} for row in rows)


def write_traces(out, epoch, label, records):
	"""Readable traces (trace.py) of a few battles, to see what the model does: <run>/traces/epoch_<epoch>_<label>.txt
	(a few KB each)."""
	folder = out / "traces"
	folder.mkdir(exist_ok=True)
	(folder / f"epoch_{epoch:05d}_{label}.txt").write_text("\n\n".join(trace(r) for r in records) + "\n")


def resolve_device(name):
	if name != "auto":
		return torch.device(name)
	if torch.cuda.is_available():
		return torch.device("cuda")
	if torch.backends.mps.is_available():
		return torch.device("mps")
	return torch.device("cpu")


def to_device(batch, device):
	"""A collated batch (nested dicts of tensors) on device."""
	if isinstance(batch, dict):
		return {key: to_device(value, device) for key, value in batch.items()}
	return batch.to(device)


def select(batch, index):
	"""The rows `index` of a collated batch (nested dicts of tensors)."""
	if isinstance(batch, dict):
		return {key: select(value, index) for key, value in batch.items()}
	return batch[index]


def cpu_copy(model):
	"""A CPU copy of the model, for the ONNX export (the battles run the model on the CPU)."""
	return copy.deepcopy(model).cpu()


class Producer:
	"""The source of training data: plays an epoch's battles in a background thread, so that playing (VCMI, on the
	CPU) and training (torch, on the GPU) overlap. start(epoch, model_file) begins; take() waits for the records."""

	def __init__(self, play_epoch):
		self._play_epoch = play_epoch
		self._thread, self._result = None, None

	def start(self, epoch, model_file):
		def run():
			try:
				self._result = (self._play_epoch(epoch, model_file), None)
			except BaseException as error:  # re-raised by take() in the training thread
				self._result = (None, error)

		self._thread = threading.Thread(target=run, daemon=True)
		self._thread.start()

	def take(self):
		self._thread.join()
		records, error = self._result
		self._thread, self._result = None, None
		if error:
			raise error
		return records


def model_kwargs(config):
	"""The model's constructor arguments, saved in checkpoints (model.build_model rebuilds the model from them)."""
	if config.model_architecture in ("v2", "v3"):
		return {"architecture": config.model_architecture, "dim": config.model_dim, "layers": config.model_layers}
	return {"architecture": "v1", "dim": config.model_dim, "layers": config.model_layers, "mask_features": config.model_mask_features, "chain_final_value": config.model_chain_final_value, "kill_rule": config.model_kill_rule}


class WeightAverage:
	"""One running average of a model's weights, updated after each update: average = d * average + (1 - d) * weights,
	d = min(decay, (1 + n) / (10 + n)) after n updates (a short average while there are few, as in TensorFlow's
	ExponentialMovingAverage). A single copy of the parameters on the model's device, one fused op per update; the
	buffers are constants, copied with the model."""

	def __init__(self, model, decay, state=None, updates=0):
		self.decay, self.updates = decay, updates
		self.model = copy.deepcopy(model).eval()
		for p in self.model.parameters():
			p.requires_grad_(False)
		if state is not None:
			self.model.load_state_dict(state)

	@torch.no_grad()
	def update(self, model):
		d = min(self.decay, (1 + self.updates) / (10 + self.updates))
		torch._foreach_lerp_(list(self.model.parameters()), [p.detach() for p in model.parameters()], 1 - d)
		self.updates += 1


def value_gains(model):
	"""{value_gain_<kind>: its gain} of the model's value priors (model.VALUE_PRIOR_KINDS; none for older architectures)."""
	heads = getattr(model, "actions", None)
	if not hasattr(heads, "value_gains"):
		return {}
	with torch.no_grad():
		gains = VALUE_PRIOR_GAIN ** torch.tanh(VALUE_PRIOR_STEP * heads.value_gains.detach().float().cpu())
	return {f"value_gain_{kind}": round(float(g), 4) for kind, g in zip(VALUE_PRIOR_KINDS, gains)}


GRADIENT_CHECK_EVERY = 5  # updates between gradient health checks (trunk_gradients), on an update's first minibatch
CAMPAIGN_WAIT_SECONDS = 120  # learner "turns": the longest a campaign update that is ready waits behind battle updates


def trunk_gradients(model, main, foresight):
	"""Gradient health on one minibatch, without touching .grad: the trunk's gradient norm from the PPO losses (main) and
	from the foresight's, their cosine, and the share of the model's parameters neither loss reaches (an exactly zero
	gradient: a path cut off). The foresight's gradient should be a fraction of the main one's, not dominate it."""
	trunk = [p for p in model.trunk.parameters() if p.requires_grad]
	params = [p for p in model.parameters() if p.requires_grad]
	g_main = torch.autograd.grad(main, params, retain_graph=True, allow_unused=True)
	g_fore = torch.autograd.grad(foresight, params, retain_graph=True, allow_unused=True)
	index = {id(p): i for i, p in enumerate(params)}
	flat = lambda grads: torch.cat([(grads[index[id(p)]] if grads[index[id(p)]] is not None else torch.zeros_like(p)).flatten() for p in trunk])  # noqa: E731
	a, b = flat(g_main), flat(g_fore)
	names = {id(p): name for name, p in model.named_parameters()}
	dead = [names[id(p)] for p, x, y in zip(params, g_main, g_fore) if (x is None or not bool(x.any())) and (y is None or not bool(y.any()))]
	if dead:  # (heads the minibatch never used, embeddings of ids it never saw; a part always here is a path cut off)
		print("gradients: none reach " + ", ".join(sorted({".".join(n.split(".")[:3]) for n in dead})), flush=True)
	dead = len(dead)
	return {
		"grad_trunk_main": round(float(a.norm()), 6),
		"grad_trunk_foresight": round(float(b.norm()), 6),
		"grad_trunk_cosine": round(float(torch.nn.functional.cosine_similarity(a, b, dim=0)), 4),
		"grad_dead_share": round(dead / max(len(params), 1), 4),
	}


def load_optimizer(optimizer, model, state):
	"""The checkpoint's optimizer state, Adam's moments by parameter name into make_optimizer's groups (2026-11-06: one
	group became BATTLE_GROUPS' three; the groups' hyperparameters stay the optimizer's). A checkpoint from before
	parameters were added (2026-10-29: the value priors, model.VALUE_PRIOR_KINDS) or reshaped (2026-11-05: the type
	rules' shot features) keeps the moments of the parameters it had at their shapes; the others start fresh. Before
	2026-11-06 a checkpoint's one group named none: its parameters were the model's, in its order, that it had."""
	saved = state["optimizer"]
	names = [name for name, _ in model.named_parameters()]
	shapes = dict((name, p.shape) for name, p in model.named_parameters())
	if all("param_names" in group for group in saved["param_groups"]):
		if any(len(group["param_names"]) != len(group["params"]) for group in saved["param_groups"]):
			raise ValueError("the checkpoint's optimizer groups name a different number of parameters than they hold")
		saved_names = [name for group in saved["param_groups"] for name in group["param_names"]]
	else:
		saved_names = [name for name in names if name in state["model"]]  # the checkpoint's parameters, in its order
		if len(saved["param_groups"]) != 1 or len(saved_names) != len(saved["param_groups"][0]["params"]):
			raise ValueError(f"the checkpoint's optimizer has {sum(len(g['params']) for g in saved['param_groups'])} parameters in {len(saved['param_groups'])} groups, its model {len(saved_names)}")
	flat = [i for group in saved["param_groups"] for i in group["params"]]
	reshaped = [name for name, i in zip(saved_names, flat) if i in saved["state"] and name in shapes and "exp_avg" in saved["state"][i] and saved["state"][i]["exp_avg"].shape != shapes[name]]
	if reshaped:
		print("optimizer: fresh moments for the parameters whose shape changed: " + ", ".join(reshaped), flush=True)
		saved = {**saved, "state": {i: s for name, i in zip(saved_names, flat) if (s := saved["state"].get(i)) is not None and name not in reshaped}}
	fresh, gone = moments_by_name(optimizer, model, saved, saved_names)
	if fresh or gone or reshaped or len(saved["param_groups"]) != len(optimizer.param_groups):
		print(f"optimizer: Adam's moments kept by name into the groups {', '.join(g.get('name', '?') for g in optimizer.param_groups)}; fresh for {len(fresh)} new: " + ", ".join(fresh) + (f"; dropped for the gone: {', '.join(gone)}" if gone else ""), flush=True)


def save_atomically(state, path):
	"""torch.save to path whole or not at all: written beside it, then renamed over it, so a stop or a crash while it is
	written leaves the file as it was, never a torn one (2026-11-04: a copy of the campaign's checkpoint_latest.pt taken
	while it was written could not be read, and a run resumes from that file)."""
	tmp = f"{path}.tmp"
	torch.save(state, tmp)
	os.replace(tmp, path)


def save_checkpoint(path, model, optimizer, epoch, config, elapsed=0.0, lr_scale=1.0, value_ev=None, average=None, clips=None):
	"""elapsed: the training's seconds so far (run_hours counts them across resumes); lr_scale: the KL control's;
	value_ev: the smoothed explained variance the window credit's outcome share follows; average: the WeightAverage
	(saved as "average", the weights the evals played; "model" is the trained weights the optimizer goes on from);
	clips: {"grad_clips", "clip_samples"} (config.grad_clip_by_group's calibration)."""
	extra = {"average": average.model.state_dict(), "average_updates": average.updates} if average else {}
	extra.update(clips or {})
	save_atomically({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch, "model_kwargs": model_kwargs(config), "elapsed": elapsed, "lr_scale": lr_scale, "value_ev": value_ev, **extra}, path)


def weights_md5(model):
	"""The md5 of the model's parameters and persistent buffers, in state_dict order (config.battle_frozen's proof)."""
	import hashlib

	digest = hashlib.md5()
	for name, tensor in model.state_dict().items():
		digest.update(name.encode())
		digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
	return digest.hexdigest()[:12]


FROZEN_DROPPED = [0]  # (config.battle_frozen: the takes whose battles were dropped; for the tests)


def train(config, resume=False):
	out = run_dir(config, new=not resume)
	out.mkdir(parents=True, exist_ok=True)
	(out / "config.txt").write_text("\n".join(f"{k} = {v}" for k, v in asdict(config).items()) + "\n")
	torch.manual_seed(config.seed)
	device = resolve_device(config.device)
	if device.type == "cuda" and config.tf32:  # (the trainer's matmuls, both models': every graph is captured after this)
		torch.backends.cuda.matmul.allow_tf32 = True
		torch.backends.cudnn.allow_tf32 = True
	learner_cpus = getattr(getattr(config, "campaign", None), "learner_cpus", "")
	if learner_cpus and hasattr(os, "sched_setaffinity"):  # (campaign.learner_cpus: this process and what it starts after, the loader workers among them)
		from campaign_model.play import cpu_list

		os.sched_setaffinity(0, cpu_list(learner_cpus))
		torch.set_num_threads(max(1, len(os.sched_getaffinity(0))))  # (torch's CPU pool was sized at import for every CPU: 24 threads on 2 would thrash)
		print(f"cpus: the trainer kept on {sorted(os.sched_getaffinity(0))}, torch's CPU threads {torch.get_num_threads()}", flush=True)
	if device.type == "cuda" and config.cuda_memory_fraction > 0:
		torch.cuda.set_per_process_memory_fraction(config.cuda_memory_fraction, device.index if device.index is not None else torch.cuda.current_device())  # (an index: "cuda" alone is refused)
		print(f"cuda: this process holds {config.cuda_memory_fraction:.0%} of the GPU's {torch.cuda.get_device_properties(device).total_memory / 2**30:.1f} GB at most", flush=True)
	architecture = model_kwargs(config)
	model = build_model(architecture).to(device)
	optimizer = make_optimizer(model, config)
	first_epoch = 1
	elapsed_before = 0.0
	lr_scale = 1.0  # the KL control's (target_kl)
	value_ev = None  # the value head's explained variance (credit_check), smoothed: sets the window credit's outcome share
	grad_clips, clip_samples = None, []  # (config.grad_clip_by_group) the groups' clips once calibrated, the calibration's steps' norms till then
	latest = out / "checkpoint_latest.pt"
	state = {}
	if resume and latest.exists():
		state = torch.load(latest, map_location=device)
		architecture = state.get("model_kwargs", {})
		model = build_model(architecture).to(device)  # the architecture the run was started with
		optimizer = make_optimizer(model, config)
		model.load_state_dict(state["model"])
		load_optimizer(optimizer, model, state)
		first_epoch = state["epoch"] + 1
		elapsed_before = state.get("elapsed", 0.0)
		lr_scale = state.get("lr_scale", 1.0)
		value_ev = state.get("value_ev")
		grad_clips, clip_samples = state.get("grad_clips"), state.get("clip_samples", [])
		print(f"resuming after epoch {state['epoch']} ({elapsed_before / 3600:.2f} h)")
	elif config.init_from:  # a new run going on from another's checkpoint
		source = Path(config.init_from)
		state = torch.load(source, map_location=device)
		architecture = state.get("model_kwargs", {})
		model = build_model(architecture).to(device)
		optimizer = make_optimizer(model, config)
		model.load_state_dict(state["model"])
		load_optimizer(optimizer, model, state)
		first_epoch = state["epoch"] + 1  # its numbering goes on, so its league snapshots keep their versions
		lr_scale = state.get("lr_scale", 1.0)
		value_ev = state.get("value_ev")
		(out / "models").mkdir(parents=True, exist_ok=True)
		for snapshot in (source.parent / "models").glob("snapshot_*.pt"):  # the league's past versions
			if int(snapshot.stem.split("_")[1]) <= state["epoch"] and not (out / "models" / snapshot.name).exists():
				shutil.copy2(snapshot, out / "models" / snapshot.name)
		for baseline in source.parent.glob("eval_baseline*.csv"):  # (eval_baseline recomputes them if the sets differ)
			if not (out / baseline.name).exists():
				shutil.copy2(baseline, out / baseline.name)
		print(f"starting from {source} (epoch {state['epoch']})")
	use_fused(optimizer)
	if stale_clips(grad_clips, config.grad_clip_since):  # (a recalibration: config.grad_clip_since)
		print(f"the gradient clips of update {grad_clips.get('version', '?')} measured again (grad_clip_since {config.grad_clip_since})", flush=True)
		grad_clips, clip_samples = None, []
	if clip_settings(config.grad_clip_groups):  # (the groups' clips by hand, over any calibrated ones)
		grad_clips = clip_settings(config.grad_clip_groups)
	# (a run from another's checkpoint keeps its average only on a resume: a new run averages from its start)
	average = WeightAverage(model, config.weight_average, *((state["average"], state["average_updates"]) if resume and "average" in state else ())) if config.weight_average else None

	battle_map = None if config.generator else play.build_map(config.scenario, variant=config.run)
	reward_config, advantage_config, ppo_config = config.reward, config.advantage, config.ppo
	progress = out / "progress.csv"
	if not progress.exists() or not resume:
		with progress.open("w", newline="") as f:
			csv.writer(f).writerow(COLUMNS)
	else:
		upgrade_csv(progress, COLUMNS)
		if value_ev is None:  # a checkpoint from before value_ev was kept: the last updates' explained variance
			evs = [(float(r["attack_value_ev"]) + float(r["defence_value_ev"])) / 2 for r in list(csv.DictReader(progress.open()))[-10:] if r.get("attack_value_ev") not in (None, "", "nan") and r.get("defence_value_ev") not in (None, "", "nan")]
			value_ev = sum(evs) / len(evs) if evs else None
	if getattr(config, "battle_frozen", False):  # (a frozen battle model: nothing of its own to chart, no folder)
		from campaign_model.tb_filter import NullWriter

		writer = NullWriter()
	else:
		writer = SummaryWriter(out / "tensorboard" / "run")  # one folder for the whole run: a resume goes on with the same line
	eval_csv = out / "eval.csv"
	if not eval_csv.exists() or not resume:
		with eval_csv.open("w", newline="") as f:
			csv.writer(f).writerow(EVAL_COLUMNS)
	else:
		upgrade_csv(eval_csv, EVAL_COLUMNS)

	opponents = [replace(config, eval_opponent=name) for name in (config.eval_opponent, *config.eval_extra_opponents)]
	baselines = [eval_baseline(model, out, battle_map, c, eval_name(c, config.eval_opponent)) for c in opponents] if config.eval_every else []
	for c in opponents[1:]:
		path = out / f"eval{eval_name(c, config.eval_opponent)}.csv"
		if not path.exists() or not resume:
			with path.open("w", newline="") as f:
				csv.writer(f).writerow(EVAL_COLUMNS)
		else:  # (it was not: the rows after a resume that added columns did not fit its header)
			upgrade_csv(path, EVAL_COLUMNS)
	if resume and (out / "eval_live.csv").exists():  # (the same for the live weights' evals: 2026-10-28 review)
		upgrade_csv(out / "eval_live.csv", EVAL_COLUMNS)

	def evaluate_now(epoch, scored=None, live_weights=None, stop=None):
		"""Every eval opponent's eval round; the score of the model is their mean, each opponent counting the same
		(eval/total_score in TensorBoard, eval_total.csv; each opponent's own rows under eval_<opponent>/). scored: the
		weights scored (the average's, else the trained ones: now, unless given); live_weights: the trained weights for
		eval_live (now, unless given: None when there is no average to compare); stop: play_eval's."""
		if any(c.eval_opponent == "MMAI" for c in opponents) and "mmai" not in play.active_mods():  # it would play as BattleAI
			raise RuntimeError(f"the MMAI mod is not active ({play.USER_DIR / 'config' / 'modSettings.json'}): MMAI would fall back to BattleAI")
		if scored is None:
			scored = average.model if average else model
			live_weights = model if average and average.updates and config.eval_live else None
		rows = {c.eval_opponent: evaluate_against(epoch, c, baseline, scored, stop) for c, baseline in zip(opponents, baselines)}
		if live_weights is not None:  # the trained weights on the same battles: the average's test
			live = eval_round(live_weights, epoch, out, battle_map, opponents[0], baselines[0], "_live", stop)  # (its own traces)
			with (out / "eval_live.csv").open("a", newline="") as f:
				if f.tell() == 0:
					csv.writer(f).writerow(EVAL_COLUMNS)
				csv.writer(f).writerow([live[c] for c in EVAL_COLUMNS])
			log_eval_tensorboard(writer, live, "live")
			ours, theirs = rows[opponents[0].eval_opponent]["rewards"], live["rewards"]
			diff = np.array([ours[k] - theirs[k] for k in ours if k in theirs])
			if len(diff) > 1:
				writer.add_scalar("eval_details/average_minus_live", float(diff.mean()), epoch)
				print(f"eval  {epoch:4d}  average - live weights vs {opponents[0].eval_opponent}: {diff.mean():+.4f} +- {diff.std(ddof=1) / np.sqrt(len(diff)):.4f} over {len(diff)} battles (live: total score {live['total_score']:+.3f})", flush=True)
		scores = {name: row["total_score"] for name, row in rows.items()}
		total = round(sum(scores.values()) / len(scores), 4)
		balanced = round(sum(row["score_balanced"] for row in rows.values()) / len(rows), 4)
		worst = round(min(row["score_worst"] for row in rows.values()), 4)  # the worst set against any opponent
		writer.add_scalar("eval_details/balanced_score", balanced, epoch)
		writer.add_scalar("eval_details/worst_set", worst, epoch)
		path = out / "eval_total.csv"
		new = not path.exists()
		with path.open("a", newline="") as f:
			if new:
				csv.writer(f).writerow(["epoch", "total_score", *(f"vs_{name}" for name in scores)])
			csv.writer(f).writerow([epoch, total, *scores.values()])
		writer.add_scalar(EVAL_TAB, total, epoch)
		writer.flush()
		print(f"eval  {epoch:4d}  TOTAL SCORE {total:+.3f}  (" + ", ".join(f"vs {name} {score:+.3f}" for name, score in scores.items()) + f")  balanced {balanced:+.3f}  worst set {worst:+.3f}", flush=True)

	def evaluate_against(epoch, config_for, baseline, scored, stop=None):
		row = eval_round(scored, epoch, out, battle_map, config_for, baseline, stop=stop)
		if average and pool:  # the weights it just scored (eval.onnx) play the campaign evals' battles too
			staged = pool.models / "average.onnx.tmp"
			shutil.copyfile(out / "eval.onnx", staged)
			os.replace(staged, pool.models / "average.onnx")
			pool.eval_model = pool.models / "average.onnx"
		with (out / f"eval{eval_name(config_for, config.eval_opponent)}.csv").open("a", newline="") as f:
			csv.writer(f).writerow([row[c] for c in EVAL_COLUMNS])
		log_eval_tensorboard(writer, row, config_for.eval_opponent)
		if row["shooter_not_shooting"] > SHOOTER_IDLE_LIMIT:  # (nan compares false)
			print(f"eval  {epoch:4d}  FAILURE vs {config_for.eval_opponent}: shooters idle in {row['shooter_not_shooting']:.3f} of their full-damage chances, over {SHOOTER_IDLE_LIMIT} (greedy: the model or the metric is wrong)", flush=True)
		print(f"eval  {epoch:4d}  total score {row['total_score']:+.3f}  vs {config_for.eval_opponent}, greedy: attack won {row['attack_win_rate']:.2f} {row['attack_reward']:+.3f} ({row['attack_vs_baseline']:+.3f} vs its own)  defence won {row['defence_win_rate']:.2f} {row['defence_reward']:+.3f} ({row['defence_vs_baseline']:+.3f} vs its own)  {row['seconds']}s"
			f"  | sets: " + ", ".join(f"{k} {row[f'score_{k}']:+.3f}" for k in EVAL_SETS if row[f"score_{k}"] == row[f"score_{k}"]) +
			f"  | failures: escape ahead {row['escape_while_ahead']}, shooter idle {row['shooter_not_shooting']} (defend {row.get('shooter_idle_defend')}, move {row.get('shooter_idle_move')}, wait {row.get('shooter_idle_wait')}), worthless cast {row['worthless_cast']}, cast skipped on loss {row['cast_skipped_on_loss']}"
			+ ("  | tricks: " + ", ".join(f"{k} {v:+.3f}" for k, v in row["hard_kinds"].items()) if row.get("hard_kinds") else ""), flush=True)
		return row

	class BackgroundEval:
		"""An actor run's battle eval rounds, one at a time in a thread beside training (start). Its error is raised in the
		training thread (error, checked after each update); finished: when the last one ended (eval_minutes counts from
		then, as from a stopped run's eval); join waits for one playing, close stops it (no new battle starts)."""

		def __init__(self):
			self.thread, self.error, self.finished, self.stop = None, None, None, threading.Event()

		def running(self):
			return self.thread is not None and self.thread.is_alive()

		def start(self, epoch, scored, live_weights):
			def run():
				try:
					evaluate_now(epoch, scored, live_weights, self.stop)
				except EvalStopped:
					print(f"eval  {epoch:4d}  stopped with the run: its unplayed rounds have no row, and it no total", flush=True)
				except BaseException as error:  # raised in the training thread after its next update
					self.error = error
				finally:
					self.finished = time.monotonic()

			print(f"eval  {epoch:4d}  playing beside training", flush=True)
			self.thread = threading.Thread(target=run, daemon=True)
			self.thread.start()

		def join(self):
			if self.thread is not None:
				self.thread.join()

		def close(self):
			self.stop.set()
			if self.thread is not None:
				self.thread.join(timeout=600)

	evals, eval_pending = BackgroundEval(), False
	pool = None  # (the actors start after the first eval: evaluate_against reads it)
	if config.eval_every and (first_epoch == 1 or (config.init_from and not resume)):
		evaluate_now(first_epoch - 1)  # the model as the run starts
	settings = (("ALPHA_BATTLE_SEARCH_SIMULATIONS", str(config.search_simulations)),) if config.search_simulations > 0 else ()

	def epoch_games(epoch):
		"""(the epoch's games, files to delete after they are played)"""
		if config.generator:  # new random battles every epoch, the same for a given (seed, epoch)
			rng = random.Random(1_000_003 * (config.seed + 1) + epoch)
			scenarios = [generator.sample(rng) for _ in range(config.games_per_side)]
			sides = (0,) if config.opponent == play.SELF_PLAY else (0, 1)
			games, files = generated_games(scenarios, f"epoch_{epoch}", config, our_sides=sides, opponent=config.opponent, settings=settings)
			return [replace(g, sampler_seed=2 * epoch * config.games_per_side + i) for i, g in enumerate(games)], files
		seeds = random.Random(epoch)
		seed_for = lambda side: seeds.randrange(1, 2**31) if config.random_seeds else config.game_seeds[side]
		if config.opponent == play.SELF_PLAY:  # each battle records both sides: half the battles with each side's seed
			return [
				play.Game(config.scenario, our_side=0, opponent=play.SELF_PLAY, game_seed=seed_for(g % 2), sampler_seed=2 * epoch * config.games_per_side + g, ai=config.ai, map=battle_map, settings=settings)
				for g in range(config.games_per_side)
			], []
		return [
			play.Game(config.scenario, our_side=side, opponent=config.opponent, game_seed=seed_for(side), sampler_seed=(2 * epoch + side) * config.games_per_side + g, ai=config.ai, map=battle_map, settings=settings)
			for side in (0, 1)
			for g in range(config.games_per_side)
		], []

	def play_epoch(epoch, model_path):
		record_root = out / "records" / f"epoch_{epoch}" if config.keep_records else None
		games, files = epoch_games(epoch)
		try:
			return play_with_retries(games, model_path, record_root, config, f"epoch {epoch}")
		finally:
			for path in files:
				path.unlink(missing_ok=True)

	# The model plays from one of two ONNX files: while battles run with one, the next export goes to the other
	model_files = [out / "model_a.onnx", out / "model_b.onnx"]
	current = 0
	pool = supply = campaign = None
	if config.actors:  # the supply's workers play all the time (supply.py); each update takes its battles from the pool's buffer
		from .actors import ActorPool, inference_device, records_of
		from .inference import InferenceServer
		from .supply import Supply

		server, stores = None, {}
		if config.inference_batch_wait_ms > 0:
			os.environ["ALPHA_INFERENCE_BATCH_WAIT_MS"] = str(config.inference_batch_wait_ms)  # (read by the server processes)
		if config.inference_endpoints:  # other machines' servers play every game here: no GPU process but this one
			from campaign_model.learner import campaign_model_kwargs
			from .inference import ModelStore, parse_endpoints

			endpoints = parse_endpoints(config.inference_endpoints)
			if "battle" in endpoints:
				stores["battle"] = ModelStore("battle", endpoints["battle"], architecture)
			if config.campaign.games and "campaign" in endpoints:
				stores["campaign"] = ModelStore("campaign", endpoints["campaign"], campaign_model_kwargs(config.campaign, out, resume))
			# (a family without endpoints gets a server here, on inference_device: e.g. the battle model's on the CPU, the
			# campaign's on the other machine whose cores it saturates, 2026-10-30)
			print(f"inference: {config.inference_endpoints} served elsewhere" + (f"; {', '.join(f for f in ('battle', 'campaign') if f not in stores and (f == 'battle' or config.campaign.games))} served here on {config.inference_device}" if len(stores) < 1 + bool(config.campaign.games) else ""), flush=True)
		elif config.inference == "server" and config.campaign.games and inference_device(config.campaign.inference_device) == inference_device(config.inference_device):
			# One server process for both models (one GPU context: on a Windows GPU the trainer loses a time slice to
			# every other process with work, 2026-10-30), when both are to run on the same device. On different ones
			# (campaign.inference_device) each gets its own, as without endpoints below: the campaign's settings were
			# ignored, its model served on the battle's 3 CPU processes (the 2026-10-31 review)
			from campaign_model.learner import campaign_model_kwargs

			from . import play as battle_play
			from .remote import BATTLE_PORT

			battle_play.SOCKET_DIR.mkdir(parents=True, exist_ok=True)
			device_name = inference_device(config.inference_device)
			processes = config.inference_processes or (1 if device_name != "cpu" else max(1, (os.cpu_count() or 4) // 5))
			server = InferenceServer(
				battle_play.SOCKET_DIR / f"infer-{os.getpid()}.sock", device=device_name, families=("battle", "campaign"), model_kwargs={"battle": architecture, "campaign": campaign_model_kwargs(config.campaign, out, resume)},
				threads=config.inference_threads, processes=processes, tcp_port=config.remote_port + BATTLE_PORT if config.remote_port else 0,
			)
		pool = ActorPool(config, out, generated_games, architecture, trained_epochs=first_epoch - 1, server=stores.get("battle") or (server.view("battle") if server else None))
		pool.publish(model)
		if resume:
			pool.load_buffer(out / "battle-buffer.pt")
	if config.campaign.games:  # the campaign model, trained alongside: its games' battles are our real battles
		if not pool or not pool.server:
			raise ValueError("campaign training needs actors=true and inference=server")
		from campaign_model.learner import CampaignLearner

		try:
			campaign = CampaignLearner(config.campaign, out, device if config.campaign.device == "auto" else torch.device(config.campaign.device), pool, resume=resume, server=stores.get("campaign") or (server.view("campaign") if server else None))
			campaign.start()
		except BaseException:
			if campaign:
				campaign.close()
			pool.close()
			raise
	if pool:
		supply = Supply(config, out, pool, campaign)
		supply.start()
		if campaign and campaign.eval_due():  # the campaign model as the run starts, against Nullkiller2 (beside training)
			campaign.start_eval(first_epoch - 1)
	hub = None
	if config.remote_port and pool:  # workers on other machines
		from .remote import Hub

		hub = Hub(config, pool, campaign)
	if not pool:
		export(cpu_copy(model), model_files[current])
		producer = Producer(play_epoch)
		producer.start(first_epoch, model_files[current])
	# The run's time (run_hours, the learning rate's schedule, eval_minutes) on the monotonic clock: it stands still
	# while the machine sleeps (a closed lid stole 2.3 of v15-window's 11 hours and decayed its rate as if they ran)
	run_started, last_eval = time.monotonic(), time.monotonic()
	if resume and (out / "eval_total.csv").exists():  # the next eval eval_minutes after the last one, not after the resume
		last_eval -= time.time() - (out / "eval_total.csv").stat().st_mtime
	elapsed = lambda: elapsed_before + time.monotonic() - run_started
	last_campaign = time.monotonic()  # (learner "turns": when the campaign's last update ended)
	signal_probe = SignalShare(context=signal_context(config)) if config.signal_share else None  # (the honest signal reading: optim.SignalShare)
	games_reading = GamesRestedOn()
	if signal_probe is not None and resume and state.get("signal_share"):  # (its S as the last checkpoint left it)
		signal_probe.load_state_dict(state["signal_share"])
	replay = aux_phase = None  # (config.aux_value: the value's own phase, aux_value.py)
	aux_readings = {}
	if config.aux_value and pool is not None:
		from .aux_value import AuxValuePhase, ValueReplay, aux_allowed, guarded_run

		replay = ValueReplay(config.aux_replay_decisions, config.aux_replay_age, config.aux_per_battle, seed=first_epoch)
		groups = battle_parameter_groups(model)
		aux_phase = AuxValuePhase(groups, {name: battle_group_lr({"name": name}, config) * config.aux_lr_factor for name in groups}, betas=(0.9, config.adam_beta2), kl_max=config.aux_kl_max)
		if resume and state.get("aux_optimizer"):  # (its Adam as the last checkpoint left it: a restart does not start it cold)
			aux_phase.load_state_dict(state["aux_optimizer"])
		pool.replay = replay  # (its memory in the trainer's census)

	def checkpoint_extras():
		"""What a checkpoint keeps beside the model and the optimizer: the clips' calibration, the value phase's Adam."""
		return {
			"grad_clips": grad_clips, "clip_samples": clip_samples,
			**({"aux_optimizer": aux_phase.state_dict()} if aux_phase is not None else {}),
			**({"signal_share": signal_probe.state_dict()} if signal_probe is not None else {}),
		}

	for group in optimizer.param_groups:
		group["betas"] = (group["betas"][0], config.adam_beta2)
	frozen_md5 = weights_md5(model) if config.battle_frozen else None
	if config.battle_frozen:
		print(f"battle frozen: no battle updates, no battle loader; the battle weights' md5 {frozen_md5}", flush=True)
	try:
		for epoch in itertools.count(first_epoch):
			if (config.run_hours and elapsed() >= config.run_hours * 3600) or (not config.run_hours and epoch > config.epochs):
				break
			started = time.time()
			if config.lr_schedule == "linear":
				done = min(1.0, elapsed() / (config.run_hours * 3600)) if config.run_hours else (epoch - 1) / config.epochs
				for group in optimizer.param_groups:
					group["lr"] = battle_group_lr(group, config, lr_scale, 1 - (1 - config.lr_final_fraction) * done)
			elif config.target_kl:
				for group in optimizer.param_groups:
					group["lr"] = battle_group_lr(group, config, lr_scale)
			actor_stats, items = {}, None
			if pool:
				# Whichever is ready first: the battles of an update, or (learner "turns") a campaign update while they are not
				while items is None:
					items, actor_stats = pool.take(config.decisions_per_update, stop=(lambda: campaign.ready()) if campaign and config.campaign.learner == "turns" else None)
					if items is None:
						if campaign.step(epoch - 1):
							last_campaign = time.monotonic()
							if config.battle_frozen:  # (the proof the battle model did not move, after each campaign update)
								print(f"battle frozen: the battle weights' md5 {weights_md5(model)} (at the start {frozen_md5})", flush=True)
						campaign.check()
					if config.battle_frozen:  # (frozen: the battles are dropped, the loop only serves the campaign)
						items = None
						FROZEN_DROPPED[0] += 1
						if campaign:
							campaign.check()
							if campaign.eval_due():
								campaign.start_eval(epoch - 1)
				records = []
			else:
				records = producer.take()
			waited = time.time() - started
			if not pool and config.prefetch and epoch < config.epochs:
				producer.start(epoch + 1, model_files[current])  # with the model before this epoch's update
			# How far the credit trusts the value head (its smoothed explained variance): the outcome's share falls with it,
			# and so does the round heads' share of what the policy maximizes (AdvantageConfig.policy_heads)
			a = config.advantage
			trust = min(1.0, max(0.0, (value_ev if value_ev is not None else 0.0) / a.outcome_share_full_ev))
			if advantage_config.credit == "window" and a.outcome_share_max > a.outcome_share:
				advantage_config = replace(advantage_config, outcome_share=a.outcome_share_max - (a.outcome_share_max - a.outcome_share) * trust)
			if a.fade_round_heads:
				advantage_config = replace(advantage_config, policy_heads=tuple(w * (1 - trust) for w in a.policy_heads[:-1]) + (a.policy_heads[-1],))
			if pool:  # the workers prepared each battle's arrays (supply.prepare): joined, the advantages normalised over the update
				from .supply import assemble

				batch_all, summaries = assemble(items, advantage_config, device=device if device.type == "cuda" else None, length_scale=config.battle_length_scale)  # (the sparse inputs dense on the GPU: supply.dense_on)
				if replay is not None and aux_phase is not None:
					replay.add(items, pool.version)  # (a few decisions of each battle, for the value's own phase)
				n_examples = int(batch_all["advantage"].shape[0]) if batch_all is not None else 0
			else:
				loader, summaries, _ = make_dataloader(records, config.batch_size, True, reward_config, advantage_config)
				examples = loader.dataset
				batch_all = collate(examples, widen=False) if examples else None
				n_examples = len(examples)

			weights_before = flat_weights(model)
			parts_sum, batches = {key: torch.zeros((), device=device) for key in ("policy", "value", "entropy", "entropy_base", "below_floor", "approx_kl", "clip_fraction", *(f"foresight_{k}" for k in FORESIGHT_PARTS))}, 0
			gradient_check = {}
			trained = time.time()
			model.train()
			examples = range(n_examples)  # (its length: the update's decisions)
			# Every decision of the epoch, moved to the GPU once, its int64 inputs as int32 (half the bytes to stack and to move:
			# 1.9 GB of a 3,200-decision update in int64), widened a minibatch at a time
			epoch_data = to_device(batch_all, device) if n_examples else None
			batch_all = None
			marks = [time.time()]
			# Every tensor shape on the GPU is fixed: MPS keeps a compiled graph per shape (~100 MB each, never freed), so
			# a last batch of a new size every epoch filled memory and swap. The last chunk repeats its last decision;
			# each pass leaves out its last partial batch (a different one each pass).
			if epoch_data is not None and hasattr(model, "facts"):  # the features: once per decision, not once per pass
				# Filled in place, a chunk at a time: a torch.cat of the chunks held the features twice at its peak (several
				# GB on Apple's GPU at ~3,200 decisions: the perf session's measurement, 2026-10-30)
				facts = None
				for i in range(0, len(examples), 256):
					chunk = model.facts(widened(select(epoch_data["inputs"], torch.arange(i, i + 256, device=device).clamp(max=len(examples) - 1))))
					if facts is None:
						facts = {key: value.new_empty((len(examples),) + tuple(value.shape[1:])) for key, value in chunk.items()}
					rows = min(256, len(examples) - i)
					for key, value in chunk.items():
						facts[key][i : i + rows] = value[:rows]
					del chunk
				epoch_data["facts"] = facts
			fresh_value, fresh_value_weighted, fresh_by_source = float("nan"), float("nan"), {}
			if epoch_data is not None:
				# The KL control's anchor: this update's actions under the model as the update starts. Measured against the
				# policy that played (old_log_prob, about one version back), the previous update's own move counted as
				# this one's: 44 of v15-window's updates stopped after one step, most right after a full update
				# The same pass measures the value loss on these battles before the update learns from them (VALUE_LOSS_TAB)
				with torch.no_grad():
					anchors, excess = [], []
					for i in range(0, len(examples), 256):
						index = torch.arange(i, i + 256, device=device).clamp(max=len(examples) - 1)
						rows = select(epoch_data, index)
						out_rows = model(widened(rows["inputs"]), rows["facts"]) if "facts" in rows else model(widened(rows["inputs"]))
						anchors.append(log_prob(out_rows, rows["action"]))
						excess.append(value_excess(out_rows, rows["value_labels"], ppo_config))
					epoch_data["anchor_log_prob"] = torch.cat(anchors)[: len(examples)]
					# (the series with the weights as they were before battle_length_scale: its meaning kept; the weighted apart)
					base_weight = epoch_data.get("weight_base", epoch_data.get("weight"))
					fresh_value = float(weighted_mean(torch.cat(excess)[: len(examples)], base_weight))
					fresh_value_weighted = float(weighted_mean(torch.cat(excess)[: len(examples)], epoch_data.get("weight")))
					if "real" in epoch_data:  # (by source: the campaign games' battles and the generated ones, 2026-10-31)
						every, real, w = torch.cat(excess)[: len(examples)], epoch_data["real"] > 0, base_weight
						fresh_by_source = {name: float(weighted_mean(every[m], w[m] if w is not None else None)) if bool(m.any()) else float("nan") for name, m in (("real", real), ("generated", ~real))}
					del anchors, excess, out_rows
			sync(device)
			marks.append(time.time())
			stopped, update_kl, kl_sum, recent = False, 0.0, 0.0, deque(maxlen=KL_WINDOW)
			signal_readings = {}
			step_norms = []  # each optimizer step's gradient norms before the clip, [total, BATTLE_GROUPS'..., their clips bound...] on the device
			kl_of = lambda out, rows: (lambda d: (d.exp() - 1 - d).mean())(log_prob(out, rows["action"]).detach() - rows["anchor_log_prob"])  # k3: KL(anchor || now)
			group = max(1, config.accumulate)  # minibatches an optimizer step averages its gradient over
			steps = 0
			for _ in range(config.ppo_passes if examples else 0):
				if stopped:
					break
				order = torch.randperm(len(examples)).to(device)
				whole = config.batch_size * group if len(examples) >= config.batch_size * group else config.batch_size
				if len(examples) >= whole:
					order = order[: len(examples) - len(examples) % whole]
				firsts = list(range(0, len(order), config.batch_size))
				for g in range(0, len(firsts), group):
					members, corrupt, kls = firsts[g : g + group], False, []
					optimizer.zero_grad()
					for first in members:
						batch = select(epoch_data, order[first : first + config.batch_size])
						# The minibatch's actions as the GPU holds them, before any use: on Apple's GPU they were twice garbage
						# (action types of 30570, 10640) in a heavily swapping run, though valid on the CPU (data.check_record),
						# and indexing with them stopped the run; such an update is now dropped with a note instead. Apple's GPU
						# only: the check reads the GPU, a wait for it every minibatch
						if device.type == "mps" and bool(((batch["action"]["type"] < 0) | (batch["action"]["type"] >= N_ACTION_TYPES)).any()):
							print(f"update {epoch}: a minibatch's actions are corrupt on the {device} (step {batches}): the rest of this update is dropped", flush=True)
							corrupt = True
							break
						out_batch = model(widened(batch["inputs"]), batch["facts"]) if "facts" in batch else model(widened(batch["inputs"]))
						if config.search_simulations > 0 and "search" in batch:
							loss, parts = search_loss(out_batch, batch["search"], batch["value_labels"], ppo_config)
						else:
							loss, parts = ppo_loss(out_batch, batch["action"], batch["old_log_prob"], batch["advantage"], batch["value_labels"], ppo_config, batch.get("weight"), batch.get("weight_base"))
						if "foresight" in batch and "foresight_unit" in out_batch:
							foresight, foresight_parts = foresight_loss(out_batch, batch["foresight"], ppo_config, batch.get("weight"))
							loss = loss + foresight
							parts.update({f"foresight_{k}": v for k, v in foresight_parts.items()})
							if batches == 0 and epoch % GRADIENT_CHECK_EVERY == 0:
								gradient_check = trunk_gradients(model, loss - foresight, foresight)
						(loss / len(members)).backward()  # (the step's gradient: the mean of its minibatches')
						for key in parts_sum:
							if key in parts:
								parts_sum[key] += parts[key]  # summed on the device: no sync each step
						batches += 1
						if config.target_kl:
							kls.append(kl_of(out_batch, batch).detach())  # before this step: how far the update has moved so far
					if corrupt:
						optimizer.zero_grad()
						stopped = True
						break
					total, norms, bound = clip_gradients(optimizer, config.grad_clip, grad_clips if config.grad_clip_by_group else None, BATTLE_GROUPS)
					step_norms.append(torch.cat([total.reshape(1), norms, bound]))  # (read once, after the update)
					if steps == 0 and signal_probe is not None:  # (the update's first step: its battles fresh)
						signal_readings = signal_probe.read(optimizer)
					optimizer.step()
					steps += 1
					# The KL control once a step, one read of the GPU (a float() of each minibatch's waited for it every minibatch)
					for kl in torch.stack(kls).tolist() if kls else ():
						kl_sum += kl
						recent.append(kl)
						update_kl = sum(recent) / len(recent)  # the last KL_WINDOW minibatches': one's is noise
						stopped = stopped or update_kl > 1.5 * config.target_kl  # this update has moved the policy far enough
					if stopped:
						break
			model.eval()
			sync(device)
			marks.append(time.time())
			if average and batches:
				average.update(model)
			if config.target_kl and batches:
				if stopped:
					lr_scale = max(0.1, lr_scale / 1.5)
				elif update_kl < config.target_kl / 2:  # the update's last minibatches: nearest where it ended
					lr_scale = min(config.lr_scale_max, lr_scale * 1.5)
			# The groups' gradient norms (docs/optimizer_plan.md): into the clip's calibration until it holds
			# grad_clip_calibration steps, then each group clipped at its median for the run (re-measured at a deploy only)
			read, width = (torch.stack(step_norms).tolist() if step_norms else []), len(BATTLE_GROUPS)
			clipped_by_group = int(bool(config.grad_clip_by_group and grad_clips is not None))  # (this update's: before the calibration below ends)
			if config.grad_clip_by_group and grad_clips is None and read:
				clip_samples = clip_samples + [step[: 1 + width] for step in read]
				if len(clip_samples) >= config.grad_clip_calibration:
					grad_clips = {**calibrated_clips(clip_samples, BATTLE_GROUPS), "version": epoch}
					print(f"update {epoch}: the gradient clipped by group from the next update, at the medians of {len(clip_samples)} steps' norms: " + "  ".join(f"{name} {grad_clips[name]:.4g}" for name in BATTLE_GROUPS) + f"; all then x {config.grad_clip} / {grad_clips['typical']:.4g} (the total's median)", flush=True)
			fractions = signal_fraction(optimizer)
			optimizer_columns = {
				**({"grad_norm": round(float(np.median([step[0] for step in read])), 5)} if read else {}),
				**({f"grad_norm_{name}": round(float(np.median([step[1 + i] for step in read])), 5) for i, name in enumerate(BATTLE_GROUPS)} if read else {}),
				**({f"clip_bound_{name}": round(float(np.mean([step[1 + width + i] for step in read])), 3) for i, name in enumerate(BATTLE_GROUPS)} if read else {}),
				**({"signal_fraction": round(fractions["all"], 4)} if "all" in fractions else {}),
				**{f"signal_fraction_{name}": round(fractions[name], 4) for name in BATTLE_GROUPS if name in fractions},
				"value_learning_rate": round(battle_group_lr({"name": "values"}, config, lr_scale), 8),
				"clipped_by_group": clipped_by_group,
			}
			epoch_data = batch = out_batch = loss = None  # (none of them may exist: an update with no minibatch)
			if device.type == "mps":
				# The update's tensors differ in size every update (its battles' decisions): MPS's caching allocator kept
				# blocks of every size, a 22 GB footprint on a 26 GB machine, which then swapped heavily (and twice
				# handed a training step garbage); give them back after each update
				torch.mps.empty_cache()
			if device.type == "cuda":  # (deploy 86y: the pinned host blocks this update staged, as the campaign learner does at its own end)
				from .supply import empty_host_cache

				empty_host_cache()
			if pool:
				pool.publish(model)
				supply.publish(pool.version, advantage_config)
			else:
				current = 1 - current
				export(cpu_copy(model), model_files[current])
				if not config.prefetch and epoch < config.epochs:
					producer.start(epoch + 1, model_files[current])
			train_seconds = time.time() - trained
			marks.append(time.time())

			by_side = [[s for s in summaries if s.our_side == side] for side in (0, 1)]
			mean_of = lambda values: sum(values) / len(values) if values else float("nan")  # a side can be absent (generator: all battles against neutrals)
			mean = {key: float(value) / max(batches, 1) for key, value in parts_sum.items()}
			row = {
				"epoch": epoch,
				"mean_reward": round(to_scale(mean_of([s.reward for s in by_side[0] + by_side[1]]), reward_config), 4),
				"decisions": sum(s.decisions for s in summaries),
				"rounds": round(sum(mean_of([s.rounds for s in side]) for side in by_side), 2),
				"policy_loss": round(mean["policy"], 5),
				"value_loss": round(mean["value"], 5),
				"value_loss_fresh": round(fresh_value, 5),
				"value_loss_fresh_weighted": round(fresh_value_weighted, 5),
				"value_loss_fresh_real": round(fresh_by_source.get("real", float("nan")), 5),
				"value_loss_fresh_generated": round(fresh_by_source.get("generated", float("nan")), 5),
				"entropy": round(mean["entropy_base"], 4),  # (with the base weights: battle_length_scale)
				"entropy_weighted": round(mean["entropy"], 4),
				"below_floor": round(mean["below_floor"], 4),
				"approx_kl": round(mean["approx_kl"], 5),
				"clip_fraction": round(mean["clip_fraction"], 4),
				"signal_ratio": round(signal_ratio(optimizer), 4),
				"weight_change": round(float((flat_weights(model) - weights_before).norm()), 4),
				"seconds": round(time.time() - started, 1),
				"wait_seconds": round(waited, 1),
				"train_seconds": round(train_seconds, 1),
				**{f"{part}_seconds": round(b - a, 2) for part, a, b in zip(("data", "prepass", "steps", "publish"), [trained] + marks, marks)},
				**{k: actor_stats.get(k, "") for k in ("real_share", "games_in_update", "buffer_decisions", "record_age", "actor_failures", "dropped_stale", "dropped_overflow")},
				**(supply_columns(supply.status()) if supply else {}),
				"learning_rate": round(next(g["lr"] for g in optimizer.param_groups if g.get("name") != "values"), 8),
				**optimizer_columns,
				"ppo_steps": steps,
				"update_kl": round(kl_sum / max(batches, 1), 5),  # KL(start of the update || during it), what the KL control uses
				"outcome_share": round(advantage_config.outcome_share, 3),
				"round_head_weight": round(float(advantage_config.policy_heads[2]), 3),
				**value_gains(model),
				**{f"train_{k}": v for k, v in (failure_modes(counts=sum_failure_counts(items)) if pool else failure_modes(records)).items()},  # the same signs of dumb play, in training
				**{f"foresight_{k}": round(mean[f"foresight_{k}"], 5) for k in FORESIGHT_PARTS},
				**gradient_check,
				**{key: (round(value, 6) if isinstance(value, float) else value) for key, value in aux_readings.items()},  # (the phase after the previous update)
				**{key: round(value, 5) for key, value in signal_readings.items()},
				**(dict(zip(("games_by_weight", "games_by_decisions"), (round(v, 2) for v in games_reading(items, config.battle_length_scale)))) if pool else {}),
			}
			aux_readings = {}
			for side, name in ((0, "attack"), (1, "defence")):
				kinds = Counter()
				if pool:
					for item in items:
						if item["summary"].our_side == side:
							kinds.update(item["actions"])
				else:
					kinds = Counter(ActionType(a["type"]).name for r in records if r.events[0]["our_side"] == side for a in r.actions)
				total = max(sum(kinds.values()), 1)
				for kind in ACTION_KINDS:
					row[f"{name}_share_{kind.lower()}"] = round(kinds[kind] / total, 4)
			if config.eval_every and epoch % config.eval_every == 0 and config.opponent == play.SELF_PLAY:
				traced = records_of(items)[:2] if pool else records[:2]
				if traced:
					write_traces(out, epoch, "selfplay", traced)  # a self-play battle, seen from both sides
			for name, side_summaries in (("attack", by_side[0]), ("defence", by_side[1])):
				raw = mean_of([s.reward for s in side_summaries])
				row[f"{name}_reward"] = round(to_scale(raw, reward_config), 4)
				row[f"{name}_raw_reward"] = round(raw, 4)
				row[f"{name}_win_rate"] = round(mean_of([float(s.outcome == Outcome.WIN) for s in side_summaries]), 4)
				row[f"{name}_outcome"] = outcome_text(side_summaries)
				row[f"{name}_advantage_std"] = round(mean_of([s.advantage_std for s in side_summaries]), 4)
				row[f"{name}_advantage_scale"] = round(mean_of([s.advantage_scale for s in side_summaries]), 3)
				row[f"{name}_value_error"] = round(mean_of([s.value_error for s in side_summaries]), 4)
				ev, own_lost, killed = credit_check(side_summaries)
				row[f"{name}_value_ev"], row[f"{name}_credit_own_lost"], row[f"{name}_credit_killed"] = round(ev, 3), round(own_lost, 3), round(killed, 3)
			evs = [row[f"{name}_value_ev"] for name in ("attack", "defence") if row[f"{name}_value_ev"] == row[f"{name}_value_ev"]]
			if evs:  # the window credit's outcome share follows it (smoothed over ~10 updates)
				now = max(-1.0, min(1.0, sum(evs) / len(evs)))
				value_ev = now if value_ev is None else 0.9 * value_ev + 0.1 * now
			with progress.open("a", newline="") as f:
				csv.writer(f).writerow([row.get(c, "") for c in COLUMNS])  # (the gradient check's columns: every GRADIENT_CHECK_EVERY updates)
			log_tensorboard(writer, row, self_play=config.opponent == play.SELF_PLAY)
			print(
				f"epoch {epoch:4d}  attack {row['attack_outcome']:9s} {row['attack_reward']:+.3f}  defence {row['defence_outcome']:9s} {row['defence_reward']:+.3f}  won {row['attack_win_rate']:.2f} / {row['defence_win_rate']:.2f}"
				f"  mean {row['mean_reward']:+.3f}  decisions {row['decisions']:3d}"
				f"  signal {row['signal_ratio']}  {row['seconds']}s",
				flush=True,
			)

			if campaign and config.campaign.learner == "turns":
				# An update of the campaign model when its games are in (its own optimizer), once the battles waiting cannot
				# fill another update: a campaign update (~100 s) after every battle update held the battle learner to one
				# update per campaign update (28-46 an hour against 90-158 before, 2026-10-31) while its campaign battles
				# overflowed the buffer (148k decisions dropped in 5 h). Not past CAMPAIGN_WAIT_SECONDS of battles in a row
				if not (pool and pool.ready(config.decisions_per_update)) or time.monotonic() - last_campaign > CAMPAIGN_WAIT_SECONDS:
					if campaign.step(epoch):
						last_campaign = time.monotonic()
			elif campaign:
				campaign.note_epoch(epoch)  # (its updates run in its own thread)
			if campaign:
				campaign.check()  # (a background evaluation that failed)
			if aux_phase is not None and aux_allowed(campaign, config):
				# The value's own phase (aux_value.py), before the eval's snapshot and the checkpoint: they hold its weights
				newest = max((e["version"] for e in replay.entries), default=None)
				aux_readings, aux_phase = guarded_run(aux_phase, model, replay, device, steps=config.aux_steps, batch_size=config.aux_batch, kl_weight=config.aux_kl_weight, seconds=config.aux_seconds, clip=config.grad_clip, ppo_config=ppo_config, held_out_version=newest)
				aux_readings["aux_replay_decisions"] = replay.decisions()
			if evals.error:
				raise evals.error
			idle = not evals.running()
			if evals.finished is not None:  # (read after running: once idle, the last one's end is in)
				last_eval, evals.finished = evals.finished, None
			due = idle and time.monotonic() - last_eval >= config.eval_minutes * 60 if config.eval_minutes else config.eval_every and epoch % config.eval_every == 0
			eval_pending = eval_pending or bool(due)
			if eval_pending and idle:
				eval_pending = False
				save_checkpoint(out / f"checkpoint_{epoch:05d}.pt", model, optimizer, epoch, config, elapsed(), lr_scale, value_ev, average, checkpoint_extras())  # every evaluated model
				if pool:
					# Beside training (2026-10-30: the run stood still ~2 minutes an hour for it): the actors go on and the
					# learner trains while the eval plays copies of the weights as they are now. Its battles are greedy, so
					# the same results as with the run stopped, only slower while the actors share the CPU
					evals.start(epoch, cpu_copy(average.model if average else model), cpu_copy(model) if average and average.updates and config.eval_live else None)
				else:
					evaluate_now(epoch)
					last_eval = time.monotonic()
			if campaign and campaign.eval_due():  # against Nullkiller2, beside training (the models pinned: learner.evaluate)
				campaign.start_eval(epoch)
			save_checkpoint(latest, model, optimizer, epoch, config, elapsed(), lr_scale, value_ev, average, checkpoint_extras())
			if config.checkpoint_every and epoch % config.checkpoint_every == 0:
				save_checkpoint(out / f"checkpoint_{epoch:04d}.pt", model, optimizer, epoch, config, elapsed(), lr_scale, value_ev, average, checkpoint_extras())
		evals.join()  # (the run's end: its last eval's row too)
	finally:
		evals.close()  # (stopped: no new eval battle; the ones playing end)
		if hub:
			hub.close()
		if supply:
			supply.close()  # (the workers and their games first: nothing plays against closing servers)
		if campaign:
			campaign.close()
		if pool:
			try:
				pool.save_buffer(out / "battle-buffer.pt")  # (the workers are gone: nothing more comes in)
			except Exception as error:
				print(f"actors: FAILURE: the buffer not saved: {str(error)[:200]}", flush=True)
			pool.close()
		if config.actors and pool and pool.server is not None and hasattr(pool.server, "server"):
			pool.server.server.close()  # (the shared server)


SUPPLY_COLUMNS = ("battles_here", "battles_remote", "games_here", "games_remote", "game_permits", "games_in_flight")


def supply_columns(status):
	"""The supply's status (supply.Supply.status) as progress.csv columns."""
	return {
		"battles_here": status["here"].get("battle", 0), "battles_remote": status["remote"].get("battle", 0),
		"games_here": status["here"].get("campaign", 0), "games_remote": status["remote"].get("campaign", 0),
		"game_permits": status["permits"], "games_in_flight": status["in_flight"],
	}


def sum_failure_counts(items):
	total = {}
	for item in items:
		add_failure_counts(total, item["failures"])
	return total


def stop_on_signals():
	"""SIGTERM and SIGINT end the run as Ctrl-C does (its actors, servers and VCMI processes closed): a run started in
	the background from a script has SIGINT ignored (2026-10-30: battle3 went on through kill -INT; campaign_model.joint
	had the same fix)."""
	import signal

	def stop(signum, frame):
		raise KeyboardInterrupt(f"signal {signum}")

	signal.signal(signal.SIGTERM, stop)
	signal.signal(signal.SIGINT, stop)


def main():
	stop_on_signals()
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
	parser.add_argument("--run", default=TrainConfig.run)
	parser.add_argument("--resume", action="store_true")
	parser.add_argument("--follow", metavar="RUN", help="mirror a running run's progress.csv into TensorBoard instead of training")
	parser.add_argument("--machine", metavar="TOML", help="this machine's sizes (configs/machines/<machine>/<case>.toml), applied before --set")
	parser.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE", help="override TrainConfig fields; ppo.NAME, advantage.NAME, reward.NAME, campaign.NAME for the sub-configs")
	args = parser.parse_args()
	if args.follow:
		follow(args.follow)
	else:
		machine = machine_overrides(args.machine) if args.machine else []
		train(with_overrides(TrainConfig(epochs=args.epochs, run=args.run), machine + args.set), resume=args.resume)


if __name__ == "__main__":
	main()
