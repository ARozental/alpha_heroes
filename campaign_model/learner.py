"""The campaign model's learner in a joint run (the user, 2026-10-27: "training the campaign comes alongside training
the battle model (that has its own optimizer etc...)"): battle_model/train.py runs it when campaign.games > 0.

	games        self-play games, each on a new random map (2-4 players, water and the underground on, a day cap drawn
	             per game: draw_days), played by battle_model/supply.py's loader workers as this learner takes them (up
	             to config.games at once on this machine): every player our campaign model (the inference server,
	             family "campaign"), every player's battle our battle model (the wandering monsters BattleAI's). The
	             battles go to the battle learner as real games' (actors.py: its real_share, with the generated battles,
	             hard cases among them, as the rest, so it does not forget them); the finished games come here (_game_done)
	update       once decisions_per_update decisions of at least min_games_per_update finished games are in: their
	             labels (labels.py: the real shares and our own growth, the longer heads graded against the shorter
	             ones' forecasts at each player's day starts, made by the model as it is now: day_starts; the share
	             at the game's end, V_end graded against itself a day on), the policy's credit (the 7-day one, moving
	             to the end's as V_end proves itself: end_credit), one PPO
	             update (train.ppo_update) with this learner's own optimizer, in a process
	             of its own (UpdateProcess, learner "process": on Apple's GPU or CUDA next to the battle learner, which
	             two threads of one process cannot share), or in a thread; the new weights go to the campaign server
	             at once
	evaluation   every eval_minutes, games on fixed maps against Nullkiller2 (evaluate.py)

Logs: <run>/campaign/progress.csv and eval.csv, TensorBoard <run>/tensorboard/campaign (campaign/..., campaign_eval/...),
checkpoints <run>/campaign/checkpoint_latest.pt (and one per evaluation).
"""
import copy
import csv
import json
import bisect
import math
import multiprocessing
import os
import pickle
import shutil
import threading
import time
import traceback
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from battle_model import play as battle_play
from battle_model.device import autorelease_pool, memory_line, note_memory, use_fused
from battle_model.optim import calibrated_clips, clip_settings, stale_clips
from battle_model.inference import InferenceServer
from battle_model.supply import trim_memory

from . import constants as c
from . import evaluate
from .empire import ARMYLESS_SHARE, HERO_BASE, LEAD_WEIGHT, STATUS_INGAME, EmpireConfig, empire_value
from .failures import NAMES as FAILURES, failure_modes
from .features import SKILLS
from .labels import (
	COLORS, CREDIT_MEMORY, CREDIT_MIN_PLAYERS, GROWTH_CAP, LOOP_TYPES, PHI_FLOOR, LabelConfig, actions_ahead, loop_rows, attributed_labels, credit_evidence, credit_gaps, credit_trust, end_labels, end_steps, end_targets, growth_labels, horizon_advantages,
	label, ladder_targets, pooled_ev, residual_variances, share_change_labels, share_logit, share_now, tables,
)
from .advice import teacher_sets
from .foresight import LABEL_NAMES, labels_of
from .labeler import Labeler
from .model import build_model
from .play import choice_hidden
from .records import NO_EFFECT, TEACHER, decode_fields, decode_inputs
from .train import out_of_memory as is_out_of_memory
from .train import GRAD_GROUPS, HEAD_SCALE_RAMP, _prefetched, keeps_cache, fit_moments, load_optimizer, make_optimizer, migrate_subtypes, model_kwargs, pooled_evidence, ppo_update, segment_shrinkage, usable

TYPES = [a.name.lower() for a in c.ActionType]
FORESIGHT_COLUMNS = tuple(f"foresight_{head}_{part}" for head in ("move", "answer") for part in ("battle", "score", "parts")) + ("foresight_hero_alive", "foresight_hero_army", "foresight_turn", "foresight_plan", "foresight_move_tiles", "foresight_move_win", "foresight_move_stake")
# The shared layers' gradient norm from each term of the loss as it enters it (foresight.gradient_check at weight 1,
# times the term's weight; grad_shared_foresight is the foresight's with its plan, these the plan's alone and the rest's),
# and the loss shares' weights (config.loss_shares)
GRADIENT_COLUMNS = tuple(f"grad_shared_{term}" for term in ("policy", "value", "entropy", "teacher", "plan")) + ("loss_weight_value", "loss_weight_teacher", "loss_weight_foresight", "teacher_share", "teacher_set_agree")
# (2026-11-10) each policy term's push on the watched prior corrections (foresight.WATCHED): minus its gradient there
# times its weight in the loss, on one micro-batch an update (the gradient check's); below 0 drives the correction down
PUSH_COLUMNS = tuple(f"push_{label}_{term}" for label in ("night_gain", "danger_gain") for term in ("policy", "entropy", "teacher"))
GRADIENT_COLUMNS = GRADIENT_COLUMNS + PUSH_COLUMNS
# The loss shares (config.loss_shares; the user, 2026-11-02): each term of the loss gets a share of the shared layers'
# gradient, its weight set from its gradient's running norm (GradNorm's balance, Chen et al. 2018, in closed form: the
# weight that gives a term its share against the policy's, whose weight stays 1), each weight moving at most
# LOSS_SCALE_STEP times an update. The teacher's share is how good we are (teacher_share_for), the rest policy : value :
# foresight 4 : 3 : 1: policy and value never under 15% each
LOSS_TERMS = ("policy", "value", "teacher", "foresight")
# (config.critic_net: the link loss in the value's place, its share the value's; the user via e5, 2026-11-18: the
# balancing unfrozen for joint9, "policy 0.50, link 0.38, foresight 0.12", campaign.link_weight following it)
CRITIC_LOSS_TERMS = ("policy", "link", "teacher", "foresight")


LOSS_SHARE_WINDOW = 5  # (e5, 2026-11-18: the link's share read 0.08, 0.33, 0.12 while its weight climbed: one update's share is noise)
LOSS_WEIGHT_BOUNDS = {"link": (1e-4, 16.0), "foresight": (0.01, 1e6), "teacher": (1e-4, 1e6)}


def step_by_mean_shares(learner, metrics, terms, shares, state, frozen):
	"""The separate critic's loss shares: each term's weight a step toward its target share by the mean of its last
	LOSS_SHARE_WINDOW updates' shares of the policy body's gradient (grad_shared_*, at the weights then): weight x
	target / mean, at most LOSS_SCALE_STEP an update, within LOSS_WEIGHT_BOUNDS; a term with no target share keeps its
	weight."""
	# (the shares among the balanced terms: the policy and those with a target; config.link_balanced False: the link's a
	# reading only, outside the total its partners' shares are read against)
	now = {term: metrics.get(f"grad_shared_{term}", float("nan")) for term in terms if term == "policy" or shares.get(term, 0.0) > 0}
	total = sum(v for v in now.values() if np.isfinite(v))
	history = getattr(learner, "loss_share_history", None)
	if history is None:
		history = learner.loss_share_history = []
	if total > 0:
		history.append({term: now[term] / total for term in now if np.isfinite(now[term])})
		del history[:-LOSS_SHARE_WINDOW]
	if frozen or not history:
		return
	for term in terms[1:]:
		if term not in state["weight"] or shares.get(term, 0.0) <= 0:
			continue
		seen = [h[term] for h in history if term in h]
		mean = float(np.mean(seen)) if seen else float("nan")
		if not mean > 0:
			continue
		weight = state["weight"][term]
		target = weight * shares[term] / mean
		low, high = LOSS_WEIGHT_BOUNDS.get(term, (1e-4, 1e6))
		state["weight"][term] = float(np.clip(np.clip(target, weight / LOSS_SCALE_STEP, weight * LOSS_SCALE_STEP), low, high))


def write_step_losses(self, metrics):
	"""The per-step charts (the user, 2026-11-18 16:05: "I expected to see the loss at every step during training"): each
	policy micro-batch's own policy loss and link loss (policy_steps/), each critic step's excess loss by source
	(critic_steps/loss_own, _pool); x a count of steps since the run began, kept in the checkpoint."""
	counts = getattr(self, "step_counts", None)
	if counts is None:  # (a learner made without __init__: the tests')
		counts = self.step_counts = {"policy": 0, "critic": 0}
	for policy, link in metrics.pop("policy_step_losses", None) or []:
		counts["policy"] += 1
		if policy == policy:  # (nan: a micro-batch without credited rows, no point)
			self.writer.add_scalar("policy_steps/policy_loss", float(policy), counts["policy"])
		if getattr(self, "critic", None) is not None and link == link:  # (nan: none of the critic's rows in it)
			self.writer.add_scalar("policy_steps/link_loss", float(link), counts["policy"])
	for source, loss in metrics.pop("critic_step_sequence", None) or []:
		counts["critic"] += 1
		self.writer.add_scalar(f"critic_steps/loss_{source}", float(loss), counts["critic"])


def loss_terms(learner):
	"""The loss shares' terms: the link's in the value's place with the separate critic."""
	return CRITIC_LOSS_TERMS if getattr(learner, "critic", None) is not None else LOSS_TERMS
TEACHER_SHARE_MAX = 0.6
LOSS_SCALE_STEP = 1.25
LOSS_SCALE_MEMORY = 0.9  # (each term's log gradient norm, averaged over ~10 updates)
# The value term's share is a floor (the user's "never under 15%", 2026-11-02), not a target: its weight is raised while
# its share is below its target, and cut only past VALUE_SHARE_CAP times it. Held at the target, the balancer cut the
# weight exactly when the heads were most wrong: after schema 14 (v1138-v1145) the value's gradient rose to a share of
# 0.33-0.47 against 0.15 and its weight fell 356 -> 146; the 7-day growth heads' explained variance 0.40-0.45 -> 0.19-0.23,
# and ~100 updates later it had won back half (2026-11-05)
VALUE_SHARE_CAP = 3.0
# The play's per-update instrument (e5 for the user, 2026-11-22 12:23: "something to track that can go up or down every
# step, not only on our rare evals"), readings only: train.gap_readings' (the growth part of the belly credit before any
# standardizing, by day, each game-player weighted equally; the share part's as a check; each pass's policy loss) and
# phi_days_row's (our value at days 7/14/21/28 per player still in, from the ledgers, no critic)
GAP_METRICS = (*(f"growth_gap_d{k}" for k in range(7)), *(f"growth_gap_se_d{k}" for k in range(7)), "growth_gap_mix", "growth_gap_mix_se",
	"real_growth_d2", "real_growth_d5", "forecast_d2", "forecast_d5", "share_gap_mix", "share_real_mix", "gap_game_players", *(f"policy_loss_pass{k}" for k in (1, 2, 3)))
PHI_DAYS = (7, 14, 21, 28)
GAP_COLUMNS = (*GAP_METRICS, *(f"phi_d{d}" for d in PHI_DAYS), *(f"phi_d{d}_players" for d in PHI_DAYS))


def as_policy(config):
	"""Whether the policy trains as in stage "policy" (heads only, its critic frozen inside its update): "policy" and
	"joint_mix" (the user 2026-11-24: both train, the critic in its own update after the policy's)."""
	return getattr(config, "stage", "joint") in ("policy", "joint_mix")


OWN_FIRST_NK2_FLOOR = 0.10  # (config.critic_own_first, e5 2026-11-25 21:32: the NK2 take never under a tenth of nk2_rows)


def as_mix(config):
	"""Whether the critic trains as in stage "critic_mix" (the NK2 take and a share of our own games, the hold rule):
	"critic_mix" and "joint_mix"."""
	return getattr(config, "stage", "joint") in ("critic_mix", "joint_mix")


def nk2_only(config):
	"""campaign.stage "critic" (stage A) or "scorer" (the move scorer, step 1.2): the NK2 stream alone, every slot its."""
	return getattr(config, "stage", "joint") in ("critic", "scorer")


def phi_days_row(games, empire):
	"""{phi_d<D>, phi_d<D>_players}: the mean over the games' players still in at the end of day D (their value there
	above 0, the day played: labels.tables') of their value (Φ, gold), and how many (D in PHI_DAYS)."""
	from .labels import tables

	at = {d: [] for d in PHI_DAYS}
	for game, _ in games:
		if not game.ledgers:
			continue
		_, values, last, _ = tables(game, empire)
		for by_day in values.values():
			for d in PHI_DAYS:
				if d <= last and by_day.get(d, 0.0) > 0:
					at[d].append(by_day[d])
	out = {}
	for d in PHI_DAYS:
		out[f"phi_d{d}"] = float(np.mean(at[d])) if at[d] else float("nan")
		out[f"phi_d{d}_players"] = len(at[d])
	return out


CRITIC_COLUMNS = (  # (progress.csv's critic columns: the loss and its raw cross-entropy side by side for a restart, e5 2026-11-18)
	"critic_loss_own_mean", "critic_loss_raw_own_mean", "critic_loss_pool_mean", "critic_loss_raw_pool_mean", "critic_loss_pool_heldout",
	"critic_unexplained_own", "critic_unexplained_pool_heldout", "critic_unexplained_own_med5",
)
COLUMNS = [
	"version", "epoch", "games", "decisions", "dropped_old", "unsound", "credited", "days", "players", "phi_end", "heroes", "label_mean", "price_mean",
	"trust", "credit_trust", "end_credit", "policy_loss", "value_loss", "value_loss_weighted", "value_loss_fresh", "entropy", "below_floor", "kl", "last_kl", "teacher_kl", "teacher_weight", "advised", "teacher_agree", "teacher_ce", "teacher_outside", "clip_fraction", "grad_norm", "steps", "learning_rate",
	*(f"value_ev_d{k}" for k in c.VALUE_OFFSETS), *(f"head_ev_{kind}{k}" for kind in "vg" for k in c.VALUE_OFFSETS), "head_ev_vend", "no_effect", "ai_errors", "failed_actions", "game_failures", "game_maps", "dropped_games",
	"game_seconds", "record_mb", "seconds", "gpu_mb", "label_staleness", *(f"share_{t}" for t in TYPES), *(f"failure_{k}" for k in FAILURES), "no_effect_types", "kinds",
	# v2's foresight losses (foresight.py) and the gradient check: the shared layers' gradient from the PPO losses and the
	# foresight's, their cosine, the share of parameters no loss reaches
	*FORESIGHT_COLUMNS, "grad_shared_main", "grad_shared_foresight", "grad_shared_cosine", "grad_dead_share", *GRADIENT_COLUMNS,
	# (2026-11-11, GATHER's return) its label's weight this update (config.nk2_gather_ramp), and the readings that saw the
	# 2026-11-10 collapse first: our armies' gold on heroes against all of it (heroes, garrisons, armies no hero leads),
	# players out of their games, the spread of the value heads' targets
	"gather_weight", "army_on_heroes", "eliminated", "value_target_std",
	"night_dropped",  # (config.nk2_night_drop: the share of Nullkiller2's advised labels left out as into the night)
	"valve_r", "valve_s", "kl_target",  # (the value valves: r_v after this update's reading, s and the KL target this update used)
	# (config.adv_weight, the advantage head: its loss, its explained variance of the update's advantage before the
	# update's steps, apart on the choices that were Nullkiller2's own and on those that left one it had, their share,
	# the advantage's spread before it is standardized)
	"adv_loss", "adv_ev", "adv_ev_followed", "adv_ev_deviating", "adv_followed", "adv_raw_sd",
	# (config.nk2_choice_games: the share of the update's games that hid Nullkiller2's own choice; in those and in the rest,
	# how often our choice was its advice, the advantage head's explained variance, players out of their game)
	"choice_hidden", "teacher_agree_shown", "teacher_agree_hidden", "adv_ev_shown", "adv_ev_hidden", "eliminated_shown", "eliminated_hidden",
	"adv_raw_sd_shown", "adv_raw_sd_hidden",
	# (config.adv_gain: the KL the head's term adds to our own policy a decision and the mean |gain x A_hat|, all and apart)
	"adv_kl", "adv_read", "adv_kl_shown", "adv_kl_hidden", "adv_read_shown", "adv_read_hidden",
	# (config.schedule_action_price: the mean charge a decision and its share of the 7-day credit's spread; what it is judged
	# by: our heroes' idle movement, and how often a day's first action is END, apart for the two kinds of games)
	"action_price_mean", "action_price_share", "idle_movement_shown", "idle_movement_hidden", "end_first", "end_first_shown", "end_first_hidden",
	# (each kind of game's advantage as the policy and the head take it: its mean, its spread, its share of sum |A| x credit;
	# config.adv_by_kind standardizes them apart)
	"adv_mean_shown", "adv_mean_hidden", "adv_sd_shown", "adv_sd_hidden", "adv_weight_shown", "adv_weight_hidden",
	"loops_cut", "loops_cut_move", "loops_cut_multi", "probes_no_way",  # (bundle 60's loop guard, a game: summed over its players)
	"loops_per_player_day",
	# (config.nk_predict_weight, nk_predict.py: the head's loss on its blind rows, and its fit on the prepass's rows before
	# the steps: a's AUC and its positives' share, b's explained variance per form, c's cross-entropy against the uniform's,
	# its top-1 agreement with the hero's best candidate and with Nullkiller2's recorded own choice)
	"nkp_loss", "nkp_auc", "nkp_positives", *(f"nkp_ev_{form}" for form in ("preference_all", "preference_hero", "soon", "later", "rank")), "nkp_ce", "nkp_ce_uniform", "nkp_top1_best", "nkp_top1_choice",
	# (config.credit_segments: the k's this update's credit used, each segment's F (its action types' between-type spread
	# of gaps over their sampling variance) and the number of types that entered it, the credit's spread with the k's and
	# the 7-day credit's on the same rows: the noise the k's leave out)
	"segment_k5", "segment_k7", "segment_f2", "segment_f5", "segment_f7", "segment_types2", "segment_types5", "segment_types7", "segment_credit_std", "segment_full_std",
	# (2026-11-12: F stratified by the kind of game, shown or hidden; the same evidence's F with the kinds merged, the
	# statistic before, for comparison)
	"segment_f2_pooled", "segment_f5_pooled", "segment_f7_pooled",
	# (e5's drift monitors, 2026-11-12: v3286 had trained BUILD and RECRUIT down, a third of the dwellings and two thirds of
	# the recruits of v3254, unseen until the third eval; per game-player of each kind of game, choice_readings)
	*(f"{what}_{name}" for what in ("dwellings_d14", "dwellings_d28", "recruits", "attacked") for name in ("shown", "hidden")),  # (learner.DRIFT)
	# (e5's learning-rate readings, 2026-11-11: each optimizer group's signal fraction (train.signal_fraction, in
	# TensorBoard before), the trunk group's shared layers (body) and policy heads apart with their mean |m| / sqrt(v)
	# (train.trunk_moments), the KL control's lr scale; kl, last_kl and learning_rate are above)
	*(f"signal_{name}" for name in ("all", *GRAD_GROUPS)), "signal_body", "signal_heads", "ratio_body", "ratio_heads", "lr_scale",
	# (config.end_week_share, deploy 75: the end credit's week share this update used, and the share of the update's rows
	# with no end credit)
	"end_week_share", "end_credit_none",
	*CRITIC_COLUMNS,
	*GAP_COLUMNS,  # (the play's per-update instrument: e5, 2026-11-22 12:23)
]
TYPE_PARTS = ("blend", "seven", "end")  # (config.type_evidence: the policy's credit as blended, its 7-day part, its end part)
TYPE_SHOWN = ("ARMY", "UPGRADE", "HIRE", "BUILD", "END", "RECRUIT", "MOVE", "TRAVEL", "MULTI")  # (the log line's types, in this order)
SEGMENT_RATE = 0.05  # config.credit_segments: each long segment's k moves this far toward its measured max(0, 1 - 1/F) an update
KEEP_FAILED_RUNS = 10  # run folders (logs) of failed games kept for debugging; the rest are deleted
DROP_BEYOND = 4  # updates' worth of finished games beyond which the oldest are dropped (_take)
# The value-loss guard (config.value_jump_stop; the user, 2026-11-10: a jump of the campaign's value loss is the first
# sign that something has gone wrong, and the learning must stop at once: it does not say the change is bad). The fresh
# value loss (value_loss_fresh) of the last VALUE_JUMP_WINDOW updates, its median, against its calm level: the lowest
# median of VALUE_JUMP_BASELINE readings in a row among the VALUE_JUMP_MEMORY before them. On joint7's 2,837 updates,
# at 3 times the level, it fires twice: v1137 (2026-11-05, the first GATHER advice: the loss rose to 29 times its
# level, the evals fell to 0.25) and v2749 (2026-11-10, the second: 14 updates after the deploy, 87 updates and five
# evals before anybody looked); single readings 2-5 times the level follow every restart and do not fire it
VALUE_JUMP_WINDOW, VALUE_JUMP_BASELINE, VALUE_JUMP_MEMORY = 7, 50, 300
# The value valves (config.value_valve, kl_valve; valve_step): r_v's window and its reference's horizon (updates), the
# floors of the shared layers' share (s) and of the KL target's factor (k), the most either moves an update (times)
VALVE_WINDOW, VALVE_HORIZON, VALVE_S_MIN, VALVE_K_MIN, VALVE_RATE = 7, 50, 0.1, 0.25, 1.25
MAX_LABEL_STALENESS = 2  # model versions: older precomputed labels (labeler.py) are recomputed with the current tables


def mark_resets_done(model):
	"""A freshly built model's one-time reset markers (model_v2's buy_book_reset, recruit_target_reset) at 1: it holds no
	learned block to reset, and with the markers at 0 every load of its weights (the inference servers', the Mac
	worker's on each publish; the run's first resume) would zero the spellbook row and copy the RECRUIT garrison rows over
	the hero rows it learned (the fresh run of 2026-11-18)."""
	for name in ("buy_book_reset", "recruit_target_reset"):
		marker = getattr(model, name, None)
		if marker is not None:
			marker.fill_(1.0)


def controls_of(state):
	"""config.controls_from's part of a campaign checkpoint: (loss_scale with its weights alone, the balancer's norms
	fresh; or None), the value heads' held weights (or None)."""
	scale = state.get("loss_scale")
	return ({"log_norm": {}, "weight": dict(scale["weight"])} if scale and scale.get("weight") else None), state.get("head_weights_frozen")


def value_shared_now(config, version):
	"""config.value_shared's scale on the value terms' gradient into the shared layers for the update from `version`: 1
	before value_shared_from or with value_shared at 1, else max(value_shared, 1.25 ** -(version - value_shared_from + 1)):
	the version's alone, no state, so a restart mid-ramp continues it."""
	shared, start = float(getattr(config, "value_shared", 1.0)), int(getattr(config, "value_shared_from", 0))
	if shared >= 1.0 or version < start:
		return 1.0
	return max(shared, 1.25 ** -(version - start + 1))


CRITIC_OWN_STEP = 1.25  # the own rows' weight moves at most this factor an update (the loss shares' step)
CRITIC_OWN_CAP = 32.0  # (the default of config.critic_own_cap)
POLICY_KEEP_EVERY = 10  # (campaign.stage "policy": a checkpoint_<v> kept every this many policy updates, the random-walk check's at 30, 60, ...)
CRITIC_KEEP_EVERY = 20  # (campaign.stage "critic": a checkpoint_<v> kept every this many updates, the critic's readings at 20, 40, 80, 160)
CRITIC_PROGRESS = (  # (critic_progress.csv's columns, campaign.stage "critic": the stop rule's and the reports' readings)
	"critic_rows_pool", "critic_steps_pool", "critic_loss_pool_mean", "critic_loss_visible_pool_mean", "critic_loss_pool_heldout", "critic_loss_visible_pool_heldout",
	"critic_loss_pool_first", "critic_loss_pool_last", "critic_unexplained_pool", "critic_unexplained_pool_heldout", "critic_unexplained_visible_pool_heldout",
	"critic_unexplained_pool_heldout_after", "critic_grad_pool", "critic_clipped_pool", "critic_oom_retries", "card_free_gb", "host_available_gb",
	"nk2_games_in", "nk2_dropped", "nk2_held_out", "nk2_games_per_minute", "nk2_buffer_before", "nk2_buffer_after", "nk2_rows_taken", "nk2_rows_wanted",
	"nk2_over_memory",  # (a file written before it keeps its columns: new ones only after, the header extended in place)
	# (the fixed ruler's: credit4 put them before nk2_games_in, so the file's rows changed layout under its header; moved here
	# 2026-11-20 so every column ever added is after the ones before it)
	"critic_fixed_six_pool_mean", "critic_fixed_six_pool_heldout", "critic_fixed_six_visible_pool_mean", "critic_fixed_six_visible_pool_heldout", "critic_fixed_end_pool_mean", "critic_fixed_end_pool_heldout", "critic_fixed_end_visible_pool_mean", "critic_fixed_end_visible_pool_heldout",
	# (config.critic_days: the daily heads' fixed-ruler and held-out readings)
	"critic_fixed_daily_pool_mean", "critic_fixed_daily_visible_pool_mean", "critic_fixed_daily_pool_heldout_daily", "critic_unexplained_pool_heldout_daily",
	"critic_heads/unexplained_Vdays_heldout_daily", "critic_heads/unexplained_Gdays_heldout_daily",
	"critic_poisson_parameter", "critic_total_loss_heldout", "critic_total_loss_visible_heldout", "critic_all_days_heldout", "critic_all_days_visible_heldout",
	"critic_skill_beyond_obvious_heldout", "critic_skill_beyond_obvious_visible_heldout",
)


def reset_optimizers(learner, mark):
	"""Stage D (the user, 2026-11-19: "kill the optimizer and train both togather"): the policy's and the critic's
	optimizers made again (Adam's moments and step counts fresh, their groups and rates as the config says) and the KL
	control's lr_scale back to 1; the loss balancer, the head weights and every other state as they were (e5's default).
	The mark saved (learner.optimizers_reset) so a restart under the same mark does not reset again."""
	from .train import make_optimizer

	policy_only = mark.startswith("policy:")  # (e5 for the user, 2026-11-24 12:54: the policy's alone at the batch-by-game switch; the critic's and the auxiliary head's carried)
	critic_only = mark.startswith("critic:")  # (e5 2026-11-24 16:29: the critic's alone at its whole-game switch; the policy's and the auxiliary head's carried)
	if not critic_only:
		learner.optimizer = make_optimizer(learner.model, learner.config)
		learner.lr_scale = 1.0
	if getattr(learner, "critic", None) is not None and not policy_only:
		from .critic import critic_optimizer

		learner.critic_optimizer = critic_optimizer(learner.critic, learner.config)
	learner.optimizers_reset = mark
	what = "the policy's Adam moments fresh (the critic's and the auxiliary head's carried), lr_scale 1" if policy_only else "the critic's Adam moments fresh (the policy's and the auxiliary head's carried)" if critic_only else "both networks' Adam moments fresh, lr_scale 1"
	print(f"campaign: the optimizers reset ({mark}): {what}", flush=True)


def body_from_policy(critic, policy):
	"""The critic's body (a CampaignModelV2 at the policy's dims) set to the policy's own tensors, key for key: one init
	for the shared layers (the user, 2026-11-19: "on batch 0 I expect the shared layer to be identical"). Every body key
	must be the policy's at its shape (else ValueError: two nets that cannot be identical). Returns the tensors copied."""
	theirs, ours = policy.state_dict(), critic.body.state_dict()
	wrong = [k for k, v in ours.items() if k not in theirs or theirs[k].shape != v.shape or theirs[k].dtype != v.dtype]
	if wrong:
		raise ValueError(f"the critic's body is not the policy's: {len(wrong)} tensors differ ({wrong[:4]})")
	with torch.no_grad():  # (in place, past load_state_dict's hooks: a load with the reset markers at 0 re-draws buy_item)
		for k, v in ours.items():
			v.copy_(theirs[k])
	after = critic.body.state_dict()
	unequal = [k for k in ours if not torch.equal(after[k], theirs[k])]
	if unequal:
		raise ValueError(f"the critic's body differs from the policy's after the copy: {unequal[:4]}")
	return len(ours)


def policy_from_critic(policy, critic):
	"""Stage B's copy (e5 for the user, 2026-11-19): the policy's tensors that the critic's body has (every body key, at
	its shape) set to the critic's in place, then link_map at the identity (weight I, bias 0: with identical bodies the
	link's prediction is the critic's state and its loss 0). Every body key must be the policy's (else ValueError).
	Returns the tensors copied."""
	theirs, ours = critic.body.state_dict(), policy.state_dict()
	wrong = [k for k, v in theirs.items() if k not in ours or ours[k].shape != v.shape or ours[k].dtype != v.dtype]
	if wrong:
		raise ValueError(f"the policy cannot take the critic's body: {len(wrong)} tensors differ ({wrong[:4]})")
	with torch.no_grad():
		for k, v in theirs.items():
			ours[k].copy_(v)
		link = getattr(policy, "link_map", None)
		if link is not None:
			link.weight.copy_(torch.eye(link.weight.shape[0], link.weight.shape[1], dtype=link.weight.dtype, device=link.weight.device))
			link.bias.zero_()
	after = policy.state_dict()
	unequal = [k for k in theirs if not torch.equal(after[k], theirs[k])]
	if unequal:
		raise ValueError(f"the policy differs from the critic's body after the copy: {unequal[:4]}")
	return len(theirs)


def write_critic_progress(learner, metrics, seconds):
	"""campaign.stage "critic": one row of run/campaign/critic_progress.csv an update (version, time, seconds and
	CRITIC_PROGRESS's readings; nan where missing). A reading: its error a line, never the run's end."""
	try:
		path = learner.out / "critic_progress.csv"
		new = not path.exists()
		header = ",".join(("version", "time", "seconds") + CRITIC_PROGRESS)
		if not new:
			lines = path.read_text().splitlines()
			old = lines[0].split(",") if lines else []
			if lines and lines[0] != header:
				same_layout = all(len(line.split(",")) == len(old) for line in lines[1:])
				if same_layout and header.startswith(lines[0] + ","):  # (columns added at the end since the file began: its header extended in place)
					part = path.with_suffix(".part")
					part.write_text("\n".join([header] + lines[1:]) + "\n")
					part.rename(path)
				else:  # (rows that do not fit their header: the file kept apart as it is, a new one begun; b1 2026-11-20)
					last = lines[-1].split(",")[0] if len(lines) > 1 else "0"
					path.rename(path.with_name(f"critic_progress_upto_v{last}.csv"))
					new = True
					print(f"campaign: critic_progress.csv's rows did not fit its header: kept as critic_progress_upto_v{last}.csv, a new file begun", flush=True)
		with open(path, "a") as f:
			if new:
				f.write(header + "\n")
			values = [float(metrics[k]) if isinstance(metrics.get(k), (int, float, bool, np.floating, np.integer)) else float("nan") for k in CRITIC_PROGRESS]
			f.write(",".join([str(learner.version), f"{time.time():.0f}", f"{seconds:.1f}"] + [f"{v:.6g}" for v in values]) + "\n")
	except Exception as error:  # noqa: BLE001
		print(f"campaign: critic_progress.csv not written ({type(error).__name__}: {str(error)[:120]})", flush=True)


def balance_critic_own(learner, metrics):
	"""config.critic_own_balance: our rows' weight in the critic's loss a step toward parity per step with the store's
	rows (the mean pre-clip gradient norms of the two sources' steps, critic_grad_own / _pool, at the weight used), at
	most CRITIC_OWN_STEP an update, between 1 and CRITIC_OWN_CAP; the weight used this update on the critic's line."""
	if not getattr(learner.config, "critic_own_balance", False) or not isinstance(metrics, dict):
		return
	weight = float(getattr(learner, "critic_own_weight", 1.0))
	own, pool = metrics.get("critic_grad_own", float("nan")), metrics.get("critic_grad_pool", float("nan"))
	if own == own and pool == pool and own > 0 and pool > 0:
		target = weight * pool / own
		weight = float(np.clip(np.clip(target, weight / CRITIC_OWN_STEP, weight * CRITIC_OWN_STEP), 1.0, float(getattr(learner.config, "critic_own_cap", CRITIC_OWN_CAP))))
	learner.critic_own_weight = weight


OWN_FIT_WINDOW = 5  # (e5, 2026-11-18: one update's own reading is ~20 games' luck, single spikes of 1.5-1.7)


def note_own_fit(learner, metrics):
	"""critic_unexplained_own_med5: the median of the last OWN_FIT_WINDOW updates' critic_unexplained_own, the reading the
	own balance and the replay are judged by (e5, 2026-11-18: v42's 1.50 and v45's 1.69 were single spikes; never two in
	a row in v34-v47); its memory from progress.csv's rows of the run's line at the first update after a start."""
	if not isinstance(metrics, dict) or not metrics.get("critic_unexplained_own", float("nan")) == metrics.get("critic_unexplained_own", float("nan")):
		return
	seen = getattr(learner, "own_fit_history", None)
	if seen is None:
		seen = []
		try:
			with open(learner.progress, newline="") as f:
				rows = list(csv.DictReader(f))
			versions = [float(row.get("version") or 0) for row in rows]
			start = max((i for i in range(1, len(versions)) if versions[i] < versions[i - 1]), default=0)  # (the run's line: after the last roll-back)
			for row in rows[start:]:
				try:
					value = float(row.get("critic_unexplained_own") or "nan")
				except ValueError:
					continue
				if value == value:
					seen.append(value)
		except (OSError, AttributeError, TypeError, csv.Error):
			pass
	seen = learner.own_fit_history = (seen + [float(metrics["critic_unexplained_own"])])[-OWN_FIT_WINDOW:]
	metrics["critic_unexplained_own_med5"] = float(np.median(seen))


def host_available_gb():
	"""The host's available memory in GB (/proc/meminfo's MemAvailable; nan elsewhere)."""
	try:
		with open("/proc/meminfo") as f:
			for line in f:
				if line.startswith("MemAvailable:"):
					return int(line.split()[1]) / 2**20
	except OSError:
		pass
	return float("nan")


def adam_fingerprint(state):
	"""(e5 2026-11-23: Adam's state through a restart) an optimizer state_dict's step counts and its first state's exp_avg
	md5 (by the lowest parameter index): "step <min>-<max>, <n> states, exp_avg[<i>] <md5 12>"."""
	import hashlib

	st = state.get("state", {})
	if not st:
		return "no state"
	steps = [float(v["step"]) for v in st.values() if "step" in v]
	k = min(st)
	digest = hashlib.md5(st[k]["exp_avg"].detach().cpu().contiguous().numpy().tobytes()).hexdigest()[:12] if "exp_avg" in st[k] else "none"
	return f"step {min(steps):.0f}-{max(steps):.0f}, {len(st)} states, exp_avg[{k}] {digest}"


def mirror_empire(critic_body, model):
	"""The separate critic's Φ as the policy's (the audit of 2026-11-18: set_advice_prior refilled the critic's from
	EmpireConfig() every update while the run's ramps, _ramp_no_town / _ramp_phi / _unit_rule, set the policy's alone:
	the critic's no-town factor 1.0 against the policy's 0.1): every empire_* / phi_* buffer copied from the policy's."""
	theirs = getattr(critic_body, "features", None)
	ours = getattr(model, "features", None)
	if theirs is None or ours is None:
		return []
	source = dict(ours.named_buffers())
	copied = []
	for name, buffer in theirs.named_buffers():
		if name.startswith(("empire_", "phi_")) and name in source and source[name].shape == buffer.shape:
			buffer.copy_(source[name].to(buffer.device, buffer.dtype))
			copied.append(name)
	return copied


def set_advice_prior(model, config, version=None):
	"""config.nk2_prior and nk2_prior_fallback into the model's buffers (model.CustomFeatures.nk_beta, nk_beta_fallback):
	the size of Nullkiller2's preference as a prior on MOVE's and TRAVEL's entries. At every start, after the weights
	are loaded: the run's line decides it, the checkpoints and the inference servers carry it (a model without the
	buffers, v1: nothing). Φ's phi_ buffers and the upgrade rule's: the environment's (EmpireConfig, a paired test's
	ALPHA_EMPIRE_*), then, with the version, the config's where the run's line sets them (phi_now at that version;
	config.unit_own_form): one source after every load, the learner's _ramp_phi and _unit_rule's (e5, 2026-11-15)."""
	features = getattr(model, "features", None)
	if features is None or not hasattr(features, "nk_beta"):
		return
	with torch.no_grad():
		features.nk_beta.fill_(float(getattr(config, "nk2_prior", 0.0)))
		features.nk_beta_fallback.fill_(float(getattr(config, "nk2_prior_fallback", 0.0)))
		features.nk_label.fill_(float(getattr(config, "nk2_label_prior", 0.0)))
		features.nk_follow.fill_(float(getattr(config, "nk2_follow", 0.0)))
		if hasattr(features, "adv_gain"):  # (the advantage head read by our own policy: config.adv_gain)
			features.adv_gain.fill_(float(getattr(config, "adv_gain", 0.0)))
		if hasattr(features, "exchange_close_on"):  # (END's starting preference in an exchange: config.exchange_close)
			features.exchange_close_on.fill_(1.0 if getattr(config, "exchange_close", False) else 0.0)
		if hasattr(features, "take_leads_on"):  # (TAKE_BEST leads GIVE_ALL: config.take_best_leads)
			features.take_leads_on.fill_(1.0 if getattr(config, "take_best_leads", False) else 0.0)
		if hasattr(features, "town_guard"):  # (bundle 60's town guard: config.town_guard)
			features.town_guard.fill_(float(getattr(config, "town_guard", 0.0)))
		if hasattr(features, "build_economy"):  # (the economy and BUILD: config.build_economy)
			features.build_economy.fill_(float(getattr(config, "build_economy", 0.0)))
		if hasattr(features, "empty_as_visited"):  # (config.empty_as_visited: the weights carry it to every inference server)
			features.empty_as_visited.fill_(1.0 if getattr(config, "empty_as_visited", True) else 0.0)
		if hasattr(features, "empire_unit_own"):  # (the upgrade rule: the labels' own, carried the same way; learner._unit_rule)
			features.empire_unit_own.fill_(1.0 if EmpireConfig().unit_own_form else 0.0)
		if hasattr(features, "give_all_exact"):  # (config.give_all_exact: GIVE_ALL's kept creature in its shown gain)
			features.give_all_exact.fill_(1.0 if getattr(config, "give_all_exact", False) else 0.0)
		if hasattr(features, "empire_alpha"):  # (ALPHA, the labels' own: the weights carry it to every inference server)
			features.empire_alpha.fill_(float(EmpireConfig().alpha))
		if hasattr(features, "empire_no_town"):  # (B2's no-town factor, the labels' own, carried the same way; the run's ramp: learner._empire_at)
			features.empire_no_town.fill_(float(EmpireConfig().no_town_factor))
		if hasattr(features, "phi_hero_base"):  # (Φ's hero base, armyless share, lead weight: the labels' own, carried the same way; the run's ramp: learner._ramp_phi)
			empire = EmpireConfig()
			features.phi_hero_base.fill_(float(empire.hero_base))
			features.phi_armyless_share.fill_(float(empire.armyless_share))
			features.phi_lead_weight.fill_(float(empire.lead_weight))
			features.phi_stock_floor.fill_(float(empire.stock_floor))
			if version is not None and any(float(getattr(config, name, start)) != start for name, _, start in PHI_FIELDS):
				for name, field_, _ in PHI_FIELDS:
					getattr(features, name).fill_(phi_now(config, version)[field_])
		if version is not None and getattr(config, "unit_own_form", False) and hasattr(features, "empire_unit_own"):
			features.empire_unit_own.fill_(1.0)
		if hasattr(features, "empire_last_town"):  # (config.no_town_last_town: the last town's stake term)
			features.empire_last_town.fill_(1.0 if getattr(config, "no_town_last_town", False) else 0.0)


def take_count(finished, config):
	"""(games, their decisions, whether the cap bound) of the next update from the waiting games in order (oldest first), or
	None while too few have finished: games until min_games_per_update of them hold decisions_per_update decisions; with
	config.update_decisions_cap, stopped early once update_games_floor are in and the next game would take the update past
	the cap (an update the cap bound needs no more games than that; one the cap does not bind waits as before)."""
	cap, floor = int(getattr(config, "update_decisions_cap", 0)), int(getattr(config, "update_games_floor", 0))
	n, decisions = 0, 0
	for game, _ in finished:
		if n >= config.min_games_per_update and decisions >= config.decisions_per_update:
			break
		if cap > 0 and n >= floor and decisions + len(game.decisions) > cap:
			return n, decisions, True
		n += 1
		decisions += len(game.decisions)
	if n < config.min_games_per_update or decisions < config.decisions_per_update:
		return None
	return n, decisions, False


def loop_charge_now(config, version):
	"""config.loop_charge's ramp (the loop charge): the charge at this version, stateless as no_town_now: 0 before
	loop_charge_from (or with the target at 0), then min(target, loop_charge_step x (version - loop_charge_from + 1))."""
	target, start = float(getattr(config, "loop_charge", 0.0)), int(getattr(config, "loop_charge_from", 0))
	if target <= 0.0 or version < start:
		return 0.0
	return min(target, float(getattr(config, "loop_charge_step", 0.01)) * (version - start + 1))


def no_town_now(config, version):
	"""config.no_town_factor's ramp (B2): the factor at this version, stateless as value_shared_now: 1 before
	no_town_from (or with the target at 1), then max(target, 0.9 ** (version - no_town_from + 1))."""
	target, start = float(getattr(config, "no_town_factor", 1.0)), int(getattr(config, "no_town_from", 0))
	if target >= 1.0 or version < start:
		return 1.0
	return max(target, 0.9 ** (version - start + 1))


PHI_FIELDS = (("phi_hero_base", "hero_base", HERO_BASE), ("phi_armyless_share", "armyless_share", ARMYLESS_SHARE), ("phi_lead_weight", "lead_weight", LEAD_WEIGHT), ("phi_stock_floor", "stock_floor", 1.0))  # (config's, EmpireConfig's, today's)


def phi_now(config, version):
	"""config.phi_*'s ramp: {EmpireConfig field: value} at this version, each from today's (empire.HERO_BASE,
	ARMYLESS_SHARE, LEAD_WEIGHT) to its target in phi_ramp equal steps, the first at phi_from; today's before it, and a
	target at today's value today's exactly. Stateless, as no_town_now."""
	step = min(1.0, max(0.0, (version - int(getattr(config, "phi_from", 0)) + 1) / max(1, int(getattr(config, "phi_ramp", 20)))))
	out = {}
	for name, field_, start in PHI_FIELDS:
		target = float(getattr(config, name, start))
		out[field_] = start if target == start else start + (target - start) * step
	return out


def campaign_model_kwargs(config, out, resume=False):
	"""What builds the campaign model this run trains: a resumed run's checkpoint says, else the config (model_kwargs);
	for an inference server made before the learner (battle_model/train.py: one server for both models)."""
	latest = Path(out) / "campaign" / "checkpoint_latest.pt"
	if resume and latest.exists():
		return torch.load(latest, map_location="cpu", weights_only=False)["model_kwargs"]
	if config.init_from:
		return torch.load(config.init_from, map_location="cpu", weights_only=False).get("model_kwargs") or model_kwargs(config)
	return model_kwargs(config)


def game_problem(game, players):
	"""Why a finished game must not be trained on (CampaignLearner._game_done), or None: an AI error, or fewer turn
	decisions than half a decision a player and day."""
	if not game.decisions:  # (a game that ended before its first decision: ALPHA_MAP_REQUIRE_MODEL's abort among them)
		return "no decision"
	if any(d.flags & TEACHER for d in game.decisions):  # (its choices are Nullkiller2's: no policy probability to train on)
		return "a teacher's game (AlphaTeacherAI)"
	errors = {color: summary.get("errors", 0) for color, summary in game.done.items() if summary.get("errors", 0)}
	if errors:
		return "AI errors " + ", ".join(f"{color} {n}" for color, n in sorted(errors.items()))
	days = max(game.ledgers) if game.ledgers else 0
	turns = sum(1 for d in game.decisions if d.kind == c.DecisionKind.TURN)
	if days and turns < 0.5 * players * days:
		return f"{turns} turn decisions in {days} days of {players} players"
	return None


class CardSampler:
	"""The card over a critic update (e5 for the user, 2026-11-20, S5): nvidia-smi sampled every second in the background
	(utilization %, memory used GB), torch's peak reserved; stop() gives card_util_mean / card_util_max /
	card_used_max_gb / card_reserved_peak_gb ({} off CUDA or without nvidia-smi). Never the run's end."""

	def __init__(self, device):
		import shutil
		import subprocess

		self.device, self.process = device, None
		smi = shutil.which("nvidia-smi") or next((p for p in ("/usr/lib/wsl/lib/nvidia-smi", "/usr/bin/nvidia-smi") if Path(p).exists()), None)  # (a systemd unit's PATH lacks WSL's)
		if getattr(device, "type", None) != "cuda" or smi is None:
			return
		try:
			torch.cuda.reset_peak_memory_stats(device)
			self.process = subprocess.Popen([smi, "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits", "-l", "1"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
		except Exception:  # noqa: BLE001
			self.process = None

	def note(self, stage):
		"""The card's peak allocated (GB) since the last note, kept for the stage just ended; torch's peak then reset (the
		reserved peak carried across: stop() gives the update's)."""
		if getattr(self.device, "type", None) != "cuda":
			return
		self.stages = getattr(self, "stages", [])
		self.reserved = max(getattr(self, "reserved", 0.0), torch.cuda.max_memory_reserved(self.device) / 2**30)
		self.stages.append((stage, torch.cuda.max_memory_allocated(self.device) / 2**30))
		torch.cuda.reset_peak_memory_stats(self.device)

	def stage_line(self):
		"""'stage GB ...' of the noted stages' peak allocated, or ""."""
		return "  ".join(f"{stage} {gb:.1f}" for stage, gb in getattr(self, "stages", []))

	def stop(self):
		if self.process is None:
			return {}
		try:
			self.process.terminate()
			out = self.process.communicate(timeout=5)[0]
			pairs = [tuple(float(v) for v in line.split(",")[:2]) for line in out.splitlines() if line.count(",") >= 1 and line.split(",")[0].strip().replace(".", "").isdigit()]
			if not pairs:
				return {}
			util = [u for u, _ in pairs]
			return {"card_util_mean": sum(util) / len(util), "card_util_max": max(util), "card_used_max_gb": max(m for _, m in pairs) / 1024.0, "card_reserved_peak_gb": max(getattr(self, "reserved", 0.0), torch.cuda.max_memory_reserved(self.device) / 2**30)}
		except Exception:  # noqa: BLE001
			return {}


PACE_MOST_S = 0.5  # (config.critic_pace: the longest one sleep, e5 2026-11-20)


XPR_ORDER = [("X", 0), ("P", 1), ("X", 1), ("R", 1)] + [(arm, r) for r in range(2, 200) for arm in "PXR"]  # (restart 8's eval order, e5 for the user 2026-11-23)
# Each eval arm's start-policy switches (scorer.SWITCHES; the prior alone otherwise, through one served path): the user's
# rulings via e5, 2026-11-23 (X: restart 8; Y1: batch 1)
ARM_SWITCHES = {
	"P": {},
	"R": {"recruit_offer": True},
	"X": {"recruit_offer": True, "move_plain_group": True},
	"X2": {"recruit_offer": True, "move_plain_group": True, "travel_other_group": True},
	"Y1": {"recruit_offer": True, "move_plain_group": True, "army_group": True, "fight_group": True, "recruit_same": True, "army_return": True, "cast_bias": True, "charge_net": True},
	"F": {"recruit_offer": True, "move_plain_group": True, "charge_net": True},
	"H": {"recruit_offer": True, "move_plain_group": True, "army_group": True, "fight_group": True, "recruit_same": True, "army_return": True, "cast_bias": True, "charge_net": True, "hall_bonus": True},
	"H2": {"recruit_offer": True, "move_plain_group": True, "army_group": True, "fight_group": True, "recruit_same": True, "army_return": True, "cast_bias": True, "charge_linear": True, "hall_bonus": True},
	"H3": {"recruit_offer": True, "move_plain_group": True, "army_group": True, "fight_group": True, "recruit_same": True, "army_return": True, "cast_bias": True, "charge_linear": True, "hall_bonus": True, "force_loss_high": True},
	"H5": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "charge_linear": True, "hall_bonus": True, "force_loss_high": True},
	"H5f": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True},  # (preset h5 as of 12:1x: scale 15; with the stock floor 0.10 its baseline)
	"Xo": {"recruit_offer": True, "move_plain_group": True},  # (X on the eval set other36, its own folder: e5's confirmation, 2026-11-23 12:3x)
	"H5fo": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True},  # (H5f on other36)
	"H5go": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "group_table_only": True},  # (H5g on other36: the groups one option in the table only, e5 2026-11-23 12:3x)
	"W5": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "charge_linear": True, "hall_bonus": True, "force_loss_15": True},  # (h5 + the MOVE-entry tilt at scorer_entry_gain: the scorer's judgement on the sane start policy)
	"Y5": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "charge_linear": True, "hall_bonus": True, "force_loss_high": True, "hall_save": True},
	"H6": {"recruit_offer": True, "move_plain_group": True, "army_group": True, "fight_group": True, "recruit_same": True, "army_return": True, "army_return_gate": True, "cast_bias": True, "charge_linear": True, "hall_bonus": True, "force_loss_high": True},
	"Y3": {"recruit_offer": True, "move_plain_group": True, "army_group": True, "fight_group": True, "recruit_same": True, "army_return": True, "cast_bias": True, "charge_linear": True, "hall_bonus": True, "force_loss_high": True, "hall_save": True},
	"Y4": {"recruit_offer": True, "move_plain_group": True, "army_group": True, "fight_group": True, "recruit_same": True, "army_return": True, "cast_bias": True, "charge_linear": True, "hall_bonus": True, "force_loss_high": True, "hall_save": True, "save_blocks_recruit": True, "save_recruit_price": True},
	"Y2": {"recruit_offer": True, "move_plain_group": True, "army_group": True, "fight_group": True, "recruit_same": True, "army_return": True, "cast_bias": True, "charge_net": True, "hall_bonus": True, "hall_save": True},
	"G": {"recruit_offer": True, "move_plain_group": True, "army_group": True, "fight_group": True, "recruit_same": True, "army_return": True, "cast_bias": True},
	# (e5 for the user 2026-11-23 18:1x-18:28, judged at day 7: A = h5 + A1 (a garrison buy with no hero there to lead it,
	# charged); N = A + spend_pause (NK2's pause, stronger, on every gold purchase off the hall path) + hall_city_only (the
	# hall bonus through the City Hall only, 0..8 from 4))
	"A": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True},
	# (T = N + recruit_take: a hero of ours in the town buys before it leaves, any hero, e5 for the user 2026-11-23 18:44)
	"T": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_city_only": True, "recruit_take": True},
	# (N2 = N + pause_hires: the spend pause on a hire once we have two heroes, e5 for the user 2026-11-23 19:03)
	"N2": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_city_only": True, "pause_hires": True},
	# (GA = N2 + take_stronger + bring_army, GAN = N + the same: the gather arm for the day-7 gap, e5 for the user 2026-11-23 19:03; "G" is the morning's arm)
	"GA": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_city_only": True, "pause_hires": True, "take_stronger": True, "bring_army": True},
	"GAN": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_city_only": True, "take_stronger": True, "bring_army": True},
	# (GI = GA + idle_moves: army a hero puts into a safe leaderless garrison charged as recruit_idle's, e5 for the user 2026-11-23 20:54)
	"GI": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_city_only": True, "pause_hires": True, "take_stronger": True, "bring_army": True, "idle_moves": True},
	# (GT = GA + recruit_take, GIT = GI + recruit_take: a hero in the town buys before it leaves, the unbought stock's leak, e5 for the user 2026-11-23 20:56)
	"GT": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_city_only": True, "pause_hires": True, "take_stronger": True, "bring_army": True, "recruit_take": True},
	"GIT": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_city_only": True, "pause_hires": True, "take_stronger": True, "bring_army": True, "idle_moves": True, "recruit_take": True},
	# (R = N + hall_delay: a hire's alternative cost while a hall is pending, in HIRE's prior and seen by the learned side;
	# RG = R + take_stronger + bring_army; e5 for the user 2026-11-23 21:14)
	"R": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_city_only": True, "hall_delay": True},
	"RG": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_city_only": True, "hall_delay": True, "take_stronger": True, "bring_army": True},
	# (NC = N with the hall path past the City Hall: the bonus (0..8 from 4) on hall_next's mark for every hall, the Capitol's chain
	# included (hall_wide, not hall_city_only); NV = N + the hall delay's views alone (hall_delay; its HIRE charge off): e5 for the user 2026-11-23 21:23)
	"NC": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True},
	"NCG": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "take_stronger": True, "bring_army": True},  # (e5 2026-11-24 01:01: NC + the hand-over pair, on the clean base; Mac arms only)
	"NCT": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "town_chain": True},  # (e5 2026-11-24 02:04: NC + Nullkiller2's town chain; Mac arms only)
	"NCI": {'recruit_offer': True, 'move_plain_group': True, 'fight_group': True, 'recruit_same': True, 'cast_bias': True, 'hall_bonus': True, 'charge_linear': True, 'force_loss_15': True, 'spend_pause': True, 'hall_wide': True},  # (e5 2026-11-24 02:21: NC without recruit_idle; Mac arms only)
	"NCP": {'recruit_offer': True, 'move_plain_group': True, 'fight_group': True, 'recruit_same': True, 'cast_bias': True, 'hall_bonus': True, 'charge_linear': True, 'force_loss_15': True, 'recruit_idle': True, 'hall_wide': True},  # (e5 2026-11-24 02:21: NC without spend_pause; Mac arms only)
	"NCB": {'recruit_offer': True, 'move_plain_group': True, 'fight_group': True, 'recruit_same': True, 'cast_bias': True, 'hall_bonus': True, 'charge_linear': True, 'force_loss_15': True, 'hall_wide': True},  # (e5 2026-11-24 02:58: NC without both recruit_idle and spend_pause; Mac arms only)
	"NCO": {'recruit_offer': True, 'move_plain_group': True, 'fight_group': True, 'recruit_same': True, 'cast_bias': True, 'hall_bonus': True, 'charge_linear': True, 'force_loss_15': True, 'recruit_idle': True, 'spend_pause': True, 'hall_wide': True, 'opening_order': True},  # (e5 2026-11-24 09:51: NC + the opening order; the client's ALPHA_MAP_OPENING on in its runs; Mac arms only)
	"NCG2": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_wide": True, "take_stronger": True, "bring_army": True, "bring_two": True},  # (e5 2026-11-24 01:50: NCG with bring_weight 0..4 from 2; Mac arms only)
	"NV": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_city_only": True, "hall_delay": True},
	"N": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True, "recruit_idle": True, "spend_pause": True, "hall_city_only": True},
}
X2_ORDER = [("X", 1), ("X2", 0), ("X2", 1)] + [(arm, r) for r in range(2, 200) for arm in ("P", "X", "X2")]  # (restart 9's)


class CampaignLearner:
	def __init__(self, config, out, device, battle, resume=False, server=None):
		"""out: the run's folder; battle: the battle learner's actors (actors.ActorPool: the evaluation's battle settings);
		server: an inference server view for the family "campaign" (a server shared with the battle model's), or None for
		one of its own."""
		self.config = config
		self.run = Path(out)
		self.out = self.run / "campaign"
		self.out.mkdir(parents=True, exist_ok=True)
		self.device = device
		self.battle = battle
		self.labels = LabelConfig(weights=tuple(config.label_weights), decision_price=config.decision_price)
		self.empire = EmpireConfig()
		torch.manual_seed(config.seed)
		self.kwargs = model_kwargs(config)
		self.worker = None
		if config.learner == "process":  # the updates' device is the process's; here the model only serves and evaluates
			device = torch.device("cpu")
			self.device = device
		self.model = build_model(self.kwargs).to(device).eval()
		mark_resets_done(self.model)  # (a fresh model: nothing to reset; a resumed or init_from one is rebuilt and loaded below)
		self._freeze_heads_only(config)
		self.optimizer = make_optimizer(self.model, config)
		self.version, self.lr_scale, self.games_used = 1, 1.0, 0  # version: the served model's (1: as the run starts)
		self.teacher_weight = config.teacher_kl  # (the teacher KL's weight, adapted after each update: config.teacher_kl_target)
		self.value_ev = None  # the value heads' explained variance, smoothed over ~10 updates: how far the credit trusts them
		self.credit_evidence = {}  # the credit check's (labels.credit_evidence): the step's errors by action type, kept
		self.credit_check = 1.0  # and its verdict, how far the step's estimate may be trusted (labels.credit_trust)
		self.end_evidence = {}  # the same for V_end's steps, the end credit's (campaign_end_credit/*)
		self.end_check = 1.0  # and its verdict (end_credit: config.end_credit_check)
		self.segment_evidence = [{}, {}, {}]  # (config.credit_segments: credit_evidence of each segment's surprise, 0-2 2-5 5-7 days)
		self.segment_k = (0.0, 0.0)  # (and the 2-5 and 5-7 segments' weights in the credit, from 0: the 2-day credit)
		self.type_evidence = {part: {} for part in TYPE_PARTS}  # (config.type_evidence: the policy's credit by action type, a reading)
		self.head_ev = {}  # each head's explained variance at the day starts, smoothed: how far it grades the next (grade_trust)
		self.value_pool, self.head_pool = None, {}  # their parts (labels.pooled_ev): the residual variance and the variance, smoothed apart
		self.step_counts = {"policy": 0, "critic": 0}  # (the per-step charts' x: every micro-batch and critic step since the run began)
		self.head_var, self.head_scale_updates = None, 0  # (config.head_scale) the heads' running target variances, the updates since it began
		self.policy_updates = 0  # (the policy's own updates, stage A's critic updates not among them: the credit gate reads the first)
		self.optimizers_reset = ""  # (config.reset_optimizers: the last mark applied)
		self.loss_scale, self.teacher_share = None, None  # (config.loss_shares) {"log_norm", "weight"} of the terms; the teacher's share
		self.trust_ema = None  # (config.trust_memory) trust's slow average, trust() floors it at config.trust_floor
		# (config.credit_belly; e5 for the user, 2026-11-21) the trust from the critic's daily heads at the belly's weights,
		# not V5 / V7: each day's fit parts pooled as value_pool's, their explained variance, its slow average apart
		self.belly_pool, self.belly_ev, self.belly_trust_ema = None, None, None
		self.head_residual, self.head_var_slow, self.head_residual_updates = None, None, 0  # (config.head_scale_by "residual") the heads' running fresh excess, the variances that scale it, the updates since it began
		self.head_weights_frozen = None  # (config.head_scale_freeze: the value heads' weights held, once that version is reached)
		# (config.value_jump_stop) the value-loss guard: why the updates are held (None: they run), the updates' games
		# dropped since, the fresh value loss's readings (progress.csv's on a resume, _judge_value's after), this process's own
		self.held, self.held_updates, self.value_readings, self.value_own = None, 0, [], 0
		self.grad_clips, self.clip_samples = None, []  # (config.grad_clip_by_group) the groups' clips once calibrated, the calibration's steps' norms till then
		self.gather_ramp_start = None  # (config.nk2_gather_ramp) the version at the ramp's first update
		self.valve = None  # (config.value_valve, kl_valve) valve_step's state: r_v's reference and window, s and k
		if getattr(config, "value_shared", 1.0) < 1.0 and getattr(config, "value_valve", False):
			raise ValueError("config.value_shared and config.value_valve both set the value terms' gradient into the shared layers: choose one")
		latest = self.out / "checkpoint_latest.pt"
		if resume and latest.exists():
			state = torch.load(latest, map_location=device)
			self.kwargs = state["model_kwargs"]
			self.model = build_model(self.kwargs).to(device).eval()
			self._freeze_heads_only(config)
			self.optimizer = make_optimizer(self.model, config)
			if migrated := migrate_subtypes(state, self.model):
				print(f"campaign: subtype tables folded to {c.SUBTYPE_ROWS} rows (train.migrate_subtypes): {', '.join(migrated)}", flush=True)
			self.model.load_state_dict(state["model"])
			self.aux_optimizer_state = state.get("aux_optimizer")  # (config.aux_head: _aux_setup loads it)
			if "optimizer" in state:
				load_optimizer(self.optimizer, self.model, state["optimizer"], state["model"].keys())
				if getattr(self.model, "book_row_reset_now", False):  # (M: the spellbook row zeroed at this load; its first moment too)
					from .train import zero_book_moment

					zero_book_moment(self.optimizer, self.model)
				if getattr(self.model, "recruit_rows_reset_now", False):  # (M: RECRUIT's hero rows copied at this load; their first moments zeroed)
					from .train import zero_recruit_moments

					zero_recruit_moments(self.optimizer, self.model)
			self.version, self.lr_scale, self.games_used = state["version"], state.get("lr_scale", 1.0), state.get("games_used", 0)
			self.teacher_weight = state.get("teacher_weight", config.teacher_kl)
			self.value_ev = state.get("value_ev")
			self.credit_evidence = state.get("credit_evidence", {})
			self.credit_check = credit_trust(credit_gaps(self.credit_evidence))
			self.end_evidence = state.get("end_evidence", {})
			self.end_check = credit_trust(credit_gaps(self.end_evidence))
			self.segment_evidence, self.segment_k = state.get("segment_evidence", [{}, {}, {}]), tuple(state.get("segment_k", (0.0, 0.0)))
			self.type_evidence = {part: state.get("type_evidence", {}).get(part, {}) for part in TYPE_PARTS}
			self.head_ev = state.get("head_ev", {})
			self.value_pool, self.head_pool = state.get("value_pool"), state.get("head_pool", {})
			self.head_var, self.head_scale_updates = state.get("head_var"), state.get("head_scale_updates", 0)
			mix = state.get("critic_mix") or {}  # (stage 3's state: the baselines, the share, the hold crossings, the frozen policy's hash, the own held-outs)
			self.mix_baselines, self.mix_crossings, self.mix_policy_hash = dict(mix.get("baselines", {})), int(mix.get("crossings", 0)), mix.get("policy_hash")
			self.own_heldouts = {}
			for key_, name_ in (mix.get("own_heldouts") or {}).items():  # (the files the held-outs were written to: the same games after a restart)
				import pickle as _pickle

				with open(self.out / name_, "rb") as f_:
					self.own_heldouts[key_] = _pickle.load(f_)
			if mix.get("own_share") is not None:
				self.own_share_now = float(mix["own_share"])
			self.joint_saved = state.get("joint_mix") or {}  # (joint_mix: the critic's running average, the share's schedule; _joint_setup)
			self.policy_updates = int(state.get("policy_updates", 0))  # (the policy's own updates: the credit gate's first)
			self.optimizers_reset = str(state.get("optimizers_reset", ""))
			self.loss_scale, self.teacher_share = state.get("loss_scale"), state.get("teacher_share")
			self.step_counts.update(state.get("step_counts") or {})
			self.trust_ema = state.get("trust_ema")
			self.belly_pool, self.belly_ev, self.belly_trust_ema = state.get("belly_pool"), state.get("belly_ev"), state.get("belly_trust_ema")
			self.head_residual, self.head_var_slow, self.head_residual_updates = state.get("head_residual"), state.get("head_var_slow"), state.get("head_residual_updates", 0)
			self.head_weights_frozen = state.get("head_weights_frozen")
			self.grad_clips, self.clip_samples = state.get("grad_clips"), state.get("clip_samples", [])
			self.gather_ramp_start = state.get("gather_ramp_start")
			self.valve = state.get("valve")
			print(f"campaign: resuming at version {self.version}", flush=True)
		elif config.init_from:
			state = torch.load(config.init_from, map_location=device)
			self.kwargs = state.get("model_kwargs") or self.kwargs
			self.model = build_model(self.kwargs).to(device).eval()
			self._freeze_heads_only(config)
			self.optimizer = make_optimizer(self.model, config)
			migrate_subtypes(state, self.model)
			self.model.load_state_dict(state["model"])
			print(f"campaign: starting from {config.init_from}", flush=True)
		if not (resume and latest.exists()) and getattr(config, "controls_from", ""):
			self.loss_scale, self.head_weights_frozen = controls_of(torch.load(config.controls_from, map_location="cpu", weights_only=False))
			print(f"campaign: the training controls of {config.controls_from}: the loss weights {self.loss_scale and self.loss_scale['weight']}, the value heads' held weights {'taken' if self.head_weights_frozen is not None else 'none'}", flush=True)
		set_advice_prior(self.model, config, self.version)
		CampaignLearner._apply_preset(self, config)
		CampaignLearner._preset_gate(self, config)
		# The separate critic (config.critic_net, critic.py): its own network and optimizer, saved beside the policy's in
		# the checkpoint ("critic", "critic_optimizer"), never served; the policy's link_map trains toward its states
		self.critic = self.critic_optimizer = None
		# The critic's Nullkiller2 games, made on the fly by supply.Games' kind "nk2", each used once (nk2_stream.py; the
		# user, 2026-11-19): its held-out fixed from the first games and saved beside the checkpoints (a restart reads it)
		self.nk2_stream = self.nk2_heldout_batch = self.nk2_heldout_daily_batch = None
		if nk2_only(config) and not (getattr(config, "critic_net", False) and getattr(config, "nk2_stream", False) and int(getattr(config, "nk2_rows", 0)) > 0):
			raise ValueError(f"campaign.stage {config.stage} needs campaign.critic_net, campaign.nk2_stream and campaign.nk2_rows > 0")
		if getattr(config, "critic_net", False) and getattr(config, "nk2_stream", False):
			from .nk2_stream import NK2Stream

			self.nk2_stream = NK2Stream(config.nk2_heldout_games, config.nk2_heldout_rows, config.nk2_floor_games, heldout_path=self.out / "nk2_heldout.pkl",
				daily_heldout_path=(self.out / "nk2_heldout_fresh.pkl") if getattr(config, "nk2_heldout_fresh", False) else (self.out / "nk2_heldout_daily.pkl") if int(getattr(config, "critic_days", 0) or 0) > 0 else None)
			# (config.nk2_heldout_fresh, stage scorer, e5 2026-11-22: the stream's second held-out slot (the critic's daily one,
			# unread by the scorer) takes this start's first new games, their seeds never drawn before; it becomes the scorer's
			# headline once fixed, the first held-out (seeds every start drew again) kept as "seen seeds"; training goes on)
			CampaignLearner.take_carried_nk2(self, resume)
			print(f"campaign: the critic's NK2 stream: {config.nk2_games} games at once here, {config.nk2_remote} loader workers for remote slots, {config.nk2_days} days a game; an update takes {config.nk2_rows or 'by critic_pool_share'} rows leaving {config.nk2_floor_games} games in the buffer, no game starts past {config.nk2_buffer_cap_games}; the held-out {'read from ' + str(self.out / 'nk2_heldout.pkl') if self.nk2_stream.heldout is not None else f'the first {config.nk2_heldout_games} games ({config.nk2_heldout_rows} rows)'}", flush=True)
		if getattr(config, "critic_net", False):
			from .critic import Critic, critic_kwargs, critic_optimizer, load_critic

			self.critic_kwargs = critic_kwargs(config, self.kwargs)
			self.critic = Critic(**self.critic_kwargs).to(device).eval()
			mark_resets_done(self.critic.body)
			set_advice_prior(self.critic.body, config, self.version)
			mirror_empire(self.critic.body, self.model)
			self.critic_optimizer = critic_optimizer(self.critic, config)
			self.belly_rule = None
			if int(getattr(config, "critic_days", 0) or 0) > 0:  # (the belly: B and its rule, campaign_model/belly.py)
				from .belly import BellyRule

				self.belly_rule = BellyRule(belly=config.belly_start, days=config.critic_days, end_share=config.belly_end_share, growth_weight=config.growth_weight, window=config.belly_window,
					patience=config.belly_patience, step=config.belly_step, down_rise=config.belly_down_rise, cooldown=config.belly_cooldown, new_best=config.belly_new_best, floor=config.belly_floor,
					hold=bool(getattr(config, "belly_hold", False)))
			resumed_critic = False
			if resume and latest.exists():
				saved = torch.load(latest, map_location=device, weights_only=False)
				resumed_critic = "critic" in saved
				if self.belly_rule is not None and saved.get("belly_rule"):  # (B, its windows and its memory as they were)
					from .belly import BellyRule

					self.belly_rule = BellyRule(**saved["belly_rule"])
					print(f"campaign: the belly resumed at B {self.belly_rule.belly:.2f} ({self.belly_rule.windows} windows judged, {len(self.belly_rule.moves)} moves)", flush=True)
				if self.belly_rule is not None:
					self.belly_rule.hold = bool(getattr(config, "belly_hold", False))  # (the line's, at every start)
					if self.belly_rule.hold:
						print(f"campaign: the belly HELD at B {self.belly_rule.belly:.2f}: no UP while campaign.belly_hold is set (DOWN as before)", flush=True)
				if "critic" in saved:
					self.critic, self.critic_optimizer, added = load_critic(self.critic, config, saved["critic"], saved["critic_optimizer"])
					self.critic_own_weight = min(float(saved.get("critic_own_weight", 1.0)), float(getattr(config, "critic_own_cap", CRITIC_OWN_CAP)))  # (a lowered cap from the first update)
					print(f"campaign: the critic resumed ({sum(p.numel() for p in self.critic.parameters())} parameters){f'; new, from 0: {len(added)} tensors ({added[0].split(chr(46))[0]}), its own optimizer group' if added else ''}", flush=True)
				del saved
			from .critic import rates_line

			print(f"campaign: the critic's rates in use: {rates_line(self.critic_optimizer)} (the line's critic_lr, critic_head_lr)", flush=True)
			self.model.link_outputs = True
			self.model.link_before_again = bool(getattr(config, "link_before_again", False))  # (stage B: the link at the critic's point)
			self._resumed_critic = resumed_critic
			print(f"campaign: the critic network: {self.critic_kwargs}, {sum(p.numel() for p in self.critic.parameters())} parameters", flush=True)
		if getattr(config, "nk2_inputs", False) or config.nk2_prior or config.nk2_prior_fallback or config.nk2_label_prior or config.nk2_follow or not getattr(config, "nk2_teacher", True):
			print(f"campaign: schema 19: Nullkiller2's view as inputs {'on' if getattr(config, 'nk2_inputs', False) else 'off'} (off in {getattr(config, 'nk2_input_dropout', 0.0):g} of the training games), its own choice followed at a chance of {config.nk2_follow:g}, the prior on it {config.nk2_label_prior:g}, on its best candidate {config.nk2_prior:g} (fallback {config.nk2_prior_fallback:g}), the teacher's loss {'on' if getattr(config, 'nk2_teacher', True) else 'OFF'}", flush=True)
		if stale_clips(self.grad_clips, config.grad_clip_since):  # (a recalibration: config.grad_clip_since)
			print(f"campaign: the gradient clips of v{self.grad_clips.get('version', '?')} measured again (grad_clip_since {config.grad_clip_since})", flush=True)
			self.grad_clips, self.clip_samples = None, []
		if clip_settings(config.grad_clip_groups, "campaign.grad_clip_groups"):  # (the groups' clips by hand, over any calibrated ones)
			self.grad_clips = clip_settings(config.grad_clip_groups, "campaign.grad_clip_groups")
		# The teacher (config.teacher_kl): a frozen imitation of Nullkiller2 whose KL the update adds
		self.teacher = None
		if config.teacher_kl > 0 and config.learner == "process":
			raise SystemExit("campaign.teacher_kl: the 'process' learner does not take the teacher (use 'turns' or 'thread')")
		if config.teacher_kl > 0 and not config.teacher_checkpoint and config.nk2_advice <= 0:
			raise SystemExit("campaign.teacher_kl needs a teacher: campaign.teacher_checkpoint (a model's KL) or campaign.nk2_advice (Nullkiller2's own)")
		if config.teacher_kl > 0 and config.teacher_checkpoint:  # (with nk2_advice alone, teacher_kl is only the teacher's weight)
			state = torch.load(config.teacher_checkpoint, map_location="cpu")
			self.teacher = build_model(state.get("model_kwargs") or self.kwargs)
			migrate_subtypes(state, self.teacher)
			self.teacher.load_state_dict(state["model"])
			self.teacher = self.teacher.to(device).eval().requires_grad_(False)
			print(f"campaign: the teacher's KL at {config.teacher_kl}, the teacher {config.teacher_checkpoint}", flush=True)
		# The features module on the CPU (its priors' corrections are learned: refreshed after each update) for the
		# foresight's labels, computed from decoded inputs on the CPU while the model trains on the GPU (learner "turns")
		self.features_cpu = copy.deepcopy(self.model.features).cpu()
		# The labels of each game as it arrives, in processes of their own (labeler.py): the trainer's thread never waits
		self._ramp_no_town()  # (B2's factor at the resume version: the labels' and the model's)
		self._ramp_phi()  # (Φ's hero base, armyless share and lead weight at the resume version, the same way)
		self._unit_rule()  # (the upgrade rule, config.unit_own_form)
		if getattr(self, "critic", None) is not None and getattr(config, "critic_body_from_policy", False) and not self._resumed_critic:
			# (one init, the user 2026-11-19: "on batch 0 I expect the shared layer to be identical"; after the ramps, so
			# the empire's buffers are the policy's as it will be served)
			copied = body_from_policy(self.critic, self.model)
			print(f"campaign: the critic's body set to the policy's, {copied} tensors (one init: identical at batch 0)", flush=True)
		mark = str(getattr(config, "reset_optimizers", "") or "")
		if mark and self.optimizers_reset != mark:  # (stage D: once a mark; the checkpoint carries it)
			reset_optimizers(self, mark)
		if getattr(self, "critic", None) is not None and getattr(config, "stage", "joint") in ("policy", "critic_mix", "joint_mix") and getattr(config, "policy_body_from_critic", False) and self.policy_updates == 0 and not (getattr(config, "stage", "joint") == "critic_mix" and resume and getattr(self, "mix_policy_hash", None)):
			# (stage B, e5 for the user 2026-11-19: the policy's shared layers set to the trained critic's, link_map at the
			# identity so the link reads 0; at the stage's start, before its first game is played and served, so the first
			# update's old log-probabilities are the copied policy's own)
			copied = policy_from_critic(self.model, self.critic)
			print(f"campaign: stage policy: the policy's shared layers set to the critic's, {copied} tensors; link_map at the identity", flush=True)
			before = {n: float(b_) for n, b_ in self.model.features.named_buffers() if n.startswith(("empire_", "phi_")) and b_.numel() == 1}
			self._ramp_no_town()  # (the copy brings the critic body's empire_/phi_ buffers, the checkpoint's: joint10p served v1913 at stock floor 1/3 against the run's 0.10 until update 1914's ramp; the run's values again, as served)
			self._ramp_phi()
			self._unit_rule()
			mirror_empire(self.critic.body, self.model)
			moved = {n: (v, float(getattr(self.model.features, n))) for n, v in before.items() if float(getattr(self.model.features, n)) != v}
			print(f"campaign: stage policy: the run's Φ set again after the copy: {', '.join(f'{n} {a_:.4g} -> {b_:.4g}' for n, (a_, b_) in moved.items()) or 'nothing changed'}", flush=True)
			if getattr(self, "heads_only", None) is not None:  # (the frozen set's hash after the copy: the run's own reference)
				from . import heads_only

				names = heads_only.frozen_names(self.model, getattr(self, "heads_only_keep", ()))
				before = [n for n in names if n not in ("features.hall_bonus", "features.save_day_cost", "features.force_loss") and not n.startswith(("build_loss_view.", "recruit_loss_view."))]
				print(f"campaign: stage policy: the frozen set after the copy: {len(names)} tensors, hash {heads_only.tensors_hash(self.model.state_dict(), names)}; the set before batch 2: {len(before)} tensors, hash {heads_only.tensors_hash(self.model.state_dict(), before)}", flush=True)
		if as_policy(config):
			CampaignLearner._policy_probe(self, start=True)  # (the start policy's outputs on the fixed probe: the reference)
		if self.heads_only:
			from . import heads_only

			if self.policy_updates == 0:  # (the step's start: Adam fresh over the trained set, the KL control at 1, the clips calibrated anew)
				self.optimizer = make_optimizer(self.model, config)
				self.lr_scale, self.grad_clips, self.clip_samples = 1.0, None, []
			f, fp, t, tp = self.heads_only
			names = heads_only.frozen_names(self.model)
			print(f"campaign: heads only: Adam {adam_fingerprint(self.optimizer.state_dict())} (policy updates {self.policy_updates})", flush=True)  # (the restart's gate: the checkpoint's own, read before the stop)
			print(f"campaign: heads only: frozen {f} tensors ({fp} parameters), hash {heads_only.tensors_hash(self.model.state_dict(), names)}; trained {t} tensors ({tp} parameters); the optimizer's groups: " + ", ".join(f"{g.get('name')} {sum(p.numel() for p in g['params'])}" for g in self.optimizer.param_groups), flush=True)
		if getattr(config, "stage", "joint") == "scorer":  # (the move scorer, step 1.2: scorer.py)
			CampaignLearner._scorer_setup(self, config, resume)
		CampaignLearner._aux_setup(self, config)
		CampaignLearner._joint_setup(self, config)
		self.labeler = Labeler(self.labels, self.empire, foresight=self.kwargs.get("architecture") == "v2", share_target=config.share_target)
		if config.credit == "schedule" and config.share_target != "change":
			raise SystemExit("campaign.credit 'schedule' reads the share heads as changes: it needs campaign.share_target 'change'")
		if config.share_target == "change" and config.credit in ("horizon", "mix"):
			raise SystemExit(f"campaign.share_target 'change' with credit '{config.credit}': that credit reads the heads as shares (use 'attributed')")
		self.label_futures = {}  # id(game) -> its Future (precomputed takes it)
		if config.learner == "process":
			# (UpdateProcess alone is tested; with the games supply.py hands this process since 2026-10-30 it never ran)
			raise SystemExit("campaign.learner 'process' has not run since the supply's rebuild (2026-10-30): use 'turns' (or 'thread')")
		battle_play.SOCKET_DIR.mkdir(parents=True, exist_ok=True)
		from battle_model.actors import inference_device

		from battle_model import remote

		shared, freeze = getattr(config, "value_shared", 1.0), getattr(config, "loss_shares_freeze", 0)
		if shared < 1.0 and getattr(config, "loss_shares", False) and not (freeze and self.version >= freeze):
			raise ValueError(f"config.value_shared {shared} with the loss shares not frozen (loss_shares_freeze {freeze}, version {self.version}): their balancing would raise the value's weight against it")
		port = battle.config.remote_port  # (workers on other machines: remote.py)
		self.own_server = server is None
		self.server = server or InferenceServer(battle_play.SOCKET_DIR / f"campaign-{os.getpid()}.sock", device=inference_device(config.inference_device), family="campaign", model_kwargs=self.kwargs, threads=config.inference_threads, processes=config.inference_processes, tcp_port=port + remote.CAMPAIGN_PORT if port else 0)
		if getattr(config, "stage", "joint") in ("policy", "critic_mix", "joint_mix") and getattr(self, "policy_updates", 0) == 0 and str(getattr(config, "policy_start_record", "") or "") and not getattr(self, "mix_policy_hash", None):
			CampaignLearner._start_record_gate(self)  # (GATE R: the model as it will be served against the adopted arm's own record)
		self.server.set_model("current", self.version, self.model)
		if getattr(config, "stage", "joint") in ("policy", "critic_mix", "joint_mix") and getattr(self, "policy_updates", 0) == 0:
			CampaignLearner._served_buffers_line(self, "at the first publish")
		if getattr(config, "stage", "joint") == "scorer":  # (the scorer served once the server is here; phase 2's arm S asks for it from the first game)
			CampaignLearner._serve_scorer(self)
			stream = getattr(self, "nk2_stream", None)
			if getattr(config, "nk2_heldout_fresh", False) and stream is not None:
				print(f"campaign: stage scorer: the fresh held-out (config.nk2_heldout_fresh): {'read from ' + str(stream.daily_heldout_path.name) if stream.daily_heldout is not None else 'from the first ' + str(stream.heldout_games) + ' new games of this start (their seeds never drawn before)'}; the first held-out kept as seen seeds", flush=True)
			if stream is not None and stream.heldout is None and stream.buffer:  # (a carried buffer over the cap starts no new game: the held-out from its games)
				used = stream.heldout_from_buffer()
				print(f"campaign: stage scorer: the held-out made from {used} of the carried buffer's games ({sum(g['trained'] for g in stream.heldout or [])} rows; out of the buffer, never trained on)", flush=True)
		if self.device.type != "cpu":
			use_fused(self.optimizer)
		self.finished = []  # finished games: (records.Game, play.GameInfo), from supply.Supply
		self.lock = threading.Condition()
		self.stop = threading.Event()
		self.running = threading.Event()  # (kept for workers on the old protocol: always set, evaluations pause nothing)
		self.running.set()
		self.evaluation = None  # the evaluation's thread while one plays (start_eval)
		self.eval_error = None
		self.stats = Counter()
		self.model_lock = threading.Lock()  # the learner thread's update against a checkpoint taken by an evaluation
		self.battle_epoch = 0
		self.key_prefix = ""  # (a worker's games: its name first, remote.Hub)
		self.failed_runs = []
		self.threads = []
		if getattr(config, "critic_net", False):  # (the tracked set alone, its own folder: tb_filter.WHITELIST)
			from .tb_filter import FilteredWriter

			self.writer = FilteredWriter(SummaryWriter(self.run / "tensorboard" / "main"))
		else:
			self.writer = SummaryWriter(self.run / "tensorboard" / "campaign")
		self.progress = self.out / "progress.csv"
		if not self.progress.exists() or not resume:
			with self.progress.open("w", newline="") as f:
				csv.writer(f).writerow(COLUMNS)
		else:  # a resume after columns were added: the old rows get them, empty (rows were misaligned without this)
			from battle_model.train import upgrade_csv

			upgrade_csv(self.progress, COLUMNS)
			self.value_readings = fresh_readings(self.progress, since=int(getattr(config, "value_jump_from", 0) or 0))
		(self.out / "held").unlink(missing_ok=True)  # (the value-loss guard's note of a hold: a restart lifts it)
		# A new run evaluates its starting model first; a resumed one when eval_minutes have passed since its last eval
		# (by eval.csv's time: restarts must not keep putting evals off)
		evals = self.out / "eval.csv"
		if resume and evals.exists():  # (its columns grew: vs_previous, vs_first)
			from battle_model.train import upgrade_csv

			upgrade_csv(evals, evaluate.COLUMNS)
		self.last_eval = time.monotonic() - (time.time() - evals.stat().st_mtime) if resume and evals.exists() else None
		if resume and evals.exists() and config.teacher_mix == "score" and (getattr(self, "teacher", None) is not None or config.nk2_advice > 0):
			# The teacher's weight from the last evaluation's score, its source (evaluate): the checkpoint is the updates',
			# and a weight an evaluation set after the last update came back unchanged (2026-11-01 16:16 CST: 19, not eval
			# 56's 13.76)
			with evals.open(newline="") as f:
				rows = list(csv.DictReader(f))
			score = evaluate.eval_score(rows[-1]) if rows else float("nan")  # (OWN's in a split evaluation)
			if np.isfinite(score):
				self.teacher_weight, self.teacher_share = teacher_weight_for(score), teacher_share_for(score)
				print(f"campaign: the teacher's weight {self.teacher_weight:.2f} (its gradient share {self.teacher_share:.2f} with config.loss_shares) from the last eval's score {score:.3f}", flush=True)
		# Each finished game is on disk from its arrival until the checkpoint of the update that trained on it is saved
		# (a waiting game's inputs live only there: strip_inputs). A stop drops them: our own games are never carried
		# over a restart (the user, 2026-11-20: "we should carry it for NK2 games only, not for self play ever"; until
		# then a resumed run took them back, _reload_spool, since 2026-11-01). NK2's own games: nk2_buffer_carry
		self.spool = self.out / "finished"
		self.spool.mkdir(exist_ok=True)
		self._drop_spool(resume)

	# ---- games ----

	def _spool_game(self, game, info):
		"""Writes the game to the spool (whole, or not at all: a stop while it is written leaves only its .tmp)."""
		path = self.spool / f"{time.time_ns()}-{id(game)}.pkl"
		tmp = path.with_suffix(".tmp")
		try:
			with tmp.open("wb") as f:
				pickle.dump((game, info), f, protocol=pickle.HIGHEST_PROTOCOL)
			tmp.rename(path)
			game.spool_path = str(path)
		except OSError as error:
			print(f"campaign: FAILURE: a finished game not written to {self.spool}: {error}", flush=True)

	def _drop_spool(self, resume):
		"""The finished games a stopped run had not trained on, deleted (never taken back: our own games are not carried
		over a restart, the user's rule of 2026-11-20); a resumed run says how many, and the .tmp a stop cut off."""
		games, cut = sorted(self.spool.glob("*.pkl")), sorted(self.spool.glob("*.tmp"))
		for path in games + cut:
			path.unlink()
		if resume and games:
			print(f"campaign: {len(games)} finished games of our own from before the stop dropped (never carried over a restart: the user, 2026-11-20)", flush=True)

	def start(self):
		"""The games are the supply's (battle_model/supply.py); here only the learner thread, in its modes."""
		if self.config.learner in ("thread", "process"):
			self.threads.append(threading.Thread(target=self._learn, daemon=True))
		for thread in self.threads:
			thread.start()

	def close(self):
		self.stop.set()
		with self.lock:
			self.lock.notify_all()
		for thread in self.threads:
			thread.join(timeout=150)
		CampaignLearner.carry_nk2(self)  # (the update thread done: no take after this)
		if self.evaluation is not None:
			self.evaluation.join(timeout=600)
		if getattr(self, "labeler", None):
			self.labeler.close()
		if self.worker:
			self.worker.close()
		if self.own_server:
			self.server.close()
		self.writer.close()

	def carry_nk2(self):
		"""(config.nk2_buffer_carry, a planned stop only) the NK2 stream's buffer written for the next start. The NK2 stream
		alone (the user: never our own games): the own games' spool, the eval games and the held-outs are not touched."""
		from .nk2_stream import CARRY_FILE, PLANNED_STOP

		stream = getattr(self, "nk2_stream", None)
		if stream is None or not getattr(self.config, "nk2_buffer_carry", False) or not PLANNED_STOP.is_set():
			return
		try:
			games, groups = stream.save_buffer(self.out / CARRY_FILE, self.version)
			print(f"campaign nk2 stream: the buffer kept for the next start: {games} games, {groups} game-days (after v{self.version})", flush=True)
		except Exception as error:  # noqa: BLE001 (a stop never fails on it: the games are then lost, as before)
			print(f"campaign nk2 stream: FAILURE: the buffer not kept: {str(error)[:200]}", flush=True)

	def take_carried_nk2(self, resume):
		"""(config.nk2_buffer_carry) the buffer a planned stop kept, back into the NK2 stream once (a resumed run only); a
		file the run will not read (a fresh run, the carry off) is deleted, so it can never come back later."""
		from .nk2_stream import CARRY_FILE

		path = self.out / CARRY_FILE
		if not (resume and getattr(self.config, "nk2_buffer_carry", False)):
			if path.exists():
				path.unlink()
				print(f"campaign nk2 stream: a kept buffer not taken (fresh run or carry off): deleted", flush=True)
			return
		got = self.nk2_stream.load_buffer(path)
		if got:
			print(f"campaign nk2 stream: the buffer kept by the last stop taken back: {got[0]} games, {got[1]} game-days (written after v{got[2]})", flush=True)

	def note_epoch(self, epoch):
		"""The battle learner's latest update, for the logs (learner "thread")."""
		self.battle_epoch = epoch

	def _learn(self):
		"""The campaign learner's own thread: an update whenever its games are in."""
		if self.device.type == "cpu" and self.config.torch_threads > 0 and not self.worker:  # (the process sets its own)
			torch.set_num_threads(self.config.torch_threads)
		while not self.stop.is_set():
			try:
				ran = self.step(self.battle_epoch)
			except Exception as error:  # an update that fails is reported, and the next one tried
				import traceback

				print(f"campaign: an update failed: {error}\n{traceback.format_exc()}", flush=True)
				self.stats["update_failures"] += 1
				ran = False
			if not ran:
				with self.lock:
					self.lock.wait(timeout=5)

	def _game_done(self, key, map_name, players, game, info, game_map):
		"""A finished game (one of this machine's, or a worker's: supply.Supply) for the next updates; its labels start now
		(labeler.py), with the features as they are."""
		self._log_game(key, map_name, players, game, info)
		if getattr(self.config, "stage", "joint") == "scorer":  # (the move scorer's measurement games: read, never trained on)
			CampaignLearner._arm_game(self, key, game, info, map_name)
			return
		# A game is checked before it is trained on, and one that fails the check is left out with a FAILURE: a sign of a
		# bug elsewhere. Any AI error (a good game reports none: 8,118 of joint5's 10,206 games had none, 46 one or two),
		# or fewer turn decisions than half a player-day's (a player in the game decides each day, if only to end its turn).
		# 2,042 games ran with the inference servers down, ended every turn unasked and reached their day caps with no
		# decision, and were taken as finished (2026-10-31)
		problem = game_problem(game, players)
		if problem:
			with self.lock:
				self.stats["rejected_games"] = left = self.stats.get("rejected_games", 0) + 1
			if left == 1 or left % 100 == 0:
				print(f"campaign: FAILURE: game {key} left out ({problem}); {left} games left out so far", flush=True)
			return
		self._spool_game(game, info)
		if getattr(self, "labeler", None):
			game.labels_version = self.version
			self.label_futures[id(game)] = self.labeler.submit(label_source(game), self.features_cpu, empire=self.empire)  # (not on the game: it is pickled to the labeler after this returns)
		strip_inputs(game)
		with self.lock:
			self.finished.append((game, info))
			self.stats["games"] += 1
			self.stats["game_maps"] += game_map
			self.lock.notify_all()

	def _log_game(self, key, map_name, players, game, info):
		"""One line per finished game in <run>/campaign/games.jsonl: how and when it ended, each player's end."""
		snapshots = sorted([*game.ledgers.values(), *game.final], key=lambda s: (s["day"], bool(s.get("final"))))
		end = snapshots[-1] if snapshots else {"players": [], "day": 0}
		line = {
			"key": key, "map": map_name, "players": players, "status": info.status, "seconds": round(info.seconds, 1), "version": self.version,
			"days": game.days, "last_day": max(game.ledgers) if game.ledgers else 0, "end_day": end["day"], "decisions": len(game.decisions),
			"end": {COLORS[p["color"]]: {"status": p["status"], "towns": len(p["towns"]), "heroes": len(p["heroes"])} for p in end["players"]},
			"ai": game.done,
			"host": getattr(info, "host", "") or None,  # (the machine that played it: the PC's games and the worker's apart, 2026-11-14)
		}
		with (self.out / "games.jsonl").open("a") as f:
			f.write(json.dumps(line) + "\n")

	def _failed(self, message, run_dir=None):
		with self.lock:
			self.stats["game_failures"] += 1
		print(f"campaign: {message[:400]}", flush=True)
		if run_dir:
			self.failed_runs.append(run_dir)
			while len(self.failed_runs) > KEEP_FAILED_RUNS:
				shutil.rmtree(self.failed_runs.pop(0), ignore_errors=True)

	# ---- updates ----

	def waiting_decisions(self):
		"""Decisions of the finished games no update has taken (the supply's permits keep them under `ahead` updates' worth)."""
		with self.lock:
			return sum(len(g.decisions) for g, _ in self.finished[CampaignLearner._mix_reserved(self):])

	def waiting_games(self):
		"""Finished games no update has taken (the supply's permits keep at least min_games_per_update coming)."""
		with self.lock:
			return max(0, len(self.finished) - CampaignLearner._mix_reserved(self))

	def _mix_reserved(self):
		"""(stage critic_mix) the finished games kept for the served preset's own held-out while it is not built: not
		waiting for an update, so the permits keep games coming (the Mac dry run of 2026-11-24 00:20: two games in, the
		held-out wanting three, no permit). 0 in every other stage."""
		if getattr(self.config, "stage", "joint") != "critic_mix":
			return 0
		key = str(getattr(self.config, "prior_preset", "") or "")
		return int(getattr(self.config, "critic_own_heldout_games", 12)) if key not in getattr(self, "own_heldouts", {}) else 0

	def ready(self):
		"""Whether an update's games are in (what _take would take); campaign.stage "critic": the NK2 stream's take."""
		if bool(getattr(self.config, "scorer_eval_only", False)):  # (the eval-only line: no take; its tick (_eval_only_tick) waits by itself)
			return True
		if getattr(self.config, "stage", "joint") == "critic_mix":  # (stage 3: the NK2 take and our own games)
			return CampaignLearner._mix_ready(self)
		if nk2_only(self.config):  # (stage "scorer" too: the same take)
			return CampaignLearner.critic_ready(self)
		with self.lock:
			return take_count(self.finished, self.config) is not None

	def _take(self):
		"""The games of the next update (oldest first), or None while too few have finished. The supply starts games only
		while the finished and running ones hold under `ahead` updates' worth (supply.Supply.allow), so nothing is played
		to be dropped; beyond DROP_BEYOND updates' worth (a safety: games already in flight when the learner stalled) the
		oldest are dropped (counted)."""
		config = self.config
		with self.lock:
			# (an update's worth: its decisions or its games' as the permits count it, whichever is more)
			mean = sum(len(g.decisions) for g, _ in self.finished) / max(1, len(self.finished))
			update = max(config.decisions_per_update, config.min_games_per_update * mean)
			while len(self.finished) > config.min_games_per_update and sum(len(g.decisions) for g, _ in self.finished[1:]) >= DROP_BEYOND * update:
				self.stats["dropped_games"] += 1
				dropped, _ = self.finished.pop(0)
				getattr(self, "label_futures", {}).pop(id(dropped), None)
				unspool([dropped])
			count = take_count(self.finished, config)
			if count is None:
				return None
			n, decisions, capped = count
			taken, self.finished = self.finished[:n], self.finished[n:]
			left = len(self.finished)
		if getattr(config, "update_decisions_cap", 0) > 0:  # (the cap's line each update)
			print(f"campaign update size: {n} games, {decisions} decisions, {left} games left waiting; the cap {'bound' if capped else 'did not bind'} (cap {config.update_decisions_cap}, floor {config.update_games_floor})", flush=True)
		return taken

	def _print_pair_readings(self):
		"""(e5, deploy 77) each update: schema 21's weights as they move from 0 (the two reach columns' norms, pair_today's
		four: END's and MULTI's for one exchange today and two or more) and B2's factor as the labels use it. After the
		update, outside any graph; a diagnostic, its error a line, never the update's end."""
		try:
			reach, pair = getattr(getattr(self.model, "reach", None), "mlp", None), getattr(self.model, "pair_today", None)
			if reach is None or pair is None:
				return
			cols = reach.up.weight.detach()[:, -2:].float().norm(dim=0).tolist()
			w = pair.weight.detach().float().tolist()  # [END, MULTI] x [one today, two or more]
			print(f"campaign schema 21: reach's pair columns |w| unchanged {cols[0]:.2e} today {cols[1]:.2e}; pair_today END {w[0][0]:+.2e}/{w[0][1]:+.2e} MULTI {w[1][0]:+.2e}/{w[1][1]:+.2e}; B2's f {float(getattr(self.empire, 'no_town_factor', 1.0)):.3f}", flush=True)
		except Exception as error:  # noqa: BLE001
			print(f"campaign schema 21's readings failed: {error!r}", flush=True)

	def _ramp_no_town(self):
		"""config.no_town_factor's ramp (B2): self.empire (the labels', the labeler's for each game submitted from now) and
		the model's buffer at this version's f; nothing while the target is 1 (the EmpireConfig as it was, bit for bit)."""
		if float(getattr(self.config, "no_town_factor", 1.0)) >= 1.0:
			return
		f = no_town_now(self.config, self.version)
		self.empire = replace(self.empire, no_town_factor=f)
		for model in (self.model, getattr(self, "features_cpu", None)):
			features = getattr(model, "features", model)
			if features is not None and hasattr(features, "empire_no_town"):
				features.empire_no_town.fill_(f)

	def _ramp_phi(self):
		"""config.phi_*'s ramp: self.empire (the labels', the labeler's for each game submitted from now) and the model's
		phi_ buffers at this version's values (phi_now); nothing while every target is today's (the EmpireConfig as it
		was, ALPHA_EMPIRE_* included, bit for bit)."""
		if all(float(getattr(self.config, name, start)) == start for name, _, start in PHI_FIELDS):
			return
		values = phi_now(self.config, self.version)
		self.empire = replace(self.empire, **values)
		for model in (self.model, getattr(self, "features_cpu", None)):
			features = getattr(model, "features", model)
			if features is not None and hasattr(features, "phi_hero_base"):
				features.phi_hero_base.fill_(values["hero_base"])
				features.phi_armyless_share.fill_(values["armyless_share"])
				features.phi_lead_weight.fill_(values["lead_weight"])
				features.phi_stock_floor.fill_(values["stock_floor"])

	def _unit_rule(self):
		"""config.unit_own_form (the user's upgrade rule): self.empire (the labels', the labeler's) and the model's
		empire_unit_own buffer; nothing while it is off (the EmpireConfig as it was, ALPHA_EMPIRE_UNIT_OWN included)."""
		if not getattr(self.config, "unit_own_form", False):
			return
		self.empire = replace(self.empire, unit_own_form=True)
		for model in (self.model, getattr(self, "features_cpu", None)):
			features = getattr(model, "features", model)
			if features is not None and hasattr(features, "empire_unit_own"):
				features.empire_unit_own.fill_(1.0)

	def step(self, epoch):
		"""One campaign update (_step), then the GPU mode (gpu_mode, the user 2026-11-18: runtime/gpu_mode "95" or "80",
		read at each update's end, 95 when missing or unreadable): at 80 the trainer waits so its busy share is about 0.8
		of the wall time and releases its cached GPU memory, for another job's compute and memory. Never the run's end."""
		self._step_started = time.monotonic()
		self.gpu_mode = gpu_mode()
		with autorelease_pool():  # (e5 2026-11-30: the Mac's driver objects autoreleased during an update, let go at its end; battle_model.device)
			done = CampaignLearner._step(self, epoch)  # (through the class: the tests drive step() with a SimpleNamespace for self)
			if done and getattr(getattr(self, "device", None), "type", None) == "mps":
				# (e5 2026-11-30: the trainer held 3.3 GB of GPU memory from an update's end to the next one's start, about
				# half of each cycle, against 0.2 GB before its first update; the cached blocks among it are let go here,
				# as after the policy's steps, and the next update takes its blocks again)
				torch.mps.empty_cache()
		if done:
			now = time.monotonic()
			self._last_update_end = now
			if self.gpu_mode == 80:
				try:
					time.sleep(max(0.0, (now - self._step_started) * (1.0 / 0.8 - 1.0)))
					if getattr(getattr(self, "device", None), "type", None) == "cuda" and hasattr(torch._C, "_host_emptyCache"):
						torch._C._host_emptyCache()
				except Exception as error:  # noqa: BLE001 (a diagnostic never ends the run)
					print(f"campaign: the gpu mode's wait failed ({type(error).__name__}: {str(error)[:120]})", flush=True)
		# The GPU's cache emptied after every update, done or not, in both modes (e5, 2026-11-18: joint9's second update
		# after each restart ran out of memory, eight times, with 23.4 GB reserved between updates). config.critic_keep_cache
		# (the critic stage and the policy stage; e5 for the user, 2026-11-20 and 2026-11-21: the card's memory flat, not
		# 1 -> 20 GB an update) keeps it, under cuda_memory_fraction's cap (train.keeps_cache)
		keep = keeps_cache(self.config)
		if getattr(getattr(self, "device", None), "type", None) == "cuda" and not keep:
			try:
				torch.cuda.empty_cache()
			except Exception as error:  # noqa: BLE001
				print(f"campaign: emptying the GPU's cache failed ({type(error).__name__}: {str(error)[:120]})", flush=True)
		return done

	def _step(self, epoch, half=None):
		"""One update if its games are in (the battle learner calls this between its updates); True if it ran. half
		"policy": stage joint_mix's policy update (_joint_step)."""
		if getattr(self.config, "stage", "joint") == "joint_mix" and half is None:
			return CampaignLearner._joint_step(self, epoch)
		if getattr(self.config, "stage", "joint") in ("critic", "critic_mix"):  # (the critic alone on the NK2 stream: _critic_step; critic_mix: + our own games)
			return CampaignLearner._critic_step(self, epoch)
		if getattr(self.config, "stage", "joint") == "scorer":  # (the move scorer on the NK2 stream's pairs: _scorer_step)
			return CampaignLearner._scorer_step(self, epoch)
		games = self._take()
		if games is None:
			return False
		CampaignLearner._ramp_no_town(self)  # (B2's factor at this version: the update's labels and model, the labeler's next games; the tests' learners are namespaces)
		CampaignLearner._ramp_phi(self)  # (Φ's hero base, armyless share and lead weight at this version, the same way)
		CampaignLearner._unit_rule(self)  # (the upgrade rule, config.unit_own_form)
		if getattr(self, "held", None) is not None:
			# The value-loss guard holds the updates (_judge_value): the model stays as it is, served and evaluated as
			# before, and the games that would have made this update are dropped (their battles went to the battle
			# learner as they were played). A restart lifts it: somebody has looked
			with self.lock:
				for game, _ in games:
					getattr(self, "label_futures", {}).pop(id(game), None)
				self.stats["dropped_games"] += len(games)
			unspool(game for game, _ in games)
			self.held_updates += 1
			if self.held_updates % 20 == 1:
				print(f"campaign: FAILURE: the updates are HELD at version {self.version} ({self.held}); {self.held_updates} updates' games dropped since. A restart lifts the hold", flush=True)
			return False
		started, memory = time.time(), [("waited", rss_gb())]
		pins = [("waited", pinned_gb())]  # (the pinned host reserve at each mark: a diagnostic beside memory's RSS)
		marks = [("waited", time.perf_counter())]  # (each stage's moment: the seconds between them on the memory line)
		unread = [game for game, _ in games if not restore_inputs(game)]  # (strip_inputs: only their spool files had them)
		if unread:
			games = [(game, info) for game, info in games if not any(game is u for u in unread)]
			unspool(unread)
		CampaignLearner._progress_tab(self, games)  # (the user's live numbers on the training games themselves, their inputs restored: progress/*)
		memory.append(("taken", rss_gb()))
		pins.append(("taken", pinned_gb()))
		marks.append(("taken", time.perf_counter()))
		played = []
		for game, _ in games:
			game.all_decisions = game.decisions  # (the foresight's labels count record serials: the battles' point at them)
			game.decisions = usable(game.decisions)
			if game.decisions and game.ledgers:
				played.append(game)
		if not played:
			unspool(game for game, _ in games)
			return False
		if getattr(self.config, "stage", "joint") == "joint_mix":  # (the critic's own games from this update's, kept as its groups before they are unspooled)
			CampaignLearner._joint_stash(self, played)
		if getattr(self, "critic", None) is not None:
			set_advice_prior(self.critic.body, self.config, self.version)
			mirror_empire(self.critic.body, self.model)  # (after the ramps of this update: the policy's Φ)
		with CampaignLearner._credit_critic(self):  # (joint_mix: the critic's running average serves the credit)
			starts = critic_day_starts(self.critic, played, self.model_lock, self.empire) if getattr(self, "critic", None) is not None else day_starts(self.model, played, self.model_lock)
		trust, (weight, outcome) = self.grade_trust(), self.end_credit()
		memory.append(("starts", rss_gb()))
		pins.append(("starts", pinned_gb()))
		release_pinned(self.device)  # (boundary: critic_day_starts' pinned wire chunks, before the labels and the update)
		marks.append(("starts", time.perf_counter()))
		foresight = [] if self.kwargs.get("architecture") == "v2" else None  # (v2's foresight labels, each game's)
		sets = [] if getattr(self.config, "nk2_advice", 0) > 0 else None  # (the teacher's entries beyond the advice's: advice.teacher_sets)
		decisions, targets, labels, growth, returns, advantages, errors, players, forecasts, row = [], [], [], [], [], [], [], [], [], Counter()
		growth_real, attributed = [], {"share_now": [], "taken": []}
		# (config.critic_days: our own rows' daily labels, for the belly's credit and the critic's own steps in stage C)
		daily_days = int(getattr(self.config, "critic_days", 0) or 0) if getattr(self, "critic", None) is not None and (getattr(self.config, "credit_belly", False) or not as_policy(self.config)) else 0
		daily_t, daily_z = [], []
		privileged = [] if self.config.privileged_critic and getattr(self.model, "privileged", None) is not None and getattr(self, "critic", None) is None else None  # (privileged_rivals, each game's)
		critic_parts, critic_rows = [], []  # (config.critic_net)
		end = {"targets": [], "real": [], "step": [], "week": [], "price": []}
		if self.config.schedule_action_price > 0:  # (each decision's actions through its 7-day window: labels.actions_ahead)
			end["actions"] = []
		loop_seen = {}  # (config.loop_charge: labels.loop_flags' repeat dialogs, for the log line)
		if getattr(self.config, "loop_charge", 0.0) > 0:  # (each decision's loop type: labels.loop_rows; the charge itself after the concatenation)
			end["loops"] = []
		streams = ([], [])  # each decision's game and player, and its place among the player's records (config.memory_steps)
		hidden = []  # (each decision's game hid Nullkiller2's own choice: config.nk2_choice_games, play.choice_hidden)
		for g, game in enumerate(played):
			# The labeler's labels, as the game arrived (b1, 2026-10-30: a game's labels from one table version, one update
			# old, act like a target network); past MAX_LABEL_STALENESS updates they are computed here with today's tables
			staleness = self.version - getattr(game, "labels_version", self.version)
			row["label_staleness"] = max(row["label_staleness"], staleness)
			future = getattr(self, "label_futures", {}).pop(id(game), None)
			pre = precomputed(future, game) if staleness <= MAX_LABEL_STALENESS and future is not None else None
			if pre is None:
				t, mixed, price = label(game, self.labels, self.empire)
				if self.config.share_target == "change":
					t = share_change_labels(game, self.empire)
				z = growth_labels(game, self.empire)
				real = end_labels(game, self.empire)
				steps = end_steps(game)
			else:
				t, mixed, price, z, real, steps = pre["t"], pre["mixed"], pre["price"], pre["z"], pre["real"], (pre["step"], pre["week"])
			# (the change heads are graded on real outcomes only: the ladder mixes a forecast in as a share)
			ladder_trust = trust if self.config.share_target == "share" else {k: v for k, v in trust.items() if not k.startswith("V")}
			graded, grown = ladder_targets(game, t, z, starts[g], ladder_trust, self.config.outcome_share_min)
			forecasts.append(start_forecasts(starts[g], t, z, real))
			fresh = np.array([d.version >= self.version - self.config.max_record_age for d in game.decisions])
			row["dropped_old"] += int((~fresh).sum())
			# The end credit's steps, as rows of this update (a decision after a fresh one is fresh: versions only grow)
			rows = np.where(fresh, len(decisions) + np.cumsum(fresh) - 1, -1)
			for name, index in zip(("step", "week"), steps):
				end[name].append(np.where(index >= 0, rows[np.maximum(index, 0)], -1)[fresh])
			end["targets"].append(end_targets(game, real, starts[g], trust.get("Vend", 0.0), self.config.outcome_share_min)[fresh])
			end["real"].append(real[fresh])
			end["price"].append(price[fresh])
			if "actions" in end:
				end["actions"].append(actions_ahead(game)[fresh])
			if "loops" in end:
				end["loops"].append(loop_rows(game, stats=loop_seen)[fresh])
			if privileged is not None:
				privileged.append(privileged_rivals(game, fresh, len(decisions), self.empire))
			if getattr(self, "critic", None) is not None:  # (the critic's rivals at every row; its rows: one decision drawn per player-day)
				critic_parts.append(privileged_rivals(game, fresh, len(decisions), self.empire))
				groups = {}
				for j, d in enumerate([d for d, keep in zip(game.decisions, fresh) if keep]):
					groups.setdefault((d.color, d.day), []).append(len(decisions) + j)
				critic_rows.extend(int(np.random.choice(rows_)) for rows_ in groups.values())
			decisions += [d for d, keep in zip(game.decisions, fresh) if keep]
			hidden.append(np.full(int(fresh.sum()), choice_hidden(game), dtype=bool))
			place, count = {}, Counter()  # (all_decisions: every record as sent, unusable ones too: a gap breaks a sequence)
			for d in getattr(game, "all_decisions", game.decisions):
				place[id(d)], count[d.color] = count[d.color], count[d.color] + 1
			streams[0].append(np.array([g * len(COLORS) + COLORS.index(d.color) for d in game.decisions], dtype=np.int64)[fresh])
			streams[1].append(np.array([place[id(d)] for d in game.decisions], dtype=np.int64)[fresh])
			if foresight is not None:
				# (labels precomputed before a label was added, a spooled game's at a resume: computed again here)
				rows = pre["foresight"] if pre is not None and "foresight" in pre and LABEL_NAMES <= pre["foresight"].keys() else labels_of(game, self.features_cpu)
				if getattr(self.config, "aux_head", False):  # (the auxiliary head's labels beside the foresight's: the batch's "fs:aux")
					from .aux_head import labels_of as aux_labels_of

					rows = {**rows, "aux": pre["aux"] if pre is not None and "aux" in pre else aux_labels_of(game, self.features_cpu)["aux"]}
				foresight.append({name: value[fresh] for name, value in rows.items()})
			if sets is not None:  # (over all the game's decisions: what we did counts, usable or not)
				full = getattr(game, "all_decisions", game.decisions)
				kept = {id(d) for d in game.decisions}
				used = np.array([id(d) in kept for d in full], dtype=bool)
				sets.append(tuple(part[used][fresh] for part in teacher_sets(full)))
				row["set_agree"] += set_agreement([d for d, keep in zip(game.decisions, fresh) if keep], *sets[-1])
				row["set_advised"] += sum(1 for d, keep in zip(game.decisions, fresh) if keep and d.advice is not None)
			targets.append(graded[fresh])
			labels.append(t[fresh])
			growth.append(grown[fresh])
			growth_real.append(z[fresh])  # (the real log values, for loss_noise's growth credit)
			if daily_days:
				from .labels import daily_offsets

				daily_t.append(share_change_labels(game, self.empire, offsets=daily_offsets(daily_days))[fresh])
				daily_z.append(growth_labels(game, self.empire, offsets=daily_offsets(daily_days))[fresh])
			returns.append((mixed - price)[fresh])
			if self.config.credit == "attributed":  # (our share as the day starts, what we took: ppo_update makes the credit)
				try:
					now, took = attributed_labels(game, self.empire)
				except Exception as error:  # (a game whose labels fail is no credit, never the trainer's end: a FAILURE to look into)
					print(f"campaign: FAILURE: attributed labels of a game failed ({type(error).__name__}: {str(error)[:200]}): no credit from it", flush=True)
					now, took = np.full(len(game.decisions), np.nan, np.float32), np.full(len(game.decisions), np.nan, np.float32)
				attributed["share_now"].append(now[fresh])
				attributed["taken"].append(took[fresh])
			if self.config.credit == "schedule":  # (ppo_update makes the credit, from these labels and its prepass)
				advantages.append(np.zeros(int(fresh.sum()), dtype=np.float32))
			elif self.config.credit in ("horizon", "attributed"):  # (its errors feed the credit check, kept for the record)
				a, error = horizon_advantages(game, t, price, self.trust(), self.labels, self.config.outcome_share_min, self.config.myopic_weight, self.credit_check, parts=True)
				advantages.append(a[fresh])
				errors.append(error[fresh])
				players.append(np.array([g * len(COLORS) + COLORS.index(d.color) for d in game.decisions])[fresh])
			else:  # "mix": the label mix minus the heads' mix
				advantages.append((mixed - price - np.array([np.dot(d.value, self.labels.weights) for d in game.decisions], dtype=np.float32))[fresh])
			row["label_sum"] += float(np.nansum(mixed[fresh]))
			row["price_sum"] += float(price[fresh].sum())
		if not decisions:
			return False
		memory.append(("labels", rss_gb()))
		pins.append(("labels", pinned_gb()))
		release_pinned(self.device)  # (boundary: before ppo_update's prepass and steps pin their own)
		marks.append(("labels", time.perf_counter()))
		self._note_head_ev(forecasts)  # (for the next update's grades: these were graded by the trust before them)
		targets, labels, growth = np.concatenate(targets), np.concatenate(labels), np.concatenate(growth)
		gather_weight = self.gather_weight_now()
		row["gather_weight"] = gather_weight
		valve_s, valve_k = self.valve_now()
		row["valve_s"], row["kl_target"] = valve_s, self.config.target_kl * valve_k
		if hasattr(self.model, "value_valve"):
			with self.model_lock:
				self.model.value_valve.fill_(valve_s)
		with np.errstate(all="ignore"):
			spread = np.nanstd(np.where(np.isfinite(targets), targets, np.nan), axis=0)
		row["value_target_std"] = float(np.nanmean(spread)) if np.isfinite(spread).any() else float("nan")
		returns, advantages = np.concatenate(returns), np.concatenate(advantages)
		end = {name: np.concatenate(parts) for name, parts in end.items()}
		if "loops" in end:
			end["loop_charge"] = loop_charge_now(self.config, self.version)
		if foresight is not None:
			foresight = {name: np.concatenate([rows[name] for rows in foresight]) for name in foresight[0]}
		if sets is not None:
			sets = tuple(np.concatenate([game_sets[k] for game_sets in sets]) for k in range(3))
		row["trust"] = self.trust()
		end["outcome"], end["weight"] = outcome, weight if self.config.credit == "horizon" else (self.config.attributed_end_weight if weight > 0 else 0.0) if self.config.credit in ("attributed", "schedule") else 0.0
		attributed = {name: np.concatenate(parts) for name, parts in attributed.items()} if self.config.credit == "attributed" else None
		row["end_credit"] = end["weight"]
		row["end_week_share"] = outcome
		if errors:  # the credit check: the step's estimate against what then happened, by action type (labels.credit_evidence)
			self.credit_evidence = credit_evidence(decisions, np.concatenate(errors), np.concatenate(players), self.credit_evidence)
			gaps = credit_gaps(self.credit_evidence)
			self.credit_check = credit_trust(gaps)
			row["credit_trust"] = self.credit_check
			row["credit_gaps"] = gaps
		if self.worker:  # (the process saves checkpoint_latest.pt, with its optimizer)
			state, metrics, lr_scale = self.worker.update(decisions, targets, returns, self.labels.weights, {"version": self.version + 1, "nk2_gather_weight": gather_weight, "gather_ramp_start": self.gather_ramp_start, "value_valve": valve_s, "target_kl": self.config.target_kl * valve_k, "valve": self.valve, "games_used": self.games_used + len(games), "value_ev": self.value_ev, "credit_evidence": self.credit_evidence, "head_ev": self.head_ev, "value_pool": self.value_pool, "head_pool": self.head_pool}, advantages, growth, labels, end, foresight)
			with self.model_lock:
				self.model.load_state_dict(state)
				self.lr_scale = lr_scale
				self.version += 1
				self.policy_updates = getattr(self, "policy_updates", 0) + 1
				self.server.set_model("current", self.version, self.model)
				if self.policy_updates == 1 and as_policy(self.config):
					CampaignLearner._served_buffers_line(self, f"after the first update's publish (version {self.version})")
				CampaignLearner._save_term_grads(self, metrics.pop("term_grads", None))
				self.games_used += len(games)
				self._refresh_features()
				CampaignLearner._policy_probe(self)
		else:
			out_of_memory = None
			with self.model_lock, CampaignLearner._credit_critic(self):  # (joint_mix: the critic's running average serves the credit)
				try:
					metrics, self.lr_scale = ppo_update(self.model, self.optimizer, decisions, targets, returns, replace(self.config, nk2_gather_weight=gather_weight, target_kl=self.config.target_kl * valve_k, **({"value_weight": 0.0, "privileged_critic": False} if getattr(self, "critic", None) is not None else {}), **({"passes": 0} if getattr(self.config, "stage", "joint") == "critic_own" else {})), critic=self._critic_batch(critic_parts, critic_rows) if getattr(self, "critic", None) is not None else None, device=self.device, lr_scale=self.lr_scale, weights=self.labels.weights, advantages=advantages, growth=growth, labels=labels, end=end, foresight=foresight, growth_real=np.concatenate(growth_real), daily_real=(np.concatenate(daily_t), np.concatenate(daily_z)) if daily_t else None, belly_value=self.belly_rule.belly if getattr(self, "belly_rule", None) is not None else None, attributed=attributed, teacher=self.teacher, teacher_weight=self.loss_weights()["teacher"], share_trust=CampaignLearner.credit_trust(self), growth_trust=self.grade_trust().get("G7", 0.0), teacher_sets=sets, loss_weights=self.loss_weights() if getattr(self.config, "loss_shares", False) else None, head_scale=self._head_scale() if getattr(self.config, "head_scale", False) else None, measure_noise=bool(self.config.noise_every) and self.version % self.config.noise_every == 0, streams=(np.concatenate(streams[0]), np.concatenate(streams[1])), clips=self.grad_clips if self.config.grad_clip_by_group else None, privileged={name: np.concatenate([part[name] for part in privileged]) for name in privileged[0]} if privileged else None, hidden=np.concatenate(hidden) if hidden else None, segment_k=self.segment_k if getattr(self.config, "credit_segments", False) else None, credit_gate=(getattr(self.config, "credit_horizons", False) or getattr(self.config, "credit_belly", False)) and getattr(self, "policy_updates", 0) == 0)
				except RuntimeError as error:  # (handled below, once the error's frames, and their tensors, are gone)
					if not is_out_of_memory(error):  # (Apple's GPU raises a plain RuntimeError: train.out_of_memory, e5 2026-11-28)
						raise
					import traceback

					where = " < ".join(f"{Path(f.filename).name}:{f.lineno} {f.name}" for f in reversed(traceback.extract_tb(error.__traceback__)[-5:]))
					out_of_memory = f"{str(error)[:700]} AT {where}"  # (the whole message: allocated against reserved; and where it asked)
			if out_of_memory is not None:
				# The run goes on (2026-11-01: two of joint7's updates ran out of the GPU's 27 GB and ended it, and their
				# games with it): this update's games are dropped, as games with no decisions are; the weights keep the
				# steps it took, served with the next update
				torch.cuda.empty_cache()
				print(f"campaign update {self.version + 1}: out of GPU memory, its {len(games)} games dropped: {out_of_memory}", flush=True)
				unspool(game for game, _ in games)
				return False
			with self.model_lock:
				if self.device.type == "mps":
					torch.mps.empty_cache()  # (the battle learner's lesson: MPS keeps blocks of every size it saw)
				self.version += 1
				self.policy_updates = getattr(self, "policy_updates", 0) + 1
				self.server.set_model("current", self.version, self.model)
				if self.policy_updates == 1 and as_policy(self.config):
					CampaignLearner._served_buffers_line(self, f"after the first update's publish (version {self.version})")
				CampaignLearner._save_term_grads(self, metrics.pop("term_grads", None))
				self.games_used += len(games)
				self._refresh_features()
				CampaignLearner._policy_probe(self)
				self._note_value_ev(metrics)
				self.teacher_weight = adapted_teacher_weight(self.teacher_weight, metrics.get("teacher_kl"), self.config.teacher_kl_target)
				self._note_gradients(metrics)
				balance_critic_own(self, metrics)
				note_own_fit(self, metrics)
				self._calibrate_clips(metrics)
				if metrics.get("head_residual") is not None:  # (config.head_scale_by "residual": for the next update; its ramp goes on)
					self.head_residual, self.head_var_slow, self.head_residual_updates = metrics["head_residual"], metrics["head_var_slow"], self.head_residual_updates + 1
				freeze = getattr(self.config, "head_scale_freeze", 0)
				if freeze and self.version >= freeze and getattr(self, "head_weights_frozen", None) is None and metrics.get("head_weights"):
					self.head_weights_frozen = metrics["head_weights"]  # (config.head_scale_freeze: the weights this update used, from now on)
					print(f"campaign: the value heads' weights held from v{self.version} (config.head_scale_freeze {freeze}): " + "  ".join(f"{name} " + "/".join(f"{w:.2f}" for w in values) for name, values in self.head_weights_frozen.items()), flush=True)
				if metrics.get("head_var") is not None:  # (config.head_scale: for the next update; the ramp goes on)
					self.head_var, self.head_scale_updates = metrics["head_var"], getattr(self, "head_scale_updates", 0) + 1
					weights = metrics.get("head_weights") or {}
					print("campaign value heads' weights (ramp %.2f): " % min(1.0, self.head_scale_updates / HEAD_SCALE_RAMP) + "  ".join(f"{name} " + "/".join(f"{w:.2f}" for w in values) for name, values in weights.items()) + "  target std " + "  ".join(f"{name} " + "/".join(f"{v ** 0.5:.3f}" for v in values) for name, values in self.head_var.items()), flush=True)
				CampaignLearner._print_pair_readings(self)  # (the tests' learners are namespaces)
				if "loop_charge" in metrics:  # (config.loop_charge, each update: its size, the rows it takes and what they had)
					print(f"campaign loop charge: c {metrics['loop_charge']:.3f}; charged {metrics['loop_share']:.3f} of the credited rows ("
						+ ", ".join(f"{name} {metrics[f'loop_share_{j + 1}']:.3f}" for j, name in enumerate(LOOP_TYPES))
						+ f"), their mean advantage before the charge {metrics['loop_adv_before']:+.4f}; a pair's same-day repeat dialogs {loop_seen.get('repeat_dialogs', 0)}, "
						+ f"not loops {loop_seen.get('repeat_not_loop', 0) / max(loop_seen.get('repeat_dialogs', 0), 1):.3f}, of those troops back to the last giver {loop_seen.get('repeat_not_loop_back', 0) / max(loop_seen.get('repeat_not_loop', 0), 1):.3f}", flush=True)
				CampaignLearner.keep_ridge(self, metrics)
				CampaignLearner._aux_readings(self, metrics)
				CampaignLearner.belly_observe(self, metrics, judge=not as_policy(self.config))  # (the rule fed while the critic trains; B held in stage policy)
				write_step_losses(self, metrics)  # (before the save: the checkpoint's step_counts include this update's steps; rehearsal 4 found them one update behind, so a restart's charts re-used its x)
				self._save(self.out / "checkpoint_latest.pt")
				stage = getattr(self.config, "stage", "joint")
				if (stage in ("policy", "joint_mix") and self.policy_updates % POLICY_KEEP_EVERY == 0) or (stage == "critic_own" and self.version % CRITIC_KEEP_EVERY == 0):  # (stage B: the random-walk check's weights; stage C: the critic's tables)
					self._save(self.out / f"checkpoint_{self.version:05d}.pt")
		unspool(game for game, _ in games)  # (in the checkpoint now: this process's, or the update process's)
		if self.worker:  # (the process saved its checkpoint with the trust before this update: one update behind)
			self._note_value_ev(metrics)
		end_errors = metrics.pop("end_step_error", None)
		if end_errors is not None and errors:  # the end credit's check, the 7-day one's for V_end's steps (logged only)
			self.end_evidence = credit_evidence(decisions, end_errors, np.concatenate(players), getattr(self, "end_evidence", None))
			row["end_credit_gaps"] = credit_gaps(self.end_evidence)
			self.end_check = credit_trust(row["end_credit_gaps"])  # (for the next update's end credit: end_credit)
			row["end_check"] = self.end_check
		credits = metrics.pop("type_credit", None)
		if credits is not None:  # (config.type_evidence: a reading, never the update's end)
			try:
				CampaignLearner._note_type_evidence(self, decisions, credits, np.concatenate(streams[0]), np.concatenate(hidden) if hidden else None)  # (the tests' learners are namespaces)
			except Exception as error:
				print(f"campaign: FAILURE: the type evidence ({type(error).__name__}: {str(error)[:200]})", flush=True)
		surprises = metrics.pop("segment_surprise", None)
		if surprises is not None:  # (config.credit_segments: each segment's evidence, and the k's for the next update)
			row.update(self._note_segments(decisions, surprises, np.concatenate(streams[0]), np.concatenate(hidden) if hidden else None))
		self._relabel_waiting()
		memory.append(("updated", rss_gb()))
		pins.append(("updated", pinned_gb()))
		marks.append(("updated", time.perf_counter()))
		features = getattr(self.model, "features", None)
		if features is not None and hasattr(features, "correction_values"):  # (2026-11-15: the new bounded corrections, each update)
			values = features.correction_values()
			print("campaign corrections: " + "  ".join(f"{name} {value:+.4f}" for name, value in values.items()), flush=True)
			if getattr(self, "writer", None) is not None:
				for name, value in values.items():
					self.writer.add_scalar(f"campaign_corrections/{name}", value, self.version)
		self._log(epoch, games, decisions, row, metrics, time.time() - started)
		memory.append(("logged", rss_gb()))
		pins.append(("logged", pinned_gb()))
		marks.append(("logged", time.perf_counter()))
		# The update's freed memory back to the system: glibc kept it, and the trainer climbed from ~4 GB after each
		# restart to 11-14 GB within ~4 updates (2026-11-01), memory the games here could not have. Every name holding the
		# update's games or their arrays goes first (2026-11-14, the heap census: `played` and the loops' last `game` kept
		# the whole update's restored inputs, ~19.5 KB a decision, alive through the trim, so "trimmed" read the update
		# itself; it changes that reading and the level between updates, not the peak the supply's memory gate reserves)
		del games, decisions, played, game, starts, end, foresight, sets, targets, labels, growth, returns, advantages, errors, players, streams, privileged, hidden
		trim_memory()
		if self.device.type == "cuda" and hasattr(torch._C, "_host_emptyCache"):
			torch._C._host_emptyCache()  # (the pinned staging's cached blocks: the trainer held 1.85 GB of such mappings)
		memory.append(("trimmed", rss_gb()))
		pins.append(("trimmed", pinned_gb()))
		marks.append(("trimmed", time.perf_counter()))
		if all(value == value for _, value in memory):
			print("campaign memory (GB, this process): " + "  ".join(f"{stage} {value:.1f}" for stage, value in memory), flush=True)
		if any(value == value for _, value in pins):
			print("campaign pinned host (GB, the caching host allocator's reserve): " + "  ".join(f"{stage} {value:.2f}" for stage, value in pins), flush=True)
		print("campaign stages (seconds): " + "  ".join(f"{b[0]} {b[1] - a[1]:.1f}" for a, b in zip(marks, marks[1:])), flush=True)
		CampaignLearner._report_critic(self, metrics)
		return True

	def _report_critic(self, metrics):
		"""Each update's critic report (an update of either stage): the per-step charts, the critic's per-head charts and
		its critic/ set, the "campaign critic:" line, the NK2 stream's line and nk2/ charts, the GPU's memory."""
		credit = {k: v for k, v in metrics.items() if k.startswith("credit_") and isinstance(v, (int, float))} if isinstance(metrics, dict) else {}
		if credit:  # (config.credit_horizons: each term's and point's readings, credit/ in TensorBoard; e5 2026-11-19)
			for key, value in credit.items():
				if value == value:
					self.writer.add_scalar(f"credit/{key[len('credit_'):]}", float(value), self.version)
			print("campaign credit: " + "  ".join(f"{key[len('credit_'):]} {float(value):.4g}" for key, value in sorted(credit.items())), flush=True)
		if isinstance(metrics, dict) and metrics.get("credit_belly_weights") is not None:  # (the belly's credit: its weights in use, each day's rms share of A, the agreement)
			rms = metrics.get("credit_belly_rms") or []
			print(f"campaign belly credit: B {metrics.get('credit_belly', float('nan')):.2f}, days 0..{metrics.get('credit_belly_last_day')} weights {metrics['credit_belly_weights']}, the end {metrics.get('credit_belly_end_weight', float('nan')):.2f}"
				f"; each day's rms share of A {rms[: int(metrics.get('credit_belly_last_day', 0)) + 1]}, the end's {rms[-1] if rms else float('nan')}"
				f"; the share trust next {CampaignLearner.trust(self):.3f} (the daily heads' explained variance at the weights {getattr(self, 'belly_ev', None) if getattr(self, 'belly_ev', None) is not None else float('nan'):.4f})", flush=True)
			for day, value in enumerate(rms[:-1]):
				if value == value and value > 0:
					self.writer.add_scalar(f"credit/belly_rms_day_{day:02d}", float(value), self.version)
			if rms:
				self.writer.add_scalar("credit/belly_rms_end", float(rms[-1]), self.version)
			agree = metrics.get("credit_belly_agreement") or {}
			if agree:
				print("campaign belly agreement (mean (t) at the mix | the longest known day | the week of V_end): " + "  ".join(
					f"{cls} " + " | ".join(f"{v[0]:+.3f}({v[1]:+.1f})" for v in (cols.get('mix', (float('nan'),) * 3), cols.get('longest', (float('nan'),) * 3), cols.get('end', (float('nan'),) * 3)))
					for cls, cols in sorted(agree.items(), key=lambda kv: -kv[1].get('mix', (0, 0, 0))[2])[:12]), flush=True)
		if isinstance(metrics, dict):
			write_step_losses(self, metrics)
		if getattr(self, "critic", None) is not None and isinstance(metrics, dict):  # (config.critic_net: the per-head charts, critic_heads/)
			for key, value in metrics.items():
				if key.startswith("critic_heads/") and isinstance(value, float) and value == value:
					self.writer.add_scalar(key, value, self.version)
			for key, values in metrics.items():  # (config.critic_days: each daily head's unexplained share on the daily held-out, critic_days/)
				if key.startswith("critic_days_") and isinstance(values, list):
					for day, value in enumerate(values):
						if value == value:
							self.writer.add_scalar(f"critic_days/{key[len('critic_days_'):]}_{day:02d}", float(value), self.version)
			heads = [k for k in metrics if k.startswith("critic_heads/")]
			if heads:
				print("campaign critic heads (unexplained, 1 none): " + "  ".join(f"{k[len('critic_heads/'):]} {float(metrics[k]):.3f}" for k in sorted(heads)), flush=True)
		if getattr(self, "critic", None) is not None and isinstance(metrics, dict):  # (config.critic_net: TensorBoard's critic/ set)
			for name, key in CRITIC_CHARTS:
				if key in metrics and float(metrics[key]) == float(metrics[key]):
					self.writer.add_scalar(f"critic/{name}", float(metrics[key]), self.version)
		if getattr(self, "critic", None) is not None and isinstance(metrics, dict):  # (config.critic_net: the critic's and the link's readings)
			metrics["host_available_gb"] = host_available_gb()
			keys = CRITIC_LINE
			print("campaign critic: " + "  ".join(f"{k} {float(metrics[k]):.4g}" for k in keys if k in metrics), flush=True)
			if "critic_pass_pool" in metrics or "critic_pass_own" in metrics:  # (each minibatch's loss in order, e5's question of 2026-11-18)
				print(f"campaign critic pass (each minibatch's loss): own {metrics.get('critic_pass_own')}  pool {metrics.get('critic_pass_pool')}", flush=True)
		if getattr(self, "nk2_stream", None) is not None:  # (the NK2 stream since the last update: "each game once" as it holds; e5 2026-11-19)
			r = self.nk2_stream.reading()
			self.nk2_last_reading = r  # (config.critic_pace: the stream's rate and games an update)
			if isinstance(metrics, dict):
				metrics.update(r)  # (critic_progress.csv's, after this report)
			hosts, self.nk2_hosts = dict(getattr(self, "nk2_hosts", None) or {}), Counter()
			total = sum(hosts.values())
			if total:
				rate = r["nk2_games_per_minute"] * total / max(1, r["nk2_games_in"] + r["nk2_held_out"] + r["nk2_dropped"])
				print("campaign nk2 stream by machine: " + "  ".join(f"{host} {n} games ({rate * n / total:.1f} a minute)" for host, n in sorted(hosts.items())), flush=True)
			print(f"campaign nk2 stream: {r['nk2_games_in']} games in ({r['nk2_games_per_minute']:.1f} a minute), {r['nk2_dropped']} dropped by the history check, {r['nk2_over_memory']} ended over their memory cap, {r['nk2_held_out']} to the held-out ({'fixed' if r['nk2_heldout_ready'] else str(r['nk2_heldout_games_pending']) + ' of ' + str(self.config.nk2_heldout_games)}); the buffer {r['nk2_buffer_before']} -> {r['nk2_buffer_after']} games (groups over the mean a game); rows taken {r['nk2_rows_taken']} of {r['nk2_rows_wanted']} wanted", flush=True)
			if getattr(self.config, "nk2_narrow", False):  # (the narrow row's fallbacks: 0 expected, a climbing count is a bound wrong)
				rows_in = max(1, int(r.get("nk2_rows_taken", 0) or 0))
				print(f"campaign nk2 stream: {getattr(self, 'nk2_wide_rows', 0)} records stayed wide (a value outside the narrow row's types), {1000.0 * getattr(self, 'nk2_wide_rows', 0) / rows_in:.2f} per 1,000 rows", flush=True)
				self.writer.add_scalar("nk2_stream/wide_rows", float(getattr(self, "nk2_wide_rows", 0)), self.version)
				why = getattr(self, "nk2_wide_tensors", None) or {}
				if why:  # (e5 2026-11-20: the tensors outside their narrow type, the records each kept wide, observed min..max against the allowed range)
					print("campaign nk2 stream: kept wide by: " + "  ".join(f"{name} {n} ({vmin}..{vmax}, allowed {low}..{high})" for name, (n, vmin, vmax, low, high) in sorted(why.items(), key=lambda kv: -kv[1][0])), flush=True)
				self.nk2_wide_rows, self.nk2_wide_tensors = 0, {}
			for reason in getattr(self.nk2_stream, "reasons_read", None) or []:  # (each game the history check refused since the last line, why)
				print(f"campaign nk2 stream: dropped by the history check: {reason}", flush=True)
			for key, value in r.items():
				self.writer.add_scalar(f"nk2_stream/{key[len('nk2_'):]}", float(value), self.version)
		if self.device.type == "cuda":  # (the allocator's live tensors and its reserve, and what the card has left)
			free, total = torch.cuda.mem_get_info(self.device)
			print(f"campaign gpu memory (GB): allocated {torch.cuda.memory_allocated(self.device) / 2**30:.1f}  reserved {torch.cuda.memory_reserved(self.device) / 2**30:.1f}  card free {free / 2**30:.1f} of {total / 2**30:.1f}", flush=True)

	def _note_segments(self, decisions, surprises, players, hidden=None):
		"""config.credit_segments: each segment's surprise (ppo_update's, [n, 3]) into its evidence (labels.credit_evidence:
		by action type, against the player's other decisions, faded); each long segment's k one step of SEGMENT_RATE toward
		train.segment_shrinkage's max(0, 1 - 1/F), at most 1; the next update's credit uses them (one update's lag). The
		row's readings: the k's this update used, each segment's F and its types, and its F with the kinds merged.
		hidden [n] (each decision's game hid Nullkiller2's own choice): the evidence kept by kind ("hidden/TYPE",
		"shown/TYPE"), so that F reads the types' spread within each kind and not the gap between the kinds (e5,
		2026-11-12), also when an update has one kind; none known: unprefixed, as before. The whole evidence fades once an
		update."""
		out = {"segment_k5": self.segment_k[0], "segment_k7": self.segment_k[1]}
		ks = list(self.segment_k)
		hidden = None if hidden is None or len(hidden) != len(decisions) else np.asarray(hidden, dtype=bool)
		strata = [(prefix, rows) for prefix, rows in (("hidden/", hidden), ("shown/", ~hidden)) if rows.any()] if hidden is not None else [("", None)]  # (e5: by kind whenever the kind is known, one kind too; "" only the checkpoint's old pooled evidence, fading out)
		for j, offset in enumerate(c.VALUE_OFFSETS):
			for i, (prefix, rows) in enumerate(strata):
				errors = surprises[:, j] if rows is None else np.where(rows, surprises[:, j], np.nan)
				self.segment_evidence[j] = credit_evidence(decisions, errors, players, self.segment_evidence[j], memory=CREDIT_MEMORY if i == 0 else 1.0, prefix=prefix)
			k, f, types = segment_shrinkage(self.segment_evidence[j], CREDIT_MIN_PLAYERS)
			out[f"segment_f{offset}"], out[f"segment_types{offset}"] = f, types
			out[f"segment_f{offset}_pooled"] = segment_shrinkage(pooled_evidence(self.segment_evidence[j]), CREDIT_MIN_PLAYERS)[1]
			if j > 0 and np.isfinite(k):
				ks[j - 1] = min(1.0, ks[j - 1] + SEGMENT_RATE * (k - ks[j - 1]))
		self.segment_k = (float(ks[0]), float(ks[1]))
		return out

	def _note_type_evidence(self, decisions, credits, players, hidden=None):
		"""config.type_evidence (e5, 2026-11-13; a reading, nothing trains on it): the policy's credit as ppo_update blended
		it and its two parts, each standardized (credits [n, 3]: blended, 7-day, end), into labels.credit_evidence by action
		type against the same game-player's other turn decisions, the games that hid Nullkiller2's own choice (all of them
		when that is unknown), faded once an update as credit_evidence; then one log line, each part's types with their gap,
		SE and t (TYPE_SHOWN first), and TensorBoard campaign_type/<part>_<TYPE>_t."""
		rows = np.ones(len(decisions), dtype=bool) if hidden is None or len(hidden) != len(decisions) else np.asarray(hidden, dtype=bool)
		if not getattr(self, "type_evidence", None):
			self.type_evidence = {part: {} for part in TYPE_PARTS}
		parts = []
		for j, part in enumerate(TYPE_PARTS):
			errors = np.where(rows, credits[:, j], np.nan).astype(np.float64)
			self.type_evidence[part] = credit_evidence(decisions, errors, players, self.type_evidence[part])
			shown = []
			for kind in TYPE_SHOWN:
				n, total, squares = self.type_evidence[part].get(kind, (0.0, 0.0, 0.0))
				if n < CREDIT_MIN_PLAYERS:
					continue
				m = total / n
				se = float(np.sqrt(max(squares / n - m * m, 0.0) / (n - 1)))
				t = m / se if se > 0 else 0.0
				shown.append(f"{kind} {m:+.3f} (t {t:+.1f})")
				if getattr(self, "writer", None) is not None:
					self.writer.add_scalar(f"campaign_type/{part}_{kind}_t", t, self.version)
			parts.append(f"{part}: " + ", ".join(shown))
		print("campaign credit by type (z-units, hidden games, faded; a reading): " + "; ".join(parts), flush=True)

	def _relabel_waiting(self):
		"""The games still waiting whose labels came from tables MAX_LABEL_STALENESS versions back or more: labelled again
		now with the new tables, in the labeler (ready by their update; computed in the trainer's thread they were ~27 s
		of GPU idle an update, 2026-10-31: with ahead=3 and back-to-back updates a game waits ~2 versions)."""
		if not getattr(self, "labeler", None):
			return
		with self.lock:
			waiting = [game for game, _ in self.finished if self.version - getattr(game, "labels_version", self.version) >= MAX_LABEL_STALENESS]
		for game in waiting:
			game.labels_version = self.version
			self.label_futures[id(game)] = self.labeler.submit(label_source(game), self.features_cpu, empire=self.empire)

	def _refresh_features(self):
		"""The CPU features' weights as the model's are now (call with model_lock held)."""
		self.features_cpu.load_state_dict({key: value.detach().cpu() for key, value in self.model.features.state_dict().items()})

	def _note_value_ev(self, metrics):
		"""The heads the step's estimate uses (V5, V7): their explained variance, its parts pooled over ~10 updates
		(labels.pooled_ev). config.credit_belly: the daily heads' fit too (_note_belly_ev), whatever V5 / V7 have."""
		CampaignLearner._note_belly_ev(self, metrics)
		pools, evs = [], []
		for i, k in enumerate(c.VALUE_OFFSETS[1:]):
			pool, ev = pooled_ev(self.value_pool[i] if self.value_pool else None, metrics[f"value_parts_d{k}"])
			pools.append(pool)
			evs.append(ev)
		if any(pool is None for pool in pools):
			return  # (no real shares measured yet)
		self.value_pool, self.value_ev = pools, evs
		today, memory = CampaignLearner.trust_today(self, belly=False), self.config.trust_memory
		self.trust_ema = today if getattr(self, "trust_ema", None) is None else memory * self.trust_ema + (1 - memory) * today

	def _note_belly_ev(self, metrics):
		"""(config.credit_belly) the critic's daily share heads' fit on our rows (ppo_update's value_parts_daily), each
		day's parts pooled over ~10 updates (labels.pooled_ev), the belly's explained variance at the critic's weights at B
		(train.belly_ev) and its slow average (trust_memory), the belly's trust's (e5 for the user, 2026-11-21)."""
		from .belly import belly_weights
		from .train import belly_ev

		parts = metrics.get("value_parts_daily") if isinstance(metrics, dict) else None
		rule = getattr(self, "belly_rule", None)
		if not getattr(self.config, "credit_belly", False) or not parts or rule is None:
			return
		old = getattr(self, "belly_pool", None)
		pools, evs = [], []
		for k, now in enumerate(parts):
			pool, ev = pooled_ev(old[k] if old and k < len(old) else None, now)
			pools.append(pool)
			evs.append(ev if pool is not None else None)
		ev = belly_ev(evs, belly_weights(rule.belly, len(parts) - 1, float(getattr(self.config, "credit_end_share", 0.10)))[0])
		self.belly_pool = pools
		if ev is None:
			return
		self.belly_ev = ev
		today, memory = CampaignLearner.trust_today(self), self.config.trust_memory
		self.belly_trust_ema = today if getattr(self, "belly_trust_ema", None) is None else memory * self.belly_trust_ema + (1 - memory) * today

	def trust_today(self, belly=True):
		"""How far the value heads' fit would have the credit trust them, 0..1: their smoothed explained variance over the
		share prior's (the worse of V5 and V7: ppo_update's value_ev) over trust_full_ev. config.credit_belly (belly):
		the daily heads' at the belly's weights (belly_ev) in place of V5 / V7's."""
		if belly and getattr(self.config, "credit_belly", False):
			ev = getattr(self, "belly_ev", None)
			return 0.0 if ev is None else float(min(1.0, max(0.0, ev / self.config.trust_full_ev)))
		if self.value_ev is None:
			return 0.0
		return float(min(1.0, max(0.0, min(self.value_ev) / self.config.trust_full_ev)))

	def trust(self):
		"""How far the credit trusts the value heads, 0..1 (the schedule credit's share baseline, labels.horizon_advantages):
		trust_today, since 2026-11-06 as a floored slow average (config.trust_floor, trust_memory; docs/optimizer_plan.md
		step 4): max(trust_floor, its average at trust_memory an update). As a feedback variable a re-fit cut it 0.40 ->
		0.25 and the credit went three quarters Monte Carlo, the noise slowing the re-fit's own signal. The credit check
		(credit_check) applies apart, in labels.horizon_advantages: a fit this good on the whole can still price a quick
		gain that costs by day 7, which shows as the step's error by action type."""
		if getattr(self.config, "credit_belly", False):  # (the belly's own: the daily heads it reads, never V5 / V7)
			if getattr(self, "belly_ev", None) is None:
				return 0.0
			average = getattr(self, "belly_trust_ema", None)
			value = average if self.config.trust_memory > 0 and average is not None else CampaignLearner.trust_today(self)
			return float(max(self.config.trust_floor, value))
		if self.value_ev is None:
			return 0.0  # (nothing measured yet: no ground for the floor either, the credit leans on the real outcome)
		average = getattr(self, "trust_ema", None)
		value = average if self.config.trust_memory > 0 and average is not None else CampaignLearner.trust_today(self)
		return float(max(self.config.trust_floor, value))

	def credit_trust(self):
		"""The share trust ppo_update's credit takes: trust(); None under config.credit_belly while the belly's is not
		measured (the policy's first update: ppo_update reads it from its own rows, train.belly_first_trust)."""
		if getattr(self.config, "credit_belly", False) and getattr(self, "belly_ev", None) is None:
			return None
		return CampaignLearner.trust(self)

	def _note_head_ev(self, forecasts):
		"""Each head's explained variance at the day starts (start_forecasts), its parts pooled over ~10 updates
		(labels.pooled_ev). The share heads'
		(V2, V5, V7, V_end: "Vend") over the share prior's, 1 / the players still in: the player count alone explains
		much of a share (1/2 in a 2-player game, 1/4 in a 4-player one), and the heads start there, so their plain
		explained variance trusted them before they had learned anything (the growth heads start at a constant: 0)."""
		shares, real, grown, real_growth, end, real_end, prior = (np.concatenate(part) for part in zip(*forecasts))
		start = prior if self.config.share_target == "share" else np.full_like(prior, 0.5)  # (the change heads' start: no change)
		pairs = [(f"V{k}", shares[:, i] - start, real[:, i] - start) for i, k in enumerate(c.VALUE_OFFSETS)] + [(f"G{k}", grown[:, i], real_growth[:, i]) for i, k in enumerate(c.VALUE_OFFSETS)]
		for name, predicted, actual in pairs + [("Vend", end - prior, real_end - prior)]:
			pool, ev = pooled_ev(self.head_pool.get(name), residual_variances(predicted, actual))
			if pool is not None:
				self.head_pool[name], self.head_ev[name] = pool, ev

	def grade_trust(self):
		"""{head: 0..1} how far each head is trusted to grade the next longer one (labels.ladder_targets), V_end itself
		(labels.end_targets): its smoothed explained variance at the day starts over trust_full_ev; none measured yet, 0
		(the real outcome alone)."""
		return {name: float(min(1.0, max(0.0, ev / self.config.trust_full_ev))) for name, ev in self.head_ev.items()}

	def end_credit(self):
		"""(the end credit's share of the policy's advantage, the week's share in the end credit): end_credit_max x the
		trust in V_end, and 1 - (1 - outcome_share_min) x that trust (labels.end_advantages)."""
		trust = self.grade_trust().get("Vend", 0.0)
		step = min(trust, getattr(self, "end_check", 1.0)) if self.config.end_credit_check else trust  # (its check moves the credit from V_end's steps to its weeks)
		share = 1 - (1 - self.config.outcome_share_min) * step
		if getattr(self.config, "end_week_share", -1.0) >= 0:  # (fixed: config.end_week_share)
			share = min(1.0, float(self.config.end_week_share))
		return self.config.end_credit_max * trust, share

	def _log(self, epoch, games, decisions, sums, metrics, seconds):
		parts = [("start", time.perf_counter())]  # (the log step's parts timed: "campaign log step (seconds)")
		n = len(decisions)
		turn = [d for d in decisions if d.action_type >= 0]
		types = Counter(c.ActionType(d.action_type).name.lower() for d in turn)
		phi, heroes = [], []
		for game, _ in games:
			if game.ledgers:
				last = game.ledgers[max(game.ledgers)]
				phi += [empire_value(p, self.empire)["total"] for p in last["players"]]
			heroes += [len(p["heroes"]) for snapshot in game.ledgers.values() for p in snapshot["players"] if p["status"] == 0]
		done = [summary for game, _ in games for summary in game.done.values()]
		mean = lambda values: float(np.mean(values)) if len(values) else float("nan")  # noqa: E731
		row = {
			"version": self.version,
			"epoch": epoch,
			"games": len(games),
			"decisions": n,
			"dropped_old": sums["dropped_old"],
			"trust": sums["trust"],
			"credit_trust": sums.get("credit_trust", float("nan")),
			"end_credit": sums["end_credit"],
			"end_week_share": sums.get("end_week_share", float("nan")),
			"end_credit_none": metrics.get("end_credit_none", float("nan")),
			"unsound": metrics["unsound"],
			"credited": metrics.get("credited", n),
			"days": mean([max(game.ledgers) - 1 for game, _ in games if game.ledgers]),
			"players": mean([len(game.ledgers[min(game.ledgers)]["players"]) for game, _ in games if game.ledgers]),
			"phi_end": mean(phi),
			"heroes": mean(heroes),  # the one number for heroes (the user): mean heroes per player still in, over days
			"gather_weight": sums.get("gather_weight", float("nan")),
			"army_on_heroes": reading(army_on_heroes, games, self.empire),
			"eliminated": reading(eliminated_share, games),
			"value_target_std": sums.get("value_target_std", float("nan")),
			"night_dropped": metrics.get("night_dropped", float("nan")),
			"valve_r": self._valve_reading(metrics.get("value_fresh", float("nan"))),
			"valve_s": sums.get("valve_s", float("nan")),
			"kl_target": sums.get("kl_target", float("nan")),
			# (config.nk2_choice_games: the games that hid Nullkiller2's own choice, and the rest: how often ours was its
			# choice there, the advantage head's fit, players out of their game)
			**choice_readings(games, metrics),
			**{name: metrics.get(name, float("nan")) for name in ("adv_loss", "adv_ev", "adv_ev_followed", "adv_ev_deviating", "adv_followed", "adv_raw_sd", "adv_kl", "adv_read")},
			**{name: sums.get(name, float("nan")) for name in ("segment_k5", "segment_k7", "segment_f2", "segment_f5", "segment_f7", "segment_types2", "segment_types5", "segment_types7", "segment_f2_pooled", "segment_f5_pooled", "segment_f7_pooled")},
			**{name: metrics.get(name, float("nan")) for name in ("segment_credit_std", "segment_full_std")},
			**{name: metrics.get(name, float("nan")) for name in ("nkp_loss", "nkp_auc", "nkp_positives", *(f"nkp_ev_{form}" for form in ("preference_all", "preference_hero", "soon", "later", "rank")), "nkp_ce", "nkp_ce_uniform", "nkp_top1_best", "nkp_top1_choice")},
			"action_price_mean": metrics.get("schedule_action_price_mean", float("nan")),
			"action_price_share": metrics.get("schedule_action_price_share", float("nan")),
			"end_first": reading(end_first, [d for game, _ in games for d in game.decisions]),
			"label_mean": sums["label_sum"] / max(n, 1),
			"price_mean": sums["price_sum"] / max(n, 1),
			"policy_loss": metrics.get("policy", float("nan")),
			"value_loss": metrics.get("value", float("nan")),
			"value_loss_weighted": metrics.get("value_weighted", float("nan")),  # (config.head_scale's weights: what the update takes)
			"value_loss_fresh": metrics.get("value_fresh", float("nan")),  # train.ppo_update: before the update, above the targets' entropy
			"entropy": metrics.get("entropy", float("nan")),
			"below_floor": metrics.get("below_floor", float("nan")),
			"kl": metrics.get("kl", float("nan")),
			"teacher_kl": metrics.get("teacher_kl", float("nan")),  # (KL(teacher || model) a decision; 0 without a teacher)
			"teacher_weight": metrics.get("loss_weight_teacher", self.teacher_weight),  # (the update's: the loss shares' when on)
			# Nullkiller2's advice (config.nk2_advice): the share of turn and exchange decisions it advised, how often our
			# choice was its, and the cross-entropy toward it
			"advised": sum(d.advice is not None for d in decisions) / max(1, sum(d.kind in (c.DecisionKind.TURN, c.DecisionKind.EXCHANGE) for d in decisions)),
			"teacher_agree": float(np.mean([agrees(d) for d in decisions if d.advice is not None])) if any(d.advice is not None for d in decisions) else float("nan"),
			"teacher_ce": metrics.get("teacher_ce", float("nan")),
			"teacher_outside": metrics.get("teacher_outside", float("nan")),
			"last_kl": metrics["last_kl"],
			"clip_fraction": metrics.get("clip_fraction", float("nan")),
			"grad_norm": metrics.get("grad_norm", float("nan")),
			"steps": metrics["steps"],
			"learning_rate": metrics["learning_rate"],
			**{f"signal_{name}": (metrics.get("signal_fraction") or {}).get(name, float("nan")) for name in ("all", *GRAD_GROUPS)},
			**{name: metrics.get(name, float("nan")) for name in ("signal_body", "signal_heads", "ratio_body", "ratio_heads")},
			"lr_scale": self.lr_scale,
			**{f"value_ev_d{k}": metrics[f"value_ev_d{k}"] for k in c.VALUE_OFFSETS},
			**{f"head_ev_{kind}{k}": self.head_ev.get(f"{kind.upper()}{k}", float("nan")) for kind in "vg" for k in c.VALUE_OFFSETS},
			"head_ev_vend": self.head_ev.get("Vend", float("nan")),
			"no_effect": sum(1 for d in decisions if d.flags & NO_EFFECT) / max(n, 1),
			"ai_errors": sum(s.get("errors", 0) for s in done),
			"failed_actions": sum(s.get("failed_actions", 0) for s in done),
			# (bundle 60's loop guard: actions dropped for the day for bringing back a state of today's, a game, by type; it
			# should fall as the policy learns out of the cycles; and probes of an unknown entrance that found no way)
			"loops_cut": sum(s.get("loops_cut", 0) for s in done) / max(len(games), 1),
			"loops_cut_move": sum((s.get("loops_cut_types") or {}).get(str(int(c.ActionType.MOVE)), 0) for s in done) / max(len(games), 1),
			"loops_cut_multi": sum((s.get("loops_cut_types") or {}).get(str(int(c.ActionType.MULTI)), 0) for s in done) / max(len(games), 1),
			"probes_no_way": sum(s.get("probes_no_way", 0) for s in done) / max(len(games), 1),
			# (e5, 2026-11-11: loops_cut is the sum over a game's players, a mean over the update's games; this one is per
			# player-day, comparable across player counts and game lengths: the cuts over the players' days played)
			"decisions_per_player_day": n / max(sum(len(game.ledgers[min(game.ledgers)]["players"]) * (max(game.ledgers) - 1) for game, _ in games if game.ledgers), 1),
			"loops_per_player_day": sum(s.get("loops_cut", 0) for s in done) / max(sum(len(game.ledgers[min(game.ledgers)]["players"]) * (max(game.ledgers) - 1) for game, _ in games if game.ledgers), 1),
			"game_failures": self.stats["game_failures"],
			"game_maps": sum(1 for _, info in games if not info.map_name.startswith("Maps/alpha_random/")),
			"dropped_games": self.stats["dropped_games"],
			"game_seconds": mean([info.seconds for _, info in games]),
			"record_mb": sum(game.record_bytes for game, _ in games) / 2**20,
			"seconds": seconds,
			"gpu_mb": metrics.get("gpu_mb", float("nan")),  # the update's peak on the GPU (train.gpu_held)
			"label_staleness": sums.get("label_staleness", 0),  # the oldest precomputed labels used, in model versions (labeler.py)
			**{f"share_{t}": types[t] / max(len(turn), 1) for t in TYPES},
			**{f"failure_{k}": v for k, v in failure_modes(decisions, moves_limit=3000).items()},  # dumb decisions (failures.py; the meetings' over ~3k moves)
			"kinds": " ".join(f"{k}:{n}" for k, n in sorted(Counter(c.DecisionKind(d.kind).name for d in decisions).items())),
			"no_effect_types": " ".join(f"{t}:{n}" for t, n in sorted(Counter(c.ActionType(d.action_type).name for d in decisions if d.flags & NO_EFFECT).items())),
			**{name: metrics.get(name, float("nan")) for name in (*CRITIC_COLUMNS, *FORESIGHT_COLUMNS, "grad_shared_main", "grad_shared_foresight", "grad_shared_cosine", "grad_dead_share", *GRADIENT_COLUMNS) if name != "teacher_set_agree"},
			"teacher_set_agree": sums["set_agree"] / sums["set_advised"] if sums.get("set_advised") else float("nan"),  # (ours one of the teacher's entries: its advice's or a set's)
		}
		row.update({name: metrics.get(name, float("nan")) if isinstance(metrics, dict) else float("nan") for name in GAP_METRICS})
		try:  # (a reading: never the update's end)
			row.update(phi_days_row(games, self.empire))
			if getattr(self, "nk2_stream", None) is not None:  # (ours beside NK2's games since the last update: tb_mix_m's nk2/phi_d7, phi_d14 and the ratios)
				with self.lock:
					nk2, self.nk2_phi_new = (getattr(self, "nk2_phi_new", None) or {7: [], 14: []}), {7: [], 14: []}
				mean = lambda v: float(np.mean(v)) if v else float("nan")  # noqa: E731
				print(f"campaign phi days (version {self.version}): ours d7 {row.get('phi_d7', float('nan')):.0f} ({row.get('phi_d7_players', 0)}) d14 {row.get('phi_d14', float('nan')):.0f} ({row.get('phi_d14_players', 0)}); "
					+ f"NK2's d7 {mean(nk2[7]):.0f} ({len(nk2[7])}) d14 {mean(nk2[14]):.0f} ({len(nk2[14])})", flush=True)
		except Exception as error:  # noqa: BLE001
			print(f"campaign: FAILURE: phi at days 7-28 not read ({type(error).__name__}: {str(error)[:200]})", flush=True)
			row.update({name: float("nan") for name in GAP_COLUMNS if name.startswith("phi_d")})
		parts.append(("row", time.perf_counter()))
		with self.progress.open("a", newline="") as f:
			csv.writer(f).writerow([round(row[k], 6) if isinstance(row[k], float) else row[k] for k in COLUMNS])
		parts.append(("csv", time.perf_counter()))
		if row.get("decisions_per_player_day", float("nan")) == row.get("decisions_per_player_day", float("nan")):
			self.writer.add_scalar("campaign/decisions_per_player_day", row["decisions_per_player_day"], self.version)
		if row["value_loss_fresh"] == row["value_loss_fresh"]:  # the eval tab's (battle_model/train.py VALUE_LOSS_TAB)
			self.writer.add_scalar("eval/campaign_value_loss", row["value_loss_fresh"], self.version)
		self._judge_value(row["value_loss_fresh"])
		if metrics.get("value_unexplained", float("nan")) == metrics.get("value_unexplained", float("nan")):  # (train.ppo_update: not a column)
			self.writer.add_scalar("eval/campaign_value_unexplained", metrics["value_unexplained"], self.version)
		# The privileged critic (config.privileged_critic): its fit beside the critic's, how large its corrections have
		# grown, how many rivals' states a decision had, its loss, each head's fresh excess with it
		if metrics.get("value_unexplained_privileged", float("nan")) == metrics.get("value_unexplained_privileged", float("nan")):
			self.writer.add_scalar("eval/campaign_value_unexplained_privileged", metrics["value_unexplained_privileged"], self.version)
		for name in ("privileged_correction_rms", "privileged_rivals", "privileged_present", "value_privileged"):
			if metrics.get(name, float("nan")) == metrics.get(name, float("nan")):
				self.writer.add_scalar(f"campaign/{name}", metrics[name], self.version)
		for name, values in (metrics.get("privileged_head_fresh") or {}).items():
			for k, value in enumerate(values):
				head = "Vend" if name == "end" else f"{'V' if name == 'share' else 'G'}{c.VALUE_OFFSETS[k]}"
				if value == value:
					self.writer.add_scalar(f"campaign_heads/fresh_privileged_{head}", value, self.version)
		for name in ("value_corr", "value_spread", "label_spread", "gpu_anchor_mb", "update_seconds", "prepass_seconds", "wait_seconds", "sync_seconds", "cpu_share", "stopped_pass", "signal_ratio", "attributed_taken_share", "attributed_taken_mean", "attributed_own_std", "attributed_taken_std", "forward_seconds", "losses_seconds", "backward_seconds", "optimizer_seconds",
				"value_learning_rate", "value_readout_rms", *(f"grad_norm_{g}" for g in GRAD_GROUPS), *(f"clip_bound_{g}" for g in GRAD_GROUPS), "kl_first", "kl_growth"):
			if metrics.get(name, float("nan")) == metrics.get(name, float("nan")):
				self.writer.add_scalar(f"campaign/{name}", metrics[name], self.version)
		# config.step_credit's readings: the share forecast's trust for its step, the growth step's spread, each action
		# type's mean own step (train.step_report: what the step says of the type before the week's outcome corrects it)
		for name, value in metrics.items():
			if name.startswith(("step_", "schedule_step_")) and isinstance(value, float) and value == value:
				self.writer.add_scalar(f"campaign_step/{name.replace('schedule_step_', '').replace('step_', '')}", value, self.version)
		# docs/optimizer_plan.md's readings: the trust before its floor and average, the share of each group's gradient that
		# is signal (train.signal_fraction), each value head's fresh excess loss and its weight (config.head_scale)
		self.writer.add_scalar("campaign/trust_today", self.trust_today(), self.version)
		self.writer.add_scalar("campaign/clipped_by_group", float(bool(metrics.get("clipped_by_group"))), self.version)
		for group, fraction in (metrics.get("signal_fraction") or {}).items():
			self.writer.add_scalar("campaign/signal_fraction" if group == "all" else f"campaign_signal/{group}", fraction, self.version)
		for table, prefix in ((metrics.get("head_fresh") or {}, "fresh"), (metrics.get("head_weights") or {}, "weight"), (metrics.get("head_residual") or {}, "residual")):
			for name, values in table.items():
				for k, value in enumerate(values):
					head = "Vend" if name == "end" else f"{'V' if name == 'share' else 'G'}{c.VALUE_OFFSETS[k]}"
					if value == value:
						self.writer.add_scalar(f"campaign_heads/{prefix}_{head}", value, self.version)
		for kind, gap in sums.get("credit_gaps", {}).items():  # (the credit check's t-statistic per action type)
			self.writer.add_scalar(f"campaign_credit/{kind.lower()}", gap, self.version)
		for kind, gap in sums.get("end_credit_gaps", {}).items():
			self.writer.add_scalar(f"campaign_end_credit/{kind.lower()}", gap, self.version)
		noise = metrics.get("noise") or {}
		for name, scale in noise.items():  # (train.loss_noise: each loss term's gradient noise scale, in decisions)
			self.writer.add_scalar(f"campaign_noise/{name.replace(' ', '_')}", min(scale, 1e9), self.version)
		if noise:
			print("campaign noise scale (decisions, the batch where a term's gradient noise equals its signal): " + "  ".join(f"{name} {scale:.0f}" for name, scale in noise.items()), flush=True)
		if "end_check" in sums:  # (how far the end credit's step part is used: 1 all of it, 0 its week part alone)
			self.writer.add_scalar("campaign/end_check", sums["end_check"], self.version)
		parts.append(("readings", time.perf_counter()))
		for skill, (picked, offered) in skill_picks(decisions).items():  # (how often each skill is taken when offered)
			self.writer.add_scalar(f"campaign_skills/{skill}", picked / offered, self.version)
		parts.append(("skills", time.perf_counter()))
		turns = max(1, sum(1 for d in decisions if d.action_type >= 0))
		for what, (count, rise) in cast_report(game for game, _ in games).items():  # (each spell's share of the turn decisions, V7's rise after it)
			self.writer.add_scalar(f"campaign_casts/{what}", count / turns, self.version)
			if rise == rise:
				self.writer.add_scalar(f"campaign_casts/{what}_v7_rise", rise, self.version)
		parts.append(("casts", time.perf_counter()))
		for key in COLUMNS[2:]:
			value = row[key]
			if isinstance(value, (int, float)) and not isinstance(value, bool) and value == value:
				group = "campaign_actions/" + key[6:] if key.startswith("share_") else "campaign_failures/" + key[8:] if key.startswith("failure_") else "campaign/" + key
				self.writer.add_scalar(group, value, self.version)
		parts.append(("columns", time.perf_counter()))
		self.writer.flush()
		parts.append(("flush", time.perf_counter()))
		print("campaign log step (seconds): " + "  ".join(f"{b[0]} {b[1] - a[1]:.1f}" for a, b in zip(parts, parts[1:])), flush=True)
		privileged_note = f", privileged {metrics['value_unexplained_privileged']:.2f}" if "value_unexplained_privileged" in metrics else ""
		print(
			f"campaign {self.version:4d}  games {row['games']}  decisions {n}  days {row['days']:.1f}  Φ at the end {row['phi_end']:.0f}  heroes {row['heroes']:.2f}"
			f"  gpu mode {getattr(self, 'gpu_mode', 95)} busy {busy_share(self):.2f}"
			# (pooled over ~10 updates like the growth and end heads': this update's alone swings with its few games' spread,
			# -0.65 at a correlation of +0.22 and a spread as wide as the outcomes', 2026-10-30, while the pooled rose)
			"  value ev " + "/".join(f"{row[f'head_ev_v{k}']:+.2f}" for k in c.VALUE_OFFSETS)
			+ f" (this update {row[f'value_ev_d{c.VALUE_OFFSETS[-1]}']:+.2f}: corr {metrics.get('value_corr', float('nan')):+.2f}, spread {metrics.get('value_spread', float('nan')):.3f} vs {metrics.get('label_spread', float('nan')):.3f}, unexplained {metrics.get('value_unexplained', float('nan')):.2f}{privileged_note})"
			+ "  growth ev " + "/".join(f"{row[f'head_ev_g{k}']:+.2f}" for k in c.VALUE_OFFSETS) + f"  end ev {row['head_ev_vend']:+.2f} (credit {row['end_credit']:.2f})  trust {row['trust']:.2f} (today {self.trust_today():.2f})"
			+ f"  kl {row['last_kl']:.4f} (target {metrics.get('kl_target', float('nan')):.4f})" + (f"  teacher kl {row['teacher_kl']:.3f} (weight {row['teacher_weight']:.2f})" if self.teacher is not None else "") + (f"  advice {row['advised']:.0%} of turns and exchanges, ours its {row['teacher_agree']:.0%}, teacher ce {row['teacher_ce']:.3f} (weight {row['teacher_weight']:.2f})" if self.config.nk2_advice > 0 else "") + (f"  action price {row['action_price_mean']:.2e} a decision ({row['action_price_share']:.2%} of the 7-day credit's spread), a day begun with END {row['end_first']:.3f}" if self.config.schedule_action_price > 0 else "") + (f"  credit by segments: k5 {row['segment_k5']:.3f} k7 {row['segment_k7']:.3f}, F {row['segment_f2']:.2f}/{row['segment_f5']:.2f}/{row['segment_f7']:.2f} over {row['segment_types2']}/{row['segment_types5']}/{row['segment_types7']} types (0-2/2-5/5-7 days), the credit's sd {row['segment_credit_std']:.4f} against the 7-day credit's {row['segment_full_std']:.4f}" if getattr(self.config, "credit_segments", False) else "") + (f"  its choice hidden in {row['choice_hidden']:.0%} of the games: ours its advice {row['teacher_agree_shown']:.0%} shown, {row['teacher_agree_hidden']:.0%} hidden; the head's ev {row['adv_ev_shown']:+.3f} shown, {row['adv_ev_hidden']:+.3f} hidden, the advantage's sd {row['adv_raw_sd_shown']:.3g} shown, {row['adv_raw_sd_hidden']:.3g} hidden; idle movement {row['idle_movement_shown']:.3f} shown, {row['idle_movement_hidden']:.3f} hidden; a day begun with END {row['end_first_shown']:.3f} shown, {row['end_first_hidden']:.3f} hidden; eliminated {row['eliminated_shown']:.3f} shown, {row['eliminated_hidden']:.3f} hidden" if getattr(self.config, "nk2_choice_games", 1.0) < 1.0 else "") + (f"  advantage head: loss {row['adv_loss']:.4f}, ev {row['adv_ev']:+.3f} (its own choice {row['adv_ev_followed']:+.3f} at {row['adv_followed']:.0%}, leaving it {row['adv_ev_deviating']:+.3f}), the advantage's sd {row['adv_raw_sd']:.3g}" + (f"; read by our policy at {float(self.model.features.adv_gain_weight().detach()):.3f} a unit: |term| {row['adv_read']:.4f}, its KL {row['adv_kl']:.5f} (shown {row['adv_kl_shown']:.5f}, hidden {row['adv_kl_hidden']:.5f})" if getattr(self.config, "adv_gain", 0.0) > 0 else "") if self.config.adv_weight > 0 else "") + (f"  planner prediction: loss {row['nkp_loss']:.4f}, AUC {row['nkp_auc']:.3f} (tasks at {row['nkp_positives']:.3f} of the entries), ev " + "/".join(f"{row[f'nkp_ev_{form}']:+.2f}" for form in ("preference_all", "preference_hero", "soon", "later", "rank")) + f", plan ce {row['nkp_ce']:.3f} against the uniform's {row['nkp_ce_uniform']:.3f}, top-1 {row['nkp_top1_best']:.3f} its best, {row['nkp_top1_choice']:.3f} its own choice" if getattr(self.config, "nk_predict_weight", 0.0) > 0 else "") + f"  signal {metrics.get('signal_ratio', float('nan')):.3f} (fraction {(metrics.get('signal_fraction') or {}).get('all', float('nan')):.3f})  steps {row['steps']}" + (f" (stopped in pass {metrics['stopped_pass']})" if metrics.get("stopped_pass") else "") + f"  {seconds:.1f}s (update {metrics.get('update_seconds', float('nan')):.0f}s: prepass {metrics.get('prepass_seconds', float('nan')):.0f}, decode waits {metrics.get('wait_seconds', float('nan')):.0f}, gpu syncs {metrics.get('sync_seconds', float('nan')):.0f}, cpu {metrics.get('cpu_share', float('nan')):.0%}; launching forward {metrics.get('forward_seconds', float('nan')):.0f}, losses {metrics.get('losses_seconds', float('nan')):.0f}, backward {metrics.get('backward_seconds', float('nan')):.0f}, optimizer {metrics.get('optimizer_seconds', float('nan')):.0f}" + (f", every hero slot in {metrics['full_windows']} steps" if metrics.get("full_windows") else "") + (", window budget refused" if metrics.get("window_budget_ok") is False else "") + (f", windows re-dealt: over budget {metrics['window_over_dealt']} as dealt, {metrics['window_over_balanced']} after" if "window_over_dealt" in metrics else "") + f")  gpu {row['gpu_mb']:.0f} MB (anchor {metrics.get('gpu_anchor_mb', float('nan')):.0f})  labels {row['label_staleness']} old",
			flush=True,
		)
		if "t_assembly" in metrics:  # (e5 2026-11-24 17:03: the update's parts, each timed; train.UPDATE_TIMERS)
			from .train import UPDATE_TIMERS

			named = {k: float(metrics.get(f"t_{k}", 0.0)) for k in UPDATE_TIMERS} | {"tail": float(metrics.get("t_tail", 0.0))}
			total = float(metrics.get("update_seconds", float("nan")))
			print(f"campaign update timers (version {self.version}, {'GPU synced at each part' if metrics.get('t_synced') else 'launch time'}; the server's yield {'ON' if getattr(self, '_yield_on', False) else 'off'} this update): "
				+ ", ".join(f"{k} {v:.1f}" for k, v in named.items()) + f"; named {sum(named.values()):.1f} of the update's {total:.1f} s", flush=True)

	def _judge_value(self, reading):
		"""The value-loss guard (config.value_jump_stop, 0: off; the user, 2026-11-10): an update's fresh value loss into
		the readings; once this process has VALUE_JUMP_WINDOW of its own (a restart's first updates are not judged by the
		readings from before it: after a rollback those are the abandoned updates'), value_jump of them at or above
		the factor holds the updates (step) and says so: one FAILURE line, the file `held` beside progress.csv, the
		TensorBoard series campaign/value_jump every update. An error here is a FAILURE line, never the run's end."""
		try:
			factor = float(getattr(self.config, "value_jump_stop", 0.0) or 0.0)
			if not factor or reading != reading:
				return
			self.value_readings = (self.value_readings + [float(reading)])[-(VALUE_JUMP_MEMORY + VALUE_JUMP_WINDOW) :]
			self.value_own += 1
			ratio, now, level = value_jump(self.value_readings)
			if ratio == ratio:
				self.writer.add_scalar("campaign/value_jump", ratio, self.version)
			if self.held is not None or self.value_own < VALUE_JUMP_WINDOW or not ratio >= factor:
				return
			self.held = f"the fresh value loss of the last {VALUE_JUMP_WINDOW} updates, median {now:.5f}, is {ratio:.1f} times its calm level {level:.5f}; config.value_jump_stop {factor:g}"
			print(f"campaign: FAILURE: VALUE LOSS JUMP at version {self.version}: {self.held}. The campaign's updates are HELD from here: its model stays as it is, its games are dropped, until a restart", flush=True)
			(self.out / "held").write_text(f"version {self.version}: {self.held}\n")
		except Exception as error:
			print(f"campaign: FAILURE: the value-loss guard failed ({type(error).__name__}: {str(error)[:200]}): this update is not judged", flush=True)

	def save(self, path):
		with self.model_lock:
			self._save(path)

	def _critic_batch(self, parts, rows):
		"""ppo_update's critic: the network, its optimizer, every row's rivals (privileged_rivals'), its rows (one decision
		drawn per player-day of this update's games) and the NK2 stream's rows for it alone: config.nk2_rows trained rows
		(0: critic_pool_share of the update's), taken once and never again, leaving nk2_floor_games games in the buffer;
		its held-out, fixed, read every update once it is complete."""
		batch = {"module": self.critic, "optimizer": self.critic_optimizer, "rows": np.asarray(rows, dtype=np.int64)}
		batch["frozen"] = as_policy(self.config)  # (stage B: the critic frozen, its baselines and the link's targets only)
		batch["own_weight"] = float(getattr(self, "critic_own_weight", 1.0)) if getattr(self.config, "critic_own_balance", False) else 1.0
		batch.update({name: np.concatenate([part[name] for part in parts]) for name in ("rivals", "present", "share_logit")})
		batch["pool"] = batch["pool_heldout"] = None
		stream = getattr(self, "nk2_stream", None)
		if stream is None:
			return batch
		from .critic_store import assemble

		share = float(getattr(self.config, "critic_pool_share", 0.5))
		want = int(self.config.nk2_rows) if getattr(self.config, "nk2_rows", 0) else int(round(len(rows) * share / max(1e-6, 1.0 - share)))
		# (a frozen critic, stages "policy" and joint_mix, never trains on the pool: its update reads our own rows alone;
		# e5 2026-11-24 17:55: taken here anyway, every policy update's 12,000 NK2 rows were dropped, and in joint_mix the
		# critic's own take then found the buffer at its floor)
		groups = stream.take(want, keep_floor=True) if not batch["frozen"] else []
		batch["pool"] = assemble(groups) if groups else None
		if stream.heldout is not None and self.nk2_heldout_batch is None:  # (assembled once: the same rows every update)
			self.nk2_heldout_batch = assemble(stream.heldout, rng=np.random.default_rng(0))
		batch["pool_heldout"] = self.nk2_heldout_batch
		batch["pool_heldout_daily"] = CampaignLearner.daily_heldout_batch(self)
		if not CampaignLearner.heldout_due(self):  # (config.critic_heldout_old_every: the OLD held-out read every Nth update; the daily one, the rule's, every update)
			batch["pool_heldout"] = None
		batch.update(CampaignLearner.belly_inputs(self))
		return batch

	# ---- the critic's NK2 stream (supply.Supply routes its games here) ----

	def nk2_arrived(self, item):
		"""An NK2 game from supply.Games' kind "nk2" (slim, its history checked): labelled at this learner's empire, one
		group a game-day (critic_store.game_groups), into the stream. A game that does not label is dropped and said."""
		if getattr(self, "nk2_stream", None) is None:
			return
		from .critic_store import game_groups

		try:
			if getattr(self.config, "stage", "joint") == "scorer":  # (the move scorer: one group a pair, scorer.pair_groups)
				from .scorer import pair_groups

				groups = pair_groups(item["game"], item["key"], self.config, self.empire)
			else:
				groups = game_groups(item["game"], item["key"], self.config, self.empire, getattr(self, "labels", None), np.random.default_rng())
		except Exception as error:  # noqa: BLE001 (one game: never the run's end)
			print(f"campaign: FAILURE: the NK2 game {item.get('key')} did not label ({type(error).__name__}: {str(error)[:200]})", flush=True)
			return
		try:  # (e5 for the user, 2026-11-24 13:28: NK2's own value at days 7 and 14 beside ours: progress/phi_d7's rule, the players still in)
			from .labels import tables

			_, values, last, _ = tables(item["game"], self.empire)
			with self.lock:
				acc = self.nk2_phi_new = getattr(self, "nk2_phi_new", None) or {7: [], 14: []}
				for by_day in values.values():
					for d in acc:
						if d <= last and by_day.get(d, 0.0) > 0:
							acc[d].append(by_day[d])
		except Exception as error:  # noqa: BLE001 (a reading)
			print(f"campaign: FAILURE: NK2's phi at days 7 and 14 ({type(error).__name__}: {str(error)[:160]})", flush=True)
		stream = self.nk2_stream
		fresh = bool(getattr(self.config, "nk2_heldout_fresh", False))
		filling = lambda: stream.daily_heldout is None if fresh else stream.heldout is None  # noqa: E731 (the recorded held-out still filling)
		if filling() and item.get("seed") is not None:  # (the held-out's games while it fills: their map, seed, players, size; e5 2026-11-22)
			meta = self.nk2_heldout_meta = getattr(self, "nk2_heldout_meta", None) or {}
			meta[str(item["key"])] = {k: item.get(k) for k in ("map", "seed", "players", "size")}
		if groups:
			was = filling()
			stream.put(item["key"], groups)
			if was and not filling() and getattr(self, "nk2_heldout_meta", None):
				CampaignLearner._write_heldout_games(self)
		hosts = getattr(self, "nk2_hosts", None)
		if hosts is None:
			hosts = self.nk2_hosts = Counter()
		hosts[str(item.get("host", "?"))] += 1  # (the games by machine since the last report: the stream's line)
		self.nk2_wide_rows = getattr(self, "nk2_wide_rows", 0) + int(item.get("wide_rows", 0) or 0)  # (config.nk2_narrow: the records that stayed wide since the last line)
		why = self.nk2_wide_tensors = getattr(self, "nk2_wide_tensors", None) or {}
		for name, (n, vmin, vmax, low, high) in (item.get("wide_tensors") or {}).items():  # (which tensors kept them wide, a game's: supply.nk2)
			e = why.setdefault(name, [0, vmin, vmax, low, high])
			e[0], e[1], e[2] = e[0] + n, min(e[1], vmin), max(e[2], vmax)
		keep = int(getattr(self.config, "nk2_keep_games", 0))
		folder = self.out / "nk2_kept" if keep else None
		if keep and groups and getattr(self, "nk2_kept_count", None) is None:  # (the files already there: a restart goes on from them)
			self.nk2_kept_count = len(list(folder.glob("groups_*.pkl"))) if folder.exists() else 0
		if keep and groups and self.nk2_kept_count < keep:  # (config.nk2_keep_games: the run's first games' groups as labelled, a ridge's rows)
			try:
				folder.mkdir(parents=True, exist_ok=True)
				# (a game's key restarts with the process: the file stamped with this process's start, never overwritten; b1 2026-11-20)
				stamp = getattr(self, "nk2_kept_stamp", None) or time.strftime("%Y%m%d-%H%M%S")
				self.nk2_kept_stamp = stamp
				self.nk2_kept_count += 1
				with open(folder / f"groups_{stamp}_{item['key']}.pkl", "wb") as f:  # (one pickle a group, critic_store's old block format)
					for group in groups:
						pickle.dump(group, f, protocol=pickle.HIGHEST_PROTOCOL)
			except Exception as error:  # noqa: BLE001 (a reading's rows: never the run's end)
				print(f"campaign: an NK2 game not kept ({type(error).__name__}: {str(error)[:120]})", flush=True)

	def nk2_failed(self, item):
		"""An NK2 game that failed: the history check's refusals counted in the stream's reading; the others said."""
		if getattr(self, "nk2_stream", None) is not None and item.get("check"):
			self.nk2_stream.dropped(item.get("message", ""))
		elif getattr(self, "nk2_stream", None) is not None and item.get("over_memory"):
			self.nk2_stream.over_memory(item.get("message", ""))
			print(f"campaign: an NK2 game over its memory cap: {str(item.get('message', ''))[:300]}", flush=True)
		else:
			print(f"campaign: an NK2 game failed: {str(item.get('message', ''))[:300]}", flush=True)

	def critic_ready(self):
		"""campaign.stage "critic": the held-out fixed and a whole take (config.nk2_rows trained rows) above the floor."""
		stream = getattr(self, "nk2_stream", None)
		return stream is not None and stream.heldout is not None and stream.room_rows() >= CampaignLearner._nk2_take_rows(self)[0]

	def _nk2_take_rows(self):
		"""The NK2 trained rows the next critic update takes, and whether own first cut them: (rows, cut). config.nk2_rows;
		with config.critic_own_first in joint_mix, when the share's wanted own games (_mix_want, sized by nk2_rows) exceed
		the games kept for the critic (joint_stash_groups), the rows of own x (1 - s) / s NK2 games (the buffer's mean
		trained rows a game, as _mix_want's), at most nk2_rows, at least OWN_FIRST_NK2_FLOOR of it (e5 2026-11-25 21:32)."""
		rows = int(self.config.nk2_rows)
		if not (getattr(self.config, "critic_own_first", False) and getattr(self.config, "stage", "joint") == "joint_mix"):
			return rows, False
		own = len(getattr(self, "joint_stash_groups", None) or [])
		stream = getattr(self, "nk2_stream", None)
		if own <= 0 or stream is None or CampaignLearner._mix_want(self) <= own:
			return rows, False
		with stream.lock:
			per_game = float(np.mean(stream.group_counts)) * stream.buffer_rows / len(stream.buffer) if stream.buffer and stream.group_counts else 0.0
		share = float(getattr(self, "own_share_now", getattr(self.config, "critic_own_game_share", 0.10)))
		if per_game <= 0 or not 0.0 < share < 1.0:
			return rows, False
		cut = int(round(own * (1.0 - share) / share * per_game))
		return max(int(math.ceil(rows * OWN_FIRST_NK2_FLOOR)), min(rows, cut)), cut < rows

	def _scorer_setup(self, config, resume):
		"""campaign.stage "scorer" (step 1.2; the user via e5, 2026-11-22 13:19): at the step's start (no "scorer" in the
		checkpoint) the policy's shared layers set to the frozen critic's (policy_from_critic, link_map the identity: as
		stage B's start); the frozen set (heads_only.frozen_names: the critic's body as copied) requires_grad off; the
		critic's every tensor off; the scorer (scorer.Scorer, sized for the model) and its own Adam over the scorer and
		every policy tensor still trainable (a tensor the scorer's loss never reaches keeps grad None: Adam leaves it);
		the targets' scales; the state tap on model.advantage; the critic's and the frozen set's hashes, asserted every
		update (_scorer_step)."""
		from . import heads_only
		from .scorer import Scales, StateTap, critic_hash, scorer_for

		if getattr(self, "critic", None) is None or getattr(self, "nk2_stream", None) is None:
			raise SystemExit("campaign.stage scorer needs campaign.critic_net and campaign.nk2_stream")
		latest = self.out / "checkpoint_latest.pt"
		saved = torch.load(latest, map_location="cpu", weights_only=False) if resume and latest.exists() else {}
		if "scorer" not in saved:
			copied = policy_from_critic(self.model, self.critic)
			print(f"campaign: stage scorer: the policy's shared layers set to the critic's, {copied} tensors; link_map at the identity", flush=True)
		for p_ in self.critic.parameters():
			p_.requires_grad_(False)
		self.critic.eval()
		f, fp, t, tp = heads_only.freeze(self.model)
		self.scorer_frozen_names = heads_only.frozen_names(self.model)
		self.scorer = scorer_for(self.model).to(self.device)
		if "scorer" in saved:
			missing, unexpected = self.scorer.load_state_dict(saved["scorer"], strict=False)  # (restart 2 (b): the entry heads new, 0 to start)
			if missing or unexpected:
				print(f"campaign: stage scorer: the scorer's checkpoint without {sorted(missing)} (new heads, 0 to start), with {sorted(unexpected)} unused", flush=True)
		entry_names = {n for n, _ in self.scorer.named_parameters() if n.startswith(("army_", "build_entry", "recruit_", "hire_entry"))}
		params = [p_ for n, p_ in self.scorer.named_parameters() if n not in entry_names] + [p_ for _, p_ in self.model.named_parameters() if p_.requires_grad]
		self.scorer_optimizer = torch.optim.Adam(params, lr=float(getattr(config, "scorer_lr", 1e-3)))  # (its parameters as before: a saved state loads as it is)
		if saved.get("scorer_optimizer"):
			self.scorer_optimizer.load_state_dict(saved["scorer_optimizer"])
		entry_params = [p_ for n, p_ in self.scorer.named_parameters() if n in entry_names]
		self.scorer_entry_optimizer = torch.optim.Adam(entry_params, lr=float(getattr(config, "scorer_lr", 1e-3))) if entry_params else None  # (the entry heads' own: restart 2 (b))
		if self.scorer_entry_optimizer is not None and saved.get("scorer_entry_optimizer"):
			self.scorer_entry_optimizer.load_state_dict(saved["scorer_entry_optimizer"])
		from .scorer import TARGETS_VERSION

		same_targets = int(saved.get("scorer_targets_version", 0) or 0) == TARGETS_VERSION if "scorer" in saved else True
		self.scorer_scales = Scales(saved.get("scorer_scales") if same_targets else None)  # (targets of another version: the scales measured afresh)
		if not same_targets:
			print(f"campaign: stage scorer: the checkpoint's targets are version {int(saved.get('scorer_targets_version', 0) or 0)}, these {TARGETS_VERSION}: the scales and the training mean measured afresh (the readings not comparable across)", flush=True)
			print(f"campaign: stage scorer: THE SERIES BREAK HERE: the targets' rule {getattr(config, 'scorer_target_rule', 'neutral')}; the held-out, the seen seeds' and the old ruler read on the new targets from this update; the scorer and its averaged copy keep their weights; the arm window recomputed from arm_pairs/ at the first arms' read", flush=True)
		self.scorer_arm_recompute = not same_targets  # (the targets changed: the arm window recomputed from the stored arm pairs, the old rule's numbers once beside it)
		self.scorer_updates = int(saved.get("scorer_updates", 0) or 0)
		self.scorer_tap = StateTap(self.model)
		self.model.features.recruit_offer_on = bool(getattr(config, "recruit_offer", False))
		self.model.features.move_plain_group_on = bool(getattr(config, "move_plain_group", False))  # (off here; arm X sets it in its served state)
		self.model.features.travel_other_group_on = bool(getattr(config, "travel_other_group", False))  # (off here; arm X2 sets it)  # (config.recruit_offer: the learner's own model; off here, arm R sets it in its served state)
		self.scorer_heldout = None
		self.scorer_trained = None
		self.scorer_ema = None  # (the averaged weights, scorer.Ema: made at the first update, once the trained set is known)
		self.scorer_ema_state = saved.get("scorer_ema")
		self.scorer_type_counts = Counter({int(k): int(v) for k, v in (saved.get("scorer_type_counts") or {}).items()})  # (the NK2 pairs trained on, a type: the served argmax's allowed types)
		if not self.scorer_type_counts and self.scorer_updates > 0:  # (a checkpoint from before the count: estimated once from the pairs at hand, the type mix of NK2's pairs a stationary one)
			from .scorer import estimated_type_counts

			self.scorer_type_counts = estimated_type_counts(self.nk2_stream, self.scorer_updates * int(self.config.nk2_rows) // 2)
			print(f"campaign: stage scorer: the types' pair counts estimated (a checkpoint without them): " + ", ".join(f"{c.ActionType(t).name} {n}" for t, n in sorted(self.scorer_type_counts.items())), flush=True)
		self.scorer_arm_queue = []  # (the measurement games' arm pairs waiting for the critic's read: (groups, arms, key))
		self.scorer_arm = {arm: [tuple(r) for r in (saved.get("scorer_arm") or {}).get(arm, [])] for arm in ("S", "R", "N", "D", "M", "E")}  # (E restored too: restart 2's E rows were dropped at restart 3, 2026-11-22 22:26)  # (each arm's (critic mix change, the played type, overnight), the newest ARM_KEEP; kept over restarts)
		self.scorer_arm_games_seen = dict(saved.get("scorer_arm_games_seen") or {"clean": 0, "crashed": 0})
		self.scorer_arm_fallback = int(saved.get("scorer_arm_fallback", 0) or 0)
		self.scorer_phase = saved.get("scorer_phase")  # (phase 2.1's ramp and guard: kept over restarts; the guard's level is this start's own)
		if self.scorer_phase:
			self.scorer_phase = {**self.scorer_phase, "fits": [], "level": None, "guard_on": False, "e_gate": []}  # (the E gate's means: this start's E days only)
		regime = str(getattr(config, "scorer_arm_regime", "") or "")
		if regime != str(saved.get("scorer_arm_regime", "") or ""):  # (another input regime: the window's rows never pooled with this one's)
			print(f"campaign: stage scorer: the arm window's regime {saved.get('scorer_arm_regime', '') or 'none'} -> {regime or 'none'}: the window emptied ({sum(len(v) for v in self.scorer_arm.values())} rows of the old regime set aside; arm_pairs/ kept)", flush=True)
			self.scorer_arm = {a: [] for a in "SRNDME"}
			self.scorer_arm_seen = None
		self.scorer_eval_state = dict(saved.get("scorer_eval_state") or {"prior_ok": False, "last": None})  # (prior_done, before 2026-11-22 18:3x, marked a failed baseline done: prior_ok is set only by one that ran)  # (config.scorer_eval_every: the evals' schedule, kept over restarts)
		self.scorer_critic_hash = critic_hash(self.critic)
		self.scorer_frozen_hash = heads_only.tensors_hash(self.model.state_dict(), self.scorer_frozen_names)
		del saved
		before_batch2 = [n for n in self.scorer_frozen_names if n not in ("features.hall_bonus", "features.save_day_cost", "features.force_loss") and not n.startswith(("build_loss_view.", "recruit_loss_view."))]  # (batch 2's two scalars, frozen too: the set as it was, for the restarts' gate)
		print(f"campaign: stage scorer: frozen {f} tensors ({fp} parameters), hash {self.scorer_frozen_hash}; the set before batch 2: {len(before_batch2)} tensors, hash {heads_only.tensors_hash(self.model.state_dict(), before_batch2)}; trainable {t} tensors ({tp} parameters) besides the scorer's {sum(p_.numel() for p_ in self.scorer.parameters())}; "
			f"the critic's hash {self.scorer_critic_hash}; {'resumed at scorer update ' + str(self.scorer_updates) if self.scorer_updates else 'the step begins'}; scales {'frozen' if self.scorer_scales.frozen is not None else 'measuring'}; lr {float(getattr(config, 'scorer_lr', 1e-3)):g}", flush=True)

	def _scorer_step(self, epoch):
		"""campaign.stage "scorer": one update of the move scorer on config.nk2_rows / 2 pairs taken once from the NK2
		stream (scorer.train_scorer); the held-out pairs made once from the stream's fixed held-out; the critic's and the
		frozen set's hashes asserted (a change stops the run); the trained set measured at the first update (the tensors
		the loss reaches) and printed; checkpoint_latest after each update. Nothing plays: no policy update, no evals."""
		if bool(getattr(self.config, "scorer_eval_only", False)):  # (e5 for the user, 2026-11-23: no training, the arms' evals only)
			CampaignLearner._ramp_phi(self)  # (Φ's config at this version in the served weights: the stockpile floor, 2026-11-23 12:1x)
			return CampaignLearner._eval_only_tick(self)
		if not CampaignLearner.critic_ready(self):
			return False
		from . import heads_only
		from .critic_store import assemble
		from .scorer import NAMES, critic_hash, heldout_set, pair_decisions, train_scorer, trained_set

		started = time.time()
		CampaignLearner._ramp_no_town(self)
		CampaignLearner._ramp_phi(self)
		CampaignLearner._unit_rule(self)
		set_advice_prior(self.critic.body, self.config, self.version)
		mirror_empire(self.critic.body, self.model)
		own = CampaignLearner._own_take(self, int(self.config.nk2_rows) // 2)  # (the S-day arm's steps, config.scorer_own_share: 0 = NK2's alone)
		groups = self.nk2_stream.take(int(self.config.nk2_rows) - 2 * len(own), keep_floor=True)
		if own and groups:
			groups = list(groups) + own  # (the own pairs last: train_scorer weights the pool's last len(own) pairs)
			self.scorer_own_taken = getattr(self, "scorer_own_taken", 0) + len(own)
		elif own:  # (no NK2 take this time: no update; the ring kept as it is)
			own = []
		pool = assemble(groups) if groups else None
		if pool is None:
			return False
		self.scorer_own_last = len(own)
		fresh = self.nk2_stream.daily_heldout if getattr(self.config, "nk2_heldout_fresh", False) else None
		if fresh and not getattr(self, "scorer_heldout_is_fresh", False):  # (the fresh held-out fixed: the headline; the one before it the seen seeds' ruler)
			if self.scorer_heldout is not None:
				self.scorer_heldout3 = self.scorer_heldout
			elif self.nk2_stream.heldout:
				self.scorer_heldout3 = heldout_set(self.critic, self.nk2_stream.heldout, self.scorer_scales, self.config, self.device)
			self.scorer_heldout = heldout_set(self.critic, fresh, self.scorer_scales, self.config, self.device)
			self.scorer_heldout_is_fresh = True
			print(f"campaign scorer: the held-out: {len(self.scorer_heldout['decisions'])} pairs from never-drawn seeds (the headline from here); the seen seeds' {len(self.scorer_heldout3['decisions']) if self.scorer_heldout3 else 0} pairs a ruler beside it", flush=True)
		if self.scorer_heldout is None and self.nk2_stream.heldout:
			self.scorer_heldout = heldout_set(self.critic, self.nk2_stream.heldout, self.scorer_scales, self.config, self.device)
			print(f"campaign scorer: the held-out: {len(self.scorer_heldout['decisions'])} pairs (fixed, never trained on){'; seen seeds: the headline until the fresh one is fixed' if getattr(self.config, 'nk2_heldout_fresh', False) else ''}", flush=True)
		# (e5 2026-11-22: the earlier rulers kept as fixed sets beside the headline: the old recorder's, and the held-out of
		# seeds every start drew again ("seen seeds": its openings shared with trained games), the headline's from new seeds)
		for attr, name, label in (("scorer_heldout2", "nk2_heldout_old.pkl", "the second fixed held-out (the old ruler)"),):
			path = self.out / name
			if getattr(self, attr, None) is None and path.exists():
				try:
					with path.open("rb") as f:
						loaded = pickle.load(f)
					g2 = loaded if isinstance(loaded, list) else loaded.get("groups", loaded.get("heldout", []))
					setattr(self, attr, heldout_set(self.critic, g2, self.scorer_scales, self.config, self.device))
					print(f"campaign scorer: {label}: {len(getattr(self, attr)['decisions'])} pairs", flush=True)
				except Exception as error:  # noqa: BLE001
					setattr(self, attr, False)
					print(f"campaign: FAILURE: {label} not read ({type(error).__name__}: {str(error)[:200]})", flush=True)
		if self.scorer_trained is None:  # (the tensors the scorer's loss reaches, besides its own: once, printed; the frozen set's must get none)
			names = trained_set(self.model, self.scorer, self.scorer_tap, pair_decisions(pool)[:8], self.device)
			bad = sorted(set(names) & set(self.scorer_frozen_names))
			if bad:
				raise SystemExit(f"campaign scorer: the loss reaches the frozen set: {bad[:10]}")
			self.scorer_trained = names
		if self.scorer_ema is None:
			from .scorer import ema_for

			self.scorer_ema = ema_for(self.model, self.scorer, self.scorer_trained, state=self.scorer_ema_state)
			print(f"campaign scorer: the averaged weights over {len(self.scorer_ema.named)} tensors, decay {self.scorer_ema.decay:.5f}{' (restored)' if self.scorer_ema_state else ' (from the live weights)'}", flush=True)
			tops = sorted({n.split(".")[0] for n in names})
			print(f"campaign scorer: the trained set: {len(names)} tensors ({sum(dict(self.model.named_parameters())[n].numel() for n in names)} parameters) in {', '.join(tops)}; none of the frozen set's", flush=True)
		self.model.train(False)
		from .scorer import read_heldout

		from .scorer import Optimizers

		metrics = train_scorer(self.model, self.scorer, self.scorer_tap, Optimizers(self.scorer_optimizer, getattr(self, "scorer_entry_optimizer", None)), pool, self.scorer_heldout, self.scorer_scales, self.critic, self.config, self.device, ema=self.scorer_ema,
			own_kinds=[g.get("own_kind", "D") for g in own] if own else None)
		self.scorer_own_updates_here = int(getattr(self, "scorer_own_updates_here", 0) or 0) + int(bool(metrics.get("scorer_own_rows")))  # (the sampled eval's first one waits for config.scorer_eval_first_own of these)
		self.scorer_own_metrics = {k: metrics.get(k) for k in ("scorer_own_rows", "scorer_own_target_share", "scorer_own_weight", "scorer_own_loss_share", "scorer_d_army", "scorer_merit_by_type", "scorer_merit_overnight")}
		with self.scorer_ema.applied():  # (the averaged weights' readings: the held-out and the old ruler; e5 for the user, 2026-11-22 15:53)
			avg = read_heldout(self.model, self.scorer, self.scorer_tap, self.scorer_heldout, self.scorer_scales, self.device, self.config, boot=int(getattr(self.config, "scorer_boot", 100) or 0))
			avg_old = read_heldout(self.model, self.scorer, self.scorer_tap, self.scorer_heldout2, self.scorer_scales, self.device, self.config) if getattr(self, "scorer_heldout2", None) else {}
			avg_seen = read_heldout(self.model, self.scorer, self.scorer_tap, self.scorer_heldout3, self.scorer_scales, self.device, self.config) if getattr(self, "scorer_heldout3", None) else {}
		if critic_hash(self.critic) != self.scorer_critic_hash:
			raise SystemExit("campaign scorer: THE CRITIC CHANGED (its hash): stopped")
		if heads_only.tensors_hash(self.model.state_dict(), self.scorer_frozen_names) != self.scorer_frozen_hash:
			raise SystemExit("campaign scorer: THE FROZEN SET CHANGED (its hash): stopped")
		self.version += 1
		self.scorer_updates += 1
		self.scorer_type_counts.update(int(d.action_type) for d in pair_decisions(pool))
		CampaignLearner._set_gain(self, own, pool)
		CampaignLearner._serve_scorer(self)
		arm_line = CampaignLearner._read_arms(self)
		CampaignLearner._phase21(self, avg)
		with self.model_lock:
			self._save(self.out / "checkpoint_latest.pt")  # (the scorer: no per-step charts)
			if self.version % CRITIC_KEEP_EVERY == 0:
				self._save(self.out / f"checkpoint_{self.version:05d}.pt")
		CampaignLearner._maybe_scorer_eval(self)
		seconds = time.time() - started
		fresh, held = metrics["scorer_fresh"], metrics["scorer_heldout"]
		g = lambda r, k: r.get(k, float("nan"))  # noqa: E731
		print(f"campaign scorer averaged weights: held-out unexplained {g(avg, 'unexplained'):.4f} (se {g(avg, 'unexplained_se'):.4f}) same-day {g(avg, 'sameday_unexplained'):.4f} next-day {g(avg, 'nextday_unexplained'):.4f}"
			+ (f"; the old ruler {g(avg_old, 'unexplained'):.4f} same-day {g(avg_old, 'sameday_unexplained'):.4f}" if avg_old else "")
			+ (f"; seen seeds {g(avg_seen, 'unexplained'):.4f} same-day {g(avg_seen, 'sameday_unexplained'):.4f}" if avg_seen else "")
			+ f"  | live: held-out {g(held, 'unexplained'):.4f} same-day {g(held, 'sameday_unexplained'):.4f} next-day {g(held, 'nextday_unexplained'):.4f}", flush=True)
		print("campaign scorer averaged mse ratios held-out same-day: " + " ".join(f"{n} {g(avg, 'sameday_' + n):.3f}" for n in NAMES), flush=True)
		for n in ("unexplained", "sameday_unexplained", "nextday_unexplained"):
			if g(avg, n) == g(avg, n):
				self.writer.add_scalar(f"scorer/avg_{n}_heldout", float(avg[n]), self.version)
		held_own = getattr(self, "scorer_own_held", None) or []
		if getattr(self, "scorer_own_heldout", None) is None and len(held_own) >= 1000:  # (the S-day arm's own-step ruler: fixed once it has 1,000 pairs)
			from .scorer import heldout_set

			self.scorer_own_heldout = heldout_set(self.critic, list(held_own), self.scorer_scales, self.config, self.device)
			print(f"campaign scorer: the own-step ruler (every 10th S-day, never trained on): {len(self.scorer_own_heldout['decisions'])} pairs", flush=True)
		for attr, label, tag in (("scorer_heldout2", "the old ruler", "old"), ("scorer_heldout3", "seen seeds", "seen"), ("scorer_own_heldout", "own steps", "own")):
			if getattr(self, attr, None):
				old_r = read_heldout(self.model, self.scorer, self.scorer_tap, getattr(self, attr), self.scorer_scales, self.device, self.config)
				if tag == "own":
					self.scorer_own_last_read = old_r
				print(f"campaign scorer held-out ({label}, {len(getattr(self, attr)['decisions'])} pairs): unexplained {old_r.get('unexplained', float('nan')):.4f} same-day {old_r.get('sameday_unexplained', float('nan')):.4f} next-day {old_r.get('nextday_unexplained', float('nan')):.4f}", flush=True)
				for n in ("unexplained", "sameday_unexplained", "nextday_unexplained"):
					if old_r.get(n, float("nan")) == old_r.get(n, float("nan")):
						self.writer.add_scalar(f"scorer/{n}_heldout_{tag}", float(old_r[n]), self.version)
		fmt = lambda r: " ".join(f"{n} {r.get(n, float('nan')):.3f}" for n in NAMES)  # noqa: E731
		print(f"campaign scorer update {self.version} ({self.scorer_updates}): {metrics['scorer_pairs']} pairs, {metrics['scorer_steps']} steps, loss {metrics['scorer_loss']:.4f}; "
			f"held-out unexplained {held.get('unexplained', float('nan')):.4f} (share {held.get('share', float('nan')):.3f} growth {held.get('growth', float('nan')):.3f} end {held.get('end', float('nan')):.3f}; se {held.get('unexplained_se', float('nan')):.4f}); "
			f"held-out same-day {held.get('sameday_unexplained', float('nan')):.4f} (vs 0 {held.get('sameday_zero', float('nan')):.4f}) next-day {held.get('nextday_unexplained', float('nan')):.4f} (vs 0 {held.get('nextday_zero', float('nan')):.4f}); "
			f"fresh {fresh.get('unexplained', float('nan')):.4f}; held-out mae {held.get('mae', float('nan')):.4f}; by type held-out move {held.get('unexplained_move', float('nan')):.3f} travel {held.get('unexplained_travel', float('nan')):.3f} other {held.get('unexplained_other', float('nan')):.3f}; "
			f"next-day pairs {metrics.get('scorer_next_day_share', float('nan')):.3f}; quiet pairs {metrics.get('scorer_quiet_share', float('nan')):.3f}; sd of the one-step log phi change {metrics.get('scorer_dlogphi_sd', float('nan')):.4g}; scales {'frozen' if metrics['scorer_scales_frozen'] else 'measuring'}; {seconds:.0f} s ("
			+ " ".join(f"{k} {v:.0f}" for k, v in metrics["scorer_seconds"].items()) + ")", flush=True)
		kfmt = lambda r, k: " ".join(f"{n} {r.get(k + '_' + n, float('nan')):.3f}" for n in NAMES)  # noqa: E731
		st = self.nk2_stream
		with st.lock:
			per_game = float(np.mean(st.group_counts)) if st.group_counts else float("nan")
			recent = list(st.group_counts)[-50:]
		print(f"campaign scorer stream: {st._size():.0f} games in the buffer, pairs a game {per_game:.1f} (mean; the last 50 games' {np.mean(recent) if recent else float('nan'):.1f}); this take's {metrics['scorer_pairs']} pairs over {seconds / 60:.1f} min of update", flush=True)
		print(f"campaign scorer mse ratios held-out same-day: {kfmt(held, 'sameday')}", flush=True)
		if arm_line:
			print(arm_line, flush=True)
		print(f"campaign scorer mse ratios held-out next-day: {kfmt(held, 'nextday')}", flush=True)
		print(f"campaign scorer mse ratios fresh: same-day {fresh.get('sameday_unexplained', float('nan')):.4f} next-day {fresh.get('nextday_unexplained', float('nan')):.4f}", flush=True)
		for kind_label, row in (metrics.get("scorer_target_stats") or {}).items():
			print(f"campaign scorer targets ({kind_label}, raw: mean +- se, sd): " + " ".join(f"{n} {m:+.4f}+-{se:.4f} sd {sd:.4f}" for n, (m, se, sd) in row.items()), flush=True)
		w = self.writer
		for tag, r in (("heldout", held), ("fresh", fresh)):
			for n, v in r.items():
				if v == v:
					w.add_scalar(f"scorer/mse_ratio_{n}_{tag}" if n in NAMES else f"scorer/unexplained_{n}_{tag}" if n != "unexplained" else f"scorer/unexplained_{tag}", float(v), self.version)
		for n in ("mae", "unexplained_move", "unexplained_travel", "unexplained_other", "unexplained_se", "sameday_unexplained", "nextday_unexplained", "sameday_zero", "nextday_zero"):
			v = held.get(n, float("nan"))
			if v == v:
				w.add_scalar(f"scorer/{n}_heldout", float(v), self.version)
		for n in ("scorer_next_day_share", "scorer_quiet_share", "scorer_dlogphi_sd"):
			v = metrics.get(n, float("nan"))
			if v == v:
				w.add_scalar("scorer/" + n[len("scorer_"):], float(v), self.version)
		CampaignLearner._scorer_csv(self, metrics, seconds)
		w.add_scalar("scorer/loss", float(metrics["scorer_loss"]), self.version)
		w.add_scalar("scorer/pairs", float(metrics["scorer_pairs"]), self.version)
		w.add_scalar("scorer/update_seconds", float(seconds), self.version)
		w.add_scalar("scorer/pairs_a_minute", float(metrics["scorer_pairs"]) / max(seconds / 60.0, 1e-6), self.version)
		w.flush()
		del pool, groups
		trim_memory()
		return True

	def _serve_scorer(self):
		"""The inference server's "scorer" (phase 2's arm S: scorer.ScorerServed): the policy, the scorer, the raw scales,
		the allowed types (scorer.allowed_types: the NK2 pairs trained on a type); a reading: never the update's end."""
		from .scorer import allowed_types, served_state

		try:
			allowed = allowed_types(self.scorer_type_counts)
			gain = float(getattr(self, "scorer_gain", 0.0) or 0.0) if float(getattr(self.config, "scorer_entropy", 0.0) or 0.0) > 0 else 0.0  # (restart 2: the sampled policy's gain, served as "scorer_sampled")
			ema = getattr(self, "scorer_ema", None)
			from .scorer import PRESETS

			preset = PRESETS[str(self.config.prior_preset)] if str(getattr(self.config, "prior_preset", "") or "") else {}  # (every served name the preset's start policy)
			if ema is not None:  # (served from the averaged weights)
				with ema.applied():
					state = served_state(self.model, self.scorer, self.scorer_scales, allowed, 0.0, end_zero=(str(getattr(self.config, "scorer_target_rule", "") or "") == "merit"), **preset)
			else:
				state = served_state(self.model, self.scorer, self.scorer_scales, allowed, 0.0, end_zero=(str(getattr(self.config, "scorer_target_rule", "") or "") == "merit"), **preset)
			self.server.set_model("scorer", self.version, state)
			if float(getattr(self.config, "scorer_entropy", 0.0) or 0.0) > 0:  # (restart 2: the argmax "scorer" for the S arm and D days, the sampled policy "scorer_sampled" for E days; served from the start, a vanishing gain (the prior) until the first bisection: an E day asking an unserved name aborted, 9 games at 22:01, 2026-11-22)
				state["gain"] = torch.as_tensor(float(gain) if gain > 0 else 1e-6, dtype=torch.float32)
				switches = {s_.strip() for s_ in str(getattr(self.config, "scorer_e_switches", "") or "").split(",") if s_.strip()}
				if not preset:  # (with a preset the E days' player is the preset's, as the argmax name's)
					for name in ("recruit_offer", "move_plain_group", "travel_other_group"):  # (the E days' player with the start-policy fixes the evals proved: config.scorer_e_switches)
						state[name] = torch.as_tensor(name in switches, dtype=torch.bool)
				if (str(getattr(self.config, "scorer_tilt", "types") or "types") == "move_entries"):  # (restart 6: the prior's type, MOVE's entries at the fixed entry gain)
					state["gain"] = torch.as_tensor(float(getattr(self.config, "scorer_entry_gain", 500.0)), dtype=torch.float32)
					state["tilt"] = torch.as_tensor(1, dtype=torch.long)
				self.server.set_model("scorer_sampled", self.version, state)
			self.scorer_allowed = [c.ActionType(t).name for t in np.flatnonzero(allowed)]
		except Exception as error:  # noqa: BLE001
			print(f"campaign: FAILURE: the scorer not served ({type(error).__name__}: {str(error)[:200]})", flush=True)

	ARM_KEEP = 2000  # (each arm's newest pairs in the rolling reading)
	ARM_KEEP_DAY = 20000  # (the day kinds D, M: a whole day's steps a draw)

	# ---- the move scorer's evals (e5 for the user, 2026-11-22 18:07: "the real test") ----

	def _maybe_scorer_eval(self):
		"""(config.scorer_eval_every > 0, stage scorer) the scorer as a player against Nullkiller2 on the run's eval path
		(evaluate.evaluate: the own-arm setups, eval_own_replicates): first the prior-only start policy (the path's
		baseline), then the served scorer at once and every scorer_eval_every scorer updates; one at a time, in a thread
		of its own (training never waits)."""
		every = int(getattr(self.config, "scorer_eval_every", 0) or 0)
		if every <= 0 or self.evaluating():
			return
		st = self.scorer_eval_state = getattr(self, "scorer_eval_state", None) or {"prior_ok": False, "last": None}
		pool = str(getattr(self.config, "scorer_eval_pool_arm", "") or "")
		if pool:  # (e5 for the user, 2026-11-23 11:5x: one arm every scorer_eval_every updates, replicates 0..n-1, pooled against the stored base)
			if st.get("pool_last") is not None and self.scorer_updates - int(st["pool_last"]) < every:
				return
			st["pool_last"] = self.scorer_updates
			self.eval_only_rep = (0, int(getattr(self.config, "eval_own_replicates", 1) or 1))

			def run_pool():
				try:
					CampaignLearner._scorer_eval(self, pool)
				except BaseException as error:  # noqa: BLE001 (a reading)
					print(f"campaign: FAILURE: the pooled arm {pool}'s eval ({type(error).__name__}: {str(error)[:300]})", flush=True)

			print(f"campaign scorer eval: starting the arm {pool} at scorer update {self.scorer_updates} (replicates 0..{self.eval_only_rep[1] - 1}; pooled against {getattr(self.config, 'scorer_eval_pool_base', '')})", flush=True)
			self.evaluation = threading.Thread(target=run_pool, daemon=True, name="campaign-scorer-eval")
			self.evaluation.start()
			return
		if bool(getattr(self.config, "scorer_eval_sampled", False)):  # (e5 for the user, 2026-11-22 23:5x: the sampled policy is the player; its own schedule)
			if int(getattr(self, "scorer_own_updates_here", 0) or 0) < int(getattr(self.config, "scorer_eval_first_own", 0) or 0):
				return
			if st.get("sampled_last") is not None and self.scorer_updates - int(st["sampled_last"]) < every:
				return
			which = "sampled"
			if bool(getattr(self.config, "scorer_eval_tilt_arms", False)):  # (restart 6: arms W and P alternating, both on one replicate before the next)
				which = "W" if int(st.get("tilt_n", 0) or 0) % 2 == 0 else "P"
			if bool(getattr(self.config, "scorer_eval_rp", False)):  # (restart 7: R r0, then P r1, R r1, P r2, ...)
				which = "R" if int(st.get("rp_n", 0) or 0) % 2 == 0 else "P"
			if bool(getattr(self.config, "scorer_eval_x2", False)):  # (restart 9: X r1 if not played, X2 r0, X2 r1, then P, X, X2 a replicate)
				n = int(st.get("x2_n", 0) or 0)
				while CampaignLearner._played(self, *X2_ORDER[n]):
					n += 1
				st["x2_n"] = n
				which = X2_ORDER[n][0]
			elif bool(getattr(self.config, "scorer_eval_xpr", False)):  # (restart 8: X r0, P r1, X r1, R r1, then P, X, R a replicate)
				n = int(st.get("xpr_n", 0) or 0)
				while CampaignLearner._played(self, *XPR_ORDER[n]):  # (an arm's replicate already played, before this order began: skipped)
					n += 1
				st["xpr_n"] = n
				which = XPR_ORDER[n][0]
		elif not st.get("scorer_ok"):  # (e5 2026-11-22 19:3x: the served scorer's eval FIRST, the user waits for it; the baseline frames it after)
			which = "scorer"
		elif not st.get("prior_ok") and int(st.get("prior_tries", 0) or 0) < 2:  # (the baseline until it has run, two tries at most)
			which = "prior"
		elif st.get("last") is None or self.scorer_updates - int(st["last"]) >= every:
			which = "scorer"
		else:
			return

		def run():
			from battle_model import supply as supply_module

			held = getattr(supply_module.SHARED, "hold_campaign", None) if bool(getattr(self.config, "scorer_eval_hold_arms", True)) and which in ("scorer", "sampled", "W", "P", "R", "X", "X2") else None  # (the served scorer's eval only: the measurement slots back once its games are done)
			if held is not None:  # (the measurement games held for the eval's length: the PC short of cores; e5 2026-11-22; scorer_eval_hold_slots of them, else every one)
				held.value = int(getattr(self.config, "scorer_eval_hold_slots", 0) or 0) or 1_000_000
			ok, failed = False, False
			try:
				ok = CampaignLearner._scorer_eval(self, which) is not None  # (None: cut by the run's stop, not a try)
			except BaseException as error:  # noqa: BLE001 (a reading: never the run's end)
				failed = True
				print(f"campaign: FAILURE: the scorer's eval ({which}) ({type(error).__name__}: {str(error)[:300]})", flush=True)
			finally:
				if held is not None:
					held.value = 0
				if which == "prior":
					st["prior_tries"] = int(st.get("prior_tries", 0) or 0) + int(failed)  # (two failures at most; a stop's cut costs none)
					st["prior_ok"] = st.get("prior_ok") or ok
				elif which in ("sampled", "W", "P", "R", "X", "X2"):
					st["sampled_last"] = int(self.scorer_updates)  # (a failed one waits for the schedule's next too)
					if ok and bool(getattr(self.config, "scorer_eval_x2", False)):  # (the next of P/X/X2; a failed or cut one plays again)
						st["x2_n"] = int(st.get("x2_n", 0) or 0) + 1
					elif ok and bool(getattr(self.config, "scorer_eval_xpr", False)):  # (the next of X/P/R; a failed or cut one plays again)
						st["xpr_n"] = int(st.get("xpr_n", 0) or 0) + 1
					elif ok and bool(getattr(self.config, "scorer_eval_rp", False)):  # (the next arm of R/P; a failed or cut one plays again)
						st["rp_n"] = int(st.get("rp_n", 0) or 0) + 1
					elif which in ("W", "P") and ok:  # (the next arm; a failed or cut one plays again at the schedule's next)
						st["tilt_n"] = int(st.get("tilt_n", 0) or 0) + 1
				else:
					st["scorer_ok"] = st.get("scorer_ok") or ok or failed  # (a failed one is not retried at once: the schedule's next)
					st["last"] = int(self.scorer_updates)

		print(f"campaign scorer eval: starting the {'arm X2 (arm X, other TRAVEL areas grouped)' if which == 'X2' else 'arm X (the prior, RECRUIT offered its worth, plain tiles grouped)' if which == 'X' else 'arm R (the prior alone, RECRUIT offered its worth)' if which == 'R' else 'arm W (the prior type, MOVE entries at gain ' + format(float(getattr(self.config, 'scorer_entry_gain', 500.0)), '.4g') + ')' if which == 'W' else 'arm P (the prior alone, a vanishing gain)' if which == 'P' else 'prior-only start policy (the path baseline)' if which == 'prior' else 'sampled scorer (gain ' + format(max(float(getattr(self, 'scorer_gain', 0.0) or 0.0), 1e-6), '.4g') + ')' if which == 'sampled' else 'served scorer'} at scorer update {self.scorer_updates}", flush=True)
		self.evaluation = threading.Thread(target=run, daemon=True, name="campaign-scorer-eval")
		self.evaluation.start()

	def _eval_columns(self, records, game, color):
		"""(restart 8) a game's per-game columns: eval_columns.record_columns (our seat's records) and ledger_columns (every
		seat's ledgers); {} on any failure (a reading)."""
		from . import eval_columns

		out = {}
		try:
			worth_t, price = eval_columns.tables(self.model.features)
			out.update(eval_columns.record_columns(records, worth_t, price))
		except Exception as error:  # noqa: BLE001
			print(f"campaign: FAILURE: an eval game's record columns ({type(error).__name__}: {str(error)[:160]})", flush=True)
		try:
			out.update(eval_columns.ledger_columns(game, color, getattr(self, "empire", None), int(getattr(self.config, "eval_days", 56) or 56)))
		except Exception as error:  # noqa: BLE001
			print(f"campaign: FAILURE: an eval game's ledger columns ({type(error).__name__}: {str(error)[:160]})", flush=True)
		return out

	def _eval_only_tick(self):
		"""(config.scorer_eval_only) the next arm of scorer_eval_arms not yet in its folder (replicate 0 played) starts one
		evaluation (eval_own_replicates replicates, from 0) when none plays; the averaged weights from the checkpoint's own
		state (no update makes them here); never an update, never a save. Returns False (no update ran)."""
		import contextlib
		from types import SimpleNamespace

		from .scorer import Ema

		if getattr(self, "scorer_ema", None) is None:
			state = getattr(self, "scorer_ema_state", None) or {}
			params = dict(self.model.named_parameters())
			sp = dict(self.scorer.named_parameters())
			named = {k: (sp if k.startswith("scorer.") else params).get(k.split(".", 1)[1]) for k in state}
			named = {k: v for k, v in named.items() if v is not None}
			self.scorer_ema = Ema(named, state=state) if named else None
			if self.scorer_ema is None:
				self.scorer_ema = SimpleNamespace(applied=contextlib.nullcontext)
			print(f"campaign scorer eval-only: the averaged weights from the checkpoint ({len(named)} tensors); arms {getattr(self.config, 'scorer_eval_arms', '')}", flush=True)
		if self.evaluating():
			time.sleep(5)
			return False
		specs = [a.strip() for a in str(getattr(self.config, "scorer_eval_arms", "") or "").split(",") if a.strip()]

		def parse(spec):  # ("ARM", "ARM@start" or "ARM@startxcount": the replicates start.. (count: eval_own_replicates unless given))
			arm, _, rest = spec.partition("@")
			start, _, count = rest.partition("x")
			return arm, int(start or 0), int(count) if count else int(getattr(self.config, "eval_own_replicates", 1) or 1)

		arms = [parse(a) for a in specs]
		todo = [a for a in arms if not CampaignLearner._played(self, a[0], a[1])]
		if not todo:
			if not getattr(self, "scorer_eval_only_done", False):
				print(f"campaign scorer eval-only: every arm played ({', '.join(specs)})", flush=True)
				self.scorer_eval_only_done = True
			time.sleep(30)
			return False
		which, start, count = todo[0]
		self.eval_only_rep = (start, count)
		st = self.scorer_eval_state = getattr(self, "scorer_eval_state", None) or {}

		def run():
			try:
				CampaignLearner._scorer_eval(self, which)
			except BaseException as error:  # noqa: BLE001 (a reading)
				print(f"campaign: FAILURE: the eval-only arm {which} ({type(error).__name__}: {str(error)[:300]})", flush=True)

		print(f"campaign scorer eval: starting the arm {which} ({', '.join(k for k, v in ARM_SWITCHES.get(which, {}).items() if v) or 'the prior alone'}), eval-only, replicates {start}..{start + count - 1}", flush=True)
		self.evaluation = threading.Thread(target=run, daemon=True, name="campaign-scorer-eval")
		self.evaluation.start()
		return False

	def _played(self, arm, replicate):
		"""Whether eval_tilt_<arm>/eval_games.jsonl holds a game of this replicate."""
		import json

		path = self.out / f"eval_tilt_{arm}" / "eval_games.jsonl"
		if not path.exists():
			return False
		for line in path.read_text().splitlines():
			try:
				if int(json.loads(line).get("replicate", -1)) == int(replicate):
					return True
			except ValueError:
				continue
		return False

	def _ledger_line(self, which, games):
		"""(restart 8) this eval's ledgers: our army's worth and towns against the mean rival seat's at days 8, 15, 22, 29
		(means over its games with the day), and each major battle's strength ratio (ours over theirs)."""
		try:
			parts = []
			for day in (8, 15, 22, 29):
				have = [g for g in games if f"army_ours_d{day}" in g]
				if have:
					mean = lambda k: float(np.mean([g[k] for g in have]))  # noqa: E731
					parts.append(f"day {day} ({len(have)} games): army ours {mean(f'army_ours_d{day}'):.0f} rivals {mean(f'army_rivals_d{day}'):.0f}, towns ours {mean(f'towns_ours_d{day}'):.2f} rivals {mean(f'towns_rivals_d{day}'):.2f}")
			ratios = [f"{float(g['major_ours']) / max(float(g['major_theirs']), 1.0):.2f}@d{g.get('major_day')}{'W' if g.get('major_won') else 'L'}" for g in games if g.get("major_ours") not in (None, "") and g.get("major_theirs") not in (None, "")]
			print(f"campaign scorer eval ledgers (arm {which}): " + "; ".join(parts) + f" | major battles, ours over theirs: {' '.join(ratios) or 'none'}", flush=True)
		except Exception as error:  # noqa: BLE001
			print(f"campaign: FAILURE: the eval's ledger line ({type(error).__name__}: {str(error)[:160]})", flush=True)

	@staticmethod
	def _recruit_columns(records):
		"""(restart 7's readings, a game's seat) from its TURN records: player-days with RECRUIT legal at some decision
		(recruit_mask) and those with a RECRUIT among them; the mean gold at each day's last END; BUILDs."""
		from .records import decode_fields

		try:
			turn = list(records)
			if not turn:
				return {}
			f = decode_fields(turn, ("recruit_mask", "g_resources"))
			legal = np.asarray(f["recruit_mask"]).reshape(len(turn), -1).any(1)
			gold = np.asarray(f["g_resources"])[:, 6]
			days, ends = {}, {}
			for i, d in enumerate(turn):
				day = days.setdefault(d.day, [False, False])
				day[0] |= bool(legal[i])
				day[1] |= d.action_type == int(c.ActionType.RECRUIT)
				if d.action_type == int(c.ActionType.END):
					ends[d.day] = float(gold[i])
			return {"recruit_legal_days": sum(1 for v in days.values() if v[0]), "recruit_days": sum(1 for v in days.values() if v[0] and v[1]), "end_gold": float(np.mean(list(ends.values()))) if ends else float("nan"),
				"builds": sum(1 for d in turn if d.action_type == int(c.ActionType.BUILD))}
		except Exception as error:  # noqa: BLE001 (a reading)
			print(f"campaign: FAILURE: an eval game's recruit columns ({type(error).__name__}: {str(error)[:120]})", flush=True)
			return {}

	def _tilt_pairs(self, a="W", b="P", pooled=False):
		"""(restarts 6, 7; e5 for the user 2026-11-23) the paired arms so far: every (setup, replicate) both arm a and arm b
		played, a - b in each reading, the mean over pairs with the SE by setup (a setup's pairs averaged first); and each
		arm's pooled mean over all its games, the SE by game. A folder's backfill.jsonl adds columns its older games lack."""
		import json

		def games(arm):
			folder = self.out / f"eval_tilt_{arm}"
			out = {}
			try:  # (restart 8: the records' columns of games played before them, computed once from their stored records into backfill.jsonl)
				from . import eval_columns

				if (folder / "eval_games.jsonl").exists() and getattr(self, "model", None) is not None:
					eval_columns.columns_from_records(folder, *eval_columns.tables(self.model.features), getattr(self, "empire", None), int(getattr(self.config, "eval_days", 56) or 56))
			except Exception as error:  # noqa: BLE001
				print(f"campaign: FAILURE: the backfill of {folder.name} ({type(error).__name__}: {str(error)[:160]})", flush=True)
			for name in ("eval_games.jsonl", "backfill.jsonl"):
				path = folder / name
				if not path.exists():
					continue
				for line in path.read_text().splitlines():
					try:
						g = json.loads(line)
					except ValueError:
						continue
					key = (int(g.get("setup", -1)), int(g.get("replicate", 0)))
					if name == "backfill.jsonl":
						if key in out:
							own = out[key]
							out[key] = {**own, **g} if int(g.get("cols_v", 0) or 0) > int(own.get("cols_v", 0) or 0) else {**g, **own}  # (the newer columns' version first, else the game's own)
					else:
						out[key] = g
						if pooled and arm == a:  # (the pooled arm: every eval's games kept, each paired with b's game of its setup and replicate)
							out[key + (int(g.get("version", 0) or 0),)] = out.pop(key)
			return out

		def num(v):
			try:
				v = float(v)
			except (TypeError, ValueError):
				return float("nan")
			return v

		A, B = games(a), games(b)
		if pooled:  # (A's keys carry their eval's version: B looked up by setup and replicate)
			B = {k: B[k[:2]] for k in A if k[:2] in B}
		metric = {"score": lambda g: num(g.get("score")), "days": lambda g: num(g.get("last_day", 0)), "eliminated": lambda g: num(bool(g.get("eliminated"))),
			"recruits": lambda g: num((g.get("types") or {}).get("RECRUIT", 0)), "recruit_day_share": lambda g: num(g.get("recruit_days")) / num(g.get("recruit_legal_days")) if num(g.get("recruit_legal_days")) > 0 else float("nan"),
			"end_gold": lambda g: num(g.get("end_gold")), "builds": lambda g: num((g.get("types") or {}).get("BUILD", 0)), "a_day": lambda g: num(g.get("turn", 0)) / max(num(g.get("days_played", 0)) or 0, 1.0)}
		from .eval_columns import CLASSES

		from .eval_columns import KNOWN_DAYS, TRAVEL_CLASSES

		for name in ("score_train", "garrison_d15", "garrison_d22", "garrison_d29", "h2t_whole", "h2t_part", "t2h_whole", "recruit_garrison", "recruit_hero", "towns_d15", "towns_d29", "income_d15", "income_d29", "heroes_lost", "main_share_d15", "main_share_d29", "moves_a_day", "move_returns", "meetings_a_day", "meetings_moved_a_day", "meetings_idle_a_day", "neutral_taken_ours", "neutral_taken_rivals") + tuple(f"dest_{k}" for k in CLASSES) + tuple(f"{v}_d{d}" for v in ("revealed", "towns_known") for d in KNOWN_DAYS) + tuple(f"tdest_{k}" for k in TRAVEL_CLASSES):
			metric[name] = (lambda key: lambda g: num(g.get(key)))(name)
		keys = sorted(set(A) & set(B))
		parts = []
		for name, f in metric.items():
			by_setup = {}
			for k in keys:
				d = f(A[k]) - f(B[k])
				if d == d:
					by_setup.setdefault(k[0], []).append(d)
			d = np.array([np.mean(v) for v in by_setup.values()], dtype=float)
			se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")

			def pooled(arm):
				xs = [v for v in (f(g) for g in arm.values()) if v == v]
				return f"{np.mean(xs):.3f} +- {np.std(xs, ddof=1) / np.sqrt(len(xs)) if len(xs) > 1 else float('nan'):.3f} ({len(xs)})" if xs else "none"

			parts.append(f"{name} {float(d.mean()) if len(d) else float('nan'):+.4f} +- {se:.4f} [{len(d)} setups] ({a} {pooled(A)}, {b} {pooled(B)})")
		print(f"campaign scorer eval pairs {a} - {b} ({len(keys)} pairs over {len(set(k[0] for k in keys))} setups, replicates {sorted(set(k[1] for k in keys))}; SE by setup; pooled means SE by game): " + "; ".join(parts), flush=True)

	def _prior_policy(self):
		"""The prior-only start policy: runtime/saved/joint10_s2_avg.pt's (zero heads) with the critic's body copied in, as
		the stage's start (and joint10's 0.165 eval) had it; its frozen set's hash printed against the stage's."""
		from . import heads_only
		from .model import build_model

		path = Path(getattr(self.config, "scorer_eval_prior", "") or "runtime/saved/joint10_s2_avg.pt")
		s = torch.load(path, map_location="cpu", weights_only=False)
		m = build_model(s["model_kwargs"])
		mark_resets_done(m)
		m.load_state_dict(s["model"], strict=False)
		# (the critic's body as a CPU copy: the learner's critic is on the card, and policy_from_critic's check compares
		# the two with torch.equal, which needs one device; 2026-11-22 18:2x the first try failed so)
		body = {k: v.detach().cpu() for k, v in self.critic.body.state_dict().items()}
		from types import SimpleNamespace

		policy_from_critic(m, SimpleNamespace(body=SimpleNamespace(state_dict=lambda: body)))
		set_advice_prior(m, self.config, int(s["version"]))
		m.eval()  # (no mirror_empire: it writes the policy's empire buffers INTO the critic, the live frozen one here)
		h = heads_only.tensors_hash(m.state_dict(), self.scorer_frozen_names)
		print(f"campaign scorer eval: the prior-only policy from {path.name}: its frozen set's hash {h} (the stage's {self.scorer_frozen_hash})", flush=True)
		return m.cpu()

	def _scorer_eval(self, which):
		"""One eval (which: "prior" or "scorer"): the weights pinned under their own name ("eval_prior", "scorer_eval":
		scorer.ScorerServed from the averaged weights, as "scorer" is served), the battles' pinned; evaluate.evaluate with
		a per-game reading of the seat's TURN decisions (the scorer's: those of a type it may not choose are the
		policy's own, its fallbacks; the type mix; the day's END within its first ten decisions); its row to
		eval_scorer/ and eval_prior/ (each its own eval.csv and eval_games.jsonl; never the run's), its lines and TB scorer/eval_*."""
		from . import evaluate
		from .scorer import allowed_types, served_state

		with self.model_lock:
			version = self.version
			allowed = allowed_types(self.scorer_type_counts)
			folder = self.out / ("eval_prior" if which == "prior" else "eval_sampled" if which == "sampled" else f"eval_tilt_{which}" if which in ("W",) + tuple(ARM_SWITCHES) else "eval_scorer")
			replicate = int((getattr(self, "scorer_eval_state", None) or {}).get("tilt_n", 0) or 0) // 2 if which in ("W", "P") else 0  # (both arms on replicate k before k + 1)
			if bool(getattr(self.config, "scorer_eval_x2", False)) and which in ("X", "P", "X2"):  # (restart 9's order)
				replicate = X2_ORDER[int((getattr(self, "scorer_eval_state", None) or {}).get("x2_n", 0) or 0)][1]
			elif bool(getattr(self.config, "scorer_eval_xpr", False)) and which in ("X", "P", "R"):  # (restart 8's order)
				replicate = XPR_ORDER[int((getattr(self, "scorer_eval_state", None) or {}).get("xpr_n", 0) or 0)][1]
			elif bool(getattr(self.config, "scorer_eval_rp", False)) and which in ("R", "P"):  # (R r0, P r1, R r1, P r2, ...)
				n = int((getattr(self, "scorer_eval_state", None) or {}).get("rp_n", 0) or 0)
				replicate = n // 2 if which == "R" else (n + 1) // 2  # (its own eval.csv and eval_games.jsonl: paired only with its own kind's)
			if getattr(self, "eval_only_rep", None):  # (the eval-only line's arm@start; the pooled arm's evals)
				replicate = int(self.eval_only_rep[0])
			records = folder / f"records_v{version}"  # (e5 2026-11-22 19:4x: each game's TURN records and the weights it played, for a read of the seat's choices)
			records.mkdir(parents=True, exist_ok=True)
			if which == "prior":
				name = "eval_prior"
				prior = CampaignLearner._prior_policy(self)
				self.server.set_model(name, version, prior)
				torch.save({k: v.detach().cpu() for k, v in prior.state_dict().items()}, records / "policy_state.pt")
			else:
				name = "scorer_eval"
				gain = max(float(getattr(self, "scorer_gain", 0.0) or 0.0), 1e-6) if which == "sampled" else 0.0  # (the sampled policy at the update's capped gain, as "scorer_sampled" is served)
				tilt = str(getattr(self.config, "scorer_tilt", "types") or "types") if which == "sampled" else "types"
				if which in ("W",) + tuple(ARM_SWITCHES):  # (restart 6: one served path for both arms: the prior's type; MOVE's entries at the entry gain (W) or a vanishing one (P, R, X))
					gain, tilt = (float(getattr(self.config, "scorer_entry_gain", 500.0)) if which in ("W", "W5") else 1e-6), "move_entries"
				with self.scorer_ema.applied():
					state = served_state(self.model, self.scorer, self.scorer_scales, allowed, gain, end_zero=(str(getattr(self.config, "scorer_target_rule", "") or "") == "merit"), tilt=tilt, **ARM_SWITCHES.get(which, {}))
				self.server.set_model(name, version, state)
				torch.save(state, records / "served_state.pt")
			self.battle.pin_eval()
		turn, end_t = int(c.DecisionKind.TURN), int(c.ActionType.END)

		def per_game(game, color):
			ds = [d for d in game.decisions if d.kind == turn and d.action_type >= 0]
			days = len({d.day for d in ds})
			name_of = lambda d: c.ActionType(d.action_type).name  # noqa: E731
			# (e5 2026-11-22 19:3x: the loop's measures) the type mix in the day's first 32 TURN decisions (NK2's mean a day)
			# and after; the longest run of one type within a day; the loop guard's drops (a state of today's again) from
			# the seat's summary, when the game sent one (a game cut at its time limit may not)
			run, best, last = 0, 0, None
			for d in ds:
				key = (d.day, d.action_type)
				run = run + 1 if key == last else 1
				best, last = max(best, run), key
			summary = (game.done or {}).get(color) or {}
			try:  # (the seat's TURN records kept: the read of its choices, END's margin, the loop's first drops)
				keep = [d for d in game.decisions if d.kind in (turn, int(c.DecisionKind.EXCHANGE))]  # (restart 8: the exchanges too, a meeting's army steps)
				with (records / f"game_{color}_{len(list(records.glob('game_*.pkl')))}_{os.getpid()}_{id(game) % 100000}.pkl").open("wb") as f:
					pickle.dump({"color": color, "decisions": keep, "done": summary, "ledgers": game.ledgers, "final": game.final, "battles": game.battles}, f, protocol=pickle.HIGHEST_PROTOCOL)  # (restart 8: every seat's daily ledgers and our battles kept)
			except Exception as error:  # noqa: BLE001 (a reading)
				print(f"campaign: FAILURE: an eval game's records not kept ({type(error).__name__}: {str(error)[:160]})", flush=True)
			return {"turn": len(ds), "fallback": sum(1 for d in ds if not allowed[d.action_type]), "types": dict(Counter(name_of(d) for d in ds)),
				"types_first32": dict(Counter(name_of(d) for d in ds if d.today < 32)), "types_after32": dict(Counter(name_of(d) for d in ds if d.today >= 32)),
				"longest_run": best, "last_day": max((d.day for d in ds), default=0), "loops_cut": summary.get("loops_cut"), "loops_cut_types": summary.get("loops_cut_types"),
				"early_end": sum(1 for d in ds if d.action_type == end_t and d.today < 10), "days_played": days, **CampaignLearner._eval_columns(self, [d for d in game.decisions if d.kind in (turn, int(c.DecisionKind.EXCHANGE))], game, color)}

		began = time.time()
		cfg = self.config
		if getattr(self, "eval_only_rep", None):  # (the arm's own replicate count)
			from dataclasses import replace as _replace

			cfg = _replace(cfg, eval_own_replicates=int(self.eval_only_rep[1]))
		row = evaluate.evaluate(cfg, self.server, self.battle, version=version, epoch=self.scorer_updates, stop=self.stop, model=name, per_game=per_game, replicate=replicate)
		if row is None:
			return None
		# (the row first, then the lines: a reading's error never loses the games; a split evaluation's score is
		# score_own, its old score columns "" (evaluate.split_row's SHOWN_ONLY): evaluate.eval_score reads either)
		evaluate.log({k: v for k, v in row.items()}, folder / "eval.csv", None)
		games = row.get("per_game", [])
		score = evaluate.eval_score(row)
		try:
			se = float(row.get("score_own_se") if row.get("score_own_se", "") != "" else row.get("score_se"))
		except (TypeError, ValueError):
			se = float("nan")
		tag = "prior" if which == "prior" else "sampled" if which == "sampled" else f"tilt_{which}" if which in ("W",) + tuple(ARM_SWITCHES) else "scorer"
		if score == score:
			self.writer.add_scalar(f"scorer/eval_{tag}_score", float(score), self.version)
			self.writer.add_scalar(f"scorer/eval_{tag}_score_se", float(se), self.version)
		try:
			turn_n = sum(g.get("turn", 0) for g in games)
			types = Counter()
			for g in games:
				types.update(g.get("types", {}))
			days = sum(g.get("days_played", 0) for g in games)
			fallback = sum(g.get("fallback", 0) for g in games)
			mean = lambda xs: float(np.mean(xs)) if xs else float("nan")  # noqa: E731
			by_p = {n: mean([g["score"] for g in games if g.get("players") == n]) for n in (2, 3, 4)}
			rep0 = [g["score"] for g in games if g.get("replicate", 0) == 0]
			per_game_fb = mean([g.get("fallback", 0) / max(g.get("turn", 0), 1) for g in games])
			per_game_early = mean([g.get("early_end", 0) / max(g.get("days_played", 0), 1) for g in games])
			label = "the prior-only start policy" if which == "prior" else "the sampled scorer" if which == "sampled" else f"arm {which}, replicate {replicate}" if which in ("W",) + tuple(ARM_SWITCHES) else "the served scorer"
			mix = " ".join(f"{t} {n / max(turn_n, 1):.3f}" for t, n in types.most_common(8))
			share = lambda key: (lambda tot: " ".join(f"{t} {n / max(sum(tot.values()), 1):.3f}" for t, n in tot.most_common(6)))(sum((Counter(g.get(key) or {}) for g in games), Counter()))  # noqa: E731
			loops = [g["loops_cut"] for g in games if g.get("loops_cut") is not None]
			short = sum(1 for g in games if "time limit" in str(g.get("status", "")) or g.get("short"))
			print(f"campaign scorer eval's loop ({label}): TURN decisions a day {turn_n / max(days, 1):.1f} (NK2's 32); days reached mean {mean([g.get('last_day', 0) for g in games]):.1f} of {getattr(self.config, 'eval_days', '?')} (games cut at the time limit {short} of {len(games)}); "
				f"the longest run of one type in a day: median {float(np.median([g.get('longest_run', 0) for g in games])) if games else float('nan'):.0f}, max {max([g.get('longest_run', 0) for g in games], default=0)}; "
				f"loop guard drops a day {sum(loops) / max(sum(g.get('days_played', 0) for g in games if g.get('loops_cut') is not None), 1):.2f} ({len(loops)} games with a summary); "
				f"types in the day's first 32 decisions: {share('types_first32')} | after: {share('types_after32')}", flush=True)
			print(f"campaign scorer eval ({label}, {name} v{version}, scorer update {self.scorer_updates}): score {score:.4f} +- {se:.4f} over {len(games)} games ({row.get('failed', 0)} failed; "
				f"2p {by_p[2]:.3f} 3p {by_p[3]:.3f} 4p {by_p[4]:.3f}; replicate 0 alone {mean(rep0):.4f} over {len(rep0)}, beside joint10's start 0.165 at 12); "
				f"eliminated {sum(g.get('eliminated', 0) for g in games)}, won {sum(g.get('won', 0) for g in games)}; the seat's TURN decisions {turn_n}, fallbacks (a type it may not choose: the policy's own) {fallback} "
				f"({fallback / max(turn_n, 1):.4f}; a game's mean {per_game_fb:.4f}); the day ended within its first ten decisions {sum(g.get('early_end', 0) for g in games) / max(days, 1):.3f} of {days} player-days (a game's mean {per_game_early:.3f}); "
				f"types: {mix}; {time.time() - began:.0f} s", flush=True)
			if which in ("W",) + tuple(ARM_SWITCHES):
				pool = str(getattr(self.config, "scorer_eval_pool_arm", "") or "")
				if pool and which == pool:  # (the pooled arm against its stored base, every eval so far)
					CampaignLearner._tilt_pairs(self, which, str(getattr(self.config, "scorer_eval_pool_base", "") or "X"), pooled=True)
					CampaignLearner._ledger_line(self, which, games)
				elif bool(getattr(self.config, "scorer_eval_only", False)):  # (each arm against X and P, the stored arms)
					for base in ("X", "P"):
						if base != which:
							CampaignLearner._tilt_pairs(self, which, base)
					CampaignLearner._ledger_line(self, which, games)
				elif bool(getattr(self.config, "scorer_eval_x2", False)):
					CampaignLearner._tilt_pairs(self, "X", "P")
					CampaignLearner._tilt_pairs(self, "X2", "P")
					CampaignLearner._tilt_pairs(self, "X2", "X")
					CampaignLearner._ledger_line(self, which, games)
				elif bool(getattr(self.config, "scorer_eval_xpr", False)):
					CampaignLearner._tilt_pairs(self, "X", "P")
					CampaignLearner._tilt_pairs(self, "R", "P")
					CampaignLearner._ledger_line(self, which, games)
				else:
					CampaignLearner._tilt_pairs(self, "R" if bool(getattr(self.config, "scorer_eval_rp", False)) else "W", "P")
		except Exception as error:  # noqa: BLE001 (a reading: the row is saved above)
			print(f"campaign: FAILURE: the scorer eval's line ({type(error).__name__}: {str(error)[:200]}); its row saved in {folder.name}/eval.csv, score {score}", flush=True)
		return row

	def _arm_game(self, key, game, info=None, map_name=""):
		"""campaign.stage "scorer": a measurement game (AlphaMapAI seats following Nullkiller2, its arm decisions flagged):
		never trained on; its arm pairs (scorer.arm_pairs) as the scorer's groups, kept apart (run/campaign/arm_pairs,
		one file a game) and queued for the critic's read at the next update (the trainer's thread)."""
		from .scorer import arm_pairs, pair_groups

		status = str(getattr(info, "status", "") or "")
		crashed = "exit code" in status and "exit code 0" not in status
		self.scorer_arm_games_seen = getattr(self, "scorer_arm_games_seen", {"clean": 0, "crashed": 0})
		self.scorer_arm_games_seen["crashed" if crashed else "clean"] += 1
		try:
			from .records import ADVICE, ARM_N, ARM_R, ARM_S, NO_EFFECT

			# (e5 2026-11-22: how far these games are from Nullkiller2's own play) the followed advice that changed nothing:
			# TURN decisions, no arm's, whose choice is the advice (type, entry), with the record's own NO_EFFECT flag
			followed = [d for d in game.decisions if d.kind == c.DecisionKind.TURN and not d.flags & (ARM_S | ARM_R | ARM_N) and d.flags & ADVICE and d.advice is not None
				and d.advice[0] == d.action_type and (d.action_type <= 0 or d.advice[1] == d.index)]
			failed = [d for d in followed if d.flags & NO_EFFECT]
			ff = self.scorer_follow_failed = getattr(self, "scorer_follow_failed", None) or {"games": 0, "followed": 0, "failed": 0, "failed_army": 0}
			ff["games"] += 1
			ff["followed"] += len(followed)
			ff["failed"] += len(failed)
			ff["failed_army"] += sum(1 for d in failed if d.action_type == int(c.ActionType.ARMY))
			found = arm_pairs(game)
			if not found:
				return
			groups = pair_groups(game, key, self.config, self.empire, pairs=[(i, j) for i, j, _ in found])
			for g in groups:  # (the game's map: with its seed in the name, a game played again after a restart is known; the de-duplication's key)
				g["map"] = str(map_name)
			arms = [a for _, _, a in found]
			for g, a in zip(groups, arms):
				if a in "DE":
					g["own_kind"] = a  # (restart 2: the own steps' kind, D the argmax's, E the sampled policy's)
			CampaignLearner._own_steps_in(self, [g for g, a in zip(groups, arms) if a in "DE"])
			folder = self.out / "arm_pairs"
			folder.mkdir(exist_ok=True)
			with (folder / f"{key}.pkl").open("wb") as f:
				pickle.dump({"groups": groups, "arms": arms}, f, protocol=pickle.HIGHEST_PROTOCOL)
			with self.lock:
				self.scorer_arm_queue.append((groups, arms, key))
		except Exception as error:  # noqa: BLE001 (one game: never the run's end)
			print(f"campaign: FAILURE: a measurement game's arm pairs ({type(error).__name__}: {str(error)[:200]})", flush=True)

	def _set_gain(self, own, pool):
		"""(config.scorer_entropy > 0: restart 2's sampled policy) the gain g at which the served policy's mean entropy on
		this update's own-step rows (their s rows, the first 256; the NK2 pool's when the update had none) is the target,
		from the averaged weights as served (scorer.gain_for_entropy); kept for the serve. A reading: never the update's end."""
		target = float(getattr(self.config, "scorer_entropy", 0.0) or 0.0)
		if target <= 0:
			self.scorer_gain = 0.0
			return
		try:
			from .scorer import allowed_types, gain_for_entropy, s_rows_inputs, served_entropy, served_parts

			e_rows = [g["rows"][0] for g in own if g.get("own_kind") == "E"]
			rows = (e_rows or [pool["decisions"][i] for i in np.asarray(pool["train"])[0::2]])[:256]  # (E's own rows, else NK2's; never D's: the loop's positions gave g 1,212 against ~220, 2026-11-22 22:09)
			self.scorer_gain_rows = "own E" if e_rows else "nk2"
			allowed = torch.as_tensor(allowed_types(self.scorer_type_counts), dtype=torch.bool, device=self.device)
			scale = torch.as_tensor(self.scorer_scales.scale(), dtype=torch.float32, device=self.device)
			self.model.train(False)
			with torch.no_grad(), self.scorer_ema.applied():
				parts = served_parts(self.model, self.scorer, self.scorer_tap, s_rows_inputs(rows, self.device), scale, allowed, (str(getattr(self.config, "scorer_target_rule", "") or "") == "merit"))
				scope = str(getattr(self.config, "scorer_entropy_scope", "types") or "types")
				if (str(getattr(self.config, "scorer_tilt", "types") or "types") == "move_entries"):  # (restart 6: no bisection; the MOVE entries' entropy, the prior's and as served, on the same rows)
					from .scorer import move_entry_entropy

					self.scorer_gain = float(getattr(self.config, "scorer_entry_gain", 500.0))
					self.scorer_gain_capped = None
					self.scorer_move_entropy = move_entry_entropy(parts[0], parts[3], self.scorer_gain)
					self.scorer_gain_entropy = float("nan")
				else:
					self.scorer_gain = float(gain_for_entropy(parts, target, scope=scope))
					cap = float(getattr(self.config, "scorer_gain_max", 0.0) or 0.0)
					self.scorer_gain_capped = None
					if cap > 0 and self.scorer_gain > cap:  # (the cap binds: the bisection's value kept for the line)
						self.scorer_gain_capped = self.scorer_gain
						self.scorer_gain = cap
					self.scorer_gain_entropy = float(served_entropy(*parts, self.scorer_gain, scope=scope).mean())
				d_rows = [g["rows"][0] for g in own if g.get("own_kind") == "D"][:256]
				if d_rows:  # (restart 2: END's margin under the argmax's top option on the update's D steps)
					from .scorer import end_margins

					margin, ok = end_margins(*served_parts(self.model, self.scorer, self.scorer_tap, s_rows_inputs(d_rows, self.device), scale, allowed, (str(getattr(self.config, "scorer_target_rule", "") or "") == "merit")))
					m = margin[ok].float().cpu().numpy()
					self.scorer_d_margin = (float(np.median(m)) if len(m) else float("nan"), float(1 - ok.float().mean()))
			self.scorer_own_kinds = dict(Counter(g.get("own_kind", "?") for g in own))
		except Exception as error:  # noqa: BLE001 (the gain kept as it was)
			print(f"campaign: FAILURE: the sampled policy's gain ({type(error).__name__}: {str(error)[:200]})", flush=True)

	def _day_stats(self, kind, only=None):
		"""(the day kinds) over the arm window's same-day rows of a kind ("D" or "M"): {days, steps_a_day, total, army}:
		TURN steps a player-day, the day's mean total mix change, the ARMY share of its steps; None with none."""
		rs = [r for r in (self.scorer_arm.get(kind) or []) if len(r) >= 4 and not r[2] and (only is None or tuple(r[3][:3]) in only)]
		if not rs:
			return None
		days = {}
		for r in rs:
			days.setdefault(tuple(r[3][:3]), []).append(r)
		cap = int(getattr(self.config, "scorer_dcap", 0) or 0)
		steps = [len(v) for v in days.values()]
		mix = Counter(c.ActionType(r[1]).name if r[1] >= 0 else "?" for r in rs)
		return {"days": len(days), "steps_a_day": float(np.mean(steps)), "total": float(np.mean([sum(r[0] for r in v) for v in days.values()])),
			"army": sum(1 for r in rs if r[1] == int(c.ActionType.ARMY)) / len(rs), "capped": float(np.mean([n >= cap - 1 for n in steps])) if cap > 0 else float("nan"),
			"mix": " ".join(f"{t} {n / len(rs):.2f}" for t, n in mix.most_common(4)), "build": mix.get("BUILD", 0) / len(rs), "recruit": mix.get("RECRUIT", 0) / len(rs)}

	def _e_gate_reading(self, ph, eday, mday):
		"""(e5 for the user, 2026-11-22 23:5x) the E gate, each update: the E days played since this start (the arm window's
		rows of days first read in this process) under 48 TURN steps a day and ARMY under 0.30 of their steps, 5-update
		means; E's BUILD and RECRUIT shares (the whole window's and this start's) beside the M days' (NK2's advice)."""
		here = CampaignLearner._day_stats(self, "E", only=getattr(self, "scorer_e_here", None) or set())
		hist = ph.setdefault("e_gate", [])
		if here is not None:
			hist.append((here["steps_a_day"], here["army"]))
			del hist[:-5]
		m5 = lambda i: float(np.mean([h[i] for h in hist])) if len(hist) >= 5 else float("nan")  # noqa: E731
		steps5, army5 = m5(0), m5(1)
		ok = steps5 == steps5 and steps5 < 48 and army5 < 0.30
		sh = lambda x: "none" if x is None else f"BUILD {x['build']:.3f} RECRUIT {x['recruit']:.3f}"  # noqa: E731
		days = here["days"] if here is not None else 0
		return (f"the E gate (E days since this start {days}" + (f", {here['steps_a_day']:.1f} TURN steps a day, ARMY {here['army']:.2f}" if here is not None else "")
			+ f"; 5-update steps {steps5:.1f} (< 48), ARMY {army5:.2f} (< 0.30): {'HOLDS' if ok else 'not yet'}); E {sh(here)} (this start), {sh(eday)} (the window) against M {sh(mday)}; "
			+ f"E's types this start {here['mix'] if here is not None else 'none'} against M's {mday['mix'] if mday is not None else 'none'}; ")

	@staticmethod
	def _merit_reading(om):
		"""The merit rule's part of the phase line: the mean same-day mix target by type (raw units), NK2's rows and the own D
		rows apart, and the overnight pairs' (read, never trained); '' without them."""
		by = (om or {}).get("scorer_merit_by_type")
		if not by:
			return ""
		show = lambda d: ", ".join(f"{t} {m:+.5f} ({n})" for t, (m, n) in sorted(d.items(), key=lambda kv: -kv[1][1])[:6]) or "none"  # noqa: E731
		on = (om or {}).get("scorer_merit_overnight") or (float("nan"), 0)
		return f"the merit targets by type: NK2 {show(by.get('nk2', {}))}; own D {show(by.get('own_D', {}))}; overnight (read, not trained) {on[0]:+.5f} ({on[1]}); "

	def _phase21(self, avg):
		"""(phase 2.1, the user 2026-11-22 21:06) each update: the play share's ramp (config.scorer_sday_share, +step an update;
		past scorer_sday_free only while the S-days' TURN decisions a day, a 5-update mean, are under scorer_sday_loop; held
		otherwise, never lowered), handed to the measurement games' supply; the guard (the averaged weights' same-day fit on
		the never-seen held-out: a 5-update mean worse than its level at this start, the first five updates' mean, by more
		than scorer_guard_rise halves the own share once and holds the ramp until it recovers); the phase line. A reading:
		never the update's end."""
		try:
			start = float(getattr(self.config, "scorer_sday_share", -1.0))
			if start < 0:
				return
			from battle_model import supply as supply_module

			from . import heads_only
			from .scorer import critic_hash

			ph = self.scorer_phase = getattr(self, "scorer_phase", None) or {"share": start, "fits": [], "level": None, "steps": [], "own_factor": 1.0, "guard_on": False}
			fit = float(avg.get("sameday_unexplained", float("nan"))) if avg else float("nan")
			if fit == fit:
				ph["fits"] = (ph["fits"] + [fit])[-50:]
			start_fits = getattr(self, "scorer_phase_start_fits", None)
			if start_fits is None:
				start_fits = self.scorer_phase_start_fits = []
			if len(start_fits) < 5 and fit == fit:
				start_fits.append(fit)
				if len(start_fits) == 5:
					ph["level"] = float(np.mean(start_fits))
			mean5 = float(np.mean(ph["fits"][-5:])) if len(ph["fits"]) >= 5 else float("nan")
			was = ph["guard_on"]
			ph["guard_on"] = ph["level"] is not None and mean5 == mean5 and mean5 - ph["level"] > float(getattr(self.config, "scorer_guard_rise", 0.05))
			if ph["guard_on"] and not was:
				ph["own_factor"] *= 0.5
				print(f"campaign scorer phase 2.1: GUARD: the never-seen held-out's same-day fit (averaged weights) 5-update mean {mean5:.4f} against its level {ph['level']:.4f} at this start (+{mean5 - ph['level']:.4f} > {getattr(self.config, 'scorer_guard_rise', 0.05)}): the own share halved (factor {ph['own_factor']:.3f}), the play ramp held", flush=True)
			d, eday, mday = CampaignLearner._day_stats(self, "D"), CampaignLearner._day_stats(self, "E"), CampaignLearner._day_stats(self, "M")
			if d is not None:
				ph["steps"] = (ph["steps"] + [d["steps_a_day"]])[-50:]
				ph["capped"] = (ph.get("capped", []) + [d["capped"]])[-50:]
			steps5 = float(np.mean(ph["steps"][-5:])) if ph["steps"] else float("nan")
			capped5 = float(np.nanmean(ph.get("capped", [])[-5:])) if ph.get("capped") else float("nan")
			free, loop = float(getattr(self.config, "scorer_sday_free", 0.25)), float(getattr(self.config, "scorer_sday_loop", 64.0))
			dcap = int(getattr(self.config, "scorer_dcap", 0) or 0)
			if dcap > 0:  # (restart 2's loop gate: D days at the cap under 0.2 of them and their steps under 48)
				gate = capped5 == capped5 and capped5 < float(getattr(self.config, "scorer_dgate_capped", 0.2)) and steps5 == steps5 and steps5 < float(getattr(self.config, "scorer_dgate_steps", 48.0))
			else:
				gate = steps5 == steps5 and steps5 < loop
			before = ph["share"]
			fresh_rows = int(getattr(self, "scorer_arm_new_de", 0) or 0)  # (2026-11-22 22:3x: the ramp rose on a window unchanged for 5 updates; it steps only on an update whose read added scorer-day rows)
			self.scorer_arm_new_de = 0
			if fresh_rows and not ph["guard_on"] and (ph["share"] < free or gate or dcap > 0):  # (past the free share with the D days capped: E days alone are what is added, D held below)
				ph["share"] = min(1.0, ph["share"] + float(getattr(self.config, "scorer_sday_step", 0.01)))
				if dcap <= 0 and before < free <= ph["share"] and not gate:
					ph["share"] = max(before, free)  # (to the free cap, no further while the loop holds)
			dmax = float(getattr(self.config, "scorer_dshare_max", 0.125))
			split = 0.5 if (ph["share"] <= free or gate) else min(0.5, dmax / max(ph["share"], 1e-9))  # (the D days' share of the S-days: half and half, D held at dshare_max of player-days past the free share unless the gate holds)
			ph["dsplit"] = split
			shared = getattr(supply_module.SHARED, "sday_share", None)
			if shared is not None:
				shared.value = float(ph["share"])
			shared_split = getattr(supply_module.SHARED, "dsplit", None)
			if shared_split is not None:
				shared_split.value = float(split)
			ring = getattr(self, "scorer_own", None) or []
			st = getattr(self, "scorer_own_stats", None) or {}
			own_r = getattr(self, "scorer_own_last_read", {}) or {}
			fmt = lambda x, k: "none yet" if x is None else f"{x['days']} days, {x['steps_a_day']:.1f} TURN steps a day" + (f" (at the cap {x['capped']:.2f})" if k == "D" and x["capped"] == x["capped"] else "") + f", types {x['mix']}, the day's total {x['total']:+.4f}"  # noqa: E731
			dm = getattr(self, "scorer_d_margin", (float("nan"), float("nan")))
			if dm[0] == dm[0]:
				ph["margins"] = (ph.get("margins", []) + [dm[0]])[-50:]
			margin5 = float(np.mean(ph.get("margins", [])[-5:])) if ph.get("margins") else float("nan")
			om = getattr(self, "scorer_own_metrics", {}) or {}
			added = max(int(st.get("steps", 0) if (st := getattr(self, "scorer_own_stats", None) or {}) else 0) - len(getattr(self, "scorer_own_held", []) or []), 1)
			reuse = getattr(self, "scorer_own_drawn", 0) / added
			da = om.get("scorer_d_army")
			own_part = (f"the own rows {om.get('scorer_own_rows') or 0} (weight {om.get('scorer_own_weight', 1.0) or 1.0:.3f}, the loss share {om.get('scorer_own_loss_share') if om.get('scorer_own_loss_share') is not None else float('nan'):.3f} against the target {om.get('scorer_own_target_share') if om.get('scorer_own_target_share') is not None else float('nan'):.3f}), the reuse factor {reuse:.2f}; "
				+ (f"D's ARMY moves: the scorer predicts {da[0]:+.5f}, the critic says {da[1]:+.5f} ({da[2]} rows); " if da else "D's ARMY moves: none this update; ")
				+ f"END's margin under the top, 5-update mean {margin5:.4f}; "
				+ f"the NK2 buffer {self.nk2_stream.buffer_games() if getattr(self, 'nk2_stream', None) is not None else float('nan'):.0f} games (cap {getattr(self.config, 'nk2_buffer_cap_games', 0)}); ")
			print(f"campaign scorer phase 2.1: D {fmt(d, 'D')}; END's margin under the top {dm[0]:.4f} (END the top on {dm[1]:.2f} of D steps) | E {fmt(eday, 'E')}; the gain {getattr(self, 'scorer_gain', 0.0):.4g}{(' (CAPPED: the bisection ' + format(self.scorer_gain_capped, '.4g') + ')') if getattr(self, 'scorer_gain_capped', None) else ''}, {('MOVE entries at a fixed gain: their entropy prior ' + format(getattr(self, 'scorer_move_entropy', (float('nan'), float('nan')))[0], '.3f') + ', served ' + format(getattr(self, 'scorer_move_entropy', (float('nan'), float('nan')))[1], '.3f') + ' (the type the prior own), ') if str(getattr(self.config, 'scorer_tilt', 'types') or 'types') == 'move_entries' else ''}the type's entropy {getattr(self, 'scorer_gain_entropy', float('nan')):.3f} on the {getattr(self, 'scorer_gain_rows', '?')} rows (target {getattr(self.config, 'scorer_entropy', 0)}) | M {fmt(mday, 'M')}; "
				f"the play share {before:.3f} -> {ph['share']:.3f}{'' if fresh_rows else ' (held: no new D/E rows this update)'}, D's part of it {split:.3f} (the D gate: capped 5-update {capped5:.2f}, steps {steps5:.1f}: {'PASSED' if gate else 'not yet'}); "
				+ own_part
				+ f"the own steps this update {getattr(self, 'scorer_own_last', 0)} by kind {getattr(self, 'scorer_own_kinds', {})} (factor {ph['own_factor']:.3f}), the ring {len(ring)} (held out {len(getattr(self, 'scorer_own_held', []) or [])}), distinct army states {st.get('distinct', 0) / max(st.get('steps', 0), 1):.2f}; "
				f"the own-step ruler unexplained {own_r.get('unexplained', float('nan')):.4f} same-day {own_r.get('sameday_unexplained', float('nan')):.4f} ARMY {own_r.get('unexplained_army', float('nan')):.4f}; "
				f"{CampaignLearner._e_gate_reading(self, ph, eday, mday)}"
				f"{CampaignLearner._merit_reading(om)}"
				f"the guard: same-day fit (averaged) {fit:.4f}, 5-update mean {mean5:.4f}, level {ph['level'] if ph['level'] is not None else float('nan'):.4f}{' GUARD ON' if ph['guard_on'] else ''}; the critic's hash {critic_hash(self.critic) == self.scorer_critic_hash}, the frozen set unchanged {heads_only.tensors_hash(self.model.state_dict(), self.scorer_frozen_names) == self.scorer_frozen_hash}", flush=True)
			w = self.writer
			w.add_scalar("scorer/phase_play_share", float(ph["share"]), self.version)
			if d is not None:
				w.add_scalar("scorer/sday_steps_a_day", d["steps_a_day"], self.version)
				w.add_scalar("scorer/sday_army_share", d["army"], self.version)
		except Exception as error:  # noqa: BLE001 (a reading)
			print(f"campaign: FAILURE: the phase 2.1 step ({type(error).__name__}: {str(error)[:200]})", flush=True)

	def _own_steps_in(self, groups):
		"""(the S-day arm, PREPARED) a measurement game's S-day pairs: every 10th S-day (by its map, colour and day) to the
		own-step ruler (its first 3,000 pairs: fixed), the rest to the ring of the newest config.scorer_own_ring pairs, each
		taken once by an update (config.scorer_own_share); the distinct army states among an S-day's steps counted (the
		loop guard's fingerprint: how much of the pair count is new)."""
		if not groups:
			return
		import zlib

		ring = self.scorer_own = getattr(self, "scorer_own", None) or []
		held = self.scorer_own_held = getattr(self, "scorer_own_held", None) or []
		stats = self.scorer_own_stats = getattr(self, "scorer_own_stats", None) or {"days": 0, "steps": 0, "distinct": 0, "held_days": 0}
		by_day = {}
		for g in groups:
			r = g["rows"][0]
			by_day.setdefault((str(g.get("map", "")), str(r.color), int(r.day)), []).append(g)
		for key, gs in by_day.items():
			try:
				f = decode_fields([g["rows"][0] for g in gs], ("h_present", "h_owner", "h_army_creature", "h_army_count"))
				ours = f["h_present"].astype(bool) & (f["h_owner"] == c.OWNER_SELF)
				states = {(tuple((f["h_army_creature"][i] * ours[i][:, None]).ravel()), tuple((f["h_army_count"][i] * ours[i][:, None]).ravel())) for i in range(len(gs))}
				stats["distinct"] += len(states)
			except Exception:  # noqa: BLE001 (a reading)
				stats["distinct"] += len(gs)
			stats["days"] += 1
			stats["steps"] += len(gs)
			if zlib.crc32(repr(key).encode()) % 10 == 0 and len(held) < 3000:
				held.extend(gs)
				stats["held_days"] += 1
			else:
				ring.extend(gs)
		keep = int(getattr(self.config, "scorer_own_ring", 20000) or 20000)
		if len(ring) > keep:
			del ring[: len(ring) - keep]

	def _own_take(self, pairs):
		"""(config.scorer_own_share) the update's own steps: min(share x pairs, the ring's), drawn from the ring of the newest
		own steps without taking them out (e5 for the user, 2026-11-22 22:1x: an update never runs without own rows while the
		ring has any; rows reused while supply is thin, the reuse factor in the phase line: drawn over added)."""
		share = float(getattr(self.config, "scorer_own_share", 0.0) or 0.0) * float((getattr(self, "scorer_phase", None) or {}).get("own_factor", 1.0))  # (the guard's factor)
		ring = getattr(self, "scorer_own", None) or []
		n = min(int(share * pairs), len(ring)) if share > 0 else 0
		if n <= 0:
			return []
		pick = np.random.default_rng().choice(len(ring), size=n, replace=False)
		self.scorer_own_drawn = getattr(self, "scorer_own_drawn", 0) + n
		return [ring[i] for i in sorted(pick)]

	def _recompute_arms(self):
		"""(the targets changed) the arm window emptied and every stored game's arm pairs (arm_pairs/*.pkl) queued for the
		new rule's read; the old rule's ("neutral") same-day means for the same rows printed once beside it. Returns the queue."""
		from .scorer import arm_values

		self.scorer_arm_recompute = False
		self.scorer_arm = {a: [] for a in "SRNDME"}
		self.scorer_arm_seen = None
		self.scorer_arm_duplicates = self.scorer_arm_fallback = 0
		queue = []
		for path in sorted((self.out / "arm_pairs").glob("*.pkl")):
			try:
				with path.open("rb") as f:
					d = pickle.load(f)
				queue.append((d["groups"], d["arms"], path.stem))
			except Exception as error:  # noqa: BLE001
				print(f"campaign: FAILURE: the arm pairs {path.name} not read ({type(error).__name__}: {str(error)[:120]})", flush=True)
		old, new = {a: [] for a in "SRNDME"}, {a: [] for a in "SRNDME"}  # (E too: KeyError 'E' at restart 4's start, 2026-11-22 23:2x, the reading lost)
		try:
			for groups, arms, _ in queue:
				for rule, into in (("neutral", old), (None, new)):
					values, _t, nd = arm_values(self.critic, groups, arms, self.device, self.config, rule=rule)
					for a, v, night in zip(arms, values, nd):
						if not night:
							into[a].append(float(v))
			fmt = lambda xs: f"{np.mean(xs):+.5f}+-{np.std(xs) / np.sqrt(len(xs)):.5f} (n {len(xs)})" if len(xs) > 1 else "none"  # noqa: E731
			gap = lambda d: (np.mean(d["S"]) - np.mean(d["N"])) if d["S"] and d["N"] else float("nan")  # noqa: E731
			print(f"campaign scorer arms recomputed from {len(queue)} stored games (the targets' rule {getattr(self.config, 'scorer_target_rule', 'neutral')}; same-day, every stored arm row, no filter): "
				+ " ".join(f"{a} {fmt(new[a])}" for a in ("S", "R", "N")) + f"; S-N {gap(new):+.5f} | the old rule (neutral) on the same rows: " + " ".join(f"{a} {fmt(old[a])}" for a in ("S", "R", "N")) + f"; S-N {gap(old):+.5f}", flush=True)
		except Exception as error:  # noqa: BLE001 (a reading)
			print(f"campaign: FAILURE: the old rule's arms beside the new ({type(error).__name__}: {str(error)[:200]})", flush=True)
		return queue

	def _read_arms(self):
		"""The queued arm pairs read by the frozen critic (scorer.arm_values: its mix change from s to s', neutral inputs),
		into the rolling arms (value, the played type, overnight or not); the reading's lines (e5 for the user, 2026-11-22:
		the same-day rows the headline, all and overnight beside; each arm's mean and SE, the gaps S - N and R - N with
		their SE and as effect sizes over the pooled per-row sd; each arm's END share and its type mix) and its TB scorer/
		charts; None with nothing read yet."""
		from .records import NO_EFFECT
		from .scorer import allowed_types, arm_values, fell_back

		with self.lock:
			queue, self.scorer_arm_queue = self.scorer_arm_queue, []
		if getattr(self, "scorer_arm_recompute", False):  # (the targets changed: every stored game's arm pairs again, the window from them)
			queue = CampaignLearner._recompute_arms(self) + queue
		allowed = {int(c.ActionType[n]) for n in getattr(self, "scorer_allowed", [])}
		try:
			for groups, arms, key in queue:
				values, types, nd = arm_values(self.critic, groups, arms, self.device, self.config)
				s_rows = [g["rows"][0] for g, a in zip(groups, arms) if a == "S"]
				back = iter(fell_back(self.model, s_rows, allowed_types(self.scorer_type_counts), self.device).tolist())
				seen = getattr(self, "scorer_arm_seen", None)
				if seen is None:
					seen = self.scorer_arm_seen = {tuple(r[3]) for rs in self.scorer_arm.values() for r in rs if len(r) > 3}
				keys = [(str(g.get("map", key)), str(g["rows"][0].color), int(g["rows"][0].day), int(g["rows"][0].today)) for g in groups]
				g_of = dict(zip(keys, groups))
				hf = decode_fields([g["rows"][0] for g in groups], ("h_present", "h_owner", "h_garrisoned", "h_move"))
				moving = ((hf["h_present"].astype(bool) & (hf["h_owner"] == c.OWNER_SELF) & ~hf["h_garrisoned"].astype(bool) & (hf["h_move"] > 0)).sum(axis=1)).tolist()
				moving_of = dict(zip(keys, moving))  # (e5 2026-11-22: own heroes with movement left at the arm's state)
				for arm, v, t, night, k in zip(arms, values, types, nd, keys):
					if k in seen:  # (a game played again after a restart: its decision counted once; e5 2026-11-22)
						self.scorer_arm_duplicates = getattr(self, "scorer_arm_duplicates", 0) + 1
						continue
					seen.add(k)
					if arm == "S" and (next(back) or int(t) not in allowed):  # (the served argmax fell back to the policy's own choice: not the scorer's; e5 2026-11-22)
						self.scorer_arm_fallback = getattr(self, "scorer_arm_fallback", 0) + 1
						continue
					noop = bool(g_of[k]["rows"][0].flags & NO_EFFECT)  # (the arm's own action changed nothing: the record's flag)
					self.scorer_arm.setdefault(arm, [])
					if arm == "E":  # (the E gate: E days played since this start)
						self.scorer_e_here = getattr(self, "scorer_e_here", None) or set()
						self.scorer_e_here.add(tuple(k[:3]))
					if arm in "DE":
						self.scorer_arm_new_de = getattr(self, "scorer_arm_new_de", 0) + 1  # (this read's new scorer-day rows: the ramp steps only on fresh ones)
					self.scorer_arm[arm] = (self.scorer_arm[arm] + [(float(v), int(t), bool(night), k, noop, int(g_of[k]["rows"][0].today), int(moving_of[k]))])[-(self.ARM_KEEP_DAY if arm in "DME" else self.ARM_KEEP):]  # (E a day kind too: kept at 2,000 rows it held its newest ~30 days, 2026-11-22 23:0x)
		except Exception as error:  # noqa: BLE001
			print(f"campaign: FAILURE: the arms' read ({type(error).__name__}: {str(error)[:200]})", flush=True)
		# (value, type, overnight, no-op: the record's NO_EFFECT, None on rows kept from before it was carried)
		rows = {a: [(r[0], r[1], bool(r[2]) if len(r) >= 3 else False, r[4] if len(r) >= 5 else None) for r in self.scorer_arm[a]] for a in ("S", "R", "N")}
		if not any(rows.values()) and not any(self.scorer_arm.get(a) for a in "DM"):
			return None
		stat = lambda xs: (float(np.mean(xs)), float(np.std(xs) / np.sqrt(len(xs))) if len(xs) > 1 else float("nan"), len(xs)) if xs else (float("nan"), float("nan"), 0)  # noqa: E731
		w = self.writer
		lines = []
		for label, keep in (("same-day", lambda r: not r[2]), ("all", lambda r: True), ("overnight", lambda r: r[2])):
			vals = {a: [r[0] for r in rs if keep(r)] for a, rs in rows.items()}
			m = {a: stat(v) for a, v in vals.items()}
			pooled = [x for v in vals.values() for x in v]
			sd = float(np.std(pooled)) if len(pooled) > 1 else float("nan")
			part = []
			for x, y in (("S", "N"), ("R", "N")):
				g, se = m[x][0] - m[y][0], float(np.hypot(m[x][1], m[y][1]))
				part.append(f"{x}-N {g:+.5f}+-{se:.5f} (d {g / sd if sd and sd == sd and sd > 0 else float('nan'):+.3f})")
				if label == "same-day" and g == g:
					w.add_scalar("scorer/best_move_gap" if x == "S" else "scorer/random_move_gap", g, self.version)
					w.add_scalar(("scorer/best_move_gap" if x == "S" else "scorer/random_move_gap") + "_se", se, self.version)
			lines.append(f"{label}: " + "  ".join(f"{a} {mu:+.5f}+-{se:.5f} (n {n})" for a, (mu, se, n) in m.items()) + f"; " + ", ".join(part) + f"; the per-row sd {sd:.4f}")
			if label == "same-day":
				for a, (mu, se, n) in m.items():
					if n:
						w.add_scalar(f"scorer/arm_{a}_mean", mu, self.version)
						w.add_scalar(f"scorer/arm_{a}_n", n, self.version)
		mix = []
		for a, rs in rows.items():
			if not rs:
				continue
			end = sum(1 for r in rs if r[1] == int(c.ActionType.END)) / len(rs)
			by = {}
			for v, t, night, _noop in rs:
				by.setdefault(c.ActionType(t).name if t >= 0 else "?", []).append(v)
			mix.append(f"{a}: END {end:.2f}; " + " ".join(f"{n} {len(v)} {np.mean(v):+.4f}" for n, v in sorted(by.items(), key=lambda kv: -len(kv[1]))))
		# (e5 2026-11-22) each arm's no-op share (its own action changed nothing) and the same-day gaps with those rows out
		noop_part = []
		same = {a: [r for r in rs if not r[2]] for a, rs in rows.items()}
		known = {a: [r for r in rs if r[3] is not None] for a, rs in same.items()}
		for a in ("S", "R", "N"):
			if known[a]:
				share = sum(1 for r in known[a] if r[3]) / len(known[a])
				noop_part.append(f"{a} {share:.3f} of {len(known[a])}")
				w.add_scalar(f"scorer/arm_{a}_noop_share", share, self.version)
		out = {a: stat([r[0] for r in known[a] if not r[3]]) for a in ("S", "R", "N")}
		inn = {a: stat([r[0] for r in known[a]]) for a in ("S", "R", "N")}
		gap = lambda m, x: (m[x][0] - m["N"][0], float(np.hypot(m[x][1], m["N"][1])))  # noqa: E731
		gaps = "; ".join(f"{x}-N with them {gap(inn, x)[0]:+.5f}+-{gap(inn, x)[1]:.5f}, without {gap(out, x)[0]:+.5f}+-{gap(out, x)[1]:.5f}" for x in ("S", "R") if known[x] and known["N"])
		# (e5 2026-11-22 18:07: is S's ARMY the critic's old blind spot or a real gain; are S's ENDs early) S's ARMY
		# rows same-day and S's END rows overnight, each against N's all rows and N's same type of the same kind; S's
		# END rows' own heroes with movement left and their index in the day (rows kept since both were carried); MOVE
		# only, same-day, the gap with its SE and d
		full = {a: [r for r in self.scorer_arm[a] if len(r) >= 7] for a in ("S", "R", "N")}
		army_t, end_t, move_t = int(c.ActionType.ARMY), int(c.ActionType.END), int(c.ActionType.MOVE)
		fmt = lambda st: f"{st[0]:+.5f}+-{st[1]:.5f} (n {st[2]})"  # noqa: E731
		vs = lambda a, b: f"{a[0] - b[0]:+.5f}+-{float(np.hypot(a[1], b[1])):.5f}"  # noqa: E731
		blind = []
		for t, t_name, night in ((army_t, "ARMY", False), (end_t, "END", True)):
			kind = "same-day" if not night else "overnight"
			s_t = stat([r[0] for r in rows["S"] if r[1] == t and r[2] == night])
			n_all = stat([r[0] for r in rows["N"] if r[2] == night])
			n_t = stat([r[0] for r in rows["N"] if r[1] == t and r[2] == night])
			blind.append(f"S {t_name} {kind} {fmt(s_t)} | N all {kind} {fmt(n_all)}: gap {vs(s_t, n_all)} | N {t_name} {kind} {fmt(n_t)}: gap {vs(s_t, n_t)}")
		ends = {a: [r for r in full[a] if r[1] == end_t] for a in ("S", "N")}
		end_part = "; ".join(f"{a}'s END rows {len(rs)}: heroes with movement left {np.mean([r[6] for r in rs]):.2f}, the decision's index in the day {np.mean([r[5] for r in rs]):.1f} (within the first ten {np.mean([r[5] < 10 for r in rs]):.2f})" for a, rs in ends.items() if rs)
		mv = {a: [r[0] for r in rows[a] if r[1] == move_t and not r[2]] for a in ("S", "N")}
		mv_s, mv_n = stat(mv["S"]), stat(mv["N"])
		mv_sd = float(np.std(mv["S"] + mv["N"])) if len(mv["S"]) + len(mv["N"]) > 1 else float("nan")
		mv_gap = mv_s[0] - mv_n[0]
		move_part = f"MOVE only same-day: S {fmt(mv_s)} N {fmt(mv_n)}; S-N {vs(mv_s, mv_n)} (d {mv_gap / mv_sd if mv_sd == mv_sd and mv_sd > 0 else float('nan'):+.3f})"
		# (the day kinds, PREPARED) S-day (D) against M-day (M): TURN steps a day, the day's total mix change (its same-day
		# steps' sum), the type mix; D's mean by type and by its index in the day; the own ring's distinct states
		day_part = ""
		if any(self.scorer_arm.get(a) for a in "DM"):
			parts = []
			for a in "DM":
				rs = self.scorer_arm.get(a) or []
				days = {}
				for r in rs:
					if len(r) >= 4 and not r[2]:
						days.setdefault(tuple(r[3][:3]), []).append(r)
				if not days:
					continue
				tot = [sum(r[0] for r in v) for v in days.values()]
				steps = [len(v) for v in days.values()]
				mix_t = Counter(c.ActionType(r[1]).name if r[1] >= 0 else "?" for v in days.values() for r in v)
				parts.append(f"{a}: {len(days)} days, TURN steps a day {np.mean(steps):.1f}, the day's total {np.mean(tot):+.4f}+-{(np.std(tot) / np.sqrt(len(tot)) if len(tot) > 1 else float('nan')):.4f}; types " + " ".join(f"{t} {n / max(sum(mix_t.values()), 1):.2f}" for t, n in mix_t.most_common(5)))
				if a == "D":
					by_t = {}
					for v in days.values():
						for r in v:
							by_t.setdefault(c.ActionType(r[1]).name if r[1] >= 0 else "?", []).append(r[0])
					by_i = {lab: [r[0] for v in days.values() for r in v if len(r) >= 6 and lo <= r[5] < hi] for lab, lo, hi in (("0-9", 0, 10), ("10-31", 10, 32), ("32+", 32, 10**6))}
					parts.append("D's step mean by type " + " ".join(f"{t} {np.mean(x):+.4f} ({len(x)})" for t, x in sorted(by_t.items(), key=lambda kv: -len(kv[1]))[:6]) + " | by index " + " ".join(f"{lab} {np.mean(x):+.4f} ({len(x)})" for lab, x in by_i.items() if x))
			st = getattr(self, "scorer_own_stats", None)
			if st and st.get("steps"):
				parts.append(f"the own ring {len(getattr(self, 'scorer_own', []) or [])} pairs (held out {len(getattr(self, 'scorer_own_held', []) or [])}), distinct army states {st['distinct'] / st['steps']:.2f} of the S-day steps, taken by updates {getattr(self, 'scorer_own_taken', 0)}")
			day_part = "\ncampaign scorer arms' day kinds: " + " || ".join(parts)
		ff = getattr(self, "scorer_follow_failed", None) or {}
		games = getattr(self, "scorer_arm_games_seen", {})
		return ("campaign scorer arms (the critic's mix change s -> s', rolling) " + " | ".join(lines)
			+ f"\ncampaign scorer arms' types (count, mean): " + " || ".join(mix)
			+ f"\ncampaign scorer arms' bookkeeping: the argmax's types {','.join(getattr(self, 'scorer_allowed', []))}; S arms left out as the policy's own {getattr(self, 'scorer_arm_fallback', 0)}; duplicates left out (a game played again) {getattr(self, 'scorer_arm_duplicates', 0)}; measurement games since the start: clean {games.get('clean', 0)}, crashed {games.get('crashed', 0)} (a crash loses its last turn's records)"
			+ f"\ncampaign scorer arms' no-ops (same-day rows whose own action changed nothing, the record's flag; rows with it): " + (", ".join(noop_part) or "none yet") + (f"; {gaps}" if gaps else "")
			+ "\ncampaign scorer arms' types against N: " + " || ".join(blind) + f"; {move_part}" + (f"; {end_part}" if end_part else "")
			+ (f"; the followed advice that changed nothing: {ff['failed'] / max(ff['games'], 1):.1f} a game ({ff['failed'] / max(ff['followed'], 1):.3f} of {ff['followed']} followed, ARMY {ff['failed_army'] / max(ff['games'], 1):.1f} a game) over {ff['games']} games since the start" if ff.get("games") else "") + day_part)

	def _scorer_csv(self, metrics, seconds):
		"""One row of run/campaign/scorer_progress.csv an update: the readings (held-out, fresh), per output, the targets'."""
		from .scorer import NAMES

		held, fresh = metrics["scorer_heldout"], metrics["scorer_fresh"]
		row = {"version": self.version, "scorer_updates": self.scorer_updates, "pairs": metrics["scorer_pairs"], "steps": metrics["scorer_steps"], "loss": metrics["scorer_loss"], "seconds": seconds,
			"next_day_share": metrics.get("scorer_next_day_share"), "quiet_share": metrics.get("scorer_quiet_share"), "dlogphi_sd": metrics.get("scorer_dlogphi_sd"), "scales_frozen": int(bool(metrics["scorer_scales_frozen"]))}
		for tag, r in (("heldout", held), ("fresh", fresh)):
			for n in sorted(r):
				row[f"{tag}_{n}"] = r.get(n, float("nan"))
		for n in NAMES:
			row[f"target_sd_{n}"] = metrics["scorer_target_sd"].get(n, float("nan"))
			row[f"scale_{n}"] = metrics["scorer_scale"].get(n, float("nan"))
		try:
			path = self.out / "scorer_progress.csv"
			new = not path.exists()
			with path.open("a", newline="") as f:
				writer = csv.DictWriter(f, list(row))
				if new:
					writer.writeheader()
				writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})
		except OSError as error:
			print(f"campaign: scorer_progress.csv not written ({error})", flush=True)

	def _critic_step(self, epoch):
		"""campaign.stage "critic" (e5 for the user, 2026-11-19, stage A): one update of the critic alone on the NK2
		stream: config.nk2_rows trained rows taken once (train_critic's pool, no own rows), the heads' weights from those
		rows' targets, the fixed held-out read before the steps; the policy, its optimizer and the link untouched.
		The version counts these updates; checkpoint_latest after each, checkpoint_<v> every CRITIC_KEEP_EVERY."""
		if not CampaignLearner.critic_ready(self):
			return False
		from .critic_store import assemble
		from .train import HEAD_SCALE_RAMP, train_critic

		started = time.time()
		CampaignLearner._ramp_no_town(self)  # (the empire at this version, as _step: constant from v0 on joint10's line)
		CampaignLearner._ramp_phi(self)
		CampaignLearner._unit_rule(self)
		set_advice_prior(self.critic.body, self.config, self.version)
		mirror_empire(self.critic.body, self.model)
		if getattr(self.config, "stage", "joint") == "critic_mix" and not CampaignLearner._mix_ready(self):
			return False
		take_rows, self.own_first_cut = CampaignLearner._nk2_take_rows(self)  # (config.nk2_rows; config.critic_own_first may cut it)
		groups = (self.nk2_stream.take_games if getattr(self.config, "critic_whole_games", False) else self.nk2_stream.take)(take_rows, keep_floor=True)  # (whole games: e5 2026-11-24 16:29)
		mix_line = None
		if getattr(self.config, "stage", "joint") == "joint_mix" and groups:  # (joint_mix: our own games' groups kept from the policy's updates, sized by the take)
			own, mix_line = CampaignLearner._joint_own_take(self, groups)
			from .scorer import critic_hash

			self.mix_hash_before = critic_hash(self.critic)
			groups = groups + own
		elif getattr(self.config, "stage", "joint") == "critic_mix" and groups:  # (stage 3: our own games' groups beside the NK2 take, sized by it)
			CampaignLearner._policy_frozen_check(self)
			own, mix_line = CampaignLearner._mix_own_take(self, groups)
			from .scorer import critic_hash

			self.mix_hash_before = critic_hash(self.critic)  # (the critic's hash before this update's steps, its floor buffer as the run's: the readings' check that it moved)
			groups = groups + own
		pool = assemble(groups) if groups else None
		if pool is None:
			return False
		if self.nk2_heldout_batch is None and self.nk2_stream.heldout:
			self.nk2_heldout_batch = assemble(self.nk2_stream.heldout, rng=np.random.default_rng(0))
		self.critic_oom = getattr(self, "critic_oom", None) or {"retries": 0}
		due = CampaignLearner.heldout_due(self)  # (config.critic_heldout_old_every: the OLD held-out read every Nth update; the daily one, the rule's, every update)
		if as_mix(self.config) and "nk2" not in getattr(self, "mix_baselines", {}):  # (stage 3: the hold rule's baseline is the first update's reading, before its steps: read then whatever the cadence)
			due = True
		pace = CampaignLearner.pacer(self)  # (config.critic_pace: None, or a short sleep after each read chunk and each step)
		every = max(1, int(getattr(self.config, "critic_stream_reading_every", 1) or 1))
		crit = {"pace": pace, "stream_reading": (self.version + 1) % every == 0,  # (config.critic_stream_reading_every: the stream's before-step reading this update)
			"module": self.critic, "optimizer": self.critic_optimizer, "pool": pool, "pool_heldout": self.nk2_heldout_batch if due else None,
			"pool_heldout_daily": CampaignLearner.daily_heldout_batch(self), "oom": self.critic_oom, **CampaignLearner.belly_inputs(self),
			"pool_heldout_own": getattr(self, "own_heldout_batches", None) if as_mix(self.config) else None,
			"ema": getattr(self, "critic_ema", None) if getattr(self.config, "stage", "joint") == "joint_mix" else None}  # (joint_mix: the held-outs read with the running average too)
		updates = getattr(self, "head_scale_updates", 0)
		scale = None
		if getattr(self.config, "head_scale", False):
			scale = {"var": getattr(self, "head_var", None), "ramp": min(1.0, updates / HEAD_SCALE_RAMP)}  # (measured on the stream's rows, never held: e5 2026-11-19)
		none = torch.zeros(0, dtype=torch.long, device=self.device)
		memory = [("taken", rss_gb())]  # (the update's memory by stage, this process's RSS: e5's question of 2026-11-19)
		pins = [("taken", pinned_gb())]  # (the pinned host reserve at each mark: a diagnostic)
		card = CardSampler(self.device)  # (the card's utilization and memory over the update: e5 for the user, 2026-11-20)
		clock = [("start", started), ("taken", time.time())]  # (the update's seconds by stage: e5's split, 2026-11-20)

		slept = [("taken", 0.0)]  # (config.critic_pace: the pacer's sleep total at each mark, the stages' sleeps apart)

		mac_peaks = {}  # (e5 2026-11-30, a reading on the Mac: each stage's highest footprint and GPU memory, sampled)
		note_memory(mac_peaks, None)

		def mark(stage):
			note_memory(mac_peaks, stage)
			memory.append((stage, rss_gb()))
			pins.append((stage, pinned_gb()))
			clock.append((stage, time.time()))
			slept.append((stage, pace.slept if pace is not None else 0.0))
			card.note(stage)  # (the card's peak allocated in each stage: e5's question, what holds the memory)

		try:
			try:
				metrics = train_critic(self.critic, crit, self.config, none, *([None] * 12), lambda chunks: iter(()), None, self.device, head_scale=scale, marks=mark)
			except RuntimeError as first:
				if not is_out_of_memory(first):  # (Apple's GPU raises a plain RuntimeError: train.out_of_memory, e5 2026-11-28)
					raise
				if getattr(self.config, "stage", "joint") != "joint_mix":
					raise
				# (joint_mix, e5 2026-11-24 12:00, "an out-of-memory halves, never drops": every recorded graph let go, the
				# cache back, the same take once more with the critic's reads eager: the shared cache, no new private pool)
				print(f"campaign critic update: out of GPU memory ({str(first)[:160]}); every graph released, the same take again with the critic's graphs off", flush=True)
				del first
				CampaignLearner._joint_release_policy_graphs(self)
				self.critic.__dict__.pop("_read_graphs", None)
				import gc

				gc.collect()
				torch.cuda.empty_cache()
				metrics = train_critic(self.critic, crit, replace(self.config, critic_graphs=False), none, *([None] * 12), lambda chunks: iter(()), None, self.device, head_scale=scale, marks=mark)
				metrics["critic_eager_retry"] = 1
			if mix_line is not None:  # (stage 3: the take's line, the held-outs against their baselines, the hold rule)
				print(f"campaign: stage critic_mix take (version {self.version + 1}): {mix_line}", flush=True)
				CampaignLearner._mix_readings(self, metrics)
		except RuntimeError as error:  # (its rows were taken: used once, never again)
			if not is_out_of_memory(error):  # (Apple's GPU raises a plain RuntimeError: train.out_of_memory, e5 2026-11-28)
				raise
			card.stop()
			torch.cuda.empty_cache()
			print(f"campaign critic update {self.version + 1}: out of GPU memory, its {len(groups)} game-days dropped: {str(error)[:300]}", flush=True)
			return False
		if getattr(self.config, "stage", "joint") == "joint_mix":  # (the policy's updates count the versions; the critic's running average after each of its own)
			self.critic_ema.update()
		else:
			self.version += 1
		CampaignLearner.keep_ridge(self, metrics)
		CampaignLearner.belly_observe(self, metrics)
		if pace is not None:  # (the update's work without its sleeps, the next pacing's estimate)
			metrics["critic_paced_s"], metrics["critic_pace_points"] = pace.slept, pace.points
		if metrics.get("head_var") is not None:
			self.head_var, self.head_scale_updates = metrics.pop("head_var"), updates + 1
			weights = metrics.pop("head_weights", None) or {}
			print("campaign value heads' weights (ramp %.2f, the stream's rows): " % min(1.0, self.head_scale_updates / HEAD_SCALE_RAMP) + "  ".join(f"{name} " + "/".join(f"{w:.2f}" for w in values) for name, values in weights.items()), flush=True)
		write_step_losses(self, metrics)  # (before the save, as the policy's update: the checkpoint's step_counts current)
		with self.model_lock:
			self._save(self.out / "checkpoint_latest.pt")
			if self.version % CRITIC_KEEP_EVERY == 0 and getattr(self.config, "stage", "joint") != "joint_mix":
				self._save(self.out / f"checkpoint_{self.version:05d}.pt")
		clock.append(("saved", time.time()))
		card_stats = card.stop()
		metrics.update(card_stats)
		seconds = time.time() - started
		metrics["host_available_gb"] = host_available_gb()
		n_groups = len(groups)
		del pool, crit, groups  # (the take's rows: used once, never again)
		trim_memory()
		memory.append(("trimmed", rss_gb()))
		pins.append(("trimmed", pinned_gb()))
		if all(value == value for _, value in memory):
			print("campaign critic memory (GB, this process): " + "  ".join(f"{stage} {value:.1f}" for stage, value in memory), flush=True)
		if mac_peaks:
			print("campaign critic memory on the Mac (GB, each stage's highest, sampled: footprint/GPU live/GPU held): " + memory_line(mac_peaks), flush=True)
		if any(value == value for _, value in pins):
			print("campaign critic pinned host (GB): " + "  ".join(f"{stage} {value:.2f}" for stage, value in pins), flush=True)
		print(f"campaign critic update {self.version}: {n_groups} game-days, {metrics.get('critic_rows_pool', 0)} rows, {metrics.get('critic_steps_pool', 0)} steps, {seconds:.0f} s", flush=True)
		print("campaign critic seconds: " + "  ".join(f"{stage} {now - before:.1f}" for (_, before), (stage, now) in zip(clock, clock[1:])), flush=True)
		if pace is not None:  # (e5 2026-11-20: the update's work and its sleeps apart: the trainer's capacity, which pacing hides)
			asleep = dict((stage, b - a) for (_, a), (stage, b) in zip(slept, slept[1:]))
			spans = [(stage, now - before) for (_, before), (stage, now) in zip(clock, clock[1:])]
			print(f"campaign critic paced: work {seconds - pace.slept:.1f} s, slept {pace.slept:.1f} s over {pace.points} units  |  work by stage: " + "  ".join(f"{stage} {span - asleep.get(stage, 0.0):.1f}" for stage, span in spans), flush=True)
		if card_stats:
			print("campaign card: " + "  ".join(f"{k[len('card_'):]} {v:.1f}" for k, v in card_stats.items()) + (f"  |  peak allocated by stage (GB): {card.stage_line()}" if card.stage_line() else ""), flush=True)
			for k, v in card_stats.items():
				self.writer.add_scalar(f"critic/{k}", float(v), self.version)
		read_counts = self.critic.__dict__.pop("_read_counts", None)  # (config.critic_graphs: how the update's reads went)
		if read_counts:
			print(f"campaign critic graphs: {read_counts['budget']} chunks at the window budget, {read_counts['every_slot']} at every slot (over the budget), {read_counts['eager']} eager (partial)", flush=True)  # (taken: the take and its labels' assembly; states: the take's forward; heldout: both reads; steps; saved: rule, charts, checkpoint)
		self.writer.add_scalar("campaign/update_seconds", seconds, self.version)
		reading = getattr(self, "nk2_last_reading", None)  # (config.critic_pace: what the next update's pacing reads)
		if reading:
			games = max(0.0, float(reading.get("nk2_buffer_before", 0)) - float(reading.get("nk2_buffer_after", 0)))
			points = int(metrics.get("critic_pace_points", 0)) or int(metrics.get("critic_steps_pool", 0) or 0) + int(metrics.get("critic_rows_pool", 0) or 0) // max(1, int(getattr(self.config, "critic_take_chunk", 256) or 256))
			self.pace_last = ((float(reading.get("nk2_games_per_minute", 0)), games), seconds - float(metrics.get("critic_paced_s", 0.0)), max(1, points))
		CampaignLearner._report_critic(self, metrics)
		write_critic_progress(self, metrics, seconds)
		return True

	def heldout_due(self):
		"""(config.critic_heldout_old_every, e5 2026-11-20: the trainer the wall since the belly) whether this update (self.version
		+ 1) reads the OLD held-out (its charts only): every Nth, 1 = every update. The daily held-out, which the belly's rule
		reads, is read every update (a window's median over 4 readings would put the rule on noise: e5)."""
		every = max(1, int(getattr(self.config, "critic_heldout_old_every", 1) or 1))
		return (int(getattr(self, "version", 0)) + 1) % every == 0

	def belly_inputs(self):
		"""(config.critic_days) the belly's day weights and end weight at the live B (belly.belly_weights) and B, for the
		critic's loss and the charts, and the skill reading's ridge (fitted once on the daily held-out: its file beside it);
		{} without a belly."""
		rule = getattr(self, "belly_rule", None)
		if rule is None:
			return {}
		from .belly import belly_weights

		if getattr(self, "ridge_daily", None) is None and getattr(self, "out", None) is not None:
			path = Path(self.out) / "nk2_heldout_daily_ridge.json"
			if path.exists():
				self.ridge_daily = json.loads(path.read_text())
		return {"belly": belly_weights(rule.belly, rule.days, rule.end_share), "belly_value": rule.belly, "ridge_daily": getattr(self, "ridge_daily", None)}

	def pacer(self):
		"""(config.critic_pace; e5 for the user, 2026-11-20, S4) the update's work spread over the games' cycle: a sleep after
		each read chunk and each step so that the update ends at ~90% of the time the stream takes to bring an update's
		games (the last reading's games taken / games a minute); None with no slack, no reading yet, or off. The same
		rows in the same order: only the time between them changes."""
		if not getattr(self.config, "critic_pace", False):
			return None
		last = getattr(self, "pace_last", None)  # ((the stream's games a minute, games an update), the update's unpaced seconds, its points)
		if not last or last[0][0] <= 0 or last[2] <= 0:
			return None
		(rate, games), work, points = last
		# Only while the trainer waits for games: the last take left the buffer at its floor. With games waiting (the
		# trainer the wall) the stream's rate is held down by the buffer's cap, and pacing on it would hold the trainer
		# to the throttle it causes (17:00 2026-11-20, after L2: updates 104-136 s, the buffer 214 -> 288 before a take)
		reading = getattr(self, "nk2_last_reading", None) or {}
		floor = float(getattr(self.config, "nk2_floor_games", 0) or 0)
		if floor > 0 and float(reading.get("nk2_buffer_after", 0.0)) > floor + 0.1 * games:
			return None
		target = 0.9 * games / rate * 60.0
		if target - work <= 0.0:
			return None
		began = time.time()

		def pace():
			# (e5, 2026-11-20: even spreading) after each unit, the slack left in this cycle over the units left, recomputed
			# each time: the time left to the target less the work still to do, at most PACE_MOST_S a sleep, so a cycle
			# misjudged cannot stall the update
			left = max(1, points - pace.points)  # (the sleeps still to come, this one among them)
			elapsed = time.time() - began
			# (the work still to do in SECONDS: the last update's work less what this one has done so far; not by units: a
			# read chunk is ~0.1 s, a step ~0.7 s, and counting units slept through the fast reads and overran the cycle,
			# v697 2026-11-20: 53 s of work, 60 s asleep)
			slack = target - elapsed - max(0.0, work - (elapsed - pace.slept))
			each = min(PACE_MOST_S, max(0.0, slack / left))
			if each > 0.0:
				time.sleep(each)
				pace.slept += each
			pace.points += 1

		pace.slept, pace.points = 0.0, 0
		return pace

	def keep_ridge(self, metrics):
		"""The skill reading's ridge a critic update fitted (its first daily held-out read): kept, and saved beside the
		held-out (nk2_heldout_daily_ridge.json) so a restart reads it back."""
		ridge = metrics.pop("ridge_daily", None) if isinstance(metrics, dict) else None
		if ridge is None:
			return
		self.ridge_daily = ridge
		try:
			(Path(self.out) / "nk2_heldout_daily_ridge.json").write_text(json.dumps(ridge))
			print("campaign: the skill reading's ridge on the daily held-out (position and momentum, 5 folds by game), R2 a day: share "
				+ " ".join(f"{v:.3f}" for v in ridge["share"][:8]) + " ... growth " + " ".join(f"{v:.3f}" for v in ridge["growth"][:8]) + " ...", flush=True)
		except Exception as error:  # noqa: BLE001
			print(f"campaign: the skill ridge not saved ({type(error).__name__}: {str(error)[:120]})", flush=True)

	def belly_observe(self, metrics, judge=True):
		"""(config.critic_days) after a critic update: B as used on the charts (critic/poisson_parameter), this update's
		daily held-out readings to the rule (a move: its line), and the belly's line. judge False (campaign.stage
		"policy": the critic frozen, its ruler cannot move; e5 2026-11-20): B held, charted, the rule fed nothing."""
		rule = getattr(self, "belly_rule", None)
		if rule is None or not isinstance(metrics, dict):
			return
		metrics["critic_poisson_parameter"] = rule.belly
		readings = metrics.pop("critic_belly_readings", None)
		line = rule.observe(readings, self.version) if judge else None
		if line:
			print(f"campaign: {line} (v{self.version}; critic/poisson_parameter)", flush=True)
		print(f"campaign belly: B {metrics['critic_poisson_parameter']:.2f}  total_loss_heldout {metrics.get('critic_total_loss_heldout', float('nan')):.4f} (visible {metrics.get('critic_total_loss_visible_heldout', float('nan')):.4f})"
			f"  all_days_heldout {metrics.get('critic_all_days_heldout', float('nan')):.4f} (visible {metrics.get('critic_all_days_visible_heldout', float('nan')):.4f})"
			f"  window {rule.count}/{rule.window} ({len(rule.pending['end'])} read), judged {rule.windows}, best R {rule.best if rule.best is not None else float('nan'):.4f}, no new best {rule.stale}"
			+ (f", cool-down {rule.cool}" if rule.cool else "") + (f", B_prev {rule.prev:.2f} (its best {rule.k_best:.4f})" if rule.prev is not None else ""), flush=True)

	def _write_heldout_games(self):
		"""(e5 2026-11-22) the fixed held-out's games, each one's key, map (its seed in the name), seed, players and size,
		with the supply's nonce lines: nk2_heldout_games.json beside nk2_heldout.pkl, so a later start's games can be
		checked against it."""
		import json

		held = self.nk2_stream.daily_heldout if getattr(self.config, "nk2_heldout_fresh", False) else self.nk2_stream.heldout
		keys = sorted({str(g["game"]) for g in held or []})
		meta = getattr(self, "nk2_heldout_meta", {}) or {}
		rows = [{"key": k, **meta.get(k, {})} for k in keys]
		path = self.out / "nk2_heldout_games.json"
		try:
			part = path.with_suffix(".part")
			part.write_text(json.dumps({"games": rows, "written_at_version": int(self.version)}, indent=1))
			part.rename(path)
			print(f"campaign nk2 stream: the held-out's {len(rows)} games recorded ({sum(1 for r in rows if r.get('seed') is not None)} with their seed) in {path.name}", flush=True)
		except OSError as error:
			print(f"campaign: FAILURE: the held-out's games not recorded ({error})", flush=True)

	def daily_heldout_batch(self):
		"""(config.critic_days) the NK2 stream's second held-out assembled once, the daily heads' readings' rows; None until
		it is fixed (or with no daily heads)."""
		from .critic_store import assemble

		stream = getattr(self, "nk2_stream", None)
		if getattr(self, "nk2_heldout_daily_batch", None) is None and stream is not None and getattr(stream, "daily_heldout", None):
			self.nk2_heldout_daily_batch = assemble(stream.daily_heldout, rng=np.random.default_rng(0))
			if getattr(self.config, "critic_card_cache", False) and getattr(self.device, "type", "cpu") == "cuda":
				CampaignLearner.cache_on_card(self, self.nk2_heldout_daily_batch, "the daily held-out")
		return getattr(self, "nk2_heldout_daily_batch", None)

	def cache_on_card(self, pool, what):
		"""(config.critic_card_cache) a fixed pool's records narrowed (records.narrow_record) and its narrow rows kept on
		the card as one tensor (pool["card_wire"]): its reads then slice it, with no decode and no copy. A record that does
		not fit keeps the pool as it was (said)."""
		import dataclasses

		import torch

		from .records import NARROW_BYTES, decode_wire_narrow, narrow_record

		decisions = []
		for d in pool["decisions"]:
			blob, ok = narrow_record(d.inputs)
			if not ok:
				print(f"campaign: {what} not cached on the card: a record outside the narrow row's types", flush=True)
				return
			decisions.append(d if blob is d.inputs else dataclasses.replace(d, inputs=blob))
		card = torch.empty((len(decisions), NARROW_BYTES), dtype=torch.uint8, device=self.device)
		for i in range(0, len(decisions), 1024):
			card[i : i + 1024] = torch.from_numpy(decode_wire_narrow(decisions[i : i + 1024])).to(self.device)
		pool["decisions"], pool["card_wire"] = decisions, card
		print(f"campaign: {what} cached on the card, narrow: {len(decisions)} rows, {card.numel() / 1e9:.2f} GB", flush=True)

	def nk2_room(self):
		"""Whether an NK2 game may be handed in now: the held-out filling, the buffer (in games: its groups over the mean
		groups a game, the floor's unit) under config.nk2_buffer_cap_games, or campaign.stage "critic" waiting for a whole
		take (never parked while the learner waits: the cap alone held the smoke of 2026-11-19 with too few rows above the
		floor for a take, and nothing moved)."""
		stream = getattr(self, "nk2_stream", None)
		if stream is None:
			return False
		if stream.heldout is None or stream.buffer_size() < float(getattr(self.config, "nk2_buffer_cap_games", 300)) or (getattr(self.config, "nk2_heldout_fresh", False) and stream.daily_heldout is None):  # (the fresh held-out fills from new games over the cap)
			return True
		return (nk2_only(self.config) or as_mix(self.config)) and not CampaignLearner.critic_ready(self)  # (stage 3 too: the same take; the Mac dry run of 2026-11-24 00:50 parked at the cap below a take)

	def _save(self, path):
		from battle_model.train import save_atomically  # (whole or not at all: the run resumes from it)

		state = {key: value.detach().cpu() for key, value in self.model.state_dict().items()}
		optimizer = {} if self.worker else {"optimizer": self.optimizer.state_dict()}  # (the process's is in checkpoint_latest.pt)
		aux_opt = getattr(self.model, "aux_optimizer", None)
		save_atomically({"model": state, **optimizer, **({"aux_optimizer": aux_opt.state_dict()} if aux_opt is not None else {}), "version": self.version, "lr_scale": self.lr_scale, "teacher_weight": self.teacher_weight, "games_used": self.games_used, "value_ev": self.value_ev, "credit_evidence": self.credit_evidence, "end_evidence": getattr(self, "end_evidence", {}), "segment_evidence": getattr(self, "segment_evidence", [{}, {}, {}]), "type_evidence": getattr(self, "type_evidence", {}), "segment_k": getattr(self, "segment_k", (0.0, 0.0)), "head_ev": self.head_ev, "value_pool": self.value_pool, "head_pool": self.head_pool, "head_var": getattr(self, "head_var", None), "head_scale_updates": getattr(self, "head_scale_updates", 0), "critic_mix": {"baselines": getattr(self, "mix_baselines", {}), "crossings": getattr(self, "mix_crossings", 0), "policy_hash": getattr(self, "mix_policy_hash", None), "own_heldouts": {k: f"own_heldout_{k or 'none'}.pkl" for k in getattr(self, "own_heldouts", {})}, "own_share": getattr(self, "own_share_now", None)}, **({"joint_mix": CampaignLearner._joint_state(self)} if getattr(self, "critic_ema", None) is not None else {}), "policy_updates": int(getattr(self, "policy_updates", 0)), "optimizers_reset": str(getattr(self, "optimizers_reset", "")), "loss_scale": getattr(self, "loss_scale", None), "teacher_share": getattr(self, "teacher_share", None), "trust_ema": self.trust_ema, "belly_pool": getattr(self, "belly_pool", None), "belly_ev": getattr(self, "belly_ev", None), "belly_trust_ema": getattr(self, "belly_trust_ema", None), "head_residual": self.head_residual, "head_var_slow": self.head_var_slow, "head_residual_updates": self.head_residual_updates, "head_weights_frozen": getattr(self, "head_weights_frozen", None), "grad_clips": self.grad_clips, "clip_samples": self.clip_samples, "gather_ramp_start": self.gather_ramp_start, "valve": self.valve, "model_kwargs": self.kwargs, **({"critic": {k: v.detach().cpu() for k, v in self.critic.state_dict().items()}, "critic_optimizer": self.critic_optimizer.state_dict(), "critic_kwargs": self.critic_kwargs, "critic_own_weight": float(getattr(self, "critic_own_weight", 1.0)), "step_counts": dict(getattr(self, "step_counts", {})),
			"belly_rule": self.belly_rule.state() if getattr(self, "belly_rule", None) is not None else None} if getattr(self, "critic", None) is not None else {}),
			**({"scorer": {k: v.detach().cpu() for k, v in self.scorer.state_dict().items()}, "scorer_optimizer": self.scorer_optimizer.state_dict(), "scorer_entry_optimizer": self.scorer_entry_optimizer.state_dict() if getattr(self, "scorer_entry_optimizer", None) is not None else None, "scorer_scales": self.scorer_scales.state(), "scorer_updates": int(self.scorer_updates), "scorer_type_counts": dict(getattr(self, "scorer_type_counts", {})), "scorer_ema": self.scorer_ema.state() if getattr(self, "scorer_ema", None) is not None else getattr(self, "scorer_ema_state", None), "scorer_arm": getattr(self, "scorer_arm", None), "scorer_arm_games_seen": getattr(self, "scorer_arm_games_seen", None), "scorer_arm_fallback": getattr(self, "scorer_arm_fallback", 0), "scorer_eval_state": getattr(self, "scorer_eval_state", None), "scorer_phase": getattr(self, "scorer_phase", None), "scorer_arm_regime": str(getattr(self.config, "scorer_arm_regime", "") or ""), "scorer_targets_version": __import__("campaign_model.scorer", fromlist=["TARGETS_VERSION"]).TARGETS_VERSION} if getattr(self, "scorer", None) is not None else {})}, path)

	# ---- the loss shares (config.loss_shares) ----

	def _save_term_grads(self, grads):
		"""(config.term_grads_every, e5 for the user 2026-11-23) this update's per-term gradient sums on the trained set to
		run/campaign/term_grads/v<version>.pt ({"names", "sums": {term: [tensors]}, "micro_batches", "seconds",
		"update_seconds"}) and one line: the instrument's cost against the update's time. A reading: never the update's end."""
		if not grads:
			return
		try:
			folder = self.out / "term_grads"
			folder.mkdir(parents=True, exist_ok=True)
			grads = {**grads, "sums": {k: v for k, v in grads["sums"].items() if any(bool(t.any()) for t in v)}}  # (terms with no gradient on the trained set left out: ~1/3 of the file)
			torch.save({**grads, "version": self.version}, folder / f"v{self.version:05d}.pt")
			share = grads["seconds"] / max(grads["update_seconds"], 1e-9)
			self.writer.add_scalar("progress/term_grads_time_share", share, self.version)
			print(f"campaign term gradients (version {self.version}): {grads['micro_batches']} micro-batches, terms {', '.join(sorted(grads['sums']))}; {grads['seconds']:.1f} s of the update's {grads['update_seconds']:.1f} s ({100 * share:.1f}%)", flush=True)
		except Exception as error:  # noqa: BLE001
			print(f"campaign: FAILURE: the per-term gradients' file ({type(error).__name__}: {str(error)[:200]})", flush=True)

	def _progress_tab(self, games):
		"""(e5 for the user, 2026-11-23 13:0x: "what number should I look at in the TB that changes every step") the update's
		finished games, every seat: progress/empire_day28 and empire_day14, the mean of Φ at that day (the run's Φ, its
		stockpile floor; a seat lost before it 0; a game that ended before the day left out, progress/games_short_day28);
		progress/city_hall_by_day29 (the share of seats with a City Hall in a town of theirs at day 29: the HOLDING, a hall
		captured counts for the taker, one lost does not count); progress/city_hall_built_by_day29 (e5 2026-11-23 17:45: the
		PURCHASE, the share of the same seats that chose a BUILD of building 12 on days 1-28, whatever became of the town or the
		seat after); recruits_per_seat
		(TURN RECRUITs); force_buys_per_seat and worth_lost_in_trades (the chosen BUILD on a build_short entry, RECRUIT on a
		level with no creature affordable alone: Φ's loss in their trades, features.trade_loss, a seat's mean). A reading:
		never the update's end."""
		try:
			from .empire import STATUS_LOST, empire_value
			from . import features as ft
			from .labels import COLORS
			from battle_model.layers import vocab_index
			from . import vocab
			from .scorer import s_rows_inputs

			phi = {14: [], 28: []}
			short, halls, halls_built, recruits, seats_n, force_n, lost = 0, [], [], 0, 0, 0, 0.0
			capitols, stock28 = [], []  # (e5 for the user 2026-11-23 21:23: the Capitol held at day 29; the creatures left unbought in our towns at day 28, gold a seat)
			chosen = []
			alive28, lived = set(), {}  # (the fixed window, e5 2026-11-23 15:28: seats alive at day 28, their days 1-28; and each seat's days lived)
			w_force, w_lost, w_full, w_recruits, a_full = 0, 0.0, 0.0, 0, 0.0
			for gi, (game, _) in enumerate(games):
				led = getattr(game, "ledgers", None) or {}
				first = led[min(led)] if led else {"players": []}
				colors = [p["color"] for p in first.get("players", [])]
				seats_n += len(colors)
				for day in sorted(led):
					for p in led[day].get("players", []):
						if p.get("status") != STATUS_LOST:
							lived[(gi, p["color"])] = max(lived.get((gi, p["color"]), 0), int(day))
				if 28 in led:
					alive28.update((gi, p["color"]) for p in led[28].get("players", []) if p.get("status") != STATUS_LOST)
				for day in (14, 28):
					snap = led.get(day)
					if snap is None:
						if day == 28:
							short += 1
						continue
					by = {p["color"]: p for p in snap["players"]}
					for col in colors:
						p = by.get(col)
						phi[day].append(0.0 if p is None or p.get("status") == STATUS_LOST else float(empire_value(p, self.empire)["total"]))
				snap = led.get(29)
				if snap is not None:
					by = {p["color"]: p for p in snap["players"]}
					for col in colors:
						p = by.get(col)
						halls.append(float(bool(p) and any(12 in t.get("built", []) for t in p.get("towns", []))))
					built = {COLORS.index(d.color) if isinstance(d.color, str) else d.color for d in game.decisions if d.kind == int(c.DecisionKind.TURN) and d.action_type == int(c.ActionType.BUILD) and int(d.day) <= 28 and int(d.index) % c.N_BUILDINGS == 12}  # (BUILD's entry: town x N_BUILDINGS + building; a record's color by name, the ledger's by index)
					halls_built.extend(float(col in built) for col in colors)
					capitols.extend(float(bool(by.get(col)) and any(13 in t.get("built", []) for t in by[col].get("towns", []))) for col in colors)
				snap28 = led.get(28)
				if snap28 is not None:
					by28 = {p["color"]: p for p in snap28["players"]}
					gold_of = lambda cid: (vocab.creatures().get(cid) or {}).get("cost", {}).get("gold", 0)  # noqa: E731
					for col in colors:
						p = by28.get(col)
						stock28.append(0.0 if p is None or p.get("status") == STATUS_LOST else float(sum(n * gold_of(cr) for t in p.get("towns", []) for cr, n in t.get("available", []) if cr >= 0 and n > 0)))
				for d in game.decisions:
					if d.kind == int(c.DecisionKind.TURN) and d.action_type in (int(c.ActionType.BUILD), int(c.ActionType.RECRUIT)):
						recruits += d.action_type == int(c.ActionType.RECRUIT)
						in_window = (gi, COLORS.index(d.color) if isinstance(d.color, str) else d.color) in alive28 and int(d.day) <= 28  # (a record's color by name, the ledger's by index)
						w_recruits += in_window and d.action_type == int(c.ActionType.RECRUIT)
						chosen.append((d, in_window))
			t = self.features_cpu
			TO, NB, LV = c.OWN_TOWNS, c.N_BUILDINGS, c.N_LEVELS
			for i in range(0, len(chosen), 64):
				part = [d for d, _ in chosen[i : i + 64]]
				window = [w for _, w in chosen[i : i + 64]]
				x = s_rows_inputs(part, torch.device("cpu"))
				with torch.no_grad():
					faction = vocab_index(x["t_faction"][:, :TO], c.FACTION_VOCAB)
					bcost = t.building_resources[faction]
					rcost = t.creature_resources[vocab_index(x["t_available_creature"][:, :TO], c.CREATURE_VOCAB)]
					have = x["g_resources"].clamp(min=0).float()
					cannot = ((rcost > 0) & (have[:, None, None, :] < rcost)).any(-1)
					(bl, bf, _), (rl, rf, _) = ft.trade_breakdown(x, t, bcost), ft.trade_breakdown(x, t, rcost)
				for r, d in enumerate(part):
					k = int(d.index)
					one = None
					if d.action_type == int(c.ActionType.BUILD):
						tt, bb = k // NB, k % NB
						if bool(x["build_short"][r, tt, bb]) and not ("build_save" in x and bool(x["build_save"][r, tt, bb])):
							one = (float(bl[r, tt, bb]), float(bf[r, tt, bb]))
					else:
						rest = k // c.N_RECRUIT_TARGETS
						lv, tt = (rest // c.N_RECRUIT_AMOUNTS) % LV, rest // (c.N_RECRUIT_AMOUNTS * LV)
						if bool(cannot[r, tt, lv]):
							one = (float(rl[r, tt, lv]), float(rf[r, tt, lv]))
					if one is not None:
						force_n += 1
						lost += one[0]
						a_full += one[1]
						if window[r]:
							w_force += 1
							w_lost += one[0]
							w_full += one[1]
			seats = max(seats_n, 1)
			values = {"empire_day28": float(np.mean(phi[28])) if phi[28] else float("nan"), "empire_day14": float(np.mean(phi[14])) if phi[14] else float("nan"),
				"empire_day28_se": float(np.std(phi[28], ddof=1) / np.sqrt(len(phi[28]))) if len(phi[28]) > 1 else float("nan"), "games_short_day28": float(short),
				"city_hall_by_day29": float(np.mean(halls)) if halls else float("nan"), "city_hall_built_by_day29": float(np.mean(halls_built)) if halls_built else float("nan"), "capitol_by_day29": float(np.mean(capitols)) if capitols else float("nan"), "unbought_stock_day28": float(np.mean(stock28)) if stock28 else float("nan"), "recruits_per_seat": recruits / seats, "force_buys_per_seat": force_n / seats, "worth_lost_in_trades": lost / seats}
			n28, days = max(len(alive28), 1), max(sum(lived.values()), 1)
			values.update({"force_buys_d28": w_force / n28, "worth_lost_d28": w_lost / n28, "worth_lost_full_d28": w_full / n28, "worth_lost_discounted_d28": (w_lost - w_full) / n28, "recruits_d28": w_recruits / n28,
				"force_buys_per_seat_day": force_n / days, "worth_lost_per_seat_day": lost / days, "worth_lost_full_per_seat_day": a_full / days, "recruits_per_seat_day": recruits / days, "seats_alive_day28": float(len(alive28))})
			for name, value in values.items():
				if value == value:
					self.writer.add_scalar(f"progress/{name}", value, self.version)
			print(f"campaign progress, the fixed window (the {len(alive28)} seats alive at day 28, days 1-28; a seat's mean): force buys {values['force_buys_d28']:.2f}, Φ lost in their trades {values['worth_lost_d28']:.0f} (on full-value stock {values['worth_lost_full_d28']:.0f}, the rest {values['worth_lost_discounted_d28']:.0f}), recruits {values['recruits_d28']:.1f}; "
				f"per seat-day over whole games ({days} seat-days): force buys {values['force_buys_per_seat_day']:.3f}, Φ lost {values['worth_lost_per_seat_day']:.0f} (full-value {values['worth_lost_full_per_seat_day']:.0f}), recruits {values['recruits_per_seat_day']:.2f}", flush=True)
			print(f"campaign progress (the update's {len(games)} games, {seats_n} seats): empire at day 28 {values['empire_day28']:.0f} (se {values['empire_day28_se']:.0f}, {len(phi[28])} seats; {short} games short of day 28), at day 14 {values['empire_day14']:.0f}; "
				f"City Hall by day 29 {values['city_hall_by_day29']:.3f} (held), {values['city_hall_built_by_day29']:.3f} (bought); Capitol by day 29 {values['capitol_by_day29']:.3f}; unbought stock at day 28 {values['unbought_stock_day28']:.0f} gold a seat; recruits a seat {values['recruits_per_seat']:.1f}; force buys a seat {values['force_buys_per_seat']:.2f}, Φ lost in their trades a seat {values['worth_lost_in_trades']:.0f}", flush=True)
		except Exception as error:  # noqa: BLE001 (a reading)
			import traceback

			print(f"campaign: FAILURE: the progress tab's reading ({type(error).__name__}: {str(error)[:200]}; at {traceback.format_exc().strip().splitlines()[-3].strip()[:160]})", flush=True)

	def _mix_ready(self):
		"""(stage critic_mix) an update's inputs in: the NK2 stream's take (critic_ready) and our own finished games for the
		own held-out (while it is not built) plus at least one game for the update."""
		if not CampaignLearner.critic_ready(self):
			return False
		need = CampaignLearner._mix_want(self) + CampaignLearner._mix_reserved(self)
		with self.lock:
			return len(self.finished) >= need

	def _mix_want(self):
		"""(stage critic_mix) our games the next update wants: max(1, round(G x share / (1 - share))), G the NK2 games of a
		take estimated from the stream's buffer (config.nk2_rows over its mean trained rows a game): the update waits for
		them (the Mac dry run of 2026-11-24: v1915 took 1 of 2 wanted, the share by games fell to 0.05)."""
		stream = self.nk2_stream
		with stream.lock:
			per_game = float(np.mean(stream.group_counts)) * stream.buffer_rows / len(stream.buffer) if stream.buffer and stream.group_counts else 0.0
		share = float(getattr(self, "own_share_now", getattr(self.config, "critic_own_game_share", 0.10)))
		games = int(self.config.nk2_rows) / per_game if per_game > 0 else 0.0
		return max(1, int(round(games * share / max(1e-6, 1.0 - share))))

	def _mix_own_groups(self, games, seed):
		"""Our own finished games as the critic store's groups (critic_store.game_groups: one a game-day, one decision a
		player-day), their inputs restored from the spool; the games unspooled."""
		from .critic_store import game_groups

		rng = np.random.default_rng(seed)
		out = []
		for i, (game, _) in enumerate(games):
			getattr(self, "label_futures", {}).pop(id(game), None)
			if not restore_inputs(game):
				continue
			game.decisions = usable(game.decisions)
			out.append(game_groups(game, f"own{self.version}-{i}", self.config, self.empire, rng=rng))
		unspool(game for game, _ in games)
		return out

	def _mix_own_take(self, nk2_groups):
		"""(stage critic_mix, e5 for the user 2026-11-23 21:28-21:42) our own games for this update, sized by the NK2 take:
		G = the NK2 games in it (nk2_rows trained rows, stage A's step), own = max(1, round(G x share / (1 - share)))
		(config.critic_own_game_share; 0.10: one game in ten), the oldest finished first; each own game's trained rows
		capped at the NK2 take's mean a game (its groups drawn down at random), so a long self-play game cannot weigh more
		than an NK2 one. The own held-out first: the served policy's first critic_own_heldout_games games, never trained
		on, kept a preset (own_heldouts: a new policy, a new held-out; the old ones still read). Returns (groups, line)."""
		import pickle

		from .critic_store import assemble

		key = str(getattr(self.config, "prior_preset", "") or "")
		heldouts = self.own_heldouts = getattr(self, "own_heldouts", {})
		if key not in heldouts:
			k = int(getattr(self.config, "critic_own_heldout_games", 12))
			with self.lock:
				games, self.finished = self.finished[:k], self.finished[k:]
			groups = [g for per in CampaignLearner._mix_own_groups(self, games, seed=12345) for g in per]
			heldouts[key] = {"groups": groups, "games": len(games)}
			with open(self.out / f"own_heldout_{key or 'none'}.pkl", "wb") as f:
				pickle.dump(heldouts[key], f, protocol=pickle.HIGHEST_PROTOCOL)
			print(f"campaign: stage critic_mix: the own held-out of preset {key or 'none'}: {len(games)} games, {len(groups)} groups, {sum(g['trained'] for g in groups)} rows; never trained on (own_heldout_{key or 'none'}.pkl)", flush=True)
		self.own_heldout_batches = {p: assemble(h["groups"], rng=np.random.default_rng(0)) for p, h in heldouts.items() if h["groups"]}
		touched = len({g["game"] for g in nk2_groups})
		nk2_rows = sum(g["trained"] for g in nk2_groups)
		with self.nk2_stream.lock:  # (a whole NK2 game's trained rows: its groups, the stream's mean a game, at the take's mean rows a group)
			groups_a_game = float(np.mean(self.nk2_stream.group_counts)) if self.nk2_stream.group_counts else 1.0
		rows_a_game = groups_a_game * nk2_rows / max(1, len(nk2_groups))
		nk2_games = nk2_rows / max(1e-6, rows_a_game)  # (G in whole games: a take draws groups across partly taken games, so the games it touches overstate it; the Mac dry run of 2026-11-24 01:15: 200 rows, 12 games' worth, 19 touched)
		share = float(getattr(self, "own_share_now", getattr(self.config, "critic_own_game_share", 0.10)))
		want = max(1, int(round(nk2_games * share / max(1e-6, 1.0 - share))))
		with self.lock:
			games, self.finished = self.finished[:want], self.finished[want:]
		cap = rows_a_game
		rng = np.random.default_rng(self.version)
		own, capped = [], 0
		for per in CampaignLearner._mix_own_groups(self, games, seed=self.version):
			rows = sum(g["trained"] for g in per)
			if rows > cap:
				capped += 1
				keep = []
				for i in rng.permutation(len(per)):
					if sum(g["trained"] for g in keep) + per[i]["trained"] > cap:
						continue
					keep.append(per[i])
				per = keep
			own += per
		own_rows = sum(g["trained"] for g in own)
		line = f"G {nk2_games:.1f} NK2 games' worth ({nk2_rows} rows, {rows_a_game:.0f} a game; {touched} games touched), own {len(games)} games of {want} wanted at share {share:.2f} ({own_rows} rows, {capped} capped at {cap:.0f} a game); our games' weight share {own_rows / max(1, own_rows + nk2_rows):.3f}"
		return own, line

	def _mix_readings(self, metrics):
		"""(stage critic_mix) the held-outs' seven-output unexplained against their baselines (the first update's reading,
		taken before its steps: the critic as it stood), and the hold rule (e5, 2026-11-23 21:28): the NK2 held-out 0.02
		over its baseline halves our games' share; a second crossing stops the stage. The baselines are kept in the
		checkpoint; a preset's own held-out gets its baseline at its first reading."""
		base = self.mix_baselines = getattr(self, "mix_baselines", {})
		nk2 = metrics.get("critic_unexplained_pool_heldout", float("nan"))
		shifts = [float(v) for v in str(getattr(self.config, "mix_readings_shift", "") or "").split(",") if v.strip()]
		if shifts and nk2 == nk2:  # (config.mix_readings_shift, dry runs only: made-up readings for the hold rule, one a reading of this process)
			i = self.mix_shift_index = getattr(self, "mix_shift_index", 0)
			self.mix_shift_index = i + 1
			if i < len(shifts):
				nk2 = nk2 + shifts[i]
				print(f"campaign: DRY RUN: the NK2 held-out's reading shifted by {shifts[i]:+.3f} (config.mix_readings_shift, reading {i})", flush=True)
		if "nk2" not in base and nk2 == nk2:
			base["nk2"] = nk2
		daily = metrics.get("critic_unexplained_pool_heldout_daily", float("nan"))
		if "nk2_daily" not in base and daily == daily:
			base["nk2_daily"] = daily
		parts = [f"NK2 held-out {nk2:.4f} (baseline {base.get('nk2', float('nan')):.4f}, {nk2 - base.get('nk2', float('nan')):+.4f})" if nk2 == nk2 else "NK2 held-out not read this update (critic_heldout_old_every): the hold rule not judged",
			f"NK2 daily held-out {daily:.4f} (baseline {base.get('nk2_daily', float('nan')):.4f}, {daily - base.get('nk2_daily', float('nan')):+.4f}; a reading, not the rule's)"]
		for key, value in sorted((k[len("critic_unexplained_pool_heldout_own_"):], v) for k, v in metrics.items() if k.startswith("critic_unexplained_pool_heldout_own_") and not k.endswith("_ema")):
			if f"own_{key}" not in base and value == value:
				base[f"own_{key}"] = value
			parts.append(f"own held-out {key} {value:.4f} (baseline {base.get(f'own_{key}', float('nan')):.4f}, {value - base.get(f'own_{key}', float('nan')):+.4f})")
		if nk2 == nk2:
			self.joint_last_nk2 = nk2
		if getattr(self, "critic_ema", None) is not None:  # (joint_mix: the running average's readings beside the walker's, e5 10:26)
			ema_nk2 = metrics.get("critic_unexplained_pool_heldout_ema", float("nan"))
			if ema_nk2 == ema_nk2:
				parts.append(f"the running average's NK2 held-out {ema_nk2:.4f} ({ema_nk2 - base.get('nk2', float('nan')):+.4f})")
			for key, value in sorted((k[len("critic_unexplained_pool_heldout_own_"):-len("_ema")], v) for k, v in metrics.items() if k.startswith("critic_unexplained_pool_heldout_own_") and k.endswith("_ema")):
				parts.append(f"the running average's own held-out {key} {value:.4f} ({value - base.get(f'own_{key}', float('nan')):+.4f})")
				if key != "rolling" and value == value and value > base.get(f"own_{key}", float("inf")) + 0.05:
					self.joint_ema_alerts = int(getattr(self, "joint_ema_alerts", 0)) + 1
					if self.joint_ema_alerts >= 2:
						parts.append(f"ALERT: the running average's own held-out {key} over its baseline + 0.05 on {self.joint_ema_alerts} reads")
		crossings = self.mix_crossings = getattr(self, "mix_crossings", 0)
		share = float(getattr(self, "own_share_now", getattr(self.config, "critic_own_game_share", 0.10)))
		if nk2 == nk2 and nk2 > base.get("nk2", float("inf")) + 0.02 + 0.02 * crossings:
			self.mix_crossings = crossings + 1
			if self.mix_crossings >= 2 and getattr(self.config, "stage", "joint") == "joint_mix":  # (joint_mix, e5 for the user 2026-11-24: the rise stops and the share freezes; the policy keeps training)
				self.joint_share_frozen = True
				parts.append(f"HOLD: the NK2 held-out crossed its hold line a second time: our games' share FROZEN at {share:.3f} (no more rises)")
			elif self.mix_crossings >= 2:
				print("campaign: stage critic_mix: " + "; ".join(parts) + f": the NK2 held-out crossed its hold line a second time: the stage stops", flush=True)
				raise SystemExit("campaign: stage critic_mix: the hold rule's second crossing (the NK2 held-out over its baseline)")
			else:
				self.own_share_now = share / 2
				parts.append(f"HOLD: the NK2 held-out over its baseline + 0.02: our games' share halved to {self.own_share_now:.3f}")
		from .scorer import critic_hash

		if not getattr(self, "mix_buffers_shown", False):  # (GATE: both models' floors after the stage's first update)
			self.mix_buffers_shown = True
			CampaignLearner._served_buffers_line(self, f"after stage critic_mix's first update (version {self.version + 1})")
		print("campaign: stage critic_mix readings: " + "; ".join(parts) + f"; share {float(getattr(self, 'own_share_now', share)):.3f}, hold crossings {self.mix_crossings}; the critic's hash before the update {getattr(self, 'mix_hash_before', None)}, after {critic_hash(self.critic)}", flush=True)
		for k, v in base.items():
			self.writer.add_scalar(f"critic_mix/baseline_{k}", v, self.version)
		self.writer.add_scalar("critic_mix/own_share", float(getattr(self, "own_share_now", share)), self.version)

	def _policy_frozen_check(self):
		"""(stage critic_mix) the served policy must not move: its whole state's hash, taken at the first update, asserted at
		every later one."""
		from . import heads_only

		names = [n for n, _ in self.model.named_parameters()]
		h = heads_only.tensors_hash(self.model.state_dict(), names)
		first = getattr(self, "mix_policy_hash", None)
		if first is None:
			self.mix_policy_hash = h
			print(f"campaign: stage critic_mix: the frozen policy's hash {h} ({len(names)} tensors)", flush=True)
		elif h != first:
			raise SystemExit(f"campaign: stage critic_mix: the frozen policy moved (hash {h} against {first})")

	def _served_model(self):
		"""A fresh CPU model loaded from the policy's state, as an inference server loads it (GATE R's, the buffers' line)."""
		from .model import build_model

		fresh = build_model(self.kwargs)
		mark_resets_done(fresh)
		fresh.load_state_dict({k: v.detach().cpu() for k, v in self.model.state_dict().items()})
		return fresh.eval()

	def _served_buffers_line(self, when):
		"""(e5 for the user, 2026-11-23 15:28) every config-sourced and non-float buffer of the served model's features, the stock
		floor first, beside config's; the switches on."""
		try:
			from .model import SWITCHES

			f = self._served_model().features
			bufs = {n: b for n, b in f.named_buffers() if b.numel() == 1}
			order = sorted(bufs, key=lambda n: (n != "phi_stock_floor", n))
			on = [n for n, v in zip(SWITCHES, f.switches.tolist()) if v] if hasattr(f, "switches") else []
			critic_floor = getattr(getattr(getattr(getattr(self, "critic", None), "body", None), "features", None), "phi_stock_floor", None)
			critic_part = f"; the critic's stock floor {float(critic_floor):.4g}" if critic_floor is not None else ""
			print(f"campaign: the served model's buffers {when}: " + ", ".join(f"{n} {float(bufs[n]):.4g}" for n in order) + f"; config's stock floor {getattr(self.config, 'phi_stock_floor', float('nan'))}{critic_part}; switches on: {', '.join(on) or 'none'}", flush=True)
		except Exception as error:  # noqa: BLE001 (a reading)
			print(f"campaign: FAILURE: the served buffers' line ({type(error).__name__}: {str(error)[:200]})", flush=True)

	def _start_record_gate(self):
		"""GATE R (e5 for the user, 2026-11-23 15:28 / 21:30, a gate that cannot share the fault): the adopted arm's stored eval
		games (config.policy_start_record), our seat's every decision: its recorded log-probability (as that arm's server
		played it) against the chosen action's from a fresh model of the policy's state as it will be served (after the copy,
		every ramp and the preset). Stops the start above config.policy_start_record_max."""
		import glob
		import pickle

		from .scorer import s_rows_inputs
		from .train import chosen_logp, choices

		path = str(self.config.policy_start_record)
		rows = []
		for f in sorted(glob.glob(str(Path(path) / "records_v*" / "game_*.pkl"))):
			with open(f, "rb") as fh:
				g = pickle.load(fh)
			rows += [d for d in g["decisions"] if d.color == g["color"]]
		if not rows:
			raise SystemExit(f"GATE R failed: no stored decisions in {path}")
		model = self._served_model()
		recorded = np.array([d.logp for d in rows], dtype=np.float64)
		ours = []
		with torch.no_grad():
			for i in range(0, len(rows), 64):
				part = rows[i : i + 64]
				out = model(s_rows_inputs(part, torch.device("cpu")))
				ch = {k: torch.as_tensor(np.asarray(v)) for k, v in choices(part).items()}
				ours.append(chosen_logp(out, ch)[0].double().numpy())
		diff = np.abs(np.concatenate(ours) - recorded)
		worst = float(np.nanmax(diff)) if diff.size else float("nan")
		limit = float(getattr(self.config, "policy_start_record_max", 1e-5))
		ok = bool(np.isfinite(diff).all()) and worst <= limit
		print(f"GATE R (the adopted arm's record, {len(rows)} decisions of {path}): the served model's chosen-action log-probability against the recorded: max |d| {worst:.2e}, median {float(np.median(diff)):.2e}, over {limit:g} on {int((diff > limit).sum())}: {'PASS' if ok else 'FAIL'}", flush=True)
		CampaignLearner._served_buffers_line(self, "at GATE R")
		if not ok:
			raise SystemExit(f"GATE R failed: max |d logp| {worst:.3g} against the record (limit {limit:g})")

	def _policy_probe(self, start=False):
		"""(e5 for the user, 2026-11-23 13:0x: "is the policy moving at all, and how fast", where the update's KL rounds to 0)
		the policy on a fixed probe, config.policy_preset_check's stored TURN decisions (P6's): start=True keeps the start
		policy's type and MOVE distributions; after each update progress/policy_shift_type and policy_shift_move (the mean
		total variation against the start's) and policy_shift_max_type_logp (the largest change of one type's
		log-probability where both are legal and its probability above 0.01 at the start or now). A reading: never the update's end."""
		try:
			if start:
				import glob
				import pickle

				from .scorer import s_rows_inputs

				path = str(getattr(self.config, "policy_preset_check", "") or "")
				if not path:
					return
				rows = []
				for f in sorted(glob.glob(str(Path(path) / "records_v*" / "game_*.pkl")))[:6]:
					rows += [d for d in pickle.load(open(f, "rb"))["decisions"] if d.kind == int(c.DecisionKind.TURN)][::8]
				self.probe_x = [s_rows_inputs(rows[i : i + 32], torch.device("cpu")) for i in range(0, min(len(rows), 256), 32)]
			if not getattr(self, "probe_x", None):
				return
			from .model import build_model

			model = getattr(self, "probe_model", None)
			if model is None:  # (a plain CPU model of its own, as an inference server builds one: the training model holds CUDA graphs no deepcopy takes, joint10p 14:0x)
				model = self.probe_model = build_model(self.kwargs)
				mark_resets_done(model)
				model.eval()
			model.load_state_dict({k: v.detach().cpu() for k, v in self.model.state_dict().items()})  # (the switches come with the state: synced at the load)
			outs = []
			with torch.no_grad():
				for x in self.probe_x:
					o = model(x)
					outs.append((o["type_logp"].detach(), o["move_logp"].reshape(o["move_logp"].shape[0], -1).detach()))
			if start:
				ref = self.out / "policy_probe_start.pt"  # (the run's TRUE start: kept over restarts)
				if ref.exists():
					self.probe_start = torch.load(ref, map_location="cpu", weights_only=False)
					print(f"campaign: the policy probe: {sum(o[0].shape[0] for o in outs)} stored decisions, the run's start outputs read from {ref.name}", flush=True)
				else:
					self.probe_start = outs
					torch.save(outs, ref)
					print(f"campaign: the policy probe: {sum(o[0].shape[0] for o in outs)} stored decisions, the start policy's outputs kept ({ref.name})", flush=True)
				return
			tv_t, tv_m, big = [], [], 0.0
			for (t0, m0), (t1, m1) in zip(self.probe_start, outs):
				p0, p1 = t0.exp().nan_to_num(0), t1.exp().nan_to_num(0)
				tv_t.append(0.5 * (p0 - p1).abs().sum(1))
				q0, q1 = m0.exp().nan_to_num(0), m1.exp().nan_to_num(0)
				has = q0.sum(1) > 0
				tv_m.append((0.5 * (q0 - q1).abs().sum(1))[has])
				both = torch.isfinite(t0) & torch.isfinite(t1) & ((p0 > 0.01) | (p1 > 0.01))  # (types a choice could take: a near-impossible type's log swings mean nothing)
				if both.any():
					big = max(big, float((t1 - t0)[both].abs().max()))
			vals = {"policy_shift_type": float(torch.cat(tv_t).mean()), "policy_shift_move": float(torch.cat(tv_m).mean()) if tv_m else float("nan"), "policy_shift_max_type_logp": big}
			for name, value in vals.items():
				if value == value:
					self.writer.add_scalar(f"progress/{name}", value, self.version)
			print(f"campaign policy probe (version {self.version}): the type distribution's mean TV from the start {vals['policy_shift_type']:.2e}, MOVE's {vals['policy_shift_move']:.2e}, the largest type log-probability change {vals['policy_shift_max_type_logp']:.2e}", flush=True)
		except Exception as error:  # noqa: BLE001 (a reading)
			print(f"campaign: FAILURE: the policy probe ({type(error).__name__}: {str(error)[:200]})", flush=True)

	def _preset_gate(self, config):
		"""GATE P6 (config.policy_preset_check: an eval folder's records): on its stored TURN decisions, the training model's
		forward (its preset from the state) against a fresh model loaded from its state as an inference server loads it
		(must equal: total variation 0) and against the same weights with every switch off, the bare prior (must differ);
		the type probabilities and the MOVE, BUILD, RECRUIT tables. A failure stops the start."""
		path = str(getattr(config, "policy_preset_check", "") or "")
		if not path:
			return
		import copy
		import glob
		import pickle

		from .model import SWITCHES, build_model
		from .scorer import s_rows_inputs

		rows = []
		for f in sorted(glob.glob(str(Path(path) / "records_v*" / "game_*.pkl")))[:6]:
			rows += [d for d in pickle.load(open(f, "rb"))["decisions"] if d.kind == int(c.DecisionKind.TURN)][::8]
		rows = rows[:256]
		if not rows:
			raise SystemExit(f"GATE P6: no stored decisions under {path}")
		model = copy.deepcopy(self.model).cpu().eval()
		fresh = build_model(self.kwargs)
		mark_resets_done(fresh)
		fresh.load_state_dict({k: v.detach().cpu() for k, v in self.model.state_dict().items()})
		fresh.eval()
		bare = copy.deepcopy(model)
		for name in SWITCHES:
			setattr(bare.features, f"{name}_on", False)
		keys = ("type_logp", "move_logp", "build_logp", "recruit_logp")
		tv = {"served": {k: 0.0 for k in keys}, "bare": {k: 0.0 for k in keys}}
		with torch.no_grad():
			for i in range(0, len(rows), 32):
				x = s_rows_inputs(rows[i : i + 32], torch.device("cpu"))
				a, b, z = model(x), fresh(x), bare(x)
				for k in keys:
					pa = a[k].reshape(a[k].shape[0], -1).exp().nan_to_num(0)
					for tag, o in (("served", b), ("bare", z)):
						po = o[k].reshape(o[k].shape[0], -1).exp().nan_to_num(0)
						tv[tag][k] = max(tv[tag][k], float((0.5 * (pa - po).abs().sum(1)).max()))
		ok = all(v == 0.0 for v in tv["served"].values()) and tv["bare"]["type_logp"] > 0
		print(f"GATE P6 ({len(rows)} stored decisions of {path}): the training forward against the served policy (a fresh model from its state): max total variation " + ", ".join(f"{k} {v:.2e}" for k, v in tv["served"].items()) + "; against the bare prior (every switch off): " + ", ".join(f"{k} {v:.3f}" for k, v in tv["bare"].items()) + f" -> {'PASS' if ok else 'FAIL'}", flush=True)
		if not ok:
			raise SystemExit("GATE P6 failed: the training forward and the served preset differ, or the preset does nothing")

	def _apply_preset(self, config):
		"""config.prior_preset (model.PRESETS): the start-policy switches set in the policy's state (CustomFeatures.switches:
		every served name and the training forward read them; e5 for the user, 2026-11-23 12:5x). Stage policy refuses to
		start without one: the bare prior is never trained or served by that line."""
		from .model import PRESETS, SWITCHES

		name = str(getattr(config, "prior_preset", "") or "")
		if not name:
			if as_policy(config):
				raise SystemExit("campaign: stage policy needs campaign.prior_preset (the bare prior is never trained or served by this line)")
			return
		if name not in PRESETS:
			raise SystemExit(f"campaign: campaign.prior_preset {name!r} is not one of {sorted(PRESETS)}")
		self.model.features.set_switches(PRESETS[name])
		on = [n for n in SWITCHES if getattr(self.model.features, f"{n}_on", False)]
		print(f"campaign: the start policy's preset {name}: {', '.join(on)} (the policy's state: served and trained alike)", flush=True)

	def _joint_setup(self, config):
		"""(stage joint_mix, the user 2026-11-24 10:2x: critic and policy both train) the critic's running average (scorer.Ema
		at config.critic_ema_decay over its parameters: the policy's credit reads it, e5 10:26), from the checkpoint's or
		the critic as it starts; the share's schedule's state."""
		self.critic_ema = None
		if getattr(config, "stage", "joint") != "joint_mix":
			return
		if getattr(self, "critic", None) is None:
			raise SystemExit("campaign: stage joint_mix needs campaign.critic_net")
		from .scorer import Ema

		saved = getattr(self, "joint_saved", None) or {}
		self.critic_ema = Ema(self.critic.named_parameters(), decay=float(getattr(config, "critic_ema_decay", 0.98)), state=saved.get("ema"))
		self.joint_share_frozen = bool(saved.get("share_frozen", False))
		self.joint_last_raise = int(saved.get("last_raise", 0))
		self.joint_ema_alerts = int(saved.get("ema_alerts", 0))
		if saved.get("last_nk2") is not None:  # (the NK2 held-out's last reading, the schedule's: read every critic_heldout_old_every updates, so a resume would judge the next step on nan and hold it, its raise lost for critic_own_share_every updates; the Mac rehearsal of 2026-11-25 21:28)
			self.joint_last_nk2 = float(saved["last_nk2"])
		self.joint_stash_groups = []  # ([per-game groups], ...): our games kept for the critic's next update (not across a restart)
		if self.policy_updates == 0 and not saved.get("ema"):  # (the stage's start: the critic's Adam fresh, the user's "kill the optimizer and train both togather")
			from .critic import critic_optimizer

			self.critic_optimizer = critic_optimizer(self.critic, config)
			print("campaign: stage joint_mix: the critic's optimizer fresh at the stage's start", flush=True)
		print(f"campaign: stage joint_mix: the critic's running average at decay {self.critic_ema.decay} ({'from the checkpoint' if saved.get('ema') else 'from the critic as it starts'}); our games' share {float(getattr(self, 'own_share_now', getattr(config, 'critic_own_game_share', 0.10))):.3f}"
			+ (" FROZEN" if self.joint_share_frozen else f", +{getattr(config, 'critic_own_share_step', 0.05)} every {getattr(config, 'critic_own_share_every', 100)} policy updates while the NK2 held-out is under its baseline + 0.02, at most {getattr(config, 'critic_own_share_max', 0.50)}"), flush=True)

	def _joint_state(self):
		return {"ema": self.critic_ema.state(), "share_frozen": bool(getattr(self, "joint_share_frozen", False)), "last_raise": int(getattr(self, "joint_last_raise", 0)), "ema_alerts": int(getattr(self, "joint_ema_alerts", 0)), "last_nk2": float(getattr(self, "joint_last_nk2", float("nan")))}

	def _credit_critic(self):
		"""(joint_mix) the critic's running average in place for the policy's credit (day starts, the update's baselines);
		the critic as it is otherwise."""
		import contextlib

		ema = getattr(self, "critic_ema", None)
		return ema.applied() if ema is not None else contextlib.nullcontext()

	def _joint_step(self, epoch):
		"""(stage joint_mix) the policy's update on its games (as stage policy: heads only, its critic frozen inside it, the
		running average its credit), which keeps a share of those games for the critic; then the critic's update on the NK2
		take and them (as critic_mix) when the take is in. The share's schedule after the policy's update."""
		CampaignLearner._joint_memory_line(self, "before the policy's update", empty=True)
		if self.ready() and os.environ.get("ALPHA_PROFILE_UPDATE") and not getattr(self, "_profiled", False):  # (e5 17:03: one policy update under cProfile, the top entries to the file named)
			import cProfile
			import pstats

			self._profiled = True
			prof = cProfile.Profile()
			with CampaignLearner._yield_flag(self):
				ran = prof.runcall(CampaignLearner._step, self, epoch, half="policy")
			with open(os.environ["ALPHA_PROFILE_UPDATE"], "w") as out:
				for key in ("cumulative", "tottime"):
					pstats.Stats(prof, stream=out).sort_stats(key).print_stats(40)
			print(f"campaign: the policy update profiled (cProfile) into {os.environ['ALPHA_PROFILE_UPDATE']}", flush=True)
		elif self.ready():  # (the update's games are in: the server gives way while its steps run, ALPHA_INFERENCE_YIELD_FILE)
			with CampaignLearner._yield_flag(self):
				ran = CampaignLearner._step(self, epoch, half="policy")
		else:
			ran = CampaignLearner._step(self, epoch, half="policy")
		if ran:
			CampaignLearner._joint_memory_line(self, "after the policy's update")
			CampaignLearner._joint_schedule(self)
		if getattr(self, "joint_stash_groups", None) and CampaignLearner.critic_ready(self) and not getattr(self.config, "joint_critic_off", False):
			CampaignLearner._joint_release_policy_graphs(self)
			CampaignLearner._joint_memory_line(self, "before the critic's update")
			with CampaignLearner._yield_flag(self, reuse=True):  # (the policy update's choice: one version, one arm)
				critic_ran = CampaignLearner._critic_step(self, epoch)
			if critic_ran:
				CampaignLearner._joint_memory_line(self, "after the critic's update")
			CampaignLearner._joint_release_critic_graphs(self)
			release_pinned(getattr(self, "device", None))  # (boundary: the critic's pool staging, before the next policy update)
		return ran

	def _yield_flag(self, reuse=False):
		"""(e5 2026-11-24 16:20) the inference server's yield file present while this block runs (an update's work), when
		ALPHA_INFERENCE_YIELD_FILE names one; nothing otherwise."""
		import contextlib

		path = os.environ.get("ALPHA_INFERENCE_YIELD_FILE", "")
		every = int(os.environ.get("ALPHA_INFERENCE_YIELD_EVERY", "1") or 1)  # (e5 17:03: 2 = the flag on every second update only, a measurement: odd against even)
		if not reuse:
			self._yield_on = bool(path) and (every <= 1 or self.version % every == 0)
		if not getattr(self, "_yield_on", False):
			path = ""

		@contextlib.contextmanager
		def flag():
			if not path:
				yield
				return
			try:
				Path(path).touch()
				yield
			finally:
				Path(path).unlink(missing_ok=True)

		return flag()

	def _joint_memory_line(self, when, empty=False):
		"""(joint_mix, e5 2026-11-24 12:00) the card's memory at a hand-over between the two updates: this process's
		allocated and reserved (the default pool and the graphs' private pools together) and the card's free; empty: the
		cache given back first."""
		if getattr(getattr(self, "device", None), "type", None) != "cuda":
			return
		try:
			if empty:
				import gc

				gc.collect()
				torch.cuda.empty_cache()
			free, total = torch.cuda.mem_get_info()
			print(f"campaign: stage joint_mix memory {when}: allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB, reserved {torch.cuda.memory_reserved() / 2**30:.2f} GiB, the card free {free / 2**30:.2f} of {total / 2**30:.2f} GiB", flush=True)
			if os.environ.get("ALPHA_CARD_CENSUS") and when == "before the policy's update":  # (the card leak, 2026-11-24: once a cycle)
				card_census()
		except Exception as error:  # noqa: BLE001 (a reading)
			print(f"campaign: FAILURE: the joint_mix memory line ({type(error).__name__}: {str(error)[:120]})", flush=True)

	def _joint_release_policy_graphs(self):
		"""(joint_mix) the policy update's recorded CUDA graphs let go before the critic's update (its next update records
		them again): both halves' graphs together are over cuda_memory_fraction's cap (joint10m's first critic update,
		2026-11-24 11:57: out of memory, 14.19 GiB of 22.06 in the graphs' private pools); each alone fits as in stages 2 and 3."""
		names = [n for n in list(self.model.__dict__) if n == "_graphs" or n == "_nkp_graph" or n.startswith("_step_graph")]
		if not names or getattr(getattr(self, "device", None), "type", None) != "cuda":
			return
		with self.model_lock:
			torch.cuda.synchronize()
			for n in names:
				self.model.__dict__.pop(n, None)
			import gc

			gc.collect()
			torch.cuda.empty_cache()
		print(f"campaign: stage joint_mix: the policy's graphs released before the critic's update ({', '.join(names)}); the card's reserve now {torch.cuda.memory_reserved() / 2**30:.2f} GiB", flush=True)

	def _joint_release_critic_graphs(self):
		"""(joint_mix, e5 2026-11-24 17:18) the critic's read graphs (train.read_graphs: kept on every critic module that
		holds them) let go after its update, as the policy's are before it: kept, their ~6 GiB of private pools sat beside
		the policy's every-slot step graph (v1924, v1925: 21.8-22.0 GiB reserved of the 22.29 cap); its next update
		records them again (forward only, no gradient)."""
		if getattr(getattr(self, "device", None), "type", None) != "cuda":
			return
		holders = [m for m in {id(m): m for m in (getattr(self, "critic", None), getattr(self, "critic_ema", None), getattr(self, "credit_critic", None)) if m is not None}.values() if "_read_graphs" in m.__dict__]
		if not holders:
			return
		torch.cuda.synchronize()
		for m in holders:
			m.__dict__.pop("_read_graphs", None)
		import gc

		gc.collect()
		torch.cuda.empty_cache()
		print(f"campaign: stage joint_mix: the critic's read graphs released after its update ({len(holders)} holder{'s' if len(holders) > 1 else ''}); the card's reserve now {torch.cuda.memory_reserved() / 2**30:.2f} GiB", flush=True)

	def _joint_schedule(self):
		"""Our games' share +critic_own_share_step every critic_own_share_every policy updates while the NK2 held-out's last
		reading is under its baseline + 0.02, at most critic_own_share_max (e5 for the user, 2026-11-24 10:23); none once
		frozen (the hold rule's second crossing)."""
		every = int(getattr(self.config, "critic_own_share_every", 100) or 0)
		if every <= 0 or getattr(self, "joint_share_frozen", False) or self.policy_updates - int(getattr(self, "joint_last_raise", 0)) < every:
			return
		share = float(getattr(self, "own_share_now", getattr(self.config, "critic_own_game_share", 0.10)))
		last, base = getattr(self, "joint_last_nk2", float("nan")), getattr(self, "mix_baselines", {}).get("nk2", float("nan"))
		if last != last or base != base:  # (e5 2026-11-25 21:45: no reading yet, after a resume: the step waits for the first update that has one, the interval not spent)
			if not getattr(self, "joint_step_waiting", False):
				self.joint_step_waiting = True
				print(f"campaign: stage joint_mix: the share step is due, not judged: no NK2 held-out reading yet (policy update {self.policy_updates}; our games' share {share:.3f})", flush=True)
			return
		self.joint_step_waiting = False
		self.joint_last_raise = self.policy_updates
		top = float(getattr(self.config, "critic_own_share_max", 0.50))
		if last == last and base == base and last < base + 0.02 and share < top:
			self.own_share_now = min(top, share + float(getattr(self.config, "critic_own_share_step", 0.05)))
			print(f"campaign: stage joint_mix: our games' share {share:.3f} -> {self.own_share_now:.3f} (policy update {self.policy_updates}; the NK2 held-out {last:.4f} under its baseline {base:.4f} + 0.02)", flush=True)
		else:
			print(f"campaign: stage joint_mix: our games' share held at {share:.3f} (policy update {self.policy_updates}; the NK2 held-out {last:.4f}, its baseline {base:.4f}, at most {top})", flush=True)

	def _joint_stash(self, played):
		"""(joint_mix) of this update's games (inputs restored, decisions usable): the own held-outs first (the start
		policy's first critic_own_heldout_games games under the preset's key; "rolling", the same number renewed every
		critic_own_heldout_roll_every policy updates), then the critic's own games (_mix_want's number, the oldest first),
		each game's groups kept for its next update."""
		import pickle

		from .critic_store import assemble, game_groups

		rng = np.random.default_rng(self.version)
		k = int(getattr(self.config, "critic_own_heldout_games", 12))
		heldouts = self.own_heldouts = getattr(self, "own_heldouts", {})
		rest = list(played)
		roll = int(getattr(self.config, "critic_own_heldout_roll_every", 100) or 0)
		keys = [str(getattr(self.config, "prior_preset", "") or "none")]
		if roll > 0:
			keys.append("rolling")
		for key in keys:
			due = (key != "rolling" and key not in heldouts) or (key == "rolling" and self.policy_updates > 0 and self.policy_updates % roll == 0 and heldouts.get(key, {}).get("at") != self.policy_updates)  # (the rolling one first at the first renewal: the first update's games go to the critic)
			if not due:
				continue
			games, rest = rest[:k], rest[k:]
			groups = [g for i, game in enumerate(games) for g in game_groups(game, f"held{self.version}-{key}-{i}", self.config, self.empire, rng=rng)]
			heldouts[key] = {"groups": groups, "games": len(games), "at": self.policy_updates}
			getattr(self, "mix_baselines", {}).pop(f"own_{key}", None)  # (new games, a new baseline: its first reading)
			with open(self.out / f"own_heldout_{key}.pkl", "wb") as f:
				pickle.dump(heldouts[key], f, protocol=pickle.HIGHEST_PROTOCOL)
			print(f"campaign: stage joint_mix: the own held-out {key}: {len(games)} games, {len(groups)} groups, {sum(g['trained'] for g in groups)} rows (policy update {self.policy_updates}); the critic never trains on them", flush=True)
		self.own_heldout_batches = {p: assemble(h["groups"], rng=np.random.default_rng(0)) for p, h in heldouts.items() if h["groups"]}
		want = CampaignLearner._mix_want(self)
		stash = self.joint_stash_groups = getattr(self, "joint_stash_groups", [])
		for i, game in enumerate(rest[:want]):
			stash.append(game_groups(game, f"own{self.version}-{i}", self.config, self.empire, rng=rng))
		del stash[: max(0, len(stash) - 4 * max(1, want))]  # (the critic behind: the oldest dropped, never more than four updates' worth)

	def _joint_own_take(self, nk2_groups):
		"""(joint_mix) the kept games' groups for this critic update, each game's trained rows capped at the NK2 take's mean
		a game (as _mix_own_take); returns (groups, line)."""
		touched = len({g["game"] for g in nk2_groups})
		nk2_rows = sum(g["trained"] for g in nk2_groups)
		with self.nk2_stream.lock:
			groups_a_game = float(np.mean(self.nk2_stream.group_counts)) if self.nk2_stream.group_counts else 1.0
		rows_a_game = groups_a_game * nk2_rows / max(1, len(nk2_groups))
		nk2_games = nk2_rows / max(1e-6, rows_a_game)
		share = float(getattr(self, "own_share_now", getattr(self.config, "critic_own_game_share", 0.10)))
		want = max(1, int(round(nk2_games * share / max(1e-6, 1.0 - share))))
		cut = bool(getattr(self, "own_first_cut", False))  # (config.critic_own_first: the NK2 take was cut to our kept games' share, so all of them)
		stash = self.joint_stash_groups
		if cut:
			want = max(want, len(stash))
		games, self.joint_stash_groups = stash[:want], stash[want:]
		rng = np.random.default_rng(self.version)
		own, capped = [], 0
		for per in games:
			if sum(g["trained"] for g in per) > rows_a_game:
				capped += 1
				keep = []
				for i in rng.permutation(len(per)):
					if sum(g["trained"] for g in keep) + per[i]["trained"] <= rows_a_game:
						keep.append(per[i])
				per = keep
			own += per
		line = f"G {nk2_games:.1f} NK2 games' worth ({nk2_rows} rows, {rows_a_game:.0f} a game; {touched} games touched), own {len(games)} games of {want} wanted at share {share:.2f} ({sum(g['trained'] for g in own)} rows, {capped} capped; {len(self.joint_stash_groups)} games kept for later)"
		if getattr(self.config, "critic_own_first", False):
			line += f"; own first: the share wanted {share:.2f}, NK2 rows {nk2_rows} taken of nk2_rows {int(self.config.nk2_rows)} ({'cut' if cut else 'not cut'}), the share by games taken {len(games) / max(1e-6, len(games) + nk2_games):.3f}"
		return own, line

	def _aux_readings(self, metrics):
		"""(config.aux_head) the auxiliary head's line and charts (aux/*): each output's explained variance before this
		update's steps (a held-out reading: the head had not seen these rows) and the label's mean, over every answered row
		of ours and by action type."""
		if "aux_ev_creatures_all" not in metrics:
			return
		from .aux_head import AUX_NAMES

		groups = ("all", "hire", "recruit", "multi", "exchange", "move", "build", "end")
		cell = lambda name, g: f"{metrics.get(f'aux_ev_{name}_{g}', float('nan')):+.3f}/{metrics.get(f'aux_mean_{name}_{g}', float('nan')):+.3f}" if name != "nocreatures" else f"{metrics.get(f'aux_ev_{name}_{g}', float('nan')):+.3f}"  # noqa: E731
		print(f"campaign aux head (version {self.version + 1}; explained variance before the steps / the label's mean): " + "; ".join(f"{g} ({metrics.get(f'aux_rows_{g}', 0)} rows) " + " ".join(f"{n} {cell(n, g)}" for n in AUX_NAMES + ("nocreatures",)) for g in groups), flush=True)
		writer = getattr(self, "writer", None)
		if writer is not None:
			for g in groups:
				for n in AUX_NAMES + ("nocreatures",):
					value = metrics.get(f"aux_ev_{n}_{g}", float("nan"))
					if value == value:
						writer.add_scalar(f"aux/ev_{n}_{g}", value, self.version + 1)
					mean = metrics.get(f"aux_mean_{n}_{g}", float("nan"))
					if n != "nocreatures" and mean == mean:
						writer.add_scalar(f"aux/mean_{n}_{g}", mean, self.version + 1)

	def _aux_setup(self, config):
		"""config.aux_head: the auxiliary head's own Adam (model.aux_optimizer: train.ppo_update steps it beside the policy's,
		parameter_groups leaves the head out of the policy's), its state from the checkpoint when it has one."""
		self.model.aux_optimizer = None
		if not getattr(config, "aux_head", False) or not hasattr(self.model, "aux_head"):
			return
		params = list(self.model.aux_head.parameters())
		for p in params:
			p.requires_grad_(True)
		self.model.aux_optimizer = torch.optim.Adam(params, lr=float(getattr(config, "aux_lr", 3e-5)))
		saved = getattr(self, "aux_optimizer_state", None)
		if saved:
			self.model.aux_optimizer.load_state_dict(saved)
		print(f"campaign: the auxiliary head: {len(params)} tensors, {sum(p.numel() for p in params)} parameters, its own Adam at {getattr(config, 'aux_lr', 3e-5)}" + (" (its state restored)" if saved else " (fresh)"), flush=True)

	def _freeze_heads_only(self, config):
		"""config.policy_heads_only in stage "policy": the frozen set's requires_grad off on the model just built, before its
		optimizer is made (heads_only.freeze); self.heads_only its sizes, or None."""
		self.heads_only = None
		if getattr(config, "policy_heads_only", False):
			if not as_policy(config) or not getattr(config, "policy_body_from_critic", False):
				raise SystemExit("campaign.policy_heads_only needs campaign.stage 'policy' and campaign.policy_body_from_critic")
			from . import heads_only

			names = [n for n, _ in self.model.named_parameters()]
			asked = [n.strip() for n in str(getattr(config, "policy_train_extra", "") or "").split(",") if n.strip()]
			keep = tuple(n for n in names if any(n == a or (a.endswith(".") and n.startswith(a)) for a in asked))  # ("name." : every parameter under it)
			unknown = [a for a in asked if not any(n == a or (a.endswith(".") and n.startswith(a)) for n in names)]
			if unknown:
				raise SystemExit(f"campaign.policy_train_extra names no parameter: {unknown}")
			self.heads_only = heads_only.freeze(self.model, keep)
			self.heads_only_keep = keep
			trained = [n for n, p in self.model.named_parameters() if p.requires_grad]
			print(f"campaign: stage policy heads-only: trained {len(trained)} tensors ({sum(p.numel() for p in self.model.parameters() if p.requires_grad)} parameters), the extra {list(keep)}; frozen {self.heads_only[0]} tensors", flush=True)

	def loss_shares(self):
		"""Each term's share of the shared layers' gradient: the teacher's by how good we are (teacher_share), the rest
		policy : value : foresight 4 : 3 : 1."""
		teacher = getattr(self, "teacher_share", None) if getattr(self, "teacher_share", None) is not None else min(TEACHER_SHARE_MAX, self.teacher_weight / (1.0 + self.teacher_weight))
		if not getattr(self.config, "nk2_teacher", True):
			teacher = 0.0
		rest = 1.0 - teacher
		if getattr(self, "critic", None) is not None and not getattr(self.config, "link_balanced", True):  # (the link a reading: policy : foresight 7 : 1)
			return {"policy": rest * 7 / 8, "link": 0.0, "value": 0.0, "teacher": teacher, "foresight": rest / 8}
		if getattr(self, "critic", None) is not None:  # (the value's terms are off: the link takes its share)
			return {"policy": rest * 4 / 8, "link": rest * 3 / 8, "value": 0.0, "teacher": teacher, "foresight": rest / 8}
		return {"policy": rest * 4 / 8, "value": rest * 3 / 8, "teacher": teacher, "foresight": rest / 8}

	def loss_weights(self):
		"""The terms' weights for the next update (ppo_update's loss_weights and teacher_weight): the loss shares' (their
		start: as without them, the teacher at its weight), else the teacher's weight alone; kl_teacher the teacher's share
		against the policy's (the KL target's)."""
		taught = getattr(self.config, "nk2_teacher", True)  # (False: the teacher's loss off, config.nk2_teacher)
		if not getattr(self.config, "loss_shares", False):
			return {"value": 1.0, "foresight": 1.0, "teacher": self.teacher_weight if taught else 0.0}
		if getattr(self, "loss_scale", None) is None:
			self.loss_scale = {"log_norm": {}, "weight": {"value": 1.0, "teacher": self.teacher_weight, "foresight": 1.0}}
		if getattr(self, "critic", None) is not None:  # (the link's weight over campaign.link_weight: 1 to start, as it ran)
			self.loss_scale["weight"].setdefault("link", 1.0)
			if not getattr(self.config, "link_balanced", True):  # (held at 1 whatever a checkpoint saved: link_weight alone)
				self.loss_scale["weight"]["link"] = 1.0
		shares = self.loss_shares()
		if not taught:  # (the others' weights as they stand: the frozen ones, or the balancer's with the teacher's share 0)
			return {**self.loss_scale["weight"], "teacher": 0.0, "kl_teacher": 0.0}
		return {**self.loss_scale["weight"], "kl_teacher": shares["teacher"] / shares["policy"]}

	def _head_scale(self):
		"""ppo_update's head_scale (config.head_scale): the heads' running target variances and the weights' ramp; with
		head_scale_by "residual" also their running fresh excess, the slow variances that scale it, and how far the
		residual weights have ramped in (HEAD_SCALE_RAMP updates from the first)."""
		scale = {"var": getattr(self, "head_var", None), "ramp": min(1.0, getattr(self, "head_scale_updates", 0) / HEAD_SCALE_RAMP)}
		if getattr(self, "head_weights_frozen", None) is not None:  # (config.head_scale_freeze: the weights held)
			scale["frozen"] = self.head_weights_frozen
		if self.config.head_scale_by == "residual":
			scale.update(residual=self.head_residual, var_slow=self.head_var_slow, residual_ramp=min(1.0, self.head_residual_updates / HEAD_SCALE_RAMP))
		return scale

	def _calibrate_clips(self, metrics):
		"""(config.grad_clip_by_group) The update's steps' gradient norms (ppo_update's grad_norms) into the calibration
		until it holds grad_clip_calibration steps; then each group's clip is its median and the scale the total's
		(train.calibrated_clips), kept for the run (re-measured at a deploy only: no controller)."""
		norms = metrics.pop("grad_norms", None) or []
		if not self.config.grad_clip_by_group or self.grad_clips is not None:
			return
		self.clip_samples = self.clip_samples + [[float(x) for x in step] for step in norms]
		if len(self.clip_samples) >= self.config.grad_clip_calibration:
			self.grad_clips = {**calibrated_clips(self.clip_samples, GRAD_GROUPS), "version": self.version}
			print(f"campaign: the gradient clipped by group from the next update, at the medians of {len(self.clip_samples)} steps' norms: " + "  ".join(f"{name} {self.grad_clips[name]:.4g}" for name in GRAD_GROUPS) + f"; all then x {self.config.grad_clip} / {self.grad_clips['typical']:.4g} (the total's median)", flush=True)

	def gather_weight_now(self):
		"""GATHER's label weight for the update to come (config.nk2_gather_ramp): nk2_gather_weight x min(1, updates since
		the ramp's start / its length), the start this version at its first update; nk2_gather_weight itself without a
		ramp (or with no weight)."""
		target, ramp = self.config.nk2_gather_weight, getattr(self.config, "nk2_gather_ramp", 0)
		if ramp <= 0 or target <= 0:
			return target
		if self.gather_ramp_start is None:
			self.gather_ramp_start = self.version
			print(f"campaign: GATHER's label ramped from version {self.version}: {target} over {ramp} updates", flush=True)
		return target * min(1.0, (self.version + 1 - self.gather_ramp_start) / ramp)

	def valve_now(self):
		"""(s, k) for the update to come (config.value_valve, kl_valve; 1 for a valve off): the valves' state, started at the
		first update with one on from progress.csv's fresh readings (valve_reference), so a deploy during a jump does not
		take the jump for the level. With the value valve's controller off, s is config.value_shared's fixed scale
		(value_shared_now: 1 at value_shared 1)."""
		shared = value_shared_now(self.config, self.version)
		if not (getattr(self.config, "value_valve", False) or getattr(self.config, "kl_valve", False)):
			return shared, 1.0
		if self.valve is None:
			self.valve = valve_reference(fresh_readings(self.progress, keep=VALVE_HORIZON))
			if self.valve is not None:
				print(f"campaign: the value valves from version {self.version}: r_v's reference {self.valve['reference']:.5f} (the median of progress.csv's last {VALVE_HORIZON} fresh readings)", flush=True)
		if self.valve is None:
			return shared, 1.0
		return (self.valve["s"] if self.config.value_valve else shared), (self.valve["k"] if self.config.kl_valve else 1.0)

	def _valve_reading(self, reading):
		"""The update's fresh value loss into the valves, r_v after it (nan with the valves off) for the log row."""
		self._note_valve(reading)
		return self.valve["r"] if self.valve is not None else float("nan")

	def _note_valve(self, reading):
		"""An update's fresh value loss into the valves (valve_step); an error is a FAILURE line and the valves open."""
		if self.valve is None:
			return
		try:
			self.valve = valve_step(self.valve, reading)
		except Exception as error:
			print(f"campaign: FAILURE: the value valves failed ({type(error).__name__}: {str(error)[:200]}): open from here", flush=True)
			self.valve = None

	def _note_gradients(self, metrics):
		"""After an update: each term's gradient on the shared layers as it entered the loss (grad_shared_*: its norm at
		weight 1, grad_raw_*, times its weight) into metrics; with the loss shares, each term's log norm into its running
		mean and each weight a step toward the one that gives its term its share against the policy's (GradNorm's balance:
		weight = share / share_policy x norm_policy / norm over the running means), at most LOSS_SCALE_STEP times."""
		weights = self.loss_weights()
		scale = {"policy": 1.0, "entropy": 1.0, "value": weights["value"], "teacher": weights["teacher"], "foresight": weights["foresight"], "plan": weights["foresight"], "link": weights.get("link", 1.0)}
		for term, weight in scale.items():
			metrics[f"grad_shared_{term}"] = metrics.get(f"grad_raw_{term}", float("nan")) * weight
			for label in ("night_gain", "danger_gain"):
				metrics[f"push_{label}_{term}"] = -metrics.get(f"grad_raw_{label}_{term}", float("nan")) * weight
		metrics.update({f"loss_weight_{term}": weights[term] for term in ("value", "teacher", "foresight", "link") if term in weights}, teacher_share=self.loss_shares()["teacher"])
		if not getattr(self.config, "loss_shares", False):
			return
		state = self.loss_scale
		terms = loss_terms(self)
		for term in terms:
			norm = metrics.get(f"grad_raw_{term}", float("nan"))
			if np.isfinite(norm) and norm > 0:
				old = state["log_norm"].get(term)
				state["log_norm"][term] = math.log(norm) if old is None else LOSS_SCALE_MEMORY * old + (1 - LOSS_SCALE_MEMORY) * math.log(norm)
		shares, norms = self.loss_shares(), state["log_norm"]
		frozen = bool(self.config.loss_shares_freeze) and self.version >= self.config.loss_shares_freeze  # (step 3: measured, not moved)
		frozen = frozen or bool(getattr(self, "heads_only", None))  # (heads only: no shared layer to balance on; the weights held as they start)
		if terms == CRITIC_LOSS_TERMS:  # (the separate critic: steered by the last LOSS_SHARE_WINDOW updates' mean shares, bounded)
			step_by_mean_shares(self, metrics, terms, shares, state, frozen)
		elif "policy" in norms and not frozen:
			for term in terms[1:]:
				if term in norms and term in state["weight"]:
					target = shares[term] / shares["policy"] * math.exp(norms["policy"] - norms[term])
					weight = state["weight"][term]
					if term == "value":  # (a floor: between its share and VALUE_SHARE_CAP times it, the weight holds)
						target = float(np.clip(weight, target, VALUE_SHARE_CAP * target))
					state["weight"][term] = float(np.clip(np.clip(target, weight / LOSS_SCALE_STEP, weight * LOSS_SCALE_STEP), 1e-4, 1e6))
		now = {term: metrics.get(f"grad_shared_{term}", float("nan")) for term in terms}
		total = sum(v for v in now.values() if np.isfinite(v))  # (every term's: the link's share as a reading even when not balanced)
		link_note = ""
		if "link" in now and total > 0 and np.isfinite(now["link"]):  # (the link's share of the gradient, a reading: e5 re-sizes link_weight by its 5-update mean)
			seen = getattr(self, "link_share_history", None)
			seen = self.link_share_history = (seen or []) + [now["link"] / total]
			del seen[:-LOSS_SHARE_WINDOW]
			metrics["link_share"], metrics["link_share_mean"] = seen[-1], float(np.mean(seen))
			if getattr(self, "writer", None) is not None:
				self.writer.add_scalar("campaign/link_share_mean", metrics["link_share_mean"], self.version)
			link_note = f"  link share {seen[-1]:.3f}, mean of {len(seen)} {metrics['link_share_mean']:.3f}"
		print("campaign loss shares (target / this update's): " + "  ".join(f"{term} {shares[term]:.2f}/{now[term] / total if total > 0 and np.isfinite(now[term]) else float('nan'):.2f}" for term in terms) + "  weights next: " + "  ".join(f"{term} {state['weight'][term]:.3g}" for term in terms[1:] if term in state["weight"]) + (f" (frozen since v{self.config.loss_shares_freeze})" if frozen else "") + link_note, flush=True)

	# ---- evaluation ----

	def eval_due(self):
		if not self.config.eval_minutes or not self.config.eval_games or self.evaluating():
			return False
		if (self.out.parent / "drain").exists():  # (runtime/drain_restart.sh: the run restarts once its games end, an eval
			return False  # begun now would be cut there; the resumed run evaluates first, eval.csv's time past due)
		return self.last_eval is None or time.monotonic() - self.last_eval >= self.config.eval_minutes * 60

	def evaluating(self):
		return self.evaluation is not None and self.evaluation.is_alive()

	def evaluate(self, epoch):
		"""Games against Nullkiller2 (evaluate.py) with the models as they are now, pinned as "eval" on both servers so
		the updates that land meanwhile do not change them under the evaluation (2026-10-30). Training goes on."""
		with self.model_lock:
			version = self.version
			self.server.set_model("eval", version, self.model)
			self.battle.pin_eval()
			# The weights this eval scores (saved once it ended, they were the updates' since: the rollback to "v1288"
			# restored v1293's, 2026-11-06). _save: the lock is held
			self._save(self.out / f"checkpoint_{version:05d}.pt")
		try:
			row = evaluate.evaluate(self.config, self.server, self.battle, version=version, epoch=epoch, stop=self.stop, model="eval")
		finally:
			self.last_eval = time.monotonic()
		if row is None:  # (stopped with the run)
			return None
		if self.config.eval_size != evaluate.EVAL_SIZE:  # (another map size: its own file, the run's scores and teacher left alone)
			evaluate.log(row, self.out / f"eval_{self.config.eval_size}.csv", None)
			return row
		evaluate.log(row, self.out / "eval.csv", self.writer)
		score = evaluate.eval_score(row)  # (our own policy's: OWN's in a split evaluation)
		if self.config.teacher_mix == "score" and (self.teacher is not None or self.config.nk2_advice > 0) and np.isfinite(score):
			self.teacher_weight = teacher_weight_for(score)  # (config.teacher_mix: the teacher's share by our strength)
			self.teacher_share = teacher_share_for(score)  # (config.loss_shares: its share of the gradient)
			if getattr(self.config, "nk2_teacher", True):
				print(f"campaign: the teacher's weight {self.teacher_weight:.2f} (its share of the loss {self.teacher_weight / (1 + self.teacher_weight):.2f}) for an eval score of {score:.3f}", flush=True)
			else:  # (e5, 2026-11-19: the weight above read as live on the user's screen; loss_weights gives the teacher 0)
				print(f"campaign: the teacher's loss is OFF (campaign.nk2_teacher false: its weight in the loss 0); the score-based weight it would have, {self.teacher_weight:.2f}, is unused", flush=True)
		return row

	def start_eval(self, epoch):
		"""evaluate() in a thread of its own: training never waits for it (its error is raised by check())."""
		def run():
			try:
				self.evaluate(epoch)
			except BaseException as error:  # noqa: BLE001 (raised in the training thread)
				self.eval_error = error

		self.evaluation = threading.Thread(target=run, daemon=True, name="campaign-eval")
		self.evaluation.start()

	def check(self):
		"""Raises the background evaluation's error, if one failed."""
		if self.eval_error is not None:
			error, self.eval_error = self.eval_error, None
			raise error


def precomputed(future, game=None):
	"""The labeler's result (its Future, learner._game_done started it), or None: it failed (noted), or it does not match
	the game's usable decisions (game: checked when given)."""
	try:
		pre = future.result(timeout=300)
	except Exception as error:  # noqa: BLE001 (computed in the trainer's thread instead)
		print(f"campaign: a game's labels failed in the labeler ({str(error)[:200]}): computed here", flush=True)
		return None
	if pre is None or (game is not None and pre["n"] != len(game.decisions)):
		return None
	return pre


def privileged_rivals(game, fresh, first_row, empire=EmpireConfig(), rivals=None):
	"""The privileged critic's inputs (model_v2.PrivilegedCritic) for a game's fresh decisions, rows first_row.. of the
	update: for each, every other player alive as its day began (the ledger's snapshot opening the day) and that
	player's last fresh decision on a day before (its row; -1 none: before the day, so nothing in it follows this
	decision), and our true share's logit as the day began (labels.share_now, the change labels' anchor). {"rivals" [N, R]
	int64, "present" [N, R] (1: a rival alive in the game then), "share_logit" [N]}; R: model_v2.PRIVILEGED_RIVALS."""
	from .model_v2 import PRIVILEGED_RIVALS

	rivals = rivals or PRIVILEGED_RIVALS
	table, _, last, _ = tables(game, empire)
	kept = [d for d, keep in zip(game.decisions, fresh) if keep]
	days, rows = {}, {}
	for row, d in enumerate(kept, start=first_row):
		days.setdefault(d.color, []).append(d.day)
		rows.setdefault(d.color, []).append(row)
	ledger_days, living, anchors = sorted(game.ledgers), {}, {}

	def alive(day):  # (the colors in the game as the day began: its snapshot, else the latest before it)
		if day not in living:
			i = max(bisect.bisect_right(ledger_days, day) - 1, 0)
			snapshot = game.ledgers[ledger_days[i]] if ledger_days else {"players": []}
			living[day] = {COLORS[p["color"]] for p in snapshot["players"] if p.get("status", STATUS_INGAME) == STATUS_INGAME}
		return living[day]

	players = [color for color in COLORS if color in table]
	n = len(kept)
	out = {"rivals": np.full((n, rivals), -1, np.int64), "present": np.zeros((n, rivals), np.float32), "share_logit": np.zeros(n, np.float32)}
	for i, d in enumerate(kept):
		if (d.color, d.day) not in anchors:
			anchors[d.color, d.day] = share_logit(share_now(table, d.color, d.day, last))
		out["share_logit"][i] = anchors[d.color, d.day]
		now = alive(d.day)
		for slot, color in enumerate([other for other in players if other != d.color][:rivals]):
			if color not in now:
				continue
			out["present"][i, slot] = 1.0
			j = bisect.bisect_left(days.get(color, []), d.day) - 1  # (a player's decisions are in its order: days only grow)
			if j >= 0:
				out["rivals"][i, slot] = rows[color][j]
	return out


def label_source(game):
	"""What the labeler reads a game from: its spool file (the trainer keeps no inputs of a waiting game), else the game."""
	return getattr(game, "spool_path", None) or game


def strip_inputs(game):
	"""A waiting game's inputs out of the trainer's memory, when its spool file has them (restore_inputs takes them back
	when an update takes it): 9 waiting games held 1.16 GB of inputs (2026-11-01 17:20 CST, ~14 KB a decision), and the
	trainer grew from ~2 GB after each start to ~12 GB as up to ~30 waited."""
	if getattr(game, "spool_path", None):
		for d in game.decisions:
			d.inputs = None
		game.inputs_stripped = True


def restore_inputs(game):
	"""The game's inputs back from its spool file (strip_inputs); False when it cannot be read (noted)."""
	if not getattr(game, "inputs_stripped", False):
		return True
	try:
		with open(game.spool_path, "rb") as f:
			saved = pickle.load(f)[0]
	except Exception as error:  # noqa: BLE001
		print(f"campaign: FAILURE: a game's inputs not read back from {game.spool_path}: {str(error)[:200]}", flush=True)
		return False
	if len(saved.decisions) != len(game.decisions):
		print(f"campaign: FAILURE: {game.spool_path} has {len(saved.decisions)} decisions, the game {len(game.decisions)}", flush=True)
		return False
	for d, s in zip(game.decisions, saved.decisions):
		d.inputs = s.inputs
	game.inputs_stripped = False
	return True


def value_jump(readings, window=VALUE_JUMP_WINDOW, baseline=VALUE_JUMP_BASELINE, memory=VALUE_JUMP_MEMORY):
	"""How far the fresh value loss stands above its calm level (the value-loss guard): (ratio, now, level), now the
	median of the last `window` readings, level the lowest median of `baseline` readings in a row among the `memory`
	before them (the lowest: after a rollback the abandoned updates' readings are still in progress.csv and must not
	become the level; a median: one game's outcome can make a reading several times its neighbours'). nan with fewer
	than window + baseline readings or a level that is not above 0."""
	nan = float("nan")
	readings = [float(r) for r in readings if r == r]
	if len(readings) < window + baseline:
		return nan, nan, nan
	last, before = readings[-window:], readings[-window - memory : -window]
	level = min(float(np.median(before[i : i + baseline])) for i in range(len(before) - baseline + 1))
	now = float(np.median(last))
	return (now / level if level > 0 else nan), now, level


def fresh_readings(progress, keep=VALUE_JUMP_MEMORY + VALUE_JUMP_WINDOW, since=0):
	"""progress.csv's value_loss_fresh readings (the finite ones, the last `keep`): the value-loss guard's memory across
	a restart. Only the line the run is on: the rows after the last place the version went down in file order (a
	rollback's: before 2026-11-12 the abandoned line's rows were read as the guard's calm level and held the mixed line at
	v3261, deploy 68). since (config.value_jump_from): of those, only the rows of that version and later, the guard's
	memory after a hold somebody looked into and let go on. A file that cannot be read is no memory (the guard then waits
	for its own readings), never an error."""
	try:
		with open(progress, newline="") as f:
			rows = list(csv.DictReader(f))
		versions = [float(row.get("version") or 0) for row in rows]
		start = max((i for i in range(1, len(versions)) if versions[i] < versions[i - 1]), default=0)
		rows = [row for row in rows[start:] if not since or float(row.get("version") or 0) >= since]
		values = [row.get("value_loss_fresh") for row in rows]
		values = [float(v) for v in values if v not in (None, "", "nan")]
		return [v for v in values if np.isfinite(v)][-keep:]
	except Exception as error:
		print(f"campaign: FAILURE: the value-loss guard could not read {progress} ({type(error).__name__}: {str(error)[:120]}): it starts with no memory", flush=True)
		return []


def unspool(games):
	"""Removes the games' files from the learner's spool: trained on (in a saved checkpoint), or dropped on purpose."""
	for game in games:
		path = getattr(game, "spool_path", None)
		if path:
			Path(path).unlink(missing_ok=True)


def rss_gb():
	"""This process's resident memory (GB) on Linux; on macOS its physical footprint (battle_model.device.footprint_gb,
	e5 2026-11-30: the stage lines printed nothing on the Mac's run, and the Mac's budget is counted in footprint); else
	nan: the update's stages are logged with it (2026-10-30: the PC's main process grew 7 GB in 20 s around an update,
	and the memory guard stopped the run)."""
	try:
		with open("/proc/self/status") as status:
			return next(int(line.split()[1]) for line in status if line.startswith("VmRSS:")) / 2**20
	except (OSError, StopIteration):
		from battle_model.device import footprint_gb

		value = footprint_gb()
		return float("nan") if value is None else value


def pinned_gb():
	"""The CUDA caching host allocator's reserved pinned memory (GB), nan without CUDA: the stage lines' pinned figure (e5
	2026-11-26: the census read 2.0-2.66 GB pinned inside an update, 0-0.75 GB between)."""
	try:
		if torch.cuda.is_available():
			host = torch.cuda.host_memory_stats()
			return host.get("reserved_bytes.current", host.get("allocated_bytes.current", 0)) / 2**30
	except Exception:  # noqa: BLE001 (a reading)
		pass
	return float("nan")


def release_pinned(device):
	"""The cached pinned host blocks no tensor uses back to the system, at a phase boundary inside an update (e5
	2026-11-26: each phase's pinned staging (critic_day_starts' wire chunks, the prepass's and steps' decode, the critic's
	pool) stayed cached under the next phase's own, so an update's pinned set was their sum). Placement only: a tensor
	still in use keeps its block, the next pin allocates anew; what the update computes is unchanged
	(test_release_pinned.py). One function, one call per boundary: removed in one edit. True when it emptied."""
	if getattr(device, "type", None) == "cuda" and hasattr(torch._C, "_host_emptyCache"):
		torch._C._host_emptyCache()
		return True
	return False


SPELL_NAMES = ("summon_boat", "scuttle_boat", "visions", "view_earth", "disguise", "view_air", "fly", "water_walk", "dimension_door", "town_portal")


def cast_report(games):
	"""{spell or "move": (decisions, the mean rise of V7 from it to the player's next turn decision that day)} over the
	games' casts and moves (the recorded heads, as they played). Casting rose from 2% to 10% of joint5's turn decisions
	while the credit check priced casts above what followed them (campaign_credit/cast ~+4, 2026-10-31): a spell that
	only shows the map (View Air, View Earth, Visions) and lifts the heads would be credited for nothing."""
	rises = {}
	for game in games:
		ds, latest = game.decisions, {}
		following = [-1] * len(ds)
		for i in reversed(range(len(ds))):
			following[i] = latest.get((ds[i].color, ds[i].day), -1)
			if ds[i].kind == c.DecisionKind.TURN:
				latest[(ds[i].color, ds[i].day)] = i
		for i, d in enumerate(ds):
			if d.kind != c.DecisionKind.TURN or d.action_type not in (c.ActionType.CAST, c.ActionType.MOVE):
				continue
			what = SPELL_NAMES[d.index % c.N_ADVENTURE_SPELLS] if d.action_type == c.ActionType.CAST else "move"
			j = following[i]
			rises.setdefault(what, []).append(ds[j].value[-1] - d.value[-1] if j >= 0 else float("nan"))
	return {what: (len(v), float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")) for what, v in rises.items()}


def skill_picks(decisions):
	"""{skill: (times taken, times offered)} over the level-ups among the decisions: the user's worry (2026-10-28), that a
	7-day horizon takes Estates too often and Offence, Earth Magic or Wisdom (high-level spells weeks on) too rarely,
	which the end head is there to change."""
	ups = [d for d in decisions if d.kind == c.DecisionKind.LEVEL_UP and 0 <= d.index < c.N_OPTIONS]
	if not ups:
		return {}
	x, counts = decode_fields(ups, ("o_kind", "o_type")), {}  # (two fields, not every decision's 1.7 MB decoded)
	for b, d in enumerate(ups):
		skill = x["o_kind"][b] == c.OptionKind.SKILL
		for s in x["o_type"][b][skill]:
			if 0 <= s < len(SKILLS):
				counts.setdefault(SKILLS[s], [0, 0])[1] += 1
		if skill[d.index] and 0 <= x["o_type"][b, d.index] < len(SKILLS):
			counts[SKILLS[x["o_type"][b, d.index]]][0] += 1
	return {name: tuple(v) for name, v in counts.items()}


def day_starts(model, games, lock, batch=64):
	"""Per game, {(color, day): (decision index, shares [N_VALUE_OFFSETS], log growth [N_VALUE_OFFSETS], log of our value,
	V_end, the share prior 1 / players)}: the model as it is now at each player's first turn decision of each day, one
	forward pass a player-day. Its forecasts there grade the longer heads (labels.ladder_targets) and V_end
	(labels.end_targets)."""
	rows = []
	for g, game in enumerate(games):
		seen = set()
		for i, d in enumerate(game.decisions):
			if d.kind == c.DecisionKind.TURN and (d.color, d.day) not in seen:
				seen.add((d.color, d.day))
				rows.append((g, i))
	starts, device = [{} for _ in games], next(model.parameters()).device
	chunks = [rows[k : k + batch] for k in range(0, len(rows), batch)]
	# (decoded in threads ahead of the forward, as the update's batches are: ~2,700 day starts an update on the PC, 2.3 GB
	# of zlib in one thread was several seconds of the trainer's thread, 2026-10-30)
	for chunk, inputs in _prefetched(chunks, lambda rows_: decode_inputs([games[g].decisions[i] for g, i in rows_]), device):
		with lock, torch.no_grad():
			out = model(inputs)
		shares = out["value"].float().cpu().numpy()
		grown = ((2 * torch.sigmoid(out["growth_logit"]) - 1) * GROWTH_CAP).float().cpu().numpy()
		log_value = np.log(np.maximum(out["phi"].float().cpu().numpy(), PHI_FLOOR))
		end = torch.sigmoid(out["end_logit"]).float().cpu().numpy()
		prior = 1.0 / np.maximum(inputs["g_players"].float().cpu().numpy(), 2.0)
		for j, (g, i) in enumerate(chunk):
			d = games[g].decisions[i]
			starts[g][(d.color, d.day)] = (i, shares[j], grown[j], float(log_value[j]), float(end[j]), float(prior[j]))
	return starts


GPU_MODE_FILE = Path(__file__).resolve().parents[1] / "runtime" / "gpu_mode"


def busy_share(learner):
	"""This update's share of the wall time since the last update ended (the trainer busy on it), nan at the first."""
	last, started = getattr(learner, "_last_update_end", None), getattr(learner, "_step_started", None)
	now = time.monotonic()
	return (now - started) / max(now - last, 1e-6) if last is not None and started is not None else float("nan")


def gpu_mode(path=None):
	"""The GPU mode (the user, 2026-11-18): 80 when the file says "80", else 95 (missing, unreadable, anything else)."""
	try:
		return 80 if Path(path or GPU_MODE_FILE).read_text().strip() == "80" else 95
	except Exception:  # noqa: BLE001
		return 95


# TensorBoard's critic/ charts (e5 for the user, 2026-11-18: names that explain themselves): (chart, metric). "visible":
# the unprivileged head (critic.FreeHead), from what the policy can see; the privileged head's unprefixed. Losses: the
# whole pass's mean, beside the floor the targets' own entropy sets (loss - floor: what the head can still gain). The
# pool's unexplained on its held-out tenth only (its trained rows' reading is in the log line, not charted); _after: the
# held-out tenth again after the pass's steps
CRITIC_CHARTS = (
	# (the belly, the user's three charts on the daily held-out: B, R(B) of the outputs' unexplained shares, their flat mean)
	("poisson_parameter", "critic_poisson_parameter"), ("total_loss_heldout", "critic_total_loss_heldout"), ("total_loss_visible_heldout", "critic_total_loss_visible_heldout"),
	("all_days_heldout", "critic_all_days_heldout"), ("all_days_visible_heldout", "critic_all_days_visible_heldout"),
	("skill_beyond_obvious_heldout", "critic_skill_beyond_obvious_heldout"), ("skill_beyond_obvious_visible_heldout", "critic_skill_beyond_obvious_visible_heldout"),
	# (config.critic_days: the daily heads' fixed ruler on the stream's rows and the daily held-out, the latter's unexplained)
	("fixed_daily_pool", "critic_fixed_daily_pool_mean"), ("fixed_daily_visible_pool", "critic_fixed_daily_visible_pool_mean"),
	("fixed_daily_pool_heldout_daily", "critic_fixed_daily_pool_heldout_daily"), ("unexplained_pool_heldout_daily", "critic_unexplained_pool_heldout_daily"),
	("unexplained_own", "critic_unexplained_own"), ("unexplained_own_med5", "critic_unexplained_own_med5"), ("unexplained_pool_heldout", "critic_unexplained_pool_heldout"),
	("unexplained_pool_heldout_after", "critic_unexplained_pool_heldout_after"),
	("unexplained_visible_own", "critic_unexplained_visible_own"), ("unexplained_visible_pool_heldout", "critic_unexplained_visible_pool_heldout"),
	# (the critic's loss: each head's cross-entropy less its targets' own entropy, 0 a perfect critic (train.critic_loss);
	# ours: the pass's mean, the held-out tenth's before the steps)
	("loss_own", "critic_loss_own_mean"), ("loss_pool_heldout", "critic_loss_pool_heldout"),
	("loss_pool", "critic_loss_pool_mean"), ("loss_visible_pool", "critic_loss_visible_pool_mean"),  # (the NK2 stream's rows, each seen once: read before its step)
	# (e5, 2026-11-19: the losses at FIXED weights, the start's share 1 / growth 0.5 / end 1, a ruler head_scale never moves;
	# "six" the share and growth heads, "end" V_end; our rows', the stream's, the held-out's, both heads)
	("fixed_six_own", "critic_fixed_six_own_mean"), ("fixed_six_pool", "critic_fixed_six_pool_mean"), ("fixed_six_pool_heldout", "critic_fixed_six_pool_heldout"), ("fixed_six_visible_own", "critic_fixed_six_visible_own_mean"), ("fixed_six_visible_pool", "critic_fixed_six_visible_pool_mean"), ("fixed_six_visible_pool_heldout", "critic_fixed_six_visible_pool_heldout"), ("fixed_end_own", "critic_fixed_end_own_mean"), ("fixed_end_pool", "critic_fixed_end_pool_mean"), ("fixed_end_pool_heldout", "critic_fixed_end_pool_heldout"), ("fixed_end_visible_own", "critic_fixed_end_visible_own_mean"), ("fixed_end_visible_pool", "critic_fixed_end_visible_pool_mean"), ("fixed_end_visible_pool_heldout", "critic_fixed_end_visible_pool_heldout"),
	("loss_visible_own", "critic_loss_visible_own_mean"), ("loss_visible_pool_heldout", "critic_loss_visible_pool_heldout"),
	("link_loss", "link_loss"), ("rows_own", "critic_rows_own"), ("rows_pool", "critic_rows_pool"), ("own_weight", "critic_own_weight"),
)
CRITIC_LINE = (  # (the log's "campaign critic:" line; _raw: the cross-entropy before the floor came off, for one restart)
	"critic_unexplained_own", "critic_unexplained_own_med5", "critic_unexplained_pool", "critic_unexplained_pool_heldout", "critic_unexplained_pool_heldout_after",
	"critic_unexplained_visible_own", "critic_unexplained_visible_pool", "critic_unexplained_visible_pool_heldout",
	"critic_loss_own_first", "critic_loss_own_last", "critic_loss_own_mean", "critic_loss_raw_own_mean",
	"critic_loss_pool_first", "critic_loss_pool_last", "critic_loss_pool_mean", "critic_loss_raw_pool_mean", "critic_loss_pool_heldout",
	"critic_loss_visible_own_mean", "critic_loss_visible_pool_mean", "critic_loss_visible_pool_heldout",
	"critic_fixed_six_own_mean", "critic_fixed_six_pool_mean", "critic_fixed_six_pool_heldout", "critic_fixed_six_visible_own_mean", "critic_fixed_six_visible_pool_mean", "critic_fixed_six_visible_pool_heldout", "critic_fixed_end_own_mean", "critic_fixed_end_pool_mean", "critic_fixed_end_pool_heldout", "critic_fixed_end_visible_own_mean", "critic_fixed_end_visible_pool_mean", "critic_fixed_end_visible_pool_heldout",
	"critic_rows_own", "critic_rows_pool", "critic_rows_pool_heldout", "critic_steps_own", "critic_steps_pool", "critic_oom_retries",
	"critic_grad_own", "critic_grad_pool", "critic_clipped_own", "critic_clipped_pool", "critic_own_weight", "card_free_gb", "host_available_gb",
	"link_loss", "policy", "last_kl", "kl_target",
)
CRITIC_HELDOUT_ROWS = 1024  # the held-out tenth of the NK2 pool's rows read an update (no gradient): critic_unexplained_pool_heldout
CRITIC_DAY_START_BATCH = int(os.environ.get("ALPHA_DAY_START_BATCH", "") or 256)  # (the env: the Mac's, e5 2026-11-28; unset 256)  # (was 64: ~80 eager trunk calls an update under the model lock; 512 would ask the 6.5 GiB block that failed joint9 v13: 256 as the prepass, ~3.3 GiB)


DAY_STARTS_WIRE = True  # (critic_day_starts on CUDA: the wire bytes, converted on the card)
DAY_STARTS_CHECKED = [False]  # (the wire day starts' one check against decode_inputs, once a process)

CARD_CENSUS = [None]  # (the last census: {(shape, dtype): bytes}; ALPHA_CARD_CENSUS)


def card_census(device=None, top=8):
	"""(ALPHA_CARD_CENSUS, the card leak of 2026-11-24: ~0.19 GiB more allocated at each cycle's start, every run with
	critic updates) a reading of what holds the card: the allocator's active bytes by pool (the default pool and the
	graphs' private pools, from torch.cuda.memory_snapshot), and every Python-reachable CUDA tensor's storage (each once)
	grouped by shape and dtype, the groups that grew most since the last census and the largest, each with one
	tensor's holder (an object's attribute or a dict's key). Lines only; never
	the update's end. Returns the groups."""
	import gc
	import types
	from collections import Counter, defaultdict

	lines = []
	try:
		pools = defaultdict(lambda: [0, 0, 0])  # pool id -> [segments, reserved, active]
		for seg in torch.cuda.memory_snapshot():
			pool = tuple(seg.get("segment_pool_id", (0, 0)))
			pools[pool][0] += 1
			pools[pool][1] += int(seg.get("total_size", 0))
			pools[pool][2] += int(seg.get("active_size", sum(b.get("size", 0) for b in seg.get("blocks", []) if b.get("state") == "active_allocated")))
		default = pools.pop((0, 0), [0, 0, 0])
		private = sorted(pools.items(), key=lambda kv: -kv[1][2])
		lines.append(f"pools: default {default[0]} segments, reserved {default[1] / 2**30:.2f}, active {default[2] / 2**30:.2f} GiB; "
			f"{len(private)} private pools, reserved {sum(v[1] for _, v in private) / 2**30:.2f}, active {sum(v[2] for _, v in private) / 2**30:.2f} GiB"
			+ (" (largest active: " + ", ".join(f"{k} {v[2] / 2**20:.0f} MiB" for k, v in private[:4]) + ")" if private else ""))
	except Exception as error:  # noqa: BLE001 (a reading)
		lines.append(f"pools: the snapshot failed ({type(error).__name__}: {str(error)[:100]})")
	groups, seen, example = Counter(), set(), {}
	try:
		gc.collect()
		for o in gc.get_objects():  # (one pass: shape and dtype; the holders only for the groups printed, below)
			try:
				if not isinstance(o, torch.Tensor) or not o.is_cuda:
					continue
				ptr = o.untyped_storage().data_ptr()
				if ptr in seen:
					continue
				seen.add(ptr)
				key = (tuple(o.shape), str(o.dtype).replace("torch.", ""))
				groups[key] += o.untyped_storage().nbytes()
				example.setdefault(key, o)
			except Exception:  # noqa: BLE001
				continue
	except Exception as error:  # noqa: BLE001 (a reading)
		lines.append(f"tensors: the census failed ({type(error).__name__}: {str(error)[:100]})")

	def holder(o):
		"""One tensor's holder: an object's attribute, a dict's key and its owner's type, a closure's cell, or a container's
		type (plain loops: a comprehension over o would make o a cell of its own here)."""
		here = types.FrameType
		for r in gc.get_referrers(o):
			if isinstance(r, here) or r is example:
				continue
			if isinstance(r, dict):
				key, owner = "?", "dict"
				for k, v in r.items():
					if v is o:
						key = str(k)
						break
				for h in gc.get_referrers(r):
					if not isinstance(h, (dict, here)) and getattr(h, "__dict__", None) is r:
						owner = type(h).__name__
						break
				return f"{owner}[{key}]"
			if isinstance(r, types.CellType):
				return "a closure's cell"
			attrs = getattr(r, "__dict__", None)
			if isinstance(attrs, dict):
				for k, v in attrs.items():
					if v is o:
						return f"{type(r).__name__}[{k}]"
			return type(r).__name__
		return "?"

	before = CARD_CENSUS[0] or Counter()
	grew = Counter({k: v - before.get(k, 0) for k, v in groups.items()})
	gone = sum(v for k, v in before.items() if k not in groups)
	lines.append(f"tensors: {len(seen)} storages, {sum(groups.values()) / 2**30:.2f} GiB reachable from Python"
		+ (f"; since the last census {(sum(groups.values()) - sum(before.values())) / 2**20:+.0f} MiB (groups gone {gone / 2**20:.0f} MiB)" if CARD_CENSUS[0] is not None else ""))
	try:
		named = lambda key: f"{key[0]} {key[1]} in {holder(example[key])}"  # noqa: E731
		lines.append("grew most: " + "; ".join(f"{named(k)}: {d / 2**20:+.1f} MiB (now {groups[k] / 2**20:.1f})" for k, d in grew.most_common(top) if d > 0))
		lines.append("largest: " + "; ".join(f"{named(k)}: {v / 2**20:.1f} MiB" for k, v in groups.most_common(top)))
	except Exception as error:  # noqa: BLE001 (a reading)
		lines.append(f"holders: failed ({type(error).__name__}: {str(error)[:100]})")
	example.clear()
	CARD_CENSUS[0] = groups
	for line in lines:
		print(f"campaign card census: {line}", flush=True)
	return groups


def critic_day_starts(critic, games, lock, empire=EmpireConfig(), batch=None, oom=None, wire=None):
	"""day_starts' forecasts from the separate critic (config.critic_net): each player's first turn decision of each day,
	its trunk then its head with the rivals' states at those rows (privileged_rivals over them: each rival's last
	day-start row on a day before) and our true share's logit as the day began. The same structure as day_starts'. The
	trunk on CRITIC_DAY_START_BATCH rows a call, halved on running out of the GPU's memory (train.trunk_in_halves)."""
	import copy

	from .critic import rival_extra
	from .train import trunk_in_halves

	batch = batch or CRITIC_DAY_START_BATCH

	rows, parts, firsts = [], [], []
	for g, game in enumerate(games):
		seen, chosen = set(), []
		for i, d in enumerate(game.decisions):
			if d.kind == c.DecisionKind.TURN and (d.color, d.day) not in seen:
				seen.add((d.color, d.day))
				chosen.append(i)
		view = copy.copy(game)
		view.decisions = [game.decisions[i] for i in chosen]
		parts.append(privileged_rivals(view, np.ones(len(chosen), dtype=bool), len(rows), empire))
		rows += [(g, i) for i in chosen]
	starts = [{} for _ in games]
	if not rows:
		return starts
	device = next(critic.parameters()).device
	n = len(rows)
	hidden, phi, players = torch.zeros(n, critic.dim, device=device), torch.zeros(n, device=device), torch.zeros(n, device=device)
	chunks = [np.arange(k, min(k + batch, n)) for k in range(0, n, batch)]
	# (e5 2026-11-24 21:00: decode_inputs' float arrays, ~1.85 MB a decision, four 256-row batches ahead and each pinned
	# again, were the update's +4 GB at "starts": the trainer's 11.8 GB peak that closed the supply's starts) on CUDA the
	# records' wire bytes instead (~0.95 MB, pinned once, converted on the card), as ppo_update and the critic's reads do;
	# DAY_STARTS_WIRE False: decode_inputs as before
	from .records import inputs_on_device
	from .train import converts_on_device, wire_for

	wire = DAY_STARTS_WIRE and converts_on_device(device) if wire is None else wire
	pick = lambda part: [games[rows[j][0]].decisions[rows[j][1]] for j in part]  # noqa: E731
	decode = (lambda part: wire_for(pick(part), device)) if wire else (lambda part: decode_inputs(pick(part)))
	with lock, torch.no_grad():
		for chunk, inputs in _prefetched(chunks, decode, device, convert=inputs_on_device if wire else None):
			_, h, p = trunk_in_halves(critic, inputs, oom)
			if wire and not DAY_STARTS_CHECKED[0]:  # (e5 21:00: once a process, the first chunk read both ways on the card)
				DAY_STARTS_CHECKED[0] = True
				try:
					floats = {k: torch.from_numpy(np.asarray(v)).to(device) for k, v in decode_inputs(pick(chunk)).items()}
					_, h2, p2 = trunk_in_halves(critic, floats, oom)
					dh, dp = float((h.float() - h2.float()).abs().max()), float((p.float() - p2.float()).abs().max())
					print(f"campaign day starts by wire: checked against decode_inputs on the card over {len(chunk)} rows: max |d| hidden {dh:.1e}, phi {dp:.1e} (of {float(p2.float().abs().max()):.1e})", flush=True)
					del floats, h2, p2
				except Exception as error:  # noqa: BLE001 (a reading: never the update's end)
					print(f"campaign day starts by wire: the check failed ({type(error).__name__}: {str(error)[:160]})", flush=True)
			index = torch.as_tensor(chunk, device=device)
			hidden[index], phi[index], players[index] = h.float(), p.float(), inputs["g_players"].float()
		rivals = torch.from_numpy(np.concatenate([part["rivals"] for part in parts])).to(device)
		mask = torch.from_numpy(np.concatenate([part["present"] for part in parts])).to(device).float() * (rivals >= 0).float()
		rivals = rivals.clamp(min=0)
		share = torch.from_numpy(np.concatenate([part["share_logit"] for part in parts]).astype(np.float32)).to(device)
		raw = critic.head(hidden, hidden[rivals], mask, share, rival_extra(phi, phi[rivals], mask)).float()
		out = critic.outputs(raw, share)
	shares = out["value"].float().cpu().numpy()
	grown = ((2 * torch.sigmoid(out["growth_logit"]) - 1) * GROWTH_CAP).float().cpu().numpy()
	log_value = np.log(np.maximum(phi.cpu().numpy(), PHI_FLOOR))
	end = torch.sigmoid(out["end_logit"]).float().cpu().numpy()
	prior = 1.0 / np.maximum(players.cpu().numpy(), 2.0)
	for j, (g, i) in enumerate(rows):
		d = games[g].decisions[i]
		starts[g][(d.color, d.day)] = (i, shares[j], grown[j], float(log_value[j]), float(end[j]), float(prior[j]))
	return starts


def start_forecasts(starts, real, growth, real_end):
	"""The forecasts at a game's day starts (day_starts) and what then happened: shares [K, N_VALUE_OFFSETS], the real
	shares (label's), log growth, the real log growth (from growth_labels', within the heads' range), V_end [K], the
	real end (end_labels') and the share prior."""
	if not starts:
		empty, none = np.zeros((0, c.N_VALUE_OFFSETS), dtype=np.float32), np.zeros(0, dtype=np.float32)
		return empty, empty, empty, empty, none, none, none
	index, shares, grown, log_value, end, prior = zip(*starts.values())
	index = np.array(index)
	clipped = np.clip(growth[index] - np.array(log_value)[:, None], -GROWTH_CAP, GROWTH_CAP)
	return np.stack(shares), real[index], np.stack(grown), clipped, np.array(end, dtype=np.float32), real_end[index], np.array(prior, dtype=np.float32)


def agrees(decision):
	"""Our choice is Nullkiller2's advice (Decision.advice): the same type, and the same entry where the type has a table
	(an end is only its type: ours has no index, -1, the advice's 0)."""
	action, index = decision.advice[:2]
	if action < 0:  # (a question's advice, bundle 60's shipyard YES: the option)
		return decision.action_type < 0 and decision.index == index
	return decision.action_type == action and (action <= c.ActionType.END or decision.index == index)


def teacher_share_for(score):
	"""The teacher's share of the shared layers' gradient for an evaluation score (config.loss_shares): teacher_weight_for's
	share of the loss, at most TEACHER_SHARE_MAX: 0.6 up to a score of 0.6, 0.2 at 1 (as good as the teacher)."""
	return float(min(TEACHER_SHARE_MAX, np.clip(1.2 - score, 0.05, 0.95)))


def set_agreement(decisions, types, indices, valid):
	"""How many of the decisions with an advice chose one of the teacher's entries: the advice's own (agrees: an end only
	its type, ours -1 and the advice's 0, which an entry's comparison never matched, 2026-11-10) or one of its set."""
	count = 0
	for i, d in enumerate(decisions):
		if d.advice is None:
			continue
		count += agrees(d) or any(valid[i] & (types[i] == d.action_type) & (indices[i] == d.index))
	return count


def teacher_weight_for(score):
	"""The teacher KL's weight for an evaluation score against Nullkiller2 (config.teacher_mix "score"; 1 = an average
	player of its game): its share of the loss lambda = clip(1.2 - score, 0.05, 0.95), the weight lambda / (1 - lambda)
	against PPO's 1: 19 at a score of 0.25 or under, 2.3 at 0.5, 0.25 at 1 (as good as the teacher), 0.05 from 1.15 up."""
	share = float(np.clip(1.2 - score, 0.05, 0.95))
	return share / (1.0 - share)


def adapted_teacher_weight(weight, kl, target):
	"""The teacher KL's weight after an update whose KL from the teacher was kl (config.teacher_kl_target): x1.5 over
	1.5 x target, /1.5 under target / 1.5, within 0.01..10; unchanged with no target or no KL measured."""
	if not target or kl is None or not np.isfinite(kl):
		return weight
	if kl > 1.5 * target:
		weight *= 1.5
	elif kl < target / 1.5:
		weight /= 1.5
	return float(min(10.0, max(0.01, weight)))


def draw_days(rng, config):
	"""A game's day cap (config.days_min, days_tail, days_max): days_min plus a geometric number of days, mean days_tail:
	past days_min each day ends the game with the same chance, 1 / (days_tail + 1), whatever came before."""
	p = 1.0 / (config.days_tail + 1.0)
	extra = int(math.log(1.0 - rng.random()) / math.log(1.0 - p))
	return min(config.days_min + extra, config.days_max)


def auto_device():
	import torch

	return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


# MPS's allocator frees its cached blocks once it holds this fraction of the GPU's recommended working set (~16 GB
# here: ~5 GB); its default (1.4) let the update hold ~8 GB next to the battle learner's (train.gpu_held)
MPS_LOW_WATERMARK = "0.3"


def _update_worker(config, kwargs, device_name, state, requests, results, latest):
	"""The update process's loop (UpdateProcess): one PPO update per request, the new weights back, checkpoint_latest.pt
	written with its optimizer."""
	os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", MPS_LOW_WATERMARK)  # (read when MPS is first used: below)
	if config.torch_threads > 0:
		torch.set_num_threads(config.torch_threads)
	device = torch.device(device_name)
	model = build_model(kwargs).to(device).eval()
	optimizer = make_optimizer(model, config)
	migrate_subtypes(state, model)
	model.load_state_dict(state["model"])
	set_advice_prior(model, config, state.get("version"))
	if state.get("optimizer"):
		optimizer.load_state_dict(state["optimizer"])
		fit_moments(optimizer, model)
	use_fused(optimizer)
	lr_scale = state["lr_scale"]
	while (request := requests.get()) is not None:
		decisions, targets, returns, weights, about, advantages, growth, labels, end, foresight = request
		if hasattr(model, "value_valve"):  # (the learner's value valve for this update)
			model.value_valve.fill_(about.get("value_valve", 1.0))
		try:
			metrics, lr_scale = ppo_update(model, optimizer, decisions, targets, returns, replace(config, nk2_gather_weight=about.get("nk2_gather_weight", config.nk2_gather_weight), target_kl=about.get("target_kl", config.target_kl)), device=device, lr_scale=lr_scale, weights=weights, advantages=advantages, growth=growth, labels=labels, end=end, foresight=foresight)
			if device.type == "mps":
				torch.mps.empty_cache()  # (the battle learner's lesson: MPS keeps blocks of every size it saw)
			cpu = {key: value.detach().cpu() for key, value in model.state_dict().items()}
			from battle_model.train import save_atomically

			save_atomically({"model": cpu, "optimizer": optimizer.state_dict(), "lr_scale": lr_scale, "model_kwargs": kwargs, **about}, latest)
			results.put(("ok", cpu, metrics, lr_scale))
		except Exception:
			results.put(("error", traceback.format_exc(), None, lr_scale))


def reading(function, *args):
	"""A diagnostic's value for the update's row: nan when it fails (a reading never ends an update)."""
	try:
		return function(*args)
	except Exception as error:  # noqa: BLE001
		print(f"FAILURE: campaign reading {function.__name__} failed: {error!r}", flush=True)
		return float("nan")


def valve_reference(readings):
	"""The value valves' state from fresh value-loss readings (progress.csv's: their first update, or a run resumed from a
	checkpoint without them): r_v's reference the median of the last VALVE_HORIZON, its window the last VALVE_WINDOW, both
	valves open (s = k = 1); None with no reading."""
	readings = [float(r) for r in readings if r == r]
	if not readings:
		return None
	return {"reference": float(np.median(readings[-VALVE_HORIZON:])), "window": readings[-VALVE_WINDOW:], "s": 1.0, "k": 1.0, "r": float("nan")}


def valve_step(state, reading):
	"""The value valves after an update's fresh value loss (reading; nan: as they were): r_v = the median of the last
	VALVE_WINDOW readings over the reference as it stood, then the reference an EMA step toward the reading (a VALVE_HORIZON
	update horizon: a jump is measured, a level that stays is absorbed); s toward clip(1 / r_v, VALVE_S_MIN, 1) and k
	toward clip(1 / r_v, VALVE_K_MIN, 1), each at most VALVE_RATE times or over an update (Adam's second moments lag: a
	valve that snapped open would overshoot)."""
	if reading != reading:
		return state
	state = dict(state)
	window = (list(state["window"]) + [float(reading)])[-VALVE_WINDOW:]
	r = float(np.median(window)) / state["reference"] if state["reference"] > 0 else float("nan")
	if r == r:
		for key, floor in (("s", VALVE_S_MIN), ("k", VALVE_K_MIN)):
			target = min(1.0, max(floor, 1.0 / r))
			state[key] = min(state[key] * VALVE_RATE, max(state[key] / VALVE_RATE, target))
	state["reference"] += (float(reading) - state["reference"]) / VALVE_HORIZON
	state.update(window=window, r=r)
	return state


def army_on_heroes(games, empire):
	"""Our armies' worth on heroes against all of it (on heroes, in towns' garrisons, armies no hero leads: empire.army_worth
	at cost), over every player still in at each day's snapshot of the games; nan with none. The 2026-11-10 collapse:
	GATHER put the garrisons on heroes (half and more), which were then killed in the field."""
	from .empire import STATUS_INGAME, army_worth

	on, total = 0.0, 0.0
	for game, _ in games:
		for snapshot in game.ledgers.values():
			for p in snapshot["players"]:
				if p.get("status", STATUS_INGAME) != STATUS_INGAME:
					continue
				led = sum(army_worth(hero.get("army", []), empire) for hero in p.get("heroes", []))
				on += led
				total += led + sum(army_worth(town.get("garrison", []), empire) for town in p.get("towns", [])) + army_worth(p.get("armies", []), empire)
	return on / total if total > 0 else float("nan")


def choice_readings(games, metrics):
	"""The update's readings apart for the games that hid Nullkiller2's own choice (play.choice_hidden) and the rest:
	their share, how often our choice was its advice (agrees), the advantage head's explained variance (train.ppo_update's
	adv_ev_shown, adv_ev_hidden), players out of their game (eliminated_share); nan where a kind has none."""
	kinds = {True: [], False: []}
	for game, info in games:
		kinds[choice_hidden(game)].append((game, info))
	out = {"choice_hidden": len(kinds[True]) / len(games) if games else float("nan")}
	for name, hidden in (("shown", False), ("hidden", True)):
		advised = [d for game, _ in kinds[hidden] for d in game.decisions if d.advice is not None]
		out[f"teacher_agree_{name}"] = float(np.mean([agrees(d) for d in advised])) if advised else float("nan")
		out[f"adv_ev_{name}"] = metrics.get(f"adv_ev_{name}", float("nan"))
		out[f"adv_raw_sd_{name}"] = metrics.get(f"adv_raw_sd_{name}", float("nan"))
		for what in ("mean", "sd", "weight"):
			out[f"adv_{what}_{name}"] = metrics.get(f"adv_{what}_{name}", float("nan"))
		out[f"adv_kl_{name}"] = metrics.get(f"adv_kl_{name}", float("nan"))
		out[f"adv_read_{name}"] = metrics.get(f"adv_read_{name}", float("nan"))
		ours = [d for game, _ in kinds[hidden] for d in game.decisions]
		out[f"idle_movement_{name}"] = reading(idle_movement, ours) if ours else float("nan")
		out[f"end_first_{name}"] = reading(end_first, ours) if ours else float("nan")
		out[f"eliminated_{name}"] = reading(eliminated_share, kinds[hidden]) if kinds[hidden] else float("nan")
		try:  # (a diagnostic never ends the run: deploy rule, 2026-11-03's loss_noise crash)
			drift = drift_readings(kinds[hidden])
		except Exception as error:
			print(f"campaign: the drift readings ({name}) failed ({type(error).__name__}: {str(error)[:200]}): nan this update", flush=True)
			drift = {what: float("nan") for what in DRIFT}
		for what, value in drift.items():
			out[f"{what}_{name}"] = value
	return out


DRIFT = ("dwellings_d14", "dwellings_d28", "recruits", "attacked")


def drift_readings(games):
	"""e5's drift monitors (2026-11-12), means over the games' players: dwelling BUILDs (base or upgraded) per town it
	built in by day 14 and by day 28, RECRUIT decisions, and its heroes attacked on another player's turn (battles with it
	on side 1 and a hero on each side: the records' battles); nan with no game."""
	rows = []
	for game, _ in games:
		for color in sorted({d.color for d in game.decisions}):
			turns = [d for d in game.decisions if d.color == color and d.kind == c.DecisionKind.TURN]
			builds = [d for d in turns if d.action_type == c.ActionType.BUILD]
			towns = max(1, len({d.index // c.N_BUILDINGS for d in builds}))
			dwelling = [d for d in builds if 30 <= d.index % c.N_BUILDINGS <= 43]
			attacked = sum(1 for b in ((getattr(game, "battles", None) or {}).get(color) or []) if isinstance(b, dict) and int(b.get("side") or 0) == 1 and len(b.get("heroes") or []) >= 2 and all(h is not None for h in b["heroes"][:2]))
			rows.append((sum(d.day <= 14 for d in dwelling) / towns, sum(d.day <= 28 for d in dwelling) / towns, sum(d.action_type == c.ActionType.RECRUIT for d in turns), attacked))
	if not rows:
		return {name: float("nan") for name in DRIFT}
	mean = np.mean(np.array(rows, dtype=np.float64), axis=0)
	return {"dwellings_d14": float(mean[0]), "dwellings_d28": float(mean[1]), "recruits": float(mean[2]), "attacked": float(mean[3])}


def idle_movement(decisions):
	"""failures.py's idle_movement over these decisions alone (of the movement our heroes have in a day, the share left
	when the turn ends); nan with none."""
	from .failures import NAMES as names, idle_counts

	counts = {name: [0, 0] for name in names}
	idle_counts(decisions, counts, 3000)
	hit, total = counts["idle_movement"]
	return hit / total if total else float("nan")


def end_first(decisions):
	"""The share of the days' first turn decisions (Decision.today 0) that ended the turn at once; nan with none."""
	first = [d for d in decisions if d.kind == c.DecisionKind.TURN and d.today == 0 and d.action_type >= 0]
	return sum(d.action_type == c.ActionType.END for d in first) / len(first) if first else float("nan")


def eliminated_share(games):
	"""The share of the games' players out of their game by its end (EPlayerStatus LOSER at its last snapshot, the final
	one if any); nan with none. Self-play's: 0.2% before the 2026-11-10 collapse, 6-8% in it."""
	from .empire import STATUS_LOST

	out, players = 0, 0
	for game, _ in games:
		snapshots = sorted([*game.ledgers.values(), *getattr(game, "final", [])], key=lambda s: (s["day"], bool(s.get("final"))))
		if snapshots:
			players += len(snapshots[-1]["players"])
			out += sum(1 for p in snapshots[-1]["players"] if p.get("status") == STATUS_LOST)
	return out / players if players else float("nan")


class UpdateProcess:
	"""The campaign updates in a process of their own (learner "process"), on config.device ("auto": CUDA, else Apple's
	GPU, else the CPU): the battle learner keeps its own process's GPU, and the campaign's games go on meanwhile. Only
	the update's decisions go in (compressed inputs: ~3 KB each) and the new weights come out; the learner here keeps a
	CPU copy for the inference server and the evaluations."""

	def __init__(self, config, kwargs, model, optimizer, lr_scale, latest):
		context = multiprocessing.get_context("spawn")
		self.requests, self.results = context.Queue(), context.Queue()
		device = auto_device() if config.device == "auto" else config.device
		state = {"model": {key: value.detach().cpu() for key, value in model.state_dict().items()}, "optimizer": optimizer.state_dict(), "lr_scale": lr_scale}
		self.process = context.Process(target=_update_worker, args=(config, kwargs, device, state, self.requests, self.results, str(latest)), daemon=True)
		self.process.start()
		print(f"campaign: updates in process {self.process.pid} on {device}", flush=True)

	def update(self, decisions, targets, returns, weights, about, advantages=None, growth=None, labels=None, end=None, foresight=None):
		"""(the new weights on the CPU, the update's metrics, the KL control's lr_scale); raises if the update failed."""
		self.requests.put((decisions, targets, returns, weights, about, advantages, growth, labels, end, foresight))
		while True:
			try:
				status, state, metrics, lr_scale = self.results.get(timeout=60)
				break
			except Exception:  # (queue.Empty) still updating, unless the process is gone
				if not self.process.is_alive():
					raise RuntimeError(f"the campaign update process died (exit code {self.process.exitcode})")
		if status != "ok":
			raise RuntimeError(f"a campaign update failed in its process:\n{state}")
		return state, metrics, lr_scale

	def close(self):
		self.requests.put(None)
		self.process.join(timeout=60)
		if self.process.is_alive():
			self.process.kill()
