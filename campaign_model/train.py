"""PPO for the campaign model: the update a joint run takes (learner.py) and a one-game smoke test.

	.venv/bin/python -m campaign_model.train --days 5 --seed 1     # one self-play game, then one update

PPO as the battle model's (battle_model/train.py): the clipped surrogate on advantages normalized over the update,
passes over minibatches of fixed size, the KL control (an update stops once its KL from the policy at its start passes
1.5 x target_kl, and the rate's scale is cut by 1.5, or raised back by 1.5 after an update that ended under half of it,
never above lr_scale_max: the user's rule, never above 3e-5; with a teacher and config.kl_teacher_inflation, the
target is (1 + its share against PPO's) x target_kl, as until 2026-11-06). Entropy: a floor, not a bonus (battle_model/losses.py's
lesson of 2026-10-28: a constant bonus is a consistent push that beats a noise-level policy gradient), with the
parents' probabilities detached (a type's table entropy weighs by p(type), which gets no gradient from it:
test_entropy_bonus_does_not_favour_types_with_many_options). The value heads are trained with cross-entropy (the
user's rule for 0..1 targets: it learns far better than squared error, whose gradient dies near 0 and 1) against
their grades (labels.ladder_targets: the shares VALUE_OFFSETS days on, the longer heads' graded against the shorter
ones' later forecasts), and the growth heads, at growth_weight each, against our own value's log growth on their 0..1
scale (labels.growth_scale), and V_end, at a share head's weight, against its grades (labels.end_targets); a missing
grade (nan: past the day cap) is left out, and so is a decision without credit from the policy's loss. The optimizer (make_optimizer) is Adam, with weight decay only on the
corrections of the model's fixed priors (model.prior_corrections): back to the prior unless the games keep pushing. Its
groups (GRAD_GROUPS, docs/optimizer_plan.md): the value heads' at value_lr_factor x the rate (the critic on the fast
timescale), the trunk's at trunk_beta1, each group's gradient clipped apart (clip_gradients).
"""
import argparse
import collections
import contextlib
import gc
import itertools
import json
import queue
import random
import threading
import os
import time
import traceback
from collections import Counter, defaultdict, deque

import numpy as np
import torch
import torch.nn.functional as F

from battle_model import play as battle_play
from battle_model.inference import InferenceServer
from battle_model.device import memory_line, note_memory, release_mps
from battle_model.optim import clip_gradients, moments_by_name, signal_fraction

from . import constants as c
from .config import CampaignConfig
from .empire import EmpireConfig, empire_value
from .labels import COLORS, GROWTH_CAP, PHI_FLOOR, SHARE_CHANGE_CAP, LabelConfig, blend_credit, end_advantages, end_labels, end_steps, explained_variance, growth_labels, label, residual_variances
from .model import build_model
from .play import make_map, play
from .graphs import Graphs, StepGraph
from .records import IN_BYTES, NARROW_BYTES, NO_EFFECT, decode_inputs, decode_wire, decode_wire_narrow, heroes_in, input_on_device, inputs_on_device, is_narrow
from .schema import HEADS

RUNS = battle_play.ROOT / "runtime" / "campaign"
TURN_KINDS = (c.DecisionKind.TURN, c.DecisionKind.EXCHANGE)


def model_kwargs(config):
	kwargs = {"dim": config.model_dim, "cell_dim": config.model_cell_dim, "heads": config.model_heads, "layers": config.model_layers}
	if config.model_architecture == "v1":
		return kwargs
	return {**kwargs, "architecture": config.model_architecture, **({"share_target": config.share_target} if config.share_target != "share" else {}), **({"link_map": True} if getattr(config, "critic_net", False) else {})}


@contextlib.contextmanager
def serve_model(checkpoint="", model_kwargs=None, processes=1, threads=2):
	"""A model (new, or a checkpoint's) served under "current" by an inference server for the games."""
	model, version = build_model(model_kwargs), 0
	if checkpoint:
		state = torch.load(checkpoint, map_location="cpu")
		model_kwargs = state.get("model_kwargs", {})
		model = build_model(model_kwargs)
		migrate_subtypes(state, model)  # (a checkpoint from before the dense subtype tables, 2026-10-31)
		model.load_state_dict(state["model"])
		version = state.get("version", 0)
	battle_play.SOCKET_DIR.mkdir(parents=True, exist_ok=True)
	server = InferenceServer(battle_play.SOCKET_DIR / f"campaign-{random.getrandbits(32):08x}.sock", family="campaign", model_kwargs=model_kwargs, threads=threads, processes=processes)
	try:
		server.set_model("current", version + 1, model)
		yield model, server
	finally:
		server.close()


def usable(decisions):
	"""The decisions to train on: the ones the AI made (a turn decision with no legal entry, or no model, has none)."""
	return [d for d in decisions if (d.action_type == c.ActionType.END or d.index >= 0) and (d.kind not in TURN_KINDS or d.action_type >= 0)]


def head_entropy(logp):
	"""Entropy of each row of log-probability tables [N, ...] (-inf entries are impossible)."""
	flat = logp.reshape(logp.shape[0], -1)
	p = flat.exp()
	return -(p * torch.where(torch.isfinite(flat), flat, torch.zeros_like(flat))).sum(dim=-1)


def choices(decisions):
	"""The decisions' choices and what the model said when they were made, as arrays."""
	return {
		"kind": np.array([d.kind for d in decisions], dtype=np.int64),
		"action": np.array([d.action_type for d in decisions], dtype=np.int64),
		"index": np.array([d.index for d in decisions], dtype=np.int64),
		"cell": np.array([d.cell for d in decisions], dtype=np.int64),
		"old_logp": np.array([d.logp for d in decisions], dtype=np.float32),
		"old_value": np.array([d.value for d in decisions], dtype=np.float32).reshape(-1, c.N_VALUE_OFFSETS),
	}


def advantage_of(out, action, index):
	"""The advantage head's prediction for each decision's choice [N] (model_v2.AdvantageHead: the type's, + MOVE's or
	TRAVEL's entry's, + the type's named weight where the choice is Nullkiller2's own: its type, and its entry but for
	END's), and whether the choice is its own [N] (bool). A question's answer (action -1) predicts 0. Gathers and wheres
	only (the recorded step's rules: no nonzero, no indexing by a host list)."""
	types = out["adv_type"].shape[1]
	act = action.clamp(0, types - 1).unsqueeze(1)
	predicted = out["adv_type"].gather(1, act).squeeze(1)
	for kind, name in ((c.ActionType.MOVE, "adv_move"), (c.ActionType.TRAVEL, "adv_travel")):
		table = out[name].reshape(action.shape[0], -1)
		entry = table.gather(1, index.clamp(0, table.shape[1] - 1).unsqueeze(1)).squeeze(1)
		predicted = predicted + torch.where(action == int(kind), entry, torch.zeros_like(entry))
	label_action, label_index = out["adv_label"][:, 0].round().long(), out["adv_label"][:, 1].round().long()
	named = (label_action >= 0) & (action == label_action) & ((action == int(c.ActionType.END)) | (index == label_index))
	predicted = predicted + out["adv_named"].gather(1, act).squeeze(1) * named.to(predicted.dtype)
	return torch.where(action >= 0, predicted, torch.zeros_like(predicted)), named


def explained(target, predicted, rows):
	"""1 - var(target - predicted) / var(target) over rows (bool), nan with fewer than 2."""
	if int(rows.sum()) < 2:
		return float("nan")
	t, p = target[rows].detach().cpu().double(), predicted[rows].detach().cpu().double()  # (on the host: Apple's MPS has no float64; the smoke of 2026-11-19)
	spread = float(t.var())
	return 1.0 - float((t - p).var()) / spread if spread > 0 else float("nan")


def chosen_logp(out, choice):
	"""The log-probability (now) of each decision's choice [N] and its decision's entropy [N]: a turn's is the type's
	plus each type's table entropy weighted by p(type) without its gradient; a question's is its options'.

	choice: tensors [N] kind, action (ActionType, -1 for a question), index (in the type's table, or the option), cell
	(a targeted spell's tile, -1 none)."""
	kind, action, index, cell = choice["kind"], choice["action"], choice["index"], choice["cell"]
	n = kind.shape[0]
	rows = torch.arange(n, device=kind.device)
	turn = (kind == c.DecisionKind.TURN) | (kind == c.DecisionKind.EXCHANGE)
	type_logp = out["type_logp"]
	type_p = type_logp.exp().detach()
	zero = torch.zeros((), device=kind.device)
	logp = torch.where(turn, type_logp[rows, action.clamp(min=0)], out["option_logp"][rows, index.clamp(0, c.N_OPTIONS - 1)])
	entropy = head_entropy(type_logp)
	for a, (output, _) in HEADS.items():
		table = out[output].reshape(n, -1)
		chosen = turn & (action == a)
		logp = logp + torch.where(chosen, table[rows, index.clamp(0, table.shape[1] - 1)], zero)
		entropy = entropy + type_p[:, a] * head_entropy(table)
	# A targeted spell's tile: its hero's own table
	hero = torch.div(index.clamp(min=0), c.N_ADVENTURE_SPELLS, rounding_mode="floor").clamp(max=c.OWN_HEROES - 1)
	cells = out["cast_cell_logp"].reshape(n, c.OWN_HEROES, -1)[rows, hero]
	targeted = turn & (action == c.ActionType.CAST) & (cell >= 0)
	logp = logp + torch.where(targeted, cells[rows, cell.clamp(min=0)], zero)
	# ARMY's target slot (schema 16; a record from before has none, cell -1): its row of army_slot_logp (normalized over
	# every slot legal for the stack or a part of it), renormalized over the whole stack's legal slots or a part's fit
	# ones (an empty slot, its own creature's: AlphaMapAI's draw), every value finite (an illegal slot's -inf in a branch
	# not taken would make the gradient NaN)
	if "army_slot_logp" in out:
		flat = index.clamp(min=0)
		amount = flat % c.N_ARMY_AMOUNTS
		to = torch.div(flat, c.N_ARMY_AMOUNTS, rounding_mode="floor") % c.N_HOLDERS
		slot = torch.div(flat, c.N_ARMY_AMOUNTS * c.N_HOLDERS, rounding_mode="floor") % c.ARMY_SLOTS
		holder = torch.div(flat, c.N_ARMY_AMOUNTS * c.N_HOLDERS * c.ARMY_SLOTS, rounding_mode="floor").clamp(max=c.N_HOLDERS - 1)
		row = out["army_slot_logp"][rows, holder, slot, to].clamp(min=-1e4)  # [N, ARMY_SLOT_CHOICES]
		fit, none = out["army_split_mask"][rows, holder, slot, to], torch.zeros_like(out["army_split_mask"][rows, holder, slot, to])
		whole = torch.cat([out["army_whole_mask"][rows, holder, slot, to], none], dim=-1)
		allowed = torch.where((amount == c.ArmyAmount.ALL)[:, None], whole, torch.cat([fit, none], dim=-1))
		allowed = torch.where((amount == c.ArmyAmount.ONE)[:, None], torch.cat([fit, fit], dim=-1), allowed)
		taken = row[rows, cell.clamp(0, c.ARMY_SLOT_CHOICES - 1)] - torch.logsumexp(row.masked_fill(~allowed, -1e4), dim=-1)
		moved = turn & (action == c.ActionType.ARMY) & (cell >= 0)
		logp = logp + torch.where(moved, taken, zero)
	entropy = torch.where(turn, entropy, head_entropy(out["option_logp"]))
	return logp, entropy


def swap_only_moves(out, types, indices):
	"""Whether each entry (types, indices: [N] or [N, K]) is an ARMY whole stack legal only as a swap (schema 16: a
	hero's last stack, a full army without its creature), from the outputs' slot masks."""
	flat = indices.clamp(min=0)
	amount = flat % c.N_ARMY_AMOUNTS
	to = torch.div(flat, c.N_ARMY_AMOUNTS, rounding_mode="floor") % c.N_HOLDERS
	slot = torch.div(flat, c.N_ARMY_AMOUNTS * c.N_HOLDERS, rounding_mode="floor") % c.ARMY_SLOTS
	holder = torch.div(flat, c.N_ARMY_AMOUNTS * c.N_HOLDERS * c.ARMY_SLOTS, rounding_mode="floor").clamp(max=c.N_HOLDERS - 1)
	rows = torch.arange(flat.shape[0], device=flat.device).reshape((-1,) + (1,) * (flat.dim() - 1))
	whole, fit = out["army_whole_mask"][rows, holder, slot, to], out["army_split_mask"][rows, holder, slot, to]
	return (types == c.ActionType.ARMY) & (amount == c.ArmyAmount.ALL) & whole.any(dim=-1) & ~(whole & fit).any(dim=-1)


def entries_logp(out, types, indices, valid):
	"""[N, K] log-probabilities of K turn entries a row (types: ActionType [N, K]; indices: in their tables [N, K]), -1e4
	where not valid or not legal: their probability 0, every gradient finite (an all-illegal row's log-sum-exp is not
	-inf, whose gradient would be NaN)."""
	logp = out["type_logp"].gather(1, types.clamp(0, c.N_ACTION_TYPES - 1))
	zero = torch.zeros((), device=types.device, dtype=logp.dtype)
	for a, (output, _) in HEADS.items():
		table = out[output].reshape(types.shape[0], -1)
		logp = logp + torch.where(types == a, table.gather(1, indices.clamp(0, table.shape[1] - 1)), zero)
	return logp.clamp(min=-1e4).masked_fill(~valid, -1e4)


def _teacher_span(exchange_multi=False):
	"""TEACHER_SPAN [2 (turn, exchange), label type, type]: the types Nullkiller2's label is weighed against.
	exchange_multi: MULTI in an exchange's too (config.exchange_span_multi)."""
	A = c.ActionType
	hero, town = {A.MOVE, A.TRAVEL, A.ARMY}, {A.BUILD, A.RECRUIT, A.HIRE, A.UPGRADE, A.TRADE, A.BUY}
	span = torch.zeros(2, c.N_ACTION_TYPES, c.N_ACTION_TYPES, dtype=torch.bool)
	for label in A:
		# (a MULTI label is a town's doing before its visitor leaves: Nullkiller2's GATHER, config.nk2_gather_weight, the
		# only one taught; alone with END, TRADE and MULTI the hero's leaving without the troops was not pushed down)
		family = hero | town if label == A.END or label in town or label == A.MULTI else hero if label in hero or label == A.CAST else set()
		span[0, label, sorted(family | {label, A.END, A.TRADE, A.MULTI})] = True  # (TRADE and MULTI pushed down at every turn label, as before)
		span[1, label, sorted({A.ARMY, A.END, label} | ({A.MULTI} if exchange_multi else set()))] = True
	return span


# The teacher's cross-entropy is of its entries among what it could have asked for there, not among everything we can do
# (2026-11-05). Match.cpp maps none of Nullkiller2's requests to ARTIFACT, DISMISS or a MULTI (only the accept set's), and
# it casts a few spells only, so every advised decision pushed those toward 0: ARTIFACT 0.020 of the decisions at schema 13
# (v1025) to 0.00002 by v1200, CAST ~0 since v475, though nothing of the teacher's said they were wrong. And its label is
# the first request of its turn: a town action it would make later was pushed down at a hero move's decision (the
# turn's order should not matter: the user, 2026-11-02). So a hero's label (MOVE, TRAVEL, ARMY; a CAST) is weighed
# against the hero's actions and END only, a town action's label (BUILD, RECRUIT, HIRE, UPGRADE, TRADE, BUY) and an END
# against both: a town's actions before its visitor leaves are worth teaching (the troops go with the hero, and
# Nullkiller2 buys first for that), and with the moves out of a town label's span our heroes left towns before buying
# (3 updates of 0d54e0f: RECRUIT 0.119 -> 0.078 and BUILD 0.060 -> 0.042 at decisions in a town of ours, MOVE and TRAVEL
# up). An exchange's against ARMY and END; every accepted entry against itself too. What lies outside gets no gradient
# from the teacher (teacher_outside: its share). MULTI stays in every turn decision's (as TRADE below): out of it, the
# turn's DROP and GATHER, which the teacher had held down, doubled within 15 updates (v1219-v1236: DROP 6 -> 14 a game,
# its disbands destroying ~12k gold of army a game; GATHER 4.8 -> 8.6, the morning's emptied towns); at an exchange
# TAKE_BEST and GIVE_ALL stay outside (52% of exchanges took one, as long as before, no loops).
# TRADE stays in every turn decision's: its labels are not taught (taught: Nullkiller2's trades), and the push at every
# other label is part of what ended 135 trades a game (2026-11-04); left to the family it would be pushed at a town's only.
# A turn's MULTI label (2026-11-09: Nullkiller2's GATHER, Advice.cpp visitAgain; none was taught before) against both
# families as a town action's: our model left the town without the garrison's troops at 92% of those labels.
# TEACHER_SPAN_MULTI (config.exchange_span_multi, 2026-11-09): MULTI in an exchange's as well, the TAKE_BEST its advice
# accepts (into the hero that gets its army) the only one not pushed down
TEACHER_SPAN = _teacher_span()
TEACHER_SPAN_MULTI = _teacher_span(exchange_multi=True)


def teacher_span_logp(out, kind, label, accepted=None, accept_types=None, exchange_multi=False):
	"""[N] the log-probability (now) of what each decision's teacher label is weighed against (TEACHER_SPAN; with
	exchange_multi TEACHER_SPAN_MULTI: True, or [N] the rows it holds for), its accepted entries of other types
	included (accepted [N, K] entries_logp, accept_types [N, K]); 0 (all of it) at a question."""
	from battle_model.device import moved

	exchange, label_type = (kind == c.DecisionKind.EXCHANGE).long(), label.clamp(0, c.N_ACTION_TYPES - 1)
	if torch.is_tensor(exchange_multi):  # (a row's own: config.exchange_span_advised, advised_exchanges)
		span = torch.where(exchange_multi.bool().unsqueeze(1), moved(TEACHER_SPAN_MULTI, kind.device)[exchange, label_type], moved(TEACHER_SPAN, kind.device)[exchange, label_type])
	else:
		span = moved(TEACHER_SPAN_MULTI if exchange_multi else TEACHER_SPAN, kind.device)[exchange, label_type]  # [N, types]
	parts = [torch.logsumexp(out["type_logp"].clamp(min=-1e4).masked_fill(~span, -1e4), dim=1, keepdim=True)]
	if accepted is not None:
		inside = span.gather(1, accept_types.clamp(0, c.N_ACTION_TYPES - 1))  # (counted with their type already)
		parts.append(accepted.masked_fill(inside, -1e4))
	logp = torch.logsumexp(torch.cat(parts, dim=1), dim=1)
	turn = (kind == c.DecisionKind.TURN) | (kind == c.DecisionKind.EXCHANGE)
	return torch.where(turn, logp, torch.zeros_like(logp))


DECODE_THREADS = 3  # batches decoded at once: one thread's ~0.3 s a 128-decision micro-batch (110 MB of zlib and dtype copies, which release the interpreter lock) held the GPU's 146 ms step to it (2026-10-30, the PC)


class LeadBound:
	"""(ALPHA_PREFETCH_LEAD, e5 2026-11-24 19:00) at most `lead` host-to-card copies outstanding: an event recorded after
	each copy, the oldest waited on once there are more. A pinned block is reusable only once its copy's event is done, so
	with the host racing ahead of the card's queue the caching host allocator held ~32 blocks of 128 MB (4.07 GB, the
	trainer's peak at a 60k update) for a prefetch of 4; bounded, it holds about threads + 1 + lead. lead 0: unbounded."""

	def __init__(self, lead, make_event=None):
		self.lead, self.events, self.waits = int(lead), collections.deque(), 0
		self.make_event = make_event or (lambda: torch.cuda.Event())

	def copied(self):
		if self.lead <= 0:
			return
		event = self.make_event()
		event.record()
		self.events.append(event)
		while len(self.events) > self.lead:
			self.events.popleft().synchronize()
			self.waits += 1


def prefetch_lead():
	"""ALPHA_PREFETCH_LEAD: the copies a prefetch keeps outstanding (LeadBound); 0 or unset: unbounded, as before."""
	return int(os.environ.get("ALPHA_PREFETCH_LEAD", "0") or 0)


def _prefetched(batches, decode, device, convert=None, threads=DECODE_THREADS, measure=None):
	"""(rows, inputs on device) of each batch of rows, decoded ahead in `threads` threads (zlib and numpy let the
	training step go on meanwhile) and yielded in order. convert: applied on the device to what decode gave (the wire
	bytes cut and converted there: records.inputs_on_device), else decode gives the inputs themselves. measure: a
	function of what decode gave, on the host in the batch's thread, its result yielded third ((rows, inputs, it)). A
	consumer that stops early (the KL control) ends the threads: they were left blocked on the full queue with their
	batches, every such update (2026-10-30)."""
	import concurrent.futures

	stop = threading.Event()
	pinned = device.type == "cuda"  # (a copy from pageable memory waits for the GPU: ~100 of them a minibatch)

	def work(rows):
		if stop.is_set():
			return None
		decoded = decode(rows)
		measured = () if measure is None else (measure(decoded),)
		if torch.is_tensor(decoded):  # (decode filled a tensor of its own: wire_for's, pinned already, pin_memory() then itself)
			inputs = {"wire": decoded}
		else:
			inputs = {name: torch.from_numpy(value) for name, value in decoded.items()} if isinstance(decoded, dict) else {"wire": torch.from_numpy(decoded)}
		return rows, ({name: value.pin_memory() for name, value in inputs.items()} if pinned else inputs), measured

	pool = concurrent.futures.ThreadPoolExecutor(max_workers=threads)
	pending = collections.deque()
	batches = iter(batches)
	bound = LeadBound(prefetch_lead() if pinned else 0)
	try:
		for rows in itertools.islice(batches, threads + 1):
			pending.append(pool.submit(work, rows))
		while pending:
			item = pending.popleft().result()
			for rows in itertools.islice(batches, 1):
				pending.append(pool.submit(work, rows))
			if item is None:
				break
			rows, inputs, measured = item
			inputs = {name: value.to(device, non_blocking=pinned) for name, value in inputs.items()}
			bound.copied()
			yield (rows, convert(inputs["wire"]) if convert is not None and "wire" in inputs else inputs, *measured)
	finally:
		stop.set()
		pool.shutdown(wait=False, cancel_futures=True)


def converts_on_device(device):
	"""Whether the update sends the decisions' bytes as recorded to the device and converts them there (CUDA)."""
	return device.type == "cuda"


def wire_for(decisions, device):
	"""decode_wire into memory the copy to `device` reads directly: pinned on CUDA (no staging copy; the caching host
	allocator's buffers, resident and reused, which let the decoding threads scale: records.decode_wire). A chunk of narrow
	records only (config.nk2_narrow) stays narrow, [N, NARROW_BYTES] (inputs_on_device converts it by its width)."""
	if decisions and all(is_narrow(d) for d in decisions):
		out = torch.empty((len(decisions), NARROW_BYTES), dtype=torch.uint8, pin_memory=device.type == "cuda")
		decode_wire_narrow(decisions, out=out.numpy())
		return out
	out = torch.empty((len(decisions), IN_BYTES), dtype=torch.uint8, pin_memory=device.type == "cuda")
	decode_wire(decisions, out=out.numpy())
	return out


def share_weight(day, side, config):
	"""The schedule credit's share weight [N] at each decision's day: share_weight_start + share_weight_per_day x day,
	the rate scaled by the map's side (share_weight_side / side: a map twice as wide ramps half as fast), within 0..1."""
	rate = config.share_weight_per_day * (config.share_weight_side / side.clamp(min=1.0) if config.share_weight_side > 0 else 1.0)
	return (config.share_weight_start + rate * day).clamp(0.0, 1.0)


def batch_heroes(decoded):
	"""Our heroes in a decoded batch (decode_inputs' or decode_wire's), on the host."""
	return int(heroes_in(decoded).sum())


def sequence_heroes(steps):
	"""batch_heroes for a micro-batch of sequence_order's: steps x the most any one step holds, so that the whole batch's
	window budget holds for each step's share of it (model_v2.forward_steps)."""
	return lambda decoded: steps * int(heroes_in(decoded).reshape(steps, -1).sum(axis=1).max())


def sequence_order(stream, position, steps, size, micro_batches):
	"""A pass's rows as sequences of `steps` of a player's consecutive decisions (config.memory_steps): each run of one
	player's consecutive records (stream [N]: the game and player; position [N]: the record's place among the player's)
	cut into sequences from a random offset, the sequences shuffled and laid out a micro-batch at a time, step-major
	(step 0 of its sequences, then step 1, ...: model_v2.forward_steps' order). Whole minibatches of `size` rows only:
	the rows left over (a run's ends, a last partial minibatch) sit this pass out, another offset the next."""
	n = len(stream)
	by = np.lexsort((position, stream))  # (each player's records in their order)
	s, p = stream[by], position[by]
	new = np.ones(n, dtype=bool)
	new[1:] = (s[1:] != s[:-1]) | (p[1:] != p[:-1] + 1)
	bounds = np.append(np.flatnonzero(new), n)
	starts = np.concatenate([np.zeros(0, dtype=np.int64)] + [np.arange(a + np.random.randint(steps), b - steps + 1, steps) for a, b in zip(bounds[:-1], bounds[1:])])
	per_micro = size // micro_batches // steps
	usable = len(starts) - len(starts) % (per_micro * micro_batches)
	starts = np.random.permutation(starts)[:usable].reshape(-1, 1, per_micro)
	return by[(starts + np.arange(steps).reshape(1, steps, 1)).reshape(-1)]


def grad_split_probe(model, model_inputs, decode, device, fed, threads, choice, advantage, credited, game, repeats=3, chunk=256):
	"""(config.grad_split_probe; e5 for the user, 2026-11-24 12:36) the policy's gradient at the anchor, -sum(A x log p(the
	choice)) / rows over the trained set, on two random halves of the update's credited ROWS (the same games in both) and
	on two halves of its GAMES (disjoint), each split drawn `repeats` times: {"cos_rows": [...], "cos_games": [...]}. If the
	rows' halves agree far more than the games' do, consecutive steps over the same games agree on those games' luck."""
	params = [p for p in model.parameters() if p.requires_grad]
	rows = torch.nonzero(credited).squeeze(1).cpu().numpy()
	games = np.unique(game[rows])
	rng = np.random.default_rng(12345)

	def grad(subset):
		acc = [torch.zeros_like(p, dtype=torch.float32) for p in params]
		parts = [subset[i : i + chunk] for i in range(0, len(subset), chunk)]
		for part, raw in ((p_, r_) for p_, r_ in ((b[0], b[1]) for b in _prefetched(parts, decode, device, fed, threads))):
			index = torch.from_numpy(np.asarray(part)).to(device)
			out = model(model_inputs(raw))
			logp, _ = chosen_logp(out, {k: choice[k][index] for k in ("kind", "action", "index", "cell")})
			loss = -(advantage[index] * logp.float()).sum() / len(subset)
			for a, g in zip(acc, torch.autograd.grad(loss, params, allow_unused=True)):
				if g is not None:
					a.add_(g.float())
			del out, loss
		return torch.cat([a.reshape(-1) for a in acc])

	def cos(a, b):
		return float((a @ b) / (a.norm() * b.norm()).clamp(min=1e-30))

	out = {"cos_rows": [], "cos_games": [], "rows": int(len(rows)), "games": int(len(games))}
	for _ in range(repeats):
		perm = rng.permutation(rows)
		out["cos_rows"].append(cos(grad(np.sort(perm[: len(perm) // 2])), grad(np.sort(perm[len(perm) // 2 :]))))
		g_perm = rng.permutation(games)
		first = np.isin(game[rows], g_perm[: len(g_perm) // 2])
		out["cos_games"].append(cos(grad(rows[first]), grad(rows[~first])))
	return out


FS_MASKS = ("move_mask", "answer_mask", "hero_mask", "hero_alive", "turn_mask", "plan_mask", "move_battle", "answer_battle", "move_offer")  # (the foresight's row masks: a pad's 0)
PAD_PARTIAL = True  # (batch_by_game: a group's last micro-batch padded to full at weight 0; False: stepped eager, as built first)


def game_groups(game, rows, k):
	"""(config.batch_by_game) the update's games in k groups of whole games, balanced by their rows (the largest game first
	into the group with the fewest rows; ties: the first): [arrays of the games' ids], one a group, no group empty while
	there are games enough."""
	ids, counts = np.unique(game[rows], return_counts=True)
	load, groups = np.zeros(max(1, k), dtype=np.int64), [[] for _ in range(max(1, k))]
	for g, n in sorted(zip(ids.tolist(), counts.tolist()), key=lambda gn: (-gn[1], gn[0])):
		j = int(np.argmin(load))
		groups[j].append(g)
		load[j] += n
	return [np.array(gs, dtype=np.int64) for gs in groups if gs]


def game_order(stream, position, players, steps, micro_rows, k, equal_weight=False, windows=None, budget=None):
	"""(config.batch_by_game; the user, 2026-11-24 12:1x: no game in more than one backprop) one pass: the update's games
	(stream // players) in k groups of whole games (game_groups), each group ONE optimizer step. A group's rows as
	sequences of `steps` of a player's consecutive records (sequence_order's, from offset 0: a run's last len % steps rows,
	at most one a player and game with steps 2, left out and counted), shuffled, laid out micro-batch by micro-batch
	step-major in micro-batches of micro_rows rows (the last one of a group short: stepped eagerly by the caller, no graph
	of its own shape), its full micro-batches window-balanced (balance_order) when windows is given. equal_weight: each row's
	weight such that every game of a group weighs the same in it (rows / games / the game's rows: their mean 1 over the
	group). Returns (order, [(first, last)] a group, [[(start, end)] its micro-batches, relative], weight [len(order)],
	stats)."""
	game = stream // players
	alive = np.arange(len(stream))
	order, bounds, splits, weight = [], [], [], []
	left_out, start = 0, 0
	per = max(1, micro_rows // steps)
	for games in game_groups(game, alive, k):
		mine = alive[np.isin(game, games)]
		by = mine[np.lexsort((position[mine], stream[mine]))]
		s, p = stream[by], position[by]
		new = np.ones(len(by), dtype=bool)
		new[1:] = (s[1:] != s[:-1]) | (p[1:] != p[:-1] + 1)
		edges = np.append(np.flatnonzero(new), len(by))
		seqs = []
		for a, b in zip(edges[:-1], edges[1:]):
			usable = (b - a) - (b - a) % steps
			left_out += (b - a) - usable
			seqs += [by[i : i + steps] for i in range(a, a + usable, steps)]
		seqs = [seqs[i] for i in np.random.permutation(len(seqs))]
		flags = [1.0] * len(seqs)
		if PAD_PARTIAL and seqs and len(seqs) % per:  # (the last micro-batch full: whole sequences of the group copied, at weight 0; no eager step, the recorded graph's shape)
			extra = per - len(seqs) % per
			seqs = seqs + [seqs[i % len(seqs)] for i in range(extra)]
			flags = flags + [0.0] * extra
		rows, live_rows = [], []
		for m in range(0, len(seqs), per):
			block = np.stack(seqs[m : m + per])  # [sequences, steps]
			rows.append(block.T.reshape(-1))  # (step-major)
			live_rows.append(np.repeat(np.array(flags[m : m + per])[None, :], steps, axis=0).reshape(-1))
		group = np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64)
		live_group = np.concatenate(live_rows) if live_rows else np.zeros(0)
		full = (len(group) // micro_rows) * micro_rows
		if windows is not None and budget is not None and full >= 2 * micro_rows:  # (the group's micro-batches window-balanced: by position, so a pad's weight moves with its row)
			moved = balance_order(np.arange(full), windows[group[:full]], steps, full, full // micro_rows, budget)[0]
			group[:full], live_group[:full] = group[:full][moved], live_group[:full][moved]
		parts = [(a, min(a + micro_rows, len(group))) for a in range(0, len(group), micro_rows)]
		real = live_group > 0
		if equal_weight and real.any():
			g_rows = game[group]
			ids, inverse, counts = np.unique(g_rows[real], return_inverse=True, return_counts=True)
			w = np.zeros(len(group))
			w[real] = real.sum() / len(ids) / counts[inverse]
			weight.append(w)
		else:
			weight.append(live_group.astype(np.float64))
		order.append(group)
		bounds.append((start, start + len(group)))
		splits.append(parts)
		start += len(group)
	order = np.concatenate(order) if order else np.zeros(0, dtype=np.int64)
	weight = np.concatenate(weight).astype(np.float32) if weight else np.zeros(0, dtype=np.float32)
	live = weight > 0
	ids, counts = np.unique(game[order][live], return_counts=True) if len(order) else (np.zeros(0), np.zeros(0, dtype=np.int64))
	stats = {"groups": len(bounds), "left_out": int(left_out), "rows": [b - a for a, b in bounds], "games": len(ids), "pads": int((~live).sum()),
		"game_rows_min": int(counts.min()) if len(counts) else 0, "game_rows_max": int(counts.max()) if len(counts) else 0,
		"weight_min": float(weight[live].min()) if live.any() else float("nan"), "weight_max": float(weight[live].max()) if live.any() else float("nan")}
	return order, bounds, splits, weight, stats


def balance_order(order, windows, steps, size, micro_batches, budget):
	"""The pass's order with each whole minibatch's sequences re-dealt among its micro_batches micro-batches by their
	windows (config.window_balance): a micro-batch holds `steps` x per sequences step-major (sequence_order's layout;
	steps 1: single rows), and its load is what sequence_heroes / batch_heroes measure, steps x its busiest step's
	windows. The aim is the fewest micro-batches over `budget`: while the minibatch's own load fits (steps x its busiest
	step's total <= micro_batches x budget), largest sequences first, each to the micro-batch with room whose load it
	raises least (ties: the first), per sequences a micro-batch; when it does not (e5, 2026-11-16: evening an over-full
	minibatch put EVERY micro-batch over), the heaviest sequences fill the fewest micro-batches k for which the rest
	fits the others, given up, and the rest are dealt as before among the others. A deal with more micro-batches over
	than as dealt is not taken (that minibatch stays as dealt). A sequence's rows stay together and in their step order.
	Deterministic: no draw from the update's random streams. (order, micro-batches over `budget` as dealt, after);
	minibatches not whole (fewer than size rows, or size not micro_batches x steps x per) are left as dealt."""
	if micro_batches <= 1 or size % (micro_batches * steps) or len(order) < size:
		return order, 0, 0
	per = size // micro_batches // steps
	order = order.copy()
	dealt = after = 0
	for first in range(0, len(order) - len(order) % size, size):
		block = order[first : first + size].reshape(micro_batches, steps, per)
		load_of = windows[block].astype(np.int64)  # [micro, steps, per]
		dealt += int((steps * load_of.sum(axis=2).max(axis=1) > budget).sum())
		as_dealt = int((steps * load_of.sum(axis=2).max(axis=1) > budget).sum())
		seqs = block.transpose(0, 2, 1).reshape(-1, steps)  # [micro x per, steps]: each sequence's rows
		seq_w = load_of.transpose(0, 2, 1).reshape(-1, steps)
		heaviest = np.argsort(-seq_w.max(axis=1), kind="stable")

		def deal(k):
			"""The heaviest k x per sequences fill micro-batches 0..k-1 in turn (given up), the rest dealt greedily among the
			others; (the micro-batches over the budget, the deal [micro, per, steps])."""
			loads = np.zeros((micro_batches, steps), dtype=np.int64)
			count = np.zeros(micro_batches, dtype=np.int64)
			out = np.empty((micro_batches, per, steps), dtype=order.dtype)
			for rank, s in enumerate(heaviest):
				if rank < k * per:
					m = rank // per
				else:
					room = k + np.flatnonzero(count[k:] < per)
					m = room[np.argmin((loads[room] + seq_w[s]).max(axis=1))]
				out[m, count[m]] = seqs[s]
				loads[m] += seq_w[s]
				count[m] += 1
			return int((steps * loads.max(axis=1) > budget).sum()), out

		total = seq_w.sum(axis=0)  # [steps]
		if steps * total.max() <= micro_batches * budget:  # (the minibatch fits: even loads)
			over, out = deal(0)
		else:  # (it does not: k given up, from the fewest for which the rest fits on aggregate, while that lowers the count)
			taken = np.cumsum(seq_w[heaviest], axis=0)  # [sequences, steps]
			k = next((j for j in range(1, micro_batches) if steps * (total - taken[j * per - 1]).max() <= (micro_batches - j) * budget), micro_batches)
			over, out = deal(k)
			while k < micro_batches - 1 and over > k:
				trial, trial_out = deal(k + 1)
				if trial > over:
					break
				k, over, out = k + 1, trial, trial_out
		if over > as_dealt:  # (never worse than as dealt)
			after += as_dealt
			continue
		after += over
		order[first : first + size] = out.transpose(0, 2, 1).reshape(-1)
	return order, dealt, after


def windows_for(rows, heroes, config):
	"""The hero windows a step's graph computes for a batch of `rows` decisions holding `heroes` of ours
	(model_v2.windows_of's budget): config.window_budget a decision, or None (every slot) when the batch has more."""
	budget = int(round(rows * config.window_budget))
	return budget if 0 < budget < rows * c.OWN_HEROES and heroes <= budget else None


# The parameter groups (docs/optimizer_plan.md, 2026-11-06), each an Adam group of its own: their gradient norms logged
# (campaign/grad_norm_<group>), each clipped apart (clip_gradients), the value heads' at their own rate
# (config.value_lr_factor), the trunk's, the embeddings' and the action types' bias at the trunk's momentum
# (config.trunk_beta1)
# (the advantage head, model_v2.AdvantageHead, is not among them since deploy 74, 2026-11-13: our own policy reads it at
# adv_gain logits a unit, up to ADV_CLIP a term, so it is a part of the acting policy and learns at the policy's rate
# under the KL control (the trunk group: learning_rate x lr_scale), not at the critic's 10x outside it)
VALUE_MODULES = ("value_hidden", "value_heads", "growth_heads", "end_head", "nkp")
# (the privileged critic its own group, last: the clips calibrated before it hold no clip for it, and its gradient
# never moves another group's clip; at the value heads' rate)
GRAD_GROUPS = ("trunk", "embeddings", "type", "value", "corrections", "privileged")
TRUNK_GROUPS = ("trunk", "embeddings", "type")


def parameter_groups(model):
	"""{group: [(name, parameter)]} over GRAD_GROUPS, each parameter in one, in the model's order: the prior corrections
	(model.prior_corrections), the value heads' (VALUE_MODULES), every embedding table's (nn.Embedding), the action
	types' bias (type_bias), the trunk the rest. A group may be empty (v1 has no value_hidden). The heads-only step's
	frozen set (model.heads_only_frozen: heads_only.freeze) is in none; any other parameter is in one whatever its
	requires_grad (features.night_gain's off by design: in the corrections' group as always)."""
	corrections = {id(p) for p in model.prior_corrections()}
	value = {id(p) for name in VALUE_MODULES if isinstance(getattr(model, name, None), torch.nn.Module) for p in getattr(model, name).parameters()}
	privileged = {id(p) for p in model.privileged.parameters()} if isinstance(getattr(model, "privileged", None), torch.nn.Module) else set()
	embeddings = {id(m.weight) for m in model.modules() if isinstance(m, torch.nn.Embedding)}
	groups = {name: [] for name in GRAD_GROUPS}
	frozen = getattr(model, "heads_only_frozen", ())  # (config.policy_heads_only's shared layers: never in the optimizer)
	for name, p in model.named_parameters():
		if name in frozen or name.startswith("aux_head."):  # (the auxiliary head: its own optimizer, model.aux_optimizer)
			continue
		group = "corrections" if id(p) in corrections else "privileged" if id(p) in privileged else "value" if id(p) in value else "embeddings" if id(p) in embeddings else "type" if name == "type_bias" else "trunk"
		groups[group].append((name, p))
	return groups


def group_lr(group, config, lr_scale=1.0):
	"""An Adam group's rate: learning_rate x the KL control's lr_scale, the value heads' x value_lr_factor (and without
	lr_scale unless config.value_lr_kl)."""
	if group.get("name") in ("value", "privileged"):
		return config.learning_rate * config.value_lr_factor * (lr_scale if config.value_lr_kl else 1.0)
	return config.learning_rate * lr_scale


def group_settings(name, config):
	"""A group's hyperparameters from the config (load_optimizer sets them again after a checkpoint's: its saved ones
	would win): weight decay on the corrections alone, the trunk's beta1 for TRUNK_GROUPS."""
	return {"name": name, "weight_decay": config.prior_decay if name == "corrections" else 0.0, "betas": (config.trunk_beta1 if name in TRUNK_GROUPS else 0.9, 0.999)}


def make_optimizer(model, config=CampaignConfig()):
	"""AdamW over parameter_groups' groups, each named (its "name") with its parameters' names (torch's "param_names", which
	the checkpoint keeps: load_optimizer matches moments by them). No weight decay but on the corrections of the model's
	fixed priors (model.prior_corrections: the object values' gains and deltas), decayed by config.prior_decay toward 0,
	the prior (the user, 2026-10-28: the regularization penalizes the change from Nullkiller2's values). Adam moves a
	weight ~lr a step when its gradient is consistent and the decay pulls lr x prior_decay x weight back, so a
	correction's weight settles near 1 / prior_decay under a steady push (its effect: CORRECTION_STEP times that) and
	near 0 under noise."""
	groups = [{"params": params, **group_settings(name, config)} for name, params in parameter_groups(model).items() if params]
	optimizer = torch.optim.AdamW(groups, lr=config.learning_rate)
	for group in optimizer.param_groups:
		group["lr"] = group_lr(group, config)
	return optimizer


def saved_parameter_names(saved, model, saved_keys):
	"""The names of a saved optimizer's parameters, in its numbering (its groups' order). Its groups' "param_names" since
	2026-11-06; before, two groups: the rest as the checkpoint's state_dict lists them but its buffers, the corrections
	as ours (prior_corrections' list: a new one takes its place in it)."""
	if all("param_names" in group for group in saved["param_groups"]):
		if any(len(group["param_names"]) != len(group["params"]) for group in saved["param_groups"]):
			raise ValueError("the checkpoint's optimizer groups name a different number of parameters than they hold")
		return [name for group in saved["param_groups"] for name in group["param_names"]]
	names = {id(p): name for name, p in model.named_parameters()}
	corrections = [names[id(p)] for p in model.prior_corrections()]
	present, buffers, skip = set(saved_keys), {name for name, _ in model.named_buffers()}, set(corrections)
	orders = [[key for key in saved_keys if key not in buffers and key not in skip and not key.startswith("aux_head.")], [name for name in corrections if name in present]]  # (the auxiliary head: never in this optimizer)
	if len(saved["param_groups"]) != len(orders):
		raise ValueError(f"the checkpoint's optimizer has {len(saved['param_groups'])} groups and no parameter names (2 expected)")
	for order, group in zip(orders, saved["param_groups"]):
		if len(order) != len(group["params"]):
			raise ValueError(f"the checkpoint's optimizer group has {len(group['params'])} parameters, its model {len(order)}")
	return [name for order in orders for name in order]


def migrate_subtypes(state, model):
	"""A checkpoint (state: its "model" and "optimizer") from before the subtype tables changed (2026-10-31: SUBTYPE_HASH
	rows each), for model, in place; returns the tables migrated.
	- The (object, subtype) pairs' tables (PAIR_ROWS: constants.OBJECT_PAIRS): each pair's row is its old hashed one,
	  exactly, Adam's moments too; PAIR_OTHER and PAIR_BLOCKED are the fresh model's
	- The options' (SUBTYPE_ROWS, still hashed): a pair's row is its old one's modulo SUBTYPE_BUCKETS (features.bucket),
	  each new row the mean of the old rows folded into it that a gradient ever reached (Adam's second moment above 0;
	  every row without the optimizer's state), its moments alike; a row none reached keeps the fresh model's"""
	own = model.state_dict()
	names = [n for n, v in state["model"].items() if n in own and v.dim() == 2 and v.shape[0] == c.SUBTYPE_HASH and own[n].shape[0] in (c.SUBTYPE_ROWS, c.PAIR_ROWS)]
	if not names:
		return []
	saved = state.get("optimizer")
	index = {}  # a parameter's key in the optimizer's state: its place in the saved optimizer's groups
	if saved:
		flat = [i for group in saved["param_groups"] for i in group["params"]]
		try:
			order = saved_parameter_names(saved, model, state["model"].keys())
		except ValueError:
			order = []
		if len(flat) == len(order):
			index = dict(zip(order, flat))
	pairs = list(c.OBJECT_PAIRS.items())
	for name in names:
		old = state["model"][name]
		device = old.device
		moments = saved["state"].get(index[name]) if name in index else None
		if own[name].shape[0] == c.PAIR_ROWS:  # (bucket(obj, obj, subtype) before: the pair's hashed row)
			rows = torch.tensor([row for _, row in pairs], device=device)
			hashed = torch.tensor([((o + 1) * 7919 + (o + 1) * 131 + t * 7) % c.SUBTYPE_HASH for (o, t), _ in pairs], device=device)

			def moved(table, fresh):
				out = fresh.to(device=device, dtype=table.dtype).clone()
				out[rows] = table[hashed]
				return out
		else:
			live = moments["exp_avg_sq"].sum(dim=1) > 0 if moments is not None else torch.ones(c.SUBTYPE_HASH, dtype=torch.bool, device=device)
			fold = (torch.arange(c.SUBTYPE_HASH, device=device) % c.SUBTYPE_BUCKETS)[live]
			count = torch.zeros(c.SUBTYPE_ROWS, device=device).index_add_(0, fold, torch.ones(len(fold), device=device)).unsqueeze(1)

			def moved(table, fresh):
				total = torch.zeros(c.SUBTYPE_ROWS, table.shape[1], device=device).index_add_(0, fold, table[live].float())
				return torch.where(count > 0, total / count.clamp(min=1), fresh.to(device).float()).to(table.dtype)

		state["model"][name] = moved(old, own[name])
		if moments is not None:
			for key in ("exp_avg", "exp_avg_sq"):
				moments[key] = moved(moments[key], torch.zeros_like(own[name]))
	return names


def load_optimizer(optimizer, model, saved, saved_keys):
	"""The optimizer's state from a checkpoint (saved: its state_dict; saved_keys: its model's state_dict keys, in their
	order). Adam's moments follow their parameters by name (saved_parameter_names) into whatever group make_optimizer
	puts them now (2026-11-06: two groups became GRAD_GROUPS' five): a model that has gained parameters since (schema 7:
	hire_worth) starts the new ones fresh, one that has lost some (2026-11-04: the question head's option_q,
	answer_fight, answer_join) drops theirs. The groups' hyperparameters stay the optimizer's, the config's (the
	checkpoint's would win in load_state_dict: a changed prior_decay or beta1 never applied to a resumed run)."""
	from .model_v2 import GROWN_INPUTS

	saved_names = saved_parameter_names(saved, model, list(saved_keys))
	fresh, gone = moments_by_name(optimizer, model, saved, saved_names, keep=GROWN_INPUTS)  # (a grown layer's moments kept for fit_moments to pad)
	fit_moments(optimizer, model)
	moved = sorted({group.get("name", "?") for group in optimizer.param_groups} - {group.get("name", "?") for group in saved["param_groups"]})
	if fresh or gone or moved:
		print(f"campaign optimizer: Adam's moments kept by name{' (new groups: ' + ', '.join(moved) + ')' if moved else ''}, fresh for the new parameters: {', '.join(fresh) or 'none'}; dropped for the gone: {', '.join(gone) or 'none'}", flush=True)


def zero_book_moment(optimizer, model):
	"""M's spellbook reset (model_v2.reset_book_row): Adam's first moment of buy_item.weight's spellbook row at 0, so the
	old direction does not walk the zeroed row on for some updates; its second moment kept (with both at 0 the bias
	correction makes the row's first steps ~3x a normal step). Logged."""
	from . import features as ft

	row = c.BUY_ARTIFACTS.index(ft.SPELLBOOK)
	p = model.buy_item.weight
	state = optimizer.state.get(p)
	if state and "exp_avg" in state:
		state["exp_avg"][row] = 0.0
	print(f"campaign: M's spellbook row reset at this load (buy_item.weight[{row}] = 0, its first moment 0{'' if state else ': no moments yet'})", flush=True)


def zero_recruit_moments(optimizer, model):
	"""M's RECRUIT reset (model_v2.reset_recruit_rows): Adam's first moments of recruit_head's last Linear's hero-target
	rows (weights and bias) at 0, their second kept (zero_book_moment's reason). Logged."""
	from .model_v2 import recruit_rows

	rows = recruit_rows(1)
	last = model.recruit_head[2]
	done = 0
	for p in (last.weight, last.bias):
		state = optimizer.state.get(p)
		if state and "exp_avg" in state:
			state["exp_avg"][rows] = 0.0
			done += 1
	print(f"campaign: M's RECRUIT hero rows reset at this load (recruit_head.2's rows {rows} = the garrison's, {done} first moments 0)", flush=True)


def fit_moments(optimizer, model):
	"""Adam's moments loaded for a parameter whose shape has changed since (optimizer.load_state_dict does not check, and
	the first step would fail): move_pair's first layer from before 2026-11-04's MOVE features moved with its weights
	(model_v2.move_pair_columns), any other started fresh (logged)."""
	from .model_v2 import move_pair_columns

	from .model_v2 import GROWN_INPUTS

	names = {id(p): name for name, p in model.named_parameters()}
	for group in optimizer.param_groups:
		for p in group["params"]:
			state = optimizer.state.get(p)
			if not state or "exp_avg" not in state or state["exp_avg"].shape == p.shape:
				continue
			name = names.get(id(p), "?")
			old = state["exp_avg"]
			if name == "move_pair.up.weight" and move_pair_columns(state["exp_avg"], fold=False).shape == p.shape:
				for key in ("exp_avg", "exp_avg_sq"):
					state[key] = move_pair_columns(state[key], fold=False)
				print(f"campaign optimizer: {name}'s moments moved to its inputs now (model_v2.move_pair_columns)", flush=True)
			elif name in GROWN_INPUTS and old.dim() == 2 and old.shape[0] == p.shape[0] and old.shape[1] < p.shape[1]:
				# (schema 21: a layer's new input columns, at the end and at 0 as model_v2.pad_new_inputs puts them, with moments
				# 0 there; its old columns keep theirs (deploy 76's 12th column started its whole layer's moments fresh))
				for key in ("exp_avg", "exp_avg_sq"):
					state[key] = torch.cat([state[key], state[key].new_zeros(p.shape[0], p.shape[1] - state[key].shape[1])], dim=1)
				print(f"campaign optimizer: {name}'s moments padded with 0 for its {p.shape[1] - old.shape[1]} new input columns", flush=True)
			else:
				del optimizer.state[p]
				print(f"campaign optimizer: {name}'s moments did not fit its shape {tuple(p.shape)}: fresh", flush=True)


def value_fit(predicted, actual):
	"""The 7-day head's fit, both off the share prior: the correlation of its forecasts with what then happened, and each
	one's spread (std): a negative explained variance is noise (correlation ~0) or overconfidence (correlation > 0,
	the forecasts' spread above the correlation x the outcomes')."""
	ok = np.isfinite(actual) & np.isfinite(predicted)
	if ok.sum() < 3:
		return {"value_corr": float("nan"), "value_spread": float("nan"), "label_spread": float("nan")}
	p, a = predicted[ok], actual[ok]
	return {"value_corr": float(np.corrcoef(p, a)[0, 1]) if p.std() > 0 and a.std() > 0 else 0.0, "value_spread": float(p.std()), "label_spread": float(a.std())}


def keeps_cache(config):
	"""(config.critic_keep_cache; e5 for the user, 2026-11-20 and 2026-11-21: the card's memory flat, a fixed level under
	cuda_memory_fraction's cap) the card's cache kept between updates in the critic stage and in the policy stage, not
	emptied after each; elsewhere (joint, critic_own: unmeasured) emptied as before."""
	return bool(getattr(config, "critic_keep_cache", False)) and getattr(config, "stage", "joint") in ("critic", "policy")


def gpu_held(device, release=False, empty=True):
	"""On Apple's GPU: the memory the process holds there (MB); release: its cached blocks freed after. The batches'
	shapes vary (windows only for the heroes present) and MPS keeps a block of every size it saw: the update held ~8 GB
	more than it used (2026-10-28), next to the battle learner's, and the machine swapped. Freeing them every step
	doubled the update's time; the update process sets MPS's low watermark instead (learner.MPS_LOW_WATERMARK), so the
	allocator frees them itself when it holds too much."""
	if device.type == "cuda":  # the update's peak of live tensors (the card shows the allocator's reserve, which keeps the peak)
		held = torch.cuda.max_memory_allocated(device) / 2**20
		if release:
			torch.cuda.reset_peak_memory_stats(device)
			if empty:  # (keeps_cache: the peak's statistics reset, the cache kept)
				torch.cuda.empty_cache()
		return held
	if device.type != "mps":
		return 0.0
	held = torch.mps.driver_allocated_memory() / 2**20
	if release:
		torch.mps.empty_cache()
	return held


# The KL control judges the update's KL by the mean of its last minibatches' (k3 estimates): one minibatch's is noise
# (2026-10-28 review: 15% of v15-window's updates stopped early, 99% of them with a mean KL under half the stop line)
KL_WINDOW = 4


def head_loss(logits, targets, valid, count=None):
	"""[heads] each head's cross-entropy against its soft targets, over the decisions that have one (valid): its sum over
	them / their count (count: the whole minibatch's, for one micro-batch of it)."""
	loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none") * valid
	return loss.sum(dim=0) / (valid.sum(dim=0) if count is None else count).clamp(min=1)


HEAD_SCALE_EPS = 1e-4  # (config.head_scale) a head's target variance floor, on its 0..1 scale (a spread of 0.01)
HEAD_SCALE_RAMP = 20  # updates over which the heads' weights go from 1 (and growth_weight) to head_weights' (Adam's second moments adapt over ~1,000 steps)
HEAD_SCALE_MEMORY = 0.8  # the running variance's share of the old estimate at each update
# (config.head_scale_by "residual") each head's fresh excess loss, averaged at this memory an update (the plan's 0.9),
# floored at HEAD_RESIDUAL_EPS (the share-change heads' ~5e-4); the variances that scale the weights to the old total
# at a slower memory: at 0.8 the total, V_end's spread most of it, swung every head's weight with the batch
HEAD_RESIDUAL_MEMORY = 0.9
HEAD_RESIDUAL_EPS = 1e-5
HEAD_SCALE_SLOW_MEMORY = 0.98


def head_weights(variances, ramp, growth_weight, eps=HEAD_SCALE_EPS, residuals=None):
	"""(config.head_scale) Each value head's weight in the value loss, {"share": [V2, V5, V7], "growth": [G2, G5, G7],
	"end": [Vend]}: inversely to its targets' variance (each head's loss, a constant prediction's, equally large), scaled
	so the heads' losses at a constant prediction add up to what they did at the old weights (1, growth_weight, 1): the
	value loss keeps its size against the policy's and the teacher's, only its split between the heads changes; and ramp
	(0..1) of the way from the old weights. variances: the same layout (a missing head keeps its old weight).
	2026-11-02: V_end's targets spread 0.097 on the 0..1 scale and the share-change heads' 0.010-0.017, V_end's loss at
	a constant prediction 35-100x theirs: the share-change heads were near-constant after a day.
	residuals (config.head_scale_by "residual", docs/optimizer_plan.md step 7): inversely to each head's running fresh
	excess loss instead, its residual (a head learning well gets more of the shared layers, one whose residual stays
	large, the long horizons and V_end, less), scaled the same way."""
	old = {"share": [1.0] * c.N_VALUE_OFFSETS, "growth": [growth_weight] * c.N_VALUE_OFFSETS, "end": [1.0]}
	for name, base in (("share_daily", 1.0), ("growth_daily", growth_weight)):  # (config.critic_days: the daily heads, at their own width)
		if variances is not None and variances.get(name) is not None:
			old[name] = [base] * len(variances[name])
	known = lambda table, name, k: table is not None and table.get(name) is not None and k < len(table[name]) and table[name][k] == table[name][k]  # noqa: E731 (nan: unknown)
	pairs = [(name, k) for name in old for k in range(len(old[name])) if known(variances, name, k) and (residuals is None or known(residuals, name, k))]
	if not pairs:
		return old
	baseline = sum(old[name][k] * variances[name][k] for name, k in pairs)
	raw = {(name, k): old[name][k] / (variances[name][k] + eps if residuals is None else max(residuals[name][k], HEAD_RESIDUAL_EPS)) for name, k in pairs}
	scale = baseline / max(sum(raw[p] * variances[p[0]][p[1]] for p in pairs), 1e-12)
	out = {name: list(values) for name, values in old.items()}
	for name, k in pairs:
		out[name][k] = (1 - ramp) * old[name][k] + ramp * scale * raw[(name, k)]
	return out


def running(old, measured, memory):
	"""{name: [values]}: measured blended into old at memory, list by list (a name old lacks, or has at another length,
	starts at measured; a value not measured, nan, keeps the old one)."""
	old = old or {}
	blend = lambda o, m: o if m != m else memory * o + (1 - memory) * m  # noqa: E731
	return {name: [blend(o, m) for o, m in zip(old[name], values)] if old.get(name) is not None and len(old[name]) == len(values) else list(values) for name, values in measured.items()}


def value_readout_rms(model):
	"""The value heads' readouts' root mean square (value_heads', growth_heads', end_head's weights): they start at 0, so
	how far the critic has come (docs/optimizer_plan.md step 1: 0.006-0.012 after 1,300 updates at the policy's rate)."""
	weights = [getattr(model, name).weight for name in ("value_heads", "growth_heads", "end_head") if isinstance(getattr(model, name, None), torch.nn.Linear)]
	if not weights:
		return float("nan")
	with torch.no_grad():
		return float(torch.cat([w.detach().flatten().float() for w in weights]).pow(2).mean().sqrt())


def masked_variance(t, valid):
	"""[heads] each column's variance over its valid rows (0 with fewer than 2)."""
	n = valid.sum(dim=0)
	mean = (t * valid).sum(dim=0) / n.clamp(min=1)
	return torch.where(n > 1, (((t - mean) ** 2) * valid).sum(dim=0) / n.clamp(min=1), torch.zeros_like(n))


def excess_loss(logits, targets):
	"""Each head's cross-entropy against its soft targets above the targets' own entropy (its floor): 0 when the head
	predicts its target exactly."""
	floor = -(torch.special.xlogy(targets, targets) + torch.special.xlogy(1 - targets, 1 - targets))
	return F.binary_cross_entropy_with_logits(logits, targets, reduction="none") - floor


# A step's metrics, in ppo_update's order: value the heads' loss at their own weights (comparable whatever head_scale
# does), value_weighted at head_scale's (what the update takes)
STEP_PARTS = ("policy", "value", "entropy", "below_floor", "clip_fraction", "kl", "teacher_kl", "teacher_ce", "value_weighted", "teacher_outside", "value_privileged", "adv_loss", "nkp_loss", "link_loss")
# The teacher's outputs its KL reads (teacher_kl), put in each micro-batch as "t:<name>"
TEACHER_OUTPUTS = ("type_logp", "option_logp") + tuple(output for output, _ in HEADS.values())


def teacher_kl(out, batch):
	"""KL(teacher || model) of each decision [N] (config.teacher_kl): a turn decision's, over the action type plus each
	type's table weighted by the teacher's p(type); a question's whose answers the teacher learned (records.
	TEACHER_QUESTIONS: yes/no, selection, level up), over its options; 0 for the others (exchanges, the other
	questions: there the teacher's outputs are its untrained start, which the KL would pull the answers to). An entry
	the teacher gives no probability adds nothing (both models see the same legal masks); the model's
	log-probabilities are floored at -50 there."""
	def part(t, s):
		p = t.exp()
		return torch.where(p > 0, p * (t - s.clamp(min=-50.0)), torch.zeros_like(p)).sum(dim=-1)

	kind = batch["kind"]
	n = kind.shape[0]
	t_type = batch["t:type_logp"]
	kl = part(t_type, out["type_logp"])
	p_type = t_type.exp()
	for a, (output, _) in HEADS.items():
		kl = kl + p_type[:, a] * part(batch["t:" + output].reshape(n, -1), out[output].reshape(n, -1))
	answered = (kind == c.DecisionKind.YES_NO) | (kind == c.DecisionKind.SELECT) | (kind == c.DecisionKind.LEVEL_UP)  # (records.TEACHER_QUESTIONS)
	return torch.where(kind == c.DecisionKind.TURN, kl, torch.where(answered, part(batch["t:option_logp"], out["option_logp"]), torch.zeros_like(kl)))


def signal_ratio(optimizer):
	"""The median over the weights that have had a gradient of |m| / sqrt(v) in Adam's state, bias-corrected (1: the
	steps' gradients agree, 0: they cancel out; battle_model.train.signal_ratio's, without the ~half of this model's
	weights no gradient reaches, embedding rows of ids never seen, which held its median at 0)."""
	ratios = []
	for group in optimizer.param_groups:
		if "betas" not in group:  # (not Adam: no such state)
			continue
		beta1, beta2 = group["betas"]
		for p in group["params"]:
			state = optimizer.state.get(p, {})
			if "exp_avg" in state:
				step = float(state["step"])
				v = state["exp_avg_sq"].flatten() / (1 - beta2**step)
				live = v > 0
				ratios.append((state["exp_avg"].flatten()[live] / (1 - beta1**step)).abs() / v[live].sqrt())
	return float(torch.cat(ratios).median()) if ratios else float("nan")


NOISE_PHASES = (("days 1-14", 1, 14), ("days 15-35", 15, 35), ("days 36+", 36, 10**6))  # loss_noise's, by the decisions' day


def charge_loops(advantage, credited, loops, charge):
	"""The loop charge (config.loop_charge): the advantage less `charge` on the credited rows inside a loop (loops: each
	row's labels.LOOP_* type, 0 none), after its standardization, so no centering spreads it onto the other rows; and the
	readings: the charge, the charged rows' share of the credited ones (and each type's), their mean advantage before it.
	charge 0: the same tensor's values, bit for bit."""
	flagged = credited & (loops > 0)
	n = max(int(credited.sum()), 1)
	stats = {"loop_charge": float(charge), "loop_share": int(flagged.sum()) / n, "loop_adv_before": float(advantage[flagged].mean()) if int(flagged.sum()) else float("nan")}
	stats.update({f"loop_share_{t}": int((credited & (loops == t)).sum()) / n for t in (1, 2, 3)})
	if charge == 0.0:
		return advantage, stats
	return advantage - charge * flagged.to(advantage.dtype), stats


def standardized(values):
	"""values [N] less their mean over the finite ones, over their standard deviation; nan stays nan."""
	known = np.isfinite(values)
	if known.sum() < 2:
		return values
	return ((values - values[known].mean()) / (values[known].std() + 1e-8)).astype(np.float32)


def loss_noise(model, decisions, decode, convert, device, t, config, rows=128, samples=12):
	"""The gradient noise scale of each loss term, by the decisions' day: tr(cov) / |mean|^2 of the term's gradient over
	`samples` micro-batches of `rows` decisions (McCandlish et al. 2018's B_simple; |mean|^2 less its bias, tr(cov) / samples),
	times rows: the batch, in decisions, at which the term's gradient noise equals its signal; inf where no signal shows.
	The user's question (2026-10-31): our empire value's growth against our share of all, early and late. Terms:
	  policy         the clipped surrogate with the update's advantage (the credit the policy follows)
	  policy_share   the same with the 7-day share's Monte Carlo advantage: our share at the end of day d + 7 - V7
	  policy_growth  the same with our value's 7-day growth's: its log growth (the growth heads' 0..1 scale) - G7
	  value_share, value_growth, value_end   the value heads' losses
	t: the update's tensors (choice, advantage, credited, unsound, targets, share_valid; growth, growth_valid; end, end_valid;
	labels: the real shares; growth_real: the real log values). The weights are left as they were (torch.autograd.grad)."""
	params = [p for p in model.parameters() if p.requires_grad]
	day = np.array([d.day for d in decisions])
	result = {}
	for phase, first, last in NOISE_PHASES:
		pool = np.nonzero((day >= first) & (day <= last))[0]
		if len(pool) < 2 * rows:
			continue
		rng = np.random.default_rng(len(pool))
		sums, squares, n = {}, {}, 0
		for _ in range(samples):
			chunk = np.sort(rng.choice(pool, rows, replace=False))
			raw = decode(chunk)
			inputs = {name: torch.from_numpy(value).to(device) for name, value in raw.items()} if isinstance(raw, dict) else convert(torch.as_tensor(raw).to(device))  # (as_tensor: decode's wire is wire_for's tensor, or an array)
			sub = torch.from_numpy(chunk).to(device)
			keep = (~t["unsound"][sub]).float()
			out = model(inputs)
			old = t["choice"]["old_logp"][sub]
			logp, _ = chosen_logp(out, {k: t["choice"][k][sub] for k in ("kind", "action", "index", "cell")})
			ratio = (torch.where(keep > 0, logp, old) - old).exp()

			def surrogate(a, valid):
				w = keep * valid
				return -(torch.minimum(ratio * a, ratio.clamp(1 - config.clip, 1 + config.clip) * a) * w).sum() / w.sum().clamp(min=1)

			now = out["phi"].detach().float().clamp(min=PHI_FLOOR).log()
			share7, real7 = t["labels"][sub, -1], t["growth_real"][sub, -1]
			grown7 = ((real7 - now).clamp(-GROWTH_CAP, GROWTH_CAP) + GROWTH_CAP) / (2 * GROWTH_CAP)
			terms = {
				"policy": surrogate(t["advantage"][sub], t["credited"][sub]),
				"policy_share": surrogate((share7 - torch.sigmoid(out["value_logit"][:, -1].float()).detach()).nan_to_num(0.0), torch.isfinite(share7).float()),
				"policy_growth": surrogate((grown7 - torch.sigmoid(out["growth_logit"][:, -1].float()).detach()).nan_to_num(0.0), torch.isfinite(real7).float()),
				"value_share": head_loss(out["value_logit"], t["targets"][sub], t["share_valid"][sub]).sum(),
			}
			if "growth" in t:
				scaled = ((t["growth"][sub] - now.unsqueeze(-1)).clamp(-GROWTH_CAP, GROWTH_CAP) + GROWTH_CAP) / (2 * GROWTH_CAP)
				terms["value_growth"] = head_loss(out["growth_logit"], scaled, t["growth_valid"][sub]).sum()
			if "end" in t:
				terms["value_end"] = head_loss(out["end_logit"].unsqueeze(-1), t["end"][sub].unsqueeze(-1), t["end_valid"][sub].unsqueeze(-1)).sum()
			for name, term in terms.items():
				grads = torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)
				flat = torch.cat([(g if g is not None else torch.zeros_like(p)).flatten().float() for g, p in zip(grads, params)])
				sums[name] = flat if name not in sums else sums[name] + flat
				squares[name] = flat * flat if name not in squares else squares[name] + flat * flat
			n += 1
			del out, terms, logp, ratio
		for name in sums:
			mean = sums[name] / n
			trace = float(((squares[name] / n - mean * mean).sum()) * n / (n - 1))
			signal = float((mean * mean).sum()) - trace / n
			result[f"{name} {phase}"] = trace / signal * rows if signal > 0 else float("inf")
	return result


def micro_loss(out, batch, config, foresight_config=None, split=False, privileged=None):
	"""A micro-batch's loss and metrics from the model's outputs and its rows, for the eager step and the recorded one
	alike (graphs.StepGraph): (loss, STEP_PARTS [len], the foresight's parts [len(PART_NAMES)] or None, the foresight's
	share of the loss or None); split: and the loss's terms ({name: tensor}, their sum the loss: gradient_check's).
	batch: tensors on the device, each a row of the micro-batch (kind, action,
	index, cell, old_logp, keep, advantage, credited, targets, share_valid, anchor; growth, growth_valid; end, end_valid;
	"fs:<label>": the foresight's), and its minibatch's counts (count_credit, count_keep, count_share, count_growth,
	count_end) and its share of the minibatch ("share"): the micro-batches' gradients add up to the minibatch's.
	privileged: the model's PrivilegedCritic, trained here on the batch's rivals ("priv_*", train.ppo_update's) at the
	share heads' and V_end's own losses, every input detached (its loss reaches only its own weights); logged as
	value_privileged (those heads' mean)."""
	from .foresight import PART_NAMES, ForesightConfig, foresight_loss

	keep = batch["keep"]
	logp, entropy = chosen_logp(out, {k: batch[k] for k in ("kind", "action", "index", "cell")})
	logp = torch.where(keep > 0, logp, batch["old_logp"])
	ratio = (logp - batch["old_logp"]).exp()
	a, credit = batch["advantage"], keep * batch["credited"]
	policy = -(torch.minimum(ratio * a, ratio.clamp(1 - config.clip, 1 + config.clip) * a) * credit).sum() / batch["count_credit"]
	# (config.head_scale: each head at its weight, "w:share" "w:growth" "w:end", train.head_weights; the denominator stays the
	# old weights' sum, the weights keeping the heads' total)
	value, heads = head_loss(out["value_logit"], batch["targets"], batch["share_valid"], batch["count_share"]), float(c.N_VALUE_OFFSETS)
	own = value.sum()  # (each head at its own weight: the value_loss logged, comparable whatever head_scale does)
	value = (value * batch["w:share"]).sum() if "w:share" in batch else own
	if "growth" in batch:  # our value's log growth from the decision, on the heads' 0..1 scale
		now = out["phi"].detach().clamp(min=PHI_FLOOR).log().unsqueeze(-1)
		scaled = ((batch["growth"] - now).clamp(-GROWTH_CAP, GROWTH_CAP) + GROWTH_CAP) / (2 * GROWTH_CAP)
		grown = head_loss(out["growth_logit"], scaled, batch["growth_valid"], batch["count_growth"])
		own = own + config.growth_weight * grown.sum()
		value = value + ((grown * batch["w:growth"]).sum() if "w:growth" in batch else config.growth_weight * grown.sum())
		heads += config.growth_weight * c.N_VALUE_OFFSETS
	if "end" in batch:  # V_end, at a share head's weight
		ended = head_loss(out["end_logit"].unsqueeze(-1), batch["end"].unsqueeze(-1), batch["end_valid"].unsqueeze(-1), batch["count_end"].unsqueeze(-1))
		own = own + ended.sum()
		value = value + ((ended * batch["w:end"]).sum() if "w:end" in batch else ended.sum())
		heads += 1.0
	value, own = value / heads, own / heads
	privileged_part = torch.zeros((), device=keep.device)
	if privileged is not None and "priv_rivals" in batch:  # (the privileged critic: on top of the critic, detached)
		corr = privileged(out["value_hidden"].detach(), batch["priv_rivals"], batch["priv_mask"], batch["priv_share"])
		k = c.N_VALUE_OFFSETS
		privileged_part = head_loss(out["value_logit"].detach() + corr[:, :k], batch["targets"], batch["share_valid"], batch["count_share"]).sum()
		if "end" in batch:
			privileged_part = privileged_part + head_loss((out["end_logit"].detach() + corr[:, k]).unsqueeze(-1), batch["end"].unsqueeze(-1), batch["end_valid"].unsqueeze(-1), batch["count_end"].unsqueeze(-1)).sum()
		privileged_part = privileged_part / (k + (1 if "end" in batch else 0))  # (its heads' mean: the share heads and V_end)
	bonus = (entropy * keep).sum() / batch["count_keep"]
	floor = (torch.relu(config.entropy_floor - entropy) * keep).sum() / batch["count_keep"]  # only decisions below it
	# (the value's and the foresight's weights from the learner's loss shares, "lw:value" "lw:foresight"; 1 without)
	loss = policy + config.value_weight * value * batch.get("lw:value", 1.0) - config.entropy_weight * bonus + config.entropy_floor_weight * floor + privileged_part
	teacher_part = torch.zeros((), device=keep.device)
	if "t:type_logp" in batch:  # the teacher's KL (ppo_update's teacher), at its weight (a tensor: a recorded step reads it)
		teacher_part = (teacher_kl(out, batch) * keep).sum() / batch["count_keep"]
		loss = loss + batch["teacher_weight"] * teacher_part
	advice_part = torch.zeros((), device=keep.device)
	outside_part = torch.zeros((), device=keep.device)
	if "advice_action" in batch:  # Nullkiller2's advice (config.nk2_advice): its choice's cross-entropy, at the teacher's weight
		advised = batch["advised"] * keep
		# (schema 16's: a whole stack legal only as a swap, new since; Advice.cpp's nearest move took it for a hero's last
		# stack, which Nullkiller2 never moves whole, and taught two heroes to swap their stacks back and forth)
		swapping = None if config.nk2_new_advice else swap_only_moves(out, batch["advice_action"], batch["advice_index"])
		if swapping is not None:
			advised = advised * (~swapping).float()
		advice_logp, _ = chosen_logp(out, {"kind": batch["kind"], "action": batch["advice_action"], "index": batch["advice_index"], "cell": batch["advice_cell"]})
		accepted = None
		if "accept_types" in batch:  # (and every other entry that follows it there, advice.teacher_sets: their summed probability)
			advised_own = torch.where(batch["advice_has"], advice_logp.clamp(min=-1e4), torch.full_like(advice_logp, -1e4)).unsqueeze(1)
			valid = batch["accept_valid"] if config.nk2_new_advice else batch["accept_valid"] & ~swap_only_moves(out, batch["accept_types"], batch["accept_index"])
			accepted = entries_logp(out, batch["accept_types"], batch["accept_index"], valid)
			advice_logp = torch.logsumexp(torch.cat([advised_own, accepted], dim=1), dim=1)
			advised = advised * (advice_logp > -1e3).float()  # (a row none of whose entries is legal any more: none)
		# among what it could have asked for there (TEACHER_SPAN), not among everything we can do
		span_logp = teacher_span_logp(out, batch["kind"], batch["advice_action"], accepted, batch.get("accept_types"), batch["exchange_multi"] if "exchange_multi" in batch else config.exchange_span_multi)
		advice_logp = advice_logp - span_logp
		advice_part = -(torch.where(advised > 0, advice_logp, torch.zeros_like(advice_logp)) * advised).sum() / batch["count_advised"]
		outside_part = ((1.0 - span_logp.detach().exp()) * advised).sum() / batch["count_advised"]
		if not (getattr(config, "teacher_model_only", False) and "t:type_logp" in batch):  # (config.teacher_model_only: a reading, not a loss, beside a model teacher)
			loss = loss + batch["teacher_weight"] * advice_part
	# The advantage head (config.adv_weight; stage 1: the policy reads none of it): its prediction for the choice taken
	# against the advantage the policy term takes, on the rows the policy credits; its inputs detached (model_v2.
	# AdvantageHead), so this reaches its own weights alone. 0: nothing computed
	adv_part = torch.zeros((), device=keep.device)
	if config.adv_weight > 0 and "adv_type" in out:
		predicted, _ = advantage_of(out, batch["action"], batch["index"])
		a = batch.get("adv_target", a)  # (config.loop_charge: the head learns the advantage without the charge; the policy reads the head)
		answered = credit * (batch["action"] >= 0).float()
		adv_part = (((predicted.float() - a) ** 2) * answered).sum() / batch["count_credit"]
		loss = loss + config.adv_weight * adv_part
	# The auxiliary head (aux_head.py, the user 2026-11-24: it only learns, nothing reads it): squared error of its
	# prediction for the choice taken against the shares to the END of the turn, the mean over the answered rows at the
	# micro-batch's share of the minibatch; its inputs detached and its weights in no other optimizer: its own alone
	if "aux_type" in out and "fs:aux" in batch:
		from .aux_head import aux_of

		answered = (batch["action"] >= 0).float() * batch["game_w"] if "game_w" in batch else (batch["action"] >= 0).float()  # (config.game_equal_weight: each game equal)
		error = ((aux_of(out, batch["action"], batch["index"]).float() - batch["fs:aux"].float()) ** 2).sum(dim=-1)
		loss = loss + batch["share"] * (error * answered).sum() / answered.sum().clamp(min=1.0)
	# nk_predict's head (config.nk_predict_weight; stage 1: nothing reads it): its loss on the blind pass's rows (model_v2.
	# nk_blind: the targets came out with the predictions), a mean there, at the micro-batch's share of the minibatch as
	# the foresight's; it reaches the head's own weights alone. 0: nothing computed
	nkp_part = torch.zeros((), device=keep.device)
	if config.nk_predict_weight > 0 and "nkp_move" in out:
		from .nk_predict import loss as nk_loss

		nkp_part, _ = nk_loss({k: v for k, v in out.items() if k.startswith("nkp_")}, {k[4:]: v for k, v in out.items() if k.startswith("nkt:")})
		loss = loss + config.nk_predict_weight * batch["share"] * nkp_part
	# The link loss (config.critic_net, critic.py): the policy's state mapped onto the separate critic's (its target
	# detached: the critic's state as the update started), on the critic's rows of the minibatch alone
	link_part = torch.zeros((), device=keep.device)
	if "link_pred" in out and "link_target" in batch:
		err = ((out["link_pred"].float() - batch["link_target"].float()) ** 2).mean(dim=-1)
		link_part = (err * batch["link_valid"]).sum() / batch["count_link"]
		loss = loss + config.link_weight * link_part * batch.get("lw:link", 1.0)  # (the learner's loss shares: the link's in the value's place)
	fs_parts = fs_share = None
	labels = {name[3:]: value for name, value in batch.items() if name.startswith("fs:")}
	if labels and "fs_turn" in out:
		fs_config = foresight_config or ForesightConfig()
		# (config.foresight_minibatch_counts: the minibatch's counts in the batch; each part then sums over this
		# micro-batch's labels over the minibatch's count, already its share of the minibatch's mean)
		fs_counts = {name[9:]: value for name, value in batch.items() if name.startswith("count_fs:")} or None
		fs_loss, parts = foresight_loss(out, labels, fs_config, fs_counts)
		fs_row_share = batch["share"] if fs_counts is None else 1.0
		fs_share = fs_row_share * fs_loss * batch.get("lw:foresight", 1.0)
		loss = loss + fs_share
		fs_parts = torch.stack([parts[name].detach().float() for name in PART_NAMES])
	drift = logp.detach() - batch["anchor"]
	metrics = torch.stack([
		policy.detach(),
		own.detach(),
		bonus.detach(),
		((entropy < config.entropy_floor).float() * keep).sum() / batch["count_keep"],  # below_floor
		(((ratio - 1).abs() > config.clip).float() * keep).sum() / batch["count_keep"],  # clip_fraction
		(((drift.exp() - 1) - drift) * keep).sum() / batch["count_keep"],  # kl: k3, before this step
		teacher_part.detach(),  # teacher_kl
		advice_part.detach(),  # teacher_ce
		value.detach(),  # value_weighted
		outside_part,  # teacher_outside: our probability outside what the teacher's label is weighed against
		privileged_part.detach(),  # value_privileged: the privileged critic's loss, its heads' mean at their own weights
		adv_part.detach(),  # adv_loss: the advantage head's squared error (0 with config.adv_weight 0)
		nkp_part.detach(),  # nkp_loss: nk_predict's head's loss on its blind rows (0 with config.nk_predict_weight 0)
		link_part.detach(),  # link_loss: the policy's state against the critic's on the critic's rows (0 without config.critic_net)
	]).float()
	if split:  # (each term at weight 1 against the learner's loss shares, the loss_weights it sets: the plan's apart too;
		# the privileged critic's not among them: it reaches its own weights only)
		terms = {
			"policy": policy, "value": config.value_weight * value,
			"entropy": config.entropy_floor_weight * floor - config.entropy_weight * bonus, "teacher": teacher_part + advice_part,
		}
		if fs_share is not None:
			terms["foresight"], terms["plan"] = fs_row_share * fs_loss, fs_row_share * fs_config.weight * parts["plan"]
		if config.adv_weight > 0 and "adv_type" in out:
			terms["advantage"] = config.adv_weight * adv_part
		if config.nk_predict_weight > 0 and "nkp_move" in out:
			terms["nk_predict"] = config.nk_predict_weight * batch["share"] * nkp_part
		if "link_pred" in out and "link_target" in batch:  # (grad_raw_link: its gradient's norm, at its weight, to size it)
			terms["link"] = config.link_weight * link_part
		return loss, metrics, fs_parts, fs_share, terms
	return loss, metrics, fs_parts, fs_share


NKP_PREPASS = 8  # nk_predict's fit (config.nk_predict_weight): read on the prepass's first this many chunks


CRITIC_SPLIT_GAMES = os.environ.get("ALPHA_CRITIC_SPLIT_GAMES", "") == "1"  # (the Mac's, e5 2026-11-28: a whole-games step's chunk never above critic_batch rows; a 220-row game with its gradient did not fit Apple's GPU at 5.3 GB. Unset: a game alone may be a larger chunk, as before)
MPS_EMPTY_EACH_CHUNK = os.environ.get("ALPHA_MPS_EMPTY_EACH_CHUNK", "") == "1" and torch.backends.mps.is_available()  # (the Mac's, e5 2026-11-28 14:52: a critic take of 47 games (104 chunks) ran out at 6.0 GB where 31 games (79 chunks) fit: the cache grew with the chunks' sizes. Unset: nothing)
MPS_RELEASE_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runtime", "mps_release")


def mps_release_every(path=None):
	"""(the Mac's, e5 2026-11-30) (N, M) from the file's two numbers: Apple's GPU cache given back after every N chunks
	of the policy's prepass and every M micro-batches of its steps; 0: never there, and (0, 0) when the file is missing
	or unreadable. v2193: the prepass held 4.8 GB with at most 1.5 GB live, the steps 4.5 GB with at most 3.0 GB live
	(every chunk and micro-batch its own shape, a block kept for each). Read at each update's start, so a size is tried
	without a restart (a restart drops our games in flight)."""
	try:
		with open(path or MPS_RELEASE_FILE) as file:
			pre, step = (max(0, int(v)) for v in file.read().split()[:2])
		return pre, step
	except Exception:  # noqa: BLE001
		return 0, 0


CRITIC_OOM_FLOOR = 64  # the critic's steps halve on running out of the GPU's memory down to this many rows
CRITIC_PREPASS_CHUNKS = 2  # (was 4: 512 rows a call asked one 6.3-6.5 GiB block, more than the card had free beside the step graph's pool from each process's second update, joint9 v13 x8, 2026-11-18; 256 rows ~3.3 GiB, halved on running out: critic_states) # the prepass's chunks the critic's trunk takes at once (eager: its cost was its launches, 3x the policy's prepass at 128 rows a call, joint9's first updates)


def out_of_memory(error):
	"""Whether a RuntimeError is the GPU's memory running out. CUDA raises torch.OutOfMemoryError; Apple's GPU a plain
	RuntimeError "MPS backend out of memory" (e5 2026-11-28: joint10c's first update on the Mac died in critic_day_starts,
	the halving below never tried). Empties Apple's cache when it is (it keeps blocks of every size it saw)."""
	if not (isinstance(error, torch.OutOfMemoryError) or "out of memory" in str(error)):
		return False
	if torch.backends.mps.is_available():
		torch.mps.empty_cache()
	return True


def trunk_in_halves(critic, inputs, oom=None, floor=None):
	"""critic.trunk(inputs) (no gradient: the caller's); out of the GPU's memory, the cache emptied and the rows in two
	halves, each again, down to `floor` rows (CRITIC_OOM_FLOOR), their outputs joined (oom["retries"] counted)."""
	floor = CRITIC_OOM_FLOOR if floor is None else floor
	try:
		return critic.trunk(inputs)
	except RuntimeError as error:
		if not out_of_memory(error):
			raise
		if torch.cuda.is_available():
			torch.cuda.empty_cache()
		n = next(iter(inputs.values())).shape[0]
		if n <= floor:
			raise
		if oom is not None:
			oom["retries"] = oom.get("retries", 0) + 1
		half = n // 2
		first = trunk_in_halves(critic, {k: v[:half] for k, v in inputs.items()}, oom, floor)
		second = trunk_in_halves(critic, {k: v[half:] for k, v in inputs.items()}, oom, floor)
		return tuple(torch.cat([a, b]) for a, b in zip(first, second))


def critic_states(cm, pending, hidden_all, link_all, phi_all, oom=None):
	"""The critic's trunk on the prepass's pending chunks at once (their inputs joined row-wise), its states written to
	their rows; pending emptied. Out of the GPU's memory (e5, 2026-11-18: a size constant degrades, never drops an
	update): the cache emptied, the chunks in two halves, each again, down to one chunk (oom["retries"] counted)."""
	try:
		index = torch.cat([i for i, _ in pending])
		inputs = {name: torch.cat([x[name] for _, x in pending]) for name in pending[0][1]}
		with torch.no_grad():
			link, hidden, phi = cm.trunk(inputs)
		hidden_all[index], link_all[index], phi_all[index] = hidden.float(), link.float(), phi.float()
	except RuntimeError as error:
		if not out_of_memory(error):
			raise
		inputs = link = hidden = phi = None
		if torch.cuda.is_available():
			torch.cuda.empty_cache()
		if len(pending) <= 1:
			raise
		if oom is not None:
			oom["retries"] = oom.get("retries", 0) + 1
		half = len(pending) // 2
		first, second = list(pending[:half]), list(pending[half:])
		critic_states(cm, first, hidden_all, link_all, phi_all, oom)
		critic_states(cm, second, hidden_all, link_all, phi_all, oom)
	pending.clear()


def critic_outputs(cm, hidden, phi, rivals, mask, share_logit, chunk=4096):
	"""The separate critic's outputs (critic.Critic.outputs) for every row from its trunk's states (no gradient): each
	row's rivals [N, R] (rows of the same states), mask [N, R], our true share's logit as the day began [N]."""
	from .critic import rival_extra

	n = hidden.shape[0]
	raw = torch.zeros(n, cm.head.direct.out_features, device=hidden.device)  # (critic_out(days): the daily heads' width too)
	with torch.no_grad():
		for first in range(0, n, chunk):
			part = slice(first, first + chunk)
			r = rivals[part]
			raw[part] = cm.head(hidden[part], hidden[r], mask[part], share_logit[part], rival_extra(phi[part], phi[r], mask[part])).float()
		return cm.outputs(raw, share_logit)


def critic_unexplained(out, rows, targets, valid):
	"""The share heads' fresh loss over a constant guess's (value_unexplained's form) on these rows: 1 no fit at all."""
	if rows.numel() == 0:
		return float("nan")
	t, v = targets[rows], valid[rows]
	mean = (t * v).sum(dim=0) / v.sum(dim=0).clamp(min=1)
	guess = torch.logit(mean.clamp(1e-4, 1 - 1e-4)).expand_as(t)
	masked = lambda x: ((x * v).sum(dim=0) / v.sum(dim=0).clamp(min=1)).sum()  # noqa: E731
	base = float(masked(excess_loss(guess, t)))
	return float(masked(excess_loss(out["value_logit"][rows].float(), t))) / base if base > 1e-6 else float("nan")


CRITIC_HEADS = ("V2", "V5", "V7", "G2", "G5", "G7", "Vend")


def critic_head_fit(out, rows, phi, targets, share_valid, growth=None, growth_valid=None, end=None, end_valid=None, head_w=None):
	"""{head: its fresh excess loss over a constant guess's (each head's mean target in these rows)} for V2 V5 V7 (the
	share heads), G2 G5 G7 (growth on the loss's 0..1 scale, over these rows' Phi) and Vend, and "total": the seven at
	the loss's head weights (head_w, 1 each without), sum of excess over sum of the guess's: 1 no fit, 0 exact; nan with
	no graded row (e5 for the user, 2026-11-18: every output's unexplained share and the weighted total)."""
	parts = []  # (head, its excess, the guess's excess, its weight)

	def fit(names, logits, t, v, weights):
		v = v.float()
		count = v.sum(dim=0)
		mean = (t * v).sum(dim=0) / count.clamp(min=1)
		guess = torch.logit(mean.clamp(1e-4, 1 - 1e-4)).expand_as(t)
		ours = (excess_loss(logits.float(), t) * v).sum(dim=0) / count.clamp(min=1)
		base = (excess_loss(guess, t) * v).sum(dim=0) / count.clamp(min=1)
		for k, name in enumerate(names):
			if count[k] > 0:
				parts.append((name, float(ours[k]), float(base[k]), float(weights[k]) if weights is not None else 1.0))
			else:
				parts.append((name, float("nan"), float("nan"), 0.0))

	weight = lambda key: head_w[key].float().tolist() if head_w is not None and key in head_w else None  # noqa: E731
	out_rows = {k: v[rows] for k, v in out.items() if torch.is_tensor(v) and v.shape[:1] == phi.shape[:1]}
	fit(CRITIC_HEADS[:3], out_rows["value_logit"], targets[rows], share_valid[rows], weight("w:share"))
	if growth is not None and "growth_logit" in out_rows:
		now = phi[rows].float().clamp(min=PHI_FLOOR).log().unsqueeze(-1)
		scaled = ((growth[rows] - now).clamp(-GROWTH_CAP, GROWTH_CAP) + GROWTH_CAP) / (2 * GROWTH_CAP)
		fit(CRITIC_HEADS[3:6], out_rows["growth_logit"], scaled, growth_valid[rows], weight("w:growth"))
	if end is not None and "end_logit" in out_rows:
		fit(CRITIC_HEADS[6:], out_rows["end_logit"].unsqueeze(-1), end[rows].unsqueeze(-1), end_valid[rows].unsqueeze(-1), weight("w:end"))
	result = {name: (ours / base if base > 1e-6 else float("nan")) for name, ours, base, _ in parts}
	graded = [(o, b, w) for _, o, b, w in parts if w > 0 and o == o and b == b]
	total_base = sum(w * b for _, b, w in graded)
	result["total"] = sum(w * o for o, _, w in graded) / total_base if total_base > 1e-6 else float("nan")
	return result


def head_stats(rows, fits, visible=False):
	"""{"critic_heads/unexplained_[visible_]<head>_<rows>": value} of critic_head_fit's dict (TensorBoard's critic_heads/;
	the privileged head's unprefixed)."""
	return {f"critic_heads/unexplained_{'visible_' if visible else ''}{head}_{rows}": value for head, value in fits.items()}


def excess_head_loss(logits, targets, valid, count=None):
	"""[heads] each head's EXCESS cross-entropy (excess_loss: the cross-entropy less the targets' own entropy, a constant
	of the targets with no gradient through it) over the rows that have a target: 0 when it predicts them exactly."""
	return (excess_loss(logits, targets) * valid).sum(dim=0) / (valid.sum(dim=0) if count is None else count).clamp(min=1)


def fixed_losses(out, phi, targets, share_valid, growth, growth_valid, end, end_valid, growth_weight):
	"""The critic's excess losses at FIXED weights (e5, 2026-11-19: a ruler head_scale's weights never move; the start's,
	share 1, growth growth_weight, end 1): "six", the share and growth heads' weighted mean, and "end", V_end's; no
	auxiliary term. Without gradient. (six, end), nan where a part has no rows."""
	with torch.no_grad():
		six, weight = excess_head_loss(out["value_logit"], targets, share_valid).sum(), float(c.N_VALUE_OFFSETS)
		if growth is not None:
			now = phi.detach().clamp(min=PHI_FLOOR).log().unsqueeze(-1)
			scaled = ((growth - now).clamp(-GROWTH_CAP, GROWTH_CAP) + GROWTH_CAP) / (2 * GROWTH_CAP)
			six = six + growth_weight * excess_head_loss(out["growth_logit"], scaled, growth_valid).sum()
			weight += growth_weight * c.N_VALUE_OFFSETS
		ended = excess_head_loss(out["end_logit"].unsqueeze(-1), end.unsqueeze(-1), end_valid.unsqueeze(-1)).sum() if end is not None else torch.tensor(float("nan"))
	return float(six) / weight, float(ended)


def daily_part(losses, valid, weights):
	"""(config.critic_days) the daily heads' part of the loss: each known day's loss at its weight, their sum over the
	known days times N_VALUE_OFFSETS (e5, 2026-11-19 20:33: a MEAN over the known days, scaled so the total on the
	shared layers equals today's three heads'). losses [days + 1], valid [rows, days + 1], weights [days + 1]."""
	known = (valid.sum(dim=0) > 0).float()
	return (losses * weights * known).sum() * (float(c.N_VALUE_OFFSETS) / known.sum().clamp(min=1.0))


def growth_scaled(growth, phi):
	"""The log value at a horizon over ours now on the growth heads' 0..1 scale ([rows, horizons])."""
	now = phi.detach().clamp(min=PHI_FLOOR).log().unsqueeze(-1)
	return ((growth - now).clamp(-GROWTH_CAP, GROWTH_CAP) + GROWTH_CAP) / (2 * GROWTH_CAP)


def belly_loss(out, phi, daily, end, end_valid, head_w, growth_weight, belly, head_loss_, share_now=None, counts=None):
	# counts (config.critic_whole_games, step_counts): a whole step's known counts ("share", "growth" [days + 1], "end",
	# "now"), so a chunk's loss is its part of the step's: the chunks' losses sum to the loss on the step's rows at once
	"""(config.critic_days with the belly; the user, 2026-11-19 20:42) the critic's loss over its daily heads at the belly's
	weights (belly.belly_weights: (day weights, the end's weight), summing to 1): sum_k w_k (h_share,k L_share,k +
	h_growth,k L_growth,k) / (1 + g) + w_end h_end L_end, each L the head's excess loss over the rows where it is known,
	h its head_scale weight (the growth's carries g = growth_weight as today's), a day with no known row left out and the
	days' weights renormalized to their total. A weighted mean of per-head losses whose weights sum to 1: the scale of
	today's loss, which is the per-head mean over its 3 + 3 g + 1 weighted heads. The visible head's guess of our share
	now (share_now) as today: FREE_SHARE_AUX_WEIGHT x the share heads' mean weight x its loss over today's head count."""
	from .critic import FREE_SHARE_AUX_WEIGHT

	days, end_w = belly
	c = counts or {}
	device = phi.device
	w = torch.tensor(days, dtype=torch.float32, device=device)
	g = float(growth_weight)
	weight_of = lambda key, n, default: head_w[key].float() if head_w is not None and key in head_w else torch.full((n,), float(default), device=device)  # noqa: E731
	share = head_loss_(out["value_daily_logit"], daily[0], daily[1], c.get("share"))
	grown = head_loss_(out["growth_daily_logit"], growth_scaled(daily[2], phi), daily[3], c.get("growth"))
	total = torch.zeros((), device=device)
	for losses, valid, h, n_ in ((share, daily[1], weight_of("w:share_daily", share.shape[0], 1.0), c.get("share")), (grown, daily[3], weight_of("w:growth_daily", grown.shape[0], g), c.get("growth"))):
		known = ((valid.sum(dim=0) if n_ is None else n_) > 0).float()[: w.shape[0]]
		wk = w * known
		wk = wk / wk.sum().clamp(min=1e-12) * w.sum()
		total = total + (wk * h[: w.shape[0]] * losses[: w.shape[0]]).sum() / (1.0 + g)
	if end is not None:
		ended = head_loss_(out["end_logit"].unsqueeze(-1), end.unsqueeze(-1), end_valid.unsqueeze(-1), None if c.get("end") is None else c["end"].reshape(1))
		total = total + float(end_w) * (ended * weight_of("w:end", 1, 1.0)).sum()
	if share_now is not None and "share_now_logit" in out:
		known_now = torch.isfinite(share_now).float().unsqueeze(-1)
		truth = torch.sigmoid(share_now.float().nan_to_num(0.0).clamp(-10.0, 10.0)).unsqueeze(-1)
		guessed = head_loss_(out["share_now_logit"].float().unsqueeze(-1), truth, known_now, None if c.get("now") is None else c["now"].reshape(1))
		total = total + FREE_SHARE_AUX_WEIGHT * float(weight_of("w:share_daily", share.shape[0], 1.0).mean()) * guessed.sum() / (3.0 + 3.0 * g + 1.0)
	return total


def critic_loss(out, phi, targets, share_valid, growth, growth_valid, end, end_valid, head_w, growth_weight, share_now=None, raw=False, daily=None, belly=None, counts=None):
	"""The critic's loss on its rows: the share heads, the growth heads (our value's log growth on their 0..1 scale) and
	V_end, each at the update's head weight (head_w, config.head_scale) where it has one, their mean. Each head's term is
	its EXCESS cross-entropy (the user, 2026-11-18: "the current loss minus the 'perfect answer' ... inside the graph"):
	0 for a perfect critic, the gradient the cross-entropy's; raw=True: the cross-entropy itself (logged for a restart,
	so the series join). share_now (the visible head's, critic.FreeHead): our true share's logit as the day began [B],
	its guess out["share_now_logit"] graded as a share head is at critic.FREE_SHARE_AUX_WEIGHT x the share heads' mean
	weight. daily (config.critic_days): (share targets, valid, log values, valid) [rows, days + 1] each: the share and
	growth parts from the daily heads instead (daily_part: their mean over the known days at three heads' size, at
	head_w's "w:share_daily" / "w:growth_daily"), V_end as before."""
	from .critic import FREE_SHARE_AUX_WEIGHT

	head_loss_ = head_loss if raw else excess_head_loss
	daily = daily if daily is not None and "value_daily_logit" in out else None
	if daily is not None and belly is not None:  # (the belly's weights over the daily heads: belly_loss)
		return belly_loss(out, phi, daily, end, end_valid, head_w, growth_weight, belly, head_loss_, share_now=share_now, counts=counts)
	weight_of = lambda key, n, default: head_w[key] if head_w is not None and key in head_w else torch.full((n,), float(default), device=phi.device)  # noqa: E731
	if daily is not None:
		share = head_loss_(out["value_daily_logit"], daily[0], daily[1])
		total = daily_part(share, daily[1], weight_of("w:share_daily", share.shape[0], 1.0))
	else:
		share = head_loss_(out["value_logit"], targets, share_valid)
		total = (share * head_w["w:share"]).sum() if head_w is not None and "w:share" in head_w else share.sum()
	heads = float(c.N_VALUE_OFFSETS)
	if share_now is not None and "share_now_logit" in out:
		known = torch.isfinite(share_now).float().unsqueeze(-1)
		truth = torch.sigmoid(share_now.float().nan_to_num(0.0).clamp(-10.0, 10.0)).unsqueeze(-1)
		guessed = head_loss_(out["share_now_logit"].float().unsqueeze(-1), truth, known)
		weight = head_w["w:share"].float().mean() if head_w is not None and "w:share" in head_w else 1.0
		total = total + FREE_SHARE_AUX_WEIGHT * weight * guessed.sum()
	if daily is not None:
		grown = head_loss_(out["growth_daily_logit"], growth_scaled(daily[2], phi), daily[3])
		total = total + daily_part(grown, daily[3], weight_of("w:growth_daily", grown.shape[0], growth_weight))
		heads += growth_weight * c.N_VALUE_OFFSETS
	elif growth is not None:
		now = phi.detach().clamp(min=PHI_FLOOR).log().unsqueeze(-1)
		scaled = ((growth - now).clamp(-GROWTH_CAP, GROWTH_CAP) + GROWTH_CAP) / (2 * GROWTH_CAP)
		grown = head_loss_(out["growth_logit"], scaled, growth_valid)
		total = total + ((grown * head_w["w:growth"]).sum() if head_w is not None and "w:growth" in head_w else growth_weight * grown.sum())
		heads += growth_weight * c.N_VALUE_OFFSETS
	if end is not None:
		ended = head_loss_(out["end_logit"].unsqueeze(-1), end.unsqueeze(-1), end_valid.unsqueeze(-1))
		total = total + ((ended * head_w["w:end"]).sum() if head_w is not None and "w:end" in head_w else ended.sum())
		heads += 1.0
	return total / heads


def fixed_daily(out, phi, daily, growth_weight):
	"""(config.critic_days) the daily heads' excess loss at FIXED weights, without gradient: (the share heads' mean over
	the known days + growth_weight x the growth heads') / (1 + growth_weight); nan without daily heads or labels."""
	if daily is None or "value_daily_logit" not in out:
		return float("nan")
	with torch.no_grad():
		share, sv = excess_head_loss(out["value_daily_logit"], daily[0], daily[1]), (daily[1].sum(dim=0) > 0).float()
		grown, gv = excess_head_loss(out["growth_daily_logit"], growth_scaled(daily[2], phi), daily[3]), (daily[3].sum(dim=0) > 0).float()
		mean = lambda x, k: (x * k).sum() / k.sum().clamp(min=1.0)  # noqa: E731
		return float((mean(share, sv) + growth_weight * mean(grown, gv)) / (1.0 + growth_weight))


SKILL_FOLDS = 5  # (the ridge's folds by game: each row's forecast from the folds that do not hold its game)


def skill_features(pool, share_logit, log_phi, players):
	"""(the skill reading; e5 2026-11-19 ASK 4's yardstick) each held-out row's position and momentum [m, 14]: day, share,
	its logit, our log value, the players, our rank by share that day, the share's and the value's change over the last 2
	and 5 days (from the same player's rows in the held-out), and 4 flags where a change is unknown. share_logit, log_phi,
	players: numpy [m] (the true share's logit as the day began, the critic's Phi, g_players)."""
	m = len(pool["decisions"])
	trained = set(int(i) for i in pool["train"])
	games = pool.get("games")
	at = defaultdict(dict)
	for i in trained:
		d = pool["decisions"][i]
		at[(games[i], d.color)][int(d.day)] = (float(share_logit[i]), float(log_phi[i]))
	by_day = defaultdict(list)
	for (g, _), days in at.items():
		for day, (s_, _) in days.items():
			by_day[(g, day)].append(s_)
	X = np.zeros((m, 14))
	for i in range(m):
		d = pool["decisions"][i]
		g, day = games[i], int(d.day)
		s0, v0 = float(share_logit[i]), float(log_phi[i])
		past = at.get((g, d.color), {})
		ds = [s0 - past[day - k][0] if day - k in past else np.nan for k in (2, 5)]
		dv = [v0 - past[day - k][1] if day - k in past else np.nan for k in (2, 5)]
		raw = [day, 1 / (1 + np.exp(-s0)), s0, v0, float(players[i]), float(sum(1 for x in by_day[(g, day)] if x > s0))] + ds + dv
		X[i] = [0.0 if not np.isfinite(x) else x for x in raw] + [float(not np.isfinite(x)) for x in raw[6:]]
	return X


def r2_days(real, predicted, valid):
	"""Each day's R^2 [days + 1] in real units over its valid rows (numpy); nan with fewer than 30."""
	out = []
	for k in range(real.shape[1]):
		v = valid[:, k] > 0
		if v.sum() < 30:
			out.append(float("nan"))
			continue
		y, p = real[v, k], predicted[v, k]
		out.append(float(1 - ((y - p) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12)))
	return out


def ridge_r2_daily(X, games, rows, share_real, growth_real, share_valid, growth_valid, alpha=1.0):
	"""(the skill reading) the ridge on X's position and momentum, SKILL_FOLDS folds by game, each row's forecast from the
	folds without its game: its R^2 a day for share and growth on `rows` (the held-out's trained rows). Fitted once a
	held-out and kept (learner: nk2_heldout_daily_ridge.json)."""
	import zlib

	fold = np.array([zlib.crc32(str(g).encode()) % SKILL_FOLDS for g in games[rows]])
	Xr = X[rows]
	result = {}
	for name, real, valid in (("share", share_real, share_valid), ("growth", growth_real, growth_valid)):
		pred = np.full_like(real, np.nan)
		for k in range(real.shape[1]):
			ok = valid[:, k] > 0
			for f in range(SKILL_FOLDS):
				tr, te = ok & (fold != f), ok & (fold == f)
				if tr.sum() < 30 or te.sum() == 0:
					continue
				mu, sd = Xr[tr].mean(axis=0), Xr[tr].std(axis=0) + 1e-9
				A = np.c_[np.ones(tr.sum()), (Xr[tr] - mu) / sd]
				w = np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T @ real[tr, k])
				pred[te, k] = np.c_[np.ones(te.sum()), (Xr[te] - mu) / sd] @ w
		result[name] = r2_days(real, np.nan_to_num(pred), valid * np.isfinite(pred))
	return result


def critic_daily_fit(out, rows, phi, daily):
	"""(config.critic_days) each daily head's fresh excess loss over a constant guess's on these rows ({"share": [days + 1],
	"growth": [...]}, nan where a day has no row), and their means: the daily held-out's readings."""
	result = {}
	for name, logits, t, v in (("share", out["value_daily_logit"], daily[0], daily[1]), ("growth", out["growth_daily_logit"], growth_scaled(daily[2], phi), daily[3])):
		t, v, logits = t[rows], v[rows].float(), logits[rows].float()
		count = v.sum(dim=0)
		mean = (t * v).sum(dim=0) / count.clamp(min=1)
		guess = torch.logit(mean.clamp(1e-4, 1 - 1e-4)).expand_as(t)
		ours = (excess_loss(logits, t) * v).sum(dim=0) / count.clamp(min=1)
		base = (excess_loss(guess, t) * v).sum(dim=0) / count.clamp(min=1)
		ratio = torch.where((count > 0) & (base > 1e-6), ours / base.clamp(min=1e-6), torch.full_like(ours, float("nan")))
		result[name] = ratio.tolist()
	return result


CARD_FREE_THIN_GB = 2.5  # (e5, 2026-11-18) below this much free on the card the held-out passes go 128 rows a call and the after-read is dropped


def card_free_gb(device):
	"""The card's free memory in GB (nan off CUDA): torch.cuda.mem_get_info's."""
	if getattr(device, "type", None) != "cuda":
		return float("nan")
	try:
		return torch.cuda.mem_get_info(device)[0] / 2**30
	except Exception:  # noqa: BLE001 (a reading)
		return float("nan")


class CriticTrunk(torch.nn.Module):
	"""The critic's trunk (Critic.trunk) as a model campaign_model.graphs.Graphs records for the no-gradient reads
	(config.critic_graphs; e5 for the user, 2026-11-20, G1): outputs {"hidden", "phi", "players"}; fixed_windows and
	window_budget are the critic body's (graphs.window_budget sets them while it records or replays)."""

	def __init__(self, critic):
		super().__init__()
		self.critic = critic

	@property
	def fixed_windows(self):
		return self.critic.body.fixed_windows

	@fixed_windows.setter
	def fixed_windows(self, value):
		self.critic.body.fixed_windows = value

	@property
	def window_budget(self):
		return self.critic.body.window_budget

	@window_budget.setter
	def window_budget(self, value):
		self.critic.body.window_budget = value

	def forward(self, x):
		_, h, p = self.critic.trunk(x)
		return {"hidden": h, "phi": p, "players": x["g_players"]}


class CriticPrepassTrunk(CriticTrunk):
	"""(config.critic_prepass_graphs) the critic's trunk as the policy update's prepass reads it: link, hidden, phi."""

	def forward(self, x):
		link, h, p = self.critic.trunk(x)
		return {"link": link, "hidden": h, "phi": p}


def prepass_graphs(cm, config, device, policy_graphs):
	"""(config.critic_prepass_graphs, e5 2026-11-24 18:50) a fresh Graphs over the critic's trunk for one update's prepass,
	every recording checked against the eager trunk (always_check), or None: off, not CUDA, or the policy's prepass not on
	graphs (the same inputs and prepare as its)."""
	if not getattr(config, "critic_prepass_graphs", False) or not policy_graphs or not Graphs.usable(cm.body, device):
		return None
	g = Graphs(CriticPrepassTrunk(cm))
	g.always_check = True
	return g


def read_graphs(cm, config, device, decode_pool):
	"""(config.critic_graphs) the critic's no-gradient reads' Graphs (kept with the critic, never one of its modules), or
	None: off, not CUDA, or not the wire path (the graph converts the bytes as sent)."""
	if not getattr(config, "critic_graphs", False) or getattr(decode_pool, "convert", None) is None or not Graphs.usable(cm.body, device):
		return None
	return cm.__dict__.setdefault("_read_graphs", Graphs(CriticTrunk(cm)))


def _wire_inputs(d):
	"""Graphs.eval's prepare for the critic's reads: the bytes as sent, cut and converted on the card (a chunk's "wire"
	or, narrow records only, its "narrow": a graph of its own, its static buffer the narrow width)."""
	return inputs_on_device(d["wire"] if "wire" in d else d["narrow"])


def chunk_windows(wire):
	"""The hero windows a chunk of rows needs (records.heroes_in's count, on the card): our heroes and their further windows."""
	present = input_on_device(wire, "h_present")[:, : c.OWN_HEROES] != 0
	return int((present | (input_on_device(wire, "w_extra") > 0)).sum())


def phi_only(cm, inputs):
	"""Phi as the critic's trunk computes it (Critic.trunk's known.phi_total: the domain knowledge, before the encoders),
	without the trunk: the head weights' rows whose states nothing reads (config.critic_stream_reading_every)."""
	b = cm.body
	return b.domain_knowledge(b.read_inputs(inputs)).phi_total


def pool_states(cm, pool, device, config, oom=None, players=False, chunk=256, full=None, keep=None, pace=None):
	"""An NK2 pool sample's tensors on the device (rivals, mask, share logit, targets with their valid masks), its rows'
	states and Phi from the critic's trunk (no gradient, 256 rows a call, halved on running out of memory), its decoder
	and its row count."""
	from .records import decode_inputs

	m = len(pool["decisions"])
	pool_t = {name: torch.from_numpy(np.asarray(pool[name])).to(device) for name in ("rivals", "present", "share_logit", "targets", "growth", "end")}
	pool_t["mask"] = pool_t["present"].float() * (pool_t["rivals"] >= 0).float()
	pool_t["rivals"] = pool_t["rivals"].clamp(min=0)
	pool_t["share_valid"], pool_t["growth_valid"], pool_t["end_valid"] = (torch.isfinite(pool_t[k]).float() for k in ("targets", "growth", "end"))
	for k in ("targets", "growth", "end"):
		pool_t[k] = pool_t[k].float().nan_to_num(0.0)
	for k, valid in (("targets_daily", "share_daily_valid"), ("growth_daily", "growth_daily_valid")):  # (config.critic_days)
		if pool.get(k) is not None:
			value = torch.from_numpy(np.asarray(pool[k])).to(device)
			pool_t[valid], pool_t[k] = torch.isfinite(value).float(), value.float().nan_to_num(0.0)
	decode_pool = pool.get("decode") or (lambda rows_: decode_inputs([pool["decisions"][i] for i in rows_]))  # noqa: E731 (a test's own inputs: pool["decode"])
	if pool.get("decode") is None and getattr(config, "critic_wire_decode", False) and converts_on_device(device):
		# (e5's profile, 2026-11-20: the numpy decode ~164 rows a CPU-second, the update's wall with the games on the CPU;
		# the bytes as recorded to the card and cut and converted there, as ppo_update's, ~8x less CPU a row)
		decode_pool = lambda rows_: wire_for([pool["decisions"][i] for i in rows_], device)  # noqa: E731
		decode_pool.convert = inputs_on_device
	p_hidden, p_phi, p_players = torch.zeros(m, cm.dim, device=device), torch.zeros(m, device=device), torch.zeros(m, device=device)
	# full (a bool mask [m], config.critic_stream_reading_every): the rows whose states are read (the rivals'); the others
	# only their Phi (phi_only), their states left 0. None: every row's states, as before
	everything = np.arange(m) if full is None else np.flatnonzero(full)
	light = np.zeros(0, dtype=np.int64) if full is None else np.flatnonzero(~np.asarray(full, dtype=bool))
	graphs = read_graphs(cm, config, device, decode_pool)  # (config.critic_graphs: a whole chunk's read through a recorded graph)
	card = pool.get("card_wire")  # (config.critic_card_cache: the pool's narrow rows already on the card: no decode, no copy)
	adjust = pool.get("adjust")  # (the move scorer's neutral inputs, scorer.neutral_adjust: (rows, inputs) -> inputs before the trunk; None: as before)
	if adjust is not None:  # (its inputs changed after conversion: eager, no recorded graph, no card cache)
		graphs = card = keep = None
	raw = graphs is not None or keep is not None or card is not None  # (the chunks' bytes as they are, converted here)

	def chunks_of(rows_list):
		"""(rows, inputs): the card's rows sliced (card), else decoded ahead (the bytes as sent when raw)."""
		if card is not None:
			for rows in rows_list:
				yield rows, {"wire": card[torch.as_tensor(rows, device=card.device)]}
			return
		yield from _prefetched(rows_list, decode_pool, device, convert=None if raw else getattr(decode_pool, "convert", None), threads=config.decode_threads)

	if keep is not None:  # (config.critic_card_cache: these rows' narrow bytes kept on the card for the steps)
		kept_rows = np.flatnonzero(np.asarray(keep, dtype=bool))
		position = np.full(m, -1, dtype=np.int64)
		position[kept_rows] = np.arange(len(kept_rows))
		kept = torch.empty((len(kept_rows), NARROW_BYTES), dtype=torch.uint8, device=device) if all(is_narrow(pool["decisions"][i]) for i in kept_rows) else None
		pool_t["card_rows"] = kept  # (None: a kept row is wide, no cache this time)
		pool_t["card_position"] = torch.as_tensor(position, device=device)
	with torch.no_grad():  # (the pool's states for its rows' rivals, and its fit before the steps)
		for rows, inputs in chunks_of([everything[i : i + chunk] for i in range(0, len(everything), chunk)]):
			if raw:
				wire = inputs["wire"]
				if keep is not None and pool_t["card_rows"] is not None and wire.shape[1] != NARROW_BYTES:
					pool_t["card_rows"] = None  # (a chunk with a wide record: no cache this time, the steps decode as before)
				if keep is not None and pool_t["card_rows"] is not None:
					here = position[np.asarray(rows)]
					mine = here >= 0
					if mine.any():
						pool_t["card_rows"][torch.as_tensor(here[mine], device=device)] = wire[torch.as_tensor(np.flatnonzero(mine), device=wire.device)].to(device)
			if graphs is not None:  # (the graph converts the bytes; the last, partial chunk eager)
				counts = cm.__dict__.setdefault("_read_counts", Counter())  # (the update line's: chunks at the budget, at every slot, eager)
				if len(rows) == chunk:
					budget = windows_for(len(rows), chunk_windows(wire), config)
					counts["budget" if budget is not None else "every_slot"] += 1
					out = graphs.eval({"narrow" if wire.shape[1] == NARROW_BYTES and NARROW_BYTES != IN_BYTES else "wire": wire}, budget, prepare=_wire_inputs)
					h, p, players_ = out["hidden"], out["phi"], out["players"]
				else:
					counts["eager"] += 1
					inputs = inputs_on_device(wire)
					_, h, p = trunk_in_halves(cm, inputs, oom)
					players_ = inputs["g_players"]
			else:
				if raw:
					inputs = inputs_on_device(wire)
				if adjust is not None:
					inputs = adjust(rows, inputs)
				_, h, p = trunk_in_halves(cm, inputs, oom)
				players_ = inputs["g_players"]
			p_hidden[rows], p_phi[rows], p_players[rows] = h.float(), p.float(), players_.float()
			if pace is not None:  # (config.critic_pace: the update's work spread over the games' cycle)
				pace()
		for rows, inputs in chunks_of([light[i : i + chunk] for i in range(0, len(light), chunk)]):
			if raw:
				inputs = inputs_on_device(inputs["wire"])
			p_phi[rows], p_players[rows] = phi_only(cm, inputs).float(), inputs["g_players"].float()
	if players:  # (each row's g_players: the free head's share prior)
		return pool_t, p_hidden, p_phi, decode_pool, m, p_players
	return pool_t, p_hidden, p_phi, decode_pool, m


def stream_head_weights(pool_t, p_phi, trained, head_scale, config, device):
	"""campaign.stage "critic" (no own rows to measure them on; e5, 2026-11-19): head_scale's per-head weights from the NK2
	stream rows' targets, the formula and memory of ppo_update's (the share's variance, the growth's on its 0..1 scale over
	the value now, the end's); held weights (head_scale["frozen"]) as they are. (head_w, the running variances, the weights)."""
	rows = torch.as_tensor(np.asarray(trained, dtype=np.int64), device=device)
	daily = "targets_daily" in pool_t
	if daily:  # (config.critic_days: each daily head's weight; the view's, days 2, 5, 7 of them, for every reader of w:share / w:growth)
		measured = {"share_daily": masked_variance(pool_t["targets_daily"][rows], pool_t["share_daily_valid"][rows]).tolist()}
		measured["growth_daily"] = masked_variance(growth_scaled(pool_t["growth_daily"][rows], p_phi[rows]), pool_t["growth_daily_valid"][rows]).tolist()
	else:
		measured = {"share": masked_variance(pool_t["targets"][rows], pool_t["share_valid"][rows]).tolist()}
		now = p_phi[rows].clamp(min=PHI_FLOOR).log().unsqueeze(-1)
		scaled = ((pool_t["growth"][rows] - now).clamp(-GROWTH_CAP, GROWTH_CAP) + GROWTH_CAP) / (2 * GROWTH_CAP)
		measured["growth"] = masked_variance(scaled, pool_t["growth_valid"][rows]).tolist()
	measured["end"] = masked_variance(pool_t["end"][rows].unsqueeze(-1), pool_t["end_valid"][rows].unsqueeze(-1)).tolist()
	var = running(head_scale.get("var") or {}, measured, HEAD_SCALE_MEMORY)
	weights = head_weights({name: var[name] for name in measured}, float(head_scale.get("ramp", 1.0)), config.growth_weight)
	if head_scale.get("frozen"):
		weights = {name: list(values) for name, values in head_scale["frozen"].items()}
	if daily:
		from .critic import VIEW_DAYS

		for name in ("share", "growth"):
			if weights.get(f"{name}_daily") is not None:
				weights[name] = [weights[f"{name}_daily"][k] for k in VIEW_DAYS]
		measured.update(share=None, growth=None)
	return {f"w:{name}": torch.tensor(values, dtype=torch.float32, device=device) for name, values in weights.items() if name in measured}, var, weights


def train_critic(cm, crit, config, own_rows, hidden_all, phi_all, rivals, mask, share, targets_t, share_valid, growth_t, growth_valid, end_t, end_valid, head_w, prefetch, model_inputs, device, head_scale=None, marks=None, own_daily=None):
	"""The separate critic's steps an update (config.critic_net): one pass over its rows of this update (one decision drawn
	per player-day) and the NK2 pool's (crit["pool"], at most config.critic_pool_share of its positions), in minibatches
	of config.critic_batch, alternating; each row's rivals' states and Phi as the update started (no gradient through
	them). Its own optimizer: nothing else moves. Its losses' means over the pass's first and last quarter, its fit on the
	pool's rows before its steps (the own rows' is the prepass's)."""
	from .critic import rival_extra

	opt, size = crit["optimizer"], max(1, int(config.critic_batch))
	whole = bool(getattr(config, "critic_whole_games", False)) and crit.get("pool") is not None
	if torch.backends.mps.is_available():  # (Apple's GPU keeps blocks of every size it saw: the policy update's are let go before the critic's rows, e5 2026-11-28)
		torch.mps.empty_cache()
	equal_games = bool(getattr(config, "critic_game_equal_weight", False))  # (e5 16:54: off; a step's loss the mean over its rows, as today's)
	whole_meta = []
	order = own_rows[torch.randperm(own_rows.numel(), device=own_rows.device)].cpu().numpy()
	own_chunks = [order[i : i + size] for i in range(0, len(order), size)]
	pool = crit.get("pool")
	pool_iter, pool_chunks, pool_t = iter(()), [], None
	stats = {"critic_rows_own": int(len(order)), "critic_rows_pool": 0} if len(order) else {"critic_rows_pool": 0}
	heldout = crit.get("pool_heldout")
	free = card_free_gb(device)
	stats["card_free_gb"] = free
	thin = free == free and free < CARD_FREE_THIN_GB  # (the held-out passes 128 rows a call, no after-read)
	belly, belly_value = crit.get("belly"), crit.get("belly_value")  # (config.critic_days: the belly's (day weights, end weight) and B)

	def belly_charts(head, fits, end_u, suffix):
		"""(the user's three charts, 2026-11-19 20:42) on the daily held-out: critic/total_loss_<head>heldout = R(B) of each
		output's unexplained share, critic/all_days_<head>heldout = their flat mean (days 0..D share and growth, the end);
		the privileged head's readings kept for the belly's rule."""
		if suffix != "_daily" or belly_value is None:
			return
		from .belly import ruler

		readings = {"share": fits["share"], "growth": fits["growth"], "end": float(end_u)}
		stats[f"critic_total_loss_{head}heldout"] = ruler(readings, float(belly_value), len(fits["share"]) - 1, float(getattr(config, "belly_end_share", 0.10)), config.growth_weight)
		every = [v for v in fits["share"] + fits["growth"] + [float(end_u)] if v == v]
		stats[f"critic_all_days_{head}heldout"] = float(np.mean(every)) if every else float("nan")
		if not head:
			stats["critic_belly_readings"] = readings

	ridge_cache = {"ridge": crit.get("ridge_daily")}  # (the skill reading's ridge: fitted once a held-out, the learner keeps it)

	def skill_charts(head, out_h, held, h_t, h_phi, h_players):
		"""(e5 for the user, 2026-11-20: "is the critic learning what matters") on the daily held-out's trained rows, each
		day's skill beyond the obvious: (R^2 critic - R^2 ridge) / (1 - R^2 ridge), R^2 in REAL units (the share's logit
		change, the log growth over our value at the decision; not the unexplained share), the ridge on position and
		momentum (ridge_r2_daily, fitted once); critic/skill_beyond_obvious_<head>heldout = their mean over the days with
		weight at B, w_k x (share + g growth) / (1 + g); 0 = no better than position and momentum, higher is better."""
		if belly_value is None:
			return
		from .belly import belly_weights

		rows = np.asarray(held["train"], dtype=np.int64)
		r_t = torch.as_tensor(rows)  # (all of it on the CPU in float64: a reading; Apple's GPU has no float64)
		on_cpu = lambda t: t.detach().float().cpu()  # noqa: E731
		phi_cpu = on_cpu(h_phi)
		log_phi = phi_cpu[r_t].double().clamp(min=PHI_FLOOR).log()
		share_real = (on_cpu(h_t["targets_daily"])[r_t].double() * 2 * SHARE_CHANGE_CAP - SHARE_CHANGE_CAP).numpy()
		growth_real = (on_cpu(h_t["growth_daily"])[r_t].double() - log_phi.unsqueeze(1)).clamp(-GROWTH_CAP, GROWTH_CAP).numpy()
		sv, gv = on_cpu(h_t["share_daily_valid"])[r_t].numpy(), on_cpu(h_t["growth_daily_valid"])[r_t].numpy()
		if ridge_cache["ridge"] is None:
			X = skill_features(held, on_cpu(h_t["share_logit"]).numpy(), phi_cpu.double().clamp(min=PHI_FLOOR).log().numpy(), h_players.cpu().numpy())
			ridge_cache["ridge"] = ridge_r2_daily(X, held["games"], rows, share_real, growth_real, sv, gv)
			stats["ridge_daily"] = ridge_cache["ridge"]
		ridge = ridge_cache["ridge"]
		share_pred = (torch.sigmoid(on_cpu(out_h["value_daily_logit"])[r_t].double()) * 2 * SHARE_CHANGE_CAP - SHARE_CHANGE_CAP).numpy()
		growth_pred = (torch.sigmoid(on_cpu(out_h["growth_daily_logit"])[r_t].double()) * 2 * GROWTH_CAP - GROWTH_CAP).numpy()
		skill = {}
		for name, real, pred, valid in (("share", share_real, share_pred, sv), ("growth", growth_real, growth_pred, gv)):
			critic_r2 = r2_days(real, pred, valid)
			skill[name] = [(c - r) / (1 - r) if c == c and r == r and r < 1 else float("nan") for c, r in zip(critic_r2, ridge[name])]
		weights, _ = belly_weights(float(belly_value), len(skill["share"]) - 1, float(getattr(config, "belly_end_share", 0.10)))
		g = float(config.growth_weight)
		parts = [(w, (s_ + g * gr) / (1 + g)) for w, s_, gr in zip(weights, skill["share"], skill["growth"]) if w > 0 and s_ == s_ and gr == gr]
		stats[f"critic_skill_beyond_obvious_{head}heldout"] = sum(w * v for w, v in parts) / sum(w for w, _ in parts) if parts else float("nan")
		if not head:
			stats["critic_days_skill_share"], stats["critic_days_skill_growth"] = skill["share"], skill["growth"]

	def read_heldout(held, suffix, heads_name):
		"""A held-out block's readings before the steps (the critic never trains on it): unexplained, each head's, the loss;
		the visible head's the same; under critic_*_pool_heldout<suffix> (the NK2 stream's held-out: "")."""
		h_t, h_hidden, h_phi, _, h_m, h_players = pool_states(cm, held, device, config, oom=crit.get("oom"), players=True, chunk=128 if thin else int(getattr(config, "critic_heldout_chunk", 256) or 256), pace=crit.get("pace"))
		h_out = critic_outputs(cm, h_hidden, h_phi, h_t["rivals"], h_t["mask"], h_t["share_logit"].float())
		h_rows = torch.arange(h_m, device=device)
		stats[f"critic_unexplained_pool_heldout{suffix}"] = critic_unexplained(h_out, h_rows, h_t["targets"], h_t["share_valid"])
		h_args = (h_t["growth"], h_t["growth_valid"], h_t["end"], h_t["end_valid"])
		h_daily = tuple(h_t[k] for k in ("targets_daily", "share_daily_valid", "growth_daily", "growth_daily_valid")) if "targets_daily" in h_t and "value_daily_logit" in h_out else None
		fit = critic_head_fit(h_out, h_rows, h_phi, h_t["targets"], h_t["share_valid"], *h_args, head_w=head_w)
		stats.update(head_stats(heads_name, fit))
		with torch.no_grad():  # (the loss on the held-out rows before the steps: 0 a perfect critic)
			h_sl = h_t["share_logit"].float()
			stats[f"critic_loss_pool_heldout{suffix}"] = float(critic_loss(h_out, h_phi, h_t["targets"], h_t["share_valid"], *h_args, head_w, config.growth_weight, daily=h_daily, belly=belly if h_daily is not None else None))
		stats[f"critic_fixed_six_pool_heldout{suffix}"], stats[f"critic_fixed_end_pool_heldout{suffix}"] = fixed_losses(h_out, h_phi, h_t["targets"], h_t["share_valid"], *h_args, config.growth_weight)
		if h_daily is not None:  # (each daily head's unexplained share, and their means: the fixed-ruler's daily series)
			fits = critic_daily_fit(h_out, h_rows, h_phi, h_daily)
			belly_charts("", fits, fit.get("Vend", float("nan")), suffix)
			if suffix == "_daily" and "games" in held:
				skill_charts("", h_out, held, h_t, h_phi, h_players)
			stats[f"critic_fixed_daily_pool_heldout{suffix}"] = fixed_daily(h_out, h_phi, h_daily, config.growth_weight)
			for name, letter in (("share", "V"), ("growth", "G")):
				kept = [v for v in fits[name] if v == v]
				stats[f"critic_heads/unexplained_{letter}days_{heads_name}"] = float(np.mean(kept)) if kept else float("nan")
				stats[f"critic_days_{name}_{heads_name}"] = fits[name]
		if hasattr(cm, "free"):
			with torch.no_grad():
				h_free = cm.free(h_hidden, h_players)
				stats[f"critic_unexplained_visible_pool_heldout{suffix}"] = critic_unexplained(h_free, h_rows, h_t["targets"], h_t["share_valid"])
				free_fit = critic_head_fit(h_free, h_rows, h_phi, h_t["targets"], h_t["share_valid"], *h_args, head_w=head_w)
				stats.update(head_stats(heads_name, free_fit, visible=True))
				stats[f"critic_loss_visible_pool_heldout{suffix}"] = float(critic_loss(h_free, h_phi, h_t["targets"], h_t["share_valid"], *h_args, head_w, config.growth_weight, share_now=h_sl, daily=h_daily, belly=belly if h_daily is not None else None))
				if h_daily is not None and "value_daily_logit" in h_free:
					belly_charts("visible_", critic_daily_fit(h_free, h_rows, h_phi, h_daily), free_fit.get("Vend", float("nan")), suffix)
					if suffix == "_daily" and "games" in held:
						skill_charts("visible_", h_free, held, h_t, h_phi, h_players)
				stats[f"critic_fixed_six_visible_pool_heldout{suffix}"], stats[f"critic_fixed_end_visible_pool_heldout{suffix}"] = fixed_losses(h_free, h_phi, h_t["targets"], h_t["share_valid"], *h_args, config.growth_weight)
		stats[f"critic_rows_pool_heldout{suffix}"] = int(h_m)

	if pool is not None and len(pool["decisions"]):
		take_chunk = int(getattr(config, "critic_take_chunk", 256) or 256)  # (a card short of memory: no more than today's 256)
		# (config.critic_stream_reading_every, e5 for the user 2026-11-20: off its updates the stream's before-step reading
		# is not made, and the trunk runs only on the rows whose states the steps read, the rivals'; the trained rows get
		# their Phi alone, for the head weights)
		reading = crit.get("stream_reading", True)
		full = None
		if not reading and pool.get("train") is not None:
			full = np.zeros(len(pool["decisions"]), dtype=bool)
			referenced = np.asarray(pool["rivals"])[np.asarray(pool["train"], dtype=np.int64)]
			full[referenced[referenced >= 0]] = True
		keep = None
		if getattr(config, "critic_card_cache", False) and pool.get("train") is not None:  # (the trained rows' narrow bytes kept on the card for the steps)
			keep = np.zeros(len(pool["decisions"]), dtype=bool)
			keep[np.asarray(pool["train"], dtype=np.int64)] = True
		pool_t, p_hidden, p_phi, decode_pool, m = pool_states(cm, pool, device, config, oom=crit.get("oom"), chunk=min(256, take_chunk) if thin else take_chunk, full=full, keep=keep, pace=crit.get("pace"))
		if keep is not None:
			stats["critic_card_take"] = 1.0 if pool_t.get("card_rows") is not None else 0.0
		if full is not None:
			stats["critic_rows_pool_states"] = int(full.sum())
		else:
			p_out = critic_outputs(cm, p_hidden, p_phi, pool_t["rivals"], pool_t["mask"], pool_t["share_logit"].float())
			stats["critic_unexplained_pool"] = critic_unexplained(p_out, torch.arange(m, device=device), pool_t["targets"], pool_t["share_valid"])
			if hasattr(cm, "free"):
				with torch.no_grad():
					stats["critic_unexplained_visible_pool"] = critic_unexplained(cm.free(p_hidden), torch.arange(m, device=device), pool_t["targets"], pool_t["share_valid"])
		# (the NK2 stream's groups, critic_store.assemble: their rival-only rows feed states only, never a step)
		trained = np.asarray(pool["train"], dtype=np.int64) if pool.get("train") is not None else np.arange(m)
		perm = np.random.permutation(trained)
		pool_chunks = [perm[i : i + size] for i in range(0, len(perm), size)]
		if whole:  # (config.critic_whole_games: K groups of whole games, one step a group; its chunks game-aligned, about `size` rows)
			game_of = np.asarray(pool["games"])
			pool_chunks, whole_meta = [], []
			k = max(1, int(round(len(trained) / max(1, int(getattr(config, "critic_step_rows", 1024))))))
			labels = np.unique(game_of[trained], return_inverse=True)[1]
			ids = np.zeros(len(game_of), dtype=np.int64); ids[trained] = labels
			for gs in game_groups(ids, trained, k):
				gs = gs[np.random.permutation(len(gs))]
				chunks, rows_now = [], []
				for gid in gs:  # (a chunk at most `size` rows, as today's, unless one game alone is larger)
					rows_g = [int(r) for r in trained[labels == gid]]
					if rows_now and len(rows_now) + len(rows_g) > size:
						chunks.append(np.asarray(rows_now)); rows_now = []
					if CRITIC_SPLIT_GAMES and not equal_games:  # (a game larger than `size` in pieces of `size`: the step's loss is its rows' mean over step_all, so where a chunk ends changes nothing but the memory a backward holds)
						while len(rows_g) > size:
							chunks.append(np.asarray(rows_g[:size])); rows_g = rows_g[size:]
					rows_now += rows_g
				if rows_now:
					chunks.append(np.asarray(rows_now))
				step_all = np.concatenate(chunks)
				for j, ch in enumerate(chunks):
					pool_chunks.append(ch)
					whole_meta.append((ids[ch], 1.0 / len(gs), j == 0, j == len(chunks) - 1, None if equal_games else step_all))
			stats["critic_whole_steps"], stats["critic_whole_games_a_step"] = len([meta for meta in whole_meta if meta[2]]), float(len(np.unique(labels)) / max(1, k))
			stats["critic_whole_games_steps"] = [int(round(1.0 / meta[1])) for meta in whole_meta if meta[2]]
			sizes, acc = [], 0
			for ch, meta in zip(pool_chunks, whole_meta):
				acc += len(ch)
				if meta[3]:
					sizes.append(acc); acc = 0
			gs_ = stats["critic_whole_games_steps"]
			n_game = np.bincount(labels)
			ratio = [rows_step / (games_step * n_game[g]) if equal_games else 1.0 for rows_step, games_step, g_ids in zip(sizes, gs_, game_groups(ids, trained, k)) for g in g_ids]  # (a row's weight / the step's mean row weight)
			stats["critic_whole_row_weight_max"] = float(max(ratio))
			print(f"campaign critic whole games: {len(n_game)} games in {len(sizes)} steps of {min(sizes)}..{int(np.median(sizes))}..{max(sizes)} rows ({min(gs_)}..{max(gs_)} games a step, {len(pool_chunks)} chunks of at most {max(len(c) for c in pool_chunks)}); "
				f"a game's rows {n_game.min()}..{int(np.median(n_game))}..{n_game.max()}; a row's weight {min(ratio):.3f}..{max(ratio):.3f} x its step's mean ({'each game equal' if equal_games else 'each row as today'})", flush=True)
		if pool_t.get("card_rows") is not None:  # (config.critic_card_cache: each minibatch's rows taken from the card, converted there)
			card_rows, card_position = pool_t["card_rows"], pool_t["card_position"]
			pool_iter = ((rows, inputs_on_device(card_rows[card_position[torch.as_tensor(np.asarray(rows), device=device)]])) for rows in pool_chunks)
		else:
			pool_iter = _prefetched(pool_chunks, decode_pool, device, convert=getattr(decode_pool, "convert", None), threads=config.decode_threads)
		stats["critic_rows_pool"] = int(len(trained))
		if head_w is None and head_scale is not None:  # (campaign.stage "critic": the heads' weights from the stream's rows)
			head_w, stats["head_var"], stats["head_weights"] = stream_head_weights(pool_t, p_phi, trained, head_scale, config, device)
	if marks is not None:  # (the caller's memory stages: rss_gb's at each, e5 2026-11-19)
		marks("states")
	if heldout is not None and len(heldout["decisions"]):  # (e5, 2026-11-18: the pool's fit on games the critic never trains on; after the stream's states, for its head weights)
		read_heldout(heldout, "", "heldout")
	daily_heldout = crit.get("pool_heldout_daily")
	if daily_heldout is not None and len(daily_heldout["decisions"]) and getattr(cm, "days", 0):  # (config.critic_days: the second held-out, every daily head)
		read_heldout(daily_heldout, "_daily", "heldout_daily")
	for key, own_held in (crit.get("pool_heldout_own") or {}).items():  # (stage critic_mix: each served policy's own held-out, e5 2026-11-23)
		if own_held is not None and len(own_held["decisions"]):
			read_heldout(own_held, f"_own_{key}", f"heldout_own_{key}")
	if crit.get("ema") is not None:  # (joint_mix, e5 2026-11-24 10:26: the held-outs read with the critic's running average too, "_ema")
		with crit["ema"].applied():
			if heldout is not None and len(heldout["decisions"]):
				read_heldout(heldout, "_ema", "heldout_ema")
			for key, own_held in (crit.get("pool_heldout_own") or {}).items():
				if own_held is not None and len(own_held["decisions"]):
					read_heldout(own_held, f"_own_{key}_ema", f"heldout_own_{key}_ema")
	if marks is not None:
		marks("heldout")
	cm.train()
	losses = {name: [] for name in ("own", "pool", "visible_own", "visible_pool", "raw_own", "raw_pool")}
	fixed = {f"{part}_{head}{name}": [] for part in ("six", "end", "daily") for head in ("", "visible_") for name in ("own", "pool")}  # (fixed_losses' a step: the stream's rows' ruler; daily: fixed_daily's)
	grads = {"own": [], "pool": []}  # (each step's gradient norm before the clip, by source: e5's own-rows weight question)
	sequence = []  # ((source, its loss) of each step in order)
	own_weight = float(crit.get("own_weight", 1.0) or 1.0)  # (learner.balance_critic_own's)
	if len(order):  # (no own rows, campaign.stage "critic": no own readings at all)
		stats["critic_own_weight"] = own_weight
	oom = crit.get("oom") if isinstance(crit.get("oom"), dict) else {"retries": 0}

	def step_counts(step):
		"""(whole games, rows weighted) the step's known counts over all its rows: belly_loss's denominators for each chunk."""
		at = torch.as_tensor(step, device=device)
		return {"share": pool_t["share_daily_valid"][at].float().sum(dim=0), "growth": pool_t["growth_daily_valid"][at].float().sum(dim=0),
			"end": pool_t["end_valid"][at].float().sum(), "now": torch.isfinite(pool_t["share_logit"][at].float()).float().sum()}

	def step_rows(name, idx, x, games=None, scale=1.0, first=True, last=True, step=None):
		"""One critic step on these rows; out of the GPU's memory, the cache emptied and the rows in two halves, a step each,
		down to 64 (e5, 2026-11-18: a size constant degrades, never drops an update). games (config.critic_whole_games): each
		row's game; the loss the sum of each game's own (critic_loss on its rows) x scale (1 / the step's games: each game
		equal), the gradient zeroed at a group's first chunk (first) and stepped at its last (last)."""
		if MPS_EMPTY_EACH_CHUNK:  # (Apple's GPU keeps a block for every chunk size it saw; a whole-games step's chunks all differ in rows)
			torch.mps.empty_cache()
		def by_games(fn):  # (each game's loss, summed, x scale; fn(sub) the loss on the rows sub)
			total = None
			for gid in np.unique(games):
				sub = torch.as_tensor(np.flatnonzero(games == gid), device=idx.device)
				part = fn(sub)
				total = part if total is None else total + part
			return total * scale

		try:
			_, h, p = cm.trunk(x)
			daily = None  # (config.critic_days: the rows' daily labels, the stream's and our own (own_daily: ppo_update's daily_real))
			if name == "own":
				r, mk, sl = rivals[idx], mask[idx], share[idx]
				raw = cm.head(h, hidden_all[r], mk, sl, rival_extra(p.detach().float(), phi_all[r], mk))
				t, sv = targets_t[idx], share_valid[idx]
				if own_daily is not None:
					daily = tuple(part[idx] for part in own_daily)
				g, gv = (growth_t[idx], growth_valid[idx]) if growth_t is not None else (None, None)
				e, ev = (end_t[idx], end_valid[idx]) if end_t is not None else (None, None)
			else:  # (the NK2 stream's rows)
				r, mk, sl = pool_t["rivals"][idx], pool_t["mask"][idx], pool_t["share_logit"][idx].float()
				raw = cm.head(h, p_hidden[r], mk, sl, rival_extra(p.detach().float(), p_phi[r], mk))
				t, sv, g, gv, e, ev = pool_t["targets"][idx], pool_t["share_valid"][idx], pool_t["growth"][idx], pool_t["growth_valid"][idx], pool_t["end"][idx], pool_t["end_valid"][idx]
				if "targets_daily" in pool_t:
					daily = tuple(pool_t[k][idx] for k in ("targets_daily", "share_daily_valid", "growth_daily", "growth_daily_valid"))
			out_p = cm.outputs(raw.float(), sl)
			cut = lambda v, sub: None if v is None else v[sub]  # noqa: E731
			counts, read = None, 1.0
			if step is not None:  # (whole games, rows weighted: the chunk's part of the step's loss, the step's counts its denominators)
				if daily is not None and belly is not None:
					counts = step_counts(step)
				else:  # (no belly: each head's mean over the chunk at its share of the step's rows, near today's)
					scale = len(idx) / max(1, len(step))
				read = len(step) / max(1, len(idx))  # (a reading: the chunk's own mean, about)
			elif games is not None:
				read = 1.0 / (scale * len(np.unique(games)))  # (whole games, equal: a reading is the chunk's games' mean loss, not its scaled part)
			if games is None or step is not None:
				loss = critic_loss(out_p, p, t, sv, g, gv, e, ev, head_w, config.growth_weight, daily=daily, belly=belly if daily is not None else None, counts=counts) * (scale if step is not None and counts is None else 1.0)
			else:
				loss = by_games(lambda sub: critic_loss({k_: v_[sub] for k_, v_ in out_p.items()}, p[sub], t[sub], sv[sub], cut(g, sub), cut(gv, sub), cut(e, sub), cut(ev, sub), head_w, config.growth_weight,
					daily=None if daily is None else tuple(d_[sub] for d_ in daily), belly=belly if daily is not None else None))
			if daily is not None:
				fixed[f"daily_{name}"].append(fixed_daily(out_p, p, daily, config.growth_weight))
			six, end_ = fixed_losses(out_p, p, t, sv, g, gv, e, ev, config.growth_weight)
			fixed[f"six_{name}"].append(six)
			fixed[f"end_{name}"].append(end_)
			with torch.no_grad():  # (the raw cross-entropy, logged for one restart so the series join: progress.csv)
				losses[f"raw_{name}"].append(float(critic_loss({k: v.detach() for k, v in out_p.items()}, p, t, sv, g, gv, e, ev, head_w, config.growth_weight, raw=True, daily=daily, belly=belly if daily is not None else None)))
			if hasattr(cm, "free"):  # (the visible head: the same rows, targets and weights, from the body's state alone)
				free_out = cm.free(h, x.get("g_players"))
				if games is None or step is not None:
					free_loss = critic_loss(free_out, p, t, sv, g, gv, e, ev, head_w, config.growth_weight, share_now=sl, daily=daily, belly=belly if daily is not None else None, counts=counts) * (scale if step is not None and counts is None else 1.0)
				else:
					free_loss = by_games(lambda sub: critic_loss({k_: v_[sub] for k_, v_ in free_out.items()}, p[sub], t[sub], sv[sub], cut(g, sub), cut(gv, sub), cut(e, sub), cut(ev, sub), head_w, config.growth_weight,
						share_now=sl[sub], daily=None if daily is None else tuple(d_[sub] for d_ in daily), belly=belly if daily is not None else None))
				if daily is not None:
					fixed[f"daily_visible_{name}"].append(fixed_daily(free_out, p, daily, config.growth_weight))
				six, end_ = fixed_losses(free_out, p, t, sv, g, gv, e, ev, config.growth_weight)
				fixed[f"six_visible_{name}"].append(six)
				fixed[f"end_visible_{name}"].append(end_)
				losses[f"visible_{name}"].append(float(free_loss.detach()) * read)
				losses[name].append(float(loss.detach()) * read)  # (critic_loss_own / _pool: the privileged head's alone, as before)
				loss = loss + free_loss
			if name == "own" and own_weight != 1.0:  # (config.critic_own_balance: our rows' share of the critic's movement)
				loss = loss * own_weight
			if first:
				opt.zero_grad(set_to_none=True)
			loss.backward()
			if last:
				norm = torch.nn.utils.clip_grad_norm_(cm.parameters(), max(float(config.grad_clip), 1e-6))  # (its return: the norm before the clip)
				grads[name].append(float(norm))
				opt.step()
			if not hasattr(cm, "free"):
				losses[name].append(float(loss.detach()) * read)
			sequence.append((name, losses[name][-1]))  # (the steps in order, own and pool: the learner's critic_steps/ charts)
		except RuntimeError as oom_error:
			if not out_of_memory(oom_error):  # (Apple's GPU raises a plain RuntimeError: train.out_of_memory, e5 2026-11-28)
				raise
			if games is None or first:
				opt.zero_grad(set_to_none=True)
			if torch.cuda.is_available():
				torch.cuda.empty_cache()
			if len(idx) <= CRITIC_OOM_FLOOR or (games is not None and step is None and len(np.unique(games)) < 2):
				raise
			oom["retries"] = oom.get("retries", 0) + 1
			if games is None:
				half = len(idx) // 2
				step_rows(name, idx[:half], {k: v[:half] for k, v in x.items()})
				step_rows(name, idx[half:], {k: v[half:] for k, v in x.items()})
			elif step is not None:  # (whole games, rows weighted: two halves of the chunk's rows inside the same step, the step's counts kept)
				half = len(idx) // 2
				step_rows(name, idx[:half], {k: v[:half] for k, v in x.items()}, games=games[:half], first=first, last=False, step=step)
				step_rows(name, idx[half:], {k: v[half:] for k, v in x.items()}, games=games[half:], first=False, last=last, step=step)
			else:  # (whole games: the chunk's games in two halves, each half whole games, the group's gradient still one)
				ug = np.unique(games)
				a_ = np.isin(games, ug[: len(ug) // 2])
				for part_, f_, l_ in ((a_, first, False), (~a_, False, last)):
					sel = torch.as_tensor(np.flatnonzero(part_), device=idx.device)
					step_rows(name, idx[sel], {k: v[sel] for k, v in x.items()}, games=games[part_], scale=scale, first=f_, last=l_)
	own_iter = prefetch(own_chunks)
	sources = [("own", own_iter, len(own_chunks)), ("pool", pool_iter, len(pool_chunks))]
	left = {name: count for name, _, count in sources}
	pool_at = 0
	while any(left.values()):
		for name, it, _ in sources:
			if not left[name] or (whole and name == "pool" and left["own"]):  # (whole games: our own rows' steps first, never inside a group's accumulation)
				continue
			left[name] -= 1
			rows, inputs = next(it)
			idx = torch.as_tensor(np.asarray(rows), device=device)
			if whole and name == "pool":
				games_, scale_, first_, last_, step_ = whole_meta[pool_at]
				pool_at += 1
				step_rows(name, idx, inputs, games=games_, scale=scale_ if step_ is None else 1.0, first=first_, last=last_, step=step_)
			else:
				step_rows(name, idx, model_inputs(inputs) if name == "own" else inputs)
			if crit.get("pace") is not None:  # (config.critic_pace)
				crit["pace"]()
	cm.eval()
	if marks is not None:
		marks("steps")
	for it in (own_iter, pool_iter):  # (their decode threads ended)
		if hasattr(it, "close"):
			it.close()
	stats["critic_oom_retries"] = int(oom.get("retries", 0))
	stats["critic_step_sequence"] = sequence
	for name, values in grads.items():
		if values:
			stats[f"critic_grad_{name}"] = float(np.mean(values))
			stats[f"critic_clipped_{name}"] = float(np.mean([v > float(config.grad_clip) for v in values]))
	for key, values in fixed.items():  # (each source's mean over the pass: critic_fixed_<six|end>_<visible_><own|pool>_mean)
		kept = [v for v in values if v == v]
		if kept:
			part, rest = key.split("_", 1)
			stats[f"critic_fixed_{part}_{rest}_mean"] = float(np.mean(kept))
	for name, values in losses.items():
		if values:
			q = max(1, len(values) // 4)
			stats[f"critic_loss_{name}_first"], stats[f"critic_loss_{name}_last"] = float(np.mean(values[:q])), float(np.mean(values[-q:]))
			stats[f"critic_loss_{name}_mean"] = float(np.mean(values))  # (the whole pass's, less noisy than a quarter's)
			if name in ("own", "pool"):
				stats[f"critic_steps_{name}"] = len(values)
				stats[f"critic_pass_{name}"] = [round(v, 4) for v in values]  # (each minibatch's loss in order: the log's pass line)
	if heldout is not None and len(heldout["decisions"]) and not thin and getattr(config, "critic_heldout_after", True):  # (the held-out tenth again after the steps: does the pass's gain reach games it never saw? off: e5 2026-11-20, its one reading not worth a pass)
		h_t, h_hidden, h_phi, _, h_m = pool_states(cm, heldout, device, config, oom=crit.get("oom"))
		h_out = critic_outputs(cm, h_hidden, h_phi, h_t["rivals"], h_t["mask"], h_t["share_logit"].float())
		stats["critic_unexplained_pool_heldout_after"] = critic_unexplained(h_out, torch.arange(h_m, device=device), h_t["targets"], h_t["share_valid"])
		del h_t, h_hidden, h_phi, h_out
	return stats


# (e5 2026-11-24 17:03) ppo_update's parts, each timed (t_<name>): the prepass's decode wait, policy forward, critic trunk,
# the nk_predict/foresight counts and the rest; a step's setup (its counts), a micro-batch's assembly, the padded share's
# GPU sync, its replay (the step graph or the eager forward+loss+backward), the once-an-update readings (the gradient
# check, the per-term gradients, the credit points' shares), the micro-batch's post (its sums, reads, nk_predict), the
# step's end (clip, optimizer, the read sync); t_tail: from the passes' end to the metrics (the critic's readings)
_TIMER_SYNC_UPDATES = 0  # (ALPHA_UPDATE_TIMERS_SYNC=N: the updates synced so far in this process)
UPDATE_TIMERS = ("setup", "pre_decode", "pre_policy", "pre_critic", "pre_nkp_fs", "pre_rest", "mid_critic", "mid_credit", "mid_order", "pass_setup", "step_setup", "assembly", "share_sync", "replay", "once", "post_micro", "step_end")


SHARED_PREFIXES = ("encode_", "blocks.", "unet.", "read_tiles.", "sides.", "tile_sides.", "join_", "stamp_")  # (foresight.gradient_check's shared layers)


def trunk_moments(model, optimizer):
	"""The trunk group's Adam moments read apart for its shared layers (SHARED_PREFIXES: the encoders, blocks, U-Net,
	tile readers) and the rest of it, the policy heads (e5's learning-rate readings, 2026-11-11): each part's signal
	fraction (battle_model.optim.signal_fraction's formula) and its mean |m| / sqrt(v), bias-corrected, over the weights
	that have had a gradient. One read of the device."""
	names = {id(p): name for name, p in model.named_parameters()}
	out = {}
	for group in optimizer.param_groups:
		if group.get("name") != "trunk" or "betas" not in group:
			continue
		beta1, beta2 = group["betas"]
		parts = {"body": [], "heads": []}
		for p in group["params"]:
			state = optimizer.state.get(p, {})
			if "exp_avg" not in state:
				continue
			step = float(state["step"])
			v = state["exp_avg_sq"].flatten() / (1 - beta2**step)
			live = v > 0
			ratio = (state["exp_avg"].flatten()[live] / (1 - beta1**step)).abs() / v[live].sqrt()
			parts["body" if names.get(id(p), "").startswith(SHARED_PREFIXES) else "heads"].append(ratio)
		k = (1 - beta1) / (1 + beta1)
		kept = [part for part in parts if parts[part]]
		ratios = [torch.cat(parts[part]) for part in kept]
		values = torch.stack([torch.stack([r.clamp(max=1.0).square().mean(), r.mean()]) for r in ratios]).tolist() if ratios else []
		for part, (r2, mean) in zip(kept, values):
			out[f"signal_{part}"], out[f"ratio_{part}"] = (r2 - k) / (1 - k), mean
	return out


def segment_surprises(targets, growth_real, value_all, growth_all, log_phi, share_trust, w, device):
	"""config.credit_segments: each decision's credit in three segments [n, 3] (0-2, 2-5, 5-7 days), each that window's
	real change less the heads' forecast for it, the share's (its baseline as the 7-day credit's: share_baseline) and the
	growth's (the log of our value) mixed by the share's weight w as the credit mixes them; nan where unknown. Their sum
	is the 7-day credit."""
	real = torch.from_numpy(np.asarray(targets, dtype=np.float32)).to(device) * 2 * SHARE_CHANGE_CAP - SHARE_CHANGE_CAP  # [n, K]
	predicted = torch.sigmoid(value_all) * 2 * SHARE_CHANGE_CAP - SHARE_CHANGE_CAP
	share = torch.stack([real[:, k] - share_baseline(real[:, k], predicted[:, k], share_trust) for k in range(real.shape[1])], dim=1)
	grown = torch.from_numpy(np.asarray(growth_real, dtype=np.float32)).to(device)
	growth = (grown - log_phi.unsqueeze(1)).clamp(-GROWTH_CAP, GROWTH_CAP) - (torch.sigmoid(growth_all) * 2 * GROWTH_CAP - GROWTH_CAP)
	cumulative = w.unsqueeze(1) * share + (1 - w.unsqueeze(1)) * growth  # [n, K]: the credit to day 2, 5, 7
	return torch.cat([cumulative[:, :1], cumulative[:, 1:] - cumulative[:, :-1]], dim=1)


def segment_shrinkage(evidence, min_players):
	"""(k, F, types) of a segment from its credit_evidence: each action type's mean gap m_t over the game-players and its
	sampling variance v_t = var_t / n, over the types with min_players; F = the types' precision-weighted spread of means
	sum w_t (m_t - m_w)^2 / (types - 1), w_t = 1 / v_t and m_w their weighted mean (with no real gaps chi-square over its
	degrees: mean 1 whatever the types' sizes), k = max(0, 1 - 1 / F); nan (0 types) with fewer than 2. Before
	2026-11-12 F was the means' plain variance over the v_t's mean: also 1 on average, but riding on the noisiest type's
	single draw (about z^2 of one type with 56 game-players against 600 for the rest: what lifted k7 to 0.17 at v3254,
	e5's 1b). With equal v_t the two are the same.
	Stratified by the kind of game (e5, 2026-11-12: the mixed line's shown and hidden games, where a type's surprise
	differs by kind and pooling them read that difference as the types' spread): an evidence key "kind/TYPE" is that
	type within that kind; each kind its own weighted centre, F = sum over kinds of sum w_t (m_t - m_wk)^2 over sum of
	(types_k - 1), min_players within a kind. Keys without a kind are one kind: today's F exactly."""
	kinds = {}
	for key, (n, total, squares) in (evidence or {}).items():
		if n < min_players:
			continue
		mean = total / n
		kinds.setdefault(key.rsplit("/", 1)[0] if "/" in key else "", []).append((mean, max(squares / n - mean * mean, 0.0) * n / (n - 1) / n))
	spread, degrees, types = 0.0, 0, 0
	for rows in kinds.values():
		if len(rows) < 2:
			continue
		means, weights = np.array([m for m, _ in rows]), 1.0 / np.maximum(np.array([v for _, v in rows]), 1e-12)
		centre = float((weights * means).sum() / weights.sum())
		spread += float((weights * (means - centre) ** 2).sum())
		degrees += len(rows) - 1
		types += len(rows)
	if degrees == 0:
		return float("nan"), float("nan"), types
	f = spread / degrees
	return max(0.0, 1.0 - 1.0 / f) if f > 0 else 0.0, f, types


def pooled_evidence(evidence):
	"""credit_evidence's sums with the kinds of game merged (each type's over every kind): the statistic before the
	stratification, for the log."""
	pooled = {}
	for key, sums in (evidence or {}).items():
		acc = pooled.setdefault(key.rsplit("/", 1)[-1], [0.0, 0.0, 0.0])
		for i in range(3):
			acc[i] += sums[i]
	return pooled


def share_baseline(real_change, predicted, trust):
	"""The schedule credit's baseline for the share's real change: the V7 change head's prediction as far as it is
	trusted (0..1: its explained variance's, CampaignLearner.trust), the batch's mean change for the rest. joint7's head
	was worse than a constant through version 55 (explained variance -0.02 to -0.12), and from day 45 the credit is all
	this term (share_weight_per_day): the head's error was most of the advantage there. A baseline does not change what
	the policy is credited for, only the advantage's variance."""
	known = torch.isfinite(real_change)
	mean = real_change[known].mean() if int(known.sum()) else torch.zeros((), device=real_change.device)
	return trust * predicted + (1.0 - trust) * mean


HORIZONS = (2, 5, 7)  # (the credit's day points; the fourth, the end, is labels.end_advantages' week of V_end)


def calibrated_baseline(real, forecast):
	"""config.credit_calibrated (e5 for the user, 2026-11-19): the baseline b = alpha + beta x forecast fitted by least
	squares on the rows where both are known, beta clamped to [0, 1] (a shrink toward the batch's mean: a forecast that
	anti-correlates leaves the mean alone); (b [n], alpha, beta). Its residual never has more variance than real's."""
	known = torch.isfinite(real) & torch.isfinite(forecast)
	if int(known.sum()) < 2:
		mean = real[known].mean() if int(known.sum()) else torch.zeros((), device=real.device)
		return torch.full_like(real, float(mean)), float(mean), 0.0
	r, f = real[known], forecast[known]
	spread = f.var(unbiased=False)
	beta = float(((r - r.mean()) * (f - f.mean())).mean() / spread) if float(spread) > 1e-12 else 0.0
	beta = min(1.0, max(0.0, beta))
	alpha = float(r.mean()) - beta * float(f.mean())
	return alpha + beta * forecast, alpha, beta


CALIBRATION_MODES = ("none", "growth", "all")


def calibration_mode(value):
	"""config.credit_calibrated as one of CALIBRATION_MODES (e5 for the user, 2026-11-19 19:11): "none" today's forms,
	"growth" the three growth terms fitted (calibrated_baseline) with the share terms on the trust, "all" the six fitted;
	a bool or "true"/"false" (the earlier flag, a staged line's words) read as all/none."""
	if isinstance(value, bool) or value is None:
		return "all" if value else "none"
	text = str(value).strip().lower()
	mode = {"true": "all", "1": "all", "yes": "all", "false": "none", "0": "none", "no": "none", "": "none"}.get(text, text)
	if mode not in CALIBRATION_MODES:
		raise ValueError(f"campaign.credit_calibrated: {value!r} is none of {CALIBRATION_MODES} (or true/false)")
	return mode


def game_player_mean(x, players):
	"""(mean, SE, game-players) of x [n] over its finite rows, each game-player (players [n]) weighted equally: the mean
	within a game-player first, then over them; the SE over the game-players' means."""
	ok = np.isfinite(x)
	if not ok.any():
		return float("nan"), float("nan"), 0
	ids, inverse = np.unique(players[ok], return_inverse=True)
	means = np.bincount(inverse, weights=x[ok]) / np.bincount(inverse)
	se = float(means.std(ddof=1) / np.sqrt(len(means))) if len(means) > 1 else float("nan")
	return float(means.mean()), se, int(len(means))


def gap_readings(d_share, d_grow, daily_real, value_daily_logit, growth_daily_logit, log_phi, players, belly, end_share):
	"""The play's per-update instrument (e5 for the user, 2026-11-22 12:23), readings only, before the credit is
	standardized or its mean removed, each game-player weighted equally (game_player_mean; players: streams[0]):
	growth_gap_d<k> (k 0..6) and its SE: the mean of d_grow (the real log growth to day k's end over our value at the
	decision, less the frozen critic's G_k: horizon_terms'); growth_gap_mix: d_grow at the belly's Poisson weights alone
	(no w(day)), over the weighted days, rows with all of them known; real_growth_d2/d5 and forecast_d2/d5 apart (a move
	in the gap ours or the forecast's on new states); share_gap_mix and share_real_mix (the share part and the real
	share change at the same weights): the self-play check."""
	from .belly import belly_weights

	to = lambda t: t.detach().cpu().double().numpy()  # noqa: E731 (to the CPU first: Apple's GPU has no float64, and this reading failed on every update of the Mac's run, e5 2026-11-30)
	dg, ds = to(d_grow), to(d_share)
	real_g = np.clip(np.asarray(daily_real[1], dtype=np.float64) - to(log_phi)[:, None], -GROWTH_CAP, GROWTH_CAP)
	fc_g = 1 / (1 + np.exp(-to(growth_daily_logit))) * 2 * GROWTH_CAP - GROWTH_CAP
	real_s = np.asarray(daily_real[0], dtype=np.float64) * 2 * SHARE_CHANGE_CAP - SHARE_CHANGE_CAP
	players = np.asarray(players)
	out = {}
	for k in range(min(7, dg.shape[1])):
		out[f"growth_gap_d{k}"], out[f"growth_gap_se_d{k}"], n_gp = game_player_mean(dg[:, k], players)
		if k == 0:
			out["gap_game_players"] = n_gp
	for k in (2, 5):
		out[f"real_growth_d{k}"] = game_player_mean(np.where(np.isfinite(dg[:, k]), real_g[:, k], np.nan), players)[0]
		out[f"forecast_d{k}"] = game_player_mean(np.where(np.isfinite(dg[:, k]), fc_g[:, k], np.nan), players)[0]
	w = np.asarray(belly_weights(belly, dg.shape[1] - 1, end_share)[0], dtype=np.float64)
	on = w > 0
	wn = w[on] / w[on].sum()
	mix = lambda x: np.where(np.isfinite(x[:, on]).all(axis=1), np.nan_to_num(x[:, on]) @ wn, np.nan)  # noqa: E731
	out["growth_gap_mix"], out["growth_gap_mix_se"], _ = game_player_mean(mix(dg), players)
	out["share_gap_mix"] = game_player_mean(mix(ds), players)[0]
	out["share_real_mix"] = game_player_mean(mix(real_s), players)[0]
	return out


def horizon_terms(targets, growth_real, value_k, growth_k, log_phi, share_trust, calibrated=False, horizons=HORIZONS, readings=True):
	"""The credit's two terms at each horizon of HORIZONS, [n, K] each, nan where the label is unknown: the share's real
	change less its baseline (trust x V_k + (1 - trust) x the batch's mean, share_baseline's; calibrated: alpha + beta x
	V_k) and the real log growth less its baseline (G_k's forecast whole; calibrated: alpha + beta x G_k). value_k,
	growth_k: the heads' logits [n, K]. Readings for each term and horizon (rows where known): alpha, beta, the variance
	ratio var(term) / var(real), rho (forecast against real) and s (the forecast's spread over the real's). calibrated:
	calibration_mode's word ("growth": the growth terms fitted, the share terms on the trust). Whatever the mode, each
	term also reads what the fit would give on the same rows (e5, 2026-11-19): fit_beta and fit_ratio. horizons: the
	days the columns are (the belly credit's: every day +0..+D, its readings off)."""
	mode = calibration_mode(calibrated)
	device = value_k.device
	real = torch.from_numpy(np.asarray(targets, dtype=np.float32)).to(device) * 2 * SHARE_CHANGE_CAP - SHARE_CHANGE_CAP
	predicted = torch.sigmoid(value_k.float()) * 2 * SHARE_CHANGE_CAP - SHARE_CHANGE_CAP
	grown = (torch.from_numpy(np.asarray(growth_real, dtype=np.float32)).to(device) - log_phi.unsqueeze(1)).clamp(-GROWTH_CAP, GROWTH_CAP)
	forecast = torch.sigmoid(growth_k.float()) * 2 * GROWTH_CAP - GROWTH_CAP
	share, growth, stats = torch.empty_like(real), torch.empty_like(grown), {}
	for k, h in enumerate(horizons):
		for name, x, f, out in (("share", real[:, k], predicted[:, k], share), ("growth", grown[:, k], forecast[:, k], growth)):
			fitted = calibrated_baseline(x, f)
			if mode == "all" or (mode == "growth" and name == "growth"):
				b, alpha, beta = fitted
			elif name == "share":
				b, beta = share_baseline(x, f, share_trust), float(share_trust)
				known = torch.isfinite(x)
				alpha = (1.0 - beta) * (float(x[known].mean()) if int(known.sum()) else 0.0)
			else:
				b, alpha, beta = f, 0.0, 1.0
			out[:, k] = x - b
			if not readings:
				continue
			known = torch.isfinite(x) & torch.isfinite(f)
			tag = f"credit_{name}{h}"
			stats[f"{tag}_alpha"], stats[f"{tag}_beta"] = alpha, beta
			stats[f"{tag}_n"] = int(known.sum())  # (the rows behind the term's readings: e5, the gate's sample size)
			if int(known.sum()) > 2:
				xs, fs, rs = x[known], f[known], out[:, k][known]
				sx, sf = float(xs.std()), float(fs.std())
				stats[f"{tag}_var_ratio"] = float(rs.var() / xs.var().clamp(min=1e-12))
				stats[f"{tag}_rho"] = float(((xs - xs.mean()) * (fs - fs.mean())).mean() / max(sx * sf, 1e-12))
				stats[f"{tag}_s"] = sf / max(sx, 1e-12)
				stats[f"{tag}_fit_beta"] = fitted[2]  # (if fitted: the readings beside the run's own, on the same rows)
				stats[f"{tag}_fit_ratio"] = float((xs - fitted[0][known]).var() / xs.var().clamp(min=1e-12))
	return share, growth, stats


class CreditGateError(RuntimeError):
	"""The credit's baselines would add variance (credit_gate_check): the run stops before the policy's first step."""


def credit_gate_check(stats, calibrated, ratio_max=1.2, share_trust=0.0, trust_floor=0.4):
	"""(e5 for the user, 2026-11-19) the policy's first update, before any step: prints each of the six terms' rho (the
	forecast against the real), s (the forecast's spread over the real's) and the variance ratio its baseline gives;
	uncalibrated, any ratio above ratio_max stops the run (CreditGateError): the credit would be noisier than with no
	baseline at all. The share terms' baseline is trust x V_k + (1 - trust) x the batch's mean, and at the first update the
	trust is 0 (nothing measured yet): their measured ratio is 1 by construction. So for them the gate also reads the ratio
	the run WILL use from its second update, at t = max(share_trust, trust_floor): 1 - 2 t rho s + t^2 s^2 (e5's review,
	item 1), and gates on the larger of the two. The growth terms take their forecast whole: their measured ratio.
	calibrated (calibration_mode): "all" prints and never stops (a fitted ratio is at most 1); "growth" gates the share
	terms as above (the growth terms fitted cannot pass 1). Each term also prints what the fit would give (fit_beta,
	fit_ratio), whatever the mode."""
	mode = calibration_mode(calibrated)
	t = max(float(share_trust), float(trust_floor))
	rows = []
	for name in ("share", "growth"):
		for h in HORIZONS:
			tag = f"credit_{name}{h}"
			rho, s_, ratio, beta = (stats.get(f"{tag}_{k}", float("nan")) for k in ("rho", "s", "var_ratio", "beta"))
			at = 1.0 - 2.0 * t * rho * s_ + t * t * s_ * s_ if name == "share" and mode != "all" else float("nan")
			fit = (stats.get(f"{tag}_fit_beta", float("nan")), stats.get(f"{tag}_fit_ratio", float("nan")))
			rows.append((f"{name}{h}", rho, s_, ratio, beta, at, int(stats.get(f"{tag}_n", 0)), fit))
			if at == at:
				stats[f"{tag}_var_ratio_at_trust"] = at
	label = {"none": "uncalibrated", "growth": "the growth terms calibrated", "all": "calibrated"}[mode]
	print(f"campaign credit gate (the policy's first update, before any step; {label}; the share terms also at trust {t:.2f}): "
		+ "  ".join(f"{n} rho {r:+.3f} s {sp:.2f} ratio {v:.2f}" + (f" (at trust {t:.2f}: {a:.2f})" if a == a else "") + f" beta {b:.2f} n {k} (if fitted: beta {fb:.2f} ratio {fr:.2f})" for n, r, sp, v, b, a, k, (fb, fr) in rows), flush=True)
	bad = [(n, max(v, a if a == a else v)) for n, _, _, v, _, a, _, _ in rows if (v == v and v > ratio_max) or (a == a and a > ratio_max)]
	if bad and mode != "all":
		raise CreditGateError(f"THE CREDIT GATE: the baselines add variance on {', '.join(f'{n} (ratio {v:.2f})' for n, v in bad)} (over {ratio_max}): stopped before the policy's first step; campaign.credit_calibrated=growth (or all) or the user's word")


POINT_NAMES = ("2", "5", "7", "end")
EQUALIZE_ROUNDS, EQUALIZE_TOLERANCE, EQUALIZE_CLAMP = 12, 0.005, 8.0


def point_components(z, valid, effective):
	"""Each point's term of A at the effective weights: e_k z_k over the sum of e_j over the row's known points, 0 where
	unknown ([n, K]), and that sum [n]."""
	total = (effective * valid.float()).sum(dim=1)
	return torch.where(valid, effective * z.nan_to_num(0.0), torch.zeros_like(z)) / total.clamp(min=1e-12).unsqueeze(1), total


def rms_shares(components, rows):
	"""Each point's rms over the rows where A is known (its term 0 where unknown), as shares of their sum: each point's
	effect on the advantage (e5 for the user, 2026-11-19 19:39: the judge of "equal effects", band 0.20-0.30)."""
	if int(rows.sum()) == 0:
		return torch.full((components.shape[1],), float("nan"), device=components.device)
	rms = components[rows].pow(2).mean(dim=0).sqrt()
	return rms / rms.sum().clamp(min=1e-12)


def four_point(parts, end_part, weights, equalize=False, stats=None):
	"""The credit of the four points (e5 for the user, 2026-11-19: "ensuring equal effects is the minimum"): each point's
	credit standardized over the rows where it is known (z_k), then A = the sum over the row's known points of
	weight_k x z_k over the sum of those weights (a row near the game's end keeps its shorter horizons, at its scale);
	nan where no point is known. parts [n, 3] (2, 5, 7 days), end_part [n] or None. (A [n], components [n, 4]: each
	point's term of A, 0 where unknown; nan rows where A is).
	equalize (config.credit_equalize; e5 19:39): equal weights give effects that follow each point's coverage (a point
	known on half the rows has about half the effect), so the weights become effective weights e_k = weight_k x m_k,
	m found without gradient so that each point's rms share of A (rms_shares, on all the update's rows) is its target
	weight_k over the weights of the points with known rows: m_k <- m_k x target_k / share_k, renormalized to geometric
	mean 1 over those points, clamped to [1/8, 8], until every share is within 0.005 or 12 rounds. Off: today's A bit
	for bit. stats (a dict): credit_rms_share_<point> as run, credit_weight_eff_<point> (e over the present points'
	sum), credit_equalize_rounds, credit_equalize_clamped (1 when an m sits at a bound: a point too rare to reach its
	share), whatever the switch."""
	n, device = parts.shape[0], parts.device
	end_t = torch.from_numpy(np.asarray(end_part, dtype=np.float32)).to(device) if end_part is not None else torch.full((n,), float("nan"), device=device)
	columns = torch.cat([parts.float(), end_t.unsqueeze(1)], dim=1)
	z = torch.full_like(columns, float("nan"))
	for k in range(columns.shape[1]):
		known = torch.isfinite(columns[:, k])
		if int(known.sum()) > 1:
			x = columns[:, k][known]
			z[:, k][known] = (x - x.mean()) / (x.std() + 1e-8)
	w = torch.tensor([float(v) for v in weights], dtype=torch.float32, device=device)
	valid = torch.isfinite(z)
	present = valid.any(dim=0) & (w > 0)
	effective, rounds, clamped = w, 0, False
	if equalize and int(present.sum()) > 1:
		with torch.no_grad():
			target = torch.where(present, w, torch.zeros_like(w))
			target = target / target.sum()
			m = torch.ones_like(w)
			while True:
				components, total = point_components(z, valid, w * m)
				share = rms_shares(components, total > 0)
				if not bool(torch.isfinite(share[present]).all()) or float((share - target)[present].abs().max()) < EQUALIZE_TOLERANCE or rounds >= EQUALIZE_ROUNDS:
					break
				m = torch.where(present, m * target / share.clamp(min=1e-6), m)
				m = torch.where(present, m / m[present].log().mean().exp(), m)
				m = m.clamp(1.0 / EQUALIZE_CLAMP, EQUALIZE_CLAMP)
				rounds += 1
			effective = w * m
			clamped = bool(((m[present] >= EQUALIZE_CLAMP * (1 - 1e-6)) | (m[present] <= (1 + 1e-6) / EQUALIZE_CLAMP)).any())
	components, total = point_components(z, valid, effective)
	advantage = torch.where(total > 0, components.sum(dim=1), torch.full((n,), float("nan"), device=device))
	if stats is not None:
		share = rms_shares(components, total > 0)
		eff = torch.where(present, effective, torch.zeros_like(effective))
		eff = eff / eff.sum().clamp(min=1e-12)
		for k, name in enumerate(POINT_NAMES):
			stats[f"credit_rms_share_{name}"] = float(share[k])
			stats[f"credit_weight_eff_{name}"] = float(eff[k]) if bool(present[k]) else float("nan")
		stats["credit_equalize_rounds"], stats["credit_equalize_clamped"] = rounds, float(clamped)
	components = torch.where((total > 0).unsqueeze(1), components, torch.full_like(components, float("nan")))
	return advantage, components


BELLY_CLASS_MIN = 30  # (the belly credit's agreement table: a class of this many rows or more)


def belly_gate(stats, weights, calibrated, ratio_max=1.2, share_trust=0.0, trust_floor=0.4, check=False, judge=True):
	"""(e5, 2026-11-20 07:04) the credit gate's table per day in the belly: for each day with weight, its weight and each
	term's rho, s, variance ratio (the share's at the trust the run will use, max(trust, floor), as credit_gate_check's),
	the fit's ratio and the rows; printed at the policy's first update. check: printed, and (judge) a weighted day's
	ratio above ratio_max stops the run (CreditGateError) unless calibrated "all", as credit_gate_check does on the four
	points; judge False (the bootstrap gate judges: belly_gate_bootstrap): the table a reading (e5, 2026-11-21: the
	correlation, the ratio at the trust in use and at the fitted scale, per day, to tell a wrong scale from no ranking).
	[(day, weight, share (rho, s, ratio, fit_ratio, n), growth (...))]."""
	mode = calibration_mode(calibrated)
	t = max(float(share_trust), float(trust_floor))
	rows, bad = [], []
	for k, w in enumerate(weights):
		if w <= 0:
			continue
		cells = []
		for name in ("share", "growth"):
			tag = f"credit_{name}{k}"
			rho, s_, ratio, fit, n, beta = (stats.get(f"{tag}_{key}", float("nan")) for key in ("rho", "s", "var_ratio", "fit_ratio", "n", "fit_beta"))
			if name == "share" and mode != "all" and rho == rho and s_ == s_:
				ratio = max(ratio, 1.0 - 2.0 * t * rho * s_ + t * t * s_ * s_) if ratio == ratio else 1.0 - 2.0 * t * rho * s_ + t * t * s_ * s_
			if ratio == ratio and ratio > ratio_max:
				bad.append((f"{name} day {k}", ratio))
			cells.append((rho, s_, ratio, fit, int(n) if n == n else 0, float(beta)))
		rows.append((k, float(w), cells[0], cells[1]))
	if check:
		print(f"campaign belly credit {'gate' if judge else 'readings'} (the policy's first update, before any step; {mode}; the share terms at trust {t:.2f}): day weight | share rho s ratio fit(beta) n | growth rho s ratio fit(beta) n"
			+ ("" if judge else "  [a reading: rho the forecast's correlation with the outcome, ratio at the trust in use, fit at the least-squares scale beta in [0, 1]; the bootstrap gate judges]"), flush=True)
		for k, w, sh, gr in rows:
			print(f"  {k:2d} {w:.3f} | " + " | ".join(f"{c[0]:+.3f} {c[1]:.2f} {c[2]:.2f} {c[3]:.2f}({c[5]:.2f}) {c[4]}" for c in (sh, gr)), flush=True)
		if bad and mode != "all" and judge:
			raise CreditGateError(f"THE CREDIT GATE (the belly): the baselines add variance on {', '.join(f'{n} (ratio {v:.2f})' for n, v in bad)} (over {ratio_max}): stopped before the policy's first step; campaign.credit_calibrated=growth (or all) or the user's word")
	return rows


BELLY_GATE_RESAMPLES = 200  # (the gate's bootstrap over games: e5's word, 2026-11-21)
BELLY_GATE_MIN_GAMES = 30  # (a cell whose day is known in fewer games is printed and marked, not judged)


def _moments(groups, n_groups, *columns):
	"""Per-group sums [G, 1 + 2 len + pairs]: the count, each column's sum and sum of squares, and the first column's
	cross sums with the others (float64)."""
	out = [np.bincount(groups, minlength=n_groups).astype(np.float64)]
	for col in columns:
		out += [np.bincount(groups, weights=col, minlength=n_groups), np.bincount(groups, weights=col * col, minlength=n_groups)]
	for col in columns[1:]:
		out.append(np.bincount(groups, weights=columns[0] * col, minlength=n_groups))
	return np.stack(out, axis=1)


def _ratio(m, coef):
	"""var(x - coef f) / var(x) from moments [..., 6] (n, Sx, Sxx, Sf, Sff, Sxf); nan where var(x) is 0 or n < 3."""
	n = m[..., 0]
	with np.errstate(invalid="ignore", divide="ignore"):
		mx, mf = m[..., 1] / n, m[..., 3] / n
		vx, vf, cov = m[..., 2] / n - mx * mx, m[..., 4] / n - mf * mf, m[..., 5] / n - mx * mf
		r = 1.0 - 2.0 * coef * cov / vx + coef * coef * vf / vx
	return np.where((n >= 3) & (vx > 1e-15), r, np.nan)


def belly_gate_bootstrap(real_share, f_share, real_growth, f_growth, w_mix, weights, games, share_trust, trust_floor, calibrated, ratio_max=1.2,
	resamples=BELLY_GATE_RESAMPLES, min_games=BELLY_GATE_MIN_GAMES, seed=0, check=False):
	"""(e5 for the user, 2026-11-21: the gate at 1.2 was a coin flip, growth7 1.13 / 1.12 / 1.20 / 0.87 over four
	tables) the belly gate judged on its spread over GAMES: each weighted day's two cells (the share at the gate's
	trust max(trust, floor) as belly_gate does, the growth as run: its forecast whole), each resampled over the update's
	games (resamples, seeded); a cell stops the run (check) only when its 5th percentile is above ratio_max; a cell
	whose day is known in under min_games games is printed and marked, not judged; calibrated "all": nothing judged.
	Also the weighted total: the credit's days part as it runs (each row's known days at the belly's weights, the
	share's weight w(day) against the growth's) with the baselines against without, var(with) / var(without), and its
	interval (judged as a reading only). Arrays [n, K] in real units (nan unknown); w_mix [n]; games [n] ints.
	(rows: [(name, day, weight, value, p5, p95, rows, games, judged)], total (value, p5, p95, rows, games))."""
	mode = calibration_mode(calibrated)
	t_run, t_gate = float(share_trust), max(float(share_trust), float(trust_floor))
	games = np.asarray(games)
	_, g = np.unique(games, return_inverse=True)
	G = int(g.max()) + 1 if g.size else 0
	rng = np.random.default_rng(seed)
	counts = rng.multinomial(G, np.full(G, 1.0 / G), size=resamples).astype(np.float64) if G else np.zeros((resamples, 0))
	rows, bad = [], []
	coef_of = {}
	for k, w in enumerate(weights):
		if w <= 0:
			continue
		for name, x, f in (("share", real_share[:, k], f_share[:, k]), ("growth", real_growth[:, k], f_growth[:, k])):
			known = np.isfinite(x) & np.isfinite(f)
			gk = g[known]
			m = _moments(gk, G, x[known].astype(np.float64), f[known].astype(np.float64))
			fitted = (mode == "all") or (mode == "growth" and name == "growth")
			if fitted:  # (calibrated: alpha + beta f, beta in [0, 1] fitted on the update's rows)
				tot = m.sum(axis=0)
				n_ = max(tot[0], 1.0)
				vx, vf, cov = tot[2] / n_ - (tot[1] / n_) ** 2, tot[4] / n_ - (tot[3] / n_) ** 2, tot[5] / n_ - tot[1] * tot[3] / n_ ** 2
				coef = float(min(1.0, max(0.0, cov / vf))) if vf > 1e-15 else 0.0
				coefs = (coef,)
			elif name == "share":
				coefs = (t_run, t_gate)
			else:
				coefs = (1.0,)
			coef_of[(name, k)] = coefs[0]
			value = max(float(_ratio(m.sum(axis=0), c)) for c in coefs)
			boot = np.max(np.stack([_ratio(counts @ m, c) for c in coefs]), axis=0)
			boot = boot[np.isfinite(boot)]
			p5, p95 = (float(np.percentile(boot, 5)), float(np.percentile(boot, 95))) if boot.size else (float("nan"), float("nan"))
			n_games = int(np.unique(gk).size)
			judged = not fitted and mode != "all" and n_games >= min_games
			rows.append((name, k, float(w), value, p5, p95, int(known.sum()), n_games, judged))
			if judged and p5 == p5 and p5 > ratio_max:
				bad.append((f"{name} day {k}", value, p5))
	# the weighted total: the days' part of the credit with the baselines against the real gains alone
	num_res = np.zeros(len(g)); num_real = np.zeros(len(g)); den = np.zeros(len(g))
	om = np.asarray(w_mix, dtype=np.float64)
	for k, w in enumerate(weights):
		if w <= 0:
			continue
		xs, fs, xg, fg = (np.asarray(a[:, k], dtype=np.float64) for a in (real_share, f_share, real_growth, f_growth))
		ok = np.isfinite(xs) & np.isfinite(fs) & np.isfinite(xg) & np.isfinite(fg)
		res = om * (xs - coef_of[("share", k)] * fs) + (1 - om) * (xg - coef_of[("growth", k)] * fg)
		real = om * xs + (1 - om) * xg
		num_res += np.where(ok, w * res, 0.0); num_real += np.where(ok, w * real, 0.0); den += np.where(ok, w, 0.0)
	have = den > 0
	a_res, a_real = num_res[have] / den[have], num_real[have] / den[have]
	gt = g[have]
	mt = np.stack([np.bincount(gt, minlength=G).astype(np.float64), np.bincount(gt, weights=a_real, minlength=G), np.bincount(gt, weights=a_real ** 2, minlength=G),
		np.bincount(gt, weights=a_res, minlength=G), np.bincount(gt, weights=a_res ** 2, minlength=G)], axis=1) if G else np.zeros((0, 5))

	def total_ratio(m):
		n = m[..., 0]
		with np.errstate(invalid="ignore", divide="ignore"):
			vr = m[..., 2] / n - (m[..., 1] / n) ** 2
			vs = m[..., 4] / n - (m[..., 3] / n) ** 2
			return np.where((n >= 3) & (vr > 1e-15), vs / vr, np.nan)

	tv = float(total_ratio(mt.sum(axis=0))) if G else float("nan")
	tb = total_ratio(counts @ mt) if G else np.array([])
	tb = tb[np.isfinite(tb)]
	total = (tv, float(np.percentile(tb, 5)) if tb.size else float("nan"), float(np.percentile(tb, 95)) if tb.size else float("nan"), int(have.sum()), int(np.unique(gt).size))
	if check:
		print(f"campaign belly credit gate (the policy's first update, before any step; {mode}; the share at trust {t_gate:.2f}, as run {t_run:.2f}; {resamples} resamples over {G} games; "
			f"a cell stops only if its 5th percentile is over {ratio_max}): cell day weight | ratio [p5, p95] rows games", flush=True)
		for name, k, w, v, p5, p95, n_rows, n_games, judged in rows:
			print(f"  {name:6s} {k:2d} {w:.3f} | {v:.3f} [{p5:.3f}, {p95:.3f}] {n_rows} {n_games}{'' if judged else '  (NOT JUDGED: ' + ('fitted' if mode != 'none' and (mode == 'all' or name == 'growth') else f'under {min_games} games') + ')'}", flush=True)
		print(f"  THE WEIGHTED TOTAL (the days' part of the credit with the critic's baselines over without): {total[0]:.3f} [{total[1]:.3f}, {total[2]:.3f}] {total[3]} rows {total[4]} games (under 1: the critic makes the credit cleaner)", flush=True)
		if bad and mode != "all":
			raise CreditGateError(f"THE CREDIT GATE (the belly, bootstrap over games): the baselines add variance on {', '.join(f'{n} (ratio {v:.2f}, 5th percentile {p:.2f})' for n, v, p in bad)} (over {ratio_max}): stopped before the policy's first step; the user's word")
	return rows, total


def belly_credit(parts, end_part, lam, end_share, stats=None):
	"""The belly credit (config.credit_belly at the learner's B; e5 for the user, 2026-11-19 20:33, 2026-11-20 07:04): A = the sum over the row's known
	days of w_k x part_k plus the end's weight x the end point, over the sum of those weights (a row lacking a day: that
	day left out and its weights renormalized, as four_point; nan where nothing is known); real units, no standardizing
	per day, one standardization after (as now). parts [n, days + 1]: each day's w(day) x the share's term + (1 - w(day))
	x the growth's; end_part [n] (the week of V_end) or None. (A [n], components [n, days + 2]: each day's term of A and
	the end's, 0 where unknown). stats: the weights in use (credit_belly_*), each day's rms share of A
	(credit_belly_rms: a list, the end last)."""
	from .belly import belly_weights, ninety_day

	n, k = parts.shape
	weights, tail = belly_weights(lam, k - 1, end_share)  # (the critic's weights at the same B: day by day to 1 - end_share, the end end_share)
	last = min(ninety_day(lam, end_share), k - 1)
	w = torch.tensor(weights, dtype=torch.float32, device=parts.device)
	end_t = torch.from_numpy(np.asarray(end_part, dtype=np.float32)).to(parts.device) if end_part is not None else torch.full((n,), float("nan"), device=parts.device)
	valid = torch.isfinite(parts) & (w > 0)
	end_known = torch.isfinite(end_t) & (tail > 0)
	total = (w * valid.float()).sum(dim=1) + tail * end_known.float()
	day_terms = torch.where(valid, w * parts.nan_to_num(0.0), torch.zeros_like(parts)) / total.clamp(min=1e-12).unsqueeze(1)
	end_term = torch.where(end_known, tail * end_t.nan_to_num(0.0), torch.zeros_like(end_t)) / total.clamp(min=1e-12)
	components = torch.cat([day_terms, end_term.unsqueeze(1)], dim=1)
	advantage = torch.where(total > 0, components.sum(dim=1), torch.full((n,), float("nan"), device=parts.device))
	if stats is not None:
		rows = total > 0
		rms = components[rows].pow(2).mean(dim=0).sqrt() if int(rows.sum()) else torch.zeros(k + 1, device=parts.device)
		stats.update({"credit_belly": float(lam), "credit_belly_last_day": last, "credit_belly_end_weight": tail, "credit_belly_weights": [round(v, 4) for v in weights[: last + 1]],
			"credit_belly_rms": [round(float(v), 4) for v in (rms / rms.sum().clamp(min=1e-12))], "credit_belly_end_known": float(end_known.float().mean()),
			"credit_belly_days_known": float(valid.any(dim=1).float().mean())})
	return advantage, components


BELLY_TRUST_MIN_ROWS = 200  # (the first policy update's trust from its own rows: a weighted day with fewer known rows is left out)


def belly_value_parts(value_daily_logit, daily_targets):
	"""(config.credit_belly) the critic's daily share heads' fit on these rows, day by day: [(var(real - forecast),
	var(real)), ...] [days], in the labels' encoding (as value_parts_d<k>: explained variance is unchanged by the
	linear map to real units), nan where a day has fewer than 2 known rows; and each day's known rows."""
	forecast = torch.sigmoid(value_daily_logit.float()).detach().cpu().numpy()
	real = np.asarray(daily_targets, dtype=np.float32)
	days = min(forecast.shape[1], real.shape[1])
	return [residual_variances(forecast[:, k], real[:, k]) for k in range(days)], [int(np.isfinite(real[:, k]).sum()) for k in range(days)]


def belly_ev(evs, weights):
	"""The belly's explained variance: each weighted day's explained variance at the belly's own weights (the critic's
	at the same B; the end apart, it is not a share baseline), over the weights of the days that have one; None when
	none has (e5 for the user, 2026-11-21: the share baseline built from days 0..6 is not scaled by a head it never
	reads, V7)."""
	total = used = 0.0
	for ev, w in zip(evs, weights):
		if w > 0 and ev is not None and np.isfinite(ev):
			total, used = total + w * float(ev), used + w
	return total / used if used > 0 else None


def belly_first_trust(parts, rows, weights, trust_full_ev, trust_floor, min_rows=BELLY_TRUST_MIN_ROWS):
	"""(config.credit_belly) the trust of the policy's first update, before the learner has measured one: the belly's
	explained variance on this update's own rows (the critic as the gate reads it) over trust_full_ev, floored at
	trust_floor; a weighted day with under min_rows known rows left out, and the floor when none is left. (trust, ev
	or None)."""
	evs = [1.0 - r / v if n >= min_rows and np.isfinite(r) and np.isfinite(v) and v > 0 else None for (r, v), n in zip(parts, rows)]
	ev = belly_ev(evs, weights)
	if ev is None:
		return float(trust_floor), None
	return float(max(trust_floor, min(1.0, max(0.0, ev / trust_full_ev)))), ev


def class_agreement(classes, game, columns, min_rows=BELLY_CLASS_MIN):
	"""(e5's agreement reading) each class's mean and game-clustered t of each column ({name: [n] standardized credit},
	nan rows left out): {class: {name: (mean, t, rows)}}, classes of min_rows or more."""
	out = {}
	for name, y in columns.items():
		y = np.asarray(y, dtype=np.float64)
		for cls in np.unique(classes):
			m = (classes == cls) & np.isfinite(y)
			if m.sum() < min_rows:
				continue
			v, g = y[m], game[m]
			mean = v.mean()
			codes, inverse = np.unique(g, return_inverse=True)
			sums = np.bincount(inverse, weights=v - mean)
			se = np.sqrt((sums ** 2).sum()) / len(v)
			out.setdefault(str(cls), {})[name] = (float(mean), float(mean / se) if se > 0 else float("nan"), int(m.sum()))
	return out


def horizon_gradient_shares(model, out, batch, final, clip):
	"""Each credit point's share of the policy term's gradient norm on one micro-batch (e5, 2026-11-19: "equal effect" is
	judged on it): the surrogate with the advantage replaced by the point's term of it (final [m, 4], horizon_final's:
	the four sum to the advantage), its gradient's norm over the model's trainable weights; shares of the four norms'
	sum, under credit_grad_share_<2|5|7|end>."""
	keep = batch["keep"]
	logp, _ = chosen_logp(out, {k: batch[k] for k in ("kind", "action", "index", "cell")})
	logp = torch.where(keep > 0, logp, batch["old_logp"])
	ratio = (logp - batch["old_logp"]).exp()
	credit = keep * batch["credited"]
	params = [p for p in model.parameters() if p.requires_grad]
	norms = []
	for k in range(final.shape[1]):
		a = final[:, k].nan_to_num(0.0).to(ratio.dtype)
		term = -(torch.minimum(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a) * credit).sum() / batch["count_credit"]
		grads = torch.autograd.grad(term, params, retain_graph=k < final.shape[1] - 1, allow_unused=True)
		norms.append(float(torch.sqrt(sum(g.float().pow(2).sum() for g in grads if g is not None))))
	total = sum(norms) or 1e-12
	return {f"credit_grad_share_{name}": norm / total for name, norm in zip(("2", "5", "7", "end"), norms)}


STEP_CLASS_PRIOR = 50.0  # rows at 0 added to each class's mean rest (step_credit): a class of few rows is barely corrected


def step_classes(kind, action):
	"""[N] each decision's class for the step credit's correction (step_credit): its action type, an exchange's apart
	from a turn's (a MULTI there is another thing); every question the class 0."""
	return (action + 1).clamp(min=0) + (kind == c.DecisionKind.EXCHANGE).long() * (c.N_ACTION_TYPES + 1)


def forecast_trust(real, forecast, full_ev):
	"""0..1: how far a forecast [N] of the real outcome [N] is trusted for its step (step_credit's trust): its explained
	variance on the rows where both are known, over full_ev (config.trust_full_ev). A fit, not a slope: the baseline's
	coefficient (share_baseline's trust) says how to scale a forecast, not how good its steps are."""
	known = torch.isfinite(real) & torch.isfinite(forecast)
	if int(known.sum()) < 2:
		return 0.0
	spread = float(real[known].var())
	if spread < 1e-12:
		return 0.0
	explained = 1.0 - float((real[known] - forecast[known]).pow(2).mean()) / spread
	return float(min(1.0, max(0.0, explained / full_ev)))


def forecast_steps(forecast, step, day):
	"""[N] the forecast at the player's next turn decision that day (step [N]: its row, -1 none) less the forecast here;
	nan where there is none that day."""
	j = step.clamp(min=0)
	same = (step >= 0) & (day[j] == day)
	return torch.where(same, forecast[j] - forecast, torch.full_like(forecast, float("nan")))


# The classes whose mean own step an update reports (schedule_stats' step_<name>: TensorBoard campaign_step/<name>): what
# the step credit says of each action type before the week's outcome corrects it (step_credit)
STEP_REPORT = (("move", 0, c.ActionType.MOVE), ("travel", 0, c.ActionType.TRAVEL), ("build", 0, c.ActionType.BUILD), ("recruit", 0, c.ActionType.RECRUIT), ("upgrade", 0, c.ActionType.UPGRADE),
	("hire", 0, c.ActionType.HIRE), ("trade", 0, c.ActionType.TRADE), ("multi", 0, c.ActionType.MULTI), ("exchange_multi", 1, c.ActionType.MULTI), ("exchange_army", 1, c.ActionType.ARMY))


def step_report(moved, kind, action):
	"""{step_<name>: the mean own step of STEP_REPORT's classes with a row (floats)}: moved [N] forecast_steps'."""
	out = {}
	for name, exchange, kind_of in STEP_REPORT:
		rows = torch.isfinite(moved) & (action == int(kind_of)) & ((kind == c.DecisionKind.EXCHANGE) == bool(exchange))
		if int(rows.sum()):
			out[f"step_{name}"] = float(moved[rows].mean())
	return out


def step_credit(term, forecast, step, day, trust, classes=None, price=None, outcome_share_min=0.25):
	"""SET ASIDE (the user, 2026-11-09: "I do not want any value on actual steps, only on day+2/5/7", until its effect
	can be measured apart): nothing calls it, ppo_update's call is commented out. What gave pause: it credits what a
	decision does at once, so a purchase paid with traded resources starts from a loss in our value, and the price was
	felt too high (2e-4 is ~21 gold a decision at the 8 joint7 games' median value, 0.27% of our value a player-day).
	Measured there for when it is tried (scratchpad audit/f1.py, f2.py): a MOVE collecting 250+ gold +0.0209 (97%
	positive), a MOVE changing nothing -0.0007; a BUILD paid by trades +0.0007 +- 0.0043 (our value -0.082 at once,
	G7's forecast +0.083; its 7-day credit -0.006), a RECRUIT paid by trades -0.0079 +- 0.0020 (7-day credit -0.035).

	A schedule credit term [N] with its forecast's step (config.step_credit; the 2026-11-09 audit). The term is the
	outcome less the forecast here: the step (the forecast [N] at the player's next turn decision that day, step [N] its
	row, less the forecast here) + the rest (the outcome less the forecast there: a week of everyone's luck, shared by
	the day's decisions: 96.5% of the advantage's variance was). The step is the decision's own; the rest counts at
	  s = 1 - (1 - outcome_share_min) x trust       (the old horizon credit's rule, the battle credit's)
	credit = step - price + s x rest + (1 - s) x the class's mean rest
	classes [N] (step_classes; None: no correction): the mean rest of a class's rows this update (shrunk toward 0 by
	STEP_CLASS_PRIOR rows) is what the forecast gets wrong right after such a decision, on average. Without it a class
	is taught the forecast's habit as if it were the action's effect (measured on 8 joint7 games: after an UPGRADE G7's
	forecast falls 0.0070 while Φ loses 0.0002 and the week's outcome says +0.007 +- 0.008; after an exchange's MULTI
	-0.0028 against +0.0008 +- 0.0014). With it each class's mean credit is the outcome's, as before the step; the step
	sorts the decisions within the class.
	price [N] (None: none): what a decision costs (config.step_price, 0 for END and a question). A useless action's step
	is ~0, which is right (it loses nothing) and no reason to stop: the price is the reason, a little under the
	smallest action worth making. It is charged here, on the decision that made it, not in the 7-day labels: there
	the whole day's count would be every decision's of that day (one number a day again), the heads would have to learn
	it, and most of it would be a bonus for ending the day.
	The step alone (with its class's whole mean rest) where the term is unknown (its 7-day outcome), the term alone
	where the step is (the day's last turn decision; a step to a later day carries the night's luck and another day's
	horizon)."""
	s = 1.0 - (1.0 - outcome_share_min) * float(min(1.0, max(0.0, trust)))
	moved = forecast_steps(forecast, step, day)
	stepped = torch.isfinite(moved)
	both = torch.isfinite(term) & stepped
	rest = torch.where(both, term - moved, torch.zeros_like(term))
	correction = torch.zeros_like(term)
	if classes is not None and int(both.sum()):
		count = int(classes.max()) + 1
		sums = torch.zeros(count, device=term.device, dtype=term.dtype).index_add_(0, classes[both], rest[both])
		rows = torch.zeros(count, device=term.device, dtype=term.dtype).index_add_(0, classes[both], torch.ones_like(rest[both]))
		correction = (sums / (rows + STEP_CLASS_PRIOR))[classes]
	own = moved - price if price is not None else moved
	return torch.where(both, own + s * rest + (1 - s) * correction, torch.where(stepped, own + correction, term))


def advised_exchanges(decisions, stream=None):
	"""[N] bool: the exchange decisions opened by a move Nullkiller2 advised: the player's last turn decision before them
	was its advice's own MOVE (config.exchange_span_advised). There its exchange label is the delivery its plan asked
	for (Advice.cpp adviseExchange: the hero met gets the army), and the TAKE_BEST it accepts is that delivery in one
	decision. decisions: in each player's order; stream [N] (None: the color): each one's game and player."""
	out, last = np.zeros(len(decisions), dtype=bool), {}
	for i, d in enumerate(decisions):
		key = int(stream[i]) if stream is not None else d.color
		if d.kind == c.DecisionKind.TURN:
			last[key] = d.advice is not None and d.action_type == c.ActionType.MOVE and d.advice[0] == c.ActionType.MOVE and d.index == d.advice[1]
		elif d.kind == c.DecisionKind.EXCHANGE:
			out[i] = last.get(key, False)
	return out


def taught(advice, advised, config):
	"""Which advised decisions the teacher's cross-entropy counts [N] (advice: [N, 3] type, index, cell): Nullkiller2's
	TRADE advice only with config.nk2_trade_advice (False since 2026-11-04); schema 16's newly matched advice only with
	config.nk2_new_advice (new_advice); its GATHER advice (gather_advice) only with config.nk2_gather_weight."""
	advice = np.asarray(advice).reshape(-1, 3)
	if not config.nk2_trade_advice:
		advised = advised & (advice[:, 0] != c.ActionType.TRADE)
	if config.nk2_gather_weight <= 0:
		advised = advised & ~gather_advice(advice)
	return advised if config.nk2_new_advice else advised & ~new_advice(advice)


def gather_advice(advice):
	"""[N] whether each advice (type, index, cell) is a MULTI GATHER: Nullkiller2's visit again of the town its hero
	stands in (Advice.cpp visitAgain, ALPHA_MAP_GATHER_ADVICE), the garrison's troops into the hero."""
	advice = np.asarray(advice).reshape(-1, 3)
	return (advice[:, 0] == c.ActionType.MULTI) & (advice[:, 1] % c.N_MULTI == c.MultiKind.GATHER)


def advice_weights(advice, advised, config):
	"""[N] float32: each advised decision's weight in the teacher's cross-entropy: 1 where it counts (taught), 0 where
	not, config.nk2_gather_weight at a GATHER advice (a label our model gives ~0: a small weight of its own, the
	2026-11-05 collapse's rule)."""
	counted = taught(advice, advised, config)
	weights = counted.astype(np.float32)
	weights[counted & gather_advice(advice)] = config.nk2_gather_weight
	return weights


def new_advice(advice):
	"""[N] whether each advice (type, index, cell) is of a kind Match.cpp maps only since schema 16 (2026-11-07):
	ARTIFACT, MULTI's SPLIT_SINGLES, MERGE_ALL and GARRISON_SWAP, ARMY within one army or ONE's all-but-one half."""
	action, index, cell = advice[:, 0], advice[:, 1], advice[:, 2]
	multi = (action == c.ActionType.MULTI) & (index % c.N_MULTI >= c.MultiKind.SPLIT_SINGLES)
	f, _, to, _ = np.unravel_index(np.clip(index, 0, None) % (c.N_HOLDERS * c.ARMY_SLOTS * c.N_HOLDERS * c.N_ARMY_AMOUNTS), (c.N_HOLDERS, c.ARMY_SLOTS, c.N_HOLDERS, c.N_ARMY_AMOUNTS))
	army = (action == c.ActionType.ARMY) & ((f == to) | (cell >= c.ARMY_SLOTS))
	return (action == c.ActionType.ARTIFACT) | multi | army


def night_dropped(model, decisions, advice, has, inputs_of, device, config):
	"""[N] bool (config.nk2_night_drop): the advised turn decisions whose label, a MOVE or a TRAVEL, the night terms
	price more than config.nk2_night_drop_logit below staying with the hero's night there reading
	config.nk2_night_drop_reading or more: MOVE's tile_shift and tile_night at its tile, TRAVEL's logits less its prior
	and features.night_danger at its stop (a record without stops: none). The model's hand-made features, no gradient;
	inputs_of(rows) the rows' inputs."""
	from . import features as ft
	from .model_v2 import windows_of

	out = np.zeros(len(decisions), dtype=bool)
	kinds = np.array([d.kind for d in decisions])
	rows = np.flatnonzero(has & (kinds == c.DecisionKind.TURN) & np.isin(advice[:, 0], (c.ActionType.MOVE, c.ActionType.TRAVEL)))
	features, areas = model.features, c.MAP_LEVELS * c.TRAVEL_GRID * c.TRAVEL_GRID
	for start in range(0, len(rows), 64):
		part = rows[start : start + 64]
		x = {k: torch.as_tensor(v).to(device) for k, v in inputs_of(part).items()}
		with torch.no_grad():
			windows = model.windows(x)[0] if hasattr(model, "windows") else windows_of(x)[0]
			f = features(x, windows)
			shift_travel = (f.travel_logits - f.travel_prior).cpu().numpy()
			tonight = known = None
			if "travel_stop" in x:
				stops, known = ft.travel_stops(x)
				tonight = ft.night_danger(x, f.hero_strength, features.town_strength(x, f.town_power, manned=True), stops).cpu().numpy()
				known = known.cpu().numpy()
			windows = windows.cpu().numpy()
			shift_move, night_move = (f.tile_shift.cpu().numpy(), f.tile_night.cpu().numpy()) if len(windows) else (None, None)
		for j, r in enumerate(part):
			kind, index = int(advice[r, 0]), int(advice[r, 1])
			if kind == c.ActionType.MOVE:
				slot, cell = divmod(index, c.WINDOW * c.WINDOW)
				k = np.flatnonzero(windows == j * c.OWN_HEROES + slot)
				if shift_move is None or not len(k):
					continue
				row, column = divmod(cell, c.WINDOW)
				shift, reading = float(shift_move[k[0], row, column]), float(night_move[k[0], row, column])
			else:
				hero, area = divmod(index, areas)
				if tonight is None or not known[j, hero, area]:
					continue
				shift, reading = float(shift_travel[j, hero, area]), float(tonight[j, hero, area])
			out[r] = shift < -config.nk2_night_drop_logit and reading >= config.nk2_night_drop_reading
	return out


def ppo_update(
	model, optimizer, decisions, targets, returns, config=CampaignConfig(), decode=None, device=torch.device("cpu"), lr_scale=1.0, weights=LabelConfig().weights, advantages=None,
	growth=None, labels=None, end=None, foresight=None, growth_real=None, measure_noise=False, attributed=None, teacher=None, teacher_weight=None,
	share_trust=1.0, head_scale=None, teacher_sets=None, loss_weights=None, streams=None, clips=None, privileged=None,
	growth_trust=1.0, hidden=None, segment_k=None, critic=None, credit_gate=False, daily_real=None, belly_value=None,
):
	"""One update: config.passes over the decisions in minibatches of config.batch_size (each pass leaves out its
	last partial one: fixed shapes for Apple's GPU), stopped by the KL control. targets [N, N_VALUE_OFFSETS]: the
	share heads' grades (labels.ladder_targets; nan: none); growth [N, N_VALUE_OFFSETS] or None: the growth heads',
	the log of our value at the end of each day (labels.growth_labels), learned over our value at the decision (the
	model's Φ of its inputs, detached); labels: the real shares, for the heads' explained variance (default: targets).
	advantages [N]: the policy's (labels.horizon_advantages; nan: no credit, left out of the policy's loss), or None
	for the mix of returns [N] (the label mix minus the decisions' price) minus the heads' mix (weights).
	end or None: the end head's, {"targets" [N]: its grades (labels.end_targets), "real" [N] (labels.end_labels),
	"step", "week" [N]: indices into these decisions (labels.end_steps), "price" [N] (labels.label's), "actions" [N]
	(labels.actions_ahead; only with config.schedule_action_price), "weight": the
	end credit's share of the policy's advantage, "outcome": the week's share in it (labels.end_advantages)}; the end
	credit is computed here, from V_end of the model as the update starts (the KL anchor's pass), and blended with
	advantages (labels.blend_credit) before they are normalized. decode(rows) gives the inputs of those decisions
	(default: decode_inputs). share_trust 0..1: how far the schedule credit's share term takes the V7 change head as its
	baseline (share_baseline; the learner's trust); with config.step_credit, it and growth_trust (G7's, the learner's
	grade_trust) set how far each term is its step (step_credit). streams: (stream [N], position [N]) of each decision, its game and
	player and its place among the player's records, for config.memory_steps (sequence_order; None: each decision
	alone). clips: the groups' gradient clips (clip_gradients; None: the one clip at grad_clip). privileged: each
	decision's rivals for the privileged critic (config.privileged_critic; learner.privileged_rivals: "rivals" [N, R]
	their decisions' rows here, -1 none, "present" [N, R] 1 a rival alive in the game, "share_logit" [N] our true share's
	logit as the day began), or None. hidden [N] (bool) or None: each decision's game hid Nullkiller2's own choice
	(config.nk2_choice_games; play.choice_hidden), for the advantage head's readings apart. Returns (metrics, the KL
	control's new lr_scale)."""
	n, started = len(decisions), time.time()
	if config.lr_scale_max and lr_scale > config.lr_scale_max:  # (2026-11-25: the KL control's scale at its cap from the update's start: a resumed run carries the checkpoint's scale, which the cap only bounded on a raise, so a lower campaign.lr_scale_max took effect only after an update at the old rate)
		print(f"campaign: the KL control's lr_scale {lr_scale:.3g} over campaign.lr_scale_max {config.lr_scale_max:.3g}: capped at {config.lr_scale_max:.3g} from this update", flush=True)
		lr_scale = float(config.lr_scale_max)
	given_decode = decode  # (night_dropped's inputs: a caller's own, else the records')
	night_drop_share = float("nan")  # (config.nk2_night_drop: the share of the advised labels it left out)
	clock = {"prepass": 0.0, "wait": 0.0, "steps": 0.0, "forward": 0.0, "losses": 0.0, "backward": 0.0, "optimizer": 0.0, "nkp": 0.0, "cpu": time.thread_time()}
	# (e5 2026-11-24 17:03: the update's untimed parts named) t_* each part's seconds; ALPHA_UPDATE_TIMERS_SYNC=1: the GPU
	# synchronized at each boundary so a part's GPU work is its own (a measurement: costs the overlap), else launch time
	timers = dict.fromkeys(UPDATE_TIMERS, 0.0)
	t_start = time.perf_counter()
	global _TIMER_SYNC_UPDATES
	want = int(os.environ.get("ALPHA_UPDATE_TIMERS_SYNC", "0") or 0)  # (e5 17:10: N = this process's first N updates synced, then off by itself)
	sync_timers = want > _TIMER_SYNC_UPDATES and torch.cuda.is_available()
	_TIMER_SYNC_UPDATES += int(sync_timers)

	mac_peaks = {}  # (e5 2026-11-30, a reading on the Mac: each part's highest footprint and GPU memory, sampled)
	release_mps(device)  # (what the critic's day-start pass left cached, as the card's before the policy's update)
	release_pre, release_step = mps_release_every() if device.type == "mps" else (0, 0)
	pre_chunks = 0
	note_memory(mac_peaks, None)

	def tick(name, since):
		if sync_timers:
			torch.cuda.synchronize()
		now = time.perf_counter()
		timers[name] += now - since
		note_memory(mac_peaks, name)
		return now  # where the update's time goes (logged: the PC's step ran at half the GPU's pace, 2026-10-30)
	# The foresight's labels (foresight.game_labels, v2), each decision's row: its loss joins the minibatch's, a share
	# per micro-batch as the others'; the shared layers' gradient from it against the PPO losses', on the first one
	from .foresight import COUNT_NAMES, PART_NAMES, WATCHED, ForesightConfig, gradient_check, row_counts

	foresight_t = {name: torch.from_numpy(value).to(device) for name, value in foresight.items()} if foresight is not None else None
	# config.foresight_minibatch_counts: each row's count of each foresight mask (the tiles' filled in by the first pass)
	fs_rows = None
	if foresight_t is not None and getattr(config, "foresight_minibatch_counts", False):
		fs_rows = row_counts(foresight_t)
		fs_rows.update({name: torch.zeros(n, device=device) for name in ("tiles_plain", "tiles_met", "tiles_known")})
	if foresight_t is not None and hasattr(model, "plan_outputs"):  # (v2: its fs_plan for the plan's loss, in every graph recorded below)
		model.plan_outputs = True
	if hasattr(model, "adv_outputs"):  # (v2: the advantage head's outputs while it learns, config.adv_weight, in every graph recorded below)
		model.adv_outputs = config.adv_weight > 0
	if hasattr(model, "aux_outputs"):  # (the auxiliary head's outputs while its labels are in, in every graph recorded below)
		model.aux_outputs = foresight_t is not None and "aux" in foresight_t and getattr(model, "aux_optimizer", None) is not None
	if hasattr(model, "nkp_outputs"):  # (nk_predict runs as its own step below, never inside the model's forward: the main graphs as before)
		model.nkp_outputs = False
	foresight_config = ForesightConfig(weight=getattr(config, "foresight_weight", ForesightConfig.weight), outcome_factor=getattr(config, "foresight_outcome_factor", 1.0), answer_factor=getattr(config, "foresight_answer_factor", 1.0), answer_score_factor=getattr(config, "foresight_answer_score_factor", 1.0))
	foresight_sums, foresight_sum, checked = Counter(), None, {}  # (foresight_sum: its parts, PART_NAMES' order, on the device)
	term_every = int(getattr(config, "term_grads_every", 0) or 0) if getattr(model, "heads_only_frozen", None) else 0  # (e5 for the user, 2026-11-23: which loss term the policy's drift follows; heads-only: the trained set alone, ~1M numbers)
	term_names = [name for name, p in model.named_parameters() if p.requires_grad] if term_every else []
	term_params = [p for _, p in model.named_parameters() if p.requires_grad] if term_every else []
	term_sums, term_n, term_seconds = {}, 0, 0.0
	# On CUDA the bytes as sent go to the device and are cut and converted there (half the copy, none of the CPU's dtype copies)
	convert = inputs_on_device if decode is None and converts_on_device(device) else None
	decode = decode or ((lambda rows: wire_for([decisions[r] for r in rows], device)) if convert else (lambda rows: decode_inputs([decisions[r] for r in rows])))
	choice = {name: torch.from_numpy(value).to(device) for name, value in choices(decisions).items()}
	# Nullkiller2's advice (config.nk2_advice), where a decision has it: its type, entry and tile; advised 1 there
	advice_t = None
	# (teacher_sets: advice.teacher_sets' (types, indices, valid) of the decisions, every other entry that follows it)
	has = np.array([d.advice is not None for d in decisions], dtype=bool)
	if has.any() or (teacher_sets is not None and teacher_sets[2].any()):
		advice = np.array([d.advice if d.advice is not None else (0, 0, -1) for d in decisions], dtype=np.int64).reshape(-1, 3)
		# Only where its request was matched (has): a decision where Nullkiller2 asked for what we cannot do (an artifact
		# swap, a hero dismissed) has no label to weigh its plan's steps against (TEACHER_SPAN), 2026-11-05
		advised = advice_weights(advice, has, config)
		if getattr(config, "nk2_night_drop", False):  # (Nullkiller2's labels into the night left out: night_dropped)
			counted = int((advised > 0).sum())
			dropped = night_dropped(model, decisions, advice, has, given_decode or (lambda rows: decode_inputs([decisions[r] for r in rows])), device, config) & (advised > 0)
			advised[dropped] = 0.0
			night_drop_share = float(dropped.sum()) / max(counted, 1)
		advice_t = {
			"advice_action": torch.from_numpy(advice[:, 0]).to(device), "advice_index": torch.from_numpy(advice[:, 1]).to(device), "advice_cell": torch.from_numpy(advice[:, 2]).to(device),
			"advised": torch.from_numpy(advised).to(device),
		}
		if config.exchange_span_advised and not config.exchange_span_multi:  # (MULTI in the span at the exchanges its advice opened)
			advice_t["exchange_multi"] = torch.from_numpy(advised_exchanges(decisions, streams[0] if streams is not None else None)).to(device)
		if teacher_sets is not None:
			types, indices, valid = teacher_sets
			advice_t.update(advice_has=torch.from_numpy(has).to(device), accept_types=torch.from_numpy(types).to(device), accept_index=torch.from_numpy(indices).to(device), accept_valid=torch.from_numpy(valid).to(device))
	if advantages is None:
		baseline = choice["old_value"] @ torch.tensor(weights, dtype=torch.float32, device=device)
		advantage = torch.from_numpy(np.asarray(returns, dtype=np.float32)).to(device) - baseline
	else:
		advantage = torch.from_numpy(np.asarray(advantages, dtype=np.float32)).to(device)
	targets_t = torch.from_numpy(np.asarray(targets, dtype=np.float32)).to(device)
	share_valid = torch.isfinite(targets_t).float()
	targets_t = targets_t.nan_to_num(0.0)
	if growth is not None:
		growth_t = torch.from_numpy(np.asarray(growth, dtype=np.float32)).to(device)
		growth_valid = torch.isfinite(growth_t).float()
		growth_t = growth_t.nan_to_num(0.0)
	if end is not None:
		end_t = torch.from_numpy(np.asarray(end["targets"], dtype=np.float32)).to(device)
		end_valid = torch.isfinite(end_t).float()
		end_t = end_t.nan_to_num(0.0)
	for group in optimizer.param_groups:
		group["lr"] = group_lr(group, config, lr_scale)  # (the value heads' at value_lr_factor, apart from lr_scale)
	size = config.batch_size
	# config.memory_steps: the passes' micro-batches as sequences of a player's decisions, the memory carried through
	# them (model_v2.forward_steps) and its gradient back into the writes; the first pass's (the anchor's, the old
	# values') each decision on its recorded memory, as played
	unroll = max(1, int(getattr(config, "memory_steps", 1))) if streams is not None else 1
	if unroll > 1 and (size % config.micro_batches or (size // config.micro_batches) % unroll):
		print(f"campaign: FAILURE: memory_steps {unroll} does not divide a micro-batch ({size} / {config.micro_batches} rows): each decision alone", flush=True)
		unroll = 1
	forward = (lambda inputs: model.forward_steps(inputs, unroll)) if unroll > 1 else model
	# The window balance (config.window_balance): each row's windows from the prepass (records.heroes_in: windows_of's),
	# each pass's minibatches re-dealt among their micro-batches by them (balance_order)
	window_balance = bool(getattr(config, "window_balance", False))
	if window_balance and foresight is not None and not getattr(config, "foresight_minibatch_counts", False):
		raise ValueError("config.window_balance needs config.foresight_minibatch_counts: without it the foresight's means are each micro-batch's and a re-deal moves the gradient")
	row_windows = np.zeros(n, dtype=np.int64) if window_balance else None
	balance_dealt = balance_after = 0
	# The KL control's anchor: each decision's choice under the model as the update starts; and V_end there (the end
	# credit's)
	graphs = None
	if config.cuda_graphs and Graphs.usable(model, device):  # (recorded once a process: kept with the model)
		graphs = model.__dict__.setdefault("_graphs", Graphs(model))
	# A micro-batch's forward, loss and backward recorded as one graph (graphs.StepGraph), checked against the eager step
	# the first time: the update launched ~1,000 small kernels a micro-batch outside the model's graph (its loss and the
	# loss's backward: ~45 of a 76 s update, 2026-10-31)
	teacher_graphs = None  # (teacher: a frozen model whose KL the loss adds at teacher_weight, else config.teacher_kl; its forward graphed apart)
	if teacher is not None and graphs is not None:
		teacher_graphs = teacher.__dict__.setdefault("_graphs", Graphs(teacher))
	teacher_weight_t = torch.full((), float(config.teacher_kl if teacher_weight is None else teacher_weight), device=device)
	# The KL control's target: target_kl bounds how far PPO's part of the loss, noise where the credit is, moves the policy
	# an update; a teacher's pull (its advice, its KL) is supervised, not noise. At teacher_weight against PPO's 1 the
	# update may move (1 + teacher_weight) x as far: at the teacher's 95% of the loss, PPO's target alone stopped every
	# joint7 update after 2-6 of its ~56 steps and cut the rate 1.5x each time (1e-5 to 3e-6 in 3 updates, 2026-11-01)
	# (loss_weights, the learner's loss shares: the value's and the foresight's weights, and kl_teacher, the teacher's share
	# against the policy's: the KL its pull makes, as teacher_weight was against PPO's 1 before them)
	kl_teacher = float(loss_weights["kl_teacher"]) if loss_weights is not None else float(teacher_weight_t)
	# (config.kl_teacher_inflation False since 2026-11-06, docs/optimizer_plan.md step 2: the target is target_kl, the
	# actor on the slow timescale: inflated, the policy's budget was 0.015 x (1 + 0.6 / 0.2) = 0.06 an update)
	kl_target = config.target_kl * (1.0 + kl_teacher) if config.kl_teacher_inflation and (advice_t is not None or teacher is not None) else config.target_kl
	weights_t = {f"lw:{name}": torch.full((), float(loss_weights[name]), device=device) for name in ("value", "foresight", "link") if name in loss_weights} if loss_weights is not None else {}
	steps_graph = None
	privileged_module = getattr(model, "privileged", None)  # (its loss only where a batch has rivals: config.privileged_critic)
	if graphs is not None and config.step_graphs:
		steps_graph = model.__dict__.setdefault("_step_graph" if unroll == 1 else f"_step_graph_{unroll}", StepGraph(model, lambda out, batch: micro_loss(out, batch, config, foresight_config, privileged=privileged_module)[:3], forward))
	# nk_predict (config.nk_predict_weight): its own step on every nk_predict_every'th micro-batch, the blind pass on the
	# micro-batch's first rows (model_v2.nk_blind), its loss reaching the head alone; recorded as a graph of its own where
	# the main step is (StepGraph), else eager. Its loss in STEP_PARTS' nkp_loss
	nkp_on = getattr(config, "nk_predict_weight", 0.0) > 0 and hasattr(model, "nk_blind")
	nkp_every = max(1, int(getattr(config, "nk_predict_every", 4)))
	nkp_graph = nkp_fn = None
	nkp_rows = nkp_steps = micro_count = 0
	if nkp_on:
		from .model_v2 import NKP_ROWS
		from .nk_predict import loss as nk_loss

		nkp_slot = torch.zeros(len(STEP_PARTS), device=device)
		nkp_slot[STEP_PARTS.index("nkp_loss")] = 1.0

		def nkp_fn(out, batch):
			part, _ = nk_loss({k: v for k, v in out.items() if k.startswith("nkp_")}, {k[4:]: v for k, v in out.items() if k.startswith("nkt:")})
			return config.nk_predict_weight * batch["scale"] * part, (batch["scale"] * part).detach().float() * nkp_slot  # (logged at its share of the update, as the other parts are: unweighted, the sum over the head's steps read ~40)

		if graphs is not None and config.step_graphs:
			# (kept with the model as the main graph is: a local one was recorded and checked again every update, e5's find,
			# 2026-11-12. The kept graph keeps its first update's nkp_fn: config.nk_predict_weight is the run line's constant)
			nkp_graph = model.__dict__.setdefault("_nkp_graph", StepGraph(model, nkp_fn, model.nk_blind))
	# The wire's conversion recorded in the graphs (config.convert_in_graphs): they take the decoded batches as sent
	# ({"wire": [N, IN_BYTES]}) and prepare them inside; everything else here converts them itself (model_inputs)
	prepare = (lambda raw: convert(raw["wire"])) if convert is not None and graphs is not None and config.convert_in_graphs else None
	model_inputs = prepare or (lambda raw: raw)
	fed = None if prepare is not None else convert  # (_prefetched's conversion: on the main thread, outside the graphs)
	model.eval()
	anchor, end_now, prior = torch.empty(n, device=device), torch.empty(n, device=device), torch.empty(n, device=device)
	growth_now, log_phi = torch.zeros(n, device=device), torch.zeros(n, device=device)  # (G7's logit, our log value: the attributed credit's)
	segments = getattr(config, "credit_segments", False) and config.credit == "schedule" and growth is not None
	horizons_by_policy = getattr(config, "credit_horizons", False) and config.credit == "schedule" and growth is not None and critic is None  # (the four points at the policy's own V_k, G_k)
	# The separate critic (config.critic_net; critic.py): its trunk on every row in the prepass (no gradient), its head
	# over them after it (the credit's per-row baselines V7, G7, V_end), its link state on its training rows (the policy's
	# link loss), then its own steps on those rows and the pool's (train_critic)
	crit = critic
	if crit is not None:
		cm = crit["module"]
		cm.eval()
		model.link_outputs = True
		c_hidden_all, c_link_all, c_phi_all = torch.zeros(n, cm.dim, device=device), torch.zeros(n, 3 * cm.dim, device=device), torch.zeros(n, device=device)
		c_players_all = torch.zeros(n, device=device)  # (each row's g_players: the free head's share prior)
		c_pending = []  # (the prepass's chunks waiting for the critic's trunk: critic_states)
		c_oom = {"retries": 0}  # (critic_states' and train_critic's halvings on running out of the GPU's memory)
	if segments or horizons_by_policy:  # (config.credit_segments, credit_horizons without the critic: every offset's heads, V2 V5 V7 and G2 G5 G7)
		value_all, growth_all = torch.zeros(n, c.N_VALUE_OFFSETS, device=device), torch.zeros(n, c.N_VALUE_OFFSETS, device=device)
	side = torch.full((n,), 36.0, device=device)  # (each decision's map side: the schedule credit's share weight)
	value_now = torch.zeros(n, device=device)  # (V7's logit: the schedule credit's share forecast)
	# The same pass measures the value loss on these decisions before the update learns from them (the user, 2026-10-29:
	# it should go down over time): every value head weighted as the loss below weighs it, above its targets' entropy
	fresh = {"share": torch.zeros(n, c.N_VALUE_OFFSETS, device=device), "growth": torch.zeros(n, c.N_VALUE_OFFSETS, device=device), "end": torch.zeros(n, 1, device=device)}
	# The privileged critic's inputs (config.privileged_critic): every decision's critic state and the value heads'
	# logits from this pass, the rivals' states gathered from them below
	priv_t = None
	if privileged is not None and config.privileged_critic and privileged_module is not None:
		priv_t = {name: torch.from_numpy(np.asarray(privileged[name])).to(device) for name in ("rivals", "present", "share_logit")}
		priv_t["present"] = priv_t["present"].float()
		priv_t["mask"] = priv_t["present"] * (priv_t["rivals"] >= 0).float()  # (pooled: the rivals alive with a state)
		priv_t["rivals"] = priv_t["rivals"].clamp(min=0)
		priv_t["share_logit"] = priv_t["share_logit"].float()
		state_all = torch.zeros(n, model.value_heads.in_features, device=device)
		logits_all = {"share": torch.zeros(n, c.N_VALUE_OFFSETS, device=device), "end": torch.zeros(n, device=device)}
	# The advantage head's prediction for each choice before this update's steps (config.adv_weight): its explained
	# variance of the update's advantage is a held-out reading (adv_ev), on the choices that were Nullkiller2's own and
	# on those that left one it had (adv_ev_followed, adv_ev_deviating)
	nkp_chunks = [] if nkp_on else None  # (nk_predict's fit before the steps, on the first NKP_PREPASS chunks)
	adv_before = adv_followed = adv_labelled = None
	aux_before = torch.zeros(n, foresight_t["aux"].shape[-1], device=device) if getattr(model, "aux_outputs", False) else None  # (the auxiliary head's prediction before the steps: a held-out reading)
	if config.adv_weight > 0 and getattr(model, "adv_outputs", False):
		adv_before, adv_followed, adv_labelled = torch.zeros(n, device=device), torch.zeros(n, dtype=torch.bool, device=device), torch.zeros(n, dtype=torch.bool, device=device)
		adv_kl_all, adv_read_all = torch.zeros(n, device=device), torch.zeros(n, device=device)  # (what the head's term does to our own policy: model_v2's decide)
	gpu_anchor_mb = 0.0
	with torch.no_grad():
		chunk = config.prepass_batch or max(1, size // max(1, config.micro_batches))  # (no gradients, but at a whole minibatch it was the update's peak: 5.2 GB)
		chunks = [np.arange(i, i + chunk).clip(max=n - 1) for i in range(0, n, chunk)]  # the last one padded: fixed shapes
		c_graphs = prepass_graphs(cm, config, device, graphs) if crit is not None else None
		c_graph_reads, c_graph_fallbacks = 0, 0
		prepass_started = time.perf_counter()
		timers["setup"] += prepass_started - t_start  # (from the update's start: the labels, targets and foresight to the card, the chunks)
		t_ = prepass_started
		for rows, raw, heroes in _prefetched(chunks, decode, device, fed, config.decode_threads, measure=heroes_in if window_balance else batch_heroes):
			t_ = tick("pre_decode", t_)
			pre_chunks += 1
			if release_pre and pre_chunks % release_pre == 0:
				torch.mps.empty_cache()
			if window_balance:  # (each row's windows, kept for the passes; the chunk's total as before)
				row_windows[rows] = heroes
				heroes = int(np.asarray(heroes).sum())
			index = torch.arange(int(rows[0]), int(rows[0]) + len(rows), device=device).clamp(max=n - 1)  # (made there: a copy from pageable memory waited for the GPU)
			# (fewer windows once a step's graph with them was checked: graphs.StepGraph.budget_ok, none here)
			budget = windows_for(len(rows), heroes, config) if steps_graph is not None and steps_graph.budget_ok else None
			out = graphs.eval(raw, budget, prepare) if graphs else model(model_inputs(raw))
			logp, _ = chosen_logp(out, {k: choice[k][index] for k in ("kind", "action", "index", "cell")})
			anchor[index] = logp
			t_ = tick("pre_policy", t_)
			if crit is not None and c_graphs is not None:  # (config.critic_prepass_graphs: the chunk through the recorded trunk)
				try:
					got = c_graphs.eval(raw if prepare is not None else model_inputs(raw), None, prepare)
					c_hidden_all[index], c_link_all[index], c_phi_all[index] = got["hidden"].float(), got["link"].float(), got["phi"].float()
					c_graph_reads += 1
					del got
				except Exception as error:  # noqa: BLE001 (eager from here, as before: never the update's end)
					print(f"campaign: the prepass critic graph failed ({type(error).__name__}: {str(error)[:160]}): eager from here", flush=True)
					c_graphs, c_graph_fallbacks = None, c_graph_fallbacks + 1
					if torch.cuda.is_available():
						torch.cuda.empty_cache()
					c_pending.append((index, model_inputs(raw)))
				t_ = tick("pre_critic", t_)
			elif crit is not None:  # (the critic's trunk, eager, no gradient: its state at every row, CRITIC_PREPASS_CHUNKS chunks at once)
				c_pending.append((index, model_inputs(raw)))
				if len(c_pending) >= CRITIC_PREPASS_CHUNKS:
					critic_states(cm, c_pending, c_hidden_all, c_link_all, c_phi_all, c_oom)
				t_ = tick("pre_critic", t_)
			if aux_before is not None and "aux_type" in out:
				from .aux_head import aux_of

				aux_before[index] = aux_of(out, choice["action"][index], choice["index"][index]).float()
			if adv_before is not None:
				predicted, named = advantage_of(out, choice["action"][index], choice["index"][index])
				adv_before[index], adv_followed[index], adv_labelled[index] = predicted.float(), named, out["adv_label"][:, 0] >= 0
				if "adv_kl" in out:
					adv_kl_all[index], adv_read_all[index] = out["adv_kl"].float(), out["adv_read"].float()
			t_ = tick("pre_rest", t_)
			if nkp_chunks is not None and len(nkp_chunks) < NKP_PREPASS:
				from .nk_predict import readings as nk_readings

				blind = model.nk_blind(model_inputs(raw))  # (eager, no gradient: the prepass)
				nkp_chunks.append(nk_readings({k: v for k, v in blind.items() if k.startswith("nkp_")}, {k[4:]: v for k, v in blind.items() if k.startswith("nkt:")}))
				del blind
			if fs_rows is not None and "fs_stack_tile" in out:  # (config.foresight_minibatch_counts: move_tiles' masks need the forward's legal tiles and stacks)
				tiles = row_counts({name: foresight_t[name][index] for name in ("move_mask", "move_offer", "move_battle", "move_at", "move", "answer_mask", "answer_battle", "hero_mask", "hero_alive", "turn_mask")}, out["fs_move_legal"] > 0, out["fs_stack_tile"] > 0)
				for name in ("tiles_plain", "tiles_met", "tiles_known"):
					fs_rows[name][index] = tiles[name]
			t_ = tick("pre_nkp_fs", t_)
			end_now[index] = torch.sigmoid(out["end_logit"].float())
			if "growth_logit" in out:
				growth_now[index] = out["growth_logit"][:, -1].float()
				value_now[index] = out["value_logit"][:, -1].float()
				if segments or horizons_by_policy:
					growth_all[index], value_all[index] = out["growth_logit"].float(), out["value_logit"].float()
				log_phi[index] = out["phi"].float().clamp(min=PHI_FLOOR).log()
			players = input_on_device(raw["wire"], "g_players") if prepare is not None else raw["g_players"]
			if crit is not None:
				c_players_all[index] = players.float()
			side[index] = (input_on_device(raw["wire"], "g_map") if prepare is not None else raw["g_map"])[:, :2].amax(dim=1).float()
			prior[index] = 1.0 / players.float().clamp(min=2) if config.share_target == "share" else 0.5  # the share heads' start: 1 / players (no change: 1/2)
			fresh["share"][index] = excess_loss(out["value_logit"].float(), targets_t[index])
			if growth is not None:
				now = out["phi"].float().clamp(min=PHI_FLOOR).log().unsqueeze(-1)
				fresh["growth"][index] = excess_loss(out["growth_logit"].float(), ((growth_t[index] - now).clamp(-GROWTH_CAP, GROWTH_CAP) + GROWTH_CAP) / (2 * GROWTH_CAP))
			if end is not None:
				fresh["end"][index] = excess_loss(out["end_logit"].float().unsqueeze(-1), end_t[index].unsqueeze(-1))
			if priv_t is not None:
				state_all[index] = out["value_hidden"].float()
				logits_all["share"][index], logits_all["end"][index] = out["value_logit"].float(), out["end_logit"].float()
			gpu_anchor_mb = max(gpu_anchor_mb, gpu_held(device))
			t_ = tick("pre_rest", t_)
		if crit is not None and c_pending:
			critic_states(cm, c_pending, c_hidden_all, c_link_all, c_phi_all, c_oom)
			t_ = tick("pre_critic", t_)
		if device.type == "cuda":
			torch.cuda.synchronize(device)
		if getattr(config, "critic_prepass_graphs", False) and crit is not None and device.type == "cuda":  # (its pool let go before the steps: the step graph's room as before)
			held = torch.cuda.memory_reserved(device) / 2**30
			c_graphs = None
			gc.collect()
			torch.cuda.empty_cache()
			print(f"campaign: the prepass critic graph: {c_graph_reads} chunks replayed, {c_graph_fallbacks} fallbacks to eager; its pool released: reserved {held:.2f} -> {torch.cuda.memory_reserved(device) / 2**30:.2f} GiB", flush=True)
		release_mps(device)  # (the prepass's blocks, before the steps)
		clock["prepass"] = time.perf_counter() - prepass_started
	t_mid = time.perf_counter()  # (e5 17:03: the stretch between the prepass and the steps, timed in three parts)
	masked = lambda x, valid: ((x * valid).sum(dim=0) / valid.sum(dim=0).clamp(min=1)).sum()
	# The share heads' fresh loss over a constant guess's, each head's mean target in this batch (a head that knew nothing
	# but the batch): 1 is no fit at all. value_fresh's jumps that come with the targets' spread (v1265-1266, 2026-11-05:
	# a batch of lopsided games) leave it flat, a worse fit does not (TensorBoard eval/campaign_value_unexplained)
	share_mean = (targets_t * share_valid).sum(dim=0) / share_valid.sum(dim=0).clamp(min=1)
	guess = torch.logit(share_mean.clamp(1e-4, 1 - 1e-4)).expand_as(targets_t)
	baseline = float(masked(excess_loss(guess, targets_t), share_valid))
	value_unexplained = float(masked(fresh["share"], share_valid)) / baseline if baseline > 1e-6 else float("nan")  # (nan: targets all alike)
	value_fresh, heads = masked(fresh["share"], share_valid), float(c.N_VALUE_OFFSETS)
	if growth is not None:
		value_fresh, heads = value_fresh + config.growth_weight * masked(fresh["growth"], growth_valid), heads + config.growth_weight * c.N_VALUE_OFFSETS
	if end is not None:
		value_fresh, heads = value_fresh + masked(fresh["end"], end_valid.unsqueeze(-1)), heads + 1.0
	value_fresh = float(value_fresh) / heads
	# Each head's fresh excess loss (TensorBoard campaign_heads/fresh_<head>; config.head_scale_by "residual" weighs by it)
	per_head = lambda x, valid: torch.where(valid.sum(dim=0) > 0, (x * valid).sum(dim=0) / valid.sum(dim=0).clamp(min=1), torch.full_like(valid[0], float("nan"))).tolist()  # noqa: E731 (nan: no grade in this batch)
	head_fresh = {"share": per_head(fresh["share"], share_valid)}
	if growth is not None:
		head_fresh["growth"] = per_head(fresh["growth"], growth_valid)
	if end is not None:
		head_fresh["end"] = per_head(fresh["end"], end_valid.unsqueeze(-1))
	del fresh
	# The privileged critic's corrections as the update starts (no gradient), its fit (the share heads' unexplained, as
	# value_unexplained's), and with config.privileged_credit the schedule credit's baselines from it (V7, V_end; G7 the
	# public one: the growth heads have no correction)
	privileged_stats = {}
	if priv_t is not None:
		k = c.N_VALUE_OFFSETS
		corr_all = torch.zeros(n, k + 1, device=device)
		with torch.no_grad():
			for first in range(0, n, 4096):
				part = slice(first, first + 4096)
				corr_all[part] = privileged_module(state_all[part], state_all[priv_t["rivals"][part]], priv_t["mask"][part], priv_t["share_logit"][part]).float()
		fresh_priv = excess_loss(logits_all["share"] + corr_all[:, :k], targets_t)
		privileged_stats = {
			"value_unexplained_privileged": float(masked(fresh_priv, share_valid)) / baseline if baseline > 1e-6 else float("nan"),
			"privileged_correction_rms": float(corr_all.pow(2).mean().sqrt()),
			"privileged_rivals": float(priv_t["mask"].sum(dim=1).mean()),  # (the rivals pooled: alive with a state, of privileged_present's alive)
			"privileged_present": float(priv_t["present"].sum(dim=1).mean()),
			"privileged_head_fresh": {"share": per_head(fresh_priv, share_valid)},
		}
		if end is not None:
			privileged_stats["privileged_head_fresh"]["end"] = per_head(excess_loss((logits_all["end"] + corr_all[:, k]).unsqueeze(-1), end_t.unsqueeze(-1)), end_valid.unsqueeze(-1))
		if config.privileged_credit:  # (the credit's baselines from the privileged critic: still functions of the state alone)
			value_now = value_now + corr_all[:, k - 1]
			end_now = torch.sigmoid(logits_all["end"] + corr_all[:, k])
		del logits_all, corr_all
	critic_stats = {}
	if crit is not None:  # (the critic's per-row baselines: V7, G7, V_end at every row, as the update starts)
		c_rivals = torch.from_numpy(np.asarray(crit["rivals"])).to(device)
		c_mask = torch.from_numpy(np.asarray(crit["present"], dtype=np.float32)).to(device) * (c_rivals >= 0).float()
		c_rivals = c_rivals.clamp(min=0)
		c_share = torch.from_numpy(np.asarray(crit["share_logit"], dtype=np.float32)).to(device)
		c_out = critic_outputs(cm, c_hidden_all, c_phi_all, c_rivals, c_mask, c_share)
		value_now, growth_now, end_now = c_out["value_logit"][:, -1].float(), c_out["growth_logit"][:, -1].float(), torch.sigmoid(c_out["end_logit"].float())
		own_rows = torch.from_numpy(np.asarray(crit["rows"], dtype=np.int64)).to(device)
		critic_stats["critic_unexplained_own"] = critic_unexplained(c_out, own_rows, targets_t, share_valid)
		if hasattr(cm, "free"):  # (the free head's change heads need no prior: share_target "change"'s)
			with torch.no_grad():
				critic_stats["critic_unexplained_visible_own"] = critic_unexplained(cm.free(c_hidden_all), own_rows, targets_t, share_valid)
		# The value readings from the critic, not the policy's dead heads (the audit of 2026-11-18): value_fresh and
		# value_unexplained over every row of the update (the update line, the value-loss guard's input)
		with torch.no_grad():
			c_fresh = {"share": excess_loss(c_out["value_logit"].float(), targets_t)}
			value_unexplained = float(masked(c_fresh["share"], share_valid)) / baseline if baseline > 1e-6 else float("nan")
			value_fresh, heads = masked(c_fresh["share"], share_valid), float(c.N_VALUE_OFFSETS)
			if growth is not None:
				now = c_phi_all.float().clamp(min=PHI_FLOOR).log().unsqueeze(-1)
				scaled = ((growth_t - now).clamp(-GROWTH_CAP, GROWTH_CAP) + GROWTH_CAP) / (2 * GROWTH_CAP)
				value_fresh, heads = value_fresh + config.growth_weight * masked(excess_loss(c_out["growth_logit"].float(), scaled), growth_valid), heads + config.growth_weight * c.N_VALUE_OFFSETS
			if end is not None:
				value_fresh, heads = value_fresh + masked(excess_loss(c_out["end_logit"].float().unsqueeze(-1), end_t.unsqueeze(-1)), end_valid.unsqueeze(-1)), heads + 1.0
			value_fresh = float(value_fresh) / heads
			critic_value = c_out["value"].float().cpu().numpy()
		link_valid = torch.zeros(n, device=device)
		link_valid[own_rows] = 1.0
	# config.head_scale: the heads' target variances this update (the growth heads' on their 0..1 scale, over the value
	# now), into the running ones (head_scale["var"]), and the heads' weights from them (head_weights)
	head_w, head_var, head_residual, head_var_slow = None, None, None, None
	if head_scale is not None:
		measured = {"share": masked_variance(targets_t, share_valid).tolist()}
		if growth is not None:
			scaled_growth = ((growth_t - log_phi.unsqueeze(-1)).clamp(-GROWTH_CAP, GROWTH_CAP) + GROWTH_CAP) / (2 * GROWTH_CAP)
			measured["growth"] = masked_variance(scaled_growth, growth_valid).tolist()
		if end is not None:
			measured["end"] = masked_variance(end_t.unsqueeze(-1), end_valid.unsqueeze(-1)).tolist()
		old = head_scale.get("var") or {}
		head_var = running(old, measured, HEAD_SCALE_MEMORY)
		weights = head_weights(head_var, float(head_scale.get("ramp", 1.0)), config.growth_weight)
		if config.head_scale_by == "residual":  # (ramped in from the variance's weights over HEAD_SCALE_RAMP updates)
			head_residual = running(head_scale.get("residual"), {name: values for name, values in head_fresh.items() if name in measured}, HEAD_RESIDUAL_MEMORY)
			head_var_slow = running(head_scale.get("var_slow") or old, measured, HEAD_SCALE_SLOW_MEMORY)
			by_residual = head_weights(head_var_slow, float(head_scale.get("ramp", 1.0)), config.growth_weight, residuals=head_residual)
			share = float(head_scale.get("residual_ramp", 1.0))
			weights = {name: [(1 - share) * a + share * b for a, b in zip(values, by_residual[name])] for name, values in weights.items()}
		if head_scale.get("frozen"):  # (config.head_scale_freeze: the weights as they were at that version, whatever the batch)
			weights = {name: list(values) for name, values in head_scale["frozen"].items()}
		head_w = {f"w:{name}": torch.tensor(values, dtype=torch.float32, device=device) for name, values in weights.items() if name in measured}
	gpu_mb = 0.0
	t_mid = tick("mid_critic", t_mid)  # (the fresh losses, the critic's outputs and readings, the head weights)
	end_step_error, end_credit_none = None, float("nan")
	attributed_stats = {}
	if attributed is not None and growth_real is not None:  # (config.credit "attributed": the parts of our log share's change we make)
		real7 = torch.from_numpy(np.asarray(growth_real, dtype=np.float32)[:, -1]).to(device)
		own = (1 - torch.from_numpy(attributed["share_now"]).to(device)) * ((real7 - log_phi).clamp(-GROWTH_CAP, GROWTH_CAP) - (torch.sigmoid(growth_now) * 2 * GROWTH_CAP - GROWTH_CAP))
		taken = torch.from_numpy(attributed["taken"]).to(device)
		advantage = own + taken  # (nan where our value 7 days on is unknown: no credit)
		known = torch.isfinite(advantage)
		if int(known.sum()) > 1:
			attributed_stats = {"attributed_taken_share": float((taken[known] > 0).float().mean()), "attributed_taken_mean": float(taken[known].mean()), "attributed_own_std": float(own[known].std()), "attributed_taken_std": float(taken[known].std())}
	schedule_stats, schedule_stats_segments, segment_rows = {}, {}, None
	# config.credit_horizons (e5 for the user, 2026-11-19: "ensuring equal effects is the minimum"): the credit of the four
	# points 2, 5, 7 days and the end, each standardized, at config.credit_horizon_weights (four_point)
	horizons = getattr(config, "credit_horizons", False) and config.credit == "schedule" and growth_real is not None
	horizon_parts = horizon_components = horizon_final = horizon_known = None
	# The belly credit (config.credit_belly: the learner's live lambda; e5 for the user, 2026-11-19 20:33): Poisson weights
	# over the critic's daily heads in place of the four points; needs the daily labels of our rows and a daily critic
	belly = float(belly_value) if getattr(config, "credit_belly", False) and belly_value is not None else 0.0  # (the learner's B: the critic's own)
	belly_parts = belly_components = None
	if belly > 0 and daily_real is not None and config.credit == "schedule" and crit is not None and "value_daily_logit" in c_out:
		horizons = False
	horizon_stats = {}
	belly_parts_fit = None
	if belly > 0 and daily_real is not None and crit is not None and "value_daily_logit" in c_out:  # (the learner's belly trust: the daily heads' fit on our rows, each update)
		from .belly import belly_weights

		belly_parts_fit, belly_rows = belly_value_parts(c_out["value_daily_logit"], daily_real[0])
		horizon_stats["value_parts_daily"], horizon_stats["value_rows_daily"] = belly_parts_fit, belly_rows
	if share_trust is None:  # (the learner has measured none: config.credit_belly's first policy update reads its own rows; else the real outcome alone, as before)
		share_trust = 0.0
		if belly_parts_fit is not None:
			share_trust, first_ev = belly_first_trust(belly_parts_fit, belly_rows, belly_weights(belly, len(belly_parts_fit) - 1, float(getattr(config, "credit_end_share", 0.10)))[0], float(getattr(config, "trust_full_ev", 0.4)), float(getattr(config, "trust_floor", 0.4)))
			horizon_stats["credit_belly_first_trust"], horizon_stats["credit_belly_first_ev"] = share_trust, first_ev if first_ev is not None else float("nan")
			print(f"campaign belly credit: the first trust {share_trust:.3f} from this update's own rows (the belly's explained variance {first_ev if first_ev is not None else float('nan'):.4f}"
				+ (f" over trust_full_ev {float(getattr(config, 'trust_full_ev', 0.4)):.2f}, floored at {float(getattr(config, 'trust_floor', 0.4)):.2f})" if first_ev is not None else f"; too few rows a weighted day, under {BELLY_TRUST_MIN_ROWS}: the floor)"), flush=True)
	if config.credit == "schedule" and growth_real is not None:  # (config.credit: the share's weight grows by the day)
		real7 = torch.from_numpy(np.asarray(growth_real, dtype=np.float32)[:, -1]).to(device)
		grow = (real7 - log_phi).clamp(-GROWTH_CAP, GROWTH_CAP) - (torch.sigmoid(growth_now) * 2 * GROWTH_CAP - GROWTH_CAP)
		real_change = torch.from_numpy(np.asarray(targets, dtype=np.float32)[:, -1]).to(device) * 2 * SHARE_CHANGE_CAP - SHARE_CHANGE_CAP
		predicted_change = torch.sigmoid(value_now) * 2 * SHARE_CHANGE_CAP - SHARE_CHANGE_CAP
		change = real_change - share_baseline(real_change, predicted_change, share_trust)
		day = torch.tensor([d.day for d in decisions], dtype=torch.float32, device=device)
		step_stats = {}
		# SET ASIDE (the user, 2026-11-09): no credit on a decision's own step for now, the schedule credit is the 7-day
		# outcome alone (as it runs); config.step_credit changes nothing while these lines stay commented out. The step
		# credit (step_credit below, with its price a decision, its classes, its readings) is kept to measure later: to
		# try it, uncomment this block and set config.step_credit.
		# if config.step_credit and end is not None:  # (each term partly its forecast's step to the next turn decision that day)
		# 	step = torch.from_numpy(np.asarray(end["step"], dtype=np.int64)).to(device)
		# 	classes = step_classes(choice["kind"], choice["action"]) if config.step_class_correction else None
		# 	price = config.step_price * ((choice["action"] >= 0) & (choice["action"] != c.ActionType.END)).to(grow.dtype)
		# 	growth_forecast = log_phi + torch.sigmoid(growth_now) * 2 * GROWTH_CAP - GROWTH_CAP
		# 	# The share's forecast as its baseline scales it (share_baseline: the batch's mean is the same at both ends of a
		# 	# step), trusted for its step as far as that baseline explains the real change (forecast_trust: a fit;
		# 	# share_trust is the baseline's coefficient, and a slope of 1 would say nothing of its steps)
		# 	share_forecast = share_trust * predicted_change
		# 	share_step_trust = forecast_trust(real_change, real_change - change, config.trust_full_ev)
		# 	moved = forecast_steps(growth_forecast, step, day)
		# 	step_stats = {"schedule_step_trust": share_step_trust, **step_report(moved, choice["kind"], choice["action"])}
		# 	if int(torch.isfinite(moved).sum()) > 1:
		# 		step_stats["schedule_step_growth_std"] = float(moved[torch.isfinite(moved)].std())
		# 	grow = step_credit(grow, growth_forecast, step, day, growth_trust, classes, price, config.outcome_share_min)
		# 	change = step_credit(change, share_forecast, step, day, share_step_trust, classes, price, config.outcome_share_min)
		w = share_weight(day, side, config)
		advantage = w * change + (1 - w) * grow  # (nan where a label is unknown: no credit)
		if belly > 0 and daily_real is not None and crit is not None and "value_daily_logit" in c_out:  # (each day's terms at the critic's own daily V_k and G_k)
			days = c_out["value_daily_logit"].shape[1]
			d_share, d_grow, d_stats = horizon_terms(daily_real[0], daily_real[1], c_out["value_daily_logit"].float(), c_out["growth_daily_logit"].float(), log_phi, share_trust,
				calibrated=getattr(config, "credit_calibrated", False), horizons=tuple(range(days)), readings=True)
			belly_parts = w.unsqueeze(1) * d_share + (1 - w.unsqueeze(1)) * d_grow  # [n, days]
			if streams is not None:  # (the play's per-update instrument, readings only: e5 for the user, 2026-11-22 12:23)
				try:
					horizon_stats.update(gap_readings(d_share, d_grow, daily_real, c_out["value_daily_logit"], c_out["growth_daily_logit"], log_phi, np.asarray(streams[0]), belly, float(getattr(config, "credit_end_share", 0.10))))
				except Exception as error:  # (a reading: never the update's end)
					print(f"campaign: FAILURE: the growth gap readings ({type(error).__name__}: {str(error)[:200]})", flush=True)
			from .belly import belly_weights

			# (the gate's table per day over the weighted days, kept apart from the credit line; checked at the first update)
			b_weights = belly_weights(belly, days - 1, float(getattr(config, "credit_end_share", 0.10)))[0]
			horizon_stats["credit_belly_gate"] = belly_gate(d_stats, b_weights, getattr(config, "credit_calibrated", False),
				float(getattr(config, "credit_gate_ratio", 1.2)), share_trust=float(share_trust), trust_floor=float(getattr(config, "trust_floor", 0.4)), check=credit_gate, judge=False)
			if credit_gate:  # (the gate judged on its spread over games: e5's word, 2026-11-21)
				real_s = torch.from_numpy(np.asarray(daily_real[0], dtype=np.float32)).to(device) * 2 * SHARE_CHANGE_CAP - SHARE_CHANGE_CAP
				fc_s = torch.sigmoid(c_out["value_daily_logit"].float()) * 2 * SHARE_CHANGE_CAP - SHARE_CHANGE_CAP
				real_g = (torch.from_numpy(np.asarray(daily_real[1], dtype=np.float32)).to(device) - log_phi.unsqueeze(1)).clamp(-GROWTH_CAP, GROWTH_CAP)
				fc_g = torch.sigmoid(c_out["growth_daily_logit"].float()) * 2 * GROWTH_CAP - GROWTH_CAP
				row_games = (np.asarray(streams[0]) // len(COLORS)) if streams is not None else np.arange(len(decisions))
				cells, total = belly_gate_bootstrap(*(t.detach().cpu().numpy() for t in (real_s, fc_s, real_g, fc_g, w)), b_weights, row_games, share_trust, float(getattr(config, "trust_floor", 0.4)),
					getattr(config, "credit_calibrated", False), float(getattr(config, "credit_gate_ratio", 1.2)), min_games=int(getattr(config, "credit_gate_min_games", BELLY_GATE_MIN_GAMES)), check=True)
				horizon_stats["credit_belly_gate_boot"], horizon_stats["credit_belly_gate_total"] = cells, total
		if horizons:  # (each horizon's terms at the critic's own V_k and G_k; the 7-day point as the line above when uncalibrated)
			h_value, h_growth = (c_out["value_logit"].float(), c_out["growth_logit"].float()) if crit is not None else (value_all, growth_all)
			h_share, h_grow, horizon_stats = horizon_terms(targets, growth_real, h_value, h_growth, log_phi, share_trust, calibrated=getattr(config, "credit_calibrated", False))
			horizon_parts = w.unsqueeze(1) * h_share + (1 - w.unsqueeze(1)) * h_grow  # [n, 3]
			if credit_gate:  # (e5, 2026-11-19: the policy's first update, before any step: each term's fit and what its baseline does)
				credit_gate_check(horizon_stats, getattr(config, "credit_calibrated", False), float(getattr(config, "credit_gate_ratio", 1.2)), share_trust=float(share_trust), trust_floor=float(getattr(config, "trust_floor", 0.4)))
		if segments:  # (config.credit_segments: the 7-day credit by segments, the long ones at the learner's measured k)
			full = advantage
			pieces = segment_surprises(targets, growth_real, value_all, growth_all, log_phi, share_trust, w, device)  # [n, 3]
			k5, k7 = segment_k if segment_k is not None else (0.0, 0.0)
			advantage = torch.where(torch.isfinite(full), pieces[:, 0], full) + sum(torch.where(torch.isfinite(pieces[:, j]), weight * pieces[:, j], torch.zeros_like(pieces[:, j])) for j, weight in ((1, k5), (2, k7)) if weight > 0)
			segment_rows = pieces
			both = torch.isfinite(full) & torch.isfinite(advantage)
			if int(both.sum()) > 1:
				schedule_stats_segments = {"segment_credit_std": float(advantage[both].std()), "segment_full_std": float(full[both].std())}
		known = torch.isfinite(advantage)
		if int(known.sum()) > 1:
			schedule_stats = {**(schedule_stats_segments if segments else {}), "schedule_share_weight": float(w[known].mean()), "schedule_share_std": float(change[known].std()), "schedule_growth_std": float(grow[known].std()), "schedule_share_trust": float(share_trust), "schedule_growth_trust": float(growth_trust), **step_stats}
		# The actions' price (config.schedule_action_price; the user, 2026-11-09): the 7-day outcome less a tiny amount for
		# each action the player makes from this decision on through that week (labels.actions_ahead, the learner's
		# end["actions"]), so that of two ways to the same outcome the one with fewer actions is the better
		if config.schedule_action_price > 0 and end is not None and "actions" in end:
			charged = config.schedule_action_price * torch.from_numpy(np.asarray(end["actions"], dtype=np.float32)).to(device)
			if int(known.sum()) > 1:
				schedule_stats.update(schedule_action_price_mean=float(charged[known].mean()), schedule_action_price_std=float(charged[known].std()), schedule_action_price_share=float(charged[known].mean() / advantage[known].std().clamp(min=1e-12)))  # (the mean charge over the 7-day credit's spread)
			advantage = advantage - charged
			if horizon_parts is not None:  # (the price stays on the 7-day point alone)
				horizon_parts = torch.cat([horizon_parts[:, :2], (horizon_parts[:, 2] - charged).unsqueeze(1)], dim=1)
			if belly_parts is not None:  # (on every day's term: once in A whatever the weights)
				belly_parts = belly_parts - charged.unsqueeze(1)
	type_parts = None  # (config.type_evidence: the 7-day credit as it enters the blend, the end credit, each standardized, the learner's reading)
	if getattr(config, "type_evidence", False):
		try:
			type_parts = [standardized(advantage.detach().cpu().numpy().astype(np.float32)), np.full(len(decisions), np.nan, np.float32)]
		except Exception as error:  # (a reading: never the update's end)
			print(f"campaign: FAILURE: the type evidence's credit parts ({type(error).__name__}: {str(error)[:200]})", flush=True)
	later = None
	if end is not None and (end["weight"] > 0 or horizon_parts is not None or belly_parts is not None):  # the policy's credit moves toward the end's as V_end proves itself
		turn = choices(decisions)["kind"] == c.DecisionKind.TURN
		later = end_advantages(end_now.cpu().numpy(), end["step"], end["week"], end["real"], end["price"], turn, config.decision_price, end["outcome"], week_only=getattr(config, "end_week_share", -1.0) >= 1.0 or horizon_parts is not None or belly_parts is not None)
		end_credit_none = float(np.mean(~np.isfinite(later))) if len(later) else float("nan")  # (learner column end_credit_none)
		if type_parts is not None:
			try:
				type_parts[1] = standardized(np.asarray(later, dtype=np.float32))
			except Exception as error:
				print(f"campaign: FAILURE: the type evidence's end part ({type(error).__name__}: {str(error)[:200]})", flush=True)
				type_parts = None
		# V_end's step estimate of the end against the end itself, for the end credit's check by action type (a diagnostic
		# in the learner, as the 7-day credit's check: the end credit is two thirds of the advantage, and no check saw it)
		values = end_now.cpu().numpy()
		end_step_error = np.where(end["step"] >= 0, values[np.maximum(end["step"], 0)] - end["real"], np.nan).astype(np.float32)
		if belly_parts is not None:  # (the belly: its tail on the week of V_end)
			advantage, belly_components = belly_credit(belly_parts, later, belly, float(getattr(config, "credit_end_share", 0.10)), stats=horizon_stats)
		elif horizon_parts is not None:  # (the four points, the end's the week of V_end: e5 2026-11-19)
			advantage, horizon_components = four_point(horizon_parts, later, config.credit_horizon_weights, equalize=getattr(config, "credit_equalize", False), stats=horizon_stats)
			horizon_known = torch.cat([torch.isfinite(horizon_parts), torch.isfinite(torch.from_numpy(np.asarray(later, dtype=np.float32)).to(device)).unsqueeze(1)], dim=1)
		elif attributed is not None or config.credit == "schedule":  # (two units, log growth and share: each standardized before they mix)
			advantage = torch.from_numpy(blend_credit(standardized(advantage.cpu().numpy()), standardized(later), end["weight"])).to(device)
		else:
			advantage = torch.from_numpy(blend_credit(advantage.cpu().numpy(), later, end["weight"])).to(device)
	if belly_parts is not None and belly_components is None:  # (no end point: the days alone)
		advantage, belly_components = belly_credit(belly_parts, None, belly, float(getattr(config, "credit_end_share", 0.10)), stats=horizon_stats)
	if horizon_parts is not None and horizon_components is None:  # (no end point: the three day points)
		advantage, horizon_components = four_point(horizon_parts, None, config.credit_horizon_weights, equalize=getattr(config, "credit_equalize", False), stats=horizon_stats)
		horizon_known = torch.cat([torch.isfinite(horizon_parts), torch.zeros_like(horizon_parts[:, :1], dtype=torch.bool)], dim=1)
	if horizon_parts is not None:  # (each day point's raw spread and the share of rows that have it)
		for k, name in enumerate(("2", "5", "7")):
			column = horizon_parts[:, k]
			known = torch.isfinite(column)
			horizon_stats[f"credit_point_{name}_known"] = float(known.float().mean())
			if int(known.sum()) > 1:
				horizon_stats[f"credit_point_{name}_sd"] = float(column[known].std())
	credited = torch.isfinite(advantage)
	type_credit = None
	if type_parts is not None:
		try:
			type_credit = np.stack([advantage.detach().cpu().numpy().astype(np.float32), *type_parts], axis=1)  # [n, 3]: blended, 7-day, end
		except Exception as error:
			print(f"campaign: FAILURE: the type evidence's blend ({type(error).__name__}: {str(error)[:200]})", flush=True)
	adv_stats = {}
	if aux_before is not None:  # (the auxiliary head's fit before this update's steps, every row of ours answered: a held-out reading)
		try:
			from .aux_head import explained_by

			act, kind = choice["action"].cpu(), choice["kind"].cpu()
			turn, A_ = kind == int(c.DecisionKind.TURN), c.ActionType
			groups = {name: turn & (act == int(a)) for name, a in (("hire", A_.HIRE), ("recruit", A_.RECRUIT), ("multi", A_.MULTI), ("move", A_.MOVE), ("build", A_.BUILD), ("end", A_.END))}
			groups["exchange"] = kind == int(c.DecisionKind.EXCHANGE)
			answered = act >= 0
			adv_stats.update(explained_by(foresight_t["aux"].cpu()[answered], aux_before.cpu()[answered], {k: v[answered] for k, v in groups.items()}))
		except Exception as error:  # noqa: BLE001 (a reading)
			print(f"campaign: FAILURE: the auxiliary head's reading ({type(error).__name__}: {str(error)[:200]})", flush=True)
	if adv_before is not None:  # (the advantage's spread before it is standardized: its scale in the update's own units)
		adv_stats["adv_raw_sd"] = float(advantage[credited].std()) if int(credited.sum()) > 1 else float("nan")
		if hidden is not None:  # (and apart for the own games and the rest: a wider kind dominates the pooled standardization)
			hidden_t = torch.from_numpy(np.asarray(hidden, dtype=bool)).to(device)
			for name, rows in (("shown", credited & ~hidden_t), ("hidden", credited & hidden_t)):
				adv_stats[f"adv_raw_sd_{name}"] = float(advantage[rows].std()) if int(rows.sum()) > 1 else float("nan")
	by_kind = getattr(config, "adv_by_kind", False) and hidden is not None
	if by_kind:  # (config.adv_by_kind: each kind of game standardized apart; a kind of one row or none as pooled would leave it)
		hidden_t = torch.from_numpy(np.asarray(hidden, dtype=bool)).to(device)
		kinds = [rows for rows in (credited & ~hidden_t, credited & hidden_t) if int(rows.sum()) > 1]
		by_kind = len(kinds) == 2
	if horizon_components is not None:  # (each point's term through the same standardization: the four sum to the advantage)
		horizon_final = torch.zeros_like(horizon_components)
		for rows in (kinds if by_kind else [credited] if int(credited.sum()) > 1 else []):
			scale = advantage[rows].std() + 1e-8
			horizon_final = torch.where(rows.unsqueeze(1), (horizon_components - horizon_components[rows].mean(dim=0)) / scale, horizon_final)
	if by_kind:
		standard = advantage.clone()
		for rows in kinds:
			standard = torch.where(rows, (advantage - advantage[rows].mean()) / (advantage[rows].std() + 1e-8), standard)
		advantage = standard
	elif int(credited.sum()) > 1:
		advantage = (advantage - advantage[credited].mean()) / (advantage[credited].std() + 1e-8)
	advantage = torch.where(credited, advantage, torch.zeros_like(advantage))
	if belly_components is not None and int(credited.sum()) > 1:  # (e5's agreement reading: each class at the mix against the longest known day and the week of V_end)
		try:
			known_days = torch.isfinite(belly_parts)
			last_known = torch.where(known_days, torch.arange(belly_parts.shape[1], device=device).expand_as(belly_parts), torch.full_like(belly_parts, -1, dtype=torch.long)).amax(dim=1)
			longest = torch.where(last_known >= 0, belly_parts.gather(1, last_known.clamp(min=0).unsqueeze(1)).squeeze(1), torch.full_like(advantage, float("nan")))
			pick = lambda x: np.where(np.isfinite(x), (x - np.nanmean(x)) / (np.nanstd(x) + 1e-8), np.nan)  # noqa: E731
			mix = np.where(credited.cpu().numpy(), advantage.detach().cpu().numpy(), np.nan)
			ch = choices(decisions)
			names = [a.name for a in c.ActionType]
			classes = np.array([names[a] if k == c.DecisionKind.TURN and 0 <= a < len(names) else (f"EX_{names[a]}" if k == c.DecisionKind.EXCHANGE and 0 <= a < len(names) else f"K{int(k)}") for k, a in zip(ch["kind"], ch["action"])])
			game = (np.asarray(streams[0]) // len(COLORS)) if streams is not None else np.arange(len(decisions))
			columns = {"mix": mix, "longest": pick(longest.detach().cpu().numpy().astype(np.float64))}
			if later is not None:
				columns["end"] = pick(np.asarray(later, dtype=np.float64))
			horizon_stats["credit_belly_agreement"] = class_agreement(classes, game, columns)
		except Exception as error:  # (a reading: never the update's end)
			print(f"campaign: FAILURE: the belly's agreement reading ({type(error).__name__}: {str(error)[:200]})", flush=True)
	if horizon_known is not None and int(credited.sum()) > 1:  # (e5's item 5: a row near the end carries its known points at full size)
		count = horizon_known.sum(dim=1)
		all4, fewer = credited & (count == 4), credited & (count < 4)
		horizon_stats["credit_abs_adv_all4"] = float(advantage[all4].abs().mean()) if int(all4.sum()) else float("nan")
		horizon_stats["credit_abs_adv_fewer"] = float(advantage[fewer].abs().mean()) if int(fewer.sum()) else float("nan")
		horizon_stats["credit_rows_all4_share"] = float(all4.sum()) / float(credited.sum())
		horizon_stats["credit_point_end_known"] = float(horizon_known[:, 3].float().mean())
	adv_target = None  # (config.loop_charge: the advantage head's target stays the uncharged advantage)
	if end is not None and "loops" in end:
		adv_target = advantage
		advantage, loop_stats = charge_loops(advantage, credited, torch.from_numpy(np.asarray(end["loops"], dtype=np.int64)).to(device), float(end.get("loop_charge", 0.0)))
		adv_stats.update(loop_stats)
	if hidden is not None:  # (each kind's advantage as the policy and the head take it: its mean and spread, its share of sum |A| x credit)
		hidden_t = torch.from_numpy(np.asarray(hidden, dtype=bool)).to(device)
		weight = advantage.abs().sum().clamp(min=1e-12)
		for name, rows in (("shown", credited & ~hidden_t), ("hidden", credited & hidden_t)):
			many = int(rows.sum()) > 1
			adv_stats.update({f"adv_mean_{name}": float(advantage[rows].mean()) if many else float("nan"), f"adv_sd_{name}": float(advantage[rows].std()) if many else float("nan"), f"adv_weight_{name}": float(advantage[rows].abs().sum() / weight)})
	t_mid = tick("mid_credit", t_mid)  # (the credit: its horizons or belly, trust, charges, the advantage and its stats)
	unsound = ~torch.isfinite(anchor)  # a choice the model calls impossible now (its legality changed): left out
	if adv_before is not None:  # (the rows its loss takes: credited, sound, a turn's or an exchange's choice)
		rows = credited & ~unsound & (choice["action"] >= 0)
		adv_stats.update(
			adv_ev=explained(advantage, adv_before, rows), adv_ev_followed=explained(advantage, adv_before, rows & adv_followed),
			adv_ev_deviating=explained(advantage, adv_before, rows & adv_labelled & ~adv_followed), adv_followed=float((rows & adv_followed).sum()) / max(1, int(rows.sum())),
		)
		# (config.adv_gain: the KL the head's term adds to our own policy a decision, and the mean |gain x A_hat| it moves
		# the logits by, under our own policy, before the follow mixture)
		sound = ~unsound & (choice["action"] >= 0)
		mean_of = lambda values, where: float(values[where].mean()) if int(where.sum()) else float("nan")  # noqa: E731
		adv_stats.update(adv_kl=mean_of(adv_kl_all, sound), adv_read=mean_of(adv_read_all, sound))
		if hidden is not None:  # (config.nk2_choice_games: the rows of games that hid Nullkiller2's own choice, and the rest)
			adv_stats.update(adv_ev_shown=explained(advantage, adv_before, rows & ~hidden_t), adv_ev_hidden=explained(advantage, adv_before, rows & hidden_t))
			adv_stats.update(adv_kl_shown=mean_of(adv_kl_all, sound & ~hidden_t), adv_kl_hidden=mean_of(adv_kl_all, sound & hidden_t), adv_read_shown=mean_of(adv_read_all, sound & ~hidden_t), adv_read_hidden=mean_of(adv_read_all, sound & hidden_t))
		del adv_before, adv_followed, adv_labelled, adv_kl_all, adv_read_all
	credited_f, anchor_safe, shares = credited.float(), anchor.nan_to_num(neginf=0.0), {}
	noise = {}
	if measure_noise and growth_real is not None and labels is not None:  # (the loss terms' gradient noise, at the update's start)
		tensors = {"choice": choice, "advantage": advantage, "credited": credited_f, "unsound": unsound, "targets": targets_t, "share_valid": share_valid,
			"labels": torch.from_numpy(np.asarray(labels, dtype=np.float32)).to(device), "growth_real": torch.from_numpy(np.asarray(growth_real, dtype=np.float32)).to(device)}
		if growth is not None:
			tensors.update(growth=growth_t, growth_valid=growth_valid)
		if end is not None:
			tensors.update(end=end_t, end_valid=end_valid)
		model.train()
		# At the update's micro-batch (not loss_noise's 128) and never the update's end: a diagnostic. At 128 rows, eager,
		# beside the recorded step's pool, it ran out of the 27 GB (joint7's v11, 2026-11-01) and ended the run
		try:
			noise = loss_noise(model, decisions, decode, convert, device, tensors, config, rows=max(1, size // max(1, config.micro_batches)))
		except RuntimeError as error:
			if not out_of_memory(error):  # (Apple's GPU raises a plain RuntimeError: train.out_of_memory, e5 2026-11-28)
				raise
			noise = {}
			print(f"campaign: the loss noise not measured (out of GPU memory: {str(error)[:120]})", flush=True)
		except Exception:  # (a diagnostic never ends the run: 2026-11-03 07:25, a TypeError here stopped joint7, its games in flight lost; the traceback logged, which the watcher sees)
			noise = {}
			traceback.print_exc()
			print("campaign: the loss noise not measured (the error above)", flush=True)
		if device.type == "cuda" and not keeps_cache(config):
			torch.cuda.empty_cache()
	totals, steps, stopped, update_kl, recent = Counter(), 0, False, 0.0, deque(maxlen=KL_WINDOW)
	step_norms, step_bound = [], []  # each step's gradient norms before the clip ([total, GRAD_GROUPS']) and which clips bound
	# each micro-batch's own policy loss and link loss, in order (the user, 2026-11-18 16:05: "I expected to see the loss at
	# every step during training"): its parts are its share of the minibatch's means, taken back to its own rows' means on
	# the device and read at the minibatch's one sync
	step_losses = []
	pass_losses = {}  # (pass number: its micro-batches' policy loss reads; e5's instrument, 2026-11-22)
	policy_at, link_at = STEP_PARTS.index("policy"), STEP_PARTS.index("link_loss")
	kl_trace = []  # each step's KL before it, in order (the KL control's reading: kl_first, kl_growth)
	full_windows = 0  # micro-batches stepped over every hero slot (more of our heroes than config.window_budget allows)
	stopped_pass = 0  # the pass the KL control ended (0: none; b1, 2026-10-31: with passes=2, a second pass mostly cut short adds nothing)
	if getattr(config, "grad_split_probe", False) and streams is not None:  # (a reading before the steps: never the update's end)
		try:
			model.eval()
			probe = grad_split_probe(model, model_inputs, decode, device, fed, config.decode_threads, choice, advantage, credited, np.asarray(streams[0]) // len(COLORS))
			print(f"campaign grad split probe ({probe['rows']} credited rows, {probe['games']} games): cosine of two halves of the ROWS (the same games) " + " ".join(f"{v:+.3f}" for v in probe["cos_rows"]) + "; of two halves of the GAMES (disjoint) " + " ".join(f"{v:+.3f}" for v in probe["cos_games"]), flush=True)
		except Exception as error:  # noqa: BLE001
			print(f"campaign: FAILURE: the grad split probe ({type(error).__name__}: {str(error)[:200]})", flush=True)
	model.train()
	by_game = bool(getattr(config, "batch_by_game", False)) and streams is not None  # (the user, 2026-11-24: no game in more than one backprop)
	micro_rows = size // max(1, config.micro_batches)
	group_stats = None
	release_mps(device)  # (the probes' blocks, before the steps)
	t_mid = tick("mid_order", t_mid)  # (the advantage head's rows, the noise and split probes, the groups' order)
	for pass_number in range(1, (1 if by_game else config.passes) + 1):
		t_pass = time.perf_counter()
		if stopped:
			break
		if by_game:  # (one pass: the update's games in K groups of whole games, one step a group; game_order)
			k = max(1, int(round(n / size)))
			order, group_bounds, splits, game_weight, group_stats = game_order(np.asarray(streams[0]), np.asarray(streams[1]), len(COLORS), unroll, micro_rows, k,
				equal_weight=bool(getattr(config, "game_equal_weight", False)), windows=row_windows if window_balance else None, budget=int(round(micro_rows * config.window_budget)) if window_balance else None)
			minibatches = [order[a:b] for a, b in group_bounds]
			firsts = [a for a, _ in group_bounds]
			game_weight_t = torch.from_numpy(game_weight).to(device)
			print(f"campaign batch by game: {group_stats['games']} games in {group_stats['groups']} steps of {', '.join(str(r) for r in group_stats['rows'])} rows (micro-batches of {micro_rows}" + (f", {group_stats['pads']} pad rows at weight 0" if PAD_PARTIAL else ", the last of each eager") + f"); {group_stats['left_out']} rows left out (a run's odd last); "
				+ f"the games' rows {group_stats['game_rows_min']}..{group_stats['game_rows_max']}; a decision's weight {group_stats['weight_min']:.3f}..{group_stats['weight_max']:.3f}" + (" (each game equal)" if getattr(config, "game_equal_weight", False) else ""), flush=True)
		elif unroll > 1:
			order = sequence_order(*streams, unroll, size, config.micro_batches)
		else:
			order = torch.randperm(n).numpy()
			if n >= size:
				order = order[: n - n % size]
		if window_balance and not by_game:
			order, dealt, after = balance_order(order, row_windows, unroll, size, config.micro_batches, int(round(size // max(1, config.micro_batches) * config.window_budget)))
			balance_dealt += dealt
			balance_after += after
		# Decoded a micro-batch at a time (a minibatch at once held ~4 of them decoded in pinned memory, a campaign
		# decision several MB: the PC's learner at 9.5 GB, 2026-10-30); the minibatch's gradient as before
		if by_game:
			splits = [[np.arange(a, b) for a, b in parts] for parts in splits]
		else:
			minibatches = [order[i : i + size] for i in range(0, len(order), size)]
			splits = [np.array_split(np.arange(len(rows)), max(1, min(config.micro_batches, len(rows)))) for rows in minibatches]
			firsts = list(range(0, len(order), size))
		decoded = _prefetched([rows[part] for rows, parts in zip(minibatches, splits) for part in parts], decode, device, fed, config.decode_threads, measure=sequence_heroes(unroll) if unroll > 1 else batch_heroes)
		# The pass's order on the device once: a minibatch's and each micro-batch's rows as slices of it (each copy of a
		# small index array from pageable memory waited for the GPU: five a minibatch, 2026-10-31)
		order_t = torch.from_numpy(order).to(device)
		if t_pass is not None:
			tick("pass_setup", t_pass)  # (the pass's groups: game_order, the window balance, the decode prefetch's start)
			t_pass = None
		for first, (rows, parts_of_rows) in zip(firsts, zip(minibatches, splits)):
			t_ = time.perf_counter()
			index = order_t[first : first + len(rows)]
			whole = (~unsound[index]).float()
			live_m = None
			if by_game:  # (config.game_equal_weight: each game the same total weight in its step; 1 a row otherwise; a pad 0)
				whole = whole * game_weight_t[first : first + len(rows)]
				live_m = (game_weight_t[first : first + len(rows)] > 0).float()  # (the pads (game_order's PAD_PARTIAL) out of every count and mask)
			lv = (lambda t: t * live_m.reshape((-1,) + (1,) * (t.dim() - 1)).to(t.dtype)) if live_m is not None else (lambda t: t)  # noqa: E731
			# The minibatch's counts: each micro-batch's losses are its sums over these, so the micro-batches' gradients add
			# up to the whole minibatch's, at 1 / micro_batches of its peak memory (2026-10-28: the update's ~8 GB on
			# Apple's GPU next to the battle learner's sent the machine into swap)
			counts = {"credit": (whole * credited[index].float()).sum().clamp(min=1), "keep": whole.sum().clamp(min=1), "share": lv(share_valid[index]).sum(dim=0)}
			if crit is not None:  # (the link loss: a mean over the minibatch's critic rows)
				counts["link"] = lv(link_valid[index]).sum().clamp(min=1)
			if advice_t is not None:
				counts["advised"] = (whole * advice_t["advised"][index]).sum().clamp(min=1)
			if growth is not None:
				counts["growth"] = lv(growth_valid[index]).sum(dim=0)
			if end is not None:
				counts["end"] = lv(end_valid[index]).sum(dim=0)
			if fs_rows is not None:  # (config.foresight_minibatch_counts: each foresight mask's count over the minibatch)
				counts.update({f"fs:{name}": lv(fs_rows[name][index]).sum() for name in COUNT_NAMES if name in fs_rows})
			optimizer.zero_grad(set_to_none=False)  # (in place: a recorded step adds into these .grad tensors)
			if getattr(model, "aux_outputs", False):
				model.aux_optimizer.zero_grad(set_to_none=False)
			parts, micro_reads = [], []
			t_ = tick("step_setup", t_)
			for part in parts_of_rows:
				sub, keep = index[part[0] : part[-1] + 1], whole[part[0] : part[-1] + 1]  # (array_split's parts: consecutive)
				waited = time.perf_counter()
				_, raw, heroes = next(decoded)
				clock["wait"] += time.perf_counter() - waited
				t_ = time.perf_counter()
				budget = windows_for(len(part), heroes, config) if steps_graph is not None else None
				over = steps_graph is not None and config.window_budget > 0 and budget is None  # (more of our heroes than the budget)
				full_windows += over
				# A step over budget while budgets work is stepped eagerly, never recorded: a graph over every slot holds its
				# pool for the rest of the run (~6 GB of the GPU, 2026-11-03: recorded for one such step in hours, the card
				# then 7.6 GB from full and the loss noise out of memory)
				eager = (over and steps_graph.budget_ok is not False) or (by_game and len(part) != micro_rows)  # (batch_by_game without PAD_PARTIAL: a group's short last micro-batch, no graph of its own shape)
				lp = live_m[part[0] : part[-1] + 1] if live_m is not None else None  # (the pads of this micro-batch: 0)
				lvp = (lambda t: t * lp.reshape((-1,) + (1,) * (t.dim() - 1)).to(t.dtype) if t.dtype != torch.bool else t & lp.reshape((-1,) + (1,) * (t.dim() - 1)).bool()) if lp is not None else (lambda t: t)  # noqa: E731
				t_ = tick("assembly", t_)
				share = len(part) / len(rows) if lp is None else float(lp.sum()) / max(float(live_m.sum()), 1.0)  # (batch_by_game: the real rows' share; the pads none)
				t_ = tick("share_sync", t_)
				batch = {
					**{k: choice[k][sub] for k in ("kind", "action", "index", "cell", "old_logp")},
					"keep": keep, "advantage": advantage[sub], **({"adv_target": adv_target[sub]} if adv_target is not None else {}), "credited": lvp(credited_f[sub]), "targets": targets_t[sub], "share_valid": lvp(share_valid[sub]), "anchor": anchor_safe[sub],
					"count_credit": counts["credit"], "count_keep": counts["keep"], "count_share": counts["share"], "share": shares.setdefault(share, torch.full((), share, device=device)),
				}
				if by_game and foresight_t is not None and "aux" in foresight_t:
					batch["game_w"] = game_weight_t[first + part[0] : first + part[-1] + 1]  # (the auxiliary head's loss at each game's equal weight too; a pad 0)
				if growth is not None:
					batch.update(growth=growth_t[sub], growth_valid=lvp(growth_valid[sub]), count_growth=counts["growth"])
				if end is not None:
					batch.update(end=end_t[sub], end_valid=lvp(end_valid[sub]), count_end=counts["end"])
				if head_w is not None:  # (config.head_scale: each value head's weight, the update's)
					batch.update(head_w)
				if priv_t is not None:  # (the privileged critic's rivals: their states as the update started)
					batch.update(priv_rivals=state_all[priv_t["rivals"][sub]], priv_mask=priv_t["mask"][sub], priv_share=priv_t["share_logit"][sub])
				if crit is not None:  # (the link loss's targets: the critic's state as the update started, its rows alone)
					batch.update(link_target=c_link_all[sub], link_valid=lvp(link_valid[sub]), count_link=counts["link"])
				batch.update(weights_t)
				if advice_t is not None:  # Nullkiller2's advice, at the teacher's weight
					batch.update({name: value[sub] for name, value in advice_t.items()}, count_advised=counts["advised"], teacher_weight=teacher_weight_t)
				if foresight_t is not None:
					batch.update({"fs:" + name: (lvp(value[sub]) if name in FS_MASKS else value[sub]) for name, value in foresight_t.items()})
					if lp is not None:
						batch["fs:live"] = lp.bool()  # (foresight.tile_masks: the pads' tiles out)
					if fs_rows is not None:
						batch.update({f"count_fs:{name}": counts[f"fs:{name}"] for name in COUNT_NAMES if f"fs:{name}" in counts})
				if teacher is not None:  # the teacher's distributions on the same inputs
					with torch.no_grad():
						t_out = teacher_graphs.eval(raw, prepare=prepare) if teacher_graphs is not None else teacher(model_inputs(raw))
					batch.update({"t:" + name: t_out[name] for name in TEACHER_OUTPUTS}, teacher_weight=teacher_weight_t)
				t_ = tick("assembly", t_)
				mark = time.perf_counter()
				recorded = steps_graph.run(raw, batch, budget, prepare) if steps_graph is not None and not eager else None
				if recorded is not None:  # forward, loss and backward in one replay, its gradient added to .grad
					metrics, fs_parts = recorded
					clock["forward"] += time.perf_counter() - mark
				else:
					inputs = model_inputs(raw)
					out = graphs.train(inputs) if graphs and not eager and unroll == 1 else forward(inputs)
					clock["forward"] += time.perf_counter() - mark
					mark = time.perf_counter()
					loss, metrics, fs_parts, fs_kept = micro_loss(out, batch, config, foresight_config, privileged=privileged_module)
					clock["losses"] += time.perf_counter() - mark
					mark = time.perf_counter()
					loss.backward()
					clock["backward"] += time.perf_counter() - mark
					# (its forward's graph let go now, not when the next micro-batch rebinds them: alive, the next step graph's
					# capture met its parameters' AccumulateGrad nodes on the default stream and was refused, joint9
					# 2026-11-18, whenever an update's first micro-batch was over the window budget and stepped eagerly)
					del out, loss, fs_kept, inputs
				t_ = tick("replay", mark)
				if foresight_t is not None and not checked:
					# The gradient check, once an update, on an eager forward of its own, through torch.autograd.grad, AFTER the
					# micro-batch's step (joint9 2026-11-18: before it, one update's data kept its autograd graph alive into the
					# step graph's first capture: "a stale reference to the default stream (stream 0) from warmup", as on
					# 2026-10-30); every tensor of it dropped, the garbage collector run
					check = micro_loss(forward(model_inputs(raw)), batch, config, foresight_config, split=True, privileged=privileged_module)
					if check[3] is not None:
						checked = gradient_check(model, check[0] - check[3], check[3], check[4], prefix="grad_raw_", watch=WATCHED)
					del check
					gc.collect()
				if term_every and steps % term_every == 0 and part is parts_of_rows[0]:
					# (each loss term's gradient on the trained set, on a step's first micro-batch every term_every steps, after its own
					# step's work as the gradient check above; summed over the update, the learner saves them: learner._save_term_grads)
					mark = time.perf_counter()
					try:
						check = micro_loss(forward(model_inputs(raw)), batch, config, foresight_config, split=True, privileged=privileged_module)
						named = {"total": check[0], **check[4]}
						for name, term in named.items():
							if not term.requires_grad:
								continue
							grads = torch.autograd.grad(term, term_params, retain_graph=True, allow_unused=True)
							acc = term_sums.setdefault(name, [torch.zeros_like(p, dtype=torch.float32) for p in term_params])
							for a_, g_ in zip(acc, grads):
								if g_ is not None:
									a_.add_(g_.detach().float())
						term_n += 1
						del check, named
					except Exception as error:  # noqa: BLE001 (a reading: never the update's end)
						print(f"campaign: the per-term gradients failed ({type(error).__name__}: {str(error)[:160]})", flush=True)
						term_every = 0
					gc.collect()
					term_seconds += time.perf_counter() - mark
				if horizon_final is not None and "credit_grad_share_2" not in horizon_stats:
					try:  # (a reading on the check micro-batch, never the step's path: each point's share of the policy term's gradient)
						horizon_stats.update(horizon_gradient_shares(model, forward(model_inputs(raw)), batch, horizon_final[sub], config.clip))
					except Exception as error:  # noqa: BLE001
						horizon_stats["credit_grad_share_2"] = float("nan")
						print(f"campaign: the credit points' gradient shares failed ({type(error).__name__}: {str(error)[:160]})", flush=True)
					gc.collect()
				t_ = tick("once", t_)
				if fs_parts is not None:  # (summed on the device: a float() here waited for the GPU every micro-batch)
					fs_scale = 1.0 if fs_rows is not None else share  # (with the minibatch's counts a micro-batch's parts are already its share of the mean)
					foresight_sum = fs_parts * fs_scale if foresight_sum is None else foresight_sum + fs_parts * fs_scale
					foresight_sums["steps_seen"] += share
				parts.append(metrics)  # (summed on the device: one sync a step, not six a micro-batch)
				own_credit = (keep * credited_f[sub]).sum()  # (a micro-batch without credited or critic rows: nan, no point charted)
				own_link = link_valid[sub].sum() if crit is not None else None
				micro_reads.append(torch.stack([
					torch.where(own_credit > 0, metrics[policy_at] * counts["credit"] / own_credit.clamp(min=1), torch.full_like(metrics[policy_at], float("nan"))),
					torch.where(own_link > 0, metrics[link_at] * counts["link"] / own_link.clamp(min=1), torch.full_like(metrics[link_at], float("nan"))) if crit is not None else metrics[link_at],
				]).float())
				if nkp_on and micro_count % nkp_every == 0:  # (nk_predict's own step: its gradient into the head's .grad, the minibatch's step takes it)
					mark = time.perf_counter()
					nkp_batch = {"scale": shares.setdefault(("nkp", share), torch.full((), share * nkp_every, device=device))}
					done = nkp_graph.run(raw, nkp_batch, budget, prepare) if nkp_graph is not None and not eager else None
					if done is None:
						nkp_loss_now, nkp_vector = nkp_fn(model.nk_blind(model_inputs(raw)), nkp_batch)
						nkp_loss_now.backward()
						del nkp_loss_now
					else:
						(nkp_vector,) = done
					parts.append(nkp_vector)
					nkp_steps += 1
					nkp_rows += max(1, len(part) // NKP_ROWS)
					clock["nkp"] += time.perf_counter() - mark
				micro_count += 1
				if release_step and micro_count % release_step == 0:
					torch.mps.empty_cache()
				t_ = tick("post_micro", t_)
			t_ = time.perf_counter()
			mark = time.perf_counter()
			grad_norm, group_norms, bound = clip_gradients(optimizer, config.grad_clip, clips, GRAD_GROUPS)
			optimizer.step()
			if getattr(model, "aux_outputs", False):  # (the auxiliary head's own step: no clip shared with the policy's)
				model.aux_optimizer.step()
			stepped = time.perf_counter()
			clock["optimizer"] += stepped - mark
			read = torch.cat([torch.stack(parts).sum(dim=0), grad_norm.detach().float().reshape(1), group_norms, bound]).tolist()  # (a sync: the minibatch's GPU work is done here)
			sums, grad_norm, norms_now, bound_now = read[: len(STEP_PARTS)], read[len(STEP_PARTS)], read[len(STEP_PARTS) + 1 : len(STEP_PARTS) + 1 + len(GRAD_GROUPS)], read[len(STEP_PARTS) + 1 + len(GRAD_GROUPS) :]
			step_norms.append([grad_norm, *norms_now])
			step_losses.extend(torch.stack(micro_reads).tolist())  # (after the sync above: no wait of its own)
			pass_losses.setdefault(pass_number, []).extend(r[0] for r in step_losses[-len(micro_reads):])  # (the instrument's per-pass policy loss)
			step_bound.append(bound_now)
			clock["steps"] += time.perf_counter() - stepped
			step = Counter(dict(zip(STEP_PARTS, sums)))
			t_ = tick("step_end", t_)
			gpu_mb = max(gpu_mb, gpu_held(device))
			steps += 1
			recent.append(step["kl"])
			kl_trace.append(step["kl"])
			update_kl = float(np.mean(recent))  # the update's KL: the last KL_WINDOW minibatches', not one's
			totals.update(step, grad_norm=grad_norm)
			if config.target_kl and update_kl > 1.5 * kl_target:
				stopped, stopped_pass = True, pass_number  # this update has moved the policy far enough
				break
		decoded.close()  # (its thread ends, its decoded batches freed)
	tail_from = time.perf_counter()
	model.eval()
	gpu_mb = max(gpu_mb, gpu_held(device, release=True, empty=not keeps_cache(config)))  # (CUDA: the peak logged, the cache released: the other GPU process keeps its headroom; config.critic_keep_cache in stage policy: kept)
	if crit is not None:  # (the critic's own steps: its rows of this update and the pool's)
		crit["oom"] = c_oom
		with torch.no_grad():  # (the per-head readings on our rows, before the critic's steps as the prepass read them, at the update's head weights: TensorBoard's critic_heads/)
			g_args = (growth_t, growth_valid) if growth is not None else (None, None)
			e_args = (end_t, end_valid) if end is not None else (None, None)
			critic_stats.update(head_stats("own", critic_head_fit(c_out, own_rows, c_phi_all, targets_t, share_valid, *g_args, *e_args, head_w=head_w)))
			if hasattr(cm, "free"):
				critic_stats.update(head_stats("own", critic_head_fit(cm.free(c_hidden_all, c_players_all), own_rows, c_phi_all, targets_t, share_valid, *g_args, *e_args, head_w=head_w), visible=True))
		if crit.get("frozen"):  # (campaign.stage "policy": the critic frozen, no step; its readings on our rows only)
			critic_stats["critic_frozen"] = 1.0
			with torch.no_grad():  # (the frozen critic's fit to our policy's games: the losses at the update's weights and fixed, both heads)
				rows = own_rows
				pick = lambda out: {k: v[rows] for k, v in out.items() if torch.is_tensor(v) and v.shape[:1] == c_phi_all.shape[:1]}  # noqa: E731
				args = (targets_t[rows], share_valid[rows], growth_t[rows] if growth is not None else None, growth_valid[rows] if growth is not None else None, end_t[rows] if end is not None else None, end_valid[rows] if end is not None else None)
				heads = [("", pick(c_out))]
				if hasattr(cm, "free"):
					heads.append(("visible_", pick(cm.free(c_hidden_all, c_players_all))))
				for tag, out_rows in heads:
					critic_stats[f"critic_loss_{tag}own_mean"] = float(critic_loss(out_rows, c_phi_all[rows], *args, head_w, config.growth_weight))
					critic_stats[f"critic_fixed_six_{tag}own_mean"], critic_stats[f"critic_fixed_end_{tag}own_mean"] = fixed_losses(out_rows, c_phi_all[rows], *args, config.growth_weight)
				critic_stats["critic_rows_own"] = int(rows.numel())
		else:
			own_daily = None
			if daily_real is not None and getattr(cm, "days", 0):  # (our own rows' daily labels for the critic's own steps: stage C)
				td, gd = (torch.from_numpy(np.asarray(part, dtype=np.float32)).to(device) for part in daily_real)
				own_daily = (td.nan_to_num(0.0), torch.isfinite(td).float(), gd.nan_to_num(0.0), torch.isfinite(gd).float())
			critic_stats.update(train_critic(cm, crit, config, own_rows, c_hidden_all, c_phi_all, c_rivals, c_mask, c_share, targets_t, share_valid,
				growth_t if growth is not None else None, growth_valid if growth is not None else None, end_t if end is not None else None, end_valid if end is not None else None,
				head_w, lambda chunks: _prefetched(chunks, decode, device, fed, config.decode_threads), model_inputs, device, own_daily=own_daily))
		del c_hidden_all, c_link_all, c_phi_all
	if config.target_kl and steps:
		if stopped:
			lr_scale = max(0.1, lr_scale / 1.5)
		elif update_kl < kl_target / 2:
			lr_scale = min(config.lr_scale_max, lr_scale * 1.5)
	# The share heads' explained variance over the share prior's: the player count alone explains much of a share (1/2 in
	# a 2-player game, 1/4 in a 4-player one), and the heads start there, so plain EV trusted them before they learned
	# (the heads' fit for the learner's trust: the critic's forecasts on these rows with config.critic_net, the policy's
	# recorded ones, its dead heads', otherwise)
	predicted = critic_value if crit is not None else choice["old_value"].cpu().numpy()
	actual = np.asarray(targets if labels is None else labels, dtype=np.float32)
	predicted, actual = predicted - prior.cpu().numpy()[:, None], actual - prior.cpu().numpy()[:, None]
	metrics = {key: value / max(steps, 1) for key, value in totals.items()}
	if mac_peaks:
		print(f"campaign update memory on the Mac (GB, each part's highest, sampled: footprint/GPU live/GPU held; the cache given back every {release_pre} prepass chunks and {release_step} micro-batches, 0 never): " + memory_line(mac_peaks), flush=True)
	metrics.update(
		steps=steps,
		stopped=stopped,
		stopped_pass=stopped_pass,
		noise=noise,  # (loss_noise's, when measured)
		**attributed_stats,
		**schedule_stats,
		**horizon_stats,
		signal_ratio=signal_ratio(optimizer),  # (the steps' noise: the user's 2026-10-31 aim of 0.25+, with 4,096-decision steps)
		signal_fraction=signal_fraction(optimizer),  # (the share of each group's gradient that is signal, at any beta1)
		**trunk_moments(model, optimizer),  # (the trunk group's shared layers and its policy heads apart)
		grad_norms=step_norms,  # (each step's: the learner's clip calibration, config.grad_clip_by_group)
		**{f"policy_loss_pass{k}": float(np.nanmean(pass_losses[k])) if pass_losses.get(k) and np.isfinite(pass_losses[k]).any() else float("nan") for k in (1, 2, 3)},
		policy_step_losses=step_losses,  # ([policy, link] of each micro-batch in order: the learner's policy_steps/ charts)
		**{f"grad_norm_{name}": float(np.median([norms[1 + i] for norms in step_norms])) for i, name in enumerate(GRAD_GROUPS) if step_norms},
		**{f"clip_bound_{name}": float(np.mean([bound[i] for bound in step_bound])) for i, name in enumerate(GRAD_GROUPS) if step_bound},
		clipped_by_group=clips is not None,
		value_learning_rate=group_lr({"name": "value"}, config, lr_scale),
		value_readout_rms=value_readout_rms(model),
		head_fresh=head_fresh,
		end_step_error=end_step_error,
		end_credit_none=end_credit_none,  # (the share of the rows with no end credit: config.end_week_share)
		**({"type_credit": type_credit} if type_credit is not None else {}),  # (config.type_evidence: the learner's reading)
		last_kl=update_kl,
		kl_target=kl_target,
		# (2026-11-06: the KL barely followed the rate, 2.5x less rate for 1.6x less KL) the first step's KL, before any
		# step of this update (what the training forward differs from the anchor's by at the same weights:
		# config.memory_steps' memory, its window budget), and its growth a step (a line through the steps' KLs)
		kl_first=kl_trace[0] if kl_trace else float("nan"),
		kl_growth=float(np.polyfit(np.arange(len(kl_trace)), kl_trace, 1)[0]) if len(kl_trace) > 2 else float("nan"),
		unsound=int(unsound.sum()),
		decisions=n,
		**critic_stats,
		value_fresh=value_fresh,
		value_unexplained=value_unexplained,
		**privileged_stats,  # (config.privileged_critic: its fit, its corrections' size, the rivals a decision had)
		**adv_stats,  # (config.adv_weight: the advantage head's held-out fit, the advantage's own spread)
		**({"segment_surprise": segment_rows.cpu().numpy()} if segment_rows is not None else {}),  # (config.credit_segments: for the learner's evidence)
		learning_rate=config.learning_rate * lr_scale,
		credited=int(credited.sum()),
		gpu_mb=gpu_mb,
		gpu_anchor_mb=gpu_anchor_mb,
		update_seconds=time.time() - started,
		**{f"t_{k}": v for k, v in timers.items()},
		t_tail=time.perf_counter() - tail_from,
		t_synced=float(sync_timers),
		prepass_seconds=clock["prepass"],
		wait_seconds=clock["wait"],  # blocked on the decoded batches
		sync_seconds=clock["steps"],  # blocked on the GPU at each minibatch's end
		# The thread's time launching each part of the micro-batches (2026-10-31: the update was CPU-bound, the thread busy ~78%)
		forward_seconds=clock["forward"],
		losses_seconds=clock["losses"],
		backward_seconds=clock["backward"],
		optimizer_seconds=clock["optimizer"],
		cpu_share=(time.thread_time() - clock["cpu"]) / max(time.time() - started, 1e-9),  # of the update's time this thread ran on the CPU
		full_windows=full_windows,
		**({"window_over_dealt": balance_dealt, "window_over_balanced": balance_after} if window_balance else {}),  # (config.window_balance: micro-batches over the budget as dealt, after the re-deal)
		memory_steps=unroll,
		window_budget_ok=steps_graph.budget_ok if steps_graph is not None else None,
		**({f"foresight_{name}": value / max(foresight_sums["steps_seen"], 1e-9) for name, value in zip(PART_NAMES, foresight_sum.tolist())} if foresight_sum is not None else {}),
		**checked,
		**{f"value_ev_d{k}": explained_variance(predicted[:, i], actual[:, i]) for i, k in enumerate(c.VALUE_OFFSETS)},
		**{f"value_parts_d{k}": residual_variances(predicted[:, i], actual[:, i]) for i, k in enumerate(c.VALUE_OFFSETS)},
		**value_fit(predicted[:, -1], actual[:, -1]),
		head_var=head_var,  # (config.head_scale: the running target variances, for the next update)
		head_weights={name[2:]: tensor.tolist() for name, tensor in head_w.items()} if head_w is not None else None,
		head_residual=head_residual,  # (config.head_scale_by "residual": the heads' running fresh excess, for the next update)
		head_var_slow=head_var_slow,
		night_dropped=night_drop_share,
	)
	if nkp_on:
		metrics.update(nkp_rows=nkp_rows, nkp_steps=nkp_steps, nkp_seconds=clock.get("nkp", 0.0))
	if nkp_chunks:  # (each reading's mean over the prepass's chunks, those with heroes to count: nk_predict.readings)
		for name in nkp_chunks[0]:
			values = [chunk[name] for chunk in nkp_chunks if chunk[name] == chunk[name]]
			metrics[name] = float(np.mean(values)) if values else float("nan")
	if hasattr(model, "nkp_outputs"):
		model.nkp_outputs = False  # (the learner's other forwards: no blind pass)
	if term_sums:  # (on the CPU: the learner saves them, never in the metrics' readings)
		metrics["term_grads"] = {"names": term_names, "sums": {k: [t.cpu() for t in v] for k, v in term_sums.items()}, "micro_batches": term_n, "seconds": term_seconds, "update_seconds": time.time() - started}
	return metrics, lr_scale


def summarize(game, empire=EmpireConfig()):
	"""Per day and player: Φ and its parts, the share, heroes; and the decisions by kind and action type."""
	lines = []
	heroes = []
	for day, snapshot in sorted(game.ledgers.items()):
		values = {COLORS[p["color"]]: empire_value(p, empire) for p in snapshot["players"]}
		total = sum(max(v["total"], 0) for v in values.values()) or 1
		for p in snapshot["players"]:
			if p["status"] == 0:
				heroes.append(len(p["heroes"]))
		cells = "  ".join(f"{color} {v['total']:8.0f} ({max(v['total'], 0) / total:.3f})" for color, v in values.items())
		lines.append(f"start of day {day}: {cells}")
	last = game.ledgers[max(game.ledgers)] if game.ledgers else None
	if last:
		for p in last["players"]:
			parts = empire_value(p, empire)
			lines.append(f"  {COLORS[p['color']]:6s} " + " ".join(f"{k} {v:.0f}" for k, v in parts.items() if k != "total"))
	kinds = Counter(c.DecisionKind(d.kind).name for d in game.decisions)
	types = Counter(c.ActionType(d.action_type).name for d in game.decisions if d.action_type >= 0)
	no_effect = Counter(c.ActionType(d.action_type).name for d in game.decisions if d.flags & NO_EFFECT)
	lines.append(f"decisions by kind {dict(kinds)}; turn actions {dict(types)}; changed nothing {dict(no_effect)}")
	lines.append(f"heroes (mean over players and days): {np.mean(heroes) if heroes else float('nan'):.2f}")
	return "\n".join(lines), (float(np.mean(heroes)) if heroes else float("nan"))


def main():
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("--days", type=int, default=5)
	parser.add_argument("--seed", type=int, default=1)
	parser.add_argument("--players", type=int, default=0, help="0: 2 to 4 at random")
	parser.add_argument("--size", type=int, default=36)
	parser.add_argument("--water", default="random")
	parser.add_argument("--checkpoint", default="", help="start from this checkpoint (default: a new model)")
	parser.add_argument("--max-seconds", type=int, default=170, help="the game's time limit (headless.sh kills it)")
	parser.add_argument("--battle-ai", default="BattleAI")
	parser.add_argument("--name", default="")
	args = parser.parse_args()
	torch.manual_seed(args.seed)
	config, labels = CampaignConfig(passes=1), LabelConfig()
	name = args.name or time.strftime("%Y%m%d-%H%M%S")
	out_dir = RUNS / name
	out_dir.mkdir(parents=True, exist_ok=True)

	players = args.players or random.Random(args.seed).randint(2, 4)
	map_name, template = make_map(args.seed, players, args.size, water=args.water)
	print(f"map {map_name} ({template}), {players} players, {args.days} days")
	with serve_model(args.checkpoint) as (model, server):
		game, info = play(server.socket_path, map_name, args.days, args.seed, max_seconds=args.max_seconds, battle_ai=args.battle_ai)
	(battle_play.USER_DIR / (map_name + ".vmap")).unlink(missing_ok=True)
	info.template = template
	print(f"game: {info.status}, {info.seconds:.1f}s, logs {info.run_mb:.1f} MB; records {game.record_bytes / 2**20:.2f} MB "
		  f"({game.record_bytes / max(len(game.decisions), 1) / 1024:.1f} KB a decision, {game.record_bytes / 2**20 / max(info.seconds, 1e-9) * 60:.2f} MB/min)")
	print(f"AIs: {game.done}")
	summary, heroes_mean = summarize(game)
	print(summary)
	(out_dir / "ledgers.json").write_text(json.dumps({"days": game.ledgers, "final": game.final}))
	(out_dir / "decisions.json").write_text(json.dumps([{k: v for k, v in vars(d).items() if k != "inputs"} for d in game.decisions]))
	game.decisions, game.days = usable(game.decisions), args.days
	if not game.decisions or not game.ledgers:
		raise SystemExit("no decisions or no ledger: nothing to train on")
	targets, mixed, price = label(game, labels)
	real = end_labels(game)
	step, week = end_steps(game)
	end = {"targets": real, "real": real, "step": step, "week": week, "price": price, "weight": 0.0, "outcome": 1.0}  # (V_end trained, not yet credited)
	optimizer = make_optimizer(model, config)
	started = time.time()
	metrics, _ = ppo_update(model, optimizer, game.decisions, targets, mixed - price, config, growth=growth_labels(game), end=end)
	metrics["seconds"] = time.time() - started
	metrics.update(heroes_mean=heroes_mean, label_mean=float(np.nanmean(mixed)), price_mean=float(price.mean()), game_seconds=info.seconds, game_status=info.status)
	print("update: " + ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in metrics.items()))
	checkpoint = out_dir / "model_00001.pt"
	torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "version": 1, "model_kwargs": {}}, checkpoint)
	(out_dir / "metrics.json").write_text(json.dumps({"map": map_name, "template": template, "players": players, **metrics}, indent=1, default=str))
	print(f"saved {checkpoint}")


if __name__ == "__main__":
	main()
