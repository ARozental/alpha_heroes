"""The move scorer, step 1.2 (the user, 2026-11-22 13:19 via e5: "lets build this move scorer from the critic"; "do it
all now"): a head on the policy's state, beside the model as the critic is, that learns what the frozen critic says a
move did, from Nullkiller2's games only ("critic should only learn from NK2 until we play at least passably"), with no
gradient into the critic ("do not backprop on the critic, not now and not in the clean design").

Pairs (nk2_stream.slim(pairs=True), pair_groups): a drawn TURN decision s and the same player's next TURN decision s'.
Version 0 (e5 13:22): same-day pairs only. Version 1: the next-day pairs too (s the player's last TURN decision of its
day, s' its first of the next: slim's game.pair_next), the share in real units (version 0's were the heads' logits:
not comparable).

Targets (the frozen critic at s and at s', its previous-action inputs neutral on both sides, NEUTRAL_LAST: g_last_type,
g_last_index, g_last_changed as a day's first decision has them; g_decisions_today at s's value on both; the rivals'
rows as recorded), 15 a pair, c the share heads' forecast of the share's logit change from the row's day start (real
units: sigmoid x 2 cap - cap), g the growth heads' of the log value over the row's (real log units):
  same day   share_k  = c_k(s') - c_k(s), k = 0..6
             growth_k = [log phi(s') - log phi(s)] + g_k(s') - g_k(s)
  next day   share_0  = real_0(s) - c_0(s);  share_k = real_0(s) + c_(k-1)(s') - c_k(s), k >= 1 (the same calendar day;
             the anchor moved by the real day-d change, real_0 the labels' day 0 of s)
             growth_0 = [real log value at day d's end - log phi(s)] - g_0(s);  growth_k = [log phi(s') - log phi(s)]
             + g_(k-1)(s') - g_k(s)
  end        end_logit(s') - end_logit(s) (each row's own day-start share logit in it)
Each divided by its fixed scale (its sd over the first SCALE_ROWS pairs, then frozen, saved), clipped at +-CLIP.

The scorer (Scorer): for every option, 15 outputs built bottom-up (share_0 then share_k = share_(k-1) + its own
increment, zero-start; the same for growth; the end): a type term from the global token for every type, an entry term
for MOVE (its pair vectors, + the tile's forecasts) and for TRAVEL (its pair vectors). Its inputs are NOT detached: its
loss trains the policy-side modules that feed them, and stops at the frozen set (heads_only.freeze: the critic's body
as copied). Read off model.advantage's input by a forward pre-hook: the policy's forward and outputs unchanged."""
import math

import numpy as np
import torch
from torch import nn

from . import constants as c

DAYS = 7  # (forecast days 0..6, the belly's weighted days at B 3.50)
OUTPUTS = 2 * DAYS + 1  # (share 0..6, growth 0..6, end)
NAMES = tuple(f"share{k}" for k in range(DAYS)) + tuple(f"growth{k}" for k in range(DAYS)) + ("end",)
SCALE_ROWS = 200_000  # (the targets' scales: their sd over the first pairs, then frozen)
CLIP = 5.0
TARGETS_VERSION = 4  # (4: the rule "merit" (e5 for the user, 2026-11-22 23:2x): the day count held at s's on both rows and the previous action hidden, only same-day pairs trained, END served at exactly 0; 0: same-day pairs, the share in the heads' logits; 1: next-day pairs, the share in real units; 2: the scales by pair kind, inverse-variance weights; 3: the target rule neutral_own_today, the day count true on every row (the neutral-input read, 2026-11-22 18:3x). Measured afresh across)


def same_day_next(decisions):
	"""For each decision of a (slimmed) game in its order: the index of the same player's next TURN decision when it is
	that day's next one (today + 1), else -1; -1 for a decision that is not a TURN decision."""
	out = np.full(len(decisions), -1, dtype=np.int64)
	following = {}
	for i in reversed(range(len(decisions))):
		d = decisions[i]
		if d.kind != c.DecisionKind.TURN:
			continue
		j = following.get(d.color)
		if j is not None and decisions[j].day == d.day and decisions[j].today == d.today + 1:
			out[i] = j
		following[d.color] = i
	return out


def game_pairs(game):
	"""The slimmed game's pairs [(s, s')] as indices into game.decisions: nk2_stream.slim's record of each drawn TURN
	decision's true next (game.pair_next), kept where s' is that day's next TURN decision (today + 1) or the first of the
	next day (today 0, day + 1); a game slimmed without it (an older worker's): the same-day pairs alone."""
	ds = game.decisions
	recorded = getattr(game, "pair_next", None)
	if recorded is None:
		nxt = same_day_next(ds)
		return [(int(i), int(nxt[i])) for i in np.flatnonzero(nxt >= 0)]
	out = []
	for a, b in recorded:
		s, t = ds[a], ds[b]
		if s.kind != c.DecisionKind.TURN or t.kind != c.DecisionKind.TURN or s.color != t.color:
			continue
		if (t.day == s.day and t.today == s.today + 1) or (t.day == s.day + 1 and t.today == 0):
			out.append((int(a), int(b)))
	return out


def pair_groups(game, game_id, config, empire, rng=None, pairs=None):
	"""A slimmed NK2 game as the scorer's groups: one a pair (s, s'), its rows [s, s', the rivals' rows of both]
	(privileged_rivals': the critic's inputs), trained 2, with the critic's labels on both (critic_store.game_groups's
	fields: assemble takes them as they are) and "pair" True. Version 0: same-day pairs only."""
	from .critic_store import DAILY_KEYS  # noqa: F401 (the daily keys assemble reads)
	from .labels import daily_offsets, end_labels, end_targets, growth_labels, ladder_targets, share_change_labels
	from .learner import privileged_rivals

	n = len(game.decisions)
	if not n or not game.ledgers:
		return []
	pairs = game_pairs(game) if pairs is None else pairs
	if not pairs:
		return []
	t = share_change_labels(game, empire)
	z, real = growth_labels(game, empire), end_labels(game, empire)
	graded, grown = ladder_targets(game, t, z, {}, {}, config.outcome_share_min)
	days = int(getattr(config, "critic_days", 0) or 0)
	daily_t, daily_z = share_change_labels(game, empire, offsets=daily_offsets(days)), growth_labels(game, empire, offsets=daily_offsets(days))
	ends = end_targets(game, real, {}, 0.0, config.outcome_share_min)
	rivals = privileged_rivals(game, np.ones(n, dtype=bool), 0, empire)
	groups = []
	for i, j in pairs:
		trained = [i, j]
		rival_rows = sorted({int(r) for k in trained for r in rivals["rivals"][k] if r >= 0} - set(trained))
		order = trained + rival_rows
		local = {row: k for k, row in enumerate(order)}
		r = rivals["rivals"][trained]
		groups.append({
			"game": game_id, "day": int(game.decisions[i].day), "rows": [game.decisions[k] for k in order], "trained": 2, "pair": True,
			"targets": np.asarray(graded[trained], np.float32), "growth": np.asarray(grown[trained], np.float32), "end": np.asarray(ends[trained], np.float32),
			"share_logit": np.asarray(rivals["share_logit"][trained], np.float32), "present": np.asarray(rivals["present"][trained], np.float32),
			"rivals": np.where(r >= 0, np.vectorize(lambda x: local.get(int(x), -1))(np.maximum(r, 0)), -1).astype(np.int64),
			"targets_daily": np.asarray(daily_t[trained], np.float32), "growth_daily": np.asarray(daily_z[trained], np.float32),
		})
	return groups


NEUTRAL_LAST = (("g_last_type", -1), ("g_last_index", -1), ("g_last_changed", -1))  # (a day's first decision's values)


def neutral_adjust(today):
	"""pool_states' adjust (rows, inputs) -> inputs: the previous action's inputs at a day's first decision's values on
	every row, g_decisions_today set to `today` [m] (the pair's s value on both of its rows; the rivals' rows their own)."""
	today_t = {}

	def adjust(rows, x):
		x = dict(x)
		for name, value in NEUTRAL_LAST:
			x[name] = torch.full_like(x[name], value)
		dev = x["g_decisions_today"].device
		if dev not in today_t:
			today_t[dev] = torch.as_tensor(today, device=dev)
		x["g_decisions_today"] = today_t[dev][torch.as_tensor(np.asarray(rows), device=dev)].to(x["g_decisions_today"].dtype)
		return x

	return adjust


LAST_INPUTS = ("g_last_type", "g_last_index", "g_last_changed", "g_decisions_today")  # (the previous action's inputs and the day's count)


def carry_adjust(pool, names=LAST_INPUTS):
	"""(rule "carry", e5 for the user, 2026-11-22 18:2x) pool_states' adjust: every row its own recorded previous-action
	inputs, but a same-day pair's s' row s's (LAST_INPUTS copied from s): the action's identity hidden as the neutral
	rule hides it, s exactly as recorded. A next-day pair's s' keeps its own (a day's first decision, truly)."""
	from .records import decode_fields

	train = np.asarray(pool["train"])
	days = np.array([d.day for d in pool["decisions"]])
	rec = decode_fields(pool["decisions"], LAST_INPUTS)
	src = np.arange(len(pool["decisions"]))
	same = days[train[1::2]] == days[train[0::2]]
	src[train[1::2][same]] = train[0::2][same]
	values = {n: np.asarray(rec[n])[src] for n in names}
	cache = {}

	def adjust(rows, x):
		x = dict(x)
		idx = np.asarray(rows)
		for n in names:
			v = torch.as_tensor(values[n][idx], device=x[n].device)
			x[n] = v.to(x[n].dtype).reshape(x[n].shape)
		return x

	return adjust


def pool_today(pool):
	"""[m] each row's g_decisions_today for neutral_adjust: a pair's s' row takes its s row's (its pair's first trained
	row, train[2j] / train[2j + 1]), every other row its own (Decision.today: the TURN decisions earlier that day)."""
	today = np.array([d.today for d in pool["decisions"]], dtype=np.int64)
	train = np.asarray(pool["train"])
	today[train[1::2]] = today[train[0::2]]
	return today


def critic_targets(critic, pool, device, config, rule=None):
	"""The pairs' 15 raw targets [P, OUTPUTS] (float64) and their validity [P, OUTPUTS] from the frozen critic read at
	every row with the previous action's inputs by rule (config.scorer_target_rule unless given): "neutral" (a day's
	first decision's values on every row, the day's count s's), "carry" (carry_adjust: s as recorded, s' given s's) or
	"recorded" (the rows as they are: the action shows, the reading's calibration reference); pool_states with
	pool["adjust"]: eager, no graph, no card cache; no gradient."""
	from .labels import GROWTH_CAP, PHI_FLOOR
	from .train import critic_outputs, pool_states

	pool = dict(pool)
	rule = rule or str(getattr(config, "scorer_target_rule", "neutral") or "neutral")
	if rule in ("neutral", "merit"):  # ("merit": the neutral read (the day count held at s's, the previous action hidden), a there-and-back shuffle summing to 0 and an unchanged state reading 0; train_scorer trains its same-day pairs only)
		pool["adjust"] = neutral_adjust(pool_today(pool))
	elif rule == "neutral_own_today":  # (the previous action's inputs at a first decision's values, every row its own day count: s' its s's + 1)
		pool["adjust"] = neutral_adjust(np.array([d.today for d in pool["decisions"]], dtype=np.int64))
	elif rule == "carry":
		pool["adjust"] = carry_adjust(pool)
	elif rule == "carry_last":  # (the reading's split: only the previous action's three inputs carried, s' keeps its own day's count)
		pool["adjust"] = carry_adjust(pool, LAST_INPUTS[:3])
	elif rule == "carry_today":  # (only the day's count carried: s' keeps its own previous action)
		pool["adjust"] = carry_adjust(pool, LAST_INPUTS[3:])
	elif rule != "recorded":
		raise ValueError(f"scorer_target_rule {rule!r}: neutral, merit, carry or recorded")
	with torch.no_grad():
		t, hidden, phi, _, m, _ = pool_states(critic, pool, device, config, players=True, chunk=int(getattr(config, "critic_take_chunk", 256) or 256))
		out = critic_outputs(critic, hidden, phi, t["rivals"], t["mask"], t["share_logit"].float())
	from .labels import SHARE_CHANGE_CAP

	train_np = np.asarray(pool["train"])
	train = torch.as_tensor(train_np, device=device)
	s, s2 = train[0::2], train[1::2]
	f = torch.sigmoid(out["value_daily_logit"].double()) * 2 * SHARE_CHANGE_CAP - SHARE_CHANGE_CAP  # (the share's change in real units, from the day's start)
	g = torch.sigmoid(out["growth_daily_logit"].double()) * 2 * GROWTH_CAP - GROWTH_CAP  # (the log growth over our value at the row)
	e = out["end_logit"].double()
	lp = phi.double().clamp(min=PHI_FLOOR).log()
	# next day: s the player's last TURN decision of day d, s' its first of d + 1; the same calendar day on both sides
	# (s's k is s''s k - 1), the share's anchor moved by the real day-d change (the change labels count from the row's own
	# day's start), day 0 the real day d (labels), the end as it is (end_logit carries each row's own day-start logit)
	days = np.array([d.day for d in pool["decisions"]])
	nd = torch.as_tensor(days[train_np[1::2]] > days[train_np[0::2]], device=device)
	real0 = torch.as_tensor(np.asarray(pool["targets_daily"])[train_np[0::2], 0], device=device).double() * 2 * SHARE_CHANGE_CAP - SHARE_CHANGE_CAP
	z0 = torch.as_tensor(np.asarray(pool["growth_daily"])[train_np[0::2], 0], device=device).double()
	grow0 = (z0 - lp[s]).clamp(-GROWTH_CAP, GROWTH_CAP)
	share_same = f[s2, :DAYS] - f[s, :DAYS]
	growth_same = (lp[s2] - lp[s]).unsqueeze(1) + g[s2, :DAYS] - g[s, :DAYS]
	share_next = torch.cat([(real0 - f[s, 0]).unsqueeze(1), real0.unsqueeze(1) + f[s2, : DAYS - 1] - f[s, 1:DAYS]], dim=1)
	growth_next = torch.cat([(grow0 - g[s, 0]).unsqueeze(1), (lp[s2] - lp[s]).unsqueeze(1) + g[s2, : DAYS - 1] - g[s, 1:DAYS]], dim=1)
	share = torch.where(nd.unsqueeze(1), share_next, share_same)
	growth = torch.where(nd.unsqueeze(1), growth_next, growth_same)
	end = (e[s2] - e[s]).unsqueeze(1)
	target = torch.cat([share, growth, end], dim=1).cpu().numpy()
	critic_targets.last_dlogphi = (lp[s2] - lp[s]).cpu().numpy()  # (the readings' scale: the real one-step change of log phi alone)
	return target, np.isfinite(target), nd.cpu().numpy()


class Scorer(nn.Module):
	"""For every option, OUTPUTS scores built bottom-up (module doc): increments from the global token (a type term for
	every type), from MOVE's pair vectors (+ the tile's forecasts) and from TRAVEL's; share_k and growth_k the running
	sums of their increments over the days, the end its own. Every weight 0 to start: it predicts 0 until it learns."""

	def __init__(self, dim, pair_dim, fore, army_dim=0, town_dim=0, recruit_dim=0):
		super().__init__()
		from .model_v2 import zero_weight

		self.types = zero_weight(dim, len(c.ActionType) * OUTPUTS)
		self.move, self.travel = zero_weight(pair_dim, OUTPUTS), zero_weight(pair_dim, OUTPUTS)
		self.fore = zero_weight(fore, OUTPUTS) if fore else None
		# (restart 2 (b), e5 for the user 2026-11-22 21:06: entry scores beyond MOVE) ARMY's entries: a term from the
		# policy's army_src (the source holder and stack), one from its army_dst (the destination holder), one an amount;
		# their sum an entry's (A to B and B to A apart: the source's and the destination's terms differ); 0 to start
		self.army_src = zero_weight(army_dim, OUTPUTS) if army_dim else None
		self.army_dst = zero_weight(army_dim, OUTPUTS) if army_dim else None
		self.army_amount = nn.Parameter(torch.zeros(c.N_ARMY_AMOUNTS, OUTPUTS)) if army_dim else None
		# BUILD: a town's token times a building's embedding (the policy's own, detached); RECRUIT: the policy's recruit
		# input (a town and level) + an amount and a target term; HIRE: a town's token times a tavern hero's; 0 to start
		self.build_entry = zero_weight(town_dim, OUTPUTS) if town_dim else None
		self.recruit_entry = zero_weight(recruit_dim, OUTPUTS) if recruit_dim else None
		self.recruit_amount = nn.Parameter(torch.zeros(c.N_RECRUIT_AMOUNTS, OUTPUTS)) if recruit_dim else None
		self.recruit_target = nn.Parameter(torch.zeros(c.N_RECRUIT_TARGETS, OUTPUTS)) if recruit_dim else None
		self.hire_entry = zero_weight(town_dim, OUTPUTS) if town_dim else None

	@staticmethod
	def build(raw):
		"""[.., OUTPUTS] increments -> [.., OUTPUTS] scores: the share's and the growth's running sums over days, the end."""
		return torch.cat([raw[..., :DAYS].cumsum(-1), raw[..., DAYS : 2 * DAYS].cumsum(-1), raw[..., 2 * DAYS :]], dim=-1)

	def army_entries(self, entry):
		"""[B, HD * A * HD * N_ARMY_AMOUNTS, OUTPUTS] raw increments of every ARMY entry (the table's order: from holder,
		slot, to holder, amount), from the tapped army_src [B, HD, A, d] and army_dst [B, HD, d]; None without them."""
		if self.army_src is None or not entry or "army_src" not in entry:
			return None
		src, dst = self.army_src(entry["army_src"].detach()), self.army_dst(entry["army_dst"].detach())  # [B, HD, A, O], [B, HD, O] (detached: the policy's own ARMY heads untouched by the scorer's loss)
		b = src.shape[0]
		full = src[:, :, :, None, None, :] + dst[:, None, None, :, None, :] + self.army_amount[None, None, None, None, :, :]
		return full.reshape(b, -1, OUTPUTS)

	def entries(self, entry):
		"""{type: [B, E, OUTPUTS] raw increments of every entry of its table, in the table's order} for ARMY, BUILD, RECRUIT
		and HIRE, from the tapped inputs (StateTap.entry: detached); a type missing without its inputs."""
		out = {}
		if not entry:
			return out
		army = self.army_entries(entry)
		if army is not None:
			out[int(c.ActionType.ARMY)] = army
		towns = entry.get("towns")
		if self.build_entry is not None and towns is not None and entry.get("building") is not None:
			from .model_v2 import TO

			t = towns[:, :TO].detach()
			out[int(c.ActionType.BUILD)] = self.build_entry(t[:, :, None, :] * entry["building"].detach()[None, None]).reshape(t.shape[0], -1, OUTPUTS)
		if self.recruit_entry is not None and entry.get("recruit_in") is not None:
			r = self.recruit_entry(entry["recruit_in"].detach())  # [B, TO, L, O]
			full = r[:, :, :, None, None, :] + self.recruit_amount[None, None, None, :, None, :] + self.recruit_target[None, None, None, None, :, :]
			out[int(c.ActionType.RECRUIT)] = full.reshape(r.shape[0], -1, OUTPUTS)
		if self.hire_entry is not None and towns is not None and entry.get("tavern") is not None:
			from .model_v2 import TO

			t = towns[:, :TO].detach()
			out[int(c.ActionType.HIRE)] = self.hire_entry(t[:, :, None, :] * entry["tavern"].detach()[:, None, :, :]).reshape(t.shape[0], -1, OUTPUTS)
		return out

	def played(self, state, known, action, index, entry=None):
		"""The played options' OUTPUTS scores [B, OUTPUTS]: the type's term + MOVE's, TRAVEL's or ARMY's entry term at its
		index (entry: the tapped ARMY inputs, StateTap.entry)."""
		from .model import dense
		from .model_v2 import HO, TG, L, W, real_only

		glob = state.glob
		b = glob.shape[0]
		raw = self.types(glob).reshape(b, len(c.ActionType), OUTPUTS).gather(1, action.clamp(0, len(c.ActionType) - 1).view(b, 1, 1).expand(b, 1, OUTPUTS)).squeeze(1)
		if known.n > 0:
			mv = self.move(state.move_pairs)
			if self.fore is not None and hasattr(state, "fore_move"):
				mv = mv + self.fore(state.fore_move)
			move = dense(real_only(mv, known), known.windows, known.n, b).reshape(b, -1, OUTPUTS)
			pick = move.gather(1, index.clamp(0, move.shape[1] - 1).view(b, 1, 1).expand(b, 1, OUTPUTS)).squeeze(1)
			raw = raw + torch.where((action == int(c.ActionType.MOVE)).unsqueeze(1), pick, torch.zeros_like(pick))
		travel = self.travel(state.travel_pairs).reshape(b, -1, OUTPUTS)
		pick = travel.gather(1, index.clamp(0, travel.shape[1] - 1).view(b, 1, 1).expand(b, 1, OUTPUTS)).squeeze(1)
		raw = raw + torch.where((action == int(c.ActionType.TRAVEL)).unsqueeze(1), pick, torch.zeros_like(pick))
		for t, table in self.entries(entry).items():  # (ARMY, BUILD, RECRUIT, HIRE: restart 2 (b))
			pick = table.gather(1, index.clamp(0, table.shape[1] - 1).view(b, 1, 1).expand(b, 1, OUTPUTS)).squeeze(1)
			raw = raw + torch.where((action == t).unsqueeze(1), pick, torch.zeros_like(pick))
		return self.build(raw)


def scorer_for(model):
	"""A Scorer sized for the model (its global token's width, its pair vectors', the MOVE tile forecasts')."""
	from .model_v2 import FORE_FIGHT, FORE_MOVE

	adv = model.advantage
	army, build_q, recruit = getattr(model, "army_src", None), getattr(model, "build_q", None), getattr(model, "recruit_head", None)
	recruit_in = recruit[0].in_features if isinstance(recruit, nn.Sequential) else 0
	return Scorer(adv.types.in_features, adv.move.in_features, FORE_FIGHT + FORE_MOVE if hasattr(adv, "fore") else 0, army.out_features if army is not None else 0,
		build_q.in_features if build_q is not None and hasattr(model, "building") and hasattr(model, "hire_k") else 0, recruit_in)


class StateTap:
	"""model.advantage's input (state, known) at each forward, by a forward pre-hook (the forward itself unchanged)."""

	def __init__(self, model):
		self.state = self.known = None
		self.entry = {}  # (restart 2 (b): the policy's ARMY inputs at this forward: army_src's and army_dst's outputs)
		self.handle = model.advantage.register_forward_pre_hook(self._take)
		self.handles = [getattr(model, n).register_forward_hook(self._keep(n)) for n in ("army_src", "army_dst") if hasattr(model, n)]
		# (BUILD, RECRUIT, HIRE: the inputs of the policy's build_q (our towns' tokens), recruit_head (a town and level's
		# recruit input) and hire_k (the tavern's heroes); the building table the policy's own embedding)
		for module, key in (("build_q", "towns"), ("recruit_head", "recruit_in"), ("hire_k", "tavern")):
			if hasattr(model, module):
				self.handles.append(getattr(model, module).register_forward_pre_hook(self._keep_input(key)))
		self._model = model

	def _keep_input(self, name):
		def hook(module, args):
			self.entry[name] = args[0]
			if name == "towns" and hasattr(self._model, "building"):
				self.entry["building"] = self._model.building.weight

		return hook

	def _take(self, module, args):
		self.state, self.known = args[0], args[1]

	def _keep(self, name):
		def hook(module, args, output):
			self.entry[name] = output

		return hook

	def close(self):
		self.handle.remove()
		for h in self.handles:
			h.remove()


class Scales:
	"""The targets' fixed scales (e5 for the user, 2026-11-22 14:14: inverse-variance weighting by pair kind): running
	sums until SCALE_ROWS pairs, then frozen (saved in the checkpoint), of every output's sd pooled (the predictions'
	common unit) and apart for each pair kind (0 same day, 1 next day: a whole night in it). A row's target is clipped at
	+-CLIP of its kind's sd, put in the common unit, and its squared error weighted by (pooled sd / its kind's sd)^2,
	so each kind pulls equally a row; the training means (the readings' no-skill) per kind, in the common unit."""

	def __init__(self, state=None):
		state = state or {}
		z = lambda key, shape: np.asarray(state.get(key, np.zeros(shape)), dtype=np.float64)  # noqa: E731
		self.n, self.s, self.ss = z("n", OUTPUTS), z("s", OUTPUTS), z("ss", OUTPUTS)
		self.kn, self.ks, self.kss = z("kn", (2, OUTPUTS)), z("ks", (2, OUTPUTS)), z("kss", (2, OUTPUTS))
		self.frozen = state.get("frozen")
		self.frozen_kind = state.get("frozen_kind")
		self.mean_n, self.mean_s = z("mean_n", (2, OUTPUTS)), z("mean_s", (2, OUTPUTS))

	def observe(self, target, valid, kind):
		if self.frozen is not None:
			return
		x = np.where(valid, target, 0.0)
		self.n += valid.sum(0)
		self.s += x.sum(0)
		self.ss += (x**2).sum(0)
		for k in (0, 1):
			sel = kind == k
			self.kn[k] += valid[sel].sum(0)
			self.ks[k] += x[sel].sum(0)
			self.kss[k] += (x[sel] ** 2).sum(0)
		if self.n.min() >= SCALE_ROWS:
			self.frozen, self.frozen_kind = self.sd().tolist(), self.kind_sd().tolist()

	@staticmethod
	def _sd(n, s, ss):
		mean = s / np.maximum(n, 1)
		return np.sqrt(np.maximum(ss / np.maximum(n, 1) - mean**2, 1e-12))

	def sd(self):
		return self._sd(self.n, self.s, self.ss)

	def kind_sd(self):
		"""[2, OUTPUTS]; a kind with no row yet takes the pooled sd."""
		out = self._sd(self.kn, self.ks, self.kss)
		return np.where(self.kn > 1, out, self.sd()[None, :])

	def scale(self):
		return np.asarray(self.frozen, dtype=np.float64) if self.frozen is not None else self.sd()

	def kind_scale(self):
		return np.asarray(self.frozen_kind, dtype=np.float64) if self.frozen_kind is not None else self.kind_sd()

	def scaled(self, target, valid, kind):
		"""(the targets in the common unit [N, OUTPUTS], each element's weight [N, OUTPUTS]: 0 where invalid)."""
		c, ks = self.scale(), self.kind_scale()[np.asarray(kind, dtype=np.int64)]
		t = np.where(valid, np.clip(target / ks, -CLIP, CLIP) * ks / c, 0.0)
		w = np.where(valid, (c / ks) ** 2, 0.0)
		return t, w

	def note_mean(self, scaled, valid, kind):
		for k in (0, 1):
			sel = kind == k
			self.mean_n[k] += valid[sel].sum(0)
			self.mean_s[k] += np.where(valid[sel], scaled[sel], 0.0).sum(0)

	def mean(self):
		"""[2, OUTPUTS]: each kind's training mean in the common unit."""
		return self.mean_s / np.maximum(self.mean_n, 1)

	def state(self):
		return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in (("n", self.n), ("s", self.s), ("ss", self.ss), ("kn", self.kn), ("ks", self.ks), ("kss", self.kss),
			("frozen", self.frozen), ("frozen_kind", self.frozen_kind), ("mean_n", self.mean_n), ("mean_s", self.mean_s))}


def s_rows_inputs(decisions, device):
	"""The model's inputs for these decisions on the device (the wire, converted there, on CUDA; numpy's decode else)."""
	from .records import decode_inputs
	from .train import converts_on_device, inputs_on_device, wire_for

	if converts_on_device(device):  # (the pinned bytes to the card first, converted there: pool_states' _prefetched does the same)
		return inputs_on_device(wire_for(decisions, device).to(device, non_blocking=True))
	return {k: torch.from_numpy(v).to(device) for k, v in decode_inputs(decisions).items()}


class Optimizers:
	"""Several optimizers stepped as one (train_scorer's zero_grad and step): the scorer's and the trained set's as before,
	the entry heads' their own (restart 2 (b): a saved state of the first loads as it is). None entries skipped."""

	def __init__(self, *optimizers):
		self.optimizers = [o for o in optimizers if o is not None]

	def zero_grad(self, set_to_none=True):
		for o in self.optimizers:
			o.zero_grad(set_to_none=set_to_none)

	def step(self):
		for o in self.optimizers:
			o.step()


def predict(model, scorer, tap, decisions, device, chunk, grad=False, decode=None):
	"""The scorer's played-option outputs [N, OUTPUTS] for these decisions (the policy's forward, its state tapped).
	decode: decisions -> the model's inputs on the device (a test's own; else s_rows_inputs)."""
	decode = decode or (lambda ds: s_rows_inputs(ds, device))  # noqa: E731
	outs = []
	choice = lambda ds: (torch.tensor([d.action_type for d in ds], device=device), torch.tensor([d.index for d in ds], device=device))  # noqa: E731
	for s in range(0, len(decisions), chunk):
		ds = decisions[s : s + chunk]
		with torch.set_grad_enabled(grad):
			model(decode(ds))
			action, index = choice(ds)
			outs.append(scorer.played(tap.state, tap.known, action, index, getattr(tap, "entry", None)))
	return torch.cat(outs) if outs else torch.zeros(0, OUTPUTS, device=device)


KINDS = ("sameday", "nextday")


def _kind_ratios(pred, y, valid, mean):
	"""One pair kind's rows: per output mse(pred) over mse(the training mean) and over mse(0), mae(pred) over mae(the
	mean); nan with fewer than 2 rows."""
	out = {}
	for k, name in enumerate(NAMES):
		ok = valid[:, k]
		if ok.sum() < 2:
			out[name] = out["zero_" + name] = out["mae_" + name] = float("nan")
			continue
		t, p = y[ok, k], pred[ok, k]
		err = float(((p - t) ** 2).mean())
		base, zero, base_a = float(((t - mean[k]) ** 2).mean()), float((t**2).mean()), float(np.abs(t - mean[k]).mean())
		out[name] = err / base if base > 1e-12 else float("nan")
		out["zero_" + name] = err / zero if zero > 1e-12 else float("nan")
		out["mae_" + name] = float(np.abs(p - t).mean()) / base_a if base_a > 1e-12 else float("nan")
	with np.errstate(all="ignore"):
		for tag, pre in (("unexplained", ""), ("zero", "zero_"), ("mae", "mae_")):
			out[tag] = float(np.nanmean([out[pre + n] for n in NAMES]))
		out["share"] = float(np.nanmean([out[n] for n in NAMES[:DAYS]]))
		out["growth"] = float(np.nanmean([out[n] for n in NAMES[DAYS : 2 * DAYS]]))
	return out


def ratios(pred, scaled, valid, mean, kind, types=None, games=None, boot=0):
	"""The readings (1 no skill, 0 perfect), each pair kind apart (e5 2026-11-22: a pooled ratio is mostly the night's
	noise): <kind>_<output>, <kind>_unexplained (against the kind's training mean), <kind>_zero (against predicting 0),
	<kind>_mae; the headline "unexplained" and each output's plain name the two kinds' mean; "share", "growth", "end",
	"mae" alike; with types the headline on MOVE / TRAVEL / the others apart; with games and boot, the headline's SE
	over a bootstrap of the games (unexplained_se)."""
	kind = np.asarray(kind, dtype=np.int64)
	out = {}
	per = []
	for k, label in enumerate(KINDS):
		sel = kind == k
		r = _kind_ratios(pred[sel], scaled[sel], valid[sel], mean[k]) if sel.sum() >= 2 else {}
		per.append(r)
		for key, v in r.items():
			out[f"{label}_{key}"] = v
	with np.errstate(all="ignore"):
		for key in ("unexplained", "zero", "mae", "share", "growth", *NAMES):
			vals = [r.get(key, float("nan")) for r in per]
			out[key] = float(np.nanmean(vals)) if any(v == v for v in vals) else float("nan")
	if types is not None:
		for label, sel in (("move", types == int(c.ActionType.MOVE)), ("travel", types == int(c.ActionType.TRAVEL)), ("army", types == int(c.ActionType.ARMY)), ("other", (types != int(c.ActionType.MOVE)) & (types != int(c.ActionType.TRAVEL)))):
			if sel.sum() >= 4:
				out["unexplained_" + label] = ratios(pred[sel], scaled[sel], valid[sel], mean, kind[sel])["unexplained"]
	if games is not None and boot > 0 and len(set(games)) > 1:
		ids = np.unique(games, return_inverse=True)[1]
		groups = [np.flatnonzero(ids == g) for g in range(ids.max() + 1)]
		rng = np.random.default_rng(0)
		draws = []
		for _ in range(boot):
			rows = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
			draws.append(ratios(pred[rows], scaled[rows], valid[rows], mean, kind[rows])["unexplained"])
		out["unexplained_se"] = float(np.nanstd(draws))
	return out


def target_stats(target, valid, kind):
	"""Per pair kind and output: the raw targets' mean, its SE and sd ({kind: {output: (mean, se, sd)}})."""
	out = {}
	for k, label in enumerate(KINDS):
		sel = np.asarray(kind) == k
		row = {}
		for j, name in enumerate(NAMES):
			x = target[sel, j][valid[sel, j]]
			row[name] = (float(x.mean()), float(x.std() / np.sqrt(len(x))), float(x.std())) if len(x) > 1 else (float("nan"),) * 3
		out[label] = row
	return out


def pair_decisions(pool):
	"""The pool's pairs' s decisions in order (train[0::2])."""
	train = np.asarray(pool["train"])
	return [pool["decisions"][i] for i in train[0::2]]


def train_scorer(model, scorer, tap, optimizer, pool, heldout, scales, critic, config, device, decode=None, ema=None, own_kinds=None):
	"""One update: the pool's pairs' targets from the frozen critic, the fresh reading before the steps, the scales
	(until frozen) and the training mean, the steps (MSE over the 15 scaled outputs on the played option, a minibatch of
	config.critic_batch pairs, config.scorer_passes passes), the held-out reading after. heldout: {"decisions",
	"scaled", "valid"} (made once). Returns the metrics."""
	import time

	started = time.time()
	target, valid, next_day = critic_targets(critic, pool, device, config)
	if merit_rule(config):  # (the overnight pairs read for the record (scorer_merit_overnight), never trained or scaled)
		valid = valid & ~next_day[:, None]
	kind = next_day.astype(np.int64)
	scales.observe(target, valid, kind)
	scaled, weight = scales.scaled(target, valid, kind)
	decisions = pair_decisions(pool)
	chunk = int(getattr(config, "critic_take_chunk", 256) or 256)
	dlp = getattr(critic_targets, "last_dlogphi", np.zeros(0))
	sd_now = scales.scale()
	quiet = (np.abs(np.where(valid, target, 0.0)) < 0.1 * scales.kind_scale()[kind]).all(axis=1) if len(target) else np.zeros(0, bool)  # (every target within 0.1 of its kind's sd of 0: a move after which nothing happened)
	metrics = {"scorer_pairs": len(decisions), "scorer_next_day_share": float(np.mean(next_day)) if len(next_day) else float("nan"),
		"scorer_dlogphi_sd": float(np.std(dlp)) if len(dlp) else float("nan"), "scorer_quiet_share": float(quiet.mean()) if len(quiet) else float("nan"), "scorer_target_sd": dict(zip(NAMES, np.where(valid, target, np.nan).std(0, where=valid).tolist())) if len(decisions) else {}}
	targets_s = time.time()
	model.eval()
	pred = predict(model, scorer, tap, decisions, device, chunk, decode=decode).double().cpu().numpy()
	types = np.array([d.action_type for d in decisions])
	fresh = ratios(pred, scaled, valid, scales.mean(), kind, types)
	scales.note_mean(scaled, valid, kind)
	metrics["scorer_target_stats"] = target_stats(target, valid, kind)
	fresh_s = time.time()
	y = torch.as_tensor(scaled, device=device, dtype=torch.float32)
	w = torch.as_tensor(weight, device=device, dtype=torch.float32)  # (0 where invalid; else (pooled sd / the kind's sd)^2)
	# (e5 for the user, 2026-11-22 22:1x) the own steps (the pool's last len(own_kinds) pairs) weighted so they carry
	# L = min(0.25, 5 x their share of the rows) of the loss (from this update's pre-step per-row losses), a per-row weight
	# capped at 5; the realized share measured over the steps
	P = len(decisions)
	own_n = len(own_kinds) if own_kinds is not None else 0
	own_mask = np.zeros(P, dtype=bool)
	if own_n:
		own_mask[P - own_n :] = True
	row_loss = (np.where(valid, (pred - scaled) ** 2, 0.0) * weight).sum(1) if P else np.zeros(0)
	own_weight = 1.0
	if own_n and own_n < P:
		share = own_n / P
		L = min(0.25, 5 * share)
		o, n_ = float(row_loss[own_mask].sum()), float(row_loss[~own_mask].sum())
		if o > 0:
			own_weight = min(5.0, (L / (1 - L)) * n_ / o)
		metrics["scorer_own_rows"], metrics["scorer_own_target_share"] = own_n, L
	rw = torch.ones(P, device=device, dtype=torch.float32)
	if own_n:
		rw[torch.as_tensor(np.flatnonzero(own_mask), device=device)] = float(own_weight)
	metrics["scorer_own_weight"] = float(own_weight)
	if len(decisions):  # (the readings for the merit rule: the mean same-day mix target by type, NK2's rows and the own D rows apart, raw units)
		mw_all = mix_weights(torch.as_tensor(np.array([d.day for d in decisions])), torch.full((len(decisions),), 36)).double().numpy()
		mix_all = (np.where(np.isfinite(target), target, 0.0) * mw_all).sum(1)
		own_d = np.zeros(P, dtype=bool)
		if own_n:
			own_d[np.flatnonzero(own_mask)[np.array(list(own_kinds)) == "D"]] = True
		by = {}
		for lab, sel in (("nk2", ~own_mask & ~next_day), ("own_D", own_d & ~next_day)):
			by[lab] = {c.ActionType(int(t)).name: (float(mix_all[sel & (types == t)].mean()), int((sel & (types == t)).sum())) for t in np.unique(types[sel]) if t >= 0 and (sel & (types == t)).sum() >= 20}
		metrics["scorer_merit_by_type"] = by
		metrics["scorer_merit_overnight"] = (float(mix_all[next_day].mean()) if next_day.any() else float("nan"), int(next_day.sum()))
	if own_n:  # (the scorer's predicted score for the ARMY moves it plays on D days against the critic's verdict on them, raw mix units)
		kinds = np.array(list(own_kinds))
		army_d = np.flatnonzero(own_mask)[(kinds == "D") & (types[own_mask] == int(c.ActionType.ARMY))]
		if len(army_d):
			cs = scales.scale()
			day = torch.as_tensor(np.array([decisions[i].day for i in army_d]))
			side = torch.full((len(army_d),), 36)
			mw = mix_weights(day, side).double().numpy()
			metrics["scorer_d_army"] = (float((pred[army_d] * cs * mw).sum(1).mean()), float((np.where(valid[army_d], target[army_d], 0.0) * mw).sum(1).mean()), int(len(army_d)))
	own_loss_sum, all_loss_sum = 0.0, 0.0
	batch = int(getattr(config, "critic_batch", 256) or 256)
	micro = int(getattr(config, "scorer_micro", 64) or 64)
	losses, steps = [], 0
	for _ in range(int(getattr(config, "scorer_passes", 1) or 1)):
		order = np.random.permutation(len(decisions))
		for s in range(0, len(order), batch):
			rows = order[s : s + batch]
			optimizer.zero_grad(set_to_none=True)
			total = 0.0
			for m0 in range(0, len(rows), micro):  # (each micro-chunk's backward at once: one chunk's graph held at a time)
				part = rows[m0 : m0 + micro]
				out = predict(model, scorer, tap, [decisions[i] for i in part], device, micro, grad=True, decode=decode)
				idx = torch.as_tensor(part, device=device)
				per = (((out.float() - y[idx]) ** 2) * w[idx]).sum(1) * rw[idx]
				loss = per.sum() / len(rows)
				loss.backward()
				total += float(loss.detach())
				if own_n:
					pm = torch.as_tensor(own_mask[part], device=device)
					own_loss_sum += float(per.detach()[pm].sum())
					all_loss_sum += float(per.detach().sum())
			optimizer.step()
			if ema is not None:
				ema.update()
			losses.append(total)
			steps += 1
	steps_s = time.time()
	held = {}
	if heldout is not None and len(heldout["decisions"]):
		hp = predict(model, scorer, tap, heldout["decisions"], device, chunk, decode=decode).double().cpu().numpy()
		hkind = heldout["next_day"].astype(np.int64)
		held = ratios(hp, scales.scaled(heldout["target"], heldout["valid"], hkind)[0], heldout["valid"], scales.mean(), hkind, np.array([d.action_type for d in heldout["decisions"]]), games=heldout.get("games"), boot=int(getattr(config, "scorer_boot", 100) or 0))
	if own_n:
		metrics["scorer_own_loss_share"] = own_loss_sum / all_loss_sum if all_loss_sum > 0 else float("nan")
	metrics.update(scorer_loss=float(np.mean(losses)) if losses else float("nan"), scorer_steps=steps, scorer_fresh=fresh, scorer_heldout=held,
		scorer_scales_frozen=scales.frozen is not None, scorer_scale=dict(zip(NAMES, scales.scale().tolist())),
		scorer_seconds={"targets": targets_s - started, "fresh": fresh_s - targets_s, "steps": steps_s - fresh_s, "heldout": time.time() - steps_s})
	return metrics


def heldout_set(critic, groups, scales, config, device, decode=None):
	"""The fixed held-out pairs' decisions and raw targets, made once (scaled at each reading by the scales then)."""
	from .critic_store import assemble

	pool = assemble(groups, rng=np.random.default_rng(0))
	if pool is None:
		return None
	if decode is not None:
		pool["decode"] = decode
	target, valid, next_day = critic_targets(critic, pool, device, config)
	train = np.asarray(pool["train"])
	return {"decisions": pair_decisions(pool), "target": target, "valid": valid, "next_day": next_day, "games": np.asarray(pool["games"], dtype=object)[train[0::2]].astype(str)}


def trained_set(model, scorer, tap, decisions, device, decode=None):
	"""The policy's tensors the scorer's loss reaches (a backward on these decisions: .grad not None), besides the
	scorer's own; the frozen set's must stay None (asserted by the caller)."""
	model.zero_grad(set_to_none=True)
	scorer.zero_grad(set_to_none=True)
	out = predict(model, scorer, tap, decisions, device, len(decisions), grad=True, decode=decode)
	(out.float() ** 2).sum().backward()
	# (zero-start weights give zero, not None, gradients: the reach is the graph's, the size is not)
	names = [n for n, p in model.named_parameters() if p.grad is not None]
	model.zero_grad(set_to_none=True)
	scorer.zero_grad(set_to_none=True)
	return names


def critic_hash(critic):
	"""The critic's hash as the restarts' gate F reads it: sha256[:16] over its floating tensors' names and raw bytes."""
	import hashlib

	h = hashlib.sha256()
	state = critic.state_dict()
	for k in sorted(state):
		v = state[k]
		if torch.is_tensor(v) and v.is_floating_point():
			h.update(k.encode())
			h.update(v.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
	return h.hexdigest()[:16]


def finite(x):
	return x == x and not math.isinf(x)


# ---- phase 2: the scorer's top option, served (e5 for the user, 2026-11-22 14:14) ----

ARM_FLAGS = {"S": 256, "R": 512, "N": 1024, "D": 2048, "M": 4096, "E": 8192}  # (AlphaMapAI.h RECORD_ARM_*: the measurement arm a record played; D, M the day kinds, every TURN decision of a player's day)
ALLOWED_MIN_ROWS = 500  # (a type in the argmax only with this many NK2 pairs trained on: TRAVEL and the unseen types out)
END_SHARE = 0.10  # (the belly credit's end share)


def mix_weights(day, side, belly=3.5):
	"""[B, OUTPUTS] the critic's own mix of the 15 outputs (raw units) at each row's day: Poisson(k; belly) over days
	0..6 (belly_weights'), each on w(day) x share_k + (1 - w(day)) x growth_k (train.share_weight: 0.1 + 0.03 a day at a
	36-tile side), the end at END_SHARE."""
	from .belly import belly_weights

	p = torch.as_tensor(belly_weights(belly, 28, END_SHARE)[0][:DAYS], dtype=torch.float32, device=day.device)
	w = (0.1 + 0.03 * day.float() * (36.0 / side.float().clamp(min=1.0))).clamp(0.0, 1.0).unsqueeze(1)
	return torch.cat([w * p, (1 - w) * p, torch.full_like(w, END_SHARE)], dim=1)


ENTRY_TABLES = ((int(c.ActionType.MOVE), "move_logp"), (int(c.ActionType.ARMY), "army_logp"))  # (the types whose entries the scorer scores; restart 2 (b): ARMY beside MOVE)
TIE_BREAK = 1e-6  # (an argmax among entries the scorer cannot tell apart, its heads still 0: the policy's own prior decides)


def merit_rule(config):
	"""The targets' rule is "merit": overnight pairs untrained, END served at 0."""
	return str(getattr(config, "scorer_target_rule", "") or "") == "merit"


def served_parts(policy, scorer, tap, x, scale, allowed, end_zero=False):
	"""The scorer's scores at these inputs, as served: (the policy's outputs, each type's score [B, T] by the critic's mix
	(raw units: scale), legal-and-allowed [B, T], {type: (its entries' own scores [B, E] (without the type's), its legal
	entries [B, E], the policy's output key)} for MOVE and ARMY when allowed). The policy's forward runs once; the tap gives
	the scorer its state and the ARMY inputs."""
	from .model import dense
	from .model_v2 import real_only

	out = dict(policy(x))
	state, known = tap.state, tap.known
	glob = state.glob
	b, T = glob.shape[0], len(c.ActionType)
	mixw = mix_weights(x["g_day"], x["g_map"][:, 0]).to(glob.dtype) * scale.to(glob.dtype)  # (the outputs' common unit back to raw)
	types = Scorer.build(scorer.types(glob).reshape(b, T, OUTPUTS))
	type_score = (types * mixw.unsqueeze(1)).sum(-1)  # [B, T]
	if end_zero:  # (the merit rule: END the reference "do nothing more today", its score exactly 0 and always scored; the argmax ends the day when no legal option's predicted mix is positive)
		end = int(c.ActionType.END)
		type_score = type_score.clone()
		type_score[:, end] = 0.0
		allowed = allowed.clone()
		allowed[end] = True
	legal = torch.isfinite(out["type_logp"]) & allowed.unsqueeze(0)
	tables = {}
	mv_t = int(c.ActionType.MOVE)
	if known.n > 0 and bool(allowed[mv_t]):
		mv = scorer.move(state.move_pairs)
		if scorer.fore is not None and hasattr(state, "fore_move"):
			mv = mv + scorer.fore(state.fore_move)
		entries = Scorer.build(dense(real_only(mv, known), known.windows, known.n, b).reshape(b, -1, OUTPUTS))
		tables[mv_t] = ((entries * mixw.unsqueeze(1)).sum(-1), torch.isfinite(out["move_logp"].reshape(b, -1)), "move_logp")
	keys = {int(c.ActionType.ARMY): "army_logp", int(c.ActionType.BUILD): "build_logp", int(c.ActionType.RECRUIT): "recruit_logp", int(c.ActionType.HIRE): "hire_logp"}
	for t, raw in scorer.entries(getattr(tap, "entry", None)).items():
		key = keys[t]
		if bool(allowed[t]) and key in out and raw.shape[1] == out[key].reshape(b, -1).shape[1]:
			tables[t] = ((Scorer.build(raw) * mixw.unsqueeze(1)).sum(-1), torch.isfinite(out[key].reshape(b, -1)), key)
	return out, type_score, legal, tables


def move_entry_logits(out, tables, gain):
	"""(scorer_tilt "move_entries", e5 for the user 2026-11-23 01:2x) the sampled policy's tables: the TYPE the prior's,
	untouched (no scorer term on any type, END included); MOVE's entries the prior's + gain x the scorer's entry mix score
	(centred under the prior: a constant, no change to the softmax); every other table the policy's own. Returns
	(type_logp, {"move_logp": its new table} or {})."""
	new_tables = {}
	mv = int(c.ActionType.MOVE)
	if gain > 0 and mv in tables:
		es, el, key = tables[mv]
		b = out[key].shape[0]
		table = out[key].reshape(b, -1)
		p_e = torch.softmax(torch.where(el, table, torch.full_like(table, float("-inf"))), dim=1).nan_to_num(0.0)
		e0 = torch.where(el, es, torch.zeros_like(es))
		centred = e0 - (p_e * e0).sum(1, keepdim=True)
		new_e = torch.where(el, table + gain * centred, torch.full_like(table, float("-inf")))
		new_tables[key] = torch.where(el.any(1, keepdim=True), torch.log_softmax(new_e, dim=1), table).reshape(out[key].shape)
	return out["type_logp"], new_tables


def move_entry_entropy(out, tables, gain):
	"""(the phase line) the MOVE table's mean entropy over the rows with two or more legal entries: (the prior's, at gain)."""
	mv = int(c.ActionType.MOVE)
	if mv not in tables:
		return float("nan"), float("nan")
	es, el, key = tables[mv]
	rows = el.sum(1) >= 2
	if not bool(rows.any()):
		return float("nan"), float("nan")
	b = out[key].shape[0]

	def ent(logp):
		lp = logp.reshape(b, -1)[rows]
		pr = lp.exp()
		return float(torch.where(el[rows], -pr * lp, torch.zeros_like(lp)).sum(1).mean())

	prior = torch.log_softmax(torch.where(el, out[key].reshape(b, -1), torch.full_like(es, float("-inf"))), dim=1)
	_, new = move_entry_logits(out, tables, gain)
	return ent(prior), ent(new.get(key, prior))


def sampled_logits(out, type_score, legal, tables, gain):
	"""(phase 2.1's restart 2, e5 for the user 2026-11-22 21:06) the served tables from the scorer's scores. gain 0: the
	argmax (one-hot at the top legal allowed option; within a scored table its best entry, ties broken by the policy's
	prior; a row with none allowed the policy's as it is). gain g > 0: a sampled policy, each table the policy's prior plus
	g x the scorer's mix score centred under that prior (types: an allowed legal type its score less the prior-weighted
	mean over the allowed legal ones, a legal type the scorer does not score 0; a scored table's entries the same within it,
	its type's score the new entries' expected score), every legal option finite: the client samples it. Returns (type_logp,
	{output key: its new table}) in the policy's shapes."""
	prior_t = out["type_logp"]
	b = prior_t.shape[0]
	neg = lambda t: torch.full_like(t, float("-inf"))  # noqa: E731
	new_tables = {}
	if gain <= 0:
		cand = torch.where(legal, type_score, neg(type_score))
		best = {}
		for t, (es, el, key) in tables.items():
			table = out[key].reshape(b, -1)
			tie = torch.where(el, table, torch.zeros_like(table)) * TIE_BREAK
			v = torch.where(el, type_score[:, t : t + 1] + es + tie, neg(es))
			best_val, best_entry = v.max(dim=1)
			cand[:, t] = torch.where(legal[:, t], best_val, neg(best_val))
			best[t] = best_entry
		top_val, top = cand.max(dim=1)
		chosen = torch.isfinite(top_val)
		onehot = neg(prior_t).scatter(1, top.unsqueeze(1), 0.0)
		type_logp = torch.where(chosen.unsqueeze(1), onehot, prior_t)
		for t, (es, el, key) in tables.items():
			table = out[key].reshape(b, -1)
			hot = neg(table).scatter(1, best[t].unsqueeze(1), 0.0)
			use = chosen & (top == t)
			if t != int(c.ActionType.MOVE):  # (a table the scorer cannot yet tell apart, its entries' scores all equal: the policy's own, as before its heads)
				spread = torch.where(el, es, neg(es)).amax(1) - torch.where(el, es, torch.full_like(es, float("inf"))).amin(1)
				use = use & (spread > 1e-12)
			new_tables[key] = torch.where(use.unsqueeze(1), hot, table).reshape(out[key].shape)
		return type_logp, new_tables
	score = type_score.clone()
	for t, (es, el, key) in tables.items():  # (a table's entries first: their new distribution, then its type's score their expectation)
		table = out[key].reshape(b, -1)
		p_e = torch.softmax(torch.where(el, table, neg(table)), dim=1).nan_to_num(0.0)
		e0 = torch.where(el, es, torch.zeros_like(es))
		centred_e = e0 - (p_e * e0).sum(1, keepdim=True)
		new_e = torch.where(el, table + gain * centred_e, neg(table))
		new_tables[key] = torch.log_softmax(new_e, dim=1).reshape(out[key].shape)
		q_e = torch.softmax(new_e, dim=1).nan_to_num(0.0)
		score[:, t] = type_score[:, t] + (q_e * e0).sum(1)
	finite = torch.isfinite(prior_t)
	p_t = torch.softmax(prior_t, dim=1).nan_to_num(0.0) * legal
	s_t = torch.where(legal, score, torch.zeros_like(score))
	mean = (p_t * s_t).sum(1, keepdim=True) / p_t.sum(1, keepdim=True).clamp(min=1e-12)
	centred = torch.where(legal, s_t - mean, torch.zeros_like(s_t))
	type_logp = torch.where(finite, torch.log_softmax(torch.where(finite, prior_t + gain * centred, neg(prior_t)), dim=1), prior_t)
	return type_logp, new_tables


def end_margins(out, type_score, legal, tables):
	"""[N] the argmax's top option's score less END's (types and the scored tables' best entries, as sampled_logits' gain 0),
	on the rows where END is legal-and-allowed and not the top; and [N] bool those rows."""
	neg = lambda t: torch.full_like(t, float("-inf"))  # noqa: E731
	cand = torch.where(legal, type_score, neg(type_score))
	for t, (es, el, key) in tables.items():
		v = torch.where(el, type_score[:, t : t + 1] + es, neg(es))
		cand[:, t] = torch.where(legal[:, t], v.max(dim=1).values, neg(type_score[:, t]))
	top_val, top = cand.max(dim=1)
	end = int(c.ActionType.END)
	ok = torch.isfinite(cand[:, end]) & (top != end)
	return (top_val - cand[:, end]), ok


def served_entropy(out, type_score, legal, tables, gain, scope="all"):
	"""[B] the served policy's entropy at gain: the type's, plus each scored table's type share times its entries' (the
	other tables are the policy's own at every gain)."""
	type_logp, new_tables = sampled_logits(out, type_score, legal, tables, gain)
	p = torch.exp(type_logp).nan_to_num(0.0)
	ent = lambda lp: -(torch.exp(lp).nan_to_num(0.0) * torch.where(torch.isfinite(lp), lp, torch.zeros_like(lp))).sum(1)  # noqa: E731
	h = ent(type_logp)
	if scope == "types":  # (the type's choice alone: the gain's hold on which kind of move, the loop's)
		return h
	for t, (es, el, key) in tables.items():  # (a table's entries counted where the scorer tells them apart: the gain acts there; a table still all ties is the policy's, out of the gain's reach)
		lm = new_tables[key].reshape(new_tables[key].shape[0], -1)
		spread = torch.where(el, es, torch.full_like(es, float("-inf"))).amax(1) - torch.where(el, es, torch.full_like(es, float("inf"))).amin(1)
		h = h + p[:, t] * ent(lm) * (spread > 1e-12)
	return h


def gain_for_entropy(parts, target=2.0, low=0.0, high=1e5, steps=40, scope="all"):
	"""(phase 2.1's restart 2) the gain g at which the served policy's mean entropy over these rows is target (bisection on
	log g; the entropy falls as g grows); low when even g ~ 0 is under target, high when even high is over it."""
	with torch.no_grad():
		h0 = float(served_entropy(*parts, 1e-6, scope=scope).mean())
		if h0 <= target:
			return max(low, 1e-6)  # (the prior already as sharp: the sampled prior, never the argmax (gain 0))
		if float(served_entropy(*parts, high, scope=scope).mean()) >= target:
			return high
		lo, hi = 1e-6, high
		for _ in range(steps):
			mid = (lo * hi) ** 0.5
			if float(served_entropy(*parts, mid, scope=scope).mean()) > target:
				lo = mid
			else:
				hi = mid
		return (lo * hi) ** 0.5


class ScorerServed(nn.Module):
	"""The inference server's "scorer" model (phase 2's arm S; phase 2.1's S-days): the policy's forward, then its type and
	MOVE tables from the scorer's scores by the critic's mix (served_parts, sampled_logits): the argmax at gain 0 (a
	buffer: the S arm's reading), the sampled policy at gain > 0 (the learner sets it: the entropy on the update's
	own-step rows at config.scorer_entropy). Among the allowed types (a buffer: the learner's count of NK2 pairs a type)
	and MOVE's entries; every other output the policy's (its memory, its phi)."""

	def __init__(self, policy):
		super().__init__()
		self.policy = policy
		self.scorer = scorer_for(policy)
		self.register_buffer("scale", torch.ones(OUTPUTS))
		self.register_buffer("allowed", torch.zeros(len(c.ActionType), dtype=torch.bool))
		self.register_buffer("gain", torch.zeros(()))
		self.register_buffer("end_zero", torch.zeros((), dtype=torch.bool))  # (the merit rule: END served at 0)
		for name in SWITCHES:  # (the start-policy switches this served name carries: the policy's features.<name>_on)
			self.register_buffer(name, torch.zeros((), dtype=torch.bool))
		self.register_buffer("tilt", torch.zeros((), dtype=torch.long))  # (0: the tilt on types and every scored table; 1: "move_entries", the prior's type and MOVE's entries tilted only, at gain > 0)
		self._tap = StateTap(policy)

	def forward(self, x):
		features = getattr(self.policy, "features", None)
		if features is not None:
			for name in SWITCHES:
				setattr(features, f"{name}_on", bool(getattr(self, name)))
		out, type_score, legal, tables = served_parts(self.policy, self.scorer, self._tap, x, self.scale, self.allowed, bool(self.end_zero))
		if int(self.tilt) == 1 and float(self.gain) > 0:
			type_logp, new_tables = move_entry_logits(out, tables, float(self.gain))
		else:
			type_logp, new_tables = sampled_logits(out, type_score, legal, tables, float(self.gain))
		out["type_logp"] = type_logp
		out.update(new_tables)
		return out


def served_build(model_kwargs):
	"""The inference server's builder for a "scorer" name (battle_model.inference: the campaign family's)."""
	from .model import build_model

	return ScorerServed(build_model(model_kwargs))


TILTS = {"types": 0, "move_entries": 1}
# The start-policy switches a served name carries (each the policy's features.<name>_on; off: the forward as before, bit for
# bit): recruit_offer, move_plain_group, travel_other_group (restarts 7-9); batch 1 (e5 for the user, 2026-11-23): army_group,
# fight_group, recruit_same, army_return, cast_bias, charge_ratio
# The start-policy presets (config.prior_preset): every served name the stage serves carries one, so no line plays the bare
# prior by accident. "h5" (e5 for the user, 2026-11-23 11:5x): the eval-only line's adopted base (H3 with ARMY as in X)
PRESETS = {
	"h5": {"recruit_offer": True, "move_plain_group": True, "fight_group": True, "recruit_same": True, "cast_bias": True, "hall_bonus": True, "charge_linear": True, "force_loss_15": True},  # (the user via e5, 2026-11-23 12:1x: the plain charge, scale starting at 15; the stored H5 games were at 10)
}
SWITCHES = ("recruit_offer", "move_plain_group", "travel_other_group", "army_group", "fight_group", "recruit_same", "army_return", "cast_bias", "charge_ratio", "charge_net", "hall_bonus", "hall_save", "charge_linear", "force_loss_high", "save_blocks_recruit", "save_recruit_price", "force_loss_convex", "army_return_gate", "force_loss_15", "group_table_only")


def served_state(model, scorer, scales, allowed, gain=0.0, end_zero=False, tilt="types", **switches):
	"""The state the learner serves as "scorer": the policy's, the scorer's, the raw scales, the allowed types, the gain (0:
	the argmax; > 0 the sampled policy)."""
	state = {f"policy.{k}": v.detach().cpu() for k, v in model.state_dict().items()}
	state.update({f"scorer.{k}": v.detach().cpu() for k, v in scorer.state_dict().items()})
	state["scale"] = torch.as_tensor(scales.scale(), dtype=torch.float32)
	state["allowed"] = torch.as_tensor(allowed, dtype=torch.bool)
	state["gain"] = torch.as_tensor(float(gain), dtype=torch.float32)
	state["end_zero"] = torch.as_tensor(bool(end_zero), dtype=torch.bool)
	state["tilt"] = torch.as_tensor(TILTS[tilt], dtype=torch.long)
	unknown = set(switches) - set(SWITCHES)
	assert not unknown, f"served_state: unknown switches {sorted(unknown)}"
	for name in SWITCHES:
		state[name] = torch.as_tensor(bool(switches.get(name, False)), dtype=torch.bool)
	return state


def allowed_types(counts):
	"""[T] bool: the types with ALLOWED_MIN_ROWS NK2 pairs trained on, TRAVEL never (its entries never train)."""
	out = np.array([counts.get(t, 0) >= ALLOWED_MIN_ROWS for t in range(len(c.ActionType))])
	out[int(c.ActionType.TRAVEL)] = False
	return out


def arm_pairs(game):
	"""A measurement game's arm decisions and their nexts [(s, s', arm)]: each TURN record flagged RECORD_ARM_* and the same
	player's next TURN record in the game's order (its true next: AlphaMapAI records every decision), when that one is
	the same day's next or the next day's first."""
	ds = game.decisions
	out, pending = [], {}
	for i, d in enumerate(ds):
		if d.kind != c.DecisionKind.TURN:
			continue
		j = pending.pop(d.color, None)
		if j is not None:
			s, arm = ds[j], next(a for a, f in ARM_FLAGS.items() if ds[j].flags & f)
			if d.day == s.day or d.day == s.day + 1:
				out.append((j, i, arm))
		if any(d.flags & f for f in ARM_FLAGS.values()):
			pending[d.color] = i
	return out


def arm_values(critic, groups, arms, device, config, rule=None):
	"""Each arm pair's critic mix change (raw units, mix_weights at s's day and the map's side): [P] float64; rule: the
	targets' rule (critic_targets'; config's by default)."""
	from .critic_store import assemble

	pool = assemble(groups, rng=np.random.default_rng(0))
	target, valid, nd = critic_targets(critic, pool, device, config, rule=rule)
	train = np.asarray(pool["train"])
	s_rows = [pool["decisions"][i] for i in train[0::2]]
	from .records import decode_fields

	f = decode_fields(s_rows, ("g_day", "g_map"))
	w = mix_weights(torch.as_tensor(np.asarray(f["g_day"])), torch.as_tensor(np.asarray(f["g_map"])[:, 0])).double().numpy()
	return (np.where(valid, target, 0.0) * w).sum(1), np.asarray([d.action_type for d in s_rows]), nd


def read_heldout(model, scorer, tap, heldout, scales, device, config, decode=None, boot=0):
	"""A fixed held-out's readings now (ratios'), or {} with none."""
	if heldout is None or not len(heldout["decisions"]):
		return {}
	chunk = int(getattr(config, "critic_take_chunk", 256) or 256)
	model.eval()
	hp = predict(model, scorer, tap, heldout["decisions"], device, chunk, decode=decode).double().cpu().numpy()
	kind = heldout["next_day"].astype(np.int64)
	return ratios(hp, scales.scaled(heldout["target"], heldout["valid"], kind)[0], heldout["valid"], scales.mean(), kind,
		np.array([d.action_type for d in heldout["decisions"]]), games=heldout.get("games"), boot=boot)


def type_mix(groups):
	"""{action type: share} of the groups' pairs' s decisions (their first trained row)."""
	from collections import Counter

	counts = Counter(int(g["rows"][0].action_type) for g in groups if g.get("trained", 0) >= 1)
	total = sum(counts.values())
	return {t: n / total for t, n in counts.items()} if total else {}


def estimated_type_counts(stream, trained_pairs):
	"""{type: pairs} as the scorer would have counted them over trained_pairs NK2 pairs: the type mix of the stream's
	buffer (else its held-out) times trained_pairs."""
	from collections import Counter

	groups = list(getattr(stream, "buffer", []) or []) or list(getattr(stream, "heldout", []) or [])
	return Counter({t: int(round(share * trained_pairs)) for t, share in type_mix(groups).items()})


def fell_back(model, decisions, allowed, device):
	"""[N] bool: the served argmax had no allowed legal type at these states (ScorerServed then plays the policy's own):
	the policy's type log-probabilities finite nowhere among the allowed types (allowed: [T] bool)."""
	if not decisions:
		return np.zeros(0, dtype=bool)
	model.eval()
	with torch.no_grad():
		out = model(s_rows_inputs(decisions, device))
	legal = torch.isfinite(out["type_logp"]) & torch.as_tensor(allowed, device=out["type_logp"].device).unsqueeze(0)
	return (~legal.any(dim=1)).cpu().numpy()


EMA_DECAY = 1.0 - 1.0 / 240.0  # (e5 for the user, 2026-11-22 15:53: about 10 updates of 24 steps)


class Ema:
	"""An exponential average of named tensors (the scorer's and the policy's trained set), updated after each step;
	applied() puts the averages in place for a read and back after. Its state: {name: tensor} (the checkpoint's)."""

	def __init__(self, named, decay=EMA_DECAY, state=None):
		self.named = dict(named)
		self.decay = float(decay)
		self.shadow = {n: (state[n].to(p.device, p.dtype) if state is not None and n in state and state[n].shape == p.shape else p.detach().clone()) for n, p in self.named.items()}

	@torch.no_grad()
	def update(self):
		for n, p in self.named.items():
			self.shadow[n].mul_(self.decay).add_(p.detach(), alpha=1.0 - self.decay)

	class _Applied:
		def __init__(self, ema):
			self.ema = ema

		def __enter__(self):
			self.kept = {n: p.detach().clone() for n, p in self.ema.named.items()}
			with torch.no_grad():
				for n, p in self.ema.named.items():
					p.copy_(self.ema.shadow[n])
			return self.ema

		def __exit__(self, *exc):
			with torch.no_grad():
				for n, p in self.ema.named.items():
					p.copy_(self.kept[n])
			return False

	def applied(self):
		return Ema._Applied(self)

	def state(self):
		return {n: t.detach().cpu() for n, t in self.shadow.items()}


def ema_for(model, scorer, trained, state=None):
	"""The Ema over the scorer's tensors ("scorer.<name>") and the policy's trained set ("model.<name>")."""
	params = dict(model.named_parameters())
	named = {f"scorer.{n}": p for n, p in scorer.named_parameters()}
	named.update({f"model.{n}": params[n] for n in trained if n in params})
	return Ema(named, state=state)
