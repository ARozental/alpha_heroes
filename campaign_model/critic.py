"""The separate critic network (config.critic_net; the user, 2026-11-18, e5's spec): its own encoders, map U-Net, tile
reader and token blocks (model_v2's trunk, one pass: it reads the recorded memory slots, never writes them), no
foresight, no second pass, no action heads. No learned weight is shared with the policy, which loses the value heads'
gradient entirely; the inference servers and the ONNX export carry the policy only (the critic never runs in games).

Its one output set, privileged (CriticHead, PrivilegedCritic's form): the change of our share's logit by day +2, +5, +7
(the change heads' scale: train.SHARE_CHANGE_CAP), the growth heads' three (G2, G5, G7: the schedule credit reads G7),
and V_end as our true share's logit as the day began plus a learned change. Every output starts at 0: no change, no
growth, V_end our share now.

The trainer (train.ppo_update) runs its trunk on every row of an update with no gradient (the per-row baselines V7, G7,
V_end and the rivals' states), trains it on one decision drawn per player-day (and the NK2 pool's rows), and takes the
link loss on those rows: MSE(policy.link_map(S_policy), S_critic.detach()), S = [global token, the mean of our heroes'
and towns' tokens, our player's token]."""
import torch
from torch import nn
from torch.nn import functional as F

from battle_model.layers import zero_output

from . import constants as c
from .model_v2 import HO, PRIVILEGED_RIVALS, PRIVILEGED_WIDTH, TO, CampaignModelV2

CRITIC_RIVAL_SLOTS = 3  # the rivals' log(Phi_rival / Phi_ours), sorted descending, 0 where none
CRITIC_EXTRA = CRITIC_RIVAL_SLOTS + 1  # and the count of rivals alive (/ PRIVILEGED_RIVALS)
CRITIC_OUT = 2 * c.N_VALUE_OFFSETS + 1  # share changes V2 V5 V7, growth G2 G5 G7, V_end's change of logit
VIEW_DAYS = (2, 5, 7)  # (config.critic_days: the daily matrix's columns every existing consumer reads as V2 V5 V7 / G2 G5 G7)
assert tuple(c.VALUE_OFFSETS) == VIEW_DAYS, "the critic's view reads days 2, 5, 7 of its daily heads: VALUE_OFFSETS moved"


def critic_out(days=0):
	"""The critic head's raw width: today's 7 (days 0), or the daily matrix's: share +0..+days, growth +0..+days, V_end."""
	return CRITIC_OUT if not days else 2 * (int(days) + 1) + 1


def daily_source(days):
	"""Each daily head's source among today's V2 V5 V7 (an index 0..2) for the migration (e5, 2026-11-19 20:33): days 0, 1
	from 2; 3, 4 the nearest (2, 5); 6 from 7; 8 on from 7."""
	return [0 if k <= 3 else 1 if k <= 5 else 2 for k in range(int(days) + 1)]
# The trunk's modules the critic never runs (after think: the foresight, the second pass, the action and value heads)
POLICY_ONLY = (
	"foresight", "again_global", "again_hero", "again_option", "again_block", "again_norm", "move_pair", "move_mix",
	"move_mix_out", "move_mix_direct", "move_fight", "travel_hero", "travel_area", "travel_pair", "move_out",
	"cast_cell_out", "travel_out", "act_move", "act_travel", "build_identity", "build_q", "nk2_build", "nk2_upgrade",
	"nk2_trade", "trade_option", "value_heads", "growth_heads", "end_head", "privileged", "end_out", "pair_today",
	"pair_hero", "pair_tile", "pair_reach", "pair_fight", "pair_strength", "pair_rate", "link_map",
	"aux_head",  # (2026-11-24: the auxiliary head; policy-only, trained by its own optimizer, never frozen)
)


class CriticHead(nn.Module):
	"""The critic's outputs [B, CRITIC_OUT] from x = [our value_hidden, the rivals' value_hidden max-pooled (0 with none),
	the logit of our true share as the day began, the rivals' log Phi ratios (3, sorted descending) and their count
	alive]: a direct path from x plus one small dense layer from x, neither with a bias, both paths' outputs at 0 to
	start (PrivilegedCritic's form)."""

	def __init__(self, dim, width=PRIVILEGED_WIDTH, out=CRITIC_OUT):
		super().__init__()
		n = 2 * dim + 1 + CRITIC_EXTRA
		self.dense = nn.Linear(n, width)
		self.direct = nn.Linear(n, out, bias=False)
		self.read = nn.Linear(width, out, bias=False)
		nn.init.zeros_(self.direct.weight)
		nn.init.zeros_(self.read.weight)

	def forward(self, own, rivals, mask, share_logit, extra):
		m = mask.unsqueeze(-1) > 0
		most = torch.where(m, rivals, torch.full_like(rivals, -1e4)).amax(dim=1)
		most = torch.where(m.any(dim=1), most, torch.zeros_like(most))
		x = torch.cat([own, most, share_logit.clamp(-10.0, 10.0).unsqueeze(-1), extra], dim=-1)
		return self.direct(x) + self.read(F.gelu(self.dense(x)))


def rival_extra(phi_own, phi_rivals, mask):
	"""[B, CRITIC_EXTRA]: the rivals' log(Phi_rival / Phi_ours) sorted descending in CRITIC_RIVAL_SLOTS slots (0 where
	none), and the count of rivals alive / PRIVILEGED_RIVALS. phi_own [B], phi_rivals [B, R], mask [B, R] (1: alive with a
	state)."""
	floor = 1.0
	ratio = torch.log(phi_rivals.clamp(min=floor)) - torch.log(phi_own.clamp(min=floor)).unsqueeze(-1)
	ratio = torch.where(mask > 0, ratio, torch.full_like(ratio, -1e4))
	top = ratio.sort(dim=1, descending=True).values[:, :CRITIC_RIVAL_SLOTS]
	if top.shape[1] < CRITIC_RIVAL_SLOTS:
		top = torch.cat([top, torch.full((top.shape[0], CRITIC_RIVAL_SLOTS - top.shape[1]), -1e4, device=top.device, dtype=top.dtype)], dim=1)
	top = torch.where(top > -1e3, top.clamp(-10.0, 10.0), torch.zeros_like(top))
	count = (mask > 0).float().sum(dim=1, keepdim=True) / PRIVILEGED_RIVALS
	return torch.cat([top, count], dim=-1)


FREE_SHARE_AUX_WEIGHT = 0.25  # the free head's guess of our true share as the day began: this x a share head's mean weight


def share_prior(players):
	"""The logit of 1 / players (0 with no players given): the policy's value heads' start (model_v2.value)."""
	if players is None:
		return 0.0
	return -torch.log(players.clamp(min=2).float() - 1)


class FreeHead(nn.Module):
	"""The unprivileged head on the critic's body (the user, 2026-11-18: "add the other critics as well (for d=2,5,7)
	... 3 of every kind including the % value change critics, and probably also the auxiliary losses"): from the body's
	value_hidden alone, in the policy's old value heads' form (model_v2.value): V2 V5 V7 (share changes), G2 G5 G7 (our
	value's growth), V_end from the share prior, and one auxiliary output, our true share's logit as the day began
	(FREE_SHARE_AUX_WEIGHT); every output 0 to start. Trained on the privileged head's rows, targets and weights, its
	gradient into the body; the baselines stay the privileged head's."""

	def __init__(self, dim, share_target="share", days=0):
		super().__init__()
		self.days = int(days)
		width = self.days + 1 if self.days else c.N_VALUE_OFFSETS  # (config.critic_days: the daily heads, read through the view)
		self.value_heads = zero_output(nn.Linear(dim, width))
		self.growth_heads = zero_output(nn.Linear(dim, width))
		self.end_head = zero_output(nn.Linear(dim, 1))
		self.share_head = zero_output(nn.Linear(dim, 1))
		self.share_target = share_target

	def forward(self, hidden, players=None):
		"""{"value_logit" [B, 3], "value", "growth_logit" [B, 3], "end_logit" [B], "share_now_logit" [B]}; players: the
		rows' g_players (None: a prior of 0, enough for the change heads)."""
		prior = share_prior(players)
		value_logit = self.value_heads(hidden) + (prior.unsqueeze(-1) if self.share_target == "share" and torch.is_tensor(prior) else 0.0)
		growth_logit = self.growth_heads(hidden)
		daily = {}
		if self.days:  # (the daily matrix, and the view at days 2, 5, 7 every existing consumer reads)
			daily = {"value_daily_logit": value_logit, "growth_daily_logit": growth_logit}
			value_logit, growth_logit = value_logit[:, list(VIEW_DAYS)], growth_logit[:, list(VIEW_DAYS)]
		return {
			**daily, "value_logit": value_logit, "value": torch.sigmoid(value_logit), "growth_logit": growth_logit,
			"end_logit": self.end_head(hidden).squeeze(-1) + prior, "share_now_logit": self.share_head(hidden).squeeze(-1) + prior,
		}


POLICY_ONLY_SCALARS = ("hall_bonus", "save_day_cost", "force_loss", "recruit_idle", "stronger_take", "bring_gain", "delay_gain", "chain_hire_gain", "chain_out_gain", "opening_gain", "pause_share", "far_town_gain", "far_nights", "unseen_guard", "guard_reach", "guard_memory")  # (batch 2, 2026-11-23: CustomFeatures' scalars only the policy's decide reads; recruit_idle: arm A, 18:1x; spec LW's five, e5 2026-11-28 23:3x: read only under the far_town / far_guard / far_travel switches, which the critic's body never has; without them here joint10c's resume died in load_critic, "missing body.features.far_nights ...")


class Critic(nn.Module):
	"""The critic network: trunk(x) -> (S [B, 3d], value_hidden [B, d], Phi [B]); head(...) -> raw outputs; outputs(raw,
	share_logit) -> the value heads' dict as the losses and the credit read it."""

	def __init__(self, dim=64, cell_dim=16, heads=4, layers=2, share_target="share", free_head=True, days=0):
		super().__init__()
		self.body = CampaignModelV2(dim=dim, cell_dim=cell_dim, heads=heads, layers=layers, share_target=share_target)
		for name in ("build_loss_view", "recruit_loss_view", "hire_delay_view", "recruit_delay_view", "build_delay_view"):  # (the policy's learned force-buy views: the critic's body never scores entries)
			if hasattr(self.body, name):
				delattr(self.body, name)
		self.body.features._buffers.pop("switches", None)  # (the policy's start-policy switches: the critic never reads them)
		for name in POLICY_ONLY_SCALARS:  # (batch 2's policy scalars: the critic never reads them; plain tensors here, so its state, optimizer and hash stay as they were)
			features = self.body.features
			if name in features._parameters:
				value = features._parameters.pop(name).detach()
				object.__setattr__(features, name, value)
		for name in POLICY_ONLY:
			if hasattr(self.body, name):
				delattr(self.body, name)
		self.days = int(days or 0)  # (config.critic_days: 0 today's seven outputs; D the daily matrix behind the view)
		if self.days and self.days < max(VIEW_DAYS):
			raise ValueError(f"config.critic_days {self.days}: the view needs days {VIEW_DAYS}")
		self.head = CriticHead(dim, out=critic_out(self.days))
		self.dim = dim
		if free_head:  # (created last: the body's and the privileged head's draws as before)
			self.free = FreeHead(dim, share_target, days=self.days)

	def trunk(self, x):
		"""Our state at a decision: S (the link state), value_hidden, and Phi as the policy's domain knowledge computes it."""
		b = self.body
		x = b.read_inputs(x)
		known = b.domain_knowledge(x)
		state = b.encode(x)
		state = b.take_sides(state)
		state = b.join(state, known)
		state = b.see(state, known)
		state = b.advise(state, known)
		state = b.think(state)
		mine = torch.cat([x["h_present"][:, :HO], x["t_present"][:, :TO]], dim=1).float().unsqueeze(-1)
		own = torch.cat([state.heroes[:, :HO], state.towns[:, :TO]], dim=1)
		own_mean = (own * mine).sum(dim=1) / mine.sum(dim=1).clamp(min=1)
		link = torch.cat([state.glob, own_mean, state.players[:, 0]], dim=-1)
		hidden = b.value_hidden(torch.cat([link, known.phi, known.economy.to(link.dtype), known.danger.to(link.dtype)], dim=-1))
		return link, hidden, known.phi_total

	def outputs(self, raw, share_logit):
		"""{"value_logit" [B, 3], "value", "growth_logit" [B, 3], "end_logit" [B]} from the head's raw outputs; with daily
		heads (self.days) also "value_daily_logit" / "growth_daily_logit" [B, days + 1], the three-wide ones their view at
		days 2, 5, 7."""
		if self.days:
			k = self.days + 1
			share, growth = raw[:, :k], raw[:, k : 2 * k]
			view = list(VIEW_DAYS)
			return {"value_logit": share[:, view], "value": torch.sigmoid(share[:, view]), "growth_logit": growth[:, view], "end_logit": share_logit + raw[:, 2 * k],
				"value_daily_logit": share, "growth_daily_logit": growth}
		k = c.N_VALUE_OFFSETS
		value_logit = raw[:, :k]
		return {"value_logit": value_logit, "value": torch.sigmoid(value_logit), "growth_logit": raw[:, k : 2 * k], "end_logit": share_logit + raw[:, 2 * k]}


def critic_kwargs(config, policy_kwargs):
	"""The critic's sizes: the policy's unless config.critic_dim / critic_cell_dim / critic_layers say."""
	return {
		"dim": int(getattr(config, "critic_dim", 0) or policy_kwargs.get("dim", 64)),
		"cell_dim": int(getattr(config, "critic_cell_dim", 0) or policy_kwargs.get("cell_dim", 16)),
		"heads": int(policy_kwargs.get("heads", 4)),
		"layers": int(getattr(config, "critic_layers", 0) or policy_kwargs.get("layers", 2)),
		"share_target": policy_kwargs.get("share_target", "share"),
		"days": int(getattr(config, "critic_days", 0) or 0),
	}


def critic_optimizer(critic, config, free=True):
	"""AdamW: the body at config.critic_lr (1e-4), the privileged head as the value group today (learning_rate x
	value_lr_factor), then the free head (FreeHead) at the head's rate in a third group (free=False: without it, the
	optimizer a checkpoint from before the free head saved: load_critic_optimizer)."""
	head = list(critic.head.parameters())
	free_params = list(critic.free.parameters()) if hasattr(critic, "free") else []
	ids = {id(p) for p in head + free_params}
	body = [p for p in critic.parameters() if id(p) not in ids]
	fused = bool(getattr(config, "critic_fused_adam", False))  # (e5 for the user, 2026-11-20: one kernel a step, 1.2 ms against 27)
	rates = critic_rates(config)
	opt = torch.optim.AdamW([
		{"params": body, "name": "critic_body", "lr": rates["critic_body"], "weight_decay": 0.0},
		{"params": head, "name": "critic_head", "lr": rates["critic_head"], "weight_decay": 0.0},
	], **({"fused": True} if fused else {}))
	if free and free_params:
		opt.add_param_group({"params": free_params, "name": "critic_free", "lr": rates["critic_free"], "weight_decay": 0.0})
	return opt


def critic_rates(config):
	"""Each critic group's rate from the config: the body at critic_lr, the privileged and the free heads at
	critic_head_lr (0: learning_rate x value_lr_factor, the value group's, as before)."""
	head = float(getattr(config, "critic_head_lr", 0.0) or 0.0) or float(config.learning_rate * config.value_lr_factor)
	return {"critic_body": float(getattr(config, "critic_lr", 1e-4)), "critic_head": head, "critic_free": head}


def rates_as_configured(opt, config):
	"""The groups' rates set from the config (torch's load_state_dict takes each group's rate from the saved state: a
	resume ran at the saved rate whatever the line said, e5 2026-11-21); a group without a name as loaded."""
	rates = critic_rates(config)
	for group in opt.param_groups:
		if group.get("name") in rates:
			group["lr"] = rates[group["name"]]
	return opt


def rates_line(opt):
	"""'critic_body 4e-06, critic_head 4e-06, critic_free 4e-06': the rates in use, the restart's gate reads it."""
	return ", ".join(f"{group.get('name', '?')} {group['lr']:.3g}" for group in opt.param_groups)


DAILY_ROWS = ("head.direct.weight", "head.read.weight", "free.value_heads.weight", "free.value_heads.bias", "free.growth_heads.weight", "free.growth_heads.bias")


def daily_row_map(name, days):
	"""The rows of a saved seven-output critic's tensor `name` that each row of the daily critic's takes (daily_source):
	the privileged head's share +0..+days, growth +0..+days, V_end; the free head's share or growth heads."""
	src = daily_source(days)
	k = c.N_VALUE_OFFSETS
	if name.startswith("head."):
		return src + [k + j for j in src] + [2 * k]
	return list(src)


def migrate_critic_days(critic, saved_critic, saved_optimizer, config):
	"""A saved critic of today's seven outputs into `critic` with daily heads (critic.days; e5 for the user, 2026-11-19
	20:33): DAILY_ROWS' rows taken by daily_row_map (V2 V5 V7 G2 G5 G7 V_end bit for bit at days 2, 5, 7 and the end,
	every other day its nearest's copy), every other tensor as it was; Adam's moments the same way, each new row's from
	its source row (a row's moments at zero under Adam's global step would take ~3x steps at first). (state, optimizer
	state) for load_critic's strict load. General in the width: a wider critic later is the same call."""
	import copy

	if not critic.days:
		raise ValueError("migrate_critic_days: the critic has no daily heads")
	state = dict(saved_critic)
	for name in DAILY_ROWS:
		if name in state and state[name].shape[0] == (CRITIC_OUT if name.startswith("head.") else c.N_VALUE_OFFSETS):
			state[name] = state[name][daily_row_map(name, critic.days)].clone()
	opt = critic_optimizer(critic, config)
	names = {id(p): n for n, p in critic.named_parameters()}
	order = [names[id(p)] for group in opt.param_groups for p in group["params"]]
	if len(saved_optimizer["param_groups"]) != len(opt.param_groups) or sum(len(g["params"]) for g in saved_optimizer["param_groups"]) != len(order):
		raise RuntimeError("migrate_critic_days: the saved critic optimizer's groups do not fit (a critic from before the free head?)")
	moved = copy.deepcopy(saved_optimizer)
	for index, name in enumerate(order):
		entry = moved["state"].get(index)
		if name in DAILY_ROWS and entry is not None:
			for key in ("exp_avg", "exp_avg_sq"):
				if key in entry:
					entry[key] = entry[key][daily_row_map(name, critic.days)].clone()
	return state, moved


def load_critic(critic, config, saved_critic, saved_optimizer):
	"""(critic, its optimizer, what was added) from a checkpoint's "critic" / "critic_optimizer": a checkpoint from before
	the free head (FreeHead) loads its body and privileged head and their Adam moments; the free head starts at 0 with
	fresh moments in its own group. Every other key must match (strict)."""
	own = critic.state_dict()
	widen = getattr(critic, "days", 0) and "head.direct.weight" in saved_critic and saved_critic["head.direct.weight"].shape[0] == CRITIC_OUT
	if widen:  # (a checkpoint of today's seven outputs into the daily critic: config.critic_days, migrate_critic_days)
		saved_critic, saved_optimizer = migrate_critic_days(critic, saved_critic, saved_optimizer, config)
		print(f"campaign: the critic's heads widened to daily +0..+{critic.days} (migrate_critic_days): days 2, 5, 7 and V_end as they were, the other days their nearest's copy, Adam's moments with them", flush=True)
	missing = sorted(k for k in own if k not in saved_critic)
	unexpected = sorted(k for k in saved_critic if k not in own)
	if unexpected or any(not k.startswith("free.") for k in missing):
		raise RuntimeError(f"the critic's checkpoint does not fit: missing {missing[:6]}, unexpected {unexpected[:6]}")
	critic.load_state_dict({**own, **saved_critic})
	groups = len(saved_optimizer["param_groups"])
	if groups == 3 or not hasattr(critic, "free"):
		opt = critic_optimizer(critic, config)
		opt.load_state_dict(saved_optimizer)
		return critic, fused_as_configured(rates_as_configured(opt, config), config), missing
	opt = critic_optimizer(critic, config, free=False)
	opt.load_state_dict(saved_optimizer)
	opt.add_param_group({"params": list(critic.free.parameters()), "name": "critic_free", "lr": critic_rates(config)["critic_free"], "weight_decay": 0.0})
	return critic, fused_as_configured(rates_as_configured(opt, config), config), missing


def fused_as_configured(opt, config):
	"""The optimizer's groups fused as config.critic_fused_adam says (a loaded state brings the saved groups' own setting
	back: torch's load_state_dict takes each group's hyperparameters from the state)."""
	if not getattr(config, "critic_fused_adam", False):
		return opt  # (off: the groups as loaded, as before)
	for group in opt.param_groups:
		group["fused"], group["foreach"] = True, None
		for p in group["params"]:  # (a plain AdamW's state keeps its step on the CPU; the fused kernel reads it on the parameter's device)
			state = opt.state.get(p)
			if state and torch.is_tensor(state.get("step")):
				state["step"] = state["step"].to(p.device, dtype=torch.float32)
	return opt
