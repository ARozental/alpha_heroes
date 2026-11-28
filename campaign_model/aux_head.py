"""The auxiliary head's labels (model_v2.AuxHead; the user, 2026-11-24 10:2x, e5's design 10:23-10:26).

For each decision of ours, from its state to the state at the END of the same seat's turn (the seat's last TURN decision
of that day, never the next morning: "We do not want enemy action there"), N_AUX shares, each clipped to [-1, +1]:

  creatures, worth, artifacts   our strongest hero's components' change (the strongest by its total, taken at each of the
                                two moments apart: a hand-over to a better carrier counts, and pooling two armies adds at
                                most about +100%), each over that hero's total NOW (at least TOTAL_FLOOR gold)
  income                        (our gold a day, every resource a day at Φ's resource price) at the END less now, over the
                                income now (at least INCOME_FLOOR)

A hero's components, Φ's terms (features.empire_value) taken per hero: creatures, its army at its lead and speed factors;
worth, its skill_value at FULL weight (level, primary and secondary skills and spells: the user, "do not mind the
'Spells'"); artifacts, the worn slots' and the backpack's prices (war machines among them). Its total adds Φ's hero base
(at the armed share) and its boost and make-up values. Income: g_income, the kingdom overview's (mines included)."""
import numpy as np
import torch

from . import constants as c
from . import features as ft
from .foresight import LABEL_INPUTS

AUX_NAMES = ("creatures", "worth", "artifacts", "income")
AUX_INPUTS = tuple(LABEL_INPUTS) + ("g_income",)
TOTAL_FLOOR = 1000.0  # gold: the hero's total's floor in the shares' denominator
INCOME_FLOOR = 500.0  # gold a day: the income's floor
HO = c.OWN_HEROES


def hero_parts(x, t):
	"""Our heroes' components [B, HO, 3] (creatures, worth, artifacts), totals [B, HO] (-inf where no hero of ours) and the
	income [B], in gold, from the inputs (features.empire_value's terms per hero)."""
	present = x["h_present"][:, :HO].bool() & (x["h_owner"][:, :HO] == c.OWNER_SELF)
	exact = torch.ones_like(x["h_army_creature"][:, :HO][..., 0], dtype=torch.bool)
	_, _, hero_army, _ = ft.army(x["h_army_creature"][:, :HO], x["h_army_count"][:, :HO], exact, t)
	creatures = hero_army * ft.lead_factor(ft.hero_multipliers(x["h_primary"][:, :HO], x["h_artifacts"][:, :HO], t), t) * ft.speed_factors(x["h_army_creature"][:, :HO], x["h_army_count"][:, :HO], t)
	worth, _ = ft.own_skill_values(x, t)
	artifacts = torch.cat([x["h_artifacts"][:, :HO], x["h_backpack"][:, :HO]], dim=-1)
	carried = (t.artifact_price[ft.vocab_index(artifacts, c.ARTIFACT_VOCAB)] * (artifacts >= 0)).sum(dim=-1)
	base = t.phi_hero_base * ft.own_armed(x, t, t.phi_armyless_share) + ft.boost_values(x, t) + ft.own_make_up_values(x, t)
	parts = torch.stack([creatures, worth, carried], dim=-1).float() * present.unsqueeze(-1)
	total = torch.where(present, parts.sum(dim=-1) + base.float(), torch.full_like(parts[..., 0], float("-inf")))
	income = (x["g_income"].clamp(min=0).float() * t.resource_price).sum(dim=-1)
	return parts, total, income


def top_parts(parts, total):
	"""The strongest hero's components [B, 3] and total [B] (0 with no hero of ours)."""
	top = total.argmax(dim=1)
	any_hero = torch.isfinite(total.amax(dim=1))
	picked = parts.gather(1, top[:, None, None].expand(-1, 1, parts.shape[-1])).squeeze(1)
	return torch.where(any_hero[:, None], picked, torch.zeros_like(picked)), torch.where(any_hero, total.amax(dim=1), torch.zeros_like(total[:, 0]))


def end_rows(decisions):
	"""For each decision, the row of its seat's END of that turn [N]: the seat's last TURN decision of that day (the
	decision itself when it is that one or none follows)."""
	turn = int(c.DecisionKind.TURN)
	last = {}
	for i, d in enumerate(decisions):
		if d.kind == turn:
			last[(d.color, d.day)] = i
	return np.array([max(i, last.get((d.color, d.day), i)) for i, d in enumerate(decisions)], dtype=np.int64)


def labels_from(parts, total, income, ends):
	"""The labels [N, N_AUX] (float32, clipped to +-1) from each row's components, totals, income and END row."""
	now, now_total = top_parts(parts, total)
	end, _ = top_parts(parts[ends], total[ends])
	hero = (end - now) / now_total.clamp(min=TOTAL_FLOOR).unsqueeze(-1)
	gain = (income[ends] - income) / income.clamp(min=INCOME_FLOOR)
	return torch.cat([hero, gain.unsqueeze(-1)], dim=-1).clamp(-1.0, 1.0).float()


def labels_of(game, features, chunk=512):
	"""{"aux": [N, N_AUX] float32} over game.decisions (the kept ones, as foresight.labels_of returns), the END rows found
	among every record (game.all_decisions when set)."""
	from .records import decode_fields

	full = getattr(game, "all_decisions", game.decisions)
	x = decode_fields(full, AUX_INPUTS)
	parts, total, income = [], [], []
	with torch.no_grad():
		for start in range(0, len(full), chunk):
			t = {name: torch.from_numpy(value[start : start + chunk]) for name, value in x.items()}
			p, tot, inc = hero_parts(t, features)
			parts.append(p), total.append(tot), income.append(inc)
		ends = torch.from_numpy(end_rows(full))
		labels = labels_from(torch.cat(parts), torch.cat(total), torch.cat(income), ends).numpy()
	if full is not game.decisions:
		kept = {id(d) for d in game.decisions}
		labels = labels[np.array([id(d) in kept for d in full], dtype=bool)]
	return {"aux": labels}


def aux_of(out, action, index):
	"""The head's prediction for each decision's choice [N, N_AUX]: the type's + MOVE's or TRAVEL's entry's (train.
	advantage_of's rule, every output at once); 0 for a question's answer (action -1)."""
	types = out["aux_type"].shape[1]
	act = action.clamp(0, types - 1)
	predicted = out["aux_type"].gather(1, act[:, None, None].expand(-1, 1, out["aux_type"].shape[-1])).squeeze(1)
	for kind, name in ((c.ActionType.MOVE, "aux_move"), (c.ActionType.TRAVEL, "aux_travel")):
		table = out[name].reshape(action.shape[0], -1, out[name].shape[-1])
		entry = table.gather(1, index.clamp(0, table.shape[1] - 1)[:, None, None].expand(-1, 1, table.shape[-1])).squeeze(1)
		predicted = predicted + torch.where((action == int(kind))[:, None], entry, torch.zeros_like(entry))
	return torch.where((action >= 0)[:, None], predicted, torch.zeros_like(predicted))


def explained_by(target, predicted, groups, names=AUX_NAMES):
	"""{name: explained variance} of each output and of the no-creatures sum (worth + artifacts) over all rows, and per
	group ({label: bool rows}); nan with under 2 rows or no spread."""

	def ev(t, p):
		if t.numel() < 2:
			return float("nan")
		spread = float(t.double().var())
		return 1.0 - float((t - p).double().var()) / spread if spread > 0 else float("nan")

	out = {}
	for label, rows in {"all": torch.ones(target.shape[0], dtype=torch.bool), **groups}.items():
		t, p = target[rows], predicted[rows]
		for k, name in enumerate(names):
			out[f"aux_ev_{name}_{label}"] = ev(t[:, k], p[:, k])
			out[f"aux_mean_{name}_{label}"] = float(t[:, k].mean()) if t.shape[0] else float("nan")
		out[f"aux_ev_nocreatures_{label}"] = ev(t[:, 1] + t[:, 2], p[:, 1] + p[:, 2])
		out[f"aux_rows_{label}"] = int(rows.sum())
	return out

