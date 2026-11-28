"""The heads-only step (config.policy_heads_only; the user, 2026-11-22 09:05, e5's design 09:06/09:12).

The policy's shared layers stay the frozen critic's: no gradient, not in the optimizer. The frozen set is what the
critic's trunk uses (critic.Critic.trunk: read_inputs .. think, value_hidden), measured by b1 on 2026-11-22 with one
backward of the trunk's outputs over 256 fixed decisions (b1_work/j10/heads/split.py): the critic body's modules (the
policy's but critic.POLICY_ONLY) less POLICY_HEADS, the modules that sit in the body by name but that no output of the
critic reaches (the policy's own heads: 32 of them exactly 0 in the averaged critic), plus link_map (at the identity: the
link loss 0 by construction). A module partly used (encode_global, encode_hero, features) is frozen whole. On v1963's
model: 366 tensors, 2,601,409 parameters frozen; 227 tensors, 948,787 trained."""
import hashlib

import numpy as np
import torch

# The critic body's modules its outputs never reach: the policy's heads (and their tables), trained in this step
POLICY_HEADS = frozenset((
	"advantage", "area", "army_dst", "army_out", "army_slot_k", "army_slot_q", "army_src", "army_stay_q", "artifact_q",
	"artifact_target", "build_bias", "build_situational", "building", "buy_item", "buy_q", "cast_q", "decision",
	"dismiss_out", "fore_answer", "fore_fight", "fore_hero", "fore_move", "hire_k", "hire_q", "hire_worth", "move_toward",
	"multi_kind", "multi_q", "nkp", "option_context", "option_weights", "recruit_head", "side_global", "side_tile", "spell",
	"trade_head", "travel_days", "travel_toward", "travel_view", "type_bias", "upgrade_out", "view_mix", "view_mix_out",
	"view_move", "view_pair", "view_travel",
))


def frozen_names(model, keep=()):
	"""The names of model's parameters this step freezes, in the model's order; keep: names trained anyway (the policy
	stage's prior scalars the user wants learnable: config.policy_train_extra)."""
	from .critic import POLICY_ONLY

	keep = set(keep)
	return [name for name, _ in model.named_parameters() if name not in keep and (name.startswith("link_map.") or (name.split(".")[0] not in POLICY_ONLY and name.split(".")[0] not in POLICY_HEADS))]


def freeze(model, keep=()):
	"""requires_grad off on the frozen set, its names kept on the model (model.heads_only_frozen: train.parameter_groups
	leaves them out, so the optimizer is made after this).
	Returns (frozen tensors, their parameters, trained tensors, their parameters)."""
	names = set(frozen_names(model, keep))
	model.heads_only_frozen = frozenset(names)  # (train.parameter_groups leaves these out by name)
	sizes = [0, 0, 0, 0]
	for name, p in model.named_parameters():
		if name in names:
			p.requires_grad_(False)
			sizes[0] += 1
			sizes[1] += p.numel()
		else:
			sizes[2] += 1
			sizes[3] += p.numel()
	return tuple(sizes)


def tensors_hash(state, names):
	"""sha256[:16] of the named tensors' raw bytes (float32 on the CPU), in sorted order: G1's reading."""
	h = hashlib.sha256()
	for name in sorted(names):
		t = state[name].detach().to("cpu", torch.float32).contiguous()
		h.update(name.encode())
		h.update(np.ascontiguousarray(t.numpy()).tobytes())
	return h.hexdigest()[:16]
