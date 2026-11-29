"""e5 11-27 10:51, SPEC DAY item 3 on real rows (the armD tree, K3's full records): town_plan_move with day_return on less off is
0 everywhere except the savior's own-window tiles feasible for the town it saves (town_return), where it equals the savior's
cost a for that town; END's town_plan_end and TRAVEL's town_plan_travel unchanged.
	python test_day_plan.py
"""
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

sys.argv = sys.argv[:1]
os.environ["TREE"] = os.environ.get("TREE", "/Users/alon/projects/alpha_heroes/.worktrees/armDR")
import torch  # noqa: E402

torch.set_num_threads(2)
import kreplay as KR  # noqa: E402
import x4 as X  # noqa: E402
from campaign_model import constants as c  # noqa: E402
from campaign_model import features as ft  # noqa: E402
from campaign_model.model import PRESETS  # noqa: E402
from campaign_model.records import decode_inputs  # noqa: E402

assert "armD" in ft.__file__
HERE = Path(__file__).resolve().parent
HO, TO, W = c.OWN_HEROES, c.OWN_TOWNS, c.WINDOW


def main():
	torch.set_grad_enabled(False)
	model = X.load(HERE / "checkpoint_latest.pt")
	t = model.features
	folder = HERE / "arms" / "K3"
	res = {(r["setup"], r.get("replicate", 0)): r for r in map(json.loads, open(folder / "results.jsonl"))}
	rows = []
	for path in sorted((folder / "games").glob("*r[01].pkl"))[:10]:
		setup, rep = int(path.stem[:2]), int(path.stem[3:])
		game = pickle.load(open(path, "rb"))
		rows += [d for d in game.decisions if d.color == res[(setup, rep)]["color"] and d.kind == c.DecisionKind.TURN][::4]
	bad = changed = rows_savior = 0
	for j in range(0, len(rows), 64):
		x = {k: torch.from_numpy(np.asarray(v)) for k, v in decode_inputs(rows[j : j + 64]).items()}
		_, known = KR.run(model, x, "h6cok3")
		off, end0, trv0 = ft.town_plan_move(x, t, known), ft.town_plan_end(x, t, known), ft.town_plan_travel(x, t, known)
		st = ft.town_plan_state(x, t, known)
		t.set_switches(set(PRESETS["h6cok3d"]))
		on, end1, trv1 = ft.town_plan_move(x, t, known), ft.town_plan_end(x, t, known), ft.town_plan_travel(x, t, known)
		assert torch.equal(end0, end1) and torch.equal(trv0, trv1), "END / TRAVEL changed"
		b = x["g_day"].shape[0]
		cost_h, _, cost_t, is_savior = ft._feature_town_plan_hero(st)
		slot_hero = ft.slot_heroes(x).long()
		ext = x["w_extra"][:, :HO]
		hp = x["h_pos"][:, :HO].gather(1, slot_hero.unsqueeze(-1).expand(-1, -1, 3))
		offs = torch.arange(W) - c.WINDOW_RADIUS
		tx = (hp[..., 0, None, None] + offs[None, None, None, :]).expand(-1, -1, W, -1)
		ty = (hp[..., 1, None, None] + offs[None, None, :, None]).expand(-1, -1, -1, W)
		tz = hp[..., 2, None, None].expand(-1, -1, W, W)
		feas = ft.town_return(x, torch.arange(b).repeat_interleave(HO), slot_hero.reshape(-1), ext.reshape(-1), x["w_move_left"][:, :HO].reshape(-1, W, W), x["w_turns"][:, :HO].reshape(-1, W, W), tx.reshape(-1, W, W), ty.reshape(-1, W, W), tz.reshape(-1, W, W)).reshape(b, HO, W, W, TO)
		tpos = x["t_pos"][:, :TO]
		at = (tx.unsqueeze(-1) == tpos[:, None, None, None, :, 0]) & (ty.unsqueeze(-1) == tpos[:, None, None, None, :, 1]) & (tz.unsqueeze(-1) == tpos[:, None, None, None, :, 2])
		slot_cost = (cost_t.unsqueeze(-1) * is_savior).gather(2, slot_hero.unsqueeze(1).expand(-1, TO, -1)).permute(0, 2, 1)  # [B, slot, TO]
		expect = ((feas & ~at).float() * slot_cost[:, :, None, None, :]).sum(dim=-1)
		diff = on - off
		rows_savior += int((st["need"] > 0).any(dim=1).sum())
		changed += int((diff.abs() > 1e-6).sum())
		bad += int(((diff - expect).abs() > 1e-4).sum())
		t.set_switches(set(PRESETS["h6cok3"]))
	print(f"{len(rows)} rows ({rows_savior} with a savior): tiles changed {changed}; tiles off the expected {bad}; END and TRAVEL equal")
	print("PASS" if bad == 0 and changed > 0 else "FAIL")


if __name__ == "__main__":
	main()
