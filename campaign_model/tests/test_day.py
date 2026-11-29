"""e5 11-27 10:51, SPEC DAY's hand tests (the armD tree): town_return and town_night with day_return.
 (1) one town of ours, the hero inside, a foe 2 tiles off, h_move 1500: a tile with 900 left pays 0 (needs 1.15 x 600 + 150 =
     840), a tile with 850 left (fails by the flat step alone: 1.15 x 650 = 748, + 150 = 898) and one with 600 pay as today,
     the town's own tile as today (with sortie and without);
 (2) the same with the hero one step outside (the town tile 1400 left): the 1000 tile (1.15 x 600 + 150 = 840), the tile it
     stands on and the town tile equal; the 900 tile (1.15 x 700 + 150 = 955) and the 600 tile as today;
 (3) two towns, the hero (slot 1) in the town at index 1: feasible for that town only; its tile with 900 left pays 0;
 (4) a further window (w_extra > 0) and a tile reached tomorrow (w_turns 1): never feasible.
	python test_day.py
"""
import math
import os
import sys

sys.argv = sys.argv[:1]
sys.path.insert(0, os.environ.get("TREE", "/Users/alon/projects/alpha_heroes/.worktrees/armD"))
import torch  # noqa: E402

torch.set_num_threads(2)
from campaign_model import constants as c  # noqa: E402
from campaign_model import features as ft  # noqa: E402

assert "armD" in ft.__file__  # (armD or a tree built on it)
TO, HO, NH, W, R = c.OWN_TOWNS, c.OWN_HEROES, c.N_HEROES, c.WINDOW, c.WINDOW_RADIUS
NT = TO
FAIL = []


def check(name, ok):
	print(("ok   " if ok else "FAIL ") + name)
	if not ok:
		FAIL.append(name)


def state(towns, hero_in, hero, foe, h_move=1500):
	"""towns: [(x, y)] of ours; hero_in: the town index the hero visits or None; hero: its slot; foe (x, y)."""
	x = {
		"t_pos": torch.full((1, NT, 3), -50, dtype=torch.long),
		"t_present": torch.zeros(1, NT, dtype=torch.bool),
		"t_owner": torch.zeros(1, NT, dtype=torch.long),
		"t_visiting": torch.full((1, NT), -1, dtype=torch.long),
		"t_garrison_hero": torch.full((1, NT), -1, dtype=torch.long),
		"h_pos": torch.full((1, NH, 3), -50, dtype=torch.long),
		"h_present": torch.zeros(1, NH, dtype=torch.bool),
		"h_owner": torch.zeros(1, NH, dtype=torch.long),
		"h_move": torch.zeros(1, NH, dtype=torch.long),
	}
	for i, (tx, ty) in enumerate(towns):
		x["t_pos"][0, i] = torch.tensor([tx, ty, 0])
		x["t_present"][0, i] = True
		x["t_owner"][0, i] = c.OWNER_SELF
	if hero_in is not None:
		x["t_visiting"][0, hero_in] = hero
	x["h_present"][0, hero], x["h_owner"][0, hero], x["h_move"][0, hero] = True, c.OWNER_SELF, h_move
	x["h_present"][0, HO], x["h_owner"][0, HO] = True, c.OWNER_SELF + 1
	x["h_pos"][0, HO] = torch.tensor([foe[0], foe[1], 0])
	strength = torch.full((1, NH), -30.0)
	strength[0, hero] = math.log(14500.0)
	strength[0, HO] = math.log(9000.0)
	town = torch.full((1, TO), math.log(500.0))
	stakes = torch.full((1, TO), 20000.0)
	return x, strength, town, stakes


def window(centre, cells, extra=0):
	"""cells {(dx, dy): (left, turns)}; everything else unreachable."""
	left = torch.full((1, W, W), -1, dtype=torch.long)
	turns = torch.full((1, W, W), -1, dtype=torch.long)
	for (dx, dy), (lf, tu) in cells.items():
		left[0, R + dy, R + dx], turns[0, R + dy, R + dx] = lf, tu
	offsets = torch.arange(W) - R
	dy, dx = torch.meshgrid(offsets, offsets, indexing="ij")
	tx, ty = (centre[0] + dx)[None], (centre[1] + dy)[None]
	return left, turns, tx, ty, torch.zeros_like(tx), torch.tensor([extra])


def night(x, strength, town, stakes, hero, win, sortie, on):
	left, turns, tx, ty, tz, extra = win
	decision, h = torch.tensor([0]), torch.tensor([hero])
	feasible = ft.town_return(x, decision, h, extra, left, turns, tx, ty, tz) if on else None
	foes = tuple(v.index_select(0, decision) for v in ft.enemies(x, strength))
	ends = torch.stack([tx, ty, tz], dim=-1).reshape(1, -1, 3)
	v = ft.town_night(x, strength, town, town, stakes, decision, h, foes, ends, None, sortie=sortie, feasible=None if feasible is None else feasible.reshape(1, -1, TO))
	return v.reshape(W, W), feasible


def at(v, dx, dy):
	return float(v[R + dy, R + dx])


def main():
	torch.set_grad_enabled(False)
	# (1) inside, foe 2 tiles off
	for sortie in (False, True):
		x, s, town, stakes = state([(20, 20)], 0, 0, (22, 20))
		win = window((20, 20), {(0, 0): (1500, 0), (-2, 0): (900, 0), (0, -2): (600, 0), (-1, 0): (1400, 1), (0, 2): (850, 0)})
		old, _ = night(x, s, town, stakes, 0, win, sortie, False)
		new, feas = night(x, s, town, stakes, 0, win, sortie, True)
		check(f"(1) sortie={sortie}: today the 900 tile pays ({at(old, -2, 0):.0f})", at(old, -2, 0) < -100)
		check(f"(1) sortie={sortie}: the 900 tile pays 0 ({at(new, -2, 0):.4f})", at(new, -2, 0) == 0.0)
		check(f"(1) sortie={sortie}: the 600 tile as today ({at(new, 0, -2):.1f} = {at(old, 0, -2):.1f})", at(new, 0, -2) == at(old, 0, -2))
		check(f"(1) sortie={sortie}: the town's tile as today", at(new, 0, 0) == at(old, 0, 0))
		check(f"(1) sortie={sortie}: the 850 tile (short by the step alone) as today ({at(new, 0, 2):.1f} = {at(old, 0, 2):.1f}), not feasible", at(new, 0, 2) == at(old, 0, 2) and at(old, 0, 2) < -100 and not bool(feas[0, R + 2, R, 0]))
		check(f"(1) sortie={sortie}: a tile reached tomorrow as today, not feasible", at(new, -1, 0) == at(old, -1, 0) and not bool(feas[0, R, R - 1, 0]))
		check(f"(1) sortie={sortie}: only the 900 tile and the town's are feasible", int(feas.sum()) == 2)
	# (2) one step outside: the town at dx -1 (1400 left there)
	x, s, town, stakes = state([(20, 20)], None, 0, (23, 20))
	win = window((21, 20), {(0, 0): (1500, 0), (-1, 0): (1400, 0), (-2, 0): (900, 0), (0, -2): (600, 0), (0, 2): (1000, 0)})
	old, _ = night(x, s, town, stakes, 0, win, False, False)
	new, feas = night(x, s, town, stakes, 0, win, False, True)
	check(f"(2) outside: the town's tile gains ({at(new, -1, 0):.0f}) as today ({at(old, -1, 0):.0f})", at(new, -1, 0) == at(old, -1, 0) and at(old, -1, 0) > 100)
	check(f"(2) outside: the 1000 tile equals the town tile ({at(new, 0, 2):.0f})", at(new, 0, 2) == at(new, -1, 0))
	check(f"(2) outside: the 900 tile as today ({at(new, -2, 0):.0f}; needs 955)", at(new, -2, 0) == at(old, -2, 0) and not bool(feas[0, R, R - 2, 0]))
	check(f"(2) outside: where it stands equals the town tile ({at(new, 0, 0):.0f}; 1500 >= 1.15 x 100 + 150)", at(new, 0, 0) == at(new, -1, 0))
	check(f"(2) outside: the 600 tile as today ({at(new, 0, -2):.0f})", at(new, 0, -2) == at(old, 0, -2) and not bool(feas[0, R - 2, R, 0]))
	# (3) two towns, hero slot 1 in the town at index 1
	x, s, town, stakes = state([(60, 60), (20, 20)], 1, 1, (22, 20))
	win = window((20, 20), {(0, 0): (1500, 0), (-2, 0): (900, 0), (0, -2): (600, 0)})
	old, _ = night(x, s, town, stakes, 1, win, True, False)
	new, feas = night(x, s, town, stakes, 1, win, True, True)
	check(f"(3) two towns: feasible for the town at index 1 only ({int(feas[..., 0].sum())}, {int(feas[..., 1].sum())})", int(feas[..., 0].sum()) == 0 and int(feas[..., 1].sum()) == 2)
	check(f"(3) two towns: the 900 tile pays 0 ({at(new, -2, 0):.4f}; today {at(old, -2, 0):.0f}), the 600 tile as today", at(new, -2, 0) == 0.0 and at(old, -2, 0) < -100 and at(new, 0, -2) == at(old, 0, -2))
	# (4) a further window: never
	x, s, town, stakes = state([(20, 20)], 0, 0, (22, 20))
	win = window((20, 20), {(0, 0): (1500, 0), (-2, 0): (900, 0)}, extra=1)
	_, feas = night(x, s, town, stakes, 0, win, False, True)
	check("(4) a further window: nothing feasible", int(feas.sum()) == 0)
	print("ALL PASS" if not FAIL else f"FAILED: {FAIL}")
	sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
	main()
