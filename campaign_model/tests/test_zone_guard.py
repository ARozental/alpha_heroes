"""features._feature_zone_guard: the wandering monster guarding a listed object, a level a row (e5 2026-11-29: the two
grids were stacked channel-first and reshaped level-first, so an underground object's guard was read from the surface's
hit points and never seen; a surface guard's hit points came from the underground's power)."""
import types

import torch

from campaign_model import constants as c
from campaign_model import features as ft


def _inputs():
	t = types.SimpleNamespace(
		quantity_counts=torch.tensor(ft.QUANTITY_COUNTS, dtype=torch.float32),
		fight_value=torch.arange(c.CREATURE_VOCAB + 1, dtype=torch.float32) + 1.0,  # (creature i fights at i + 1)
		creature_health=(torch.arange(c.CREATURE_VOCAB + 1, dtype=torch.float32) + 1.0) * 100.0,  # (and has 100 (i + 1) hit points)
	)
	levels, side = c.MAP_LEVELS, c.MAP_TILES
	creature = torch.full((1, levels, side, side), -1, dtype=torch.long)
	count = torch.zeros((1, levels, side, side), dtype=torch.long)
	creature[0, 0, 5, 6], count[0, 0, 5, 6] = 3, 2  # the surface: creature 3 (power 4 a head) next to the object at (x 5, y 5)
	creature[0, 1, 20, 21], count[0, 1, 20, 21] = 9, 4  # the underground: creature 9 (power 10 a head) next to (x 20, y 20)
	x = {
		"tile_creature": creature, "tile_count": count, "tile_flags": torch.zeros((1, levels, side, side), dtype=torch.long),
		"g_map": torch.tensor([[side, side]]),
		"m_object": torch.tensor([[53, 53, 53, -1]]),
		"m_pos": torch.tensor([[[5, 5, 0], [20, 20, 1], [20, 20, 0], [0, 0, 0]]]),  # (x, y, level); the third: the underground guard's cell, on the surface
		"m_flags": torch.tensor([[c.OBJECT_GUARDED, c.OBJECT_GUARDED, c.OBJECT_GUARDED, 0]]),
	}
	return x, t


def test_each_level_reads_its_own_monsters():
	x, t = _inputs()
	power, health, around = ft._feature_zone_guard(x, t)
	surface, under = ft.QUANTITY_COUNTS[2] * 4.0, ft.QUANTITY_COUNTS[4] * 10.0  # (typical counts of quantity ids 2 and 4)
	assert power[0].tolist() == [surface, under, 0.0, 0.0]  # (the surface cell above the underground guard sees nothing in its 3 x 3)
	assert health[0].tolist() == [ft.QUANTITY_COUNTS[2] * 400.0, ft.QUANTITY_COUNTS[4] * 1000.0, 0.0, 0.0]
	assert around[0, 0] == surface and around[0, 1] == under  # (the window's worst monster, each on its own level)
	assert around[0, 2] == surface and around[0, 3] == 0  # (a flagged object with none next to it: the window's; not flagged: 0)
