"""nk2check.py (b1, e5's gate of 2026-11-24 02:44): one all-Nullkiller2 game recorded on this machine with the installed
AlphaTeacherAI (3 days), slimmed and checked exactly as the NK2 stream does (supply.Runner.nk2: slim, history_problem), its
records decoded with the code's schema. PASS = no history problem and the decode works."""
import random, time
import torch
from battle_model import play as battle_play
from campaign_model.config import CampaignConfig
from campaign_model.nk2_stream import history_problem, slim
from campaign_model.play import GameRun, make_map, nk2_settings, teacher_keep_settings, window_settings
from campaign_model.scorer import s_rows_inputs
from dataclasses import replace
config = replace(CampaignConfig(), nk2_teacher_keep=2, nk2_teacher_light=True, nk2_inputs=False, further_windows=1, window_budget=6.0, unseen_exits=True)
seed = 424242
t0 = time.time()
map_name = make_map(seed, 2, 36, config.levels, config.water)[0]
settings = window_settings(config) + nk2_settings(config, seed) + teacher_keep_settings(config, seed)
game_run = GameRun(battle_play.SOCKET_DIR / "teacher-none.sock", map_name, 56, seed, max_seconds=300, battle_ai="BattleAI", game_key="gate", settings=settings, teacher=True)
try:
	while not game_run.poll():
		time.sleep(0.25)
	game, info = game_run.result()
finally:
	game_run.terminate()
	(battle_play.USER_DIR / (map_name + ".vmap")).unlink(missing_ok=True)
print(f"the game: {info.status}, {time.time() - t0:.0f} s, {len(game.decisions)} decisions")
game.days = 56
s = slim(game, random.Random(seed * 7919 + 17))
problem = history_problem(s)
x = s_rows_inputs(s.decisions[:16], torch.device("cpu"))
print(f"history check: {problem!r}; decoded {len(s.decisions)} slim decisions, {len(x)} input tensors (t_saving {tuple(x['t_saving'].shape) if 't_saving' in x else 'absent'})")
print("GATE", "PASS" if problem is None else "FAIL")
