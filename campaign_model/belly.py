"""The critic's belly (the user, 2026-11-19 20:42, e5's spec): ONE parameter B, the mean of a Poisson distribution over
the days ahead, weighting the critic's daily heads in its loss. "the 'belly' of the distribution needs to be at the
point where learning is hard but not impossible due to noise", "a distribution around the 'right' horizon which
increases over time", "the goal is to go up slowly and not assume we know how fast it should be" and "a way to go down
if needed". So B starts at 3.0 (campaign.belly_start) and moves only by BellyRule, on the critic's own held-out results.

belly_weights(B): days 0, 1, 2, ... each take Poisson(k; B) until 1 - end_share of the mass is used, the day that
straddles that point the remainder, the end output exactly end_share; mass past the critic's last day to the end too.
Smooth in B: no jump when the 90% day changes.

R(B, readings): the weighted unexplained share at B's weights, sum_k w_k (u_share_k + g x u_growth_k) / (1 + g) +
end_share x u_end (g: config.growth_weight), u each output's unexplained share on the daily held-out (1 no skill, 0
perfect; no head_scale weight in it): the critic/total_loss_heldout chart, and the rule's ruler."""
from math import exp, lgamma, log

import numpy as np

BELLY_KEYS = ("share", "growth", "end")


def poisson_pmf(k, lam):
	lam = max(float(lam), 1e-9)
	return exp(-lam + k * log(lam) - lgamma(k + 1))


def belly_weights(belly, days, end_share=0.10):
	"""(day weights [days + 1], the end's weight): Poisson(k; belly) day by day until 1 - end_share is used, the
	straddling day the remainder, later days 0; the end end_share, plus any mass that did not fit by the last day."""
	weights, used, room = [], 0.0, 1.0 - float(end_share)
	for k in range(int(days) + 1):
		p = poisson_pmf(k, belly)
		take = min(p, max(room - used, 0.0))
		weights.append(take)
		used += take
	return weights, 1.0 - used


def ninety_day(belly, end_share=0.10, cap=10_000):
	"""The day where B's mass reaches 1 - end_share (the straddling day)."""
	used = 0.0
	for k in range(cap):
		used += poisson_pmf(k, belly)
		if used >= 1.0 - end_share - 1e-12:
			return k
	return cap


def belly_max(days, end_share=0.10, step=0.25, start=1.0):
	"""The largest B on the step grid from start whose 90% day is inside the critic's days."""
	b = float(start)
	while ninety_day(b + step, end_share) <= int(days):
		b += step
	return b


def ruler(readings, belly, days, end_share, growth_weight):
	"""R(B): sum_k w_k (u_share_k + g u_growth_k) / (1 + g) + w_end u_end at B's weights; a day without a reading
	(nan) left out and the days' weights renormalized to their total (the end keeps its share); nan with no reading."""
	weights, end_w = belly_weights(belly, days, end_share)
	share, growth = np.asarray(readings["share"], dtype=np.float64), np.asarray(readings["growth"], dtype=np.float64)
	g = float(growth_weight)
	per_day = (share + g * growth) / (1.0 + g)
	w = np.asarray(weights[: len(per_day)], dtype=np.float64)
	known = np.isfinite(per_day) & (w > 0)
	if not known.any():
		return float("nan")
	day_part = float((w[known] * per_day[known]).sum() / w[known].sum() * w.sum())
	end = float(readings.get("end", float("nan")))
	if end != end:
		return day_part / max(w.sum(), 1e-12)
	return day_part + end_w * end


class BellyRule:
	"""The rule that moves B (e5's spec, 2026-11-19 20:42), its state in the checkpoint (state() / BellyRule(**state)).
	Windows of `window` updates; each window keeps its per-output medians (so R can be read at any B). best: the lowest
	R(B) at the current B so far; a window is a new best when under best by more than new_best (0.2%).
	UP: `patience` windows running with no new best -> B += step (at most belly_max), B_prev and K_best (the best R at
	B_prev) remembered, best at the new B from the last window read at it. DOWN: K = R(B_prev) on the current window
	above K_best by more than down_rise on two windows running -> back to B_prev, and no UP for `cooldown` windows.
	Never below `floor`. Before the first UP there is nothing to go down from. Nothing else moves it."""

	def __init__(self, belly=3.0, days=28, end_share=0.10, growth_weight=0.5, window=20, patience=5, step=0.25, down_rise=0.02, cooldown=20, new_best=0.002,
			floor=1.0, best=None, stale=0, prev=None, k_best=None, rises=0, cool=0, pending=None, windows=0, moves=None, count=None, hold=False):
		self.hold = bool(hold)  # (config.belly_hold, the user 2026-11-20: no UP while held; DOWN as before; never saved: each start sets it from the line)
		self.belly, self.days, self.end_share, self.growth_weight = float(belly), int(days), float(end_share), float(growth_weight)
		self.window, self.patience, self.step, self.down_rise, self.cooldown, self.new_best, self.floor = int(window), int(patience), float(step), float(down_rise), int(cooldown), float(new_best), float(floor)
		self.best, self.stale, self.prev, self.k_best, self.rises, self.cool = best, int(stale), prev, k_best, int(rises), int(cool)
		self.pending = pending if pending is not None else {key: [] for key in BELLY_KEYS}  # (this window's readings)
		# (the window's updates, counted apart from its readings: a window is 20 updates whatever reads them; e5 keeps the daily held-out read every update)
		self.count = int(count) if count is not None else len(self.pending["end"])
		self.windows, self.moves = int(windows), list(moves or [])
		self.top = belly_max(self.days, self.end_share, self.step, self.floor)

	def state(self):
		return {"belly": self.belly, "days": self.days, "end_share": self.end_share, "growth_weight": self.growth_weight, "window": self.window, "patience": self.patience, "step": self.step,
			"down_rise": self.down_rise, "cooldown": self.cooldown, "new_best": self.new_best, "floor": self.floor, "best": self.best, "stale": self.stale, "prev": self.prev,
			"k_best": self.k_best, "rises": self.rises, "cool": self.cool, "pending": self.pending, "windows": self.windows, "moves": self.moves, "count": self.count}

	def r(self, readings, belly=None):
		return ruler(readings, self.belly if belly is None else belly, self.days, self.end_share, self.growth_weight)

	def observe(self, readings, version=None):
		"""One update (readings: {"share": [days + 1], "growth": [days + 1], "end": float}, the daily held-out's unexplained
		shares, nan where unknown; None on an update that did not read the held-outs: counted, nothing kept). At a window's
		end (window updates): the medians of its readings judged; a move's line returned, else None. A window with no
		reading at all is passed over, not judged."""
		self.count += 1
		if readings is not None:
			for key in BELLY_KEYS:
				self.pending[key].append(readings.get(key))
		if self.count < self.window:
			return None
		self.count = 0
		if not self.pending["end"]:
			return None
		medians = {key: np.nanmedian(np.asarray([np.asarray(v, dtype=np.float64) for v in self.pending[key]], dtype=np.float64), axis=0).tolist() if key != "end" else float(np.nanmedian(np.asarray(self.pending[key], dtype=np.float64)))
			for key in BELLY_KEYS}
		self.pending = {key: [] for key in BELLY_KEYS}
		self.windows += 1
		return self.judge(medians, version)

	def judge(self, medians, version=None):
		"""A window's medians: the best, the DOWN check, the UP check; the move's line or None."""
		now = self.r(medians)
		if now != now:
			return None
		if self.best is None or now < self.best * (1.0 - self.new_best):
			self.best, self.stale = now, 0
		else:
			self.stale += 1
		if self.cool > 0:
			self.cool -= 1
		if self.prev is not None and self.k_best is not None:  # (DOWN: did the old days' ruler rise since the step?)
			k = self.r(medians, self.prev)
			self.rises = self.rises + 1 if k == k and k > self.k_best * (1.0 + self.down_rise) else 0
			if self.rises >= 2:
				line = f"belly DOWN {self.belly:.2f} -> {self.prev:.2f}: R({self.prev:.2f}) {k:.4f} above its best {self.k_best:.4f} by more than {self.down_rise:.1%} on two windows; no UP for {self.cooldown} windows"
				self.belly, self.prev, self.k_best, self.rises, self.cool = max(self.floor, float(self.prev)), None, None, 0, self.cooldown
				self.best, self.stale = self.r(medians), 0
				self.moves.append({"version": version, "to": self.belly, "why": "down"})
				return line
		if not self.hold and self.stale >= self.patience and self.cool == 0 and self.belly + self.step <= self.top + 1e-9:  # (UP; never while held)
			line = f"belly UP {self.belly:.2f} -> {self.belly + self.step:.2f}: {self.stale} windows with no new best (best R {self.best:.4f})"
			self.prev, self.k_best = self.belly, self.best
			self.belly = self.belly + self.step
			self.best, self.stale, self.rises = self.r(medians), 0, 0
			self.moves.append({"version": version, "to": self.belly, "why": "up"})
			return line
		return None
