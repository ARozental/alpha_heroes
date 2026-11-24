"""tb_mix_r.py <run log> <destination folder> [seconds]: (e5 for the user, 2026-11-24 01:40) stage 3's own charts from
joint10r's log lines (the learner's tb_filter passes only the NK2 held-outs; this needs no restart), one point an update,
step = the version the update made:
  mix/nk2_heldout, mix/nk2_heldout_vs_baseline (the hold rule's reading, at its due reads), mix/nk2_daily_heldout,
  mix/nk2_daily_vs_baseline, mix/own_heldout_<preset>, mix/own_heldout_vs_baseline_<preset>, mix/own_share (the share by
  games in force), mix/weight_share (our games' rows over all), mix/G (the take in whole NK2 games), mix/own_games,
  mix/own_wanted, mix/hold_crossings, mix/critic_moved (1: the critic's hash changed in the update), mix/policy_frozen
  (1 each update the run went on: the frozen policy's hash is asserted inside the update, a moved policy stops the run). Its own event file (suffix .mixcharts); at a start the old one
  is removed and every point written again. Only reads the log."""
import re
import sys
import time
from pathlib import Path

from tensorboard.compat.proto import event_pb2, summary_pb2
from tensorboard.summary.writer.event_file_writer import EventFileWriter

src, dest = Path(sys.argv[1]), Path(sys.argv[2])
period = float(sys.argv[3]) if len(sys.argv) > 3 else 60
dest.mkdir(parents=True, exist_ok=True)
for old in dest.glob("*.mixcharts"):
	old.unlink()
writer = EventFileWriter(str(dest), filename_suffix=".mixcharts")
TAKE = re.compile(r"stage critic_mix take \(version (\d+)\): G ([\d.]+) NK2 games' worth \((\d+) rows.*?own (\d+) games of (\d+) wanted at share ([\d.]+) \((\d+) rows.*?weight share ([\d.]+)")
HELD = re.compile(r"NK2 held-out ([\d.]+) \(baseline ([\d.]+), ([+-][\d.]+)\)")
DAILY = re.compile(r"NK2 daily held-out ([\d.]+) \(baseline ([\d.]+), ([+-][\d.]+);")
OWN = re.compile(r"own held-out (\S+) ([\d.]+) \(baseline ([\d.]+), ([+-][\d.]+)\)")
TAIL = re.compile(r"share ([\d.]+), hold crossings (\d+); the critic's hash before the update (\S+), after (\S+)")
done = set()


def put(tag, value, step):
	e = event_pb2.Event(wall_time=time.time(), step=int(step), summary=summary_pb2.Summary(value=[summary_pb2.Summary.Value(tag=tag, simple_value=float(value))]))
	writer.add_event(e)


while True:
	version = None
	try:
		for line in open(src, errors="replace"):
			m = TAKE.search(line)
			if m:
				version = int(m.group(1))
				if version not in done:
					put("mix/G", float(m.group(2)), version); put("mix/own_games", int(m.group(4)), version); put("mix/own_wanted", int(m.group(5)), version)
					put("mix/weight_share", float(m.group(8)), version)
				continue
			if "stage critic_mix readings" in line and version is not None and version not in done:
				h = HELD.search(line)
				if h:
					put("mix/nk2_heldout", float(h.group(1)), version); put("mix/nk2_heldout_vs_baseline", float(h.group(3)), version)
				d = DAILY.search(line)
				if d:
					put("mix/nk2_daily_heldout", float(d.group(1)), version); put("mix/nk2_daily_vs_baseline", float(d.group(3)), version)
				for o in OWN.finditer(line):
					put(f"mix/own_heldout_{o.group(1)}", float(o.group(2)), version); put(f"mix/own_heldout_vs_baseline_{o.group(1)}", float(o.group(4)), version)
				t = TAIL.search(line)
				if t:
					put("mix/own_share", float(t.group(1)), version); put("mix/hold_crossings", int(t.group(2)), version)
					put("mix/critic_moved", float(t.group(3) != t.group(4)), version)
				put("mix/policy_frozen", 1.0, version)
				done.add(version)
				print(f"v{version} written", flush=True)
	except Exception as error:  # noqa: BLE001 (a partial last line: next period)
		print(f"read: {error}", flush=True)
	writer.flush()
	time.sleep(period)
