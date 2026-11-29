import struct
import zlib

import numpy as np

from campaign_model import constants as c
from campaign_model.records import HEADER, IN_LAYOUT, collect, decode_inputs
from campaign_model.schema import random_inputs


def wire(x, b):
	return b"".join(np.ascontiguousarray(x[name][b]).astype(w).tobytes() for name, _, w, _, _ in IN_LAYOUT)


def message(x, n):
	"""A records message as AlphaMapAI::sendRecords writes it: each decision's inputs compressed on their own."""
	out = b"AMZ2" + struct.pack("<I", n)
	for b in range(n):
		inputs = wire(x, b)
		packed = zlib.compress(inputs, 1)
		out += HEADER.pack(b + 1, int(x["g_kind"][b]), b, 7, 1, 5, -1, -0.5, *([0.25] * c.N_VALUE_OFFSETS), 1, len(inputs)) + struct.pack("<I", len(packed)) + packed
	return out


def old_message(x, n):
	"""A records message as AlphaMapAI::sendRecords wrote it before 2026-10-29: the whole message compressed."""
	raw = b"AMR1" + struct.pack("<I", n)
	for b in range(n):
		inputs = wire(x, b)
		raw += HEADER.pack(b + 1, int(x["g_kind"][b]), b, 7, 1, 5, -1, -0.5, *([0.25] * c.N_VALUE_OFFSETS), 1, len(inputs)) + inputs
	return b"AMZ1" + struct.pack("<I", len(raw)) + zlib.compress(raw)


def test_records_round_trip():
	x = random_inputs(3, seed=4)
	for make in (message, old_message):
		game = collect({"g0:RED": [make(x, 3)], "g0:RED:done": [b'{"errors": 0}'], "g0:ledger": [b'{"day": 1, "players": []}']})
		assert [d.day for d in game.decisions] == [1, 2, 3] and game.decisions[0].flags == 1 and game.done == {"RED": {"errors": 0}}
		assert 1 in game.ledgers
		decoded = decode_inputs(game.decisions)
		for name, value in x.items():
			assert np.array_equal(decoded[name], value), name


def test_a_records_message_cut_short_is_left_out():
	x = random_inputs(2, seed=5)
	whole = message(x, 2)
	game = collect({"g:RED": [whole[: len(whole) - 100]], "g:ledger": [b'{"day": 1, "players": []}']})
	assert game.damaged == 1 and game.decisions == []


def test_a_damaged_records_message_is_left_out_not_the_game():
	from campaign_model.records import collect

	game = collect({"g:RED": [b"AMZ1\x10\x00\x00\x00" + b"\x78\x9c\x01"], "g:ledger": [b'{"day": 1, "players": []}']})
	assert game.damaged == 1 and game.decisions == [] and 1 in game.ledgers


def test_a_damaged_ledger_snapshot_is_left_out_not_the_game():
	from campaign_model.records import collect

	game = collect({"g:ledger": [b'{"day": 1, "players": []}', b'{"day": 2, "players": [{"color": 0,']})
	assert game.damaged == 1 and list(game.ledgers) == [1]


def test_inputs_decoded_on_a_device_are_the_inputs():
	"""(2026-10-30) The training update sends the bytes as recorded to the GPU and cuts and converts them there
	(records.inputs_on_device): the same inputs as decode_inputs gives on the CPU."""
	import numpy as np
	import torch

	from campaign_model.records import decode_inputs, decode_wire, inputs_on_device
	from campaign_model.schema import random_inputs
	from campaign_model.tests.test_model import encoded
	from campaign_model.tests.test_train import decisions_for
	from campaign_model.model import CampaignModel

	model = CampaignModel(dim=32, cell_dim=16, layers=1).eval()
	x = random_inputs(5, seed=3)
	decisions = [d.__class__(**{**d.__dict__, "inputs": encoded(x, b)}) for b, d in enumerate(decisions_for(model, x))]
	want = decode_inputs(decisions)
	device = "mps" if torch.backends.mps.is_available() else "cpu"
	got = inputs_on_device(torch.from_numpy(decode_wire(decisions)).to(device))
	assert set(got) == set(want)
	for name in want:
		assert got[name].shape == want[name].shape and str(got[name].dtype).replace("torch.", "") == {"bool": "bool", "int64": "int64", "float32": "float32"}[str(want[name].dtype)]
		np.testing.assert_array_equal(got[name].cpu().numpy(), want[name])


def test_the_heroes_counted_from_the_wire_are_the_inputs_ones():
	"""(2026-11-03) A batch's heroes, counted on the host for the window budget (train.batch_heroes), from the bytes as
	sent the same as from the decoded inputs."""
	import numpy as np

	from campaign_model import constants as c
	from campaign_model.model import CampaignModel
	from campaign_model.records import decode_inputs, decode_wire, heroes_in
	from campaign_model.schema import random_inputs
	from campaign_model.tests.test_model import encoded
	from campaign_model.tests.test_train import decisions_for

	model = CampaignModel(dim=32, cell_dim=16, layers=1).eval()
	x = random_inputs(5, seed=4)
	x["h_present"][:, : c.OWN_HEROES] = np.arange(c.OWN_HEROES)[None, :] < np.array([0, 1, 3, 8, 2])[:, None]
	x["h_present"][:, c.OWN_HEROES :] = True  # (others' heroes: not counted)
	decisions = [d.__class__(**{**d.__dict__, "inputs": encoded(x, b)}) for b, d in enumerate(decisions_for(model, x))]
	assert heroes_in(decode_inputs(decisions)).tolist() == [0, 1, 3, 8, 2]
	assert heroes_in(decode_wire(decisions)).tolist() == [0, 1, 3, 8, 2]


def test_the_wire_inflated_into_its_rows_is_what_zlib_and_a_join_gave(monkeypatch):
	"""(2026-11-03) decode_wire inflates each record straight into its row (libz through ctypes, or zlib.decompress
	where libz does not load), into a buffer of the caller's or its own: the bytes the join of zlib.decompress gave,
	a schema 9 record (no memory) given zeros there; a record of another size refused."""
	import zlib

	import numpy as np
	import pytest

	from campaign_model import records
	from types import SimpleNamespace  # (what decode_wire reads of a Decision: its inputs)

	from campaign_model.records import IN_BYTES, MEM_BYTES, decode_wire, padded
	from campaign_model.schema import random_inputs
	from campaign_model.tests.test_model import encoded

	x = random_inputs(4, seed=7)
	blobs = [encoded(x, b) for b in range(4)]
	blobs[2] = zlib.compress(zlib.decompress(blobs[2])[: IN_BYTES - MEM_BYTES])  # (schema 9: before the memory)
	decisions = [SimpleNamespace(inputs=blob) for blob in blobs]
	want = np.frombuffer(b"".join(padded(zlib.decompress(blob)) for blob in blobs), dtype=np.uint8).reshape(4, IN_BYTES)
	for inflate in (records._inflater(), None):
		if inflate is None:  # (the fallback, where libz does not load)
			monkeypatch.setattr(records.ctypes, "CDLL", lambda *_: (_ for _ in ()).throw(OSError("no libz")))
			monkeypatch.setattr(records, "_INFLATE", None)
		out = np.full((4, IN_BYTES), 255, dtype=np.uint8)
		assert decode_wire(decisions, out=out) is out
		np.testing.assert_array_equal(out, want)
		np.testing.assert_array_equal(decode_wire(decisions), want)
		with pytest.raises((ValueError, zlib.error)):
			decode_wire([SimpleNamespace(inputs=zlib.compress(bytes(100)))])
		with pytest.raises((ValueError, zlib.error)):
			decode_wire([SimpleNamespace(inputs=zlib.compress(bytes(IN_BYTES + 1)))])
	assert records._INFLATE is not None


def test_a_record_with_nk2s_advice_reads_back_with_it():
	"""AMZ2 with RECORD_ADVICE: the advice's three integers right after the header (AlphaMapAI::sendRecords)."""
	import struct
	import zlib

	from campaign_model import constants as c
	from campaign_model.records import ADVICE, ADVICE_FIELDS, HEADER, IN_BYTES, parse_records

	raw = bytes(IN_BYTES)
	packed = zlib.compress(raw, 1)
	values = [0.5] * c.N_VALUE_OFFSETS
	plain = HEADER.pack(3, c.DecisionKind.TURN, 0, 7, c.ActionType.MOVE, 12, -1, -0.5, *values, 0, IN_BYTES) + struct.pack("<I", len(packed)) + packed
	advised = HEADER.pack(3, c.DecisionKind.TURN, 1, 7, c.ActionType.MOVE, 12, -1, -0.5, *values, ADVICE, IN_BYTES) + ADVICE_FIELDS.pack(c.ActionType.BUILD, 40, -1) + struct.pack("<I", len(packed)) + packed
	decisions = parse_records("RED", b"AMZ2" + struct.pack("<I", 2) + plain + advised)
	assert decisions[0].advice is None and decisions[1].advice == (c.ActionType.BUILD, 40, -1)
	assert decisions[1].index == 12 and zlib.decompress(decisions[1].inputs) == raw


def test_a_record_with_nk2s_plan_reads_back_with_it():
	"""AMZ2 with RECORD_PLAN: each hero slot's target (x, y, z, days as int16, priority as float) after the advice's
	fields, or right after the header without them (a plan beside an advice ours could not match)."""
	import struct
	import zlib

	from campaign_model import constants as c
	from campaign_model.records import ADVICE, ADVICE_FIELDS, HEADER, IN_BYTES, PLAN, PLAN_FIELDS, parse_records

	packed = zlib.compress(bytes(IN_BYTES), 1)
	values = [0.5] * c.N_VALUE_OFFSETS
	plan = []
	for h in range(c.OWN_HEROES):
		plan += [h, 2 * h, h % 2, 1, 0.5 * h] if h < 3 else [-1, -1, -1, 0, 0.0]
	both = HEADER.pack(3, c.DecisionKind.TURN, 0, 7, c.ActionType.MOVE, 12, -1, -0.5, *values, ADVICE | PLAN, IN_BYTES) + ADVICE_FIELDS.pack(c.ActionType.BUILD, 40, -1) + PLAN_FIELDS.pack(*plan) + struct.pack("<I", len(packed)) + packed
	alone = HEADER.pack(3, c.DecisionKind.TURN, 1, 7, c.ActionType.END, 0, -1, -0.5, *values, PLAN, IN_BYTES) + PLAN_FIELDS.pack(*plan) + struct.pack("<I", len(packed)) + packed
	decisions = parse_records("RED", b"AMZ2" + struct.pack("<I", 2) + both + alone)
	assert decisions[0].advice == (c.ActionType.BUILD, 40, -1) and decisions[1].advice is None
	assert decisions[0].plan == decisions[1].plan == tuple(plan) and len(plan) == PLAN_FIELDS.size // 12 * 5
	assert decisions[1].action_type == c.ActionType.END and zlib.decompress(decisions[1].inputs) == bytes(IN_BYTES)


def test_one_input_on_a_device_is_that_input_of_them_all():
	"""(2026-11-03) records.input_on_device (the update's g_players beside graphs converting the rest): what
	inputs_on_device gives for that name, for every name."""
	import torch

	from campaign_model.model import CampaignModel
	from campaign_model.records import IN_LAYOUT, decode_wire, input_on_device, inputs_on_device
	from campaign_model.schema import random_inputs
	from campaign_model.tests.test_model import encoded
	from campaign_model.tests.test_train import decisions_for

	x = random_inputs(3, seed=8)
	decisions = [d.__class__(**{**d.__dict__, "inputs": encoded(x, b)}) for b, d in enumerate(decisions_for(CampaignModel(dim=32, cell_dim=16, layers=1).eval(), x))]
	wire = torch.from_numpy(decode_wire(decisions))
	every = inputs_on_device(wire)
	for name, *_ in IN_LAYOUT:
		assert torch.equal(input_on_device(wire, name), every[name]), name


def test_the_teachers_shadow_messages_are_set_aside_never_decisions():
	"""config.nk2_teacher_shadow (a test): the client's draw beside every record, "<COLOR>~kept" its records and
	"<COLOR>:keep" its serials a day: collect keeps them in game.shadow; the decisions are every record's alone."""
	x = random_inputs(3, seed=4)
	game = collect({"g:RED": [message(x, 3)], "g:RED~kept": [message(x, 2)], "g:RED:keep": [b"[[1, [1, 3]]]"], "g:ledger": [b'{"day": 1}']})
	assert len(game.decisions) == 3 and game.damaged == 0 and set(game.ledgers) == {1}
	assert set(game.shadow) == {"RED~kept", "RED:keep"} and game.shadow["RED:keep"] == [b"[[1, [1, 3]]]"]


def test_the_teachers_draw_settings_come_from_the_config_and_the_games_seed():
	"""config.nk2_teacher_keep r: the client's environment (r, a seed from the game's, the shadow switch); 0: nothing."""
	from campaign_model.config import CampaignConfig
	from campaign_model.play import teacher_keep_settings

	assert teacher_keep_settings(CampaignConfig(), 5) == ()
	on = dict(teacher_keep_settings(CampaignConfig(nk2_teacher_keep=2), 5))
	assert on == {"ALPHA_MAP_TEACHER_KEEP": "2", "ALPHA_MAP_TEACHER_SEED": str(5 * 7919 + 23), "ALPHA_MAP_TEACHER_SHADOW": "0", "ALPHA_MAP_TEACHER_LIGHT": "0", "ALPHA_MAP_TEACHER_PAIRS": "0"}
	assert dict(teacher_keep_settings(CampaignConfig(nk2_teacher_keep=2, nk2_teacher_light=True), 5))["ALPHA_MAP_TEACHER_LIGHT"] == "1"
	assert dict(teacher_keep_settings(CampaignConfig(nk2_teacher_keep=2, nk2_teacher_shadow=True), 5))["ALPHA_MAP_TEACHER_SHADOW"] == "1"


def test_a_narrow_record_widens_back_exactly_and_every_reader_gives_the_wide_rows_inputs():
	"""config.nk2_narrow (e5 for the user, 2026-11-20): narrow_record then wide_bytes gives the wide row's bytes exactly;
	decode_inputs, heroes_in and inputs_on_device (its chunk kept narrow, decode_wire_narrow) give the wide rows' inputs;
	a value outside its tensor's narrow type keeps the record wide; a mixed chunk reads through decode_wire."""
	import dataclasses

	import torch

	from campaign_model.records import NARROW_BYTES, Decision, decode_wire_narrow, heroes_in, inputs_on_device, is_narrow, narrow_record, padded, wide_bytes
	from campaign_model.records import decode_wire as wire_rows

	x = random_inputs(6, seed=7)
	for name in x:  # (values the narrow types hold: small, non-negative, -1 where a tensor's none is -1)
		if np.asarray(x[name]).dtype.kind in "iu":
			x[name] = np.clip(np.asarray(x[name]), -1, 3)
	rows = [Decision("RED", 1, 0, b, 7, 1, 5, -1, -0.5, (0.25,) * c.N_VALUE_OFFSETS, 1, zlib.compress(wire(x, b), 1)) for b in range(6)]
	narrow = []
	for d in rows:
		blob, ok = narrow_record(d.inputs)
		assert ok and blob[:2] == b"N1"
		n = dataclasses.replace(d, inputs=blob)
		assert wide_bytes(n) == padded(zlib.decompress(d.inputs)) and is_narrow(n)
		narrow.append(n)
	a, b = decode_inputs(rows), decode_inputs(narrow)
	assert all(np.array_equal(a[k], b[k]) and a[k].dtype == b[k].dtype for k in a)
	ww, nw = wire_rows(rows), decode_wire_narrow(narrow)
	assert nw.shape[1] == NARROW_BYTES and np.array_equal(heroes_in(ww), heroes_in(nw))
	t1, t2 = inputs_on_device(torch.from_numpy(ww)), inputs_on_device(torch.from_numpy(nw))
	assert all(torch.equal(t1[k], t2[k]) and t1[k].dtype == t2[k].dtype for k in t1)
	assert np.array_equal(wire_rows(narrow[:3] + rows[3:]), ww)  # (a mixed chunk: the narrow ones widened in decode_wire)
	big = dict(x)
	big["g_day"] = np.full_like(np.asarray(x["g_day"]), 100000)  # (outside g_day's narrow type)
	wide = Decision("RED", 1, 0, 0, 7, 1, 5, -1, -0.5, (0.25,) * c.N_VALUE_OFFSETS, 1, zlib.compress(wire(big, 0), 1))
	blob, ok = narrow_record(wide.inputs)
	assert not ok and blob is wide.inputs
	from campaign_model.records import narrow_misses  # (e5 2026-11-20: which tensors keep a record wide, named)

	found = narrow_misses(wide.inputs)
	assert list(found) == ["g_day"] and found["g_day"][1] == 100000 and found["g_day"][3] < 100000
	assert narrow_misses(rows[0].inputs) == {} and narrow_misses(narrow[0].inputs) == {}


def test_a_schema_22_narrow_row_reads_as_its_inputs_with_no_last_seen_row():
	"""(schema 23, b1 2026-11-28) a narrow NK2 row made before the ls_* (it ends where ls_present starts) decodes, on the CPU and the
	card path, to the inputs it was made from, with every ls_* at 0 (checked on the run's own schema-22 nk2_heldout rows too)."""
	from types import SimpleNamespace

	import torch

	from campaign_model.records import NARROW_SHORT_RECORDS, NARROW_TAG, _NARROW_AT, _STARTS, decode_wire_narrow, inputs_on_device, narrow_row

	from campaign_model.schema import empty_inputs

	x = empty_inputs(2)  # (the fills, then a few values as a game has them; random_inputs' do not fit the narrow types)
	x["g_day"][:] = [3, 17]
	x["h_present"][:, [0, 9]] = True
	x["h_owner"][:, 9] = c.OWNER_SELF + 1
	x["h_pos"][:, 9] = [12, 20, 0]
	x["h_army_creature"][:, 9, 0] = 13
	x["h_army_count"][:, 9, 0] = 4
	x["t_present"][:, 1] = True
	rows = []
	for b in range(2):
		wide = b"".join(np.ascontiguousarray(x[name][b].astype(wire)).tobytes() for name, _, wire, _, _ in IN_LAYOUT)
		narrow = narrow_row(np.frombuffer(wide, dtype=np.uint8))
		assert narrow is not None
		cut = narrow[: _NARROW_AT["ls_present"][0]]
		assert len(cut) in NARROW_SHORT_RECORDS and len(wide) - len(narrow) != 0 and _STARTS["ls_present"] < len(wide)
		rows.append(SimpleNamespace(inputs=NARROW_TAG + zlib.compress(cut)))
	cpu = decode_inputs(rows)
	card = inputs_on_device(torch.from_numpy(decode_wire_narrow(rows)))
	for name in x:
		assert np.array_equal(cpu[name], x[name].astype(cpu[name].dtype)), name
		assert np.array_equal(card[name].numpy(), x[name].astype(cpu[name].dtype)), name
