"""CUDA graphs for the campaign learner's update (train.ppo_update): its forward and backward recorded once a batch
size and replayed. Under WSL every op's launch costs: a 64-decision micro-batch's forward and backward were ~2.3 s of
launches against 60 ms of GPU work (2026-10-30, the PC), the learner ~1/8 as fast as both machines' games. Recorded
with the model's fixed windows (model_v2.windows_of: one shape a batch size, no sync with the host; the same outputs),
each replay is a launch or two. The optimizer updates the weights in place, so the graphs always read the current ones.

	Graphs(model).train(inputs)   the outputs, the backward recorded too (torch.cuda.make_graphed_callables)
	Graphs(model).eval(inputs)    the outputs without gradients (the update's first pass)

A batch of another size than the first one recorded, or a model without fixed windows, runs eagerly as before.

A graph may compute fewer windows than every hero slot (window_budget: model_v2.windows_of's budget), the caller having
counted the batch's heroes; its own graph, checked as a step's (StepGraph: against the eager step over every slot)
before the update's first pass uses it (StepGraph.budget_ok).
"""
import contextlib

import torch
from torch import nn


@contextlib.contextmanager
def window_budget(model, budget):
	"""The model's fixed windows (model_v2.windows_of), `budget` of them a batch (None: every hero slot), while a graph
	is recorded or a step runs eagerly: never left set (an eager forward elsewhere, on a batch with more of our heroes,
	would lose some of their windows)."""
	model.fixed_windows, model.window_budget = True, budget
	try:
		yield
	finally:
		model.window_budget = None


class _Flat(nn.Module):
	"""The model with its inputs and outputs as tuples in a fixed order (what a graph's static buffers need). prepare:
	what turns them into the model's inputs first, recorded with it (the update's wire bytes: records.inputs_on_device)."""

	def __init__(self, model, names, outputs, prepare=None):
		super().__init__()
		self.model, self.names, self.outputs, self.prepare = model, names, outputs, prepare

	def forward(self, *tensors):
		inputs = dict(zip(self.names, tensors))
		out = self.model(self.prepare(inputs) if self.prepare is not None else inputs)
		return tuple(out[name] for name in self.outputs)


def _difference(a, b):
	"""The largest difference of two outputs relative to b's largest magnitude (at least 1); inf where their shapes or
	their non-finite entries (a masked table's -inf) differ."""
	a, b = a.detach().float(), b.detach().float()
	if a.shape != b.shape:
		return float("inf")
	if a.numel() == 0:
		return 0.0
	finite = torch.isfinite(b)
	if not torch.equal(torch.isfinite(a), finite) or not torch.equal(torch.where(finite, 0.0, a).nan_to_num(nan=0.0), torch.where(finite, 0.0, b).nan_to_num(nan=0.0)):
		return float("inf")
	return float(torch.where(finite, (a - b).abs(), 0.0).max()) / max(1.0, float(torch.where(finite, b.abs(), 0.0).max()))


def _eager_in_halves(model, inputs, prepare=None):
	"""The model's eager outputs for inputs (the first replay's reference), the rows in halves while the GPU's memory runs
	out (a graph's pool is held beside it: under a memory cap the whole chunk's eager forward did not fit, deploy D1's
	rehearsal, 2026-11-20); the halves' outputs joined. As before when it fits."""
	try:
		return model(prepare(inputs) if prepare is not None else inputs)
	except torch.OutOfMemoryError:
		torch.cuda.empty_cache()
		n = next(iter(inputs.values())).shape[0]
		if n <= 16:
			raise
		half = n // 2
		first = _eager_in_halves(model, {k: v[:half] for k, v in inputs.items()}, prepare)
		second = _eager_in_halves(model, {k: v[half:] for k, v in inputs.items()}, prepare)
		return {name: torch.cat([first[name], second[name]]) for name in first}


class Graphs:
	TOLERANCE = 1e-3  # a first-pass graph that converts its inputs, its outputs against the eager forward's (_difference)
	always_check = False  # (True: every first-pass graph's first replay checked against the eager forward, converting or not)

	def __init__(self, model):
		self.model = model
		self.outputs = None
		self.trained = {}  # (rows, input names) -> the graphed module (forward and backward), or None: its recording failed
		self.evaluated = {}  # (rows, budget, input names) -> [static inputs, static outputs, graph, checked], or None
		self.pool = None
		self.prepare_ok = True  # (False once a graph converting its inputs failed: converted outside from then on)

	@staticmethod
	def usable(model, device):
		return device.type == "cuda" and hasattr(model, "fixed_windows")

	def _order(self, inputs, prepare=None):
		"""The inputs' names (sorted) and tensors in that order; the model's output names once (its first call)."""
		if self.outputs is None:
			was = self.model.training
			self.model.eval()
			with torch.no_grad():
				self.outputs = tuple(self.model(prepare(inputs) if prepare is not None else inputs))  # (the model's output names, in its order)
			self.model.train(was)
		names = tuple(sorted(inputs))
		return names, tuple(inputs[name] for name in names)

	def train(self, inputs):
		"""The model's outputs for inputs (a dict on the GPU), its backward through the recorded graph."""
		self.model.fixed_windows = True
		names, args = self._order(inputs)
		key = (args[0].shape[0], names)
		if key not in self.trained:
			try:
				flat = _Flat(self.model, names, self.outputs)
				# (allow_unused_input: parameters no output reaches, e.g. a head's the loss leaves out, failed the capture: "the
				# differentiated Tensor ... appears to not have been used", 2026-10-30)
				self.trained[key] = torch.cuda.make_graphed_callables(flat, tuple(a.detach().clone() for a in args), num_warmup_iters=3, allow_unused_input=True)
			except Exception as error:  # (eager from then on, at this size)
				self.trained[key] = None
				print(f"campaign graphs: no training graph at {key[0]} rows ({type(error).__name__}: {str(error)[:200]}): eager", flush=True)
		graphed = self.trained[key]
		if graphed is None:
			return self.model(inputs)
		return dict(zip(self.outputs, graphed(*args)))

	def eval(self, inputs, budget=None, prepare=None):
		"""The model's outputs for inputs without gradients (copies: the next replay overwrites the graph's). budget: the
		windows a batch (window_budget), a graph of its own; every slot's if that one could not be recorded. prepare:
		what turns inputs into the model's, recorded in the graph and its first replay checked against the eager forward
		(the same windows); done here, outside, from then on if that failed."""
		if prepare is not None and not self.prepare_ok:
			inputs, prepare = prepare(inputs), None
		self.model.fixed_windows = True
		names, args = self._order(inputs, prepare)
		key = (args[0].shape[0], budget, names)
		what = f"first-pass graph at {key[0]} rows, {budget or 'all'} windows" + (", converting its inputs" if prepare is not None else "")
		if key not in self.evaluated:
			try:
				static = tuple(a.detach().clone() for a in args)
				flat = _Flat(self.model, names, self.outputs, prepare)
				with window_budget(self.model, budget):
					side = side_stream()
					side.wait_stream(torch.cuda.current_stream())
					with torch.cuda.stream(side), torch.no_grad():
						for _ in range(2):
							flat(*static)
					torch.cuda.current_stream().wait_stream(side)
					graph = torch.cuda.CUDAGraph()
					with torch.no_grad(), torch.cuda.graph(graph, pool=self.pool):
						out = flat(*static)
				self.pool = graph.pool()
				self.evaluated[key] = [static, out, graph, prepare is None and not self.always_check]
			except Exception as error:
				self.evaluated[key] = None
				print(f"campaign graphs: no {what} ({type(error).__name__}: {str(error)[:200]}): {'converted outside' if prepare is not None else 'every slot' if budget else 'eager'}", flush=True)
		entry = self.evaluated[key]
		if entry is None:
			if prepare is not None:
				self.prepare_ok = False
				return self.eval(prepare(inputs), budget)
			if budget is not None:
				return self.eval(inputs)
			with torch.no_grad():
				return self.model(inputs)
		static, out, graph, checked = entry
		for buffer, value in zip(static, args):
			buffer.copy_(value)
		graph.replay()
		result = {name: value.clone() for name, value in zip(self.outputs, out)}
		if not checked:
			with torch.no_grad(), window_budget(self.model, budget):
				eager = _eager_in_halves(self.model, inputs, prepare)
			worst = max((_difference(result[name], eager[name]) for name in self.outputs), default=0.0)
			if not worst <= self.TOLERANCE:  # (nan: differs)
				self.evaluated[key], self.prepare_ok = None, False
				print(f"campaign graphs: the {what} differs from the eager forward ({worst:.1e} of the largest): converted outside from now on", flush=True)
				return {name: eager[name] for name in self.outputs}
			entry[3] = True
			print(f"campaign graphs: {what}: recorded and checked (outputs within {worst:.1e} of the eager forward's)", flush=True)
		return result


_SIDE_STREAMS = {}  # device index -> the one warm-up stream of this process (side_stream)


def side_stream():
	"""The recordings' warm-up stream, one a device for the process (the card leak of 2026-11-24: a new torch.cuda.Stream
	at every recording left the cuBLAS workspace PyTorch keeps for each (handle, stream) behind, ~0.19 GiB of the default
	pool a cycle at ~6 recordings, unreachable from Python and never freed; the census saw 0.07 -> 0.33 -> 0.52 GiB
	allocated with 0.08 reachable and no private pool alive). The warm-ups run one at a time, each after the current
	stream (wait_stream), so one stream serves them all."""
	device = torch.cuda.current_device()
	stream = _SIDE_STREAMS.get(device)
	if stream is None:
		stream = _SIDE_STREAMS[device] = torch.cuda.Stream()
	return stream


RETRY_EVERY = 4  # eager steps between a failed recording and the next try
RETRY_MAX = 6


class StepGraph:
	"""A micro-batch's whole training step recorded as one CUDA graph: the model's forward, the loss (fn) and the backward,
	its gradient added into the parameters' .grad (the tensors there when it was recorded: the caller zeroes them in
	place, never to None). One replay instead of the ~1,000 kernels the loss and its backward launched outside the
	model's graph (Graphs.train), ~45 of a 76 s update on the PC (2026-10-31).

		StepGraph(model, fn).run(inputs, batch)  fn's outputs past the loss (copies), or None: not recorded (eager then)

	fn(out, batch) -> (loss, *outputs): tensors only, nothing read to the host. forward(inputs) -> out: the model's
	(default), or another pass over it (model_v2.forward_steps: a micro-batch of sequences). A graph is recorded per
	shape of the inputs and the batch, and checked the first time against the eager step on the same micro-batch (its
	gradient and outputs); one that differs, that could not be recorded or whose check found no memory, is dropped for
	good and the caller steps eagerly."""

	TOLERANCE = 1e-3  # the largest gradient difference, relative to the largest gradient (TF32 matmuls: ~1e-3 each)

	def __init__(self, model, fn, forward=None):
		self.model, self.fn, self.forward = model, fn, forward or model
		self.entries = {}  # (shape signature, window budget) -> {"inputs", "batch", "outputs", "graph", "checked"} or None
		# A budget graph's check (against the eager step over every slot): None before the first, then whether it held;
		# the update uses budgets while not False, and in its first pass (no check there) once True
		self.budget_ok = None
		self.prepare_ok = True  # (False once a graph converting its inputs failed: converted outside from then on)
		# A recording that failed is tried again (joint9 2026-11-18: one update's data left an autograd graph alive at the
		# first capture, "a stale reference to the default stream from warmup", and every later step of the process ran
		# eager): its None entries cleared every RETRY_EVERY eager steps, at most RETRY_MAX times
		self.eager_calls, self.retries = 0, 0

	@staticmethod
	def signature(*dicts):
		return tuple(tuple(sorted((name, tuple(value.shape), value.dtype) for name, value in d.items())) for d in dicts)

	def run(self, inputs, batch, budget=None, prepare=None):
		"""budget: the windows of the step (window_budget), a graph of its own; every slot's (the graph without a budget)
		once one with a budget failed its check or could not be recorded. prepare: what turns inputs into the model's
		(the update's wire bytes: records.inputs_on_device), recorded in the graph; done here, outside, once a graph with
		it failed its check or could not be recorded."""
		self.model.fixed_windows = True
		if prepare is not None and not self.prepare_ok:
			inputs, prepare = prepare(inputs), None
		if self.budget_ok is False:
			budget = None
		key = self.signature(inputs, batch) + (budget,)
		if key not in self.entries:
			self.entries[key] = self._record(inputs, batch, budget, prepare)
		entry = self.entries[key]
		if entry is None and self.eager_calls >= RETRY_EVERY and self.retries < RETRY_MAX:
			self.eager_calls, self.retries = 0, self.retries + 1
			print(f"campaign step graph: recording again (try {self.retries + 1} of {RETRY_MAX + 1})", flush=True)
			self.entries = {k: v for k, v in self.entries.items() if v is not None}
			self.prepare_ok = True
			return self.run(inputs, batch, budget, prepare)
		if entry is None:
			self.eager_calls += 1
			if prepare is not None:
				self.prepare_ok = False
				return self.run(prepare(inputs), batch, budget)
			return None if budget is None else self.run(inputs, batch)
		for name, value in inputs.items():
			entry["inputs"][name].copy_(value)
		for name, value in batch.items():
			entry["batch"][name].copy_(value)
		if not entry["checked"]:
			return self._first(entry, key, inputs, batch, budget, prepare)
		entry["graph"].replay()
		return tuple(None if o is None else o.clone() for o in entry["outputs"])

	def _params(self):
		return [p for p in self.model.parameters() if p.requires_grad]

	def _record(self, inputs, batch, budget=None, prepare=None):
		import gc

		gc.collect()  # (an earlier eager step's or check's autograd graph in a reference cycle: freed before the warm-up)
		if torch.cuda.is_available():
			torch.cuda.synchronize()
		params, before = self._params(), None
		try:
			for p in params:
				if p.grad is None:
					p.grad = torch.zeros_like(p)
			before = [p.grad.clone() for p in params]  # (the minibatch's gradient so far: the warm-up adds to it)
			with window_budget(self.model, budget):
				static_inputs = {name: value.detach().clone() for name, value in inputs.items()}
				static_batch = {name: value.detach().clone() for name, value in batch.items()}
				side = side_stream()
				side.wait_stream(torch.cuda.current_stream())
				with torch.cuda.stream(side):
					for _ in range(2):  # (the allocator and the libraries' choices settle before the recording)
						loss, *rest = self.fn(self.forward(prepare(static_inputs) if prepare is not None else static_inputs), static_batch)
						loss.backward()
						del loss, rest  # (every output of the warm-up let go: none of its autograd graph alive at the capture)
				torch.cuda.current_stream().wait_stream(side)
				for p, g in zip(params, before):
					p.grad.copy_(g)
				graph = torch.cuda.CUDAGraph()
				with torch.cuda.graph(graph):
					loss, *outputs = self.fn(self.forward(prepare(static_inputs) if prepare is not None else static_inputs), static_batch)
					loss.backward()
			return {"inputs": static_inputs, "batch": static_batch, "outputs": tuple(None if o is None else o.detach() for o in outputs), "graph": graph, "checked": False}
		except Exception as error:
			if before is not None:  # (a warm-up cut short left its part added, maybe still running on its stream)
				torch.cuda.synchronize()
				for p, g in zip(params, before):
					p.grad.copy_(g)
			print(f"campaign step graph: not recorded{f' at {budget} windows' if budget else ''}{', converting its inputs' if prepare is not None else ''} ({type(error).__name__}: {str(error)[:300]}): {'converted outside' if prepare is not None else 'every slot' if budget else 'eager steps'}", flush=True)
			return None

	def _first(self, entry, key, inputs, batch, budget=None, prepare=None):
		"""The first replay, checked against the eager step on the same micro-batch (over every hero slot: a budget is
		set only while recording; its inputs converted outside); the gradient added either way."""
		params = self._params()
		try:
			loss, *eager_outputs = self.fn(self.forward(prepare(inputs) if prepare is not None else inputs), batch)
			eager = torch.autograd.grad(loss, params, allow_unused=True)
			del loss
		except torch.OutOfMemoryError as error:
			# The eager step beside the recorded one's pool did not fit (2026-11-01: joint7's first update, under the 27 GB
			# cap, a run's end): the graph is dropped, its pool freed once the caller lets go of it, and the caller steps
			# eagerly (nothing was added to .grad)
			self.entries[key] = None
			print(f"campaign step graph: no memory for its check ({str(error)[:160]}): dropped, eager steps", flush=True)
			return None
		before = [p.grad.clone() for p in params]
		entry["graph"].replay()
		recorded = [p.grad - b for p, b in zip(params, before)]
		scale = max(float(g.abs().max()) for g in eager if g is not None) + 1e-12
		worst = max(float(((r - (g if g is not None else torch.zeros_like(r))).abs().max())) for r, g in zip(recorded, eager)) / scale
		outputs = tuple(None if o is None else o.clone() for o in entry["outputs"])
		output_diff = max((float((o - e.detach()).abs().max()) for o, e in zip(outputs, eager_outputs) if o is not None and e is not None), default=0.0)
		windows = (f" at {budget} windows" if budget else "") + (", converting its inputs," if prepare is not None else "")
		if worst > self.TOLERANCE or output_diff > self.TOLERANCE or not all(torch.isfinite(r).all() for r in recorded):
			for p, b, g in zip(params, before, eager):  # (this micro-batch's gradient: the eager one)
				p.grad.copy_(b if g is None else b + g)
			self.entries[key] = None
			if prepare is not None:  # (the conversion first: the steps go on as they were, converted outside)
				self.prepare_ok = False
			elif budget:
				self.budget_ok = False
			print(f"campaign step graph{windows}: differs from the eager step (gradient {worst:.1e}, outputs {output_diff:.1e} of the largest): {'converted outside from now on' if prepare is not None else 'every slot from now on' if budget else 'eager steps'}", flush=True)
			return tuple(None if e is None else e.detach() for e in eager_outputs)
		entry["checked"] = True
		if budget:
			self.budget_ok = True
		print(f"campaign step graph{windows}: recorded and checked (gradient within {worst:.1e} of the eager step's, outputs {output_diff:.1e})", flush=True)
		return outputs
