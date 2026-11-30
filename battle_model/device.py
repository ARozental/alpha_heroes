"""Fixed tensors on a model's device, made once per device instead of once per forward.

torch.tensor(values, device=...) or a CPU tensor's .to(device) inside a forward is a copy from the CPU, and on Apple's
GPU such a copy waits for every kernel queued before it: 21 of them were three quarters of a battle training step's
time (2026-10-29: a step of 256 decisions 508 -> 376 ms with them made once).
"""
import contextlib
import functools
import os
import sys
import threading
import time

import torch

# PyTorch's allocator on Apple's GPU frees the buffers it caches only above its low watermark, by default 1.4 x the
# recommended working set (24.9 GB on the 24 GB M4): a joint run's two learners kept 10 and 4.3 GB and the machine
# compressed memory at 2 GB/s. At 0.2 (3.6 GB, a soft limit: a process may use more) the same run's swap-in fell 12.4 ->
# 0.6 MB/s and its campaign updates took 16% less a decision, the battle updates as fast (2026-10-30,
# docs/performance_2026-10-29.md). Read when a process first uses the GPU: the processes it spawns inherit it; a value
# already in the environment is kept.
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.2")


@functools.lru_cache(maxsize=None)
def _constant(values, device, dtype):
	return torch.tensor(values, dtype=dtype, device=device)


def constant(values, device, dtype=None):
	"""torch.tensor(values, dtype=dtype, device=device) for a flat sequence of fixed values, made once per device."""
	return _constant(tuple(values), torch.device(device), dtype)


@functools.lru_cache(maxsize=None)
def moved(tensor, device):
	"""tensor.to(device) for a module-level constant tensor (cached by identity), moved once per device."""
	return tensor.to(device)


def use_fused(optimizer):
	"""Adam's (AdamW's) fused kernel on a GPU: one kernel for all the parameters instead of a few per parameter tensor
	(the battle model's 185: a step 1.7 ms instead of 21 ms on Apple's GPU, 2026-10-29). Called after load_state_dict
	too, which restores the saved groups' settings (fused off); the fused kernel keeps its step counts on the device."""
	params = [p for group in optimizer.param_groups for p in group["params"]]
	if not params or params[0].device.type not in ("mps", "cuda"):
		return optimizer
	for group in optimizer.param_groups:
		group["fused"], group["foreach"] = True, None
	for state in optimizer.state.values():
		if torch.is_tensor(state.get("step")):
			state["step"] = state["step"].to(device=params[0].device, dtype=torch.float32)
	return optimizer


def sync(device):
	"""Waits for the work queued on device (a GPU runs asynchronously): for timing its parts."""
	if device.type == "mps":
		torch.mps.synchronize()
	elif device.type == "cuda":
		torch.cuda.synchronize()


def _objc_pool():
	"""libobjc's (objc_autoreleasePoolPush, objc_autoreleasePoolPop) on macOS, else None."""
	if sys.platform != "darwin":
		return None
	try:
		import ctypes

		lib = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
		lib.objc_autoreleasePoolPush.restype = ctypes.c_void_p
		lib.objc_autoreleasePoolPop.argtypes = [ctypes.c_void_p]
		lib.objc_autoreleasePoolPop.restype = None
		return lib.objc_autoreleasePoolPush, lib.objc_autoreleasePoolPop
	except Exception:  # noqa: BLE001 (no pool: as before)
		return None


_OBJC_POOL = _objc_pool()


@contextlib.contextmanager
def autorelease_pool():
	"""An Objective-C autorelease pool around the block, on macOS; nothing elsewhere. Apple's GPU driver hands PyTorch
	command buffers and compute encoders that are autoreleased, and a Python thread has no run loop to drain its pool:
	they stay until the thread ends. The Mac trainer, 9 h up, held 15,340,221 AGXG16XFamilyComputeContext (2.45 GB),
	83,139 command buffers and 38,823 pages of pool content on its main thread (e5 2026-11-30, `heap -s`; the campaign
	model's forward on a living thread leaves 3 to 4 a batch, none inside a pool: b1_work/e5_readings/mac_run/
	mps_leak_model.py). PyTorch keeps its own references to what it still uses, so the pop frees only the leftovers.
	Pushed and popped on the calling thread; a pool is its thread's."""
	if _OBJC_POOL is None:
		yield
		return
	token = _OBJC_POOL[0]()
	try:
		yield
	finally:
		_OBJC_POOL[1](token)


def _libproc():
	"""libproc's proc_pid_rusage on macOS, else None."""
	if sys.platform != "darwin":
		return None
	try:
		import ctypes

		call = ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage
		call.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
		call.restype = ctypes.c_int
		return call, ctypes
	except Exception:  # noqa: BLE001 (no reading: as before)
		return None


_LIBPROC = _libproc()


def footprint_gb(pid=None):
	"""A process's physical footprint in GB on macOS (this process's by default), None elsewhere or when it cannot be
	read: Activity Monitor's Memory, the GPU's share and the compressed pages included (rusage_info_v0's
	ri_phys_footprint: the eighth 64-bit field after the 16-byte uuid). The Mac's budget is counted in it (e5
	2026-11-30: the resident size leaves the GPU's memory out)."""
	if _LIBPROC is None:
		return None
	call, ctypes = _LIBPROC
	info = (ctypes.c_uint64 * 64)()  # (v0 is 12 words; room to spare)
	if call(os.getpid() if pid is None else int(pid), 0, ctypes.byref(info)) != 0:
		return None
	return info[9] / 2**30


_HIGHS = [0.0, 0.0, 0.0]  # (the sampler's: the highest footprint, GPU live and GPU held since the last note_memory)
_SAMPLER = []  # (its one thread, once started)
SAMPLE_SECONDS = 0.05


def _memory_now():
	"""(footprint, the GPU's live tensors, the GPU's held memory) of this process in GB."""
	mps = torch.backends.mps.is_available()
	return (footprint_gb() or 0.0, torch.mps.current_allocated_memory() / 2**30 if mps else 0.0, torch.mps.driver_allocated_memory() / 2**30 if mps else 0.0)


def _sample_memory():
	"""The sampler's loop: _HIGHS raised to what the process holds, every SAMPLE_SECONDS. torch.mps keeps no peak of its
	own, and a part's end is after its tensors are let go (e5 2026-11-30: 0.3 GB live at every part's end beside 4.4 to
	6.5 GB held; what was live inside a part was not read)."""
	while True:
		try:
			with autorelease_pool():
				now = _memory_now()
			for index in range(3):
				if now[index] > _HIGHS[index]:
					_HIGHS[index] = now[index]
		except Exception:  # noqa: BLE001
			pass
		time.sleep(SAMPLE_SECONDS)


def _start_sampler():
	if not _SAMPLER:
		_SAMPLER.append(threading.Thread(target=_sample_memory, name="memory-sampler", daemon=True))
		_SAMPLER[0].start()


def note_memory(peaks, name):
	"""On macOS, peaks[name] = the highest (footprint, the GPU's live tensors, the GPU's held memory) in GB since the
	note before this one (sampled every SAMPLE_SECONDS by a thread started at the first note, and read here), kept as
	the highest over the calls with this name; name None: the sampler's highs dropped, nothing kept (an update's
	start). Nothing off macOS. A reading for the update's memory line (memory_line), never an error."""
	if _LIBPROC is None:
		return
	try:
		_start_sampler()
		now = tuple(max(a, b) for a, b in zip(_memory_now(), _HIGHS))
		_HIGHS[:] = [0.0, 0.0, 0.0]
		if name is not None:
			peaks[name] = tuple(max(a, b) for a, b in zip(peaks.get(name, (0.0, 0.0, 0.0)), now))
	except Exception:  # noqa: BLE001
		pass


def release_mps(device):
	"""On Apple's GPU: the allocator's cached blocks given back, at a hand-over between an update's parts. The card's
	are at the same places (torch.cuda.empty_cache: before the policy's update, after its prepass, after its probes);
	Apple's were not, and the policy's steps ran beside 4.4 to 6.5 GB held with 0.3 GB live at every part's end
	(e5 2026-11-30, the update's memory line). Nothing on another device."""
	if getattr(device, "type", None) == "mps":
		torch.mps.empty_cache()


def memory_line(peaks):
	"""'name footprint/live/held ...' of note_memory's peaks, in the order noted."""
	return "  ".join(f"{name} {a:.1f}/{b:.1f}/{c:.1f}" for name, (a, b, c) in peaks.items())
