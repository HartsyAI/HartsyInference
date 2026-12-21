"""Offline Dexter-1 episode-logic reference dump for HartsyInference parity. Engine code never imports or runs this.

Runs SteelmanLabs' own code, unchanged, from `dexter_model/episode.py` on seeded made-up histories and writes the inputs and every output as JSON:
  * `place_history_clicks` (the click placement on the control grid) over random cursor/button/scroll rows, rates, hold times and origins,
  * `ObservationHistory` (append, drop, task switches, instruction start, `read_window` with the history rows, input frames and placed buttons),
  * `obs_history_native_offsets` / `map_control_to_native_frame`, `find_input_frame_slots`, `format_task_prompt` / `split_baked_device`.
A call that upstream refuses is recorded as an error with its Python exception type (upstream raises ValueError for every refusal here). Floats are written with Python's shortest round-trip repr.

Upstream: github.com/SteelmanLabs/dexter-1 @ d0599e341. Run in the reference container with no network and the upstream source mounted read-only:
    docker run --rm --network none --memory 3g -v <dexter-1 repo>:/up:ro -v <out dir>:/out -v <this folder>:/tools:ro \
        hartsy-ref:tf562 python -I /tools/dump_dexter_episode_reference.py /up/src/server /out/dexter_episode.json
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

SERVER, OUT = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(SERVER))
torch.set_grad_enabled(False)

from dexter_model import episode  # noqa: E402

rng = np.random.default_rng(2026)


def attempt(call):
    try:
        return {"ok": call()}
    except Exception as error:  # the reference's refusals are part of what is checked
        return {"error": type(error).__name__}


def make_times(count: int, period: float, start: float) -> np.ndarray:
    gaps = period * rng.choice([0.0, 0.5, 1.0, 1.0, 1.0, 1.0, 1.5, 2.0, 3.0], size=count - 1)
    return start + np.concatenate(([0.0], np.cumsum(gaps)))


def make_states(count: int, width: int = 5) -> np.ndarray:
    states = np.zeros((count, width), dtype=np.float32)
    states[:, :2] = rng.uniform(0, 1, (count, 2)).astype(np.float32)
    for dim in (2, 3):
        if dim < width:
            row = 0
            while row < count:
                run = int(rng.integers(1, 9))
                if rng.random() < 0.3:
                    states[row:row + run, dim] = 1.0
                row += run
    if width > 4:
        states[:, 4] = rng.choice([0.0, 0.0, 0.0, 1.0, -1.0], size=count).astype(np.float32)
    return states


placements = []
for _ in range(120):
    hz = int(rng.choice([5, 10, 15, 30]))
    count = int(rng.integers(2, 90))
    period = 1.0 / hz
    times = make_times(count, period, float(rng.uniform(0, 1000)))
    states = make_states(count)
    hold = int(rng.choice([20, 50, 100, 200, 500, 1000]))
    origin = None if rng.random() < 0.6 else float(times[0] - rng.choice([0.0, 0.03, 0.2]))
    src_period = float(rng.choice([period, period * 2, 1.0 / 30]))
    result = attempt(lambda: episode.place_history_clicks(states, times, src_period, hz, hold, origin).tolist())
    placements.append({"states": states.tolist(), "times": times.tolist(), "src_period_s": src_period, "control_hz": hz, "click_hold_ms": hold,
                       "origin_s": origin, "result": result})

histories = []
for _ in range(80):
    hz = int(rng.choice([5, 10, 15]))
    native_fps = int(rng.choice([10, 15, 30]))
    obs_history = int(rng.integers(1, 6))
    stride = int(rng.integers(1, 4))
    offsets = episode.obs_history_native_offsets(obs_history, stride, native_fps, hz)
    kept = int(rng.integers(1, 6))
    stride_ms = int(rng.choice([0, 100, 200, 500]))
    hold = int(rng.choice([50, 100, 200, 400]))
    count = int(rng.integers(1, 70))
    times = make_times(count, 1.0 / hz, float(rng.uniform(0, 500)))
    width = int(rng.choice([5, 5, 5, 4, 3]))
    states = make_states(count, width)
    history = episode.ObservationHistory(offsets, input_frame_stride_ms=stride_ms, frames_kept=kept, control_hz=hz)
    log = []
    for index in range(count):
        frame = None if rng.random() < 0.05 else 1000 + index
        log.append(["append", None if frame is None else int(frame), states[index].astype(np.float64).tolist(), 10 * index, float(times[index])])
        history.append(frame, states[index].astype(np.float64).tolist(), 10 * index, float(times[index]))
    switches = []
    for _switch in range(int(rng.integers(0, 3))):
        frame_id = int(rng.integers(0, max(1, 10 * count)))
        switches.append([frame_id, f"task {frame_id}"])
    switch_results = []
    for frame_id, task in switches:
        switch_results.append(attempt(lambda f=frame_id, t=task: history.switch_task(t, f)))
    reads = []
    for end in sorted({int(rng.integers(0, count)) for _ in range(6)} | {count - 1}):
        def read(e=end):
            window = history.read_window(e, hold)
            return {"frames": window.frames, "input_frame_ids": window.input_frame_ids, "states": window.states,
                    "frame_ids": window.frame_ids, "times": window.times}
        reads.append({"end": end, "result": attempt(read)})
    queries = []
    for frame_id in [0, 5, 10 * count // 2, 10 * count]:
        queries.append({"frame_id": frame_id, "task": history.task_in_force("configured", frame_id),
                        "instruction_start": attempt(lambda f=frame_id: history.instruction_start(f))})
    dropped = None
    if count > 1:
        history.drop_newest()
        dropped = {"length": len(history), "reads": []}
        end = len(history) - 1
        def read_after(e=end):
            window = history.read_window(e, hold)
            return {"frames": window.frames, "input_frame_ids": window.input_frame_ids, "states": window.states,
                    "frame_ids": window.frame_ids, "times": window.times}
        dropped["reads"].append({"end": end, "result": attempt(read_after)})
    histories.append({"offsets": offsets, "obs_history": obs_history, "stride": stride, "native_fps": native_fps, "control_hz": hz,
                      "input_frame_stride_ms": stride_ms, "frames_kept": kept, "click_hold_ms": hold, "log": log, "switches": switches,
                      "switch_results": switch_results, "reads": reads, "queries": queries, "after_drop": dropped})

slots = []
for _ in range(60):
    count = int(rng.integers(1, 7))
    times = np.cumsum(rng.choice([0.0, 0.05, 0.1, 0.1, 0.25], size=count)).tolist()
    stride_ms = int(rng.choice([0, 50, 100, 200, 500]))
    slots.append({"times": times, "stride_ms": stride_ms, "result": list(episode.find_input_frame_slots(times, stride_ms))})

offset_cases = [{"obs_history": h, "stride": s, "native_fps": f, "control_hz": c, "result": episode.obs_history_native_offsets(h, s, f, c)}
                for h in (1, 2, 3, 4, 5) for s in (1, 2, 3) for f in (10, 15, 30) for c in (5, 10, 15, 30)]
tasks = ["Open the settings menu", "Device: Windows 11. Open the settings menu", "Device: macOS. Task: already", "Device:  x. y", "Device: a.b. c", ""]
prompts = []
for task in tasks:
    for device in (None, "Linux", ""):
        for width, height in ((1280, 800), (1920, 1080)):
            prompts.append({"task": task, "device": device, "width": width, "height": height,
                            "result": episode.format_task_prompt(task, device, width, height),
                            "split": list(episode.split_baked_device(task))})
UPSTREAM = {"repo": "SteelmanLabs/dexter-1", "commit": "d0599e341ebfc1e4327d3c1020105bc5c9c7f20e",
            "episode_py_sha256": hashlib.sha256((SERVER / "dexter_model" / "episode.py").read_bytes()).hexdigest()}
OUT.write_text(json.dumps({"torch": torch.__version__, "upstream": UPSTREAM, "placements": placements, "histories": histories, "slots": slots,
                           "offsets": offset_cases, "prompts": prompts}), encoding="utf-8")
print("wrote", OUT, OUT.stat().st_size, "bytes")
