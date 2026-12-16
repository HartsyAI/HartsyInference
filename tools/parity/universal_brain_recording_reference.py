"""Upstream reference for a whole recording: the encoder modules of the release on the windows of a recording that upstream's own preprocessing prepared.

Usage: python -I universal_brain_recording_reference.py <upstream-dir> <model.safetensors> <neuralset-folder> <out.safetensors>

<neuralset-folder> is the output of universal_brain_neuralset_prep.py, run in the `hartsy-ref:universal-brain` image (neuralset 0.5.0's EegExtractor with the release's
config.json, on MNE 1.13.2): x_scaled.npy (channels x samples at 200 Hz after notch, band-pass, resample, RobustScaler) and positions.npy (standard_1005 montage through
neuralset's fsaverage_head_to_mni, MNI305 metres). The encoder is universal_brain_encoder_reference.py's `encode` (upstream modules, CPU float32, torch threads as
reported). Windows: whole windows of 8 s from the start, then one that ends with the recording (the port's choice for the tail; neuralset's segmenter is not part of this
comparison, only its `_overlap_slice` rule of shifting a window back to fit). Saves x_scaled and, for each window, the tokens and the registers, and prints
the per-window times.
"""
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

WINDOW = 1600

upstream, checkpoint, prep_folder, out_path = sys.argv[1:5]
spec = importlib.util.spec_from_file_location("ub_encoder_reference", Path(__file__).with_name("universal_brain_encoder_reference.py"))
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)

scaled = np.load(Path(prep_folder) / "x_scaled.npy")
positions = np.load(Path(prep_folder) / "positions.npy").astype(np.float32)
print("x_scaled", scaled.shape, "positions", positions.shape, "torch threads", torch.get_num_threads())

up = reference.load_upstream(Path(upstream))
weights = load_file(checkpoint)
result = {"x_scaled": torch.tensor(scaled, dtype=torch.float32)}
total = scaled.shape[1]
starts = list(range(0, total - WINDOW + 1, WINDOW))
if starts[-1] + WINDOW < total:
    starts.append(total - WINDOW)
for w, start in enumerate(starts):
    t1 = time.perf_counter()
    window = torch.tensor(scaled[:, start:start + WINDOW], dtype=torch.float32).clamp(-20, 20)[None]
    stages, tokens, encoded, valid, n_time = reference.encode(up, weights, window, torch.tensor(positions)[None])
    result[f"tokens{w}"] = tokens.detach()
    result[f"registers{w}"] = encoded[:, -4:].detach()
    print(f"window {w} (start {start}): tokens {tuple(tokens.shape)}, valid {int(valid.sum())}, {time.perf_counter() - t1:.2f} s")
save_file({k: v.contiguous().float() for k, v in result.items()}, out_path)
