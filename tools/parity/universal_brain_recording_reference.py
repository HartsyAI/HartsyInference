"""Upstream reference for a whole recording: neuralset's EEG preprocessing through MNE, then 8 s windows through the upstream encoder modules.

Usage: python -I universal_brain_recording_reference.py <mne-source-dir> <upstream-dir> <model.safetensors> <eeg.npy> <positions.npy> <out.safetensors>

<eeg.npy> is channels x samples in volts, <positions.npy> channels x 3 (see universal_brain_edf_to_npy.py); the recording's rate is read from RATE below
(160 Hz for the PhysioNet motor-imagery files). Preprocessing mirrors universal_brain_preprocess_reference.py; the encoder is
universal_brain_encoder_reference.py's `encode` (upstream modules, CPU float32). Saves the first WINDOWS windows: the scaled input,
the tokens and the registers of each.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

RATE = 160.0
TARGET = 200.0
WINDOW = 1600
WINDOWS = 2

mne_dir, upstream, checkpoint, eeg_path, pos_path, out_path = sys.argv[1:7]
sys.path.insert(0, mne_dir)
import mne  # noqa: E402
from sklearn.preprocessing import RobustScaler  # noqa: E402

spec = importlib.util.spec_from_file_location("ub_encoder_reference", Path(__file__).with_name("universal_brain_encoder_reference.py"))
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)

x_in = np.load(eeg_path).astype(np.float64)
positions = np.load(pos_path).astype(np.float32)
info = mne.create_info([f"c{i}" for i in range(len(x_in))], RATE, "eeg")
raw = mne.io.RawArray(x_in.copy(), info, verbose=False)
notch = []
nyquist = RATE / 2
for base in (50.0, 60.0):
    harmonics = np.arange(base, min(nyquist, 301), base).tolist()
    notch.extend(f for f in harmonics if f * 1.0025 + 0.5 < nyquist)
raw = raw.notch_filter(notch, picks="all", phase="zero", filter_length="auto", n_jobs=1, verbose=False)
raw.filter(0.1, 75.0, picks="all", skip_by_annotation=("edge", "bad_acq_skip"), n_jobs=1, verbose=False)
raw = raw.resample(TARGET, n_jobs=1, verbose=False)
scaled = RobustScaler().fit_transform(raw._data.T).T
print("notch", notch, "scaled", scaled.shape)

up = reference.load_upstream(Path(upstream))
weights = load_file(checkpoint)
result = {"x_scaled": torch.tensor(scaled, dtype=torch.float32)}
for w in range(WINDOWS):
    window = torch.tensor(scaled[:, w * WINDOW:(w + 1) * WINDOW], dtype=torch.float32).clamp(-20, 20)[None]
    stages, tokens, encoded, valid, n_time = reference.encode(up, weights, window, torch.tensor(positions)[None])
    result[f"tokens{w}"] = tokens.detach()
    result[f"registers{w}"] = encoded[:, -4:].detach()
    print(f"window {w}: tokens {tuple(tokens.shape)}, valid {int(valid.sum())}")
save_file({k: v.contiguous().float() for k, v in result.items()}, out_path)
