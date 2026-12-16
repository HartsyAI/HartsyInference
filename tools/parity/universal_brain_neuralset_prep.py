"""Preprocessing of one recording by upstream's own code: neuralset's EegExtractor (`_preprocess_raw`, configured from the release's config.json) on MNE.
Runs inside the `hartsy-ref:universal-brain` image (neuralset 0.5.0, MNE 1.13.2, scikit-learn, CPU torch); see tools/parity/README or the PARITY row.

Usage (container): python -I universal_brain_neuralset_prep.py <config.json> <eeg.npy> <channels.txt> <rate Hz> <out folder>
  eeg.npy       channels x samples in volts (universal_brain_edf_to_npy.py)
  channels.txt  one channel name per line
Writes <out>/x_scaled.npy (channels x samples at the extractor's frequency, float64, after the extractor: notch, band-pass, resample, RobustScaler; the clamp is
applied per window by the caller), <out>/positions.npy (MNE standard_1005 montage, then neuralset's fsaverage_head_to_mni; metres) and prints the
notch list the extractor used, the extractor's timing and the neuralset and MNE versions.
"""
import importlib.metadata
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import mne
import numpy as np
from neuralset.extractors import channels as ns_channels, neuro

config_path, eeg_path, names_path, rate, out = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), Path(sys.argv[5])
out.mkdir(parents=True, exist_ok=True)
settings = json.loads(Path(config_path).read_text())["brain_model_config"]["tokenizers"]["eeg"]["extractor"]
keep = ("frequency", "picks", "filter", "notch_filter", "scaler", "clamp", "channel_order", "filter_method", "on_filter_too_long", "mne_cpus", "baseline", "apply_proj", "drop_bads")
extractor = neuro.EegExtractor(**{k: v for k, v in settings.items() if k in keep})
print("neuralset", importlib.metadata.version("neuralset"), "mne", mne.__version__, "extractor", {k: getattr(extractor, k) for k in ("frequency", "filter", "notch_filter", "scaler", "clamp")})

names = [n.strip() for n in Path(names_path).read_text().split("\n") if n.strip()]
x = np.load(eeg_path).astype(np.float64)
montage = mne.channels.make_standard_montage("standard_1005")
lookup = {n.upper(): n for n in montage.ch_names}
raw = mne.io.RawArray(x.copy(), mne.create_info([lookup[n.upper()] for n in names], rate, "eeg"), verbose=False)
raw.set_montage(montage, verbose=False)
head = np.stack([ch["loc"][:3] for ch in raw.info["chs"]])
mni = mne.transforms.apply_trans(ns_channels.fsaverage_head_to_mni(), head)

t0 = time.perf_counter()
ta = extractor._preprocess_raw(raw, SimpleNamespace(frequency=rate))
seconds = time.perf_counter() - t0
data = np.asarray(ta.data, dtype=np.float64)
print(f"x_scaled {data.shape}, extractor {seconds:.2f} s")
np.save(out / "x_scaled.npy", data)
np.save(out / "positions.npy", mni.astype(np.float32))
