"""Reference for Audio/Dsp/Filtering: neuralset's EEG preprocessing run through MNE's own filter code.

Usage: python -I universal_brain_preprocess_reference.py <mne-source-dir> <out.safetensors>
<mne-source-dir> is an unpacked MNE source tree (v1.13.2); it is put on sys.path and nothing is installed.
Mirrors neuralset EegExtractor._preprocess_raw (neuroai 48fad9f8): notch of the mains harmonics, band-pass, resample, RobustScaler.
"""
import sys

import numpy as np
from safetensors.numpy import save_file

mne_dir, out_path = sys.argv[1], sys.argv[2]
sys.path.insert(0, mne_dir)
import mne  # noqa: E402
from mne.filter import create_filter  # noqa: E402
from sklearn.preprocessing import RobustScaler  # noqa: E402

SFREQ = 256.0
TARGET = 200.0
rng = np.random.default_rng(1234)
n = int(36 * SFREQ)
t = np.arange(n) / SFREQ
channels = []
for c in range(3):
    noise = np.cumsum(rng.standard_normal(n)) * 0.05
    x = (
        2.0 * np.sin(2 * np.pi * (9.0 + c) * t + c)
        + 0.8 * np.sin(2 * np.pi * 50.0 * t + 0.3 * c)
        + 0.6 * np.sin(2 * np.pi * 60.0 * t)
        + 0.01 * (c + 1) * t
        + noise
        + rng.standard_normal(n)
    )
    channels.append(x * (1e-6 * (c + 1)) + 3e-6 * c)
x_in = np.stack(channels)

info = mne.create_info(["Cz", "Pz", "Fz"], SFREQ, "eeg")
raw = mne.io.RawArray(x_in.copy(), info, verbose=False)

notch = []
nyquist = SFREQ / 2
for base in (50.0, 60.0):
    harmonics = np.arange(base, min(nyquist, 301), base).tolist()
    notch.extend(f for f in harmonics if f * 1.0025 + 0.5 < nyquist)
raw = raw.notch_filter(notch, picks="all", phase="zero", filter_length="auto", n_jobs=1, verbose=False)
x_notch = raw.get_data().copy()
raw.filter(0.1, 75.0, picks="all", skip_by_annotation=("edge", "bad_acq_skip"), n_jobs=1, verbose=False)
x_band = raw.get_data().copy()
raw = raw.resample(TARGET, n_jobs=1, verbose=False)
x_res = raw.get_data().copy()
scaler = RobustScaler()
x_scaled = scaler.fit_transform(raw._data.T).T

out = {
    "x_in": x_in,
    "x_notch": x_notch,
    "x_band": x_band,
    "x_res": x_res,
    "x_scaled": x_scaled,
    "notch_freqs": np.array(notch),
    "kernel_notch": create_filter(None, SFREQ, (np.array(notch) + np.array(notch) / 400 + 0.5), (np.array(notch) - np.array(notch) / 400 - 0.5), l_trans_bandwidth=0.5, h_trans_bandwidth=0.5, verbose=False),
    "kernel_band": create_filter(None, SFREQ, 0.1, 75.0, verbose=False),
    "kernel_high": create_filter(None, SFREQ, 0.1, None, verbose=False),
    "kernel_low": create_filter(None, SFREQ, None, 75.0, verbose=False),
    "scaler_center": scaler.center_,
    "scaler_scale": scaler.scale_,
}


def extra_rate(prefix, sfreq, seconds, seed):
    """One channel at another sample rate through the same chain: 160 Hz upsamples to 200 Hz (PhysioNet's motor set; 75 Hz plus its transition ends exactly at
    Nyquist), 1000 Hz downsamples with both mains bases (300 Hz is then in the notch list twice)."""
    gen = np.random.default_rng(seed)
    count = int(seconds * sfreq)
    tt = np.arange(count) / sfreq
    x = 2e-6 * np.sin(2 * np.pi * 10.0 * tt) + 1e-6 * np.sin(2 * np.pi * 50.0 * tt) + 8e-7 * np.sin(2 * np.pi * 60.0 * tt) + 5e-7 * np.sin(2 * np.pi * 300.0 * tt) \
        + 1e-6 * np.cumsum(gen.standard_normal(count)) * 0.05 + 1e-6 * gen.standard_normal(count)
    r = mne.io.RawArray(x[None].copy(), mne.create_info(["Cz"], sfreq, "eeg"), verbose=False)
    freqs = []
    for base in (50.0, 60.0):
        freqs.extend(f for f in np.arange(base, min(sfreq / 2, 301), base).tolist() if f * 1.0025 + 0.5 < sfreq / 2)
    r = r.notch_filter(freqs, picks="all", phase="zero", filter_length="auto", n_jobs=1, verbose=False)
    notched = r.get_data().copy()
    r.filter(0.1, 75.0, picks="all", skip_by_annotation=("edge", "bad_acq_skip"), n_jobs=1, verbose=False)
    r = r.resample(TARGET, n_jobs=1, verbose=False)
    final = RobustScaler().fit_transform(r._data.T).T
    return {prefix + "_in": x[None], prefix + "_notch": notched, prefix + "_final": final, prefix + "_notch_freqs": np.array(freqs)}


out.update(extra_rate("r160", 160.0, 40.0, 160))
out.update(extra_rate("r1000", 1000.0, 34.0, 1000))
save_file({k: np.ascontiguousarray(v, dtype=np.float64) for k, v in out.items()}, out_path)
print({k: v.shape for k, v in out.items()}, "mne", mne.__file__)
