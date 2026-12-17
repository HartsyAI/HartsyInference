"""Channel positions for `hartsy signal`, by upstream's own route: a standard_1005 montage set on the recording (MNE head frame, metres), then
neuralset's `fsaverage_head_to_mni` (MNE's fsaverage-trans.fif), which is how the release's EEG tokenizer gets its MNI305 positions
(`position_extractor.coord_frame: mni`, neuralset ChannelPositions).

Usage: python -I universal_brain_positions.py <mne-source-dir> <channels.txt> <out positions.npy>
<mne-source-dir> is an unpacked MNE source tree (v1.13.2), put on sys.path; nothing is installed. channels.txt lists the channel names, one per line.
"""
import sys
from pathlib import Path

import numpy as np

mne_dir, names_file, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, mne_dir)
import mne  # noqa: E402

names = [n.strip() for n in names_file.read_text().split("\n") if n.strip()]
montage = mne.channels.make_standard_montage("standard_1005")
lookup = {n.upper(): n for n in montage.ch_names}
missing = [n for n in names if n.upper() not in lookup]
if missing:
    raise SystemExit(f"not in the standard_1005 montage: {missing}")
raw = mne.io.RawArray(np.zeros((len(names), 10)), mne.create_info([lookup[n.upper()] for n in names], 200.0, "eeg"), verbose=False)
raw.set_montage(montage, verbose=False)
head = np.stack([ch["loc"][:3] for ch in raw.info["chs"]])
trans = np.array(mne.read_trans(Path(mne_dir) / "mne" / "data" / "fsaverage" / "fsaverage-trans.fif")["trans"], dtype=np.float64)
mni = mne.transforms.apply_trans(trans, head)
assert np.abs(mni).max() < 0.2, f"positions are not in metres (abs max {np.abs(mni).max()})"
np.save(out, mni.astype(np.float32))
print(f"{len(names)} channels, MNI305 metres, abs max {np.abs(mni).max():.4f}")
