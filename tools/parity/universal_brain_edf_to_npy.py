"""Turns one EDF recording into the two .npy files `hartsy signal` reads: the signal (channels x samples, volts) and the
channel positions (channels x 3, fsaverage metres) matched by name in an electrode table (MNE's fsaverage_1005.tsv).

Usage: python -I universal_brain_edf_to_npy.py <recording.edf> <fsaverage_1005.tsv> <out-folder>

Standard library plus numpy; reads plain EDF and continuous EDF+ only (the annotation channel is skipped; EDF+D, with gaps between records, is not handled). Channels whose name has no row in the table are dropped and named.
These positions are in the table's own frame (fsaverage metres); for the positions upstream's route gives (a standard_1005 montage through
fsaverage-trans.fif, as the release's EEG tokenizer does) use universal_brain_positions.py, which the recording parity run takes. Written for the run in the Universal Brain PR (PhysioNet EEG Motor Movement/Imagery S001R01, Open Data Commons Attribution 1.0).
"""
import sys
from pathlib import Path

import numpy as np


def read_edf(path: Path):
    raw = path.read_bytes()
    header_bytes = int(raw[184:192])
    records = int(raw[236:244])
    duration = float(raw[244:252])
    count = int(raw[252:256])
    offset = 256

    def column(width):
        nonlocal offset
        values = [raw[offset + i * width: offset + (i + 1) * width].decode("latin1").strip() for i in range(count)]
        offset += count * width
        return values

    labels = column(16)
    column(80)  # transducer
    dimension = column(8)
    pmin = [float(v) for v in column(8)]
    pmax = [float(v) for v in column(8)]
    dmin = [float(v) for v in column(8)]
    dmax = [float(v) for v in column(8)]
    column(80)  # prefilter
    per_record = [int(v) for v in column(8)]
    assert offset + count * 32 == header_bytes, "unexpected EDF header size"
    data = np.frombuffer(raw[header_bytes:], dtype="<i2")
    record_length = sum(per_record)
    data = data[: records * record_length].reshape(records, record_length)
    signals = {}
    start = 0
    for i, label in enumerate(labels):
        block = data[:, start:start + per_record[i]].reshape(-1).astype(np.float64)
        start += per_record[i]
        if label == "EDF Annotations":
            continue
        scale = (pmax[i] - pmin[i]) / (dmax[i] - dmin[i])
        physical = (block - dmin[i]) * scale + pmin[i]
        unit = {"uV": 1e-6, "mV": 1e-3, "V": 1.0}[dimension[i]]
        signals[label] = (physical * unit, per_record[i] / duration)
    return signals


def main():
    edf, table, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    rows = {}
    for line in table.read_text().splitlines()[1:]:
        name, x, y, z = line.split("\t")
        rows[name.upper()] = (float(x), float(y), float(z))
    names, series, coords, dropped, rate = [], [], [], [], None
    for label, (values, hz) in read_edf(edf).items():
        name = label.strip(".").upper()
        if name not in rows:
            dropped.append(label)
            continue
        assert rate in (None, hz), "channels with different rates are not handled"
        rate = hz
        names.append(name)
        series.append(values)
        coords.append(rows[name])
    np.save(out / "eeg.npy", np.stack(series).astype(np.float32))
    positions = np.array(coords, dtype=np.float32)
    assert np.abs(positions).max() < 0.2, f"the electrode table is not in metres (abs max {np.abs(positions).max()})"
    np.save(out / "positions.npy", positions)
    (out / "channels.txt").write_text("\n".join(names))
    print(f"{len(names)} channels at {rate} Hz, {len(series[0])} samples ({len(series[0]) / rate:.1f} s); dropped {dropped}")


if __name__ == "__main__":
    main()
