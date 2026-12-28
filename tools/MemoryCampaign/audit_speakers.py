"""Audit existing CaseRunner Kokoro and PocketTTS results without launching inference.

Run audit_speakers.py CLI RESULT_DIRECTORY MANIFEST [MANIFEST ...] from the
original working directory with unchanged binaries, assets and path spelling.
Overlapping manifests count once per fingerprint. The CSV contains only case
IDs, speaker IDs and measurements. Identical PCM warrants investigation, not
a quality judgment. An unmatched folder can mean the original inputs changed.
"""

import argparse
from array import array
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import sys
import wave

from followup import STATUSES


def stamp(path):
    """CaseRunner.FileStamp uses absolute paths and UTC DateTime ticks."""
    path = Path(os.path.abspath(path))
    if not path.is_file():
        return f"{path}|missing"
    info = path.stat()
    return f"{path}|{info.st_size}|{info.st_mtime_ns // 100 + 621355968000000000}"


def binaries(cli):
    if not cli.is_file():
        raise ValueError("The original CLI apphost is required.")
    libraries = sorted(cli.parent.glob("HartsyInference*.dll"), key=lambda f: f.name.encode("utf-16-be"))
    return "\n".join(map(stamp, [cli, *libraries]))


def fingerprint(build, work):
    """Match System.Text.Json's Workload record order, defaults and string escaping."""
    settings = {key: work[key] for key in ("Modality", "Model", "Root", "Files", "Arguments", "Extension")}
    settings.update(Backend=work.get("Backend", "cpu"), TimeoutSeconds=work.get("TimeoutSeconds", 600))
    if work.get("HostGuard") is not None:
        guard = dict(MinimumRamMiB=2048, MinimumCommitMiB=2048, LaunchRamMiB=None,
                     LaunchCommitMiB=None, WaitSeconds=0, MaximumProcessMiB=None)
        if work["HostGuard"].keys() - guard.keys():
            raise ValueError("Unknown HostGuard field.")
        guard.update(work["HostGuard"])
        if guard["MaximumProcessMiB"] is None:
            del guard["MaximumProcessMiB"]
        settings["HostGuard"] = guard
    compact = json.dumps(settings, separators=(",", ":"), ensure_ascii=False)
    compact = compact.replace('\\"', r'\u0022')
    compact = re.sub(r"[<>&'+\x60\x7f-\U0010ffff]", lambda m: "".join(
        f"\\u{n:04X}" for (n,) in struct.iter_unpack(">H", m[0].encode("utf-16-be"))), compact)
    sources = "\n".join(map(stamp, work["Files"]))
    return hashlib.sha256(f"{build}\n{compact}\n{sources}".encode()).hexdigest().upper()


def pcm(path):
    """Decode mono PCM16 and hash the samples only. Ignore WAV metadata."""
    length = path.stat().st_size
    with path.open("rb") as file:
        header = file.read(12)
        if len(header) < 12 or int.from_bytes(header[4:8], "little") + 8 != length:
            raise ValueError("Invalid RIFF length")
        file.seek(0)
        with wave.open(file, "rb") as source:
            rate, frames = source.getframerate(), source.getnframes()
            if (source.getnchannels(), source.getsampwidth(), rate) != (1, 2, 24000):
                raise ValueError("Expected 24 kHz mono PCM16")
            digest = hashlib.sha256()
            low, high, remaining = 32767, -32768, frames
            while remaining:
                count = min(remaining, 8192)
                block = source.readframes(count)
                if len(block) != 2 * count:
                    raise ValueError("Truncated PCM")
                digest.update(block)
                samples = array("h", block)
                if sys.byteorder != "little":
                    samples.byteswap()
                low, high = min(low, min(samples)), max(high, max(samples))
                remaining -= count
    state = "empty" if not frames else "silent" if low == high else "ok"
    return dict(Check=state, RateHz=rate, Frames=frames, Peak=max(abs(low), abs(high)) if frames else 0,
                PcmSha256=digest.hexdigest())


def inspect(folder, model, missing):
    report = folder / "result.json"
    if not report.is_file():
        if folder.is_dir():
            return dict(Check="no-result")
        return dict(Check="absent-input" if missing else "not-run")
    try:
        result = json.loads(report.read_bytes())
    except (OSError, ValueError):
        return dict(Check="unreadable-result")
    if not isinstance(result, dict) or not isinstance(result.get("Status"), str):
        return dict(Check="invalid-result")
    status = result["Status"]
    if (status not in STATUSES or result.get("Modality") != "Speech"
            or result.get("Model") != model or result.get("Backend") != "cpu"):
        return dict(Check="mismatched-result")
    if status != "completed":
        return dict(Check=status)
    outputs = result.get("Outputs")
    if (result.get("ExitCode") != 0 or not isinstance(outputs, list) or len(outputs) != 1
            or not isinstance(outputs[0], str) or not isinstance(result.get("Trial"), str)):
        return dict(Check="invalid-result")
    trial = Path(result["Trial"]).resolve()
    output = Path(outputs[0]).resolve()
    if trial.parent != folder.resolve() or output.parent != trial or output.suffix.lower() != ".wav":
        return dict(Check="invalid-output")
    if not output.is_file():
        return dict(Check="absent-output")
    try:
        return pcm(output)
    except (OSError, EOFError, struct.error, ValueError, wave.Error):
        return dict(Check="invalid-wav")


def audit(cli, directory, workloads):
    build = binaries(cli)
    rows = {}
    for work in workloads:
        args, model = work["Arguments"], work["Model"]
        if (model not in ("kokoro", "pockettts") or work["Modality"] != "Speech"
                or work.get("Backend", "cpu") != "cpu" or work["Extension"] != ".wav"
                or args[0] != "speak" or args.count("--voice") != 1):
            raise ValueError("Expected an explicit CPU speaker recipe.")
        voice = args[args.index("--voice") + 1]
        if not re.fullmatch("[a-z][a-z0-9_]*", voice):
            raise ValueError("Invalid voice ID.")
        key = fingerprint(build, work)
        if key not in rows:
            missing = not Path(work["Root"]).is_dir() or any(not Path(p).is_file() for p in work["Files"])
            rows[key] = dict(Model=model, Voice=voice, Case=key, **inspect(directory / key, model, missing))
    groups = {}
    for row in rows.values():
        if row["Check"] == "ok":
            groups.setdefault(row["PcmSha256"], set()).add((row["Model"], row["Voice"]))
    for row in rows.values():
        if len(groups.get(row.get("PcmSha256"), ())) > 1:
            row["Check"] = "duplicate-pcm"
    extra = sum(p.is_dir() and re.fullmatch("[0-9A-F]{64}", p.name) is not None and p.name not in rows
                for p in directory.iterdir())
    return sorted(rows.values(), key=lambda r: (r["Model"], r["Voice"], r["Case"])), extra


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cli", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("manifests", type=Path, nargs="+")
    args = parser.parse_args()
    workloads = (w for manifest in args.manifests for w in json.loads(manifest.read_bytes()))
    rows, extra = audit(args.cli, args.directory, workloads)
    writer = csv.DictWriter(sys.stdout, ["Model", "Voice", "Case", "Check", "RateHz", "Frames", "Peak", "PcmSha256"],
                            lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    counts = Counter(r["Check"] for r in rows)
    summary = ", ".join(f"{key}={counts[key]}" for key in sorted(counts))
    print(f"{len(rows)} case fingerprints, {extra} unassociated folders. {summary}", file=sys.stderr)
    return int(not rows or counts["ok"] != len(rows) or extra > 0)


if __name__ == "__main__":
    sys.exit(main())
