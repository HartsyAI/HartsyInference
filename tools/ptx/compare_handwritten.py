#!/usr/bin/env python3
"""Compile isolated CUDA candidates and reject any difference from handwritten PTX."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import ptx

SOURCES = Path(__file__).resolve().parent / "candidates"


def instructions(path, arch, entries):
    """Hash only the assembled entry code. This is diagnostic and cannot pass the PTX check."""
    with tempfile.TemporaryDirectory() as folder:
        obj = Path(folder) / "module.cubin"
        subprocess.run(["ptxas", "-arch=sm_" + arch, path, "-o", obj], check=True)
        table = subprocess.run(["readelf", "-SW", obj], capture_output=True, text=True, check=True,
                               env={**os.environ, "LC_ALL": "C"}).stdout
        binary = obj.read_bytes()
    hashes = {}
    for entry in entries:
        pattern = rf"\s\.text\.{re.escape(entry)}\s+PROGBITS\s+\w+\s+(\w+)\s+(\w+)"
        match = re.search(pattern, table)
        ptx.require(match, f"{path}: missing code for {entry}")
        start, length = (int(value, 16) for value in match.groups())
        ptx.require(length and start + length <= len(binary), f"{path}: invalid code section for {entry}")
        hashes[entry] = ptx.sha(binary[start:start + length])
    return hashes


def compare(source, output, compiler, nvrtc, floor, native):
    name = source.with_suffix(".ptx").name
    arch = ptx.HANDWRITTEN[name]
    target = floor if arch == "70" else arch
    result = output / name
    if nvrtc:
        command = [compiler, source.name, result, "compute_" + target, "."]
    else:
        command = [compiler, "-ptx", "-arch=sm_" + target, source.name, "-o", result]
    subprocess.run(command, cwd=SOURCES, check=True)
    original = ptx.CUDA / "Ptx" / name
    expected = original.read_bytes()
    actual = result.read_bytes()
    before = ptx.describe(ptx.CUDA, name, ("Ptx/" + name, arch, "handwritten"), expected)
    after = ptx.describe(SOURCES, name, (source.name, target, "nvrtc" if nvrtc else "nvcc"), actual)
    row = dict(module=name, exact=actual == expected, reference=before["sha256"], compiled=after["sha256"],
                target=[before["target"], after["target"]], isa=[before["isa"], after["isa"]],
                entries=before["entries"], compiled_entries=after["entries"])
    # CUDA 13 can assemble the older modules on the Turing floor.
    minimum = "75" if target == "70" else target
    if native:
        row["code"] = {}
        for device in ("75", "80", "86", "89", "120"):
            if int(device) >= int(minimum):
                row["code"][device] = dict(reference=instructions(original, device, before["entries"]),
                                           compiled=instructions(result, device, after["entries"]))
    else:
        for path in (original, result):
            subprocess.run(["ptxas", "-arch=sm_" + minimum, path, "-o", os.devnull], check=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New output directory outside the checkout")
    parser.add_argument("--nvrtc", type=Path, help="Path to the repository's nvrtc_compile executable")
    parser.add_argument("--native", action="store_true", help="Also compare per-entry machine code using GNU readelf")
    parser.add_argument("--floor", choices=["70", "75"], default="75",
                        help="Use 70 with a compiler supporting the original sm_70 targets")
    args = parser.parse_args()
    output = args.output.resolve()
    ptx.require(not output.is_relative_to(ptx.CUDA.parents[1]), "Use a directory outside the checkout")
    compiler = args.nvrtc.resolve() if args.nvrtc else "nvcc"
    sources = sorted(SOURCES.glob("*.cu"))
    ptx.require(sources, "No CUDA candidates found")
    ptx.same_files(ptx.HANDWRITTEN, [source.with_suffix(".ptx").name for source in sources])
    output.mkdir(parents=True)
    rows = []
    for source in sources:
        row = compare(source, output, compiler, bool(args.nvrtc), args.floor, args.native)
        rows.append(row)
        print(row["module"], "exact" if row["exact"] else "DIFF", row["isa"], row["target"],
              "matching parameters" if row["entries"] == row["compiled_entries"] else "different parameters")
    (output / "comparison.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    count = sum(row["exact"] for row in rows)
    print(f"{count}/{len(rows)} byte-identical modules")
    return 0 if count == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
