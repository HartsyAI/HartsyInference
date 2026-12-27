#!/usr/bin/env python3
"""Compile isolated CUDA candidates and reject any difference from handwritten PTX."""
import argparse
import json
from pathlib import Path
import subprocess

import ptx

SOURCES = Path(__file__).resolve().parent / "candidates"


def compare(source, output, compiler, nvrtc, floor, assembler):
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
    # CUDA 13 can assemble sm_70 sources on the Turing floor but cannot target Volta.
    for path in (original, result):
        subprocess.run([assembler, "-arch=sm_" + ("75" if target == "70" else target),
                        path, "-o", "/dev/null"], check=True)

    expected = original.read_bytes()
    actual = result.read_bytes()
    before = ptx.describe(ptx.CUDA, name, ("Ptx/" + name, arch, "handwritten"), expected)
    after = ptx.describe(SOURCES, name, (source.name, target, "nvrtc" if nvrtc else "nvcc"), actual)
    return dict(module=name, exact=actual == expected, reference=before["sha256"], compiled=after["sha256"],
                target=[before["target"], after["target"]], isa=[before["isa"], after["isa"]],
                entries=before["entries"], compiled_entries=after["entries"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New output directory outside the checkout")
    parser.add_argument("--nvrtc", type=Path, help="Path to the repository's nvrtc_compile executable")
    parser.add_argument("--floor", choices=["70", "75"], default="75",
                        help="Use 70 with a compiler supporting the original sm_70 targets")
    args = parser.parse_args()
    output = args.output.resolve()
    ptx.require(not output.is_relative_to(ptx.CUDA.parents[1]), "Use a directory outside the checkout")
    compiler = args.nvrtc.resolve() if args.nvrtc else "nvcc"
    sources = sorted(SOURCES.glob("*.cu"))
    ptx.same_files(ptx.HANDWRITTEN, [source.with_suffix(".ptx").name for source in sources])
    output.mkdir(parents=True)
    rows = []
    for source in sources:
        row = compare(source, output, compiler, bool(args.nvrtc), args.floor, "ptxas")
        rows.append(row)
        print(row["module"], "exact" if row["exact"] else "DIFF", row["isa"], row["target"],
              "matching parameters" if row["entries"] == row["compiled_entries"] else "different parameters")
    (output / "comparison.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    count = sum(row["exact"] for row in rows)
    print(f"{count}/{len(rows)} byte-identical modules")
    return 0 if count == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
