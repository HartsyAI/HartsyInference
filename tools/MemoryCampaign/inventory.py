"""Make an offline CSV for MemoryCampaign, preserving aliases and skipping linked directories."""

import argparse
import csv
import os
from pathlib import Path
import sys


EXTENSIONS = {".safetensors", ".gguf", ".ckpt", ".bin", ".pth", ".pt", ".onnx", ".tflite"}
EXCLUDED = {".git", ".venv", "__pycache__", "node_modules"}


def inventory(root: Path, output: Path) -> int:
    errors = 0
    count = 0

    def report(error: OSError) -> None:
        nonlocal errors
        errors += 1
        print(error, file=sys.stderr)

    if not root.is_dir():
        raise NotADirectoryError(root)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("Path", "Bytes", "PhysicalId"))
        for directory, children, files in os.walk(root.resolve(), onerror=report, followlinks=False):
            children[:] = sorted(
                name for name in children
                if name not in EXCLUDED
                and not os.path.islink(os.path.join(directory, name))
                and not os.path.isjunction(os.path.join(directory, name))
            )
            for name in sorted(files):
                path = Path(directory) / name
                if path.suffix.lower() not in EXTENSIONS:
                    continue
                try:
                    stat = path.stat()
                    identity = f"{stat.st_dev}-{stat.st_ino}" if stat.st_ino else str(path.resolve())
                    writer.writerow((path, stat.st_size, identity))
                    count += 1
                except OSError as error:
                    report(error)
    print(f"{count} paths, {errors} filesystem errors.")
    return int(errors > 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.exit(inventory(args.root, args.output))
