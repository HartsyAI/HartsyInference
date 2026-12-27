#!/usr/bin/env python3
"""Build and verify CUDA releases with Python 3.10+. Only staging and restore require Bash."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

CUDA = Path(__file__).resolve().parents[2] / "src/HartsyInference.Cuda"
MANIFEST = "ptx-manifest.json"
VERSION = "13.0.88"
# These are sources. Missing generated modules must never be inferred to be handwritten.
HANDWRITTEN = {
    name + ".ptx": "70" for name in """
    broadcast_add_bf16 broadcast_add_f16 broadcast_add_f32 cast_bf16_f32 cast_f32_f16
    elementwise_bf16 elementwise_f16 elementwise_f32 groupnorm_bf16 groupnorm_f16 groupnorm_f32
    groupnorm_silu_bf16 groupnorm_silu_f16 groupnorm_silu_f32 layernorm_bf16 layernorm_f16 layernorm_f32
    softmax_f16 softmax_f32 spatial_bf16 spatial_f16 spatial_f32 transpose_f16 transpose_f32
    """.split()
}
HANDWRITTEN["hgemm_mma_sm80.ptx"] = "80"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def lf(path):
    return path.read_bytes().replace(b"\r\n", b"\n")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def same_files(expected, actual):
    missing, extra = set(expected) - set(actual), set(actual) - set(expected)
    require(not missing and not extra, f"missing {sorted(missing)}, unexpected {sorted(extra)}")


def ptx_files(folder):
    return {p.relative_to(folder).as_posix(): p for p in folder.rglob("*")
            if p.is_file() and p.suffix.lower() == ".ptx"}


def source_tree(root=None):
    """Use a fresh tree, including the helper source but never a prebuilt helper or intermediates."""
    inputs = {}
    for src in (CUDA / "Kernels").rglob("*"):
        if src.suffix not in {".cu", ".cuh", ".sh", ".c"}:
            continue
        name = src.relative_to(CUDA).as_posix()
        data = lf(src)
        if root is not None:
            dest = root / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            if src.suffix == ".sh":
                dest.chmod(0o755)
        inputs[name] = sha(data)
    for name in HANDWRITTEN:
        inputs["Ptx/" + name] = sha(lf(CUDA / "Ptx" / name))
    return inputs


def shell():
    if sys.platform == "win32":
        git = Path(shutil.which("git") or "").parent.parent / "bin/bash.exe"
        require(git.is_file(), "Put Git for Windows on PATH")
        return str(git)
    return "bash"


def plan(root):
    modules = {name: ("Ptx/" + name, arch, "handwritten") for name, arch in HANDWRITTEN.items()}
    kernels = root / "Kernels"
    for script in sorted(kernels.glob("*/build.sh")):
        result = subprocess.check_output([shell(), "build.sh", "--list-release"], cwd=script.parent, text=True)
        for line in result.splitlines():
            name, source, arch, compiler = line.split("\t")
            require(name not in modules and re.fullmatch(r"\w+(?:\.sm[0-9]+)?\.ptx", name), f"invalid or duplicate {name}")
            modules[name] = ((script.parent / source).relative_to(root).as_posix(), arch, compiler)
    same_files([p.relative_to(root).as_posix() for p in kernels.rglob("*.cu")], [s for s, _, c in modules.values() if c != "handwritten"])
    return modules


def dependencies(root, source):
    seen = set()
    pending = [source]
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        path = root / current
        for include in re.findall(r'(?m)^\s*#\s*include\s*"([^"]+)"', path.read_text(encoding="utf-8")):
            pending.append((path.parent / include).resolve().relative_to(root).as_posix())
    return sorted(seen - {source})


def describe(root, name, spec, data):
    source, arch, compiler = spec
    text = re.sub(r"//[^\n]*|/\*.*?\*/", "", data.decode("utf-8"), flags=re.S)
    versions = re.findall(r"(?m)^\s*\.version\s+(\d+\.\d+)\s*$", text)
    targets = re.findall(r"(?m)^\s*\.target\s+(\S+)\s*$", text)
    require(targets == ["sm_" + arch], f"{name}: expected sm_{arch}, found {targets}")
    require(len(versions) == 1 and tuple(map(int, versions[0].split("."))) <= (9, 0), f"{name}: invalid ISA {versions}")
    entries = {}
    for symbol, params in re.findall(r"\.entry\s+(\w+)\s*\(([^)]*)\)", text):
        require(symbol not in entries, f"{name}: duplicate entry {symbol}")
        # Keep type, alignment, pointer attributes and array extent, ignoring compiler-local argument names.
        layout = []
        for param in params.split(",") if params.strip() else []:
            match = re.fullmatch(r"\.param (.+) \w+(\[\d+\])?", " ".join(param.split()))
            require(match, f"{name}: unknown parameter {param}")
            layout.append(match[1] + (match[2] or ""))
        entries[symbol] = layout
    require(entries and len(entries) == len(re.findall(r"\.entry\b", text)), f"{name}: invalid exports")
    includes = [] if compiler == "handwritten" else dependencies(root, source)
    flags = {"nvcc": ["-ptx", "-arch=sm_" + arch], "nvrtc": ["--gpu-architecture=compute_" + arch]}
    return dict(sha256=sha(data), source=source, includes=includes, compiler=compiler, flags=flags.get(compiler, []),
                isa=versions[0], target=targets[0], entries=entries)


def compile_all(root):
    require(sys.platform == "linux", "Rebuild on Linux with CUDA 13.0.88")
    for variable in ("HARTSY_NVCC", "CUDA_LIB", "CUDA_INC"):
        require(os.environ.get(variable), f"Set {variable} for the pinned toolkit")
    require(not os.environ.get("FLOOR_NVRTC"), "Unset FLOOR_NVRTC to preserve compiler selection")
    nvcc = Path(os.environ["HARTSY_NVCC"])
    assembler = Path(os.environ.get("HARTSY_PTXAS", nvcc.with_name("ptxas")))
    for tool in (nvcc, assembler):
        version = subprocess.check_output([tool, "--version"], text=True)
        require(f"release 13.0, V{VERSION}" in version, f"{tool}: expected CUDA {VERSION}")
    for name, arch in HANDWRITTEN.items():
        # CUDA 13 cannot assemble for sm_70. Test those sources on the Turing floor.
        target = "75" if arch == "70" else arch
        subprocess.run([assembler, f"-arch=sm_{target}", root / "Ptx" / name, "-o", os.devnull], check=True)
    for script in sorted((root / "Kernels").glob("*/build.sh")):
        result = subprocess.run(["bash", "build.sh", "--release"], cwd=script.parent,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        print(result.stdout, end="")
        require(result.returncode == 0 and not re.search("UNASSEMBLED|UNVERIFIED", result.stdout),
                f"{script.parent.name}: incomplete CUDA build")


def catalog(root, outputs, inputs, modules):
    files = ptx_files(outputs)
    same_files(modules, files)
    artifacts = {}
    for name, spec in modules.items():
        data = files[name].read_bytes()
        if spec[2] == "handwritten":
            require(sha(data) == inputs[spec[0]], f"{name}: handwritten source changed")
        else:
            require(f"release 13.0, V{VERSION}\n".encode() in data[:400], f"{name}: wrong compiler")
        artifacts[name] = describe(root, name, spec, data)
    return dict(format=1, mode="rebuilt", inputs=inputs, modules=artifacts)


def manifest_bytes(document):
    return (json.dumps(document, sort_keys=True, indent=2) + "\n").encode()


def stage(destination):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        inputs = source_tree(root)
        modules = plan(root)
        outputs = root / "Ptx"
        outputs.mkdir()
        for name in HANDWRITTEN:
            (outputs / name).write_bytes(lf(CUDA / "Ptx" / name))
        compile_all(root)
        document = catalog(root, outputs, inputs, modules)
        destination.mkdir(parents=True)
        shutil.copytree(outputs, destination / "Ptx")
        (destination / MANIFEST).write_bytes(manifest_bytes(document))
        print(f"Staged {len(modules)} modules in {destination}")


def package_files(archive):
    names = [n for n in archive.namelist() if n.lower().endswith(".ptx")]
    require(len(names) == len(set(names)) and archive.namelist().count(MANIFEST) == 1,
            "Duplicate PTX or missing/duplicate manifest")
    return names


def verify(stage_dir, target):
    reference = (stage_dir / MANIFEST).read_bytes()
    document = json.loads(reference)
    require(document["format"] == 1 and document["mode"] == "rebuilt", "Expected a rebuilt CUDA package")
    require(document["inputs"] == source_tree(),
            "Stale CUDA source inputs. Run bash tools/ptx/rebuild.sh NEW_DIRECTORY on Linux "
            "and pass -p:HartsyPtxStage=ABSOLUTE_DIRECTORY to dotnet.")
    modules = document["modules"]
    same_files(HANDWRITTEN, [n for n, spec in modules.items() if spec["compiler"] == "handwritten"])
    same_files([key for key in document["inputs"] if key.endswith(".cu")],
               [spec["source"] for spec in modules.values() if spec["compiler"] != "handwritten"])
    if target.is_dir():
        files = ptx_files(target)
        same_files(modules, files)
        actual = {name: sha(path.read_bytes()) for name, path in files.items()}
    else:
        with zipfile.ZipFile(target) as archive:
            same_files(["ptx/" + n for n in modules], package_files(archive))
            require(archive.read(MANIFEST) == reference, "Packaged manifest differs from stage")
            actual = {n: sha(archive.read("ptx/" + n)) for n in modules}
    changed = sorted(n for n in modules if actual[n] != modules[n]["sha256"])
    require(not changed, f"{target}: PTX bytes differ for {changed}")
    print(f"Verified all {len(modules)} PTX files in {target}")


def restore(package, digest, destination):
    """Only restore an explicitly pinned local package. Never extract arbitrary archive paths."""
    data = package.read_bytes()
    require(sha(data) == digest.lower(), "Package SHA256 mismatch")
    with tempfile.TemporaryDirectory() as directory, zipfile.ZipFile(io.BytesIO(data)) as archive:
        root = Path(directory).resolve()
        inputs = source_tree(root)
        modules = plan(root)
        same_files(["ptx/" + n for n in modules], package_files(archive))
        original = archive.read(MANIFEST)
        outputs = root / "Ptx"
        outputs.mkdir()
        for name in modules:
            (outputs / name).write_bytes(archive.read("ptx/" + name))
        require(manifest_bytes(catalog(root, outputs, inputs, modules)) == original,
                "Stale CUDA inputs or corrupt package")
        destination.mkdir(parents=True)
        shutil.copytree(outputs, destination / "Ptx")
        (destination / MANIFEST).write_bytes(original)
        print(f"Restored {len(modules)} modules to {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("stage")
    build.add_argument("destination", type=Path)
    build.add_argument("--rebuild", action="store_true", help=argparse.SUPPRESS)  # Accepted by older build scripts.
    check = commands.add_parser("verify")
    check.add_argument("stage", type=Path)
    check.add_argument("target", type=Path)
    unpack = commands.add_parser("restore")
    unpack.add_argument("package", type=Path)
    unpack.add_argument("sha256")
    unpack.add_argument("destination", type=Path)
    options = parser.parse_args()
    if options.command == "stage":
        stage(options.destination)
    elif options.command == "verify":
        verify(options.stage, options.target)
    else:
        restore(options.package, options.sha256, options.destination)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, zipfile.BadZipFile, subprocess.CalledProcessError) as error:
        sys.exit(f"PTX validation failed: {error}")
