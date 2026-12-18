"""Reference runs of Grog3D's texture-side inputs, for the engine's parity tests.

Modes (each prints what it wrote):

  prepare <scene.ply> <mesh.bin>
      An ASCII PLY (the engine's repaired scene mesh) as the raw arrays both sides read:
      int32 V, int32 F, float32 V*3, int32 F*3.

  ovoxel <grog3d clone> <mesh.bin> <out dir> <work dir>
      The release's own `grog3d.utils.voxelize.mesh_to_ovoxel` on the CPU. Its one CUDA piece, the
      grid-crossing kernel `csrc/grid_crossings.cu`, is compiled here as plain C++ from the release's
      own source (the CUDA qualifiers and thread indices are defined away, one "thread" per triangle)
      and called through ctypes in place of `_grid_crossings_C`; everything else (weld, subdivision,
      reduction, quad rule, quantisation) is the release's unmodified Python in torch on the CPU.
      Needs MSVC (cl) and the host Python's torch/numpy; installs nothing. Writes ovoxel.bin:
      int32 N, int32 coords N*3, uint8 local N*3, uint8 flags N, float32 origin 3, float32 side.

  encode <grog3d clone> <ovoxel.bin> <encoder path without extension> <out file> x0 x1 y0 y1 z0 z1
      The release's shape encoder (`FlexiDualGridVaeEncoder`, float32, CPU, the repository's sparse-convolution
      stand-ins) on the cells of an `ovoxel.bin` (either side's) that lie in the box (cell ranges on the 512^3
      lattice, upper bounds exclusive; multiples of 16 keep whole latent cells). Saves the latent mean, its
      coordinates on the 32^3 lattice and the input cell count. Runs in the reference container with the whole
      repository mounted (see `grog3d_flow_reference.prepare_upstream`).

The kernel source is read from the clone at run time; none of it is copied into this repository.
"""

from __future__ import annotations

import ctypes
import os
import re
import subprocess
import sys
import types
from pathlib import Path

import numpy as np

SHIM = r"""
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <cstring>
using std::max;
using std::min;
#define __device__
#define __global__
#define __forceinline__ __forceinline
#define __restrict__ __restrict
struct U3 { unsigned x; };
static U3 blockIdx, blockDim, threadIdx;
static inline void atomicAdd(int* p, int v) { *p += v; }

#include "kernel_body.inc"

extern "C" __declspec(dllexport) int64_t crossings(
    const float* vertices, const int64_t* faces, int num_faces, const float* xf,
    float vs_x, float vs_y, float vs_z, int lo_x, int lo_y, int lo_z, int hi_x, int hi_y, int hi_z,
    int64_t* offsets, int* counts, int* cells, int8_t* flag_axis, float* points, int* overflow, int fill) {
  blockDim.x = 1;
  threadIdx.x = 0;
  for (int f = 0; f < num_faces; ++f) {
    blockIdx.x = (unsigned)f;
    crossings_kernel(vertices, faces, nullptr, xf, num_faces, vs_x, vs_y, vs_z, lo_x, lo_y, lo_z, hi_x, hi_y, hi_z,
        offsets, counts, fill ? cells : nullptr, flag_axis, points, overflow);
  }
  int64_t total = 0;
  if (!fill) {
    for (int f = 0; f < num_faces; ++f) { offsets[f] = total; total += counts[f]; }
  }
  return total;
}
"""


def prepare(ply: str, out: str) -> None:
    with open(ply, "rb") as handle:
        header = []
        while True:
            line = handle.readline().decode("ascii").strip()
            header.append(line)
            if line == "end_header":
                break
        assert header[1] == "format ascii 1.0", header[1]
        vertex_count = int(next(h.split()[-1] for h in header if h.startswith("element vertex")))
        face_count = int(next(h.split()[-1] for h in header if h.startswith("element face")))
        columns = sum(1 for h in header if h.startswith("property float"))
        flat = np.fromstring(handle.read().decode("ascii"), sep=" ", dtype=np.float64)
    vertices = flat[: vertex_count * columns].reshape(vertex_count, columns)[:, :3].astype(np.float32)
    faces = flat[vertex_count * columns :].astype(np.int64).reshape(face_count, 4)
    assert (faces[:, 0] == 3).all()
    with open(out, "wb") as handle:
        np.array([vertex_count, face_count], dtype=np.int32).tofile(handle)
        np.ascontiguousarray(vertices, dtype=np.float32).tofile(handle)
        np.ascontiguousarray(faces[:, 1:], dtype=np.int32).tofile(handle)
    print("wrote", out, vertex_count, "vertices", face_count, "faces")


def read_mesh(path: str) -> tuple[np.ndarray, np.ndarray]:
    with open(path, "rb") as handle:
        v, f = np.fromfile(handle, dtype=np.int32, count=2)
        vertices = np.fromfile(handle, dtype=np.float32, count=int(v) * 3).reshape(int(v), 3)
        faces = np.fromfile(handle, dtype=np.int32, count=int(f) * 3).reshape(int(f), 3)
    return vertices, faces


def build_shim(clone: Path, work: Path) -> Path:
    source = (clone / "csrc" / "grid_crossings.cu").read_text(encoding="utf-8")
    start = source.index("constexpr int kMaxLatticeSpan")
    end = source.index("} // namespace", start)
    work.mkdir(parents=True, exist_ok=True)
    (work / "kernel_body.inc").write_text(source[start:end], encoding="utf-8")
    (work / "shim.cpp").write_text(SHIM, encoding="utf-8")
    vcvars = next(Path(r"C:\Program Files\Microsoft Visual Studio").glob("*/*/VC/Auxiliary/Build/vcvars64.bat"))
    dll = work / "grid_crossings_cpu.dll"
    script = work / "build.bat"
    script.write_text(f'@echo off\ncall "{vcvars}" >nul\ncd /d "{work}"\ncl /nologo /O2 /EHsc /LD /Fe:grid_crossings_cpu.dll shim.cpp\n', encoding="ascii")
    result = subprocess.run([str(script)], capture_output=True, text=True)
    if result.returncode != 0 or not dll.exists():
        raise SystemExit("compile failed:\n" + result.stdout[-3000:] + result.stderr[-2000:])
    return dll


def install_kernel(dll_path: Path) -> None:
    import torch

    lib = ctypes.CDLL(str(dll_path))
    lib.crossings.restype = ctypes.c_int64

    def pointer(array: np.ndarray | None):
        return None if array is None else array.ctypes.data_as(ctypes.c_void_p)

    def kernel(vertices, faces, face_batch, transform, voxel_size, grid_range):
        assert face_batch.numel() == 0, "single-sample only"
        verts = np.ascontiguousarray(vertices.cpu().numpy(), dtype=np.float32)
        tris = np.ascontiguousarray(faces.cpu().numpy(), dtype=np.int64)
        xf = np.ascontiguousarray(transform[0].cpu().numpy(), dtype=np.float32)
        vs = voxel_size.cpu().numpy().astype(np.float32)
        rng = grid_range.cpu().numpy().astype(np.int32)
        count = tris.shape[0]
        offsets = np.zeros(count, dtype=np.int64)
        counts = np.zeros(count, dtype=np.int32)
        overflow = np.zeros(1, dtype=np.int32)
        args = [pointer(verts), pointer(tris), ctypes.c_int(count), pointer(xf),
                ctypes.c_float(float(vs[0])), ctypes.c_float(float(vs[1])), ctypes.c_float(float(vs[2])),
                *[ctypes.c_int(int(x)) for x in (*rng[0], *rng[1])]]
        total = lib.crossings(*args, pointer(offsets), pointer(counts), None, None, None, pointer(overflow), 0)
        slots = int(total) * 4
        cells = np.full((slots, 4), -1, dtype=np.int32)
        flag = np.zeros(slots, dtype=np.int8)
        points = np.zeros((slots, 3), dtype=np.float32)
        lib.crossings(*args, pointer(offsets), pointer(counts), pointer(cells), pointer(flag), pointer(points), pointer(overflow), 1)
        return torch.from_numpy(cells), torch.from_numpy(flag), torch.from_numpy(points), int(overflow[0])

    module = types.ModuleType("grog3d.utils._grid_crossings_C")
    module.mesh_to_grid_crossings_cuda = kernel
    sys.modules["grog3d.utils._grid_crossings_C"] = module


def ovoxel(clone: str, mesh_path: str, out_dir: str, work_dir: str) -> None:
    import torch

    sys.path.insert(0, clone)
    install_kernel(build_shim(Path(clone), Path(work_dir)))
    from grog3d.utils import voxelize

    vertices, faces = read_mesh(mesh_path)
    result = voxelize.mesh_to_ovoxel(torch.from_numpy(vertices), torch.from_numpy(faces.astype(np.int64)))
    coords = result.coords.numpy().astype(np.int32)
    local = result.local_u8.numpy().astype(np.uint8)
    flags = result.inter_u8.numpy().astype(np.uint8)
    os.makedirs(out_dir, exist_ok=True)
    path = Path(out_dir) / "ovoxel.bin"
    with open(path, "wb") as handle:
        np.array([coords.shape[0]], dtype=np.int32).tofile(handle)
        coords.tofile(handle)
        local.tofile(handle)
        flags.reshape(-1).tofile(handle)
        result.origin.numpy().astype(np.float32).tofile(handle)
        np.array([float(result.side)], dtype=np.float32).tofile(handle)
    print("wrote", path, coords.shape[0], "cells, side", float(result.side), "origin", result.origin.tolist())


def read_ovoxel(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with open(path, "rb") as handle:
        count = int(np.fromfile(handle, dtype=np.int32, count=1)[0])
        coords = np.fromfile(handle, dtype=np.int32, count=count * 3).reshape(count, 3)
        local = np.fromfile(handle, dtype=np.uint8, count=count * 3).reshape(count, 3)
        flags = np.fromfile(handle, dtype=np.uint8, count=count)
    return coords, local, flags


def encode(clone: str, ovoxel_path: str, encoder_path: str, out_path: str, box: list[int]) -> None:
    import json

    import torch
    from safetensors.torch import save_file

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import grog3d_flow_reference as base

    base.install_flash_attn()
    base.install_xformers()
    base.prepare_upstream(Path(clone))
    from trellis2_lite.models.sc_vae import FlexiDualGridVaeEncoder
    from trellis2_lite.modules.sparse.tensor import SparseTensor
    from safetensors.torch import load_file

    coords, local, flags = read_ovoxel(ovoxel_path)
    x0, x1, y0, y1, z0, z1 = box
    keep = (coords[:, 0] >= x0) & (coords[:, 0] < x1) & (coords[:, 1] >= y0) & (coords[:, 1] < y1) & (coords[:, 2] >= z0) & (coords[:, 2] < z1)
    coords, local, flags = coords[keep], local[keep], flags[keep]
    print(f"{coords.shape[0]} cells in the box", flush=True)
    args = dict(json.load(open(encoder_path + ".json"))["args"])
    args["use_fp16"] = False
    model = FlexiDualGridVaeEncoder(**args)
    model.load_state_dict({k: v.float() for k, v in load_file(encoder_path + ".safetensors").items()}, strict=True)
    model.float().eval()
    batch = torch.from_numpy(np.concatenate([np.zeros((coords.shape[0], 1), dtype=np.int32), coords], axis=1))
    intersected = np.stack([flags % 2, flags // 2 % 2, flags // 4 % 2], axis=1).astype(np.float32)
    vertices = SparseTensor(torch.from_numpy(local.astype(np.float32) / 255.0), batch)
    flag_tensor = SparseTensor(torch.from_numpy(intersected), batch)
    with torch.no_grad():
        latent = model(vertices, flag_tensor)
    print("encoded", tuple(latent.feats.shape), flush=True)
    save_file(
        {
            "coords": latent.coords[:, 1:].int().contiguous(),
            "latent": latent.feats.float().contiguous(),
            "input.cells": torch.tensor(int(coords.shape[0]), dtype=torch.int32),
            "box": torch.tensor(box, dtype=torch.int32),
        },
        out_path,
    )


def main() -> None:
    args = sys.argv[1:]
    mode = args[0]
    if mode == "prepare":
        prepare(args[1], args[2])
    elif mode == "ovoxel":
        ovoxel(args[1], args[2], args[3], args[4])
    elif mode == "encode":
        encode(args[1], args[2], args[3], args[4], [int(v) for v in args[5:11]])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
