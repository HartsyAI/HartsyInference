# CUDA counterparts under comparison

These experimental translation units are outside the release inventory. Each basename corresponds to a source
in [Ptx](../../../src/HartsyInference.Cuda/Ptx). Keep that source and its [allowlist entry](../ptx.py) in place
until the compiler output matches byte for byte and the required device checks pass.

## Compare

Use Linux with the [pinned CUDA tools](../requirements.txt) on PATH. Run from the checkout root with new output
directories outside the checkout. The optional `--native` check also needs GNU readelf and CUDA 13 ptxas.

```bash
work="$(mktemp -d)"
cc -O2 src/HartsyInference.Cuda/Kernels/nvrtc_compile.c -ldl -o "$work/nvrtc_compile"
python3 tools/ptx/compare_handwritten.py "$work/nvcc" --native
```

For NVRTC, point `LD_LIBRARY_PATH` at the directory containing libnvrtc.so and its builtins. Run either
of the following commands in the same shell with the corresponding version selected.

```bash
# CUDA 13.0.88 uses the project's Turing floor for the Volta modules.
python3 tools/ptx/compare_handwritten.py "$work/nvrtc13" --nvrtc "$work/nvrtc_compile" --native

# Diagnostic only. NVRTC 11.0.221 emits the original PTX 7.0 and supports compute_70.
python3 tools/ptx/compare_handwritten.py "$work/nvrtc11" --nvrtc "$work/nvrtc_compile" --floor 70 --native
```

A completed run writes the unmodified compiler output and `comparison.json`. The command returns zero only
for a complete byte-identical set. Use the hashes and exported parameter layouts to locate differences.
The optional code hashes cover the entry's machine instructions, excluding metadata and constant data.
They provide a separate diagnostic and cannot override a PTX mismatch. Nothing is loaded on a GPU.

## Device comparison

Run this separately, on an isolated GPU with the approved scheduler. Build the host tool with CUDA driver headers
and the driver import library. For example, on Linux with CUDA on the include and library search paths, run

```bash
g++ -std=c++17 -O2 tools/ptx/compare_cuda.cpp -lcuda -o "$work/compare_cuda"
"$work/compare_cuda" --list
"$work/compare_cuda" src/HartsyInference.Cuda/Ptx "$work/nvcc" > "$work/results.csv"
```

Verify both directories against the original and compiled hashes in the comparison report first. Use the same
device for both arms. An optional third argument selects a single exported entry for a repeat. The matrix compares
the entire output bytewise for odd shapes, boundary values and large shapes. It also checks output guards and
read-only inputs. Exit codes are 0 for equal results, 1 for mismatched results and 2 for an incomplete run.

The headerless CSV columns are module, entry, case, output elements, mismatching elements and first mismatch
(index and both bit patterns). Large rows append 16 pairs of original and candidate microseconds per launch
after warmup. Pair order alternates on the device. Each event interval covers 16 launches with independent
destinations for in-place kernels. Inspect raw timings, dispersion and repeatability before drawing conclusions.
Timing differences do not affect the exit code. Compare real model outputs and timing separately.
