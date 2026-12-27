# Tensor kernel regression checks

Build [fresh stages](../../src/HartsyInference.Cuda/Kernels/README.md) from the base and candidate checkouts,
setting BASE_STAGE and NEW_STAGE to their absolute paths. Compare exported names and parameter layouts across
the two manifests. Check the supported device floor and driver ISA ceiling. Textual differences in generated PTX
and offline instruction hashes are diagnostic. Use exact output bits for a source-only migration.

## Device comparison

Run the tensor kernel comparison on an isolated GPU with the approved scheduler. Build the host tool with CUDA driver headers
and the driver import library. For example, on Linux with CUDA on the include and library search paths, run

```bash
work="$(mktemp -d)"
g++ -std=c++17 -O2 tools/ptx/compare_cuda.cpp -lcuda -o "$work/compare_cuda"
"$work/compare_cuda" --list
"$work/compare_cuda" "$BASE_STAGE/Ptx" "$NEW_STAGE/Ptx" > "$work/results.csv"
```

Verify both directories against their respective release manifests first. Use the same
device for both arms. An optional third argument selects a single exported entry for a repeat. The matrix compares
the entire output bytewise for odd shapes, boundary values and large shapes. It also checks output guards and
read-only inputs. The MMA boundary case offsets the inputs by one half to check the scalar load path.
Exit codes are 0 for equal results, 1 for mismatched results and 2 for an incomplete run.

The headerless CSV columns are module, entry, case, output elements, mismatching elements and first mismatch
(index and both bit patterns). Large rows append 16 pairs of original and candidate microseconds per launch
after warmup. Pair order alternates on the device. Each event interval covers 16 launches with independent
destinations for in-place kernels. Inspect raw timings, dispersion and repeatability before drawing conclusions.
Timing differences do not affect the exit code. Compare real model outputs and timing separately.
