# Tensor kernel regression checks

Create separate [base and candidate stages](../../src/HartsyInference.Cuda/Kernels/README.md).
Verify both manifests, exported names, parameter layouts, device floor and driver ISA ceiling.
Generated text and offline instruction hashes are diagnostic. A source-only migration requires exact output bits.

## Device comparison

Set `BASE_STAGE` and `NEW_STAGE` to absolute paths. Use one isolated GPU, CUDA driver headers and library.

```bash
work="$(mktemp -d)"
g++ -std=c++17 -O2 tools/ptx/compare_cuda.cpp -lcuda -o "$work/compare_cuda"
"$work/compare_cuda" --list
"$work/compare_cuda" "$BASE_STAGE/Ptx" "$NEW_STAGE/Ptx" > "$work/results.csv"
```

An optional third argument repeats one exported entry. Cases include odd, boundary and large shapes, output guards,
read-only inputs and half-offset MMA scalar loads. Exit 0 means identical, 1 mismatch, 2 incomplete.

Headerless CSV records module, entry, case, output count, mismatch count and first mismatch with both bit patterns.
Large cases append 16 alternating microsecond pairs after warmup. Each interval covers 16 launches, with independent
destinations for in-place kernels. Review variation and real-model timing separately. Timing never changes the exit code.
