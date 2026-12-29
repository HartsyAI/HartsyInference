# CUDA kernels

## NuGet applications

Ship the generated `Ptx/` folder beside the application. NuGet copies it for direct and transitive consumers on build
and publish. The NVIDIA driver compiles at load time. No Python or CUDA compiler is required for package users.

## Source builds

[The CUDA project](../HartsyInference.Cuda.csproj) restores pinned kernel files via `PackageDownload` and builds local
assemblies. Python 3.10+ verifies sources and payload against `ptx-manifest.json` even on incremental builds.
Override the interpreter with `-p:PtxPython=...`. Keep generated PTX and compiled helpers out of Git.

For changed inputs, keep the same absolute `HartsyPtxStage` for restore, build, test, publish and pack.
From the repository root on Linux x86-64 use Bash, Python, pip and GCC. Ubuntu 24.04 works with CUDA 13.0.88.
Ubuntu 26.04 headers conflict. Compilation requires no GPU.

```bash
export HartsyPtxStage="$PWD/artifacts/cuda-$(date +%s)"
bash tools/ptx/rebuild.sh "$HartsyPtxStage"
dotnet build HartsyInference.sln -c Release
```

- Docker. Mount the checkout read-only at `/work` and an empty output at `/out`. Run
  `bash tools/ptx/rebuild.sh /out/stage` from `/work` in `python:3.12`. Use the resulting host path.
- Installed Linux toolkit. Set `HARTSY_NVCC`, `CUDA_INC` and `CUDA_LIB` for NVCC, headers and NVRTC.
  Run `python3 tools/ptx/ptx.py stage NEW_DIR`.
- Offline. Verify a trusted package with `python3 tools/ptx/ptx.py restore PACKAGE.nupkg SHA256 NEW_DIR`.
  This requires Bash and matching sources.

## Shipping changed kernels

For kernel input changes set `CudaKernelVersion` to the reserved package version in `Directory.Build.props`.
Leave the pin unchanged across unrelated releases. Validate against the CPU reference per
[kernel rules](../../../docs/Agents/KERNEL.md) and [device comparison](../../../tools/ptx/README.md).

```bash
dotnet pack HartsyInference.sln -c Release -o artifacts/packages
python3 tools/ptx/check_consumers.py "$HartsyPtxStage" artifacts/packages "$VERSION" --source https://api.nuget.org/v3/index.json
```

## Domain builds

Each `build.sh --list-release` shows its plan. [Shared compiler logic](build_common.sh) uses NVRTC unless
`NVCC_BUILT` selects NVCC. `--no-install` is for experiments. Run against a complete stage.

- Ordinary `KERNELS` target sm_80 with sm_75 floors except `SM80_ONLY`. Use `--floor-only` for floors.
  [Tensor](tensor/build.sh) uses NVCC and one forward-compatible module per source, sm_75 except sm_80 MMA.
- `--arch sm_120a` or `--arch sm_89` adds `ARCH_VARIANTS`. The loader reads `.target` and uses tuned variants
  above sm_75 only on the exact capability. Check emitted ISA against the driver.
- `PTXAS_SPILL_CHECK` rejects register spills. Verify the selected variant in the backend log.
