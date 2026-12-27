# CUDA kernels

Each kernel has one source. Edit CUDA C++ and its headers here. The [handwritten PTX allowlist](../../../tools/ptx/ptx.py)
identifies assembly sources in [Ptx](../Ptx), including the hand-tuned MMA kernel. When replacing a handwritten kernel,
remove its PTX and allowlist entry in the same change after validating parity. Keep generated PTX and the compiled
NVRTC helper out of Git.

## NuGet applications

The CUDA package contains the complete `ptx/` payload and `ptx-manifest.json`. Its direct and transitive build
targets copy the modules to `Ptx/` beside the application on build and publish. Deploy that directory with the app.
The NVIDIA driver compiles PTX for the device at load time. Package users need neither Python nor a CUDA compiler.

## Source builds

Normal builds restore the pinned `HartsyInference.Cuda` package as a build input via `PackageDownload`. Only its
kernels and manifest are used. The checkout builds its own assemblies. The CUDA project uses Python 3.10+ (standard
library, `python` on Windows or `python3` elsewhere, overridable with `-p:PtxPython=...`) to check source hashes and
the entire payload. It rejects stale inputs even when the assembly itself is up to date.

After a kernel or recipe change, use an absolute stage directory for every restore, build, test and publish.
On Linux x86-64 with Bash, Python, pip and GCC, run the following from the repository root. The pinned compiler
works on Ubuntu 24.04. Ubuntu 26.04 headers conflict with CUDA 13.0.88. No GPU is required for compilation.

```bash
export HartsyPtxStage="$PWD/artifacts/cuda-$(date +%s)"
bash tools/ptx/rebuild.sh "$HartsyPtxStage"
dotnet build HartsyInference.sln -c Release
```

For Docker, mount the checkout read-only at `/work` and an empty output directory at `/out`. Run
`bash tools/ptx/rebuild.sh /out/stage` from `/work` in `python:3.12`. Set `HartsyPtxStage` to the host path of
the resulting stage. With a matching Linux toolkit already installed, set `HARTSY_NVCC`, `CUDA_INC` and `CUDA_LIB`
to the compiler, complete include directory and NVRTC library directory. Use `python3 tools/ptx/ptx.py stage NEW_DIR`.

For an offline restore, verify a release against a trusted SHA-256 and the matching checkout using
`python3 tools/ptx/ptx.py restore PACKAGE.nupkg SHA256 NEW_DIR`. This requires Bash (Git for Windows on Windows).
Set `HartsyPtxStage` to that directory.

## Shipping changed kernels

Update `CudaKernelVersion` in the CUDA project to the new package version reserved in `Directory.Build.props`
when the kernel inputs change. Keep it pinned through unrelated releases. PR and release builds compile in a
fresh tree from the domain scripts. The package manifest records normalized inputs, module hashes, entry layouts,
includes, compiler selections and targets. Before publishing, the workflow checks clean and stale-output
builds and publishes for direct, Engine and meta-package consumers on both supported frameworks.

```bash
dotnet pack HartsyInference.sln -c Release -o artifacts/packages
python3 tools/ptx/check_consumers.py "$HartsyPtxStage" artifacts/packages "$VERSION" --source https://api.nuget.org/v3/index.json
```

## Domain builds

Each domain's `build.sh --list-release` lists the release plan. Most entries use NVRTC. `NVCC_BUILT` selects
NVCC for the entries tuned with it. The compilers can produce different instructions at the same ISA version.
For one-off experiments use `build.sh --no-install`. Build the full stage to run against changed kernels.

Target `sm_80` minimum (forward-JIT-compatible). Every `KERNELS` entry not in `SM80_ONLY` also ships a `<kernel>.sm75.ptx`
floor build, which a Turing card loads; `./build.sh --floor-only` builds only those floor variants and leaves the baselines
untouched. A kernel with arch-conditional device code is listed in its
domain's `ARCH_VARIANTS`; `./build.sh --arch sm_120a` (or a plain `--arch sm_89`) then also emits `<kernel>.sm120.ptx`
(`.sm89.ptx`). `CudaKernels.PtxPath` ranks each file by its `.target` header, not its name: a tuned variant above sm_75
loads only on that exact compute capability (family-specific PTX is not forward-compatible), and the baseline serves
every other card. A kernel in `PTXAS_SPILL_CHECK` fails the build when ptxas
reports a spill for any entry on sm_80, sm_86, sm_89 or sm_120 (a variant: its own arch). The backend logs `PTX variants: …` when it picks one. Verify emitted PTX ISA compatibility with the deployment driver (see the dated toolchain notes in TROUBLESHOOTING). The ISA ceiling is driver-dependent. Validate a new/changed kernel
against the CPU reference within tolerance before shipping (`docs/Agents/KERNEL.md`).
