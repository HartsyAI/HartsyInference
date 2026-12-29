# Code style

## Declarations and layout

- Explicit types and access modifiers. File-scoped namespaces, one public type per file. Use public APIs,
  internal package details and private state. Seal unless designed for inheritance. Use readonly fields.
- Primary constructors for assignment only. Use ordinary constructors for validation, overloads, setup
  or varying base calls. Validate arguments. Use readonly record structs for values and record classes
  with init properties and required fields for options. Pack positional parameters into one or two lines.
- PascalCase types, members and constants. Prefix interfaces with I, type parameters with T.
  camelCase parameters and locals, _camelCase private fields. Async suffix for async methods.
- Order constants/statics, fields, constructors, properties, public methods, helpers, disposal, nested types.
  Allman braces. Expression bodies for simple members. Aim for 120 columns, maximum 150. Wrap signatures
  at parameters and pack boolean conditions.
- System usings first, no group gaps or unused imports. One blank line between methods or sections,
  none inside brace edges. Regions only for groups in large files.

## Comments and errors

- Explain a hidden constraint in one short line. Document public and internal APIs with one-line XML summaries.
  Reserve param and returns tags for surprising contracts. Keep history and measurements in docs.
- Validate shape, dtype, size and arguments at boundaries. Reject invalid state immediately.
  Handle ordinary failures at pipeline or API boundaries with `Logs.Error` and meaningful errors.
  No empty catches or low-level blanket catches. Expected cancellation can log at debug.
  Reserve `Environment.FailFast` for unrecoverable worker corruption with external supervision.

## Memory and performance

- Tensor storage uses mmap or 64-byte-aligned `NativeMemory.AlignedAlloc`. Creator disposes.
  Identify borrowed results and keep them within backing lifetime. Use atomic idempotent release
  (`Interlocked.Exchange`) and a finalizer backstop for direct unmanaged owners.
- No managed allocations, boxing, LINQ, interpolation, reflection or per-step tasks in hot loops.
  Use spans, stack scratch below ~1 KiB, unmanaged memory above it and pools for managed metadata.
  Avoid `GC.Collect` and `Thread.Sleep`.
- Inline small hot helpers. Use `SkipLocalsInit` only when every read is initialized.
  Check [shared operations and ownership](Agents/AGENTS.md#shared-design-rules).

## Interop

Use `LibraryImport`, `NativeLibrary.SetDllImportResolver`, `CudaLibraryResolver` (library `cuda`)
or `VulkanLibraryResolver`. Check fallible integer statuses with `ThrowOnError`. Preserve other ABI
return types. Limit `SuppressGCTransition` to short nonblocking calls. Load [kernels](Agents/KERNEL.md) from disk.

## Async and package contracts

Return `Task` or `ValueTask`, `IAsyncEnumerable<T>` for service streams and synchronous progress callbacks
for diffusion. Pass `CancellationToken` last and propagate it. Reserve `async void` for event handlers.
Use source-generated JSON. Preserve [published contracts](Agents/BUILD_FEATURE.md). Discuss new NuGet dependencies.

## Testing

Target silent failures in math, formats, lifetime, concurrency, padding, tiling and backend equivalence.
Keep units deterministic and independent of GPUs, downloads and local fixtures. Libraries target net8.0 and
net10.0. Tests target net10.0. Run the CPU lane explicitly.

```bash
dotnet test --filter "Category!=SyntheticSmoke&Category!=Integration&Category!=GpuIntegration&Category!=GpuBenchmark&Category!=GpuRepro&Category!=Slow&Network!=Real"
```

| Opt-in trait | Use |
|---|---|
| Category=SyntheticSmoke | Synthetic model forward |
| Category=Integration | Real weights or external fixtures |
| Category=GpuIntegration | Real hardware and kernels |
| Category=GpuBenchmark | Timed GPU workload |
| Category=GpuRepro | Manual GPU race diagnosis |
| Category=Slow | Long workloads |
| Network=Real | External network |

Name parity tests `*ParityTests` under `Parity/`. Combine `FullyQualifiedName~Parity` with lane filters.
Keep resource traits and guards such as `RealWeightsFact` after a pass. Explicitly track small deterministic
unit fixtures. Guard ignored dumps as integration resources. Use `HARTSY_REQUIRE_REAL_WEIGHTS=1` where supported
for mandatory runs. Inspect actual execution. Missing tests, guards, skips and zero passes establish no coverage.

Path-filtered PR jobs check [packages](../.github/workflows/build-net8.yml) and
[benchmark builds](../.github/workflows/benchmark-build.yml). Run applicable suites locally and
[report omissions](Agents/AGENTS.md#shipping-a-change).
