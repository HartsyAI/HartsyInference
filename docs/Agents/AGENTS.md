# Working in HartsyInference

## Task routing

<tasks>

Use the matching guides together when a task spans areas.

| Task | Guide |
|---|---|
| New model | [Add a model](ADD_MODEL.md) |
| Engine, API, CLI or extension | [Feature](BUILD_FEATURE.md) |
| Code review or diagnosis | [Audit](AUDIT.md) |
| Profiling, SIMD, CUDA or Vulkan | [Kernels](KERNEL.md) |
| Upstream investigation | [Research](RESEARCH.md) |
| Docs, refactors or releases | [Cleanup](CLEANUP.md) |

</tasks>

## Shipping a change

<shipping>

1. The main checkout is shared. Run `git fetch origin`, then
   `git worktree add -b <type>/<name> .claude/worktrees/<name> origin/main`.
   Work there. Check `git branch --show-current` before every commit. Rescue misplaced commits by
   cherry-picking onto your branch. Preserve others' history.
2. Use `kalebbroo <kalebbroo@gmail.com>` alone. Push promptly to avoid branch cleanup.
   Open a draft PR early. Follow the [root approval rules](../../AGENTS.md).
3. Docs only — check links, examples and claims. Code — run the [CPU lane](../CODE_STYLE.md#testing)
   and affected tests. For CUDA or Vulkan, run all `Category=GpuIntegration` on affected backends.
   Dispatch gates need every weight of the affected dtype. Serialize GPU tests, benchmarks and generation.
   Report test names, failures and omissions. Changes to output or speed also require the [A/B](#generation-ab).
4. Update affected docs. Only a new feature or major fix bumps `VersionSuffix` in
   `Directory.Build.props` with a matching `## alpha.N` in `CHANGELOG.md`. One line per user feature,
   no Unreleased section. Bump once on the final PR of a series. Small changes ship with the next bump.
   Check the [publish triggers](../../.github/workflows/publish-nuget.yml) before merging.
5. Mark ready after checks. Review the diff yourself and ensure bot review runs. Request review if needed.
6. Check issue comments, submitted reviews and inline threads separately. Address each finding, reply
   and resolve threads via GraphQL `resolveReviewThread`. Recheck after updates.
7. Merge PRs one at a time with green CI, completed reviews and every comment resolved. Refresh the
   release version between merges.
8. From the main checkout, confirm `gh pr view <N> --json state --jq .state` returns `MERGED`.
   Only for your own merged PR, check for unpushed commits, uncommitted work and locks first.
   If clear, remove `.claude/worktrees/<name>` with `git worktree remove`, delete the local branch
   with `git branch -d` (`-D` only after confirmed squash merge) and any surviving remote with
   `git push origin --delete <type>/<name>`. Prune stale records and check `git worktree list`.
   Report locks or unrelated worktrees. Leave them intact.

</shipping>

### Generation A/B

Build fresh `origin/main` and branch binaries including PTX. Before running, define identity for refactors
or a justified quality floor for numerical changes. Alternate at least twice per arm with identical
prompts, seeds and settings. Save all outputs. Tabulate wall time, ms/step, VRAM and SSIM or raw-pixel
digest per pair in the PR.

Free VRAM can change CUDA F32 attention tiling and MiniMax-H3 chunking. For unexpected differences,
repeat both arms with `vram.sdpaForceTiled=true`, `numerics.sdpaTile=256` and `vram.h3ChunkRows=1000000`.

## Shared design rules

<architecture>

- Dependencies flow from hosts to Engine to modality packages to Core. Keep CPU packages GPU-independent.
  Use eager C# models and `IBackend` ops. Vendor calls and CUDA graph replay stay behind the backend.
  Python is for offline references. Keep runtime free of Python/C++ wrappers, ONNX Runtime and managed GPU frameworks.
- Check [IBackend](../../src/HartsyInference.Core/Backends/IBackend.cs) and sibling implementations first.
  Parameterize differences and retest all affected callers. For example, use `Transpose2D` for channel/time swaps.
- Match ownership and dtype. `TensorCasts` works on host memory. Diffusion's `DtypeCastHelper` routes through
  the backend and disposes its input. Search Core for RoPE, layers and runtime utilities, ModelAssets for
  checkpoint and token conversion, Diffusion for scheduler, CFG and reference helpers, Audio for DSP and streaming.

</architecture>

## Engine patterns

Use [engine patterns](ENGINE_PATTERNS.md) for tensor lifetimes, recipes, plans and modality contracts.
