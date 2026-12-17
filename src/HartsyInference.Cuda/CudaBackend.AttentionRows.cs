using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Attention;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Cuda;

// The attention dispatch as capability rows (docs/ATTENTION_CONTRACT.md §6). Rows retain the old if-ladder's priority
// except where native execution replaces a declared compatibility lowering. Execution evidence records selected and nested routes.
public sealed partial class CudaBackend
{
    private AttentionKernelRow[]? _denseRows, _tokenMajorRows, _tokenMajorGqaRows, _flashRows, _flashDeviceRows;

    /// <summary>The flash row that reads paged keys and values, found by its capability and not by its place in the list.</summary>
    private AttentionKernelRow[] DenseAttentionRows => _denseRows ??= BuildDenseRows();
    private AttentionKernelRow[] TokenMajorAttentionRows => _tokenMajorRows ??= BuildTokenMajorRows();
    private AttentionKernelRow[] TokenMajorGqaAttentionRows => _tokenMajorGqaRows ??= BuildTokenMajorGqaRows();
    private AttentionKernelRow[] FlashAttentionRows => _flashRows ??= BuildFlashRows();
    private AttentionKernelRow[] FlashAttentionDeviceRows => _flashDeviceRows ??= BuildFlashDeviceRows();

    /// <summary>Runs the first row of <paramref name="rows"/> that covers, admits and completes the call, and records its route.</summary>
    private void RunAttentionRows(AttentionKernelRow[] rows, in AttentionCall call)
    {
        AttentionCall prepared = AttentionExecution.Prepare(in call);
        RunValidatedAttentionRows(rows, in prepared);
    }

    /// <summary><see cref="RunAttentionRows"/> for a call already validated and position-normalized by <see cref="AttentionExecution.Prepare"/>.</summary>
    private void RunValidatedAttentionRows(AttentionKernelRow[] rows, in AttentionCall call)
    {
        if (EngineKnobs.AttentionCaptureDir.Value is { Length: > 0 } captureDir) CaptureAttentionCall(in call, captureDir);
        AttentionKernelRow row = AttentionExecution.RunValidated(rows, in call);
        if (row is DelegateAttentionRow { Branch: { } branch }) t_attentionRoute = branch;
        AttentionEvidence.Executed("cuda", row.Capability.Id, t_attentionRoute, in call, row.Capability.Lowering);
        AttentionPlanLog.Ran("cuda", row, in call);
        if (EngineKnobs.TileFromDevice.Value == true) TileFreeLog.RecordRow(row.Capability.Id);
    }

    /// <summary>The rows a call pinned to <paramref name="route"/> is planned over.</summary>
    private AttentionKernelRow[] RowsFor(AttentionRoute route) => route switch
    {
        AttentionRoute.Dense => DenseAttentionRows,
        AttentionRoute.TokenMajor => TokenMajorAttentionRows,
        AttentionRoute.TokenMajorGqa => TokenMajorGqaAttentionRows,
        AttentionRoute.Flash => FlashAttentionRows,
        AttentionRoute.FlashDevice => FlashAttentionDeviceRows,
        _ => throw new AttentionUnsupportedException("CUDA plans route-pinned calls only."),
    };

    /// <inheritdoc/>
    public bool HasPagedAttention => _kernels is { HasDecodeGqaPaged: true };

    /// <inheritdoc/>
    public bool AdmitsPagedAttention(in AttentionCall call)
    {
        if (call.KvPages is null || call.Route != AttentionRoute.Flash) return false;
        foreach (AttentionKernelRow row in FlashAttentionRows)
            if (row.Capability.PagedKv && row.Capability.Excludes(in call) == AttentionExclusion.None && row.Admits(in call)) return true;
        return false;
    }

    /// <inheritdoc/>
    public void Attention(in AttentionCall call)
    {
        // Paged keys and values go to the flash rows, where only the paged decode row covers them.
        if (call.KvPages is not null && call.Route == AttentionRoute.Flash && !call.PlansFlashRowsDirectly)
        {
            ExecuteFlashAttention(in call);
            return;
        }
        // A length per sequence, or an LSE output, is no legacy entry's: the flash rows are planned directly, where only a
        // row that declares it covers the call and the planner refuses what none takes. Only a call pinned to the flash
        // route comes this way, which is how FromDecodeWithLengths builds one; an Auto call with lengths is still refused below.
        if (call.PlansFlashRowsDirectly)
        {
            RunAttentionRows(FlashAttentionRows, in call);
            return;
        }
        if (call.LegacyGap() is { } gap)
        {
            AttentionCall prepared = AttentionExecution.Prepare(in call);
            // Only the cuDNN rows read views, so the route's other rows exclude themselves and the planner refuses what none takes.
            if (prepared.Route is not (AttentionRoute.Dense or AttentionRoute.TokenMajor or AttentionRoute.TokenMajorGqa)
                || prepared.TermsGap() is not null)
            {
                // An Auto call no legacy entry carries (the HCA and DSA single-query MQA calls) stages into the flash entry.
                if (AttentionFlashLowering.Gap(in prepared) is null)
                {
                    AttentionFlashLowering.Run(this, in prepared);
                    return;
                }
                throw new AttentionUnsupportedException($"CUDA attention serves a call its legacy entry point can carry; this one has {gap}.");
            }
            RunValidatedAttentionRows(RowsFor(prepared.Route), in prepared);
            return;
        }
        switch (call.Route)
        {
            case AttentionRoute.Dense:
                ExecuteDenseAttention(in call);
                break;
            case AttentionRoute.TokenMajor:
                ExecuteTokenMajorAttention(in call);
                break;
            case AttentionRoute.TokenMajorGqa:
                ExecuteTokenMajorGqaAttention(in call);
                break;
            case AttentionRoute.Flash:
                ExecuteFlashAttention(in call);
                break;
            case AttentionRoute.FlashDevice:
                ExecuteFlashDeviceAttention(in call);
                break;
        }
    }

    /// <inheritdoc/>
    public AttentionPlan PlanAttention(in AttentionCall call)
    {
        AttentionCall prepared = AttentionExecution.Prepare(in call);
        return AttentionExecution.PlanValidated(RowsFor(prepared.Route), in prepared);
    }

    private static AttentionKernelCapability Cap(string id, AttentionRoute entry, AttentionDTypes q, AttentionDTypes kv,
        AttentionLayouts layouts) => new() { Id = id, Entry = entry, QueryTypes = q, KvTypes = kv, Layouts = layouts };

    private const AttentionDTypes AnyFloat = AttentionDTypes.F32 | AttentionDTypes.F16 | AttentionDTypes.BF16;
    private const AttentionMaskSupport AnyBias = AttentionMaskSupport.HeadSharedBias | AttentionMaskSupport.PerHeadBias;

    // ── head-major ScaledDotProductAttention: S.1-S.20 (S.4, S.6-S.8 retired) ───────────────────────────────────────

    /// <summary>INT8 attention v2 on one route: the u8 PV row, then its F16-PV fallback.</summary>
    private AttentionKernelRow[] Int8V2Rows(AttentionRoute entry, AttentionLayouts layouts, string u8Branch, string f16Branch)
    {
        AttentionKernelCapability cap = Cap("int8.v2", entry, AttentionDTypes.F16 | AttentionDTypes.F32, AttentionDTypes.F16 | AttentionDTypes.F32,
            layouts) with
        {
            StridedViews = true, MinHeadDim = 128, MaxHeadDim = 128, UsesQueryKey = AttentionFormats.Int8, UsesProbValue = AttentionFormats.Int8,
            CaptureSafe = true,
        };
        return
        [
            new DelegateAttentionRow(cap, u8Branch, (in AttentionCall c) => Int8V2Admits(in c, f16Pv: false),
                (in AttentionCall c) => RunInt8AttentionV2(in c, f16Pv: false)),
            new DelegateAttentionRow(cap with { Id = "int8.v2.f16pv", UsesProbValue = AttentionFormats.F16 }, f16Branch,
                (in AttentionCall c) => Int8V2Admits(in c, f16Pv: true), (in AttentionCall c) => RunInt8AttentionV2(in c, f16Pv: true)),
        ];
    }

    private AttentionKernelRow[] BuildDenseRows()
    {
        const AttentionRoute E = AttentionRoute.Dense;
        const AttentionLayouts HM = AttentionLayouts.HeadMajor;
        const AttentionDTypes Half = AttentionDTypes.F16 | AttentionDTypes.BF16;
        return
        [
            // A grouped call whose widened form INT8 v2, Sage or the F16 flash kernel takes keeps that kernel, as it did when
            // the caller widened. Native cuDNN GQA (S.3, S.5, S.16) takes every other grouped call.
            new DelegateAttentionRow(Cap("widen.preferred", E, AnyFloat, AnyFloat, HM) with
                {
                    Gqa = true, Masks = AnyBias, Lowering = AttentionLowering.WidenKv,
                }, null,
                (in AttentionCall c) => c.KvHeads < c.Heads && WidenedTakesEqualHeadKernel(in c),
                (in AttentionCall c) => { DenseViaWidenedKv(in c, "S.20/"); return true; }),
            .. Int8V2Rows(E, HM, "S.17", "S.18"),
            new DelegateAttentionRow(Cap("sage.int8.f16", E, AttentionDTypes.F16, AttentionDTypes.F16, HM) with
                {
                    MinHeadDim = 64, MaxHeadDim = 128, UsesQueryKey = AttentionFormats.Int8, UsesProbValue = AttentionFormats.F16, CaptureSafe = true,
                }, "S.1",
                (in AttentionCall c) => SageF16Preferred(c.Query.Storage, c.Key.Storage, c.Value.Storage, c.Output.Storage, c.Mask.Bias,
                    c.QueryTokens, c.KeyTokens, c.QkHeadDim),
                (in AttentionCall c) => { SageAttentionInt8(c.Output.Storage, c.Query.Storage, c.Key.Storage, c.Value.Storage, c.Scale); return true; }),
            new DelegateAttentionRow(Cap("flash.f16", E, AttentionDTypes.F16, AttentionDTypes.F16, HM) with
                {
                    MinHeadDim = 256, MaxHeadDim = 256, UsesQueryKey = AttentionFormats.F16, UsesProbValue = AttentionFormats.F16, CaptureSafe = true,
                }, "S.2",
                (in AttentionCall c) => FlashF16Eligible(c.Query.Storage, c.Key.Storage, c.Value.Storage, c.Output.Storage, c.Mask.Bias, c.QkHeadDim),
                (in AttentionCall c) =>
                {
                    long h = c.Heads, sq = c.QueryTokens, skv = c.KeyTokens, d = c.QkHeadDim;
                    return TryFlashF16(c.Output.Storage, c.Query.Storage, c.Key.Storage, c.Value.Storage, c.Scale, c.Batch, c.Heads, c.QueryTokens,
                        c.KeyTokens, c.QkHeadDim, HeadMajorStrides(h, sq, d), HeadMajorStrides(h, sq, d), HeadMajorStrides(h, skv, d),
                        HeadMajorStrides(h, skv, d));
                }),
            new DelegateAttentionRow(CudnnSdpaRows.Capability("cudnn.f16", E, AttentionDTypes.F16 | AttentionDTypes.BF16,
                CudnnSdpaRows.AnyView, gqa: true), "S.3",
                (in AttentionCall c) => CudnnSdpaRows.Covers(in c) && CudnnReady(in c),
                (in AttentionCall c) => TryCudnnSdpa(in c), static (in AttentionCall _) => AttentionPreparationCost.None),
            new DelegateAttentionRow(CudnnSdpaRows.Capability("cudnn.f32.sat", E, AttentionDTypes.F32, HM, gqa: true, strided: false) with
                {
                    Saturates = true, Lowering = AttentionLowering.Cast,
                }, "S.5",
                (in AttentionCall c) => c.Query.DType == DType.F32 && CudnnSdpaRows.MaskFits(in c) && CudnnSdpaRows.ViewsFit(in c)
                    && (c.Numerics.LegacyAssertedBounded || _sdpaF16ForceOn) && !_sdpaF16Disabled && CudnnReady(in c),
                (in AttentionCall c) => TryCudnnSdpa(in c), static (in AttentionCall c) => CudnnCastPreparation(in c)),
            new DelegateAttentionRow(CudnnSdpaRows.Capability("cudnn.f32.bf16", E, AttentionDTypes.F32, HM, gqa: true, strided: false) with
                {
                    UsesQueryKey = AttentionFormats.Bf16, UsesProbValue = AttentionFormats.Bf16, NarrowsF32To = AttentionFormats.Bf16,
                    Lowering = AttentionLowering.Cast,
                }, "S.16",
                (in AttentionCall c) => c.Query.DType == DType.F32 && CudnnSdpaRows.MaskFits(in c) && CudnnSdpaRows.ViewsFit(in c)
                    && Bf16CastFits(in c) && CudnnReady(in c, CudnnSdpa.SdpaDtype.BF16),
                (in AttentionCall c) => TryCudnnSdpa(in c, CudnnSdpa.SdpaDtype.BF16), static (in AttentionCall c) => CudnnCastPreparation(in c)),
            new DelegateAttentionRow(Cap("widen.dense", E, AnyFloat, AnyFloat, HM) with
                {
                    Gqa = true, Masks = AnyBias, Lowering = AttentionLowering.WidenKv,
                }, null,
                static (in AttentionCall c) => c.KvHeads < c.Heads,
                (in AttentionCall c) => { DenseViaWidenedKv(in c, "S.19/"); return true; }),
            new DelegateAttentionRow(Cap("tiled.f32", E, AttentionDTypes.F32, AttentionDTypes.F32, HM) with
                {
                    UsesQueryKey = SdpaF32Formats, UsesProbValue = SdpaF32Formats,
                }, "S.9",
                (in AttentionCall c) => c.Mask.Bias is null && c.Query.DType == DType.F32 && TilesScores(in c),
                (in AttentionCall c) => { SdpaTiledF32(c.Output.Storage, c.Query.Storage, c.Key.Storage, c.Value.Storage, c.Scale); return true; }),
            new DelegateAttentionRow(Cap("tiled.f32.keybias", E, AttentionDTypes.F32, AttentionDTypes.F32, HM) with
                {
                    Masks = AnyBias, UsesQueryKey = SdpaF32Formats, UsesProbValue = SdpaF32Formats,
                }, "S.10",
                (in AttentionCall c) => c.Query.DType == DType.F32 && MaskIsKeyOnly(c.Mask.Bias, c.QueryTokens) && TilesScores(in c),
                (in AttentionCall c) =>
                {
                    SdpaTiledF32(c.Output.Storage, c.Query.Storage, c.Key.Storage, c.Value.Storage, c.Scale, c.Mask.Bias);
                    return true;
                }),
            new DelegateAttentionRow(Cap("tiled.cast", E, Half, Half, HM) with
                {
                    UsesQueryKey = SdpaF32Formats, UsesProbValue = SdpaF32Formats, Lowering = AttentionLowering.Cast,
                }, "S.11",
                static (in AttentionCall c) => c.Mask.Bias is null && ScoresPastMaterialized(in c) && OneRowTiles(in c),
                (in AttentionCall c) => { SdpaTiledCast(c.Output.Storage, c.Query.Storage, c.Key.Storage, c.Value.Storage, c.Scale); return true; },
                static (in AttentionCall c) => new AttentionPreparationCost(Cast: AttentionPreparationCost.CastsTo(in c, DType.F32))),
            // The F16-narrowing variant and the F32 one split on the per-call assertion (legacy flag or numerics.sdpaF16). A refusal
            // of F16 excludes the first by declaration and admits the second, so the knob cannot narrow a call that refuses it.
            new DelegateAttentionRow(Cap("materialized.f16", E, AnyFloat, AnyFloat, HM) with
                {
                    Masks = AnyBias, UsesQueryKey = SdpaF32Formats | AttentionFormats.F16, UsesProbValue = SdpaF32Formats | AttentionFormats.F16,
                    Lowering = AttentionLowering.MaterializeScores | AttentionLowering.Cast | AttentionLowering.ExpandMask,
                }, null,
                (in AttentionCall c) => !ScoresPastMaterialized(in c) && (c.Numerics.LegacyAssertedBounded || _sdpaF16ForceOn),
                (in AttentionCall c) =>
                {
                    SdpaMaterialized(c.Output.Storage, c.Query.Storage, c.Key.Storage, c.Value.Storage, c.Mask.Bias, c.Scale, allowF16: true);
                    return true;
                }, (in AttentionCall c) => MaterializedPreparation(in c, allowF16: !_sdpaF16Disabled)),
            new DelegateAttentionRow(Cap("materialized", E, AnyFloat, AnyFloat, HM) with
                {
                    Masks = AnyBias, UsesQueryKey = SdpaF32Formats, UsesProbValue = SdpaF32Formats,
                    Lowering = AttentionLowering.MaterializeScores | AttentionLowering.Cast | AttentionLowering.ExpandMask,
                }, null,
                (in AttentionCall c) => !ScoresPastMaterialized(in c)
                    && (!(c.Numerics.LegacyAssertedBounded || _sdpaF16ForceOn) || (c.Numerics.Refused & AttentionFormats.F16) != 0),
                (in AttentionCall c) =>
                {
                    SdpaMaterialized(c.Output.Storage, c.Query.Storage, c.Key.Storage, c.Value.Storage, c.Mask.Bias, c.Scale, allowF16: false);
                    return true;
                }, static (in AttentionCall c) => MaterializedPreparation(in c, allowF16: false)),
            new DelegateAttentionRow(Cap("refuse", E, AnyFloat, AnyFloat, HM) with { Masks = AnyBias }, null,
                static (in AttentionCall c) => ScoresPastMaterialized(in c),
                static (in AttentionCall c) => throw new AttentionUnsupportedException(
                    $"No bounded CUDA row serves this {c.Query.DType} head-major attention: its {(long)c.Batch * c.Heads * c.QueryTokens * c.KeyTokens} "
                    + $"score elements are past the 2^32 ({MaterializedMaxScores}) the materialized row addresses, and past that a call runs "
                    + "query-tiled only when it is unmasked or F32 with a key-only mask and one query row across its heads, "
                    + $"{(long)c.Batch * c.Heads * c.KeyTokens} score elements, fits too.")),
        ];
    }

    /// <summary>A cuDNN row that casts F32 operands: Q, K and V to a 16-bit type, and the 16-bit output back to F32.</summary>
    private static AttentionPreparationCost CudnnCastPreparation(in AttentionCall c) => new(
        Cast: (c.Query.Storage.ElementCount + c.Key.Storage.ElementCount + c.Value.Storage.ElementCount) * sizeof(ushort)
            + AttentionPreparationCost.Bytes(c.Output));

    /// <summary>The materialized rows: BF16 operands are computed in F32 and an unmasked F32 call in F16 where that is
    /// allowed, each with a cast of Q, K, V and of the output back; the score matrix is built in the compute type; a
    /// key-only mask is expanded to one row per query. An unmasked BF16 call runs query-tiled instead, and builds no full
    /// matrix, when its scores exceed half of free memory or <c>numerics.sdpaForceTiled</c> is set; this states the other
    /// case and so overstates that one by the score matrix.</summary>
    private static AttentionPreparationCost MaterializedPreparation(in AttentionCall c, bool allowF16)
    {
        DType stored = c.Query.DType;
        DType compute = stored == DType.BF16 ? DType.F32 : stored == DType.F32 && c.Mask.Bias is null && allowF16 ? DType.F16 : stored;
        long scores = (long)c.Batch * c.Heads * c.QueryTokens * c.KeyTokens;
        long expanded = c.Mask.Bias is { } mask && MaskIsKeyOnly(mask, c.QueryTokens)
            ? mask.ElementCount / c.KeyTokens * c.QueryTokens * c.KeyTokens * sizeof(float) : 0;
        return new AttentionPreparationCost(Cast: compute == stored ? 0 : AttentionPreparationCost.CastsTo(in c, compute),
            ExpandMask: expanded, MaterializeScores: scores * compute.SizeInBytes);
    }

    /// <summary>The format the F32 SDPA GEMMs multiply in beyond F32: TF32 unless <c>numerics.sdpaNoTf32</c>.</summary>
    private AttentionFormats SdpaF32Formats => _sdpaNoTf32 ? AttentionFormats.None : AttentionFormats.Tf32;

    /// <summary>Score elements the materialized row addresses: its softmax forms each row's offset in 32 bits.</summary>
    internal const long MaterializedMaxScores = 1L << 32;

    /// <summary>The B·H·Sq·Skv score matrix is larger than the materialized row addresses.</summary>
    internal static bool ScoresPastMaterialized(in AttentionCall c) =>
        c.KeyTokens > 0 && (long)c.Batch * c.Heads * c.QueryTokens > MaterializedMaxScores / c.KeyTokens;

    /// <summary>A one-row tile, B·H·Skv scores, is within what the softmax addresses; every tiled row needs it.</summary>
    internal static bool OneRowTiles(in AttentionCall c) => (long)c.Batch * c.Heads * c.KeyTokens <= MaterializedMaxScores;

    /// <summary>The query-tiled gate: a one-row tile the softmax addresses, and forced, an F32 score matrix larger than the gate budget,
    /// or one the materialized row does not address. The forced and past-materialized returns are not gate decisions and are not logged.</summary>
    private bool TilesScores(in AttentionCall c)
    {
        if (!OneRowTiles(in c)) return false;
        if (EngineKnobs.SdpaForceTiled.Value || ScoresPastMaterialized(in c)) return true;
        ulong scoreBytes = (ulong)((long)c.Batch * c.Heads) * (ulong)c.QueryTokens * (ulong)c.KeyTokens * sizeof(float);
        GateReading gate = ReadGate();
        bool over = scoreBytes > gate.Budget;
        LogGate("tiles", over, gate);
        return over;
    }

    /// <summary>The BF16 copies of Q, K, V and the output fit the gate budget (the BF16 cuDNN path); otherwise the F32 path runs.</summary>
    private bool Bf16CastFits(in AttentionCall c)
    {
        ulong castBytes = sizeof(ushort) * ((ulong)c.Query.Storage.ElementCount + (ulong)c.Key.Storage.ElementCount
            + (ulong)c.Value.Storage.ElementCount + (ulong)c.Output.Storage.ElementCount);
        GateReading gate = ReadGate();
        bool over = castBytes > gate.Budget;
        LogGate("bf16cast", over, gate);
        return !over;
    }

    /// <summary>One gate's memory reading: the budget it compares against, and the free and total bytes that budget was made from. Read once per
    /// decision, so the logged free is the one that decided.</summary>
    internal readonly record struct GateReading(ulong Budget, ulong Free, ulong Total);

    /// <summary>Reads free and total VRAM once and returns the gate budget: half of free VRAM, or under <c>numerics.tileFromDevice</c> the one
    /// device gate budget (<see cref="PlannedGateBudget"/>) shared by the tiling, BF16 cast and causal-mask gates.</summary>
    private GateReading ReadGate()
    {
        (nuint memFree, nuint memTotal) = _context.GetMemoryInfo();
        ulong free = (ulong)(TestFreeVramOverride?.Invoke() ?? memFree);
        ulong total = memTotal;
        ulong budget = EngineKnobs.TileFromDevice.Value == true ? PlannedGateBudget(total, AttentionHeadroomBytes) : free / 2;
        return new GateReading(budget, free, total);
    }

    /// <summary>Logs one budget gate's decision to <see cref="TileFreeLog"/> under <c>numerics.tileFromDevice</c>; knob off, nothing. A gate
    /// that decides with the knob off does not log, so an ordinary run's log is empty.</summary>
    internal void LogGate(string gate, bool over, GateReading reading)
    {
        if (EngineKnobs.TileFromDevice.Value != true) return;
        TileFreeLog.RecordGate(gate, reading.Free, reading.Total, over);
    }

    /// <summary>The one gate budget under <c>numerics.tileFromDevice</c>: half of the device's total VRAM, or the free VRAM when that is less. The
    /// total half makes a gate's path the same on every run of one device while free VRAM is ample; the free clamp stops a gate choosing a buffer
    /// the card does not have free now. So the path can still move when free falls below half the total: the A/B rows name the free reading of
    /// each run. The tile rung no longer sets a gate; it sets only the tile height (<see cref="TileRowsFromDevice"/>).</summary>
    /// <remarks>Under the knob the budget reads no free memory. While a streaming scope is open it is half its noted headroom
    /// (<c>BudgetHeadroomBytes</c>, the planner's free-after-prefix, a function of model and tokens), capped at half the device total: the
    /// same "half of free" the knob-off path uses, with the free replaced by the planner's figure. With no scope open it is the tile rung of
    /// the device (<see cref="TileRungBytes"/>), small and free-independent.</remarks>
    internal static ulong PlannedGateBudget(ulong deviceTotalBytes, ulong headroomBytes)
    {
        if (headroomBytes == 0) return (ulong)TileRungBytes(deviceTotalBytes);
        return Math.Min(deviceTotalBytes / 2, headroomBytes / 2);
    }

    /// <summary>The headroom a streaming scope noted, 0 when none is open.</summary>
    internal ulong AttentionHeadroomBytes => (ulong)Math.Max(0L, _attentionHeadroom);

    private long _attentionHeadroom;

    /// <inheritdoc/>
    public void NoteAttentionHeadroom(long bytes) => _attentionHeadroom = bytes;


    /// <summary>Whether the equal-head form of a grouped call runs on INT8 v2, Sage or the F16 flash kernel: the kernels the
    /// token-major grouped row yields to and <c>widen.preferred</c> widens for, so the two cannot disagree.</summary>
    private bool WidenedTakesEqualHeadKernel(in AttentionCall c) =>
        Int8V2TakesWidened(in c)
        // Sage computes QK in INT8: a call that refuses INT8 would be widened only for the inner plan to exclude Sage.
        || ((c.Numerics.Refused & AttentionFormats.Int8) == 0 && SageF16Preferred(c.Query.Storage, c.Key.Storage, c.Value.Storage,
            c.Output.Storage, c.Mask.Bias, c.QueryTokens, c.KeyTokens, c.QkHeadDim))
        || FlashF16Eligible(c.Query.Storage, c.Key.Storage, c.Value.Storage, c.Output.Storage, c.Mask.Bias, c.QkHeadDim);

    /// <summary>The widening lowering for a grouped call: repeat K/V to the query head count, then re-enter dense planning
    /// with the original mask, scale and numerical permissions.</summary>
    private void DenseViaWidenedKv(in AttentionCall c, string branch)
    {
        Tensor key = c.Key.Storage, value = c.Value.Storage;
        TensorShape widenedShape = new(c.Batch, c.Heads, c.KeyTokens, c.QkHeadDim);
        Tensor widenedKey = new(widenedShape, key.DType), widenedValue = new(widenedShape, value.DType);
        try
        {
            StridedCopies.RepeatInterleave(this, widenedKey, key, 1, c.KvGroup);
            StridedCopies.RepeatInterleave(this, widenedValue, value, 1, c.KvGroup);
            ExecuteDenseAttention(AttentionCall.FromScaledDotProductAttention(c.Output.Storage, c.Query.Storage, widenedKey, widenedValue,
                c.Mask.Bias, c.Scale, allowF16: false) with { Numerics = c.Numerics });
            t_attentionRoute = AttentionRouteText.Nested(branch, t_attentionRoute);
        }
        finally
        {
            widenedKey.Dispose();
            widenedValue.Dispose();
        }
    }

    // ── token-major ScaledDotProductAttentionTokenMajor: M.1-M.3, and the grouped-query lowering ────────────────────

    private AttentionKernelRow[] BuildTokenMajorRows()
    {
        const AttentionRoute E = AttentionRoute.TokenMajor;
        const AttentionLayouts TM = AttentionLayouts.TokenMajor;
        return
        [
            .. Int8V2Rows(E, TM, "M.4", "M.5"),
            new DelegateAttentionRow(Cap("flash.f16", E, AttentionDTypes.F16, AttentionDTypes.F16, TM) with
                {
                    MaxBatch = 1, MinHeadDim = 256, MaxHeadDim = 256, UsesQueryKey = AttentionFormats.F16, UsesProbValue = AttentionFormats.F16, CaptureSafe = true,
                }, "M.1",
                (in AttentionCall c) => FlashF16Eligible(c.Query.Storage, c.Key.Storage, c.Value.Storage, c.Output.Storage, c.Mask.Bias, c.QkHeadDim),
                (in AttentionCall c) =>
                {
                    CudaKernels.FlashStrides tokenMajor = new(0, (ulong)c.QkHeadDim, (ulong)c.Heads * (ulong)c.QkHeadDim);
                    return TryFlashF16(c.Output.Storage, c.Query.Storage, c.Key.Storage, c.Value.Storage, c.Scale, 1, c.Heads, c.QueryTokens,
                        c.KeyTokens, c.QkHeadDim, tokenMajor, tokenMajor, tokenMajor, tokenMajor);
                }),
            new DelegateAttentionRow(CudnnSdpaRows.Capability("cudnn.tokenmajor", E,
                    AttentionDTypes.F16 | AttentionDTypes.BF16 | AttentionDTypes.F32, CudnnSdpaRows.AnyView) with
                {
                    // F32 operands are cast to the half type and the output back; half operands are read in place.
                    Saturates = true, Lowering = AttentionLowering.Cast,
                }, "M.2",
                // The Sage detour is the permute row's; a view or batch that row cannot take stays on cuDNN.
                (in AttentionCall c) => !(SageTokenMajorDetour && WholeSequence(in c) && SageF16Preferred(c.Query.Storage, c.Key.Storage, c.Value.Storage,
                        c.Output.Storage, c.Mask.Bias, c.QueryTokens, c.KeyTokens, c.QkHeadDim))
                    && CudnnSdpaRows.MaskFits(in c) && CudnnSdpaRows.ViewsFit(in c)
                    && (CudnnSdpaRows.HalfOperands(in c)
                        || (c.Query.DType == DType.F32 && (c.Numerics.LegacyAssertedBounded || _sdpaF16ForceOn) && !_sdpaF16Disabled))
                    && CudnnReady(in c),
                (in AttentionCall c) => RunCudnnTokenMajor(in c),
                static (in AttentionCall c) => c.Query.DType == DType.F32 ? CudnnCastPreparation(in c) : AttentionPreparationCost.None),
            new DelegateAttentionRow(Cap("permute.dense", E, AnyFloat, AnyFloat, TM) with
                {
                    MaxBatch = 1, Masks = AnyBias, Lowering = AttentionLowering.Permute,
                }, null,
                static (in AttentionCall c) => c.Mask.Bias is not { } mask || TokenMajorMaskFits(mask, c.Heads, c.QueryTokens, c.KeyTokens),
                (in AttentionCall c) => { TokenMajorViaHeadMajor(in c); return true; }),
        ];
    }

    private AttentionKernelRow[] BuildTokenMajorGqaRows() =>
    [
        // Grouped fp16/bf16 in place. It yields a whole-sequence call INT8 v2, Sage or the F16 flash kernel takes once
        // widened: the permute row's dense planner widens for exactly those (widen.preferred) and runs native GQA otherwise.
        new DelegateAttentionRow(CudnnSdpaRows.Capability("cudnn.tokenmajor.gqa", AttentionRoute.TokenMajorGqa,
                AttentionDTypes.F16 | AttentionDTypes.BF16, CudnnSdpaRows.AnyView, gqa: true), "G.1",
            (in AttentionCall c) => c.KvHeads < c.Heads && CudnnSdpaRows.Covers(in c)
                && (!WholeSequence(in c) || !WidenedTakesEqualHeadKernel(in c))
                && CudnnReady(in c),
            (in AttentionCall c) => RunCudnnTokenMajor(in c),
            // Half operands only, grouped in place: nothing is cast or repeated.
            static (in AttentionCall _) => AttentionPreparationCost.None),
        new DelegateAttentionRow(Cap("permute.dense", AttentionRoute.TokenMajorGqa, AnyFloat, AnyFloat, AttentionLayouts.TokenMajor) with
            {
                MaxBatch = 1, Gqa = true, Masks = AnyBias, Lowering = AttentionLowering.Permute,
            }, null,
            // It runs the head-major entry, which takes the masks that entry takes.
            static (in AttentionCall c) => c.Mask.Bias is not { } mask || HeadMajorMaskFits(mask, c.Batch, c.Heads, c.QueryTokens, c.KeyTokens),
            (in AttentionCall c) => { GroupedTokenMajorViaHeadMajor(in c); return true; }),
    ];

    /// <summary>The knob, the session, the head dim and the health of the signature the call runs under, F32 operands cast to
    /// <paramref name="castTarget"/>.</summary>
    private bool CudnnReady(in AttentionCall c, CudnnSdpa.SdpaDtype castTarget = CudnnSdpa.SdpaDtype.F16) =>
        !_cudnnSdpaDead && CudnnSdpa.ShapeSupported(c.QkHeadDim)
        && _cudnnSdpaHealth.Eligible(CudnnSdpaSignature.Of(in c, castTarget), Environment.TickCount64) && SdpaCudnnOn;

    /// <summary>One sequence of whole tensors: all the permuting and widening rows take.</summary>
    private static bool WholeSequence(in AttentionCall c) =>
        c.Batch == 1 && c.Query.IsPlain && c.Key.IsPlain && c.Value.IsPlain && c.Output.IsPlain;

    /// <summary>The token-major launch shared by the equal-head and grouped rows.</summary>
    private bool RunCudnnTokenMajor(in AttentionCall c)
    {
        using OpScope _op = EnterOp(nameof(ScaledDotProductAttentionTokenMajor));
        EnsureKernels();
        return TryCudnnSdpa(in c);
    }

    /// <summary>The masks the permuting token-major row takes: the head-major dense planner's own predicate at batch 1, since the row
    /// runs that planner on the permuted operands. A key-padding bias is <c>[1, 1, 1, keys]</c> and broadcasts over the query rows;
    /// the former exact <c>[.., sq, skv]</c> match refused it, so a padded token-major call found no row.</summary>
    private static bool TokenMajorMaskFits(Tensor mask, long heads, long sq, long skv) => HeadMajorMaskFits(mask, 1, heads, sq, skv);

    /// <summary>What <see cref="AttentionMaskLayout.Of"/> accepts, without throwing.</summary>
    private static bool HeadMajorMaskFits(Tensor mask, long batch, long heads, long sq, long skv) =>
        mask.DType == DType.F32 && mask.ElementCount <= int.MaxValue && sq * skv <= int.MaxValue
        && AttentionMaskLayout.Broadcasts(mask.Shape, batch, heads, sq, skv);

    /// <summary>Grouped token-major attention permuted into the dense planner, which owns native GQA and any compatibility widening.</summary>
    private void GroupedTokenMajorViaHeadMajor(in AttentionCall c) => TokenMajorViaHeadMajor(in c, "MG/");

    /// <summary>Equal-head token-major attention as head-major SDPA (M.3).</summary>
    private void TokenMajorViaHeadMajor(in AttentionCall c) => TokenMajorViaHeadMajor(in c, "M.3/");

    /// <summary>Q/K/V permuted in without changing their head counts, the dense entry point, then the output permuted back.</summary>
    private void TokenMajorViaHeadMajor(in AttentionCall c, string branch)
    {
        Tensor output = c.Output.Storage, query = c.Query.Storage, key = c.Key.Storage, value = c.Value.Storage;
        int heads = c.Heads, kvHeads = c.KvHeads, headDim = c.QkHeadDim, sq = c.QueryTokens, skv = c.KeyTokens;
        Tensor qMh = new Tensor(new TensorShape(1, heads, sq, headDim), query.DType);
        Tensor kMh = new Tensor(new TensorShape(1, kvHeads, skv, headDim), key.DType);
        Tensor vMh = new Tensor(new TensorShape(1, kvHeads, skv, headDim), value.DType);
        Tensor oMh = new Tensor(new TensorShape(1, heads, sq, headDim), output.DType);
        try
        {
            Permute0213(qMh, query, sq, heads, headDim);
            Permute0213(kMh, key, skv, kvHeads, headDim);
            Permute0213(vMh, value, skv, kvHeads, headDim);
            ExecuteDenseAttention(AttentionCall.FromScaledDotProductAttention(oMh, qMh, kMh, vMh,
                c.Mask.Bias, c.Scale, allowF16: false) with { Numerics = c.Numerics });
            Permute0213(output, oMh, heads, sq, headDim);
            t_attentionRoute = AttentionRouteText.Nested(branch, t_attentionRoute);
        }
        finally
        {
            qMh.Dispose(); kMh.Dispose(); vMh.Dispose(); oMh.Dispose();
        }
    }

    // ── FlashAttention: F.2-F.7 ──────────────────────────────────────────────────────────────────────────────────

    private AttentionKernelRow[] BuildFlashRows()
    {
        const AttentionRoute E = AttentionRoute.Flash;
        const AttentionLayouts HM = AttentionLayouts.HeadMajor;
        const AttentionMaskSupport CW = AttentionMaskSupport.Causal | AttentionMaskSupport.Window;
        return
        [
            // The only flash row that takes a key length per sequence over a dense cache (F.10 and F.11 take them over pages), and
            // it takes nothing else (its admission requires the lengths), so its place in the list is free and the single-length
            // rows keep every call they had. Not capture-safe: the lengths are host values uploaded for the call.
            new DelegateAttentionRow(Cap("flash.decode.lengths", E, AttentionDTypes.F32,
                    AttentionDTypes.F32 | AttentionDTypes.F16 | AttentionDTypes.BF16, HM | AttentionLayouts.TokenMajor) with
                {
                    MinHeadDim = 64, MaxHeadDim = 256, Gqa = true, Masks = AttentionMaskSupport.Causal, SequenceLengths = true, Lse = true,
                    DeviceSequenceLengths = true,
                }, "F.9",
                (in AttentionCall c) => DecodeLengthsAdmits(in c),
                (in AttentionCall c) =>
                {
                    FlashAttentionDecodeLengths(in c);
                    return true;
                },
                // Operands are read in place; the lengths upload is a staging copy, recorded as one.
                static (in AttentionCall _) => AttentionPreparationCost.None),
            // The only flash row for a paged call without per-sequence lengths (F.10 and F.11 take the paged calls that state them).
            // The dense rows exclude a paged call, so its place in the list is free.
            new DelegateAttentionRow(Cap("flash.decode.paged", E, AttentionDTypes.F32, AttentionDTypes.F32, HM) with
                {
                    MinHeadDim = 64, MaxHeadDim = 128, Gqa = true, Masks = CW, LogitTerms = true, MaxBatch = 1, MaxQueryTokens = 1,
                    PagedKv = true,
                }, "F.8",
                (in AttentionCall c) => PagedDecodeAdmits(in c),
                (in AttentionCall c) =>
                {
                    FlashAttentionDecodePaged(in c);
                    return true;
                },
                // The kernel reads the page buffers in place through the table: nothing is gathered, cast or repeated.
                static (in AttentionCall _) => AttentionPreparationCost.None),
            // Many one-row sequences over one shared page buffer whose lines list distinct pages (a sparse selection's prefill):
            // rows go 16 at a time against the union of their pages, on F16 tensor cores. Ahead of F.10, which keeps every call
            // this one declines (a short batch, an LSE, an F16 or BF16 cache, lines not stated distinct, F16 refused, the knob off).
            new DelegateAttentionRow(Cap("flash.prefill.lengths.paged", E, AttentionDTypes.F32, AttentionDTypes.F32,
                    HM | AttentionLayouts.TokenMajor) with
                {
                    MinHeadDim = 128, MaxHeadDim = 256, Gqa = true, Masks = AttentionMaskSupport.Causal, SequenceLengths = true,
                    PagedKv = true, MaxQueryTokens = 1, UsesQueryKey = AttentionFormats.F16, UsesProbValue = AttentionFormats.F16, Saturates = true,
                }, "F.11",
                (in AttentionCall c) => PagedPrefillAdmits(in c),
                (in AttentionCall c) =>
                {
                    FlashAttentionPagedPrefill(in c);
                    return true;
                },
                // The pages are read in place and cast to F16 as each tile is staged; nothing is gathered ahead of the kernel.
                static (in AttentionCall _) => AttentionPreparationCost.None),
            // F.9 over one shared page buffer: each sequence reads its rows through its own line of the page table. The only
            // row that takes paged keys with sequence lengths, so it follows F.8: a paged call without lengths is F.8's,
            // and a row that takes lengths does not exclude a call without them.
            new DelegateAttentionRow(Cap("flash.decode.lengths.paged", E, AttentionDTypes.F32,
                    AttentionDTypes.F32 | AttentionDTypes.F16 | AttentionDTypes.BF16, HM | AttentionLayouts.TokenMajor) with
                {
                    MinHeadDim = 64, MaxHeadDim = 256, Gqa = true, Masks = AttentionMaskSupport.Causal, SequenceLengths = true, Lse = true,
                    PagedKv = true, DeviceSequenceLengths = true,
                }, "F.10",
                (in AttentionCall c) => DecodeLengthsPagedAdmits(in c),
                (in AttentionCall c) =>
                {
                    FlashAttentionDecodeLengths(in c);
                    return true;
                },
                static (in AttentionCall _) => AttentionPreparationCost.None),
            // Causal prefill keeps 64: LLM prefill below that head dim has not been measured on cuDNN.
            new DelegateAttentionRow(Cap("cudnn.causal", E, AttentionDTypes.F32, AttentionDTypes.F32, HM) with
                {
                    MinHeadDim = 64, MaxHeadDim = 256, Gqa = true, Masks = CW, MinQueryTokens = 2, UsesQueryKey = AttentionFormats.F16,
                    UsesProbValue = AttentionFormats.F16, Saturates = true,
                    Lowering = AttentionLowering.Cast | AttentionLowering.MaterializeMask,
                }, "F.2",
                (in AttentionCall c) =>
                {
                    Tensor key = c.Key.Storage, value = c.Value.Storage;
                    bool f16Kv = key.DType == DType.F16 && value.DType == DType.F16;
                    int kvLen = c.Positions.KvLength, d = c.QkHeadDim;
                    return c.Mask.Causal && c.QueryTokens > 1 && c.Batch == 1 && c.KeyTokens == kvLen
                        && c.Logits.Softcap == 0f && c.Logits.Sinks is null && c.Logits.AlibiSlopes is null
                        && c.Query.DType == DType.F32 && c.Output.DType == DType.F32 && !f16Kv && value.DType == DType.F32
                        && _kernels is not null && _kernels.HasCausalMaskKernel
                        && !_cudnnSdpaDead && CudnnSdpa.ShapeSupported(d)
                        && _cudnnSdpaHealth.Eligible(CudnnSdpaSignature.For(DType.F32, c.Heads, c.KvHeads, d, new CudnnBias(1, 1, c.QueryTokens)),
                            Environment.TickCount64)
                        && CausalMaskFits(c.QueryTokens, kvLen, c.Heads, c.KvHeads, d) && SdpaCudnnOn;
                },
                (in AttentionCall c) => TryCausalPrefillSdpa(c.Output.Storage, c.Query.Storage, c.Key.Storage, c.Value.Storage, c.Heads, c.KvHeads,
                    c.QueryTokens, c.Positions.KvLength, c.Positions.QueryOffset, c.Mask.LegacySlidingWindow, c.QkHeadDim, c.Scale),
                static (in AttentionCall c) => CudnnCastPreparation(in c) with
                {
                    MaterializeMask = (long)c.QueryTokens * c.Positions.KvLength * sizeof(float),
                }),
            // The unmasked counterpart of F.2: a prefill that attends every key (an encoder, a bidirectional trunk) has no causal bit for
            // F.2 and F.3, so it fell to the scalar F32 kernel below, whose time grows with the square of the length (2,930 tokens of an
            // 8B trunk took 32 s on an RTX 3060). Chosen by what the call is (unmasked, no logit terms, whole F32 tensors, as many
            // key rows in the buffer as keys in use), never by the model. cuDNN's fused engine runs it behind the saturating F16 cast,
            // and only for a call that grants F16 (AttentionNumerics.F16Saturating): every other unmasked call, and one that refuses
            // F16, runs under HighPrecisionGemm or sets numerics.sdpaNoF16, keeps the F32 kernel.
            new DelegateAttentionRow(CudnnSdpaRows.Capability("cudnn.bidirectional", E, AttentionDTypes.F32, HM, gqa: true, strided: false) with
                {
                    Masks = AttentionMaskSupport.None, MinQueryTokens = Fa2MinQueryRows, Saturates = true, Lowering = AttentionLowering.Cast,
                    NarrowsF32To = AttentionFormats.F16,
                }, "F.12",
                (in AttentionCall c) => !c.Mask.Causal && c.Batch == 1 && c.KeyTokens == c.Positions.KvLength
                    && !HighPrecisionGemm && !_sdpaF16Disabled && CudnnSdpaRows.ViewsFit(in c) && Bf16CastFits(in c) && CudnnReady(in c),
                (in AttentionCall c) => TryCudnnSdpa(in c), static (in AttentionCall c) => CudnnCastPreparation(in c)),
            new DelegateAttentionRow(Cap("fa2.causal", E, AttentionDTypes.F32, AttentionDTypes.F32 | AttentionDTypes.F16, HM) with
                {
                    MinHeadDim = 64, MaxHeadDim = 128, Gqa = true, Masks = CW, MinQueryTokens = Fa2MinQueryRows, UsesQueryKey = AttentionFormats.F16,
                    UsesProbValue = AttentionFormats.F16, Saturates = true, CaptureSafe = true,
                    // An F32 cache is copied to F16; an F16 cache is read in place and the cast then costs nothing.
                    Lowering = AttentionLowering.Cast,
                }, "F.3",
                (in AttentionCall c) =>
                {
                    Tensor key = c.Key.Storage, value = c.Value.Storage;
                    bool f16Kv = key.DType == DType.F16 && value.DType == DType.F16;
                    return c.Mask.Causal && c.QueryTokens >= Fa2MinQueryRows && c.Logits.Sinks is null && c.Logits.AlibiSlopes is null
                        && c.Logits.Softcap == 0f && c.Query.DType == DType.F32 && c.Output.DType == DType.F32
                        && (key.DType == DType.F32 || f16Kv) && value.DType == key.DType
                        && _kernels is { HasFa2Causal: true } && CudaKernels.Fa2SupportsHeadDim(c.QkHeadDim)
                        && c.Heads % Math.Max(1, c.KvHeads) == 0 && CudaKernels.GridYzFits(c.Heads, c.Batch)
                        && (f16Kv || CudaKernels.KvToF16GridFits(c.Positions.KvLength, c.QkHeadDim)) && EngineKnobs.Fa2Prefill.Value;
                },
                (in AttentionCall c) =>
                {
                    Tensor key = c.Key.Storage, value = c.Value.Storage;
                    bool f16Kv = key.DType == DType.F16 && value.DType == DType.F16;
                    int kvGroup = c.KvGroup;
                    FlashAttentionFa2(c.Output.Storage, c.Query.Storage, key, value, c.Batch, c.Heads, c.KvHeads, c.QueryTokens, c.KeyTokens,
                        c.QkHeadDim, c.Positions.KvLength, kvGroup <= 0 ? 1 : kvGroup, c.Positions.QueryOffset, c.Scale, c.Mask.LegacySlidingWindow, f16Kv);
                    return true;
                },
                // An F32 cache becomes a tight F16 copy of its valid keys and of its valid values; an F16 cache is read in place.
                static (in AttentionCall c) => c.Key.DType == DType.F16 ? AttentionPreparationCost.None
                    : new AttentionPreparationCost(Cast: 2L * c.Batch * c.KvHeads * c.Positions.KvLength * c.QkHeadDim * sizeof(ushort))),
            new DelegateAttentionRow(Cap("flash.decode", E, AttentionDTypes.F32, AttentionDTypes.F32 | AttentionDTypes.F16, HM) with
                {
                    MaxHeadDim = 1024, Gqa = true, Masks = CW, LogitTerms = true, CaptureSafe = true,
                }, null,
                static (in AttentionCall c) => true,
                (in AttentionCall c) =>
                {
                    FlashAttentionDecode(c.Output.Storage, c.Query.Storage, c.Key.Storage, c.Value.Storage, c.Positions.KvLength, c.KvGroup,
                        c.Mask.Causal, c.Positions.QueryOffset, c.Scale, c.Logits.Softcap, c.Logits.Sinks, c.Mask.LegacySlidingWindow, c.Logits.AlibiSlopes);
                    return true;
                }, static (in AttentionCall _) => AttentionPreparationCost.None),
        ];
    }

    // ── FlashAttentionDev: V.0-V.5 ──────────────────────────────────────────────────────────────────────────────

    private AttentionKernelRow[] BuildFlashDeviceRows()
    {
        const AttentionRoute E = AttentionRoute.FlashDevice;
        const AttentionMaskSupport CW = AttentionMaskSupport.Causal | AttentionMaskSupport.Window;
        return
        [
            new DelegateAttentionRow(Cap("flash.eager", E, AnyFloat, AnyFloat, AttentionLayouts.HeadMajor) with
                {
                    Gqa = true, Masks = CW, LogitTerms = true, DevicePositions = true,
                }, null,
                static (in AttentionCall c) =>
                {
                    Tensor key = c.Key.Storage, value = c.Value.Storage;
                    bool devF16Kv = key.DType == DType.F16 && value.DType == DType.F16;
                    return c.Positions.DeviceHandle == 0 || c.Query.DType != DType.F32 || c.Output.DType != DType.F32
                        || (!devF16Kv && (key.DType != DType.F32 || value.DType != DType.F32));
                },
                (in AttentionCall c) =>
                {
                    FlashAttention(c.Output.Storage, c.Query.Storage, c.Key.Storage, c.Value.Storage, c.Positions.KvLength, c.KvGroup,
                        c.Mask.Causal, c.Positions.QueryOffset, c.Scale, c.Logits.Softcap, sink: null, c.Mask.LegacySlidingWindow, alibiSlopes: null);
                    t_attentionRoute = AttentionRouteText.Nested("V.0/", t_attentionRoute);
                    return true;
                }),
            new DelegateAttentionRow(Cap("flash.decode.device", E, AttentionDTypes.F32, AttentionDTypes.F32 | AttentionDTypes.F16,
                    AttentionLayouts.HeadMajor) with
                {
                    Gqa = true, Masks = CW, LogitTerms = true, DevicePositions = true, CaptureSafe = true,
                }, null,
                static (in AttentionCall c) => true,
                (in AttentionCall c) =>
                {
                    FlashAttentionDeviceDecode(c.Output.Storage, c.Query.Storage, c.Key.Storage, c.Value.Storage, c.Positions.KvLength,
                        c.KvGroup, c.Mask.Causal, c.Positions.QueryOffset, c.Scale, c.Positions.DeviceHandle, c.Logits.Softcap,
                        c.Mask.LegacySlidingWindow, c.Numerics.FastExp);
                    return true;
                }),
        ];
    }

    /// <summary>The grouped-query token-major contract: Q/output carry <paramref name="heads"/> heads, K/V
    /// <paramref name="kvHeads"/>, which divides it.</summary>
    internal static void ValidateTokenMajorGqaAttentionContract(Tensor output, Tensor query, Tensor key, Tensor value,
        int heads, int kvHeads, int headDim, float scale)
    {
        if (heads <= 0 || kvHeads <= 0 || headDim <= 0 || heads % kvHeads != 0)
            throw new ArgumentException(
                $"Grouped token-major SDPA needs positive heads, kvHeads and headDim with kvHeads dividing heads; got heads={heads}, kvHeads={kvHeads}, headDim={headDim}.");
        // Krea2 hands rank-4 [1, S, H, D] operands and a rank-3 [1, S, H·D] output.
        static bool Fits(Tensor t, int h, int d) => t.Shape.Rank switch
        {
            2 => t.Shape[1] == (long)h * d,
            3 => t.Shape[0] == 1 && t.Shape[2] == (long)h * d,
            4 => t.Shape[0] == 1 && t.Shape[2] == h && t.Shape[3] == d,
            _ => false,
        };
        if (!Fits(output, heads, headDim) || !Fits(query, heads, headDim) || !Fits(key, kvHeads, headDim) || !Fits(value, kvHeads, headDim))
            throw new ArgumentException(
                $"Grouped token-major SDPA requires Q/output with {heads} heads and K/V with {kvHeads} heads of {headDim}; got output={output.Shape}, Q={query.Shape}, K={key.Shape}, V={value.Shape}.");
        if (TokenMajorRows(output) != TokenMajorRows(query) || TokenMajorRows(key) != TokenMajorRows(value))
            throw new ArgumentException($"Grouped token-major SDPA row counts disagree; got output={output.Shape}, Q={query.Shape}, K={key.Shape}, V={value.Shape}.");
        if (!float.IsFinite(scale))
            throw new ArgumentOutOfRangeException(nameof(scale), "SDPA scale must be finite.");
        if (query.DType != DType.F32 && query.DType != DType.F16 && query.DType != DType.BF16)
            throw new NotSupportedException($"SDPA supports F32/F16/BF16 tensors; got {query.DType}.");
        if (output.DType != query.DType || key.DType != query.DType || value.DType != query.DType)
            throw new ArgumentException(
                $"SDPA requires matching output/Q/K/V dtypes; got output={output.DType}, Q={query.DType}, K={key.DType}, V={value.DType}.");
        if (TokenMajorRows(query) <= 0 || TokenMajorRows(key) <= 0)
            throw new ArgumentException($"Grouped token-major SDPA needs at least one query and one key row; got Q={query.Shape}, K={key.Shape}.");
    }
}
