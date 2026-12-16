namespace HartsyInference.Core.Configuration;

public static partial class KnobProfiles
{
    /// <summary>The <c>old-routes</c> profile: every route the Qwen4 series added that rounds differently (its selection and paged attention,
    /// staged DeltaNet scan, quantized expert kernels, grouped expert offload, device n-gram layer, many-row gated read, stage pipeline, step
    /// graphs and prefix reuse) off, so a model runs the routes it ran before them, for debugging and parity work.</summary>
    /// <remarks><c>numerics.sdpaNoTf32</c> is read when a model is built, so select the profile for the whole process (the settings file's
    /// <c>profile</c> or <c>--profile old-routes</c>); a per-request profile cannot change it on a model already built. It also runs the F32
    /// attention GEMMs in plain FP32. Every default-on numerics switch is either pinned here or listed as older than these routes in
    /// <c>KnobProfileOldRoutesTests</c>, so a new route cannot be left out unnoticed.</remarks>
    public static KnobProfile OldRoutes => OldRoutesProfile;

    private static readonly KnobProfile OldRoutesProfile = KnobProfile.Create("old-routes")
        // Qwen4's host-masked dense attention and host selection instead of the device selection and paged attention.
        .With(EngineKnobs.SdpaNoTf32, true)
        .With(EngineKnobs.PagedPrefillF16, false)
        // The staged readout is S·q + δ(k·q) where the row-per-warp scan reads (S + kδ)·q.
        .With(EngineKnobs.SsmScanStaged, false)
        // BF16 tiles from the quantized stacks instead of the grouped cuBLAS calls over a dequantized stack.
        .With(EngineKnobs.MoeGroupedMma, false)
        .With(EngineKnobs.MoeGroupedOffload, false)
        // The device n-gram layer's F32 norm against the host's double accumulation, for a step and for a pass.
        .With(EngineKnobs.Qwen4DeviceNgram, false)
        .With(EngineKnobs.Qwen4DeviceNgramRows, false)
        .With(EngineKnobs.HcGatedRows, false)
        .With(EngineKnobs.Qwen4StagePipeline, false)
        // The tiled indexer scores are bit-identical but belong to the same series. (numerics.qwen4SplitPasses and numerics.qwen4DensePaged
        // are off by default, so they need no pin.)
        .With(EngineKnobs.IndexerScoresTiled, false)
        .With(EngineKnobs.Qwen4StepGraph, false)
        // The past-budget step's paged decode splits by the bound, not the length.
        .With(EngineKnobs.Qwen4DeviceSelectionStep, false)
        // A follow-up turn prefills in other passes than a fresh one.
        .With(EngineKnobs.TextPrefixReuse, false);
}
