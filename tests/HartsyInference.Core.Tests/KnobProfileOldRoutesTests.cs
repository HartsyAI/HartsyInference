using HartsyInference.Core.Configuration;
using Xunit;

namespace HartsyInference.Core.Tests;

/// <summary>The <c>old-routes</c> profile (<see cref="KnobProfiles.OldRoutes"/>) turns off every numerics route the Qwen4 series added. Every
/// numerics setting, of any type, must be pinned by it or named below as older than those routes, so a route added later behind a setting
/// fails here until someone decides which it is. A route added with no setting at all is outside the reach of this test.</summary>
public sealed class KnobProfileOldRoutesTests
{
    /// <summary>Numerics settings older than the routes the profile pins: the old routes ran with them at their defaults (or they belong to
    /// other models), so the profile leaves them alone.</summary>
    private static readonly HashSet<string> OlderKnobs = new(StringComparer.Ordinal)
    {
        "numerics.animaBypassLlmAdapter", "numerics.animaExactGelu", "numerics.animaF16", "numerics.attnCombineQ8",
        "numerics.audioConvCudnn", "numerics.audioConvLengthBuckets", "numerics.audioLmQuant", "numerics.auraflowPacked",
        "numerics.bf16Gemv", "numerics.cfgInterval", "numerics.chromaFusedQkv", "numerics.convChannelsLast", "numerics.convCudnn",
        "numerics.convCudnnF32", "numerics.convrotWide", "numerics.cpuThreads", "numerics.csmCfgBatch", "numerics.csmCfgGraph",
        "numerics.csmDeviceFrame", "numerics.csmGraph", "numerics.cudnnDeterministic", "numerics.decodeResidualFold",
        "numerics.depthPro2Attention", "numerics.depthPro2Tf32", "numerics.ditF16", "numerics.ditGraph", "numerics.ditGraphDefaultOn",
        "numerics.dp4aOn", "numerics.epilogueFusion", "numerics.f5Graph", "numerics.fa2Prefill", "numerics.flashDecodeGqa",
        "numerics.flashF16", "numerics.flashSplitForce", "numerics.flashSplitOff", "numerics.flowF16Weights", "numerics.flux2Qwen8bEncoder",
        "numerics.flux3F16", "numerics.fp4Native", "numerics.fp8CastLadder", "numerics.fp8F16", "numerics.fp8F32", "numerics.fp8Native",
        "numerics.fp8StaticInputScale", "numerics.fusedFfn", "numerics.gemmF16", "numerics.gemvKsplit", "numerics.gemvWpb",
        "numerics.graphDecode", "numerics.groupedLinear", "numerics.h3ChainCarryLatents", "numerics.hiftDeterministic",
        "numerics.hiftStreamMargin", "numerics.highPrecisionGemm", "numerics.int8AttnV2", "numerics.int8AttnV2F16Pv",
        "numerics.int8AttnV2MinTokens", "numerics.int8AttnV2Rotate", "numerics.int8AttnV2VTile", "numerics.int8FusedMma",
        "numerics.int8MmaSwizzle", "numerics.int8MmaWideGate", "numerics.krea2FullPrecision", "numerics.lensBf16", "numerics.lmNormFast",
        "numerics.lmNormWide", "numerics.longcatAttentionF16", "numerics.longcatBf16Residual", "numerics.longcatDitBf16",
        "numerics.longcatFp8Ffn", "numerics.longcatInt8WeightOnly", "numerics.longcatRefine", "numerics.ltx2Ancestral",
        "numerics.ltx2DiffusionVae", "numerics.ltx2Gatefuse", "numerics.ltx2Ropef16", "numerics.ltx2SageTokenmajor", "numerics.ltx2Shift",
        "numerics.ltx2ShiftMaxTokens", "numerics.ltx2Tokenmajor", "numerics.ltx2TwoStage", "numerics.mm3CfgBatch", "numerics.mm3DepthQuant",
        "numerics.mm3DeviceAr", "numerics.mm3FlowCfgBatch", "numerics.modulateEmitFp8",
        "numerics.moeExpertPrefetchThreads", "numerics.moeFused", "numerics.moeFusedStreamMisses", "numerics.moeGroupedGemm",
        "numerics.moeIndexed", "numerics.movieRollAttentionF16", "numerics.movieRollExactGemm", "numerics.movieRollF32Weights",
        "numerics.movieRollStreamBlocks", "numerics.musicgenGraphOff", "numerics.neighborhoodAttentionTiled", "numerics.noTf32",
        "numerics.paintProjectReference", "numerics.paintUpscaleViews", "numerics.qkFusion", "numerics.qkvDecodeFused",
        "numerics.quantAtProducer", "numerics.qwen4SsmOutQ8" /* off by default: the old route is its default */,
        "numerics.qwenImageFullPrecision", "numerics.radianceFp8", "numerics.s2vTextCfg", "numerics.sageAttn",
        "numerics.sageF16MinSkv", "numerics.sandwichFusion", "numerics.sdpaCudnn", "numerics.sdpaF16", "numerics.sdpaNoF16",
        "numerics.sdpaTile", "numerics.sdpaTiledGemmForm", "numerics.seedvr2Packing", "numerics.seedvr2VaeF32",
        "numerics.specDecode", "numerics.ssmDeltaV2", "numerics.ssmDeltaWarprow", "numerics.ssmDevicePrefill", "numerics.ssmDeviceStep",
        "numerics.ssmGraph", "numerics.tensorcoreGemm", "numerics.tileFromDevice", "numerics.vaeF32", "numerics.vkCoopmat2",
        "numerics.vkDisableCoopmat", "numerics.vkF16Gemm", "numerics.vkFlashCm2Prefill", "numerics.vkFlashDecodeSplit", "numerics.vkFp8",
        "numerics.vkInt8", "numerics.vkLlmGraph", "numerics.vkPushDescriptors", "numerics.vkSubmitPerOp", "numerics.vkTiledAttention",
        "numerics.w8a8", "numerics.wanF16", "numerics.wanSolverOrder", "numerics.xpartFastDecode",
        // Qwen4 routes that are off by default (opt-in): at their default the old routes run, so the profile need not (and may not) pin them.
        "numerics.qwen4DensePaged", "numerics.qwen4SplitPasses",
        // The exact audio-convolution route is also off by default.
        "numerics.audioConvExact",
    };

    [Fact]
    public void EveryNumericsSetting_IsPinnedOrNamedOlder()
    {
        KnobProfile profile = KnobProfiles.OldRoutes;
        List<string> unclassified = [], both = [];
        foreach (object knob in KnobRegistry.All)
        {
            (string id, _, object? fallback, _, KnobDomain domain, _) = KnobRegistry.Describe(knob);
            if (domain != KnobDomain.Numerics) continue;
            bool pinned = profile.Values.TryGetValue(id, out object? value);
            if (pinned) Assert.False(Equals(value, fallback), $"{id} is pinned to its default {value}; a pin turns a new route off.");
            if (pinned && OlderKnobs.Contains(id)) both.Add(id);
            if (!pinned && !OlderKnobs.Contains(id)) unclassified.Add(id);
        }
        Assert.True(unclassified.Count == 0, "Numerics settings neither pinned by the old-routes profile nor named older: "
            + string.Join(", ", unclassified) + ". A new route's switch goes in KnobProfiles.OldRoutes; an older setting in this list.");
        Assert.Empty(both);
    }

    [Fact]
    public void EveryNamedOlderSetting_Exists()
    {
        string[] gone = [.. OlderKnobs.Where(static id => KnobRegistry.Find(id) is null)];
        Assert.True(gone.Length == 0, $"No longer settings; drop them here: {string.Join(", ", gone)}.");
    }

    [Fact]
    public void TheProfile_TakesTheHostSelectionAndTurnsPrefixReuseOff_AndIsNamed()
    {
        KnobProfile profile = KnobProfiles.OldRoutes;
        Assert.Equal(true, profile.Values[EngineKnobs.SdpaNoTf32.Id]);
        Assert.Equal(false, profile.Values[EngineKnobs.TextPrefixReuse.Id]);
        Assert.Same(profile, KnobProfiles.ByName("old-routes"));
        Assert.Contains("old-routes", KnobProfiles.Names);
        using (profile.Push())
        {
            Assert.True(EngineKnobs.SdpaNoTf32.Value);
            Assert.False(EngineKnobs.SsmScanStaged.Value);
            Assert.False(EngineKnobs.HcGatedRows.Value);
            Assert.False(EngineKnobs.Qwen4DeviceNgramRows.Value);
        }
    }
}
