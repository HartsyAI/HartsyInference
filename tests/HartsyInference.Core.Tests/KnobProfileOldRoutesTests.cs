using HartsyInference.Core.Configuration;
using Xunit;

namespace HartsyInference.Core.Tests;

/// <summary>The <c>old-routes</c> profile (<see cref="KnobProfiles.OldRoutes"/>) turns off every default-on numerics route the Qwen4 series
/// added. Every default-on numerics switch must be pinned off by it or named below as older than those routes, so a route added later with
/// its own switch fails here until someone decides which it is.</summary>
public sealed class KnobProfileOldRoutesTests
{
    /// <summary>Default-on numerics switches older than the routes the profile pins: the old routes ran with them on (or they belong to other
    /// models), so the profile leaves them alone.</summary>
    private static readonly HashSet<string> OlderSwitches = new(StringComparer.Ordinal)
    {
        "numerics.animaExactGelu", "numerics.attnCombineQ8", "numerics.audioConvCudnn", "numerics.audioConvLengthBuckets",
        "numerics.auraflowPacked", "numerics.bf16Gemv", "numerics.convChannelsLast", "numerics.convCudnn", "numerics.convCudnnF32",
        "numerics.csmCfgBatch", "numerics.csmCfgGraph", "numerics.csmGraph", "numerics.cudnnDeterministic", "numerics.decodeResidualFold",
        "numerics.ditF16", "numerics.ditGraphDefaultOn", "numerics.dp4aOn", "numerics.epilogueFusion", "numerics.fa2Prefill",
        "numerics.flashDecodeGqa", "numerics.flashF16", "numerics.fp8StaticInputScale", "numerics.groupedLinear", "numerics.int8AttnV2VTile",
        "numerics.int8FusedMma", "numerics.int8MmaSwizzle", "numerics.lensBf16", "numerics.lmNormFast", "numerics.lmNormWide",
        "numerics.longcatAttentionF16", "numerics.longcatDitBf16", "numerics.longcatInt8WeightOnly", "numerics.ltx2Gatefuse",
        "numerics.ltx2Tokenmajor", "numerics.mm3CfgBatch", "numerics.mm3DepthQuant", "numerics.mm3FlowCfgBatch", "numerics.modulateEmitFp8",
        "numerics.moeFused", "numerics.moeFusedStreamMisses", "numerics.moeGroupedGemm", "numerics.moeIndexed",
        "numerics.movieRollAttentionF16", "numerics.movieRollExactGemm", "numerics.neighborhoodAttentionTiled",
        "numerics.paintProjectReference", "numerics.paintUpscaleViews", "numerics.qkFusion", "numerics.qkvDecodeFused",
        "numerics.quantAtProducer", "numerics.radianceFp8", "numerics.sageAttn", "numerics.sandwichFusion", "numerics.sdpaCudnn",
        "numerics.ssmDeltaV2", "numerics.ssmDeltaWarprow", "numerics.ssmDevicePrefill", "numerics.ssmDeviceStep", "numerics.ssmGraph",
        "numerics.vkCoopmat2", "numerics.vkF16Gemm", "numerics.vkFlashCm2Prefill", "numerics.vkFlashDecodeSplit", "numerics.vkLlmGraph",
        "numerics.wanF16",
    };

    [Fact]
    public void EveryDefaultOnNumericsSwitch_IsPinnedOffOrNamedOlder()
    {
        KnobProfile profile = KnobProfiles.OldRoutes;
        List<string> unclassified = [], both = [];
        foreach (object knob in KnobRegistry.All)
        {
            (string id, string type, object? fallback, _, KnobDomain domain, _) = KnobRegistry.Describe(knob);
            if (domain != KnobDomain.Numerics || type != nameof(Boolean) || fallback is not true) continue;
            bool pinned = profile.Values.TryGetValue(id, out object? value);
            if (pinned) Assert.True(value is false, $"{id} is pinned to {value}; a new route's switch is pinned off.");
            if (pinned && OlderSwitches.Contains(id)) both.Add(id);
            if (!pinned && !OlderSwitches.Contains(id)) unclassified.Add(id);
        }
        Assert.True(unclassified.Count == 0, "Default-on numerics switches neither pinned off by the old-routes profile nor named older: "
            + string.Join(", ", unclassified) + ". A new route's switch goes in KnobProfiles.OldRoutes; an older one in this list.");
        Assert.Empty(both);
    }

    [Fact]
    public void EveryNamedOlderSwitch_Exists()
    {
        foreach (string id in OlderSwitches) Assert.True(KnobRegistry.Find(id) is not null, $"{id} is no longer a setting; drop it here.");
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
