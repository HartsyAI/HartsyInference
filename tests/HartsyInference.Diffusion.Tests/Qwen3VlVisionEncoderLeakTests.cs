using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.ModelAssets.Tokenizers;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The Qwen3-VL vision tower releases every tensor it makes. Before the fix <c>Forward</c> passed a fresh copy of the patches
/// to the patch embedding and never disposed it, so every vision encode left a tensor behind, and a fault inside the tower also left its
/// blocks' and mergers' intermediates.</summary>
/// <remarks>Non-parallel: the tensor probe is a process-wide seam.</remarks>
[Collection(GlobalKnobStore.Name)]
public sealed class Qwen3VlVisionEncoderLeakTests(ITestOutputHelper output)
{
    /// <summary>A MiniMax-H3 text encode with a start image, as a chain's first segment runs it, leaves no tensor.</summary>
    [Fact]
    public void AVisionEncodeThroughTheH3TextEncoderLeavesNoTensor()
    {
        using MiniMaxH3TinyRecipe.TextTower tower = MiniMaxH3TinyRecipe.BuildTextEncoder(withVision: true);
        using CpuBackend backend = new();
        using Qwen2Tokenizer tokenizer = new();
        const int size = 64;
        MiniMaxH3TextEncoding.Encoded presentation = MiniMaxH3TextEncoding.Build(tokenizer.EncodeRawByteLevel,
            "a lighthouse at dusk", [MiniMaxH3TextEncoding.Image(tower.Encoder.VisionTokenCount(size, size))]);
        using Tensor image = new(new TensorShape(3, size, size), DType.F32);
        Fill(image, 5, 0f, 1f);
        void Encode() => tower.Encoder.Encode(backend, presentation, [image]).HiddenStates.Dispose();
        Encode();

        using TensorFaultProbe probe = new();
        Encode();
        List<string> leaks = probe.Leaks();
        Assert.True(leaks.Count == 0, string.Join(Environment.NewLine, leaks));
    }

    /// <summary>A fault at every tensor event of the tower's forward in MiniMax-H3's layout (a per-tap merger for each deepstack tap),
    /// through the tensor fault hook, surfaces as that fault and releases every tensor the forward made: the patch copy, each block's and
    /// merger's intermediates, the hidden state and the taps.</summary>
    [Fact]
    public void AFaultAtEveryEventOfThePerTapMergerForwardLeavesNoTensor()
    {
        using MiniMaxH3TinyRecipe.TextTower tower = MiniMaxH3TinyRecipe.BuildTextEncoder(withVision: true);
        Qwen3VlVisionConfig config = tower.Encoder.VisionConfig!;
        Assert.False(config.UnifiedDeepstackMerger);
        using Qwen3VlVisionEncoder encoder = new(config);
        encoder.LoadWeights(tower.Weights.Where(static kv => kv.Key.StartsWith("visual.", StringComparison.Ordinal))
            .ToDictionary(static kv => kv.Key["visual.".Length..], static kv => kv.Value));
        // One 2x2 patch grid (the tower's four position embeddings), which merges into one token.
        using Tensor patches = new(new TensorShape(4, config.PatchEmbedInDim), DType.F32);
        Fill(patches, 11, -1f, 1f);
        SweepEveryEvent(encoder, patches, 2, 2);
    }

    /// <summary>The same sweep on MOSS-VL's layout: one unified merger over the last block and the raw deepstack taps, with the exact
    /// GELU (the <c>MossVlVisionTowerTests</c> configuration). The raw taps are handed from the blocks to the merger, so a fault in the
    /// merger must release them too.</summary>
    [Fact]
    public void AFaultAtEveryEventOfTheUnifiedMergerForwardLeavesNoTensor()
    {
        const int hidden = 8, inner = 16, outDim = 6, merge = 2, depth = 3, side = 4;
        Qwen3VlVisionConfig config = new()
        {
            Depth = depth, HiddenSize = hidden, NumHeads = 2, IntermediateSize = inner, InChannels = 3, PatchSize = 2,
            TemporalPatchSize = 1, SpatialMergeSize = merge, OutHiddenSize = outDim, NumPositionEmbeddings = side * side,
            DeepstackVisualIndexes = [0, 1], UnifiedDeepstackMerger = true, MergerExactGelu = true,
        };
        Dictionary<string, Tensor> weights = new(StringComparer.Ordinal);
        int seed = 7;
        void Add(string key, params long[] dims)
        {
            Tensor t = new(new TensorShape(dims), DType.F32);
            Fill(t, seed++, -0.1f, 0.1f);
            weights[key] = t;
        }
        Add("patch_embed.proj.weight", hidden, 3, 1, 2, 2);
        Add("patch_embed.proj.bias", hidden);
        Add("pos_embed.weight", side * side, hidden);
        for (int b = 0; b < depth; b++)
        {
            foreach (string norm in (string[])["norm1", "norm2"])
            {
                Add($"blocks.{b}.{norm}.weight", hidden);
                Add($"blocks.{b}.{norm}.bias", hidden);
            }
            Add($"blocks.{b}.attn.qkv.weight", 3 * hidden, hidden);
            Add($"blocks.{b}.attn.qkv.bias", 3 * hidden);
            Add($"blocks.{b}.attn.proj.weight", hidden, hidden);
            Add($"blocks.{b}.attn.proj.bias", hidden);
            Add($"blocks.{b}.mlp.linear_fc1.weight", inner, hidden);
            Add($"blocks.{b}.mlp.linear_fc1.bias", inner);
            Add($"blocks.{b}.mlp.linear_fc2.weight", hidden, inner);
            Add($"blocks.{b}.mlp.linear_fc2.bias", hidden);
        }
        int mergedIn = hidden * 3 * merge * merge;
        for (int s = 0; s < 3; s++)
        {
            Add($"merger.norms.{s}.weight", hidden);
            Add($"merger.norms.{s}.bias", hidden);
        }
        Add("merger.linear_fc1.weight", mergedIn, mergedIn);
        Add("merger.linear_fc1.bias", mergedIn);
        Add("merger.linear_fc2.weight", outDim, mergedIn);
        Add("merger.linear_fc2.bias", outDim);
        try
        {
            using Qwen3VlVisionEncoder encoder = new(config);
            encoder.LoadWeights(weights);
            using Tensor patches = new(new TensorShape(side * side, config.PatchEmbedInDim), DType.F32);
            Fill(patches, 11, -1f, 1f);
            SweepEveryEvent(encoder, patches, side, side);
        }
        finally
        {
            foreach (Tensor tensor in weights.Values)
            {
                tensor.Dispose();
            }
        }
    }

    /// <summary>Faults each event of one forward in turn, every one with no stride, and asserts each run raised the injected fault and
    /// left no tensor. An unfaulted forward must leave none either.</summary>
    private void SweepEveryEvent(Qwen3VlVisionEncoder encoder, Tensor patches, int gridH, int gridW)
    {
        using CpuBackend backend = new();
        void Forward()
        {
            Qwen3VlVisionEncoder.VisionOutput result = encoder.Forward(backend, patches, 1, gridH, gridW);
            result.MergedTokens.Dispose();
            foreach (Tensor feature in result.DeepstackFeatures) feature.Dispose();
        }
        Forward();
        int events;
        using (TensorFaultProbe counter = new())
        {
            Forward();
            Assert.True(counter.Leaks().Count == 0, string.Join(Environment.NewLine, counter.Leaks()));
            events = counter.Events;
        }

        List<string> failures = [];
        int faulted = 0;
        for (int n = 1; n <= events; n++)
        {
            using TensorFaultProbe probe = new() { FailAtEvent = n };
            Exception? error = Record.Exception(Forward);
            if (probe.FaultSite is null)
            {
                failures.Add($"event {n}: no fault was raised.");
                continue;
            }
            faulted++;
            if (error is not InjectedTensorFault)
            {
                failures.Add($"event {n}: {(error is null ? "no exception" : error.GetType().Name + ": " + error.Message)}");
            }
            failures.AddRange(probe.Leaks().Select(leak => $"event {n}: {leak}"));
        }

        output.WriteLine($"{events} events, {faulted} faulted.");
        Assert.Equal(events, faulted);
        Assert.True(failures.Count == 0, string.Join(Environment.NewLine, failures.Take(40)));
    }

    private static void Fill(Tensor tensor, int seed, float low, float high)
    {
        Random random = new(seed);
        Span<float> values = tensor.AsSpan<float>();
        for (int i = 0; i < values.Length; i++)
        {
            values[i] = low + (float)random.NextDouble() * (high - low);
        }
    }
}
