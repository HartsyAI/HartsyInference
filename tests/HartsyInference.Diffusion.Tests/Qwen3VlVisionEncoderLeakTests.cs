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
    /// <summary>At most this many fault points, spread evenly over the forward's events.</summary>
    private const int MaxFaultPoints = 300;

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

    /// <summary>A fault at any tensor event of the tower's forward (the tensor fault hook) surfaces as that fault and releases every
    /// tensor the forward made: the patch copy, each block's and merger's intermediates, the hidden state and the taps.</summary>
    [Fact]
    public void AFaultAnywhereInTheVisionForwardLeavesNoTensor()
    {
        using MiniMaxH3TinyRecipe.TextTower tower = MiniMaxH3TinyRecipe.BuildTextEncoder(withVision: true);
        Qwen3VlVisionConfig config = tower.Encoder.VisionConfig!;
        using Qwen3VlVisionEncoder encoder = new(config);
        encoder.LoadWeights(tower.Weights.Where(static kv => kv.Key.StartsWith("visual.", StringComparison.Ordinal))
            .ToDictionary(static kv => kv.Key["visual.".Length..], static kv => kv.Value));
        using CpuBackend backend = new();
        // One 2x2 patch grid (the tower's four position embeddings), which merges into one token.
        using Tensor patches = new(new TensorShape(4, config.PatchEmbedInDim), DType.F32);
        Fill(patches, 11, -1f, 1f);
        void Forward()
        {
            Qwen3VlVisionEncoder.VisionOutput result = encoder.Forward(backend, patches, 1, 2, 2);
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
        int points = 0;
        int stride = Math.Max(1, events / MaxFaultPoints);
        for (int n = 1; n <= events; n += stride)
        {
            using TensorFaultProbe probe = new() { FailAtEvent = n };
            Exception? error = Record.Exception(Forward);
            if (probe.FaultSite is null)
            {
                continue;
            }
            points++;
            if (error is not InjectedTensorFault)
            {
                failures.Add($"event {n}: {(error is null ? "no exception" : error.GetType().Name + ": " + error.Message)}");
            }
            failures.AddRange(probe.Leaks().Select(leak => $"event {n}: {leak}"));
        }

        output.WriteLine($"{events} events, {points} fault points.");
        Assert.True(points > 0, "no fault point was reached.");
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
