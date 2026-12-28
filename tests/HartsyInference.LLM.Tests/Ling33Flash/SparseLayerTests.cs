using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Nodes;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Ling33Flash;
using HartsyInference.LLM.Transformer;
using HartsyInference.LLM.Transformer.Dsa;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.Tests;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Ling33Flash;

/// <summary>Ling's sparse key selection and grouped expert routing on released projections.</summary>
public sealed class SparseLayerTests(ITestOutputHelper log)
{
    [Fact]
    public void HeadGateSharesOneSigmoidAcrossTheValueChannels()
    {
        float[] values = [1, 2, 3, 4];
        AttentionOutputGate.ApplyPerHead(values, [0, MathF.Log(3)], 2);
        float[] expected = [0.5f, 1, 2.25f, 3];
        for (int i = 0; i < values.Length; i++) Assert.Equal(expected[i], values[i], 5);
        Assert.Throws<ArgumentException>(() => AttentionOutputGate.ApplyPerHead(values, [1], 2));
    }

    [Fact]
    public void LingCapsActivatedGateAndClampsTheOtherProjectionSymmetrically()
    {
        using CpuBackend backend = new();
        Tensor gate = HostMath.Tensor([2f, 8f, -2f], 1, 3);
        Tensor up = HostMath.Tensor([2f, -8f, 1f], 1, 3);
        using Tensor result = GatedFfn.SwiGlu(backend, ActivationKind.SwigluPostClamped, gate, up, 2, 0, 0, 0);
        Assert.Equal(4 / (1 + MathF.Exp(-2)), result.AsReadOnlySpan<float>()[0], 5);
        Assert.Equal(-4, result.AsReadOnlySpan<float>()[1]);
        Assert.Equal(-2 / (1 + MathF.Exp(2)), result.AsReadOnlySpan<float>()[2], 5);
    }

    private static string Env(string name) => Environment.GetEnvironmentVariable(name)!;

    private static byte[] Fixture(string name) =>
        File.ReadAllBytes(Path.Combine(Path.GetDirectoryName(Env("LING33_SPARSE_INPUT"))!, name));

    private static float[] Read(string name) => MemoryMarshal.Cast<byte, float>(Fixture(name)).ToArray();

    [Trait("Category", "Integration")]
    [RealWeightsFact("LING33_CONFIG", "LING33_SPARSE", "LING33_SPARSE_INPUT")]
    public void RealLayerSevenMatchesUpstreamAndRetainsTheUnfinishedBlockAcrossCalls()
    {
        using CpuBackend backend = new();
        using HfQuantCheckpoint checkpoint = HfQuantCheckpoint.OpenFiles([Env("LING33_SPARSE")]);
        JsonNode config = JsonNode.Parse(File.ReadAllBytes(Env("LING33_CONFIG")))!;
        float[] input = Read("sparse-input.f32");
        const int width = 4096, tokens = 13;
        Assert.Equal(width * tokens, input.Length);
        foreach (int budget in new[] { 512, 1 })
        {
            if (budget == 1) config["text_config"]!["index_topk"] = 4;
            using Ling33FlashMla layer = new(backend, checkpoint, JsonSerializer.SerializeToElement(config), 7, tokens);
            float[] expected = Read($"attention-{budget}.f32");
            foreach (int chunk in new[] { tokens, 5 })
            {
                using DsaAttentionState state = layer.CreateState();
                float[] output = new float[input.Length];
                Stopwatch timer = Stopwatch.StartNew();
                for (int start = 0; start < tokens; start += chunk)
                {
                    int count = Math.Min(chunk, tokens - start);
                    layer.Forward(input.AsSpan(start * width, count * width), count, state, output.AsSpan(start * width, count * width));
                }
                log.WriteLine($"Layer 7 budget {budget}, chunk {chunk}, {timer.Elapsed.TotalMilliseconds:F2} ms.");
                DenseLayerTests.Compare(log, expected, output, $"Layer 7, budget {budget} blocks, chunk {chunk}");
                if (chunk == tokens) Save($"attention-{budget}", output);
            }
        }
    }

    [Trait("Category", "Integration")]
    [RealWeightsFact("LING33_CONFIG", "LING33_SPARSE", "LING33_EXPERTS", "LING33_SPARSE_INPUT")]
    public void RealLayerFourMatchesAllRouterChoicesAndFirstRowExpertSum()
    {
        using CpuBackend backend = new();
        using HfQuantCheckpoint checkpoint = HfQuantCheckpoint.OpenFiles([Env("LING33_SPARSE"), Env("LING33_EXPERTS")]);
        using JsonDocument config = JsonDocument.Parse(File.ReadAllBytes(Env("LING33_CONFIG")));
        using Ling33FlashExperts experts = new(checkpoint, config.RootElement, 4);
        const int tokens = 13, topK = 8;
        int[] ids = new int[tokens * topK];
        float[] weights = new float[ids.Length];
        float[] input = Read("sparse-input.f32");
        using Tensor rows = HostMath.Tensor(input, 1, tokens, 4096);
        Stopwatch timer = Stopwatch.StartNew();
        experts.FeedForward.RouteRows(backend, rows, tokens, ids, weights);
        log.WriteLine($"Router {timer.Elapsed.TotalMilliseconds:F2} ms, first row {string.Join(", ", ids[..topK])}.");
        Assert.Equal(MemoryMarshal.Cast<byte, int>(Fixture("ids.i32")).ToArray(), ids);
        float[] expected = Read("routing.f32");
        Assert.Equal(weights.Length, expected.Length);
        float max = expected.Zip(weights, (a, b) => Math.Abs(a - b)).Max();
        log.WriteLine($"Largest absolute gate weight error {max:G6}.");
        Assert.InRange(max, 0, 1e-5f);

        using Tensor first = HostMath.Tensor(input.AsSpan(0, 4096), 1, 1, 4096);
        timer.Restart();
        using Tensor sum = experts.Forward(backend, first);
        log.WriteLine($"Layer 4 streamed FFN {timer.Elapsed.TotalMilliseconds:F2} ms.");
        float[] output = sum.AsReadOnlySpan<float>().ToArray();
        DenseLayerTests.Compare(log, Read("experts.f32"), output, "Selected and shared experts");
        Save("experts", output);
    }

    private void Save(string name, float[] output)
    {
        if (Environment.GetEnvironmentVariable("LING33_ARTIFACTS") is not { Length: > 0 } directory) return;
        string path = Path.Combine(directory, $"ling33-{name}-{Guid.NewGuid():N}.f32");
        using FileStream file = new(path, FileMode.CreateNew, FileAccess.Write);
        file.Write(MemoryMarshal.AsBytes(output.AsSpan()));
        log.WriteLine($"Saved {path}.");
    }
}
