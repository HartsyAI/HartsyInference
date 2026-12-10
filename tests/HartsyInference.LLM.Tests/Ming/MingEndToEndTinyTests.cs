using System.Text.Json;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Models.Ming;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Transformer;
using Xunit;
using static HartsyInference.LLM.Tests.Ming.MingTestData;

namespace HartsyInference.LLM.Tests.Ming;

/// <summary>The whole Ming-Image conditioning on the tiny fixture: <see cref="MingConditioningEncoder.Encode"/> runs the BailingMoeV2 decoder with
/// the query block, the bidirectional connector and the directvlm stream from the fixture's <c>input_ids</c>, and is compared with the fixture
/// references <c>connector_out</c> and <c>directvlm_out</c>. Those references are re-implementations with the upstream weights (see
/// <c>meta.json</c>), so this is a self-consistency check on the fixture, not an upstream-executed parity. It runs on the CPU.</summary>
public sealed class MingEndToEndTinyTests
{
    /// <summary>The tiny config's token ids (<c>config.json</c>: <c>image_start_token</c> 101, <c>image_patch_token</c> 100, <c>image_end_token</c> 102).</summary>
    private static readonly MingTokens TinyTokens = new(101, 100, 102);

    /// <summary>Bound for prompt 0's connector and for the directvlm stream. Declared before the run: the reference is a self-consistency
    /// check and both streams are checked against it at this bound.</summary>
    private const float Bound = 1e-3f;

    /// <summary>Prompt 1's connector bound on the unforced production path: 1e-2, a regression guard around the known row-134 routing tie (measured
    /// 8.791e-3; the tie reaches every connector output of prompt 1 through the bidirectional attention). The bound was declared after that
    /// measurement, which is stated here rather than hidden. It is not the attribution bound: <see cref="PromptOneConnectorBound"/> is.</summary>
    private const float KnownRow134Bound = 1e-2f;

    /// <summary>Prompt 1's connector bound once the row-134 tie is forced to the upstream picks (<see cref="PromptOneRow134ForcedPicksMatchUpstream"/>):
    /// 2e-4, prompt 0's level (1.459e-4). Declared before the forced run; the forced run measures 1.879e-4.</summary>
    private const float PromptOneConnectorBound = 2e-4f;

    /// <summary>The directvlm bound, tightened to the stage test's order: the end-to-end directvlm error is the decoder's, about 8e-5 measured.</summary>
    private const float DirectVlmBound = 1e-4f;

    [Fact]
    public void EncodeMatchesFixtureReference()
    {
        long[] inputIds = I64("input_ids");   // [2, 270]
        float[] connectorWant = Npy("connector_out");   // [2, 256, 48]
        float[] directWant = Npy("directvlm_out");      // [2, 12, 64]

        using Holder holder = LoadTiny();
        using MingConditioningEncoder encoder = new(holder.Weights);
        int[] prompt0 = Row(inputIds, 0, 270);
        int[] prompt1 = Row(inputIds, 1, 265);   // 7 real rows + 258 block rows; the trailing padding is not part of the sequence
        Assert.Equal(12, MingPrompt.RealLength(prompt0, TinyTokens));
        Assert.Equal(7, MingPrompt.RealLength(prompt1, TinyTokens));

        using CpuBackend backend = new();
        MingConditioningStreams streams = encoder.Encode(backend, [prompt0, prompt1]);
        Assert.Equal(new[] { 12, 7 }, streams.DirectVlmLengths);
        Assert.Equal(new[] { 2, 256, 48 }, Shape(streams.Connector));
        Assert.Equal(new[] { 2, 12, 64 }, Shape(streams.DirectVlm));

        // Connector: prompt 0 at Bound. Prompt 1 at KnownRow134Bound on the unforced path: its 8.8e-3 is PR 1's row-134 routing tie, which
        // PromptOneRow134ForcedPicksMatchUpstream attributes (forcing the upstream picks brings prompt 1 to PromptOneConnectorBound).
        float[] connector = streams.Connector.AsReadOnlySpan<float>().ToArray();
        const int rows = 256, width = 48;
        float connector0 = MaxDifference(connector.AsSpan(0, rows * width), connectorWant.AsSpan(0, rows * width));
        float connector1 = MaxDifference(connector.AsSpan(rows * width, rows * width), connectorWant.AsSpan(rows * width, rows * width));
        Console.WriteLine($"[e2e-tiny] connector max diff: prompt 0 {connector0:E3}; prompt 1 {connector1:E3} (bound {KnownRow134Bound:E1})");
        Assert.True(connector0 <= Bound, $"connector stream of prompt 0 differs from the fixture reference by {connector0}");
        Assert.True(connector1 <= KnownRow134Bound, $"connector stream of prompt 1 differs from the fixture reference by {connector1}");

        // Directvlm: prompt 1's real rows are before the query block, so the known difference does not reach them.
        float[] direct = streams.DirectVlm.AsReadOnlySpan<float>().ToArray();
        float directDiff = MaxDifference(direct, directWant);
        Console.WriteLine($"[e2e-tiny] directvlm max diff over [2, 12, 64]: {directDiff:E3}");
        Assert.True(directDiff <= DirectVlmBound, $"directvlm stream differs from the fixture reference by {directDiff}");
    }

    /// <summary>Attribution of prompt 1's connector gap to PR 1's row-134 routing tie. Checks first that the tie is the only routing difference of
    /// prompt 1 (one (layer, row) pick differs from upstream's router_topk, at layer 19 row 134). Then forces the upstream picks of row 134 at every MoE
    /// layer through the test hook <c>MoeFeedForward.ForcedPicks</c> (no production change) and checks that prompt 1's connector meets
    /// <see cref="PromptOneConnectorBound"/>.</summary>
    [Fact]
    public void PromptOneRow134ForcedPicksMatchUpstream()
    {
        long[] inputIds = I64("input_ids");
        float[] connectorWant = Npy("connector_out");   // [2, 256, 48]
        int[] prompt1 = Row(inputIds, 1, 265);          // 7 real rows + 258 block rows
        const int rows = 256, width = 48, sequence = 265, topK = 2, paddedLength = 270, tieRow = 134, tieLayer = 19;

        using Holder holder = LoadTiny();
        using MingConditioningEncoder encoder = new(holder.Weights);
        GenericTransformer text = holder.Weights.Text;
        using CpuBackend backend = new();

        Dictionary<int, int[]> engine = [];
        Dictionary<int, long[]> upstream = [];
        List<int> moeLayers = [];
        for (int l = 0; l < text.LayerCount; l++)
        {
            if (text.MoeBlockOf(l) is not { } moe) continue;
            int layer = l;
            moe.RouteTap = (_, picks) => engine[layer] = picks;
            moeLayers.Add(l);
            upstream[l] = I64($"router_topk_{l:D2}");   // [2, 270, 2]: this layer's upstream expert picks
        }

        float Connector1()
        {
            MingConditioningStreams streams = encoder.Encode(backend, [prompt1]);
            float[] connector = streams.Connector.AsReadOnlySpan<float>().ToArray();
            return MaxDifference(connector.AsSpan(), connectorWant.AsSpan(rows * width, rows * width));
        }

        // The engine's own picks for prompt 1, captured by the tap, against upstream's, at every MoE layer and row.
        float unforced = Connector1();
        List<string> differing = [];
        foreach (int l in moeLayers)
            for (int t = 0; t < sequence; t++)
            {
                int a0 = engine[l][t * topK], a1 = engine[l][t * topK + 1];
                long b0 = upstream[l][(paddedLength + t) * topK], b1 = upstream[l][(paddedLength + t) * topK + 1];
                bool same = (a0 == b0 && a1 == b1) || (a0 == b1 && a1 == b0);
                if (!same) differing.Add($"layer {l} row {t}");
            }
        Assert.Equal([$"layer {tieLayer} row {tieRow}"], differing);
        Console.WriteLine($"[e2e-tiny] prompt 1 unforced connector max diff {unforced:E3}; the only pick difference is layer {tieLayer} row {tieRow}");

        // Forced: upstream picks of row tieRow at every MoE layer; every other row keeps the engine's picks.
        foreach (int l in moeLayers)
        {
            int[] forced = (int[])engine[l].Clone();
            for (int k = 0; k < topK; k++) forced[tieRow * topK + k] = (int)upstream[l][(paddedLength + tieRow) * topK + k];
            text.MoeBlockOf(l)!.ForcedPicks = forced;
        }
        float forced1;
        try
        {
            forced1 = Connector1();
        }
        finally
        {
            foreach (int l in moeLayers) text.MoeBlockOf(l)!.ForcedPicks = null;
        }
        Console.WriteLine($"[e2e-tiny] prompt 1 connector max diff with row {tieRow} forced to upstream picks: {forced1:E3} (bound {PromptOneConnectorBound:E1})");
        Assert.True(forced1 <= PromptOneConnectorBound, $"with the row-{tieRow} picks forced, prompt 1's connector still differs by {forced1}");
    }

    private static int[] Shape(Tensor t)
    {
        int[] shape = new int[t.Shape.Rank];
        for (int i = 0; i < shape.Length; i++) shape[i] = (int)t.Shape[i];
        return shape;
    }

    /// <summary>The fixture's batch row <paramref name="b"/>, its first <paramref name="length"/> ids.</summary>
    private static int[] Row(long[] ids, int b, int length)
    {
        int[] row = new int[length];
        for (int i = 0; i < length; i++) row[i] = (int)ids[b * 270 + i];
        return row;
    }

    /// <summary>The loaded tiny weights and every tensor the decoders read, released together after the encoder.</summary>
    private sealed class Holder : IDisposable
    {
        public required MingConditioningWeights Weights { get; init; }
        public required List<IDisposable> Owned { get; init; }

        public void Dispose()
        {
            foreach (IDisposable d in Owned) d.Dispose();
        }
    }

    private static Holder LoadTiny()
    {
        List<IDisposable> owned = [];
        TransformerConfig textCfg = BailingMoeV2ConfigFactory.FromHuggingFace(JsonDocument.Parse(File.ReadAllText(Dir("config.json"))).RootElement);
        using (SafeTensorFile model = SafeTensorFile.Open(Dir("model.safetensors")))
        {
            float[] query = model.ReadF32("query_tokens", out int[] queryShape);
            Assert.Equal(new[] { MingPrompt.QueryRows, textCfg.HiddenSize }, queryShape);
            Dictionary<string, Tensor> comfy = MingTinyCheckpoint.ComfyTensors(model, MingTinyCheckpoint.Storage.F32);
            foreach (Tensor t in comfy.Values) owned.Add(t);
            List<Tensor> allocated = [];
            Dictionary<string, Tensor> mapped = BailingMoeV2CheckpointMapper.Map(comfy, textCfg, allocated);
            foreach (Tensor t in allocated) owned.Add(t);
            // The two decoders are built here and handed to the encoder, which disposes them; the holder releases only the tensors.
            GenericTransformer text = new(textCfg);
            text.LoadWeightsNoLmHead(mapped, "model");

            TransformerConfig connectorCfg = TinyConnector();
            Dictionary<string, Tensor> connectorWeights = Load("connector.safetensors");
            foreach (Tensor t in connectorWeights.Values) owned.Add(t);
            GenericTransformer connector = new(connectorCfg);
            connector.LoadWeightsHeadless(connectorWeights, "connector.model");

            Dictionary<string, Tensor> proj = Load("connector_proj.safetensors");
            Dictionary<string, Tensor> direct = Load("directvlm.safetensors");
            foreach (Tensor t in proj.Values) owned.Add(t);
            foreach (Tensor t in direct.Values) owned.Add(t);

            MingConditioningWeights weights = new(text, textCfg, connector, connectorCfg, query, TinyTokens,
                proj["proj_in.weight"], proj["proj_in.bias"], proj["proj_out.weight"], proj["proj_out.bias"],
                direct["proj_directvlm.0.weight"], direct["proj_directvlm.1.weight"], direct["proj_directvlm.1.bias"]);
            return new Holder { Weights = weights, Owned = owned };
        }
    }
}
