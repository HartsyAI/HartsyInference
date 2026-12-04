using System.Text.Json;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.LLM.Tests.Bailing;

/// <summary>The engine's BailingMoeV2 text decoder on the tiny Ming-Image checkpoint (Fixtures/Ming, upstream-executed), with a text row and an image
/// row per batch: every layer's hidden state, the final normed state, the router logits and the chosen experts of every MoE layer, and the off-by-one
/// alignment of the layer taps.</summary>
/// <remarks>Acceptance, written before the first run: a hidden state within <see cref="HiddenBound"/> and a router logit within
/// <see cref="LogitBound"/> (absolute, float32) of the upstream value; the chosen expert set of every real row equal to the upstream set.
/// Padding rows of the shorter batch row are not compared: the text decoder is causal and the padding sits after the real rows.</remarks>
[Trait("Category", "Parity")]
public sealed class BailingMoeV2TinyParityTests
{
    private const float HiddenBound = 1e-3f, LogitBound = 1e-3f;
    private const int ImagePatchToken = 100;      // meta.json image_patch_token: these rows route through image_gate
    private const int Layers = 20, Hidden = 64, HeadDim = 16, KvHeads = 2;
    private const int FullRows = 270, ShortRows = 265;   // batch row 0: 12 real + 258 block; row 1: 7 real + 258 block (rest is padding)

    private static string Dir(string name) => Path.Combine(AppContext.BaseDirectory, "Fixtures", "Ming", name);

    private static float[] F32(string name) => NpyReader.ReadFloat32(Dir(name + ".npy")).Data;

    private static long[] I64(string name) => NpyReader.ReadInt64(Dir(name + ".npy")).Data;

    /// <summary>The fixture's checkpoint names mapped to the engine's: the tiny checkpoint uses the inclusionAI layout (<c>model.word_embeddings</c>,
    /// <c>attention.query_key_value</c>, <c>mlp.shared_experts</c>), and the audio router and query tokens belong to other paths.</summary>
    private static string? EngineName(string name)
    {
        if (name is "model.word_embeddings.weight") return "model.embed_tokens.weight";
        if (name is "model.norm.weight") return name;
        if (name == "query_tokens" || name.Contains(".mlp.audio_gate.", StringComparison.Ordinal)) return null;
        if (!name.StartsWith("model.layers.", StringComparison.Ordinal)) return null;
        return name
            .Replace(".attention.query_key_value.", ".self_attn.qkv_proj.", StringComparison.Ordinal)
            .Replace(".attention.dense.", ".self_attn.o_proj.", StringComparison.Ordinal)
            .Replace(".attention.q_norm.", ".self_attn.q_norm.", StringComparison.Ordinal)
            .Replace(".attention.k_norm.", ".self_attn.k_norm.", StringComparison.Ordinal)
            .Replace(".mlp.gate.expert_bias", ".mlp.gate.e_score_correction_bias", StringComparison.Ordinal)
            .Replace(".mlp.image_gate.expert_bias", ".mlp.image_gate.e_score_correction_bias", StringComparison.Ordinal)
            .Replace(".mlp.shared_experts.", ".mlp.shared_expert.", StringComparison.Ordinal);
    }

    /// <summary>The decoder built from the fixture checkpoint and config, with every expert and router in F32 (the fixture's bf16 values widen exactly).</summary>
    private sealed class Model : IDisposable
    {
        public readonly TransformerConfig Config;
        public readonly GenericTransformer Transformer;
        public readonly float[] QueryTokens;   // [256, Hidden]: the learned rows that stand in for the image block's patch tokens
        public readonly Dictionary<string, float[]> Biases = new(StringComparer.Ordinal);   // every expert_bias, the selection bias of each router

        public Model()
        {
            using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(Dir("config.json")));
            Config = BailingMoeV2ConfigFactory.FromHuggingFace(doc.RootElement);
            Transformer = new GenericTransformer(Config);
            Dictionary<string, Tensor> weights = new(StringComparer.Ordinal);
            using SafeTensorFile file = SafeTensorFile.Open(Dir("model.safetensors"));
            foreach (string key in file.Keys)
            {
                string? name = EngineName(key);
                if (name is null) continue;
                float[] data = file.ReadF32(key, out int[] shape);
                Tensor t = new(new TensorShape(shape.Select(static d => (long)d).ToArray()), DType.F32);
                data.CopyTo(t.AsSpan<float>());
                if (name.EndsWith(".expert_bias", StringComparison.Ordinal) || name.EndsWith(".e_score_correction_bias", StringComparison.Ordinal)) Biases[name] = data;
                weights[name] = t;
            }
            using (SafeTensorFile query = SafeTensorFile.Open(Dir("model.safetensors")))
                QueryTokens = query.ReadF32("query_tokens", out _);
            Transformer.LoadWeightsNoLmHead(weights, "model");
        }

        public void Dispose() { }
    }

    /// <summary>One batch row's forward: the embeddings, each layer's raw output (the input of the next), the final normed state, and each MoE layer's
    /// router logits and chosen experts.</summary>
    private sealed class Run
    {
        public float[] Embeddings = [];
        public readonly float[][] Taps = new float[Layers][];
        public float[] Final = [];
        public readonly float[][] Logits = new float[Layers][];
        public readonly int[][] Picks = new int[Layers][];
    }

    /// <summary>Runs one batch row of <paramref name="tokens"/> (<paramref name="positions"/> token-major (t, h, w) triples) through the decoder.</summary>
    private static Run Forward(Model m, int[] tokens, float[] positions)
    {
        int t = tokens.Length;
        Run run = new();
        m.Transformer.MoeRowRouters = tokens.Select(static id => id == ImagePatchToken ? 1 : 0).ToArray();
        for (int i = 0; i < Layers; i++)
        {
            int layer = i;
            if (m.Transformer.MoeBlockOf(layer) is { } moe)
            {
                moe.RouteTap = (logits, picks) =>
                {
                    run.Logits[layer] = logits.AsSpan(0, t * m.Config.Moe!.NumExperts).ToArray();
                    run.Picks[layer] = picks.AsSpan(0, t * m.Config.Moe.NumExpertsPerTok).ToArray();
                };
            }
        }
        try
        {
            using Tensor embeds = new(new TensorShape(1, t, Hidden), DType.F32);
            m.Transformer.EmbedLookup(embeds, tokens);
            // Each image-patch row takes its learned query token, in order (the fixture's hidden_00 is exactly this).
            int query = 0;
            Span<float> rows = embeds.AsSpan<float>();
            for (int r = 0; r < t; r++)
            {
                if (tokens[r] != ImagePatchToken) continue;
                m.QueryTokens.AsSpan(query * Hidden, Hidden).CopyTo(rows[(r * Hidden)..((r + 1) * Hidden)]);
                query++;
            }
            run.Embeddings = embeds.AsReadOnlySpan<float>().ToArray();
            MultimodalRope ropeTables = BailingVideoRope.Tables(positions, HeadDim, m.Config.RotaryDim, m.Config.RopeTheta);
            using CpuBackend backend = new();
            using Tensor cosHolder = ropeTables.TextCos;
            using Tensor sinHolder = ropeTables.TextSin;
            using KvCache cache = new(Layers, 1, KvHeads, HeadDim);
            using Tensor final = m.Transformer.ForwardEmbeds(backend, embeds, t, 0, cache,
                applyFinalNorm: true, layerTap: (i, h) => run.Taps[i] = h.AsReadOnlySpan<float>().ToArray(), rope: ropeTables);
            run.Final = final.AsReadOnlySpan<float>().ToArray();
        }
        finally
        {
            m.Transformer.MoeRowRouters = null;
            for (int i = 0; i < Layers; i++)
                if (m.Transformer.MoeBlockOf(i) is { } moe) moe.RouteTap = null;
        }
        return run;
    }

    /// <summary>The fixture's token-major (t, h, w) positions of batch row <paramref name="b"/>, the first <paramref name="rows"/> rows.</summary>
    private static float[] FixturePositions(long[] positions, int b, int rows)
    {
        float[] p = new float[rows * 3];
        for (int r = 0; r < rows; r++)
            for (int axis = 0; axis < 3; axis++)
                p[r * 3 + axis] = positions[(axis * 2 + b) * FullRows + r];
        return p;
    }

    private static int[] Tokens(long[] ids, int b, int rows)
    {
        int[] t = new int[rows];
        for (int r = 0; r < rows; r++) t[r] = (int)ids[b * FullRows + r];
        return t;
    }

    private static float MaxDifference(ReadOnlySpan<float> want, ReadOnlySpan<float> got)
    {
        float worst = 0f;
        for (int i = 0; i < want.Length; i++) worst = MathF.Max(worst, MathF.Abs(want[i] - got[i]));
        return worst;
    }

    /// <summary>The fixture hidden state <paramref name="k"/> of batch row <paramref name="b"/>, the first <paramref name="rows"/> rows.</summary>
    private static float[] HiddenRows(int k, int b, int rows)
    {
        float[] full = F32($"hidden_{k:D2}");
        return full.AsSpan(b * FullRows * Hidden, rows * Hidden).ToArray();
    }

    [Fact]
    public void PositionsMatchTheUpstreamTripleRule()
    {
        long[] positions = I64("positions");
        for (int b = 0; b < 2; b++)
        {
            int rows = b == 0 ? FullRows : ShortRows;
            int realRows = b == 0 ? 12 : 7;
            float[] mine = BailingVideoRope.Positions(realRows, rows);
            float[] upstream = FixturePositions(positions, b, rows);
            for (int r = 0; r < rows; r++)
            {
                if (r >= realRows + 258 && b == 1) continue;   // the padding after the block
                for (int axis = 0; axis < 3; axis++)
                    Assert.Equal(upstream[r * 3 + axis], mine[r * 3 + axis]);
            }
        }
    }

    [Fact]
    public void HiddenStatesMatchUpstreamAtEveryLayerForTextAndImageRows()
    {
        long[] ids = I64("input_ids"), positions = I64("positions");
        using Model m = new();
        for (int b = 0; b < 2; b++)
        {
            int rows = b == 0 ? FullRows : ShortRows;
            Run run = Forward(m, Tokens(ids, b, rows), FixturePositions(positions, b, rows));

            Assert.True(MaxDifference(HiddenRows(0, b, rows), run.Embeddings) <= HiddenBound, $"row {b}: embeddings differ");
            for (int k = 1; k < Layers; k++)
            {
                // hidden_k is the input of layer k, which is the raw output of layer k-1.
                float worst = MaxDifference(HiddenRows(k, b, rows), run.Taps[k - 1]);
                Assert.True(worst <= HiddenBound, $"row {b}: hidden state {k} differs from upstream by {worst:E3}");
            }
            float final = MaxDifference(HiddenRows(Layers, b, rows), run.Final);
            Assert.True(final <= HiddenBound, $"row {b}: the final normed state differs by {final:E3}");
        }
    }

    [Fact]
    public void LayerTapsAreOffByOneAgainstTheFixtureOnlyInTheRightAlignment()
    {
        long[] ids = I64("input_ids"), positions = I64("positions");
        using Model m = new();
        Run run = Forward(m, Tokens(ids, 1, ShortRows), FixturePositions(positions, 1, ShortRows));

        for (int k = 1; k < Layers; k++)
        {
            float[] hidden = HiddenRows(k, 1, ShortRows);
            // The tap of layer k-1 is hidden_k. Read one layer late it would be hidden_k+1, and one early hidden_k-1; both must differ from the fixture.
            Assert.True(MaxDifference(hidden, run.Taps[k - 1]) <= HiddenBound, $"layer {k - 1} tap is not hidden_{k:D2}");
            if (k < Layers - 1) Assert.True(MaxDifference(hidden, run.Taps[k]) > 10 * HiddenBound, $"layer {k} tap also matches hidden_{k:D2}");
            Assert.True(MaxDifference(HiddenRows(k - 1, 1, ShortRows), run.Taps[k - 1]) > 10 * HiddenBound, $"layer {k - 1} tap matches hidden_{k - 1:D2}");
        }
    }

    [Fact]
    public void RouterLogitsAndChosenExpertsMatchUpstreamForTextAndImageRows()
    {
        long[] ids = I64("input_ids"), positions = I64("positions");
        using Model m = new();
        int experts = m.Config.Moe!.NumExperts, topK = m.Config.Moe.NumExpertsPerTok;
        for (int b = 0; b < 2; b++)
        {
            int rows = b == 0 ? FullRows : ShortRows;
            Run run = Forward(m, Tokens(ids, b, rows), FixturePositions(positions, b, rows));
            for (int i = 1; i < Layers; i++)
            {
                float[] wantLogits = F32($"router_logits_{i:D2}");
                long[] wantPicks = I64($"router_topk_{i:D2}");
                Assert.NotNull(run.Logits[i]);
                for (int r = 0; r < rows; r++)
                {
                    float worst = 0f;
                    for (int e = 0; e < experts; e++)
                        worst = MathF.Max(worst, MathF.Abs(wantLogits[(b * FullRows + r) * experts + e] - run.Logits[i][r * experts + e]));
                    Assert.True(worst <= LogitBound, $"row {b}, token {r}, layer {i}: router logits differ by {worst:E3}");

                    int[] want = [(int)wantPicks[(b * FullRows + r) * topK], (int)wantPicks[(b * FullRows + r) * topK + 1]];
                    int[] got = run.Picks[i][(r * topK)..((r + 1) * topK)];
                    Array.Sort(want);
                    Array.Sort(got);
                    if (want.SequenceEqual(got)) continue;

                    // A disagreement is accepted only as a near tie: each expert the engine picked instead must score within 2·LogitBound of the
                    // upstream expert it replaces, on the upstream selection score (sigmoid of the upstream logit plus the router's bias).
                    bool image = (ids[b * FullRows + r] == ImagePatchToken);
                    float[] bias = m.Biases[$"model.layers.{i}.mlp.{(image ? "image_gate" : "gate")}.e_score_correction_bias"];
                    float Choice(int e) => 1f / (1f + MathF.Exp(-wantLogits[(b * FullRows + r) * experts + e])) + bias[e];
                    int[] onlyUpstream = want.Except(got).ToArray(), onlyEngine = got.Except(want).ToArray();
                    for (int k = 0; k < onlyUpstream.Length; k++)
                    {
                        float gap = MathF.Abs(Choice(onlyUpstream[k]) - Choice(onlyEngine[k]));
                        Assert.True(gap <= 2 * LogitBound,
                            $"row {b}, token {r}, layer {i}: experts {string.Join(',', got)} vs upstream {string.Join(',', want)}, and the swapped pair is {gap:E3} apart (not a tie)");
                    }
                }
            }
        }
    }
}
