using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Device-to-host syncs across one warm H3 text encode on CUDA, for the main-versus-branch comparison of the
/// device-op change. Uses only the encoder's public API, so the same file runs unchanged on a commit before it. The
/// count is reported, not asserted: the arms are compared by reading the <c>[h3-te-d2h]</c> line.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class MiniMaxH3TextEncoderGpuSyncTests(ITestOutputHelper output)
{
    [CudaDeviceFact]
    public void WarmEncode_ReportsD2hSyncs_AndMatchesTheCpu()
    {
        using IBackend cuda = GpuDevices.OpenCuda();
        using IBackend cpu = new CpuBackend();
        Dictionary<string, Tensor> weights = MiniMaxH3TinyTextEncoder.Weights();
        try
        {
            using MiniMaxH3TextEncoder encoder = MiniMaxH3TinyTextEncoder.Create(weights);
            MiniMaxH3TextEncoding.Encoded presentation = MiniMaxH3TinyTextEncoder.Presentation();
            using Tensor reference = encoder.Encode(cpu, presentation).HiddenStates;

            // Cold encode first, so first-use uploads and kernel loads are not counted against the warm one.
            using (Tensor cold = encoder.Encode(cuda, presentation).HiddenStates) _ = cold.AsReadOnlySpan<float>()[0];

            long before = cuda.GetD2hSyncCount();
            using Tensor warm = encoder.Encode(cuda, presentation).HiddenStates;
            long syncs = cuda.GetD2hSyncCount() - before;
            output.WriteLine($"[h3-te-d2h] layers={MiniMaxH3TinyTextEncoder.Layers} tokens={presentation.Length} warm encode D2H syncs={syncs}");

            ReadOnlySpan<float> got = warm.AsReadOnlySpan<float>();
            ReadOnlySpan<float> want = reference.AsReadOnlySpan<float>();
            Assert.Equal(want.Length, got.Length);
            float worst = 0f;
            for (int i = 0; i < got.Length; i++) worst = Math.Max(worst, Math.Abs(got[i] - want[i]));
            output.WriteLine($"[h3-te-d2h] max |cuda - cpu| = {worst:E3}");
            Assert.True(worst <= 1e-3f, $"CUDA encode differs from the CPU encode by {worst}.");
        }
        finally
        {
            foreach (Tensor t in weights.Values) t.Dispose();
        }
    }
}

/// <summary>A seeded tiny H3 text encoder (2 layers, hidden 32, 4 query and 2 KV heads of 16, MLP 48, sections
/// <c>[2, 3, 3]</c>) and a 9-token text presentation. Public API only.</summary>
internal static class MiniMaxH3TinyTextEncoder
{
    public const int ImageToken = 99;
    public const int Vocab = 32;
    public const int Hidden = 32;
    public const int HeadDim = 16;
    public const int QueryHeads = 4;
    public const int KvHeads = 2;
    public const int Mlp = 48;
    public const int Layers = 2;
    public const float RopeTheta = 10_000f;
    public static readonly int[] Section = [2, 3, 3];
    public static readonly int[] TokenIds = [3, 17, 5, 29, 0, 11, 8, 23, 14];

    public static MiniMaxH3TextEncoder Create(IReadOnlyDictionary<string, Tensor> weights)
    {
        MiniMaxH3TextEncoder encoder = new(ropeTheta: RopeTheta, mropeSection: Section, imageTokenId: ImageToken);
        encoder.LoadWeights(weights);
        return encoder;
    }

    public static MiniMaxH3TextEncoding.Encoded Presentation() => new()
    {
        TokenIds = TokenIds,
        ModalityTags = new int[TokenIds.Length],
        TagRuns = [new MiniMaxH3TextEncoding.TagRun(0, TokenIds.Length, 0)],
        VisionBlockTokenCounts = [],
        TextSegments = ["tiny"],
    };

    public static Dictionary<string, Tensor> Weights()
    {
        Random rng = new(1234);
        Dictionary<string, Tensor> weights = new()
        {
            ["model.embed_tokens.weight"] = Uniform(rng, 1f, Vocab, Hidden),
        };
        for (int i = 0; i < Layers; i++)
        {
            string p = $"model.layers.{i}";
            weights[$"{p}.input_layernorm.weight"] = Norm(rng, Hidden);
            weights[$"{p}.post_attention_layernorm.weight"] = Norm(rng, Hidden);
            weights[$"{p}.self_attn.q_norm.weight"] = Norm(rng, HeadDim);
            weights[$"{p}.self_attn.k_norm.weight"] = Norm(rng, HeadDim);
            weights[$"{p}.self_attn.q_proj.weight"] = Uniform(rng, 0.3f, QueryHeads * HeadDim, Hidden);
            weights[$"{p}.self_attn.k_proj.weight"] = Uniform(rng, 0.3f, KvHeads * HeadDim, Hidden);
            weights[$"{p}.self_attn.v_proj.weight"] = Uniform(rng, 0.3f, KvHeads * HeadDim, Hidden);
            weights[$"{p}.self_attn.o_proj.weight"] = Uniform(rng, 0.3f, Hidden, QueryHeads * HeadDim);
            weights[$"{p}.mlp.gate_proj.weight"] = Uniform(rng, 0.3f, Mlp, Hidden);
            weights[$"{p}.mlp.up_proj.weight"] = Uniform(rng, 0.3f, Mlp, Hidden);
            weights[$"{p}.mlp.down_proj.weight"] = Uniform(rng, 0.3f, Hidden, Mlp);
        }
        return weights;
    }

    private static Tensor Uniform(Random rng, float scale, long rows, long cols)
    {
        Tensor t = new(new TensorShape(rows, cols), DType.F32);
        Span<float> s = t.AsSpan<float>();
        for (int i = 0; i < s.Length; i++) s[i] = (float)(rng.NextDouble() * 2 - 1) * scale;
        return t;
    }

    private static Tensor Norm(Random rng, int length)
    {
        Tensor t = new(new TensorShape(length), DType.F32);
        Span<float> s = t.AsSpan<float>();
        for (int i = 0; i < s.Length; i++) s[i] = 1f + (float)(rng.NextDouble() * 2 - 1) * 0.2f;
        return t;
    }
}
