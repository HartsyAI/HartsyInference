using HartsyInference.Core.Backends.Latent;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.LLM.Tests.Moe;
using HartsyInference.LLM.Tests.Parity;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The tiled CUDA indexer-score kernel (<c>numerics.indexerScoresTiled</c>, many query tokens over F32 keys) against the warp kernel
/// it replaces: the scores must be equal bit for bit (the same products, the same lane partials and the same butterfly tree), across head
/// counts, head dims, key counts that leave partial tiles, token counts that leave partial tiles, closed groups past each row's limit and
/// candidate flags.</summary>
[Trait("Category", "GpuIntegration")]
[Collection(MoeKnobCollection.Name)]
public sealed class IndexerScoresTiledCudaTests
{
    [CudaTheory]
    [InlineData(8, 4, 128, 64, false)]
    [InlineData(40, 4, 128, 1000, false)]
    [InlineData(1024, 4, 128, 2049, false)]
    [InlineData(13, 16, 64, 77, true)]
    [InlineData(21, 1, 96, 33, true)]
    [InlineData(9, 2, 512, 40, false)]
    public void Tiled_EqualsTheWarpKernel(int tokens, int heads, int dim, int keys, bool candidates)
    {
        using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
        Random rng = new(tokens * 31 + keys);
        using Tensor query = Random(rng, new TensorShape(tokens, heads, dim));
        using Tensor keyRows = Random(rng, new TensorShape(keys, dim));
        using Tensor weights = Random(rng, new TensorShape(tokens, heads));
        using Tensor limits = new(new TensorShape(tokens), DType.I32);
        for (int t = 0; t < tokens; t++) limits.AsSpan<int>()[t] = Math.Max(1, keys - rng.Next(keys / 3 + 1));
        using Tensor? flags = candidates ? new Tensor(new TensorShape(tokens, keys), DType.U8) : null;
        if (flags is not null) for (int i = 0; i < flags.ElementCount; i++) flags.AsSpan<byte>()[i] = (byte)(rng.Next(4) == 0 ? 0 : 1);
        float scale = 1f / MathF.Sqrt(dim);

        float[] warp = Run(cuda, tiled: false, query, keyRows, weights, limits, flags, keys, dim, scale);
        float[] tiled = Run(cuda, tiled: true, query, keyRows, weights, limits, flags, keys, dim, scale);
        Assert.Contains(warp, v => float.IsNegativeInfinity(v));
        Assert.Contains(warp, v => v > 0);
        Assert.Equal(warp, tiled);
    }

    private static float[] Run(CudaBackend cuda, bool tiled, Tensor query, Tensor keyRows, Tensor weights, Tensor limits, Tensor? flags,
        int keys, int dim, float scale)
    {
        try
        {
            KnobStore.Set(EngineKnobs.IndexerScoresTiled, tiled);
            using Tensor scores = new(new TensorShape(query.Shape[0], keys), DType.F32);
            cuda.IndexerScores(scores, query, new LatentSource(LatentEncoding.F32, keyRows, null, keys, dim), weights, limits, flags, scale);
            return scores.AsReadOnlySpan<float>().ToArray();
        }
        finally
        {
            KnobStore.Clear(EngineKnobs.IndexerScoresTiled);
        }
    }

    private static Tensor Random(Random rng, TensorShape shape)
    {
        Tensor t = new(shape, DType.F32);
        Span<float> s = t.AsSpan<float>();
        for (int i = 0; i < s.Length; i++) s[i] = (float)(rng.NextDouble() * 2 - 1);
        return t;
    }
}
