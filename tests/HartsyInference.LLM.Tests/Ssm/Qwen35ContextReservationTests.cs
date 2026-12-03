using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.LLM.Tests.Parity;
using HartsyInference.LLM.Ssm;
using Xunit;

namespace HartsyInference.LLM.Tests.Ssm;

/// <summary>A Qwen3.5-family model built with a context of N tokens takes a longer generation after <see cref="Qwen35Model.ReserveContext"/> (the GGUF load builds 8 192, which
/// refused a 12 700-token prompt with a KV overflow), keeps the cache it was built with for any request that fits, and gives the same hidden states a model built long would.</summary>
public sealed class Qwen35ContextReservationTests
{
    private const int Streams = 2;
    private const int Built = 32;
    private static readonly int[] Cycle = [3, 17, 5, 29, 8, 1, 22];

    private static Qwen35Model Tiny(int context)
    {
        (_, Dictionary<string, Tensor> hf) = SenseNovaLoopTests.TinyWeights(11, Streams);
        string json = SenseNovaLoopTests.TinyConfig(Streams);
        return Qwen35Model.FromHuggingFace(hf, Qwen35HfConfig.FromJson(json), context, loop: SenseNovaLoopConfig.FromJson(json));
    }

    private static float[] Hidden(Qwen35Model model, IBackend backend, int tokens, int reserve)
    {
        int[] ids = [.. Enumerable.Range(0, tokens).Select(i => Cycle[i % Cycle.Length])];
        model.ResetState();
        model.ReserveContext(reserve, backend);
        using Tensor embeds = new(new TensorShape(1, tokens, model.DModel), DType.F32);
        model.EmbedLookup(embeds, ids);
        using Tensor hidden = model.ForwardEmbedsHidden(backend, embeds, tokens);
        return hidden.AsReadOnlySpan<float>().ToArray();
    }

    [Fact]
    public void TheReplyLimitCountsUpTo8192Tokens()
    {
        Assert.Equal(100 + 4000 + 8, Qwen35Model.ContextFor(100, 4000));
        Assert.Equal(100 + 8192 + 8, Qwen35Model.ContextFor(100, 1_000_000));
        Assert.Equal(100 + 8, Qwen35Model.ContextFor(100, -5));
        Assert.Equal(int.MaxValue / 2, Qwen35Model.ContextFor(int.MaxValue, int.MaxValue));
    }

    [Fact]
    public void ARequestThatFitsKeepsTheBuiltCapacity()
    {
        using CpuBackend backend = new();
        using Qwen35Model model = Tiny(Built);
        model.ReserveContext(Built, backend);
        Assert.Equal(Built, model.ContextCapacity);
        model.ReserveContext(5, backend);
        Assert.Equal(Built, model.ContextCapacity);
    }

    [Fact]
    public void ALongerRequest_NeedsTheReservation_AndMatchesAModelBuiltLong()
    {
        using CpuBackend backend = new();
        using Qwen35Model small = Tiny(Built);
        small.ResetState();
        using (Tensor embeds = new(new TensorShape(1, 40, small.DModel), DType.F32))
        {
            small.EmbedLookup(embeds, [.. Enumerable.Range(0, 40).Select(i => Cycle[i % Cycle.Length])]);
            Assert.Throws<InvalidOperationException>(() => small.ForwardEmbedsHidden(backend, embeds, 40));   // the overflow that SwarmUI showed, without a reservation
        }
        float[] reserved = Hidden(small, backend, 40, 48);
        Assert.Equal(1024, small.ContextCapacity);
        using Qwen35Model large = Tiny(1024);
        float[] built = Hidden(large, backend, 40, 48);
        Assert.Equal(built, reserved);   // bit for bit: the cache is bigger, nothing else changed
    }

    [Fact]
    public void TheCacheReturnsToTheBuiltSizeOnTheNextShortRequest()
    {
        using CpuBackend backend = new();
        using Qwen35Model model = Tiny(Built);
        float[] before = Hidden(model, backend, 10, 20);
        Hidden(model, backend, 40, 48);
        Assert.True(model.ContextCapacity > Built);
        float[] after = Hidden(model, backend, 10, 20);
        Assert.Equal(Built, model.ContextCapacity);
        Assert.Equal(before, after);
    }

    [Fact]
    public void ReservingOnAFilledCacheIsRefused()
    {
        using CpuBackend backend = new();
        using Qwen35Model model = Tiny(Built);
        Hidden(model, backend, 10, 20);
        Assert.Throws<InvalidOperationException>(() => model.ReserveContext(100, backend));
    }

    /// <summary>On a CUDA backend a request past the built capacity gets an F16 cache: the hidden states stay close to a model built long in F32 (the cache rounds K and V to
    /// half precision; measured 2026-12-03 on the RTX 3060, see the PR). Needs a free card: run under the GPU lock.</summary>
    [Trait("Category", "GpuIntegration")]
    [CudaFact]
    public void OnCuda_ALongerRequestUsesAnF16Cache_CloseToTheF32One()
    {
        using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
        using Qwen35Model small = Tiny(Built);
        using Qwen35Model large = Tiny(1024);
        cuda.PreloadWeights(small.EnumerateWeights());
        float[] f16 = Hidden(small, cuda, 40, 48);
        Assert.Equal(1024, small.ContextCapacity);
        float[] f32 = Hidden(large, cuda, 40, 48);
        double num = 0, den = 0;
        for (int i = 0; i < f32.Length; i++) { num += (f32[i] - (double)f16[i]) * (f32[i] - (double)f16[i]); den += (double)f32[i] * f32[i]; }
        double rel = Math.Sqrt(num / den);
        Assert.True(rel < 2e-2, $"F16 vs F32 KV: relRMS {rel}");
    }
}
