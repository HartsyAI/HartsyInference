using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Sampling;
using HartsyInference.LLM.Ssm;
using HartsyInference.LLM.Tests.Parity;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Gguf;
using Xunit;

namespace HartsyInference.LLM.Tests.Ssm;

/// <summary>A Qwen3.5-family model built with a context of N tokens takes a longer generation after <see cref="Qwen35Model.ReserveContext"/> (the GGUF load builds 8 192, which
/// refused a 12 700-token prompt with a KV overflow), keeps the cache it was built with for any request whose prompt fits, grows it as a reply needs, and gives the same hidden
/// states a model built long would (CPU: F32 against F32, bit for bit). CUDA tests cover actual F16 arithmetic.</summary>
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

    private static int[] Ids(int tokens) => [.. Enumerable.Range(0, tokens).Select(i => Cycle[i % Cycle.Length])];

    private static float[] Hidden(Qwen35Model model, IBackend backend, int tokens, int prompt, int reply = 0)
    {
        model.ResetState();
        model.ReserveContext(prompt, reply, backend);
        using Tensor embeds = new(new TensorShape(1, tokens, model.DModel), DType.F32);
        model.EmbedLookup(embeds, Ids(tokens));
        using Tensor hidden = model.ForwardEmbedsHidden(backend, embeds, tokens);
        return hidden.AsReadOnlySpan<float>().ToArray();
    }

    [Theory]
    [InlineData(true, 8184, null, false)]
    [InlineData(true, 8185, null, true)]
    [InlineData(true, 8185, false, false)]
    [InlineData(true, 1, true, true)]
    [InlineData(false, 8185, null, false)]
    [InlineData(false, 8185, true, false)]
    [InlineData(true, int.MaxValue, null, true)]
    public void PrecisionRequiresBackendSupportAndIncludesPromptPadding(bool supported, int prompt, bool? preference, bool expected)
    {
        Assert.Equal(expected, Qwen35Model.UseF16KvCache(supported, prompt, 8192, preference));
    }

    [Fact]
    public void ANewReservationCanChangePrecisionAtTheSameCapacityButGrowthPreservesIt()
    {
        using IBackend backend = DispatchProxy.Create<IBackend, ReservationBackend>();
        using Qwen35Model model = Tiny(Built);
        using (KnobProfile.Create("kv-f16").With(EngineKnobs.TextKvF16, true).Push())
        {
            model.ReserveContext(Built - 8, 0, backend);
            Assert.Equal(Built, model.ContextCapacity);
            Assert.Equal(DType.F16, model.KvStorageDType);
            FixedKvCache cache = model.ContextCache;
            model.ResetState();
            model.ReserveContext(1, 0, backend);
            Assert.Same(cache, model.ContextCache);
        }
        using (KnobProfile.Create("kv-f32").With(EngineKnobs.TextKvF16, false).Push())
        {
            using FixedKvCache grown = model.ContextCache.CopyWithCapacity(1024);
            Assert.Equal(DType.F16, grown.StorageDType);
            model.ResetState();
            model.ReserveContext(Built - 8, 0, backend);
            Assert.Equal(Built, model.ContextCapacity);
            Assert.Equal(DType.F32, model.KvStorageDType);
            model.ReserveContext(Built - 7, 0, backend);
            Assert.Equal(1024, model.ContextCapacity);
            Assert.Equal(DType.F32, model.KvStorageDType);
        }
    }

    /// <summary>Supports half precision without executing attention or opening a device.</summary>
    public class ReservationBackend : DispatchProxy
    {
        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args) => targetMethod?.Name switch
        {
            "get_SupportsF16KvCache" => true,
            "FreeMemoryBytes" => long.MaxValue,
            "TrimMemoryPool" or "Dispose" => null,
            _ => throw new NotSupportedException(targetMethod?.Name),
        };
    }

    [Fact]
    public void APromptThatFitsKeepsTheBuiltCapacity_AndAReplyBudgetOnlyGrowsItInF32()
    {
        using CpuBackend backend = new();
        using Qwen35Model model = Tiny(Built);
        model.ReserveContext(10, 0, backend);
        Assert.Equal(Built, model.ContextCapacity);
        model.ReserveContext(10, 1_000_000, backend);   // graph decode asks for its reply up front (counted up to 8 192 tokens); the dtype still follows the prompt
        Assert.Equal(9216, model.ContextCapacity);
        Assert.Equal(DType.F32, model.KvStorageDType);
    }

    [Fact]
    public void ALongerPrompt_GetsAReservedCache_AndMatchesAModelBuiltLong()
    {
        using CpuBackend backend = new();
        using Qwen35Model small = Tiny(Built);
        float[] reserved = Hidden(small, backend, 40, 40);
        Assert.Equal(1024, small.ContextCapacity);
        using Qwen35Model large = Tiny(1024);
        Assert.Equal(Hidden(large, backend, 40, 40), reserved);
    }

    [Fact]
    public void ACacheThatIsNotBigEnough_GrowsWhileTheReplyIsDecoded()
    {
        using CpuBackend backend = new();
        using Qwen35Model grown = Tiny(Built);
        grown.ResetState();
        grown.ReserveContext(20, 0, backend);
        float[] last = [];
        int[] ids = Ids(60);
        using (Tensor head = new(new TensorShape(1, 20, grown.DModel), DType.F32))
        {
            grown.EmbedLookup(head, ids[..20]);
            using Tensor discarded = grown.ForwardEmbedsHidden(backend, head, 20);
        }
        for (int i = 20; i < 60; i++) last = grown.ForwardLastLogits(backend, [ids[i]]);   // crosses the built 32
        Assert.True(grown.ContextCapacity > Built);
        using Qwen35Model large = Tiny(1024);
        large.ResetState();
        float[] reference = large.ForwardLastLogits(backend, ids);   // one prefill of all 60 tokens is the reference for the last position
        Assert.Equal(reference.Length, last.Length);
        double num = 0, den = 0;
        for (int i = 0; i < reference.Length; i++) { num += (reference[i] - (double)last[i]) * (reference[i] - last[i]); den += (double)reference[i] * reference[i]; }
        Assert.True(Math.Sqrt(num / den) < 1e-4, $"decoded across a growth: relRMS {Math.Sqrt(num / den)}");
    }

    [Fact]
    public void TheCacheReturnsToTheBuiltSizeOnTheNextShortRequest()
    {
        using CpuBackend backend = new();
        using Qwen35Model model = Tiny(Built);
        float[] before = Hidden(model, backend, 10, 10);
        Hidden(model, backend, 40, 40);
        Assert.True(model.ContextCapacity > Built);
        float[] after = Hidden(model, backend, 10, 10);
        Assert.Equal(Built, model.ContextCapacity);
        Assert.Equal(before, after);
    }

    [Fact]
    public void ReservingOnAFilledCacheIsRefused()
    {
        using CpuBackend backend = new();
        using Qwen35Model model = Tiny(Built);
        Hidden(model, backend, 10, 10);
        Assert.Throws<InvalidOperationException>(() => model.ReserveContext(100, 0, backend));
    }

    [Fact]
    public void ACacheBiggerThanTheFreeDeviceMemoryIsRefusedInPlainWords()
    {
        InvalidOperationException error = Assert.Throws<InvalidOperationException>(() => Qwen35Model.RequireKvFits(200_000, DType.F16, 11L << 30, 4L << 30));
        Assert.Contains("200,000", error.Message);
        Assert.Contains("11.0 GiB", error.Message);
        Assert.Contains("4.0 GiB free", error.Message);
        Qwen35Model.RequireKvFits(200_000, DType.F16, 11L << 30, 0);       // a backend that reports no free memory refuses nothing
        Qwen35Model.RequireKvFits(1_000, DType.F32, 1L << 30, 4L << 30);
    }

    [Fact]
    public void TheContextLimitStopsAReservationAndAGrowth_InPlainWords()
    {
        using CpuBackend backend = new();
        using Qwen35Model model = Tiny(Built);
        model.ContextLimit = 100;
        model.ReserveContext(90, 0, backend);
        Assert.Equal(100, model.ContextCapacity);   // rounded to 1 024 but clamped to the declared context
        InvalidOperationException tooLong = Assert.Throws<InvalidOperationException>(() => model.ReserveContext(120, 0, backend));
        Assert.Contains("past this model's context of 100", tooLong.Message);
        model.ResetState();
        model.ReserveContext(60, 0, backend);
        using Tensor embeds = new(new TensorShape(1, 60, model.DModel), DType.F32);
        model.EmbedLookup(embeds, Ids(60));
        using (Tensor head = model.ForwardEmbedsHidden(backend, embeds, 60)) { }
        InvalidOperationException grown = Assert.Throws<InvalidOperationException>(() => { for (int i = 0; i < 60; i++) model.ForwardLastLogits(backend, [Cycle[0]]); });
        Assert.Contains("Shorten the prompt or the reply limit", grown.Message);
        // a model that refused a request serves the next one
        model.ResetState();
        model.ReserveContext(10, 0, backend);
    }

    [Fact]
    public void GraphDecodeRunsOnlyWhenTheWholeRequestFitsTheBuiltCapacity()
    {
        using Qwen35Model model = Tiny(Built);
        Assert.True(SsmGenerationPipeline.GraphDecodeFits(model, 10, 14));        // 10 + 14 + 8 = 32
        Assert.False(SsmGenerationPipeline.GraphDecodeFits(model, 10, 15));       // one past: eager decode
        Assert.False(SsmGenerationPipeline.GraphDecodeFits(model, 100, 4));       // a long prompt
        Assert.False(SsmGenerationPipeline.GraphDecodeFits(model, 10, int.MaxValue));
        Assert.True(SsmGenerationPipeline.GraphDecodeFits(new RecordingModel(), 1_000_000, 1_000_000));   // a model that does not size its cache is not limited
    }

    /// <summary>Stands in for a model whose cache is not the point: it records what the pipeline asks it to reserve.</summary>
    private sealed class RecordingModel : ISsmModel
    {
        public readonly List<(int Prompt, int Reply)> Reservations = [];
        public int VocabSize => 8;
        public GgufMetadata Metadata => throw new NotSupportedException();
        public void ResetState() { }
        public void ReserveContext(int promptTokens, int replyTokens, IBackend backend) => Reservations.Add((promptTokens, replyTokens));
        public float[] ForwardLastLogits(IBackend backend, IReadOnlyList<int> ids) => [0, 0, 0, 0, 0, 0, 0, 1];
        public void Dispose() { }
    }

    [Fact]
    public void ThePipelineReservesByThePromptLength()
    {
        using CpuBackend backend = new();
        RecordingModel model = new();
        SsmGenerationPipeline pipeline = new(model, new CharTokenizer(), backend);
        pipeline.Generate(new GenerationRequest { RawTokenIds = [1, 2, 3, 4, 5], MaxTokens = 4, Sampling = SamplingOptions.GreedyPreset });
        Assert.Equal([(5, 0)], model.Reservations);   // eager decode: the prompt only, the reply grows the cache
    }

    /// <summary>On a CUDA backend a prompt past the built capacity gets an F16 cache and a short one keeps F32; <c>vram.textKvF16=false</c> keeps F32 at every length. The F16 hidden
    /// states stay close to a model built long in F32. Not covered: graph decode over an F16 cache of a Qwen3.5 model (the pipeline reserves the reply budget up front and the device
    /// ops are the ones the transformer pipeline already runs over F16). Needs a free card: run under the GPU lock.</summary>
    [Trait("Category", "GpuIntegration")]
    [CudaFact]
    public void OnCuda_ALongPromptUsesAnF16Cache_AShortOneAndTheKnobKeepF32()
    {
        using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
        using Qwen35Model small = Tiny(Built);
        using Qwen35Model large = Tiny(1024);
        cuda.PreloadWeights(small.EnumerateWeights());
        float[] f16 = Hidden(small, cuda, 40, 40);
        Assert.Equal(1024, small.ContextCapacity);
        Assert.Equal(DType.F16, small.KvStorageDType);
        float[] f32 = Hidden(large, cuda, 40, 40);
        double num = 0, den = 0;
        for (int i = 0; i < f32.Length; i++) { num += (f32[i] - (double)f16[i]) * (f32[i] - (double)f16[i]); den += (double)f32[i] * f32[i]; }
        Assert.True(Math.Sqrt(num / den) < 2e-2, $"F16 vs F32 KV: relRMS {Math.Sqrt(num / den)}");

        Hidden(small, cuda, 10, 10);
        Assert.Equal(Built, small.ContextCapacity);
        Assert.Equal(DType.F32, small.KvStorageDType);
        Hidden(small, cuda, 10, 10, reply: 1_000_000);   // a short prompt with a huge reply budget grows the cache, in F32
        Assert.Equal(DType.F32, small.KvStorageDType);

        using (KnobProfile.Create("kv-f32").With(EngineKnobs.TextKvF16, false).Push())
        {
            Hidden(small, cuda, 40, 40);
            Assert.Equal(DType.F32, small.KvStorageDType);
        }
    }

    /// <summary>On CUDA the cache grows more than once while a reply is decoded, in F32 (a short prompt) and in F16 (a long one), and the last position still matches a model built long.</summary>
    [Trait("Category", "GpuIntegration")]
    [CudaFact]
    public void OnCuda_TheCacheGrowsMoreThanOnce_InF32AndInF16()
    {
        using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
        foreach ((int prompt, int total, DType expected, double bound) in new[] { (20, 1100, DType.F32, 1e-4), (1000, 2200, DType.F16, 4e-2) })
        {
            using Qwen35Model grown = Tiny(Built);
            using Qwen35Model reference = Tiny(4096);
            cuda.PreloadWeights(grown.EnumerateWeights());
            int[] ids = Ids(total);
            grown.ResetState();
            grown.ReserveContext(prompt, 0, cuda);
            int firstCapacity = grown.ContextCapacity;
            Assert.Equal(expected, grown.KvStorageDType);
            using (Tensor head = new(new TensorShape(1, prompt, grown.DModel), DType.F32))
            {
                grown.EmbedLookup(head, ids[..prompt]);
                using Tensor discarded = grown.ForwardEmbedsHidden(cuda, head, prompt);
            }
            int growths = 0, capacity = firstCapacity;
            float[] last = [];
            for (int i = prompt; i < total; i++)
            {
                last = grown.ForwardLastLogits(cuda, [ids[i]]);
                if (grown.ContextCapacity != capacity) { growths++; capacity = grown.ContextCapacity; }
            }
            Assert.True(growths >= 2, $"{expected}: the cache grew {growths} time(s)");
            Assert.Equal(expected, grown.KvStorageDType);   // the dtype never changes mid-request
            // The reference takes the same steps on a cache that never grows, so the comparison isolates the growth (F32: same arithmetic; F16: only the cache rounding).
            reference.ResetState();
            reference.ReserveContext(prompt, 0, cuda);
            using (Tensor head = new(new TensorShape(1, prompt, reference.DModel), DType.F32))
            {
                reference.EmbedLookup(head, ids[..prompt]);
                using Tensor discarded = reference.ForwardEmbedsHidden(cuda, head, prompt);
            }
            float[] want = [];
            for (int i = prompt; i < total; i++) want = reference.ForwardLastLogits(cuda, [ids[i]]);
            double num = 0, den = 0;
            for (int i = 0; i < want.Length; i++) { num += (want[i] - (double)last[i]) * (want[i] - last[i]); den += (double)want[i] * want[i]; }
            Assert.True(Math.Sqrt(num / den) < bound, $"{expected}: decoded across {growths} growths, relRMS {Math.Sqrt(num / den)}");
        }
    }
}
