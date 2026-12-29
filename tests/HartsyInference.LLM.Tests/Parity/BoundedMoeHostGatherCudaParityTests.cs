using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Backends.Cpu.Moe;
using HartsyInference.Core.Backends.Experts;
using HartsyInference.Core.Moe;
using HartsyInference.Core.Moe.Residency;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.LLM.Tests.Moe;
using HartsyInference.LLM.Transformer;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Parity;

/// <summary>Counts CUDA activation downloads for packed host misses against the unbounded CPU offload loop.</summary>
[Trait("Category", "GpuIntegration")]
[Collection(MoeKnobCollection.Name)]
public sealed class BoundedMoeHostGatherCudaParityTests(ITestOutputHelper output)
{
    [CudaFact]
    public void TenExpertsShareThreeReadbacksAndMatchCpuWithRepeatedRows()
    {
        const int width = 256, tokens = 17, experts = 10, topK = 2;
        using Qwen4MoeLayerFixture layer = new(width, experts, topK, width, 0, DType.Q4_K, DType.Q6_K, DType.Q8_0,
            patterns: experts, seed: 17);
        using Tensor host = Qwen4MoeLayerFixture.Input(tokens, width, seed: 5);
        using Tensor logits = new(new TensorShape(tokens, experts), DType.F32);
        Span<float> scores = logits.AsSpan<float>();
        scores.Clear();
        // The first eight experts see four rows each. Experts 8 and 9 share the final token.
        for (int t = 0; t < tokens; t++)
        {
            int first = t * experts + (t == tokens - 1 ? 8 : 2 * (t % 4));
            scores[first] = 2f;
            scores[first + 1] = 1f + t * 0.01f;
        }

        using CpuBackend cpu = new();
        float[] expected = Run(cpu, host, bounded: false);
        using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
        using Tensor device = new(host.Shape, DType.F32);
        cuda.Scale(device, host, 1f);
        Assert.False(device.HostBytesCurrent);
        float[] actual = Run(cuda, device, bounded: true);
        Assert.False(device.HostBytesCurrent);
        Assert.Equal(expected.Length, actual.Length);
        Assert.Contains(expected, static value => MathF.Abs(value) > 1e-4f);
        // CUDA may fuse the weighted scatter multiply-add.
        for (int i = 0; i < expected.Length; i++)
            Assert.InRange(MathF.Abs(expected[i] - actual[i]), 0f, 1e-6f * (1f + MathF.Abs(expected[i])));

        float[] Run(IBackend backend, Tensor input, bool bounded)
        {
            MoeFeedForward block = new(layer.Config, width, lowVram: false) { HostExpertMissesOnly = bounded };
            block.LoadWeights(layer.Weights, Qwen4MoeLayerFixture.Prefix);
            List<int> calls = [];
            MoeExpertOffload? owner = null;
            PackedExpertHostRunner runner = new(width, width, key =>
            {
                calls.Add(key.Expert);
                return owner!.Resolve(key);
            });
            ExpertCacheBase cache = backend is CudaBackend gpu ? new CudaExpertCache(gpu, 1) : new HostExpertCache(1);
            using MoeExpertOffload offload = new(cache, runner, new DecayedLfuHysteresisPolicy(0.999, 0.25))
            {
                StreamRowThreshold = int.MaxValue,
                MaxFillsPerLayer = 0,
                MaxSwapsPerLayer = 0,
            };
            owner = offload;
            block.AttachOffload(offload, layer: 0);

            // Host logits avoid a router download. Sample before reading the device accumulator.
            backend.ResetD2hSyncCount();
            using Tensor result = block.Forward(backend, input, tokens, logits);
            long readbacks = backend.GetD2hSyncCount();
            output.WriteLine($"{backend.Device} host calls={calls.Count} activation readbacks={readbacks}");
            Assert.Equal(Enumerable.Range(0, experts), calls);
            Assert.Equal(tokens * topK, offload.Stats.HostRows);
            Assert.Equal(0, offload.Stats.ResidentRows);
            Assert.Equal(0, offload.Stats.StreamedRows);
            Assert.Equal(bounded ? 3L : 0L, readbacks);
            float[] values = result.AsReadOnlySpan<float>().ToArray();
            Assert.Equal(bounded ? 4L : 0L, backend.GetD2hSyncCount());
            return values;
        }
    }
}
