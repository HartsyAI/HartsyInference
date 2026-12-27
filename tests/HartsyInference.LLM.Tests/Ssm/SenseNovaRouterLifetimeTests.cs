using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Ssm;
using Xunit;

namespace HartsyInference.LLM.Tests.Ssm;

// NativeBuffer.LiveBytes observes the entire process.
[CollectionDefinition(nameof(SenseNovaRouterCounters), DisableParallelization = true)]
public sealed class SenseNovaRouterCounters;

[Collection(nameof(SenseNovaRouterCounters))]
public sealed class SenseNovaRouterLifetimeTests
{
    [Fact]
    public void HalfRouterConversionsAreReleasedBeforeTheModelIsReturnedAndOnLoadFailure()
    {
        const int streams = 2;
        const string matrix = "model.language_model.layers.1.mhc_attn.weight";
        const string bias = "model.language_model.layers.1.mhc_ffn.bias";
        const string last = "model.language_model.layers.2.mhc_ffn.bias";
        string json = SenseNovaLoopTests.TinyConfig(streams);
        SenseNovaLoopConfig loop = SenseNovaLoopConfig.FromJson(json)!;
        Qwen35HfConfig config = Qwen35HfConfig.FromJson(json);
        (_, Dictionary<string, Tensor> weights) = SenseNovaLoopTests.TinyWeights(11, streams);
        try
        {
            using Tensor bf16 = weights[matrix].CastTo(DType.BF16);
            using Tensor f16 = weights[bias].CastTo(DType.F16);
            Dictionary<string, Tensor> mixed = new(weights) { [matrix] = bf16, [bias] = f16 };
            GC.Collect();
            GC.WaitForPendingFinalizers();
            long before = NativeBuffer.LiveBytes;
            long loaded;
            using (Qwen35Model model = Qwen35Model.FromHuggingFace(weights, config, 32, loop: loop))
            {
                Assert.NotNull(model.LoopPlan);
                loaded = NativeBuffer.LiveBytes;
            }
            Assert.True(loaded > before);
            Assert.Equal(before, NativeBuffer.LiveBytes);

            // The model keeps the same F32 tensors as the reference. Widening the two inputs
            // for their managed copies must leave no additional native storage even while open.
            using (Qwen35Model model = Qwen35Model.FromHuggingFace(mixed, config, 32, loop: loop))
            {
                Assert.NotNull(model.LoopPlan);
                Assert.Equal(loaded, NativeBuffer.LiveBytes);
            }
            Assert.Equal(before, NativeBuffer.LiveBytes);

            // A malformed final bias fails after both casts. The caller still owns the inputs.
            mixed[last] = bf16;
            InvalidDataException error = Assert.Throws<InvalidDataException>(() => Qwen35Model.FromHuggingFace(mixed, config, 32, loop: loop));
            Assert.Contains(last, error.Message);
            Assert.Equal(before, NativeBuffer.LiveBytes);
        }
        finally
        {
            foreach (Tensor tensor in weights.Values) tensor.Dispose();
        }
    }
}
