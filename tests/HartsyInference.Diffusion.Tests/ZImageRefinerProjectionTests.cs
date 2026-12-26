using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

public sealed class ZImageRefinerProjectionTests
{
    [Theory]
    [InlineData(false, ZImagePadStrategy.Learned)]
    [InlineData(true, ZImagePadStrategy.Learned)]
    [InlineData(false, ZImagePadStrategy.ZeroMasked)]
    [InlineData(true, ZImagePadStrategy.ZeroMasked)]
    public void OnlyRefinersPreserveFloatingInputs(bool packed, ZImagePadStrategy padding)
    {
        using CpuBackend cpu = new();
        using ZImageTransformer transformer = new(ZImageTinyFixture.Config() with { PadStrategy = padding });
        Dictionary<string, Tensor> weights = ZImageTinyFixture.Weights(seed: 7);
        transformer.LoadWeights(weights);
        try
        {
            Dictionary<Tensor, bool> observed = new();
            IBackend backend = cpu;
            backend = ForwardingBackend.Create(cpu, (output, input, weight, _) =>
            {
                Assert.False(F32ProjectionScope.RequiresF32(backend, input.DType, weight.DType));
                observed[weight] = F32ProjectionScope.PreservesFloatingInputs(backend, input.DType, output.DType);
                return false;
            });
            using Tensor latent = ZImageTinyFixture.Fill(new TensorShape(1, 16, 8, 8), seed: 11);
            using Tensor caption = ZImageTinyFixture.Fill(new TensorShape(1, 40, ZImageTinyFixture.CapFeat), seed: 13);
            using Tensor? tokens = packed ? transformer.PatchifyLatent(backend, latent) : null;
            using Tensor result = tokens is null
                ? transformer.Forward(backend, latent, caption, sigma: 0.5f)
                : transformer.ForwardPacked(backend, tokens, caption, sigma: 0.5f, hPacked: 4, wPacked: 4);

            foreach (string projection in new[] { "attention.out.weight", "feed_forward.w1.weight" })
            {
                Assert.True(observed[weights[$"context_refiner.0.{projection}"]]);
                Assert.True(observed[weights[$"noise_refiner.0.{projection}"]]);
                Assert.False(observed[weights[$"layers.0.{projection}"]]);
            }
            Assert.False(observed[weights["cap_embedder.1.weight"]]);
            Assert.False(observed[weights["final_layer.linear.weight"]]);
            Assert.False(F32ProjectionScope.PreservesFloatingInputs(backend, DType.F32, DType.F32));
        }
        finally
        {
            foreach (Tensor weight in transformer.EnumerateWeights().Union(weights.Values))
                weight.Dispose();
        }
    }
}
