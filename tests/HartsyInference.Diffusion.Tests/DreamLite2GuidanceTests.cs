using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Utilities;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.Tests;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

public sealed class DreamLite2GuidanceTests
{
    [Trait("Category", "Integration")]
    [RealWeightsFact("DREAMLITE2_BASE")]
    public void SharingTheDownPathMatchesIndependentGuidanceBranches()
    {
        using CheckpointSource source = CheckpointSource.Open(Environment.GetEnvironmentVariable("DREAMLITE2_BASE")!);
        using CpuBackend backend = new();
        List<IDisposable> owned = [];
        try
        {
            DreamLite2Transformer model = new(backend, TensorCasts.EnsureF32(source.Weights, owned));
            using Tensor latent = SeedGenerator.CreateNoise(new TensorShape(1, 32, 8, 12), 42);
            using Tensor reference = SeedGenerator.CreateNoise(latent.Shape, 43);
            using Tensor zero = new(latent.Shape, DType.F32);
            using Tensor pos = SeedGenerator.CreateNoise(new TensorShape(7, 1152), 44);
            using Tensor neg = SeedGenerator.CreateNoise(new TensorShape(3, 1152), 45);

            using Tensor cond = model.Predict(latent, pos, 650, default);
            using Tensor uncond = model.Predict(latent, neg, 650, default);
            using Tensor expected = CfgHelper.ApplyCfg(uncond, cond, 7.5f);
            using Tensor guided = model.Predict(latent, pos, 650, default, negative: neg, cfgScale: 7.5f);
            Assert.True(expected.AsSpan<float>().SequenceEqual(guided.AsSpan<float>()));

            using Tensor edit = model.Predict(latent, pos, 650, default, [reference]);
            using Tensor imageOnly = model.Predict(latent, neg, 650, default, [reference]);
            using Tensor blank = model.Predict(latent, neg, 650, default, [zero]);
            using Tensor expectedEdit = CfgHelper.ApplyDualCfg(edit, imageOnly, blank, 4, 1.5f);
            using Tensor guidedEdit = model.Predict(latent, pos, 650, default, [reference], neg);
            Assert.True(expectedEdit.AsSpan<float>().SequenceEqual(guidedEdit.AsSpan<float>()));
        }
        finally
        {
            foreach (IDisposable weight in owned) weight.Dispose();
        }
    }
}
