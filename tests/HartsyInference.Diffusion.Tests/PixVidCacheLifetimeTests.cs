using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Heads;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Checks native tensor ownership across a CPU forward on the tiny two-block PixVid fixture.</summary>
[Collection(DeviceMemoryCollection.Name)]
public sealed class PixVidCacheLifetimeTests
{
    [Fact]
    public void TransformerReleasesProjectedTextRopeAndBroadcastRowsWithoutDisposingInput()
    {
        using CpuBackend backend = new();
        using PixVidReference reference = PixVidReference.Tiny();
        using Tensor sample = reference.Get("x");
        using Tensor x = PixVidReference.ChannelFirst(sample);
        using Tensor text = reference.TextRows();
        using ConvPixelHead head = new(reference.Config.InnerDim, ConvPixelHeadWeights.FromCheckpoint(reference.Weights));
        using WanVideoTransformer transformer = new(reference.Config) { OutputHead = head };
        transformer.LoadWeights(reference.Weights);
        using TensorFaultProbe probe = new();
        using (Tensor result = transformer.Forward(backend, x, text, [600f]))
        {
            Assert.Equal(x.Shape, result.Shape);
        }
        head.Dispose(); // The pixel head owns any convolution slices it built during the forward.

        (int pt, int ph, int pw) = reference.Config.PatchSize;
        long patches = (x.Shape[2] / pt) * (x.Shape[3] / ph) * (x.Shape[4] / pw);
        long contextAndRows = (text.Shape[0] + reference.Config.NumLayers) * reference.Config.InnerDim;
        long cacheBytes = (contextAndRows + 2 * patches * reference.Config.HeadDim) * sizeof(float);
        TensorFaultProbe.Record[] cached = probe.Created.Where(entry => entry.Tensor.OwnedHostBytes > 0).ToArray();
        Assert.Equal(cacheBytes, cached.Sum(entry => entry.Tensor.OwnedHostBytes));
        Assert.NotNull(transformer.CachedContextForTests(backend, text));

        transformer.Dispose();
        transformer.Dispose();

        Assert.All(cached, entry => Assert.Equal(1, entry.Disposals));
        Assert.Null(transformer.CachedContextForTests(backend, text));
        Assert.True(text.OwnedHostBytes > 0);
    }
}
