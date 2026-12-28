using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.Engine.Tests.HostMemory;

public sealed class SdxlVaeStagingTests
{
    [Fact]
    public void SideVaeKeepsOwnedUpcastsAndDetachesOnlyMappedWeights()
    {
        const string HalfKey = "decoder.conv_in.weight";
        const string BFloatKey = "encoder.conv_in.weight";
        const string FloatKey = "post_quant_conv.weight";
        string path = Path.GetTempFileName();
        try
        {
            using Tensor source = new(new TensorShape(2), DType.F32);
            float[] values = [1.25f, -0.5f];
            values.AsSpan().CopyTo(source.AsSpan<float>());
            using Tensor half = source.CastTo(DType.F16);
            using Tensor bfloat = source.CastTo(DType.BF16);
            SafeTensorsWriter.Save(path, new Dictionary<string, Tensor>
            {
                [HalfKey] = half, [BFloatKey] = bfloat, [FloatKey] = source,
            });

            (Dictionary<string, Tensor> staged, SafeTensorsLoader loader) = LoaderVaeUtils.LoadFluxVaeF32(path);
            try
            {
                Dictionary<string, Tensor> owned;
                using (loader)
                {
                    Tensor halfCast = staged[HalfKey];
                    Tensor bfloatCast = staged[BFloatKey];
                    Tensor mapped = staged[FloatKey];
                    Assert.True(halfCast.OwnsMemory);
                    Assert.True(bfloatCast.OwnsMemory);
                    Assert.False(mapped.OwnsMemory);

                    owned = SdxlRecipe.TakeSideVaeWeights(staged, path);
                    Assert.Same(halfCast, owned[HalfKey]);
                    Assert.Same(bfloatCast, owned[BFloatKey]);
                    Assert.NotSame(mapped, owned[FloatKey]);
                    Assert.All(owned.Values, weight => Assert.True(weight.OwnsMemory));
                }
                Assert.All(owned.Values, weight =>
                {
                    Assert.Equal(DType.F32, weight.DType);
                    Assert.Equal(values, weight.AsSpan<float>().ToArray());
                });
            }
            finally
            {
                foreach (Tensor weight in staged.Values)
                    if (weight.OwnsMemory) weight.Dispose();
            }
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void DetachFailureReleasesBothEarlierCopiesAndPendingUpcasts()
    {
        using Tensor source = new(new TensorShape(2), DType.F32);
        using Tensor borrowed = source.Reshape(source.Shape);
        Tensor unavailable = source.Reshape(source.Shape);
        unavailable.Dispose();
        using Tensor upcast = new(source.Shape, DType.F32);
        Dictionary<string, Tensor> staged = new()
        {
            ["decoder.conv_in.weight"] = borrowed,
            ["decoder.conv_out.weight"] = unavailable,
            ["encoder.conv_in.weight"] = upcast,
        };

        Assert.Throws<ObjectDisposedException>(() => SdxlRecipe.TakeSideVaeWeights(staged, "vae.safetensors"));
        Tensor detached = staged["decoder.conv_in.weight"];
        Assert.NotSame(borrowed, detached);
        Assert.Throws<ObjectDisposedException>(() => detached.AsSpan<float>().ToArray());
        Assert.Throws<ObjectDisposedException>(() => upcast.AsSpan<float>().ToArray());
        Assert.Equal(2, borrowed.AsSpan<float>().Length);
    }
}
