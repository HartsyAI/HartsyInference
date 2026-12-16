using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Gguf;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Parity;

/// <summary>Experts of the real NVFP4 GGUF (first part of the Haru-122B release, <c>HARTSY_HARU122B_GGUF</c>) multiplied on the device against the host
/// codec: for a few experts of the first and last layer, the device's product with the identity matrix, times the expert's own output scale, must
/// equal the host decode times the same scale. Opt-in: it maps a 35 GB file (nothing is read but the experts it touches).</summary>
[Trait("Category", "GpuIntegration")]
public sealed class Nvfp4GgufRealExpertCudaTests(ITestOutputHelper output)
{
    [CudaFact]
    public void RealExperts_OnTheDevice_EqualTheHostDecodeTimesTheirOutputScale()
    {
        string? path = Environment.GetEnvironmentVariable("HARTSY_HARU122B_GGUF");
        if (string.IsNullOrEmpty(path) || !File.Exists(path))
        {
            Assert.False(Environment.GetEnvironmentVariable("HARTSY_REQUIRE_REAL_WEIGHTS") == "1", "HARTSY_HARU122B_GGUF does not name the first GGUF part.");
            return;
        }
        using GgufModelLoader.LoadedGgufModel handle = GgufModelLoader.Load(path);
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        Assert.True(backend.SupportsResidentQuant(DType.NVFP4), "the NVFP4 dequant kernel did not load");
        double widest = 0;
        int checkedViews = 0;
        foreach (int layer in new[] { 0, 47 })
        {
            foreach (string projection in new[] { "gate", "up", "down" })
            {
                string key = $"blk.{layer}.ffn_{projection}_exps.weight";
                if (!handle.Weights.TryGetValue(key, out Tensor? stack))
                {
                    continue;   // the layer's tensors may sit in the second part
                }
                Assert.Equal(DType.NVFP4, stack.DType);
                Assert.Equal(3, stack.Shape.Rank);
                int experts = (int)stack.Shape[0], outDim = (int)stack.Shape[1], inDim = (int)stack.Shape[2];
                float[] scales = handle.Weights[$"blk.{layer}.ffn_{projection}_exps.scale"].AsReadOnlySpan<float>().ToArray();
                Assert.Equal(experts, scales.Length);
                Dictionary<string, Tensor> views = [];
                StackedExperts.Split(views, stack, "e{0}", experts, outDim, inDim);
                StackedExperts.ScaleViews(views, "e{0}", scales);
                foreach (int expert in new[] { 0, experts / 2, experts - 1 })
                {
                    Tensor view = views[$"e{expert}"];
                    using Tensor wide = GgufDequantizer.Dequantize(view, DType.F32);
                    using Tensor identity = new(new TensorShape(1, inDim, inDim), DType.F32);
                    identity.AsSpan<float>().Clear();
                    for (int i = 0; i < inDim; i++) identity.AsSpan<float>()[i * inDim + i] = 1f;
                    using Tensor product = new(new TensorShape(1, inDim, outDim), DType.F32);
                    backend.Linear(product, identity, view, null);
                    ReadOnlySpan<float> got = product.AsReadOnlySpan<float>(), want = wide.AsReadOnlySpan<float>();
                    double expertWidest = 0;
                    for (int row = 0; row < outDim; row++)
                    {
                        for (int col = 0; col < inDim; col++)
                        {
                            double expected = want[row * inDim + col] * (double)view.Fp8ScaleFactor;
                            double actual = got[col * outDim + row];
                            expertWidest = Math.Max(expertWidest, Math.Abs(actual - expected) / Math.Max(Math.Abs(expected), 1e-12));
                        }
                    }
                    output.WriteLine($"layer {layer} {projection} expert {expert}/{experts} [{outDim}x{inDim}] scale {view.Fp8ScaleFactor:G6}: widest relative difference {expertWidest:E3}");
                    widest = Math.Max(widest, expertWidest);
                    checkedViews++;
                }
            }
        }
        Assert.True(checkedViews >= 6, $"only {checkedViews} real expert views were reachable from the first part");
        Assert.True(widest <= 1e-6, $"the device decode of a real expert differs from the host's by {widest:E3}");
    }
}
