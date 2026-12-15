using System.Text;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.ModelAssets.CheckpointConverters.Utils;
using HartsyInference.Tests.Shared;
using HartsyInference.Vulkan;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>A per-tensor fp8 layer whose <c>.comfy_quant</c> declares <c>full_precision_matrix_mult</c> (MiniMax-H3's <c>mlp.fc2</c>), folded by
/// <see cref="CheckpointConvertUtils.ApplyFp8ScaledDequant"/>, runs the 16-bit cast route on a device with a native fp8 GEMM: with the native
/// route on, its Linear gives the bytes of the native route switched off. An unflagged layer folded beside it is the control and takes the
/// native route. Skipped, never passed, on a device without a native route (SM 8.6 and below), where both layers cast.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class Fp8FullPrecisionRouteTests
{
    private const int Rows = 8, In = 128, Out = 256;

    [CudaNativeFp8Fact]
    public void CudaRunsAFullPrecisionLayerOnTheCastRouteAndAnUnflaggedOneNative()
    {
        using CudaBackend cuda = GpuDevices.OpenCuda();
        Check(cuda, native => cuda.EnableNativeFp8Gemm = native);
    }

    [VulkanNativeFp8Fact]
    public void VulkanRunsAFullPrecisionLayerOnTheCastRouteAndAnUnflaggedOneNative()
    {
        using VulkanBackend vulkan = GpuDevices.OpenVulkan();
        Check(vulkan, native => vulkan.EnableFp8Linear = native);
    }

    private static void Check(IBackend backend, Action<bool> setNative)
    {
        List<Tensor> owned = [];
        using Tensor input = LongCatTestData.Random(new TensorShape(Rows, In), 5);
        try
        {
            Dictionary<string, Tensor> file = new(StringComparer.Ordinal);
            AddFp8Layer(file, owned, "blocks.0.mlp.fc2", 6, """{"format":"float8_e4m3fn","full_precision_matrix_mult":true}""");
            AddFp8Layer(file, owned, "blocks.0.mlp.fc1", 7, """{"format":"float8_e4m3fn"}""");
            // As MiniMax-H3's converter folds it, honouring the declaration.
            Dictionary<string, Tensor> folded = CheckpointConvertUtils.ApplyFp8ScaledDequant(file, honourFp8FullPrecision: true);
            Tensor flagged = folded["blocks.0.mlp.fc2.weight"];
            Tensor unflagged = folded["blocks.0.mlp.fc1.weight"];

            float[] Run(Tensor weight, bool native)
            {
                setNative(native);
                using Tensor output = new(new TensorShape(Rows, Out), DType.F32);
                backend.Linear(output, input, weight, null);
                return output.AsReadOnlySpan<float>().ToArray();
            }

            Assert.Equal(Run(flagged, native: false), Run(flagged, native: true));
            // The control: without the declaration this device does take its native route, so the equality above shows something.
            Assert.NotEqual(Run(unflagged, native: false), Run(unflagged, native: true));
        }
        finally
        {
            foreach (Tensor tensor in owned) tensor.Dispose();
        }
    }

    /// <summary>One fp8 Linear as a ComfyUI fp8 file stores it: the e4m3 weight, its scalar <c>.weight_scale</c> and its <c>.comfy_quant</c>.</summary>
    private static void AddFp8Layer(Dictionary<string, Tensor> file, List<Tensor> owned, string layer, int seed, string json)
    {
        using Tensor source = LongCatTestData.Random(new TensorShape(Out, In), seed, 0.05f);
        Tensor weight = CheckpointConvertUtils.QuantizeF32ToFp8Scaled(source);
        owned.Add(weight);
        Tensor scale = new(new TensorShape(1), DType.F32);
        owned.Add(scale);
        scale.AsSpan<float>()[0] = weight.Fp8ScaleFactor;
        byte[] bytes = Encoding.UTF8.GetBytes(json);
        Tensor blob = new(new TensorShape(bytes.Length), DType.U8);
        owned.Add(blob);
        bytes.CopyTo(blob.AsSpan<byte>());
        file[layer + ".weight"] = weight;
        file[layer + ".weight_scale"] = scale;
        file[layer + ".comfy_quant"] = blob;
    }
}
