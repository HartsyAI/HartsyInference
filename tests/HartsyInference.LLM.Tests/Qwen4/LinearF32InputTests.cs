using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.LLM.Tests.Parity;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.Gguf.Codecs;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary><see cref="IBackend.LinearF32Input"/>: a Q8_0 projection of one decode row that reads its input in F32. On CUDA it takes the Q8_0
/// GEMV that decodes the weight in the kernel instead of the dp4a route that rounds the input to Q8_1 first, so it lands within F32 rounding
/// of a double-precision product of the decoded weights, far nearer than the dp4a route; the dp4a setting is left as it was. Elsewhere it is
/// <see cref="IBackend.Linear"/> (on the CPU, of the F32 decode a host stage holds).</summary>
public sealed class LinearF32InputTests
{
    private const int In = 4096, Out = 256;

    [Fact]
    public void OnTheCpu_ItIsTheLinear()
    {
        using CpuBackend cpu = new();
        IBackend backend = cpu;
        (Tensor packed, Tensor input, _) = Operands(new Random(3));
        // The CPU backend takes the F32 decode of a packed weight (a host stage of a GGUF load holds the decode).
        using Tensor weight = GgufDequantizer.Dequantize(packed, DType.F32);
        using (packed)
        using (input)
        {
            using Tensor viaLinear = new(new TensorShape(1, Out), DType.F32);
            using Tensor viaF32Input = new(new TensorShape(1, Out), DType.F32);
            backend.Linear(viaLinear, input, weight, null);
            backend.LinearF32Input(viaF32Input, input, weight);
            Assert.Equal(viaLinear.AsReadOnlySpan<float>().ToArray(), viaF32Input.AsReadOnlySpan<float>().ToArray());
        }
    }

    [CudaFact]
    public void OnCuda_ItReadsTheInputInF32_AndKeepsTheDp4aSetting()
    {
        using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
        IBackend backend = cuda;
        (Tensor weight, Tensor input, double[] reference) = Operands(new Random(5));
        using (weight)
        using (input)
        {
            bool dp4a = cuda.EnableDp4aGemv;
            using Tensor f32Input = new(new TensorShape(1, Out), DType.F32);
            backend.LinearF32Input(f32Input, input, weight);
            Assert.Equal(dp4a, cuda.EnableDp4aGemv);
            cuda.EnableDp4aGemv = true;
            using Tensor q81Input = new(new TensorShape(1, Out), DType.F32);
            try
            {
                backend.Linear(q81Input, input, weight, null);
            }
            finally
            {
                cuda.EnableDp4aGemv = dp4a;
            }
            double scale = reference.Max(Math.Abs), f32Error = Worst(f32Input, reference), q81Error = Worst(q81Input, reference);
            // F32 sums over 4,096 terms of size about the scale / 64: a few ulps of the scale. The Q8_1 rounding of the input is far larger.
            Assert.True(f32Error <= 1e-5 * scale, $"the F32-input GEMV is {f32Error} from the double product (scale {scale})");
            Assert.True(q81Error > 10 * f32Error, $"the dp4a route ({q81Error}) is not farther than the F32-input GEMV ({f32Error})");
        }
    }

    private static double Worst(Tensor got, double[] reference)
    {
        ReadOnlySpan<float> values = got.AsReadOnlySpan<float>();
        double worst = 0;
        for (int i = 0; i < reference.Length; i++) worst = Math.Max(worst, Math.Abs(values[i] - reference[i]));
        return worst;
    }

    /// <summary>A Q8_0 <c>[Out, In]</c> weight, one F32 input row, and their product over the decoded weight in double precision.</summary>
    private static unsafe (Tensor Weight, Tensor Input, double[] Reference) Operands(Random rng)
    {
        float[] w = new float[Out * In], x = new float[In];
        for (int i = 0; i < w.Length; i++) w[i] = (float)(rng.NextDouble() * 2 - 1) * 0.05f;
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
        Tensor weight = new(new TensorShape(Out, In), DType.Q8_0);
        fixed (float* src = w) GgufCodecRegistry.Get(DType.Q8_0).QuantizeFromF32(src, (byte*)weight.DataPointer, w.Length);
        float[] decoded = new float[w.Length];
        fixed (float* dst = decoded) GgufCodecRegistry.Get(DType.Q8_0).DequantizeToF32((byte*)weight.DataPointer, dst, decoded.Length);
        double[] reference = new double[Out];
        for (int o = 0; o < Out; o++)
        {
            double sum = 0;
            for (int i = 0; i < In; i++) sum += (double)decoded[o * In + i] * x[i];
            reference[o] = sum;
        }
        return (weight, HostMath.Tensor(x, 1, In), reference);
    }
}
