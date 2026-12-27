using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;
using static HartsyInference.Diffusion.Tests.Duo.MiniMaxH3DuoForwardTests;

namespace HartsyInference.Diffusion.Tests.Duo;

[Trait("Category", "GpuIntegration")]
public sealed class JitWorldGpuTests(ITestOutputHelper output)
{
    [CudaDeviceFact]
    public void BatchedLabelsMatchIndividualCpuEncodes()
    {
        using IBackend gpu = GpuDevices.OpenCuda();
        using IBackend cpu = new CpuBackend();
        Dictionary<string, Tensor> weights = MiniMaxH3TinyTextEncoder.Weights();
        try
        {
            using MiniMaxH3TextEncoder encoder = MiniMaxH3TinyTextEncoder.Create(weights);
            int[][] labels = [[3, 17], [5, 29, 0, 11], [8], [3, 17]];
            using Tensor batch = encoder.EncodeLabels(gpu, labels);
            List<float> expected = [];
            foreach (int[] ids in labels)
            {
                MiniMaxH3TextEncoding.Encoded item = MiniMaxH3TextEncoding.Build(_ => ids, "label");
                using Tensor separate = encoder.Encode(cpu, item).HiddenStates;
                expected.AddRange(separate.AsReadOnlySpan<float>().ToArray());
            }
            Compare(expected.ToArray(), batch);
        }
        finally
        {
            foreach (Tensor tensor in weights.Values) tensor.Dispose();
        }
    }

    [CudaDeviceFact]
    public void FourStepSamplerMatchesCpuWithIndependentRegions()
    {
        using IBackend gpu = GpuDevices.OpenCuda();
        using IBackend cpu = new CpuBackend();
        JitWorldBlock block = new JitWorldBlock([2, 2, 1], [0, 1, 1, 1, 1],
            [true, true, true, false, false, true, false, false, false, false], 1, true, 2, 2);
        using MiniMaxH3Transformer model = Transformer();
        using Tensor text = MakeTensor(new TensorShape(5, TextDim), Values(31, 5 * TextDim));
        using Tensor audio = MakeTensor(new TensorShape(2, AudioIn), Values(33, 2 * AudioIn));
        using Tensor frame = MakeTensor(new TensorShape(1, VideoIn), Values(34, VideoIn));
        TensorShape shape = new TensorShape(5, VideoIn);
        using Tensor boxes = MakeTensor(shape, Values(32, 5 * VideoIn));
        using Tensor first = MakeTensor(shape, Values(55, 5 * VideoIn));
        using Tensor second = MakeTensor(shape, Values(56, 5 * VideoIn));
        using Tensor third = MakeTensor(shape, Values(57, 5 * VideoIn));
        using Tensor fourth = MakeTensor(shape, Values(58, 5 * VideoIn));
        Tensor[] noise = [first, second, third, fourth];
        using Tensor expected = JitWorldSampler.Sample(cpu, model, block, text, boxes, audio, frame, noise);
        using Tensor actual = JitWorldSampler.Sample(gpu, model, block, text, boxes, audio, frame, noise);
        Compare(expected.AsReadOnlySpan<float>(), actual);
    }

    private void Compare(ReadOnlySpan<float> expected, Tensor result)
    {
        ReadOnlySpan<float> actual = result.AsReadOnlySpan<float>();
        Assert.Equal(expected.Length, actual.Length);
        float worst = 0f;
        for (int i = 0; i < expected.Length; i++)
            worst = MathF.Max(worst, MathF.Abs(actual[i] - expected[i]));
        output.WriteLine($"Maximum CUDA error {worst:E4}");
        Assert.InRange(worst, 0f, 1e-3f);
    }
}
