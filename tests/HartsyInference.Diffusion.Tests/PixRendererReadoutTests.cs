using System.Diagnostics;
using System.Runtime.InteropServices;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Streaming pixel decoder against the released PixRenderer weights and the F32 PyTorch forward.</summary>
public sealed class PixRendererReadoutTests(ITestOutputHelper log)
{
    private const string Weights = "PIXRENDERER_READOUT";
    private const string Reference = "PIXRENDERER_READOUT_REF";

    [Fact]
    public void RefusesMissingAndMisshapedWeights()
    {
        Dictionary<string, Tensor> bad = [];
        Assert.Throws<InvalidDataException>(() => new PixRendererReadout(new CpuBackend(), bad));
        using Tensor wrong = new(new TensorShape(3071), DType.F32);
        bad.Add("norm.weight", wrong);
        Assert.Throws<InvalidDataException>(() => new PixRendererReadout(new CpuBackend(), bad));
    }

    /// <summary>Set PIXRENDERER_READOUT to streaming/readout.safetensors. PIXRENDERER_READOUT_REF is the raw
    /// little-endian F32 array from the pinned PixelReadout.forward on CPU without autocast. Reshape the sequence
    /// below to [1,2,2,3,3072], take the first result, clamp it to [-1,1] and write contiguous [5,3,64,96].</summary>
    [RealWeightsFact(Weights, Reference)]
    public void OneThenFourFramesMatchTorchAndOneBlock()
    {
        using SafeTensorsLoader loader = new();
        loader.Load(Environment.GetEnvironmentVariable(Weights)!);
        Dictionary<string, Tensor> weights = loader.GetAllTensors();
        try
        {
            using Tensor tokens = new(new TensorShape(12, 3072), DType.F32);
            Span<float> values = tokens.AsSpan<float>();
            for (int i = 0; i < values.Length; i++) values[i] = (i * 17 % 503 - 251) / 128f;
            CpuBackend backend = new();
            using PixRendererReadout whole = new(backend, weights);
            Stopwatch timer = Stopwatch.StartNew();
            using Tensor all = whole.Decode(tokens, 2, 2, 3, CancellationToken.None);
            timer.Stop();
            Assert.Equal(new TensorShape(5, 3, 64, 96), all.Shape);
            ReadOnlySpan<float> expected = MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(Environment.GetEnvironmentVariable(Reference)!));
            ReadOnlySpan<float> actual = all.AsReadOnlySpan<float>();
            Assert.Equal(expected.Length, actual.Length);
            float peak = 0;
            double sum = 0;
            for (int i = 0; i < expected.Length; i++)
            {
                float error = Math.Abs(actual[i] - expected[i]);
                sum += error;
                peak = Math.Max(peak, error);
            }
            log.WriteLine($"CPU {timer.Elapsed.TotalMilliseconds:F2} ms, {actual.Length} values, mean error {sum / actual.Length:G6}, max {peak:G6}");
            Assert.InRange(peak, 0, 0.001f);
            Assert.InRange(sum / actual.Length, 0, 0.00005);

            using PixRendererReadout stream = new(backend, weights);
            using Tensor a = tokens.SliceRows(0, 6);
            using Tensor b = tokens.SliceRows(6, 6);
            using Tensor first = stream.Decode(a, 1, 2, 3, CancellationToken.None);
            Assert.Equal(new TensorShape(1, 3, 64, 96), first.Shape);
            Assert.Throws<ArgumentException>(() => stream.Decode(b, 1, 3, 2, CancellationToken.None));
            Assert.Throws<OperationCanceledException>(() => stream.Decode(b, 1, 2, 3, new CancellationToken(true)));
            using Tensor rest = stream.Decode(b, 1, 2, 3, CancellationToken.None);
            Assert.Equal(new TensorShape(4, 3, 64, 96), rest.Shape);
            int size = (int)first.ElementCount;
            Assert.True(actual[..size].SequenceEqual(first.AsReadOnlySpan<float>()));
            Assert.True(actual[size..].SequenceEqual(rest.AsReadOnlySpan<float>()));
        }
        finally
        {
            foreach (Tensor tensor in weights.Values) tensor.Dispose();
        }
    }
}
