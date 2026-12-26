using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Engine.Features;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.Checkpoints;
using Xunit;

namespace HartsyInference.Diffusion.Tests.Parity;

public sealed class Wan21VaeStreamTests
{
    [Fact]
    public void ModelsRequireWeightsBeforeOpeningStreams()
    {
        using CpuBackend backend = new();
        Assert.Throws<InvalidOperationException>(() => new Wan21VaeEncoder().OpenStream(backend));
        Assert.Throws<InvalidOperationException>(() => new Wan21VaeDecoder().OpenStream(backend));
    }

    [Fact]
    public void InvalidChunksAndPreCancellationDoNotAdvanceTheEncoder()
    {
        using CpuBackend backend = new();
        int calls = 0;
        using Wan21VaeStream stream = new(backend, encode: true, (_, _, _) =>
        {
            calls++;
            return new Tensor(new TensorShape([1, 16, 1, 2, 3]), DType.F32);
        });
        using Tensor first = Rgb(1);
        using Tensor next = Rgb(4);
        using Tensor badSize = Rgb(1, width: 23);
        using Tensor changedSize = Rgb(4, width: 32);
        using Tensor wrongType = new(first.Shape, DType.BF16);
        using Tensor wrongBatch = new(new TensorShape([2, 3, 1, 16, 24]), DType.F32);
        using Tensor flat = new(new TensorShape(1), DType.F32);
        Assert.Throws<OperationCanceledException>(() => stream.Push(first, new CancellationToken(true)));
        foreach (Tensor invalid in new[] { next, badSize, wrongType, wrongBatch, flat })
            Assert.Throws<ArgumentException>(() => stream.Push(invalid));
        Assert.Equal(0, calls);

        using Tensor a = stream.Push(first);
        Assert.Throws<ArgumentException>(() => stream.Push(first));
        Assert.Throws<ArgumentException>(() => stream.Push(changedSize));
        using Tensor b = stream.Push(next);
        Assert.Equal(2, calls);
        stream.Dispose();
        Assert.Throws<ObjectDisposedException>(() => stream.Push(next));
        Assert.Equal(96, a.AsSpan<float>().Length);
        Assert.Equal(96, b.AsSpan<float>().Length);
    }

    [Fact]
    public void DecoderRejectsMultipleFramesAndClosesOnFailedForward()
    {
        using CpuBackend backend = new();
        using Wan21VaeStream stream = new(backend, encode: false, (_, _, _) => throw new InvalidOperationException());
        using Tensor multiple = new(new TensorShape([1, 16, 2, 2, 3]), DType.F32);
        using Tensor frame = new(new TensorShape([1, 16, 1, 2, 3]), DType.F32);
        using Tensor rgb = Rgb(1);
        Assert.Throws<ArgumentException>(() => stream.Push(multiple));
        Assert.Throws<ArgumentException>(() => stream.Push(rgb));
        Assert.Throws<InvalidOperationException>(() => stream.Push(frame));
        Assert.Throws<ObjectDisposedException>(() => stream.Push(frame));
    }

    [Fact]
    public void CancellationDuringForwardEndsTheClip()
    {
        using CpuBackend backend = new();
        using CancellationTokenSource stop = new();
        using Wan21VaeStream stream = new(backend, encode: true, (_, _, _) =>
        {
            stop.Cancel();
            return new Tensor(new TensorShape([1, 16, 1, 2, 3]), DType.F32);
        });
        using Tensor first = Rgb(1);
        Assert.Throws<OperationCanceledException>(() => stream.Push(first, stop.Token));
        Assert.Throws<ObjectDisposedException>(() => stream.Push(first));
    }

    [RealWeightsFact("HARTSY_WAN21_VAE")]
    [Trait("Category", "Integration")]
    public void SeparateCallsMatchWholeClipOnReleasedWeights()
    {
        using CpuBackend backend = new();
        (Dictionary<string, Tensor> stored, CheckpointSource source) =
            LanceCheckpointConverter.LoadVae(Environment.GetEnvironmentVariable("HARTSY_WAN21_VAE")!);
        using (source)
        {
            Dictionary<string, Tensor> weights = VaePrecisionHelper.CastVaeWeights(stored, DType.F32);
            try
            {
                Wan21VaeEncoder encoder = new();
                Wan21VaeDecoder decoder = new();
                encoder.LoadWeights(weights);
                decoder.LoadWeights(weights);
                using Tensor clip = Rgb(9);
                Span<float> pixels = clip.AsSpan<float>();
                for (int i = 0; i < pixels.Length; i++)
                    pixels[i] = MathF.Sin(i * 0.03f);
                using Tensor latent = encoder.Encode(backend, clip);
                using Tensor rgb = decoder.Decode(backend, latent);

                using Wan21VaeStream encode = encoder.OpenStream(backend);
                using Wan21VaeStream decode = decoder.OpenStream(backend);
                for (int i = 0; i < 3; i++)
                {
                    int start = i == 0 ? 0 : 1 + (i - 1) * 4;
                    int count = i == 0 ? 1 : 4;
                    using Tensor group = Vae3dLayout.SliceFrames(clip, start, count);
                    using Tensor expectedLatent = Vae3dLayout.SliceFrames(latent, i, 1);
                    using Tensor expectedRgb = Vae3dLayout.SliceFrames(rgb, start, count);
                    using Tensor encoded = encode.Push(group);
                    using Tensor decoded = decode.Push(encoded);
                    AssertClose(expectedLatent, encoded);
                    AssertClose(expectedRgb, decoded);
                }

                using Wan21VaeStream fresh = encoder.OpenStream(backend);
                using Tensor first = Vae3dLayout.SliceFrames(clip, 0, 1);
                using Tensor expected = Vae3dLayout.SliceFrames(latent, 0, 1);
                using Tensor restarted = fresh.Push(first);
                AssertClose(expected, restarted);
            }
            finally
            {
                foreach (Tensor weight in weights.Values) weight.Dispose();
            }
        }
    }

    private static Tensor Rgb(int frames, int width = 24)
        => new(new TensorShape([1, 3, frames, 16, width]), DType.F32);

    private static void AssertClose(Tensor expected, Tensor actual)
    {
        Assert.Equal(expected.Shape, actual.Shape);
        ReadOnlySpan<float> a = expected.AsReadOnlySpan<float>();
        ReadOnlySpan<float> b = actual.AsReadOnlySpan<float>();
        for (int i = 0; i < a.Length; i++)
            Assert.InRange(MathF.Abs(a[i] - b[i]), 0f, 1e-5f);
    }
}
