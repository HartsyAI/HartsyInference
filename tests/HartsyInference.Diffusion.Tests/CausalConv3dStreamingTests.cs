using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Streaming;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>A causal 3-D convolution run a chunk at a time against the whole clip, for both ways of padding the frames before the
/// first: the oldest frame repeated (the LTX and HunyuanVideo-1.5 VAEs) and zeros (the pixel head). With one-frame chunks the second
/// chunk has less history than the kernel reads, which is where the two differ. One clip takes the batched path and two take the
/// per-frame path.</summary>
public sealed class CausalConv3dStreamingTests
{
    private const int Frames = 5;

    [Theory]
    [InlineData(true, 1, 1)]
    [InlineData(true, 1, 2)]
    [InlineData(true, 2, 1)]
    [InlineData(false, 1, 1)]
    [InlineData(false, 1, 2)]
    [InlineData(false, 2, 1)]
    public void ChunksJoinUpToTheWholeClip(bool replicate, int batch, int chunk)
    {
        using CpuBackend backend = new();
        using Tensor weight = IrisZTestData.Random(new Random(3), 4, 2, 3, 3, 3);
        using Tensor bias = IrisZTestData.Random(new Random(4), 4);
        using Tensor clip = IrisZTestData.Random(new Random(5), batch, 2, Frames, 4, 5);
        using CausalConv3d conv = new(weight, bias, padT: 1, padH: 1, padW: 1, replicateFirstPad: replicate);
        using Tensor whole = conv.Forward(backend, clip);
        using CausalStreamCache cache = new(backend, frameAxis: 2);

        for (int first = 0; first < Frames; first += chunk)
        {
            int count = Math.Min(chunk, Frames - first);
            using Tensor part = StreamingTensors.Slice(backend, clip, 2, first, count);
            cache.BeginPass();
            using Tensor actual = conv.ForwardStreaming(backend, part, cache);
            cache.Commit();
            using Tensor expected = StreamingTensors.Slice(backend, whole, 2, first, count);
            Assert.InRange(PixVidReference.RelativeRms(expected.AsReadOnlySpan<float>(), actual.AsReadOnlySpan<float>()), 0, 1e-6);
        }
    }
}
