using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Vision.Matting.BiRefNet;

namespace HartsyInference.Tests.Shared;

/// <summary>Runs one BiRefNet checkpoint on a backend and measures every stage against the <c>reference.safetensors</c> that
/// <c>tests/python-reference/dump_birefnet_matting.py</c> wrote for the same checkpoint (upstream PyTorch, CPU F32).</summary>
internal static class BiRefNetStageParity
{
    /// <summary>One stage's error (relative RMS and the largest absolute difference) and the seconds since the forward started, without the time spent comparing.</summary>
    internal readonly record struct StageError(string Stage, double RelativeRms, double MaxAbs, double Seconds);

    /// <summary>Every stage error of one run, then the 8-bit matte's.</summary>
    internal sealed record Report(IReadOnlyList<StageError> Stages, double PreprocessMaxAbs, double MatteMaxLevels, int PixelsOffByMoreThanOneLevel, int Pixels,
        IReadOnlyList<double> MatteSeconds);

    /// <summary>Runs the network on the reference's own normalized pixels, then the whole image path on its RGB input, <paramref name="matteRuns"/> times for the clock.</summary>
    internal static Report Run(IBackend backend, string weightsPath, string referencePath, int matteRuns = 1)
    {
        using SafeTensorsLoader checkpoint = new();
        checkpoint.Load(weightsPath);
        using SafeTensorsLoader reference = new();
        reference.Load(referencePath);
        TensorShape networkInput = reference.GetTensor("pixels").Shape;
        int inputHeight = (int)networkInput[2], inputWidth = (int)networkInput[3];
        using BiRefNetMatter matter = new(BiRefNetInputSize.Fixed(inputWidth, inputHeight));
        matter.LoadWeights(BiRefNetCheckpointConverter.Convert(checkpoint.GetAllTensors()));

        List<StageError> stages = [];
        Stopwatch forward = Stopwatch.StartNew();
        void Compare(string stage, Tensor actual)
        {
            _ = actual.AsReadOnlySpan<float>()[0];   // waits for the device before the clock stops
            forward.Stop();
            stages.Add(Measure(stage, actual, reference.GetTensor(stage)) with { Seconds = forward.Elapsed.TotalSeconds });
            forward.Start();
        }
        using (Tensor logits = matter.Logits(backend, reference.GetTensor("pixels"), Compare))
            Compare("logits", logits);

        Tensor input = reference.GetTensor("input_rgb");
        int height = (int)input.Shape[0], width = (int)input.Shape[1];
        byte[] rgb = [.. input.AsReadOnlySpan<float>().ToArray().Select(v => (byte)v)];
        using Tensor pixels = BiRefNetMatter.Preprocess(rgb, width, height, inputWidth, inputHeight);
        double preprocess = Measure("pixels", pixels, reference.GetTensor("pixels")).MaxAbs;

        float[] matte = [];
        List<double> seconds = [];
        for (int run = 0; run < matteRuns; run++)
        {
            Stopwatch clock = Stopwatch.StartNew();
            matte = matter.Matte(backend, rgb, width, height);
            seconds.Add(clock.Elapsed.TotalSeconds);
        }
        ReadOnlySpan<float> expected = reference.GetTensor("mask_u8").AsReadOnlySpan<float>();
        Assert.Equal(expected.Length, matte.Length);
        double worst = 0;
        int off = 0;
        for (int i = 0; i < matte.Length; i++)
        {
            double levels = Math.Abs(Math.Round(matte[i] * 255f) - expected[i]);
            worst = Math.Max(worst, levels);
            if (levels > 1) off++;
        }
        return new Report(stages, preprocess, worst, off, matte.Length, seconds);
    }

    private static StageError Measure(string stage, Tensor actual, Tensor expected)
    {
        Assert.Equal(expected.Shape, actual.Shape);
        ReadOnlySpan<float> a = actual.AsReadOnlySpan<float>(), e = expected.AsReadOnlySpan<float>();
        double difference = 0, norm = 0, max = 0;
        for (int i = 0; i < e.Length; i++)
        {
            double d = a[i] - (double)e[i];
            difference += d * d;
            norm += (double)e[i] * e[i];
            max = Math.Max(max, Math.Abs(d));
        }
        return new StageError(stage, Math.Sqrt(difference) / Math.Max(Math.Sqrt(norm), 1e-12), max, 0);
    }
}
