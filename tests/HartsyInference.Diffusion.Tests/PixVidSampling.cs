using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Heads;
using HartsyInference.Diffusion.Requests;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Video;
using HartsyInference.Video.Pipelines;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Samples the tiny PixVid model with the pipeline a generation uses, from the noise and text features
/// <c>tests/python-reference/pixvid/dump_sampling.py tiny</c> recorded, and compares with upstream's sample after every step.</summary>
internal static class PixVidSampling
{
    /// <summary>Upstream's two recorded runs: the released shift, and an unshifted schedule whose last σ is under the 0.05 floor.</summary>
    public static (string Name, int Steps, float Shift)[] Runs { get; } = [("released", 12, 15f), ("floor", 24, 1f)];

    /// <summary>The relative RMS error after each step, then of the final clip from a second run whose sample is never read in between
    /// (<c>unread</c>), and the largest difference of an RGB byte (<c>rgb</c>).</summary>
    public static Dictionary<string, double> Compare(IBackend backend, (string Name, int Steps, float Shift) run)
    {
        using PixVidReference reference = new(Path.Combine(PixVidReference.FixtureDirectory, "weights.safetensors"),
            Path.Combine(PixVidReference.FixtureDirectory, "sampling.safetensors"));
        using ConvPixelHead head = new(reference.Config.InnerDim, ConvPixelHeadWeights.FromCheckpoint(reference.Weights));
        using WanVideoTransformer transformer = new(reference.Config) { OutputHead = head };
        transformer.LoadWeights(reference.Weights);
        using Tensor text = reference.Get("text"), noise = reference.Get("noise");
        using Tensor prompt = Rows(text, 0), negative = Rows(text, 1);
        int frames = (int)noise.Shape[1], height = (int)noise.Shape[3], width = (int)noise.Shape[4];
        PixVidRelease release = new("tiny", run.Shift, 0.05f, width, height, frames);
        using PixelVideoPipeline pipeline = new(backend, transformer, reference.Config, PixVidRecipe.ConfigFor(release, reference.Weights));
        Dictionary<string, double> errors = [];

        using (Tensor final = pipeline.Denoise(prompt, negative, Request(), null, default, (step, sample) => Record($"step.{step + 1}", sample)))
            Record("final", final);
        using (Tensor final = pipeline.Denoise(prompt, negative, Request(), null, default))
            errors["unread"] = Error($"{run.Name}.final", final);
        errors["rgb"] = LargestByteDifference(pipeline.Generate(prompt, negative, Request()));
        return errors;

        // The pipeline takes the noise over, so each run gets its own.
        VideoGenerationRequest Request() => new()
        {
            Prompt = "", Steps = run.Steps, CfgScale = 4f, Width = width, Height = height, NumFrames = frames, InitialNoise = PixVidReference.ChannelFirst(noise),
        };

        void Record(string name, Tensor sample)
        {
            if (name != $"step.{run.Steps}") errors[name] = Error($"{run.Name}.{name}", sample);
        }

        double Error(string name, Tensor sample)
        {
            using Tensor expected = reference.Get(name), channelFirst = PixVidReference.ChannelFirst(expected);
            return PixVidReference.RelativeRms(channelFirst.AsReadOnlySpan<float>(), sample.AsReadOnlySpan<float>());
        }

        double LargestByteDifference(byte[][] clip)
        {
            using Tensor expected = reference.Get($"{run.Name}.rgb");
            ReadOnlySpan<float> bytes = expected.AsReadOnlySpan<float>();
            int plane = height * width, largest = 0;
            for (int f = 0; f < frames; f++)
                for (int c = 0; c < 3; c++)
                    for (int i = 0; i < plane; i++) largest = Math.Max(largest, Math.Abs(clip[f][3 * i + c] - (int)bytes[(3 * f + c) * plane + i]));
            return largest;
        }
    }

    private static Tensor Rows(Tensor batch, int index)
    {
        int rows = (int)batch.Shape[1], width = (int)batch.Shape[2];
        Tensor one = new(new TensorShape(rows, width), DType.F32);
        batch.AsReadOnlySpan<float>().Slice(index * rows * width, rows * width).CopyTo(one.AsSpan<float>());
        return one;
    }
}
