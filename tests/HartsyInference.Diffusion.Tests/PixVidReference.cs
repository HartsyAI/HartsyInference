using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Memory.Vram.Streaming;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Heads;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Sampling;
using HartsyInference.Diffusion.Utilities;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Runs a PixVid checkpoint on a backend and compares every recorded stage with the tensors
/// <c>tests/python-reference/pixvid/dump_pixvid.py</c> recorded from the unchanged upstream model.</summary>
internal sealed class PixVidReference : IDisposable
{
    private const float SigmaFloor = 0.05f;
    private readonly CheckpointSource _source;
    private readonly SafeTensorsLoader _reference = new();
    private readonly Dictionary<string, Tensor> _weights;

    /// <param name="pool">The release's <c>pool</c>, which multiplies the calibration.</param>
    public PixVidReference(string weightsPath, string referencePath, int pool = 1)
    {
        _source = CheckpointSource.OpenShards(HfCheckpointDirectory.CheckpointFiles(weightsPath));
        _weights = WanVideoCheckpointConverter.Convert(_source.Weights, _source.Header.Metadata).Transformer;
        _reference.Load(referencePath);
        Calibration = new SnrCalibration(pool).Compose(new SnrCalibration(_weights["lift.scale"].AsReadOnlySpan<float>()[0]));
        Config = WanConfigDetector.Detect(_weights);
    }

    public static string FixtureDirectory => Path.Combine(AppContext.BaseDirectory, "Fixtures", "PixVid");

    public SnrCalibration Calibration { get; }

    public WanVideoConfig Config { get; }

    public IReadOnlyDictionary<string, Tensor> Weights => _weights;

    public static PixVidReference Tiny() =>
        new(Path.Combine(FixtureDirectory, "weights.safetensors"), Path.Combine(FixtureDirectory, "reference.safetensors"));

    public Tensor Get(string name) => _reference.GetTensor(name);

    /// <summary>The relative RMS error of each stage for one recorded run, from a forward that dumps its stages. Dumping turns off a
    /// shortcut of the Wan block, so a second forward without it, the one a generation runs, gives <c>plain.x0</c> and, when every
    /// frame has the same timestep, the velocity (<c>v</c>) the sampler takes from it.</summary>
    /// <param name="prefix">The run's prefix in the reference file, without the dot.</param>
    /// <param name="input">The name of the noisy sample, <c>[1, T, C, H, W]</c>.</param>
    /// <param name="timesteps">Upstream's timesteps (0 to 1000): one for the clip, or one per frame.</param>
    public Dictionary<string, double> Compare(IBackend backend, string prefix, string input, float[] timesteps, int framesPerChunk = 0)
    {
        string dumpDir = Path.Combine(Path.GetTempPath(), $"hartsy-pixvid-{Guid.NewGuid():N}");
        using Tensor sample = Get(input);
        using Tensor text = TextRows();
        using Tensor modelInput = ModelInput(sample, timesteps);
        Dictionary<string, double> errors = [];
        try
        {
            Tensor x0;
            using (KnobProfile.Create("pixvid-layer-diff").With(EngineKnobs.WanDebugDir, dumpDir).Push())
                x0 = Forward(backend, modelInput, text, timesteps, framesPerChunk);
            using (x0)
            {
                // A chunked head dumps its last chunk only, so its inner stages have nothing to compare with.
                AddStages(errors, prefix, dumpDir, (int)sample.Shape[1], headStages: framesPerChunk == 0);
                errors["x0"] = RelativeRms(Read($"{prefix}.x0"), FramesFirst(x0));
            }
            Assert.False(WanVideoDebugDump.Enabled, "stage dumps are still on, so this would not be the path a generation runs");
            Tensor plain = Forward(backend, modelInput, text, timesteps, framesPerChunk);
            errors["plain.x0"] = RelativeRms(Read($"{prefix}.x0"), FramesFirst(plain));
            if (timesteps.Distinct().Count() == 1) errors["v"] = RelativeRms(Read($"{prefix}.v"), Velocity(backend, sample, plain, timesteps[0] / 1000f));
            else plain.Dispose();
        }
        finally
        {
            if (Directory.Exists(dumpDir)) Directory.Delete(dumpDir, recursive: true);
        }
        return errors;
    }

    /// <summary>The velocity the engine's sampler takes from a clean-frame prediction, in upstream's axis order. Disposes the prediction.</summary>
    /// <param name="x0"><c>[1, C, T, H, W]</c>.</param>
    public float[] Velocity(IBackend backend, Tensor sample, Tensor x0, float sigma, X0FlowPredictor.GuidedX0Transform? transform = null)
    {
        using Tensor x = ChannelFirst(sample);
        X0FlowPredictor predictor = new(backend, (_, _, _) => (x0, null), guidanceScale: 1f, SigmaFloor, guidedX0Transform: transform);
        DenoisePrediction prediction = predictor.Predict(x, sigma, 0);
        using (prediction.Cond) return FramesFirst(prediction.Cond);
    }

    /// <summary>The model's clean-frame prediction <c>[1, C, T, H, W]</c>, with the weights placed as a generation places them: all on the device, or
    /// the blocks that do not fit streamed.</summary>
    public Tensor Forward(IBackend backend, Tensor modelInput, Tensor text, float[] timesteps, int framesPerChunk)
    {
        using ConvPixelHead head = new(Config.InnerDim, ConvPixelHeadWeights.FromCheckpoint(_weights)) { FramesPerChunk = framesPerChunk };
        using WanVideoTransformer transformer = new(Config) { OutputHead = head };
        transformer.LoadWeights(_weights);
        List<Tensor> loaded = [.. transformer.EnumerateWeights()];
        DenoiserPlacement placement = new(backend, transformer, transformer.EnumerateWeights, "PixVid reference");
        int height = (int)(modelInput.Shape[3] / Config.PatchSize.H), width = (int)(modelInput.Shape[4] / Config.PatchSize.W), frames = (int)modelInput.Shape[2];
        BlockStreamingScope placed = placement.Open((2L << 30) + head.WorkspaceBytes(height, width, frames), (long)frames * height * width);
        try
        {
            Tensor output = transformer.Forward(backend, modelInput, text, [.. timesteps.Select(t => Calibration.Sigma(t / 1000f) * 1000f)]);
            _ = output.AsReadOnlySpan<float>();
            return output;
        }
        finally
        {
            placement.Close(placed, failed: true);
            // A convolution may have moved to its per-tap slices during the forward.
            backend.FreeWeights([.. loaded.Union(transformer.EnumerateWeights())]);
        }
    }

    /// <summary>Upstream's noisy sample <c>[1, T, C, H, W]</c> as the model sees it: channel first, scaled by each frame's calibration.</summary>
    public Tensor ModelInput(Tensor sample, float[] timesteps) =>
        ChannelFirst(sample, frame => Calibration.InputScale(timesteps[timesteps.Length == 1 ? 0 : frame] / 1000f));

    /// <summary>Upstream's <c>[1, T, C, H, W]</c> as the engine's <c>[1, C, T, H, W]</c>.</summary>
    public static Tensor ChannelFirst(Tensor sample) => ChannelFirst(sample, _ => 1f);

    // [1, T, C, H, W] -> [1, C, T, H, W], each frame times its scale.
    private static Tensor ChannelFirst(Tensor sample, Func<int, float> frameScale)
    {
        (int frames, int channels, int plane) = Layout(sample);
        Tensor input = new(new TensorShape([1L, channels, frames, sample.Shape[3], sample.Shape[4]]), DType.F32);
        ReadOnlySpan<float> from = sample.AsReadOnlySpan<float>();
        Span<float> to = input.AsSpan<float>();
        for (int t = 0; t < frames; t++)
        {
            float scale = frameScale(t);
            for (int c = 0; c < channels; c++)
                for (int i = 0; i < plane; i++) to[(c * frames + t) * plane + i] = from[(t * channels + c) * plane + i] * scale;
        }
        return input;
    }

    public Tensor TextRows()
    {
        using Tensor batched = Get("text");
        Tensor rows = new(new TensorShape(batched.Shape[1], batched.Shape[2]), DType.F32);
        batched.AsReadOnlySpan<float>().CopyTo(rows.AsSpan<float>());
        return rows;
    }

    public static double RelativeRms(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual)
    {
        if (expected.Length != actual.Length) throw new ArgumentException($"{actual.Length} values against {expected.Length} in the reference.");
        double error = 0, power = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double delta = (double)actual[i] - expected[i];
            error += delta * delta;
            power += (double)expected[i] * expected[i];
        }
        return Math.Sqrt(error / power);
    }

    public void Dispose()
    {
        _reference.Dispose();
        _source.Dispose();
    }

    private static (int Frames, int Channels, int Plane) Layout(Tensor sample) =>
        ((int)sample.Shape[1], (int)sample.Shape[2], (int)(sample.Shape[3] * sample.Shape[4]));

    private float[] Read(string name)
    {
        using Tensor tensor = Get(name);
        return tensor.AsReadOnlySpan<float>().ToArray();
    }

    // [1, C, T, H, W] -> upstream's [1, T, C, H, W].
    private static float[] FramesFirst(Tensor channelFirst)
    {
        int channels = (int)channelFirst.Shape[1], frames = (int)channelFirst.Shape[2], plane = (int)(channelFirst.Shape[3] * channelFirst.Shape[4]);
        ReadOnlySpan<float> from = channelFirst.AsReadOnlySpan<float>();
        float[] to = new float[from.Length];
        for (int t = 0; t < frames; t++)
            for (int c = 0; c < channels; c++)
                from.Slice((c * frames + t) * plane, plane).CopyTo(to.AsSpan((t * channels + c) * plane, plane));
        return to;
    }

    private void AddStages(Dictionary<string, double> errors, string prefix, string dumpDir, int frames, bool headStages)
    {
        errors["patch"] = RelativeRms(TokensFirst($"{prefix}.patch"), ReadDump(dumpDir, "patch_embed"));
        errors["time"] = RelativeRms(Read($"{prefix}.time"), PerFrame(ReadDump(dumpDir, "cond_temb"), frames, Config.InnerDim));
        errors["modulation"] = RelativeRms(Read($"{prefix}.modulation"),
            PerFrame(ReadDump(dumpDir, "cond_timestepProj"), frames, 6 * Config.InnerDim));
        for (int i = 0; i < Config.NumLayers; i++)
            errors[$"block.{i}"] = RelativeRms(Read($"{prefix}.block.{i}"), ReadDump(dumpDir, $"blocks_{i}"));
        if (!headStages) return;
        errors["head.bottleneck"] = RelativeRms(Read($"{prefix}.head.bottleneck"), ReadDump(dumpDir, "head_bottleneck"));
        for (int i = 0; File.Exists(DumpPath(dumpDir, $"head_up_{i}")); i++)
        {
            errors[$"head.up.{i}"] = RelativeRms(Read($"{prefix}.head.up.{i}"), ReadDump(dumpDir, $"head_up_{i}"));
            errors[$"head.conv.{i}"] = RelativeRms(Read($"{prefix}.head.conv.{i}"), ReadDump(dumpDir, $"head_conv_{i}"));
        }
    }

    // [1, D, T, h, w] -> [T·h·w, D], the engine's token order.
    private float[] TokensFirst(string name)
    {
        using Tensor tensor = Get(name);
        int dim = (int)tensor.Shape[1], tokens = (int)(tensor.Shape.ElementCount / dim);
        ReadOnlySpan<float> from = tensor.AsReadOnlySpan<float>();
        float[] rows = new float[from.Length];
        for (int d = 0; d < dim; d++)
            for (int s = 0; s < tokens; s++) rows[s * dim + d] = from[d * tokens + s];
        return rows;
    }

    private static float[] PerFrame(float[] values, int frames, int width)
    {
        if (values.Length == frames * width) return values;
        float[] repeated = new float[frames * width];
        for (int t = 0; t < frames; t++) values.CopyTo(repeated, t * width);
        return repeated;
    }

    private static string DumpPath(string dir, string name) => Path.Combine(dir, "layers", $"{name}.bin");

    private static float[] ReadDump(string dir, string name)
    {
        byte[] bytes = File.ReadAllBytes(DumpPath(dir, name));
        float[] values = new float[bytes.Length / sizeof(float)];
        Buffer.BlockCopy(bytes, 0, values, 0, bytes.Length);
        return values;
    }
}
