using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Imaging;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.LLM.Models.Dexter1;
using HartsyInference.LLM.Ssm;
using HartsyInference.ModelAssets.Checkpoints;

namespace HartsyInference.Engine.Features;

/// <summary>A Dexter-1 checkpoint opened for inference: the vision tower, the language trunk and the heads, with the image preparation that
/// feeds the tower. It turns a prefix layout plus the frame, the crop and the cursor history into the final hidden states and the pointer,
/// status and gesture scores. It only reads the screen's pixels it is handed and returns numbers; it never touches a screen, a mouse or a
/// keyboard.</summary>
public sealed class DexterModel : IDisposable
{
    private const string TowerPrefix = "model.vlm_with_expert.vlm.model.visual.";

    private readonly CheckpointSource _source;
    private readonly Qwen35VisionTower _tower;
    private readonly Qwen3VlImageProcessor _images;
    private int _disposed;

    private DexterModel(CheckpointSource source, DexterConfig config, DexterVisionSettings vision, Qwen35VisionTower tower, DexterTrunk trunk,
        DexterHeads heads, Qwen3VlImageProcessor images)
    {
        _source = source;
        Config = config;
        Vision = vision;
        _tower = tower;
        Trunk = trunk;
        Heads = heads;
        _images = images;
    }

    /// <summary>The checkpoint's step and layout settings.</summary>
    public DexterConfig Config { get; }

    /// <summary>The checkpoint's image settings.</summary>
    public DexterVisionSettings Vision { get; }

    /// <summary>The language trunk.</summary>
    public DexterTrunk Trunk { get; }

    /// <summary>The pointer, status and gesture heads.</summary>
    public DexterHeads Heads { get; }

    /// <summary>Pixels per merged vision token along a side (patch size times merge size).</summary>
    public int TokenSide => _tower.Config.PatchSize * _tower.Config.SpatialMergeSize;

    /// <summary>Opens the checkpoint folder: <c>pretrained_model/</c> (<c>config.json</c>, the weights) beside <c>processor/</c>
    /// (<c>config.json</c>, <c>preprocessor_config.json</c>).</summary>
    /// <param name="maxPrefixLength">Longest prefix to make room for.</param>
    /// <exception cref="FileNotFoundException">A file of the checkpoint is missing.</exception>
    /// <exception cref="InvalidDataException">A file does not hold what a Dexter-1 checkpoint holds.</exception>
    public static DexterModel Load(string folder, int maxPrefixLength = 8192)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(folder);
        string model = Path.Combine(folder, "pretrained_model"), processor = Path.Combine(folder, "processor");
        string configText = ReadRequired(Path.Combine(model, "config.json"));
        string visionConfigText = ReadRequired(Path.Combine(processor, "config.json"));
        string preprocessorText = ReadRequired(Path.Combine(processor, "preprocessor_config.json"));
        DexterVisionSettings vision = DexterVisionSettings.FromJson(configText);
        (float[] mean, float[] std, long minPixels, long maxPixels) = ReadPreprocessor(preprocessorText);
        long frameLimit = Math.Min(maxPixels, vision.MaxImagePixels);
        if (frameLimit < minPixels)
        {
            throw new InvalidDataException(
                $"The checkpoint's max_image_pixels ({vision.MaxImagePixels}) and the processor's pixel range ({minPixels} to {maxPixels}) " +
                "contradict each other: the frame limit is below the minimum.");
        }
        DexterConfig config = DexterConfig.FromJson(configText);
        string weightsPath = Path.Combine(model, "model.safetensors");
        if (!File.Exists(weightsPath))
        {
            throw new FileNotFoundException($"The Dexter checkpoint has no '{weightsPath}'.", weightsPath);
        }
        CheckpointSource source = CheckpointSource.OpenShards([weightsPath]);
        Qwen35VisionTower? tower = null;
        DexterTrunk? trunk = null;
        DexterHeads? heads = null;
        try
        {
            tower = Qwen35VisionTower.FromWeights(source.Weights, TowerPrefix, visionConfigText);
            Qwen35HfConfig text = Qwen35HfConfig.FromJson(visionConfigText);
            trunk = DexterTrunk.FromWeights(source.Weights, text, maxPrefixLength);
            heads = new DexterHeads(config, text.HiddenSize, source.Weights);
            // The frame is capped at the checkpoint's own pixel limit, inside the processor's range; every resize is antialiased, as upstream's is.
            Qwen3VlImageProcessor images = new(tower.Config, checked((int)minPixels), checked((int)frameLimit),
                maxSideLength: 0, mean, std, resample: VisionResample.BilinearAntialias);
            return new DexterModel(source, config, vision, tower, trunk, heads, images);
        }
        catch
        {
            heads?.Dispose();
            trunk?.Dispose();
            tower?.Dispose();
            source.Dispose();
            throw;
        }
    }

    /// <summary>The size a frame of <paramref name="height"/> x <paramref name="width"/> is resized to before the tower reads it.</summary>
    public (int Height, int Width) FrameSize(int height, int width) => _images.SmartResize(height, width);

    /// <summary>The tower's tokens for a frame (<paramref name="rgb"/> is <c>[3, height, width]</c> F32 in [0, 1], planar): row-major over the
    /// merged grid, <c>[rows * cols, hidden]</c>.</summary>
    public (float[] Tokens, int Rows, int Cols) EncodeFrame(IBackend backend, ReadOnlySpan<float> rgb, int height, int width)
    {
        (int h, int w) = FrameSize(height, width);
        return Encode(backend, rgb, height, width, h, w);
    }

    /// <summary>The tower's tokens for the zoomed crop (<paramref name="rgb"/> is <c>[3, height, width]</c>), rendered at the checkpoint's
    /// crop size.</summary>
    public (float[] Tokens, int Rows, int Cols) EncodeCrop(IBackend backend, ReadOnlySpan<float> rgb, int height, int width) =>
        Encode(backend, rgb, height, width, Vision.FoveaRenderPixels, Vision.FoveaRenderPixels);

    /// <summary>The final hidden states of every slot of <paramref name="layout"/>, <c>[1, layout.Length, hidden]</c>, owned by the caller.</summary>
    /// <param name="frameTokens">From <see cref="EncodeFrame"/>.</param>
    /// <param name="foveaTokens">From <see cref="EncodeCrop"/>.</param>
    /// <param name="encodedState">The history rows as the state projection takes them, <c>[rows, 5]</c>.</param>
    public Tensor Hidden(IBackend backend, DexterPrefixLayout layout, ReadOnlySpan<float> frameTokens, ReadOnlySpan<float> foveaTokens,
        ReadOnlySpan<float> encodedState)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(layout);
        float[] text = Trunk.EmbedText(layout.TextIds);
        using Tensor state = Heads.ProjectState(backend, encodedState);
        backend.Sync();
        using Tensor embeddings = DexterPrefixEmbedding.Gather(layout, Trunk.Hidden, text, state.AsReadOnlySpan<float>(), frameTokens, foveaTokens,
            Heads.HeadTokens.AsReadOnlySpan<float>());
        return Trunk.Run(backend, embeddings, layout);
    }

    /// <summary>The pointer, status and gesture scores for <paramref name="layout"/>.</summary>
    public DexterHeadReadout Read(IBackend backend, DexterPrefixLayout layout, ReadOnlySpan<float> frameTokens, ReadOnlySpan<float> foveaTokens,
        ReadOnlySpan<float> encodedState)
    {
        using Tensor hidden = Hidden(backend, layout, frameTokens, foveaTokens, encodedState);
        return Heads.Read(backend, hidden, layout);
    }

    private (float[] Tokens, int Rows, int Cols) Encode(IBackend backend, ReadOnlySpan<float> rgb, int srcHeight, int srcWidth, int height,
        int width)
    {
        ArgumentNullException.ThrowIfNull(backend);
        if (srcHeight < 1 || srcWidth < 1 || rgb.Length != 3 * srcHeight * srcWidth)
        {
            throw new ArgumentException(
                $"A [3, {srcHeight}, {srcWidth}] image holds {3L * srcHeight * srcWidth} values, got {rgb.Length}.", nameof(rgb));
        }
        Qwen3VlVisionConfig tower = _tower.Config;
        using Tensor image = new(new TensorShape(3, srcHeight, srcWidth), DType.F32);
        rgb.CopyTo(image.AsSpan<float>());
        // A still image fills the temporal patch with itself.
        Tensor[] frames = new Tensor[tower.TemporalPatchSize];
        Array.Fill(frames, image);
        (Tensor pixels, _, _, _) = _images.Preprocess(frames, height, width);
        using Tensor pixelValues = pixels;
        backend.PreloadWeights(_tower.Encoder.EnumerateWeights());
        try
        {
            Qwen3VlVisionEncoder.VisionOutput output = _tower.Encoder.Forward(
                backend, pixelValues, 1, height / tower.PatchSize, width / tower.PatchSize);
            foreach (Tensor tap in output.DeepstackFeatures)
            {
                tap?.Dispose();
            }
            using Tensor merged = output.MergedTokens;
            backend.Sync();
            return (merged.AsReadOnlySpan<float>().ToArray(), height / TokenSide, width / TokenSide);
        }
        finally
        {
            backend.FreeWeights(_tower.Encoder.EnumerateWeights());
        }
    }

    private static string ReadRequired(string path) =>
        File.Exists(path) ? File.ReadAllText(path) : throw new FileNotFoundException($"The Dexter checkpoint has no '{path}'.", path);

    private static (float[] Mean, float[] Std, long MinPixels, long MaxPixels) ReadPreprocessor(string json)
    {
        using JsonDocument document = JsonDocument.Parse(json);
        JsonElement root = document.RootElement;
        float[] mean = Triple(root, "image_mean"), std = Triple(root, "image_std");
        if (!root.TryGetProperty("size", out JsonElement size) || !size.TryGetProperty("shortest_edge", out JsonElement shortest)
            || !size.TryGetProperty("longest_edge", out JsonElement longest) || !shortest.TryGetInt64(out long minPixels)
            || !longest.TryGetInt64(out long maxPixels) || minPixels < 1 || maxPixels < minPixels)
        {
            throw new InvalidDataException("The processor config has no usable size.shortest_edge and size.longest_edge.");
        }
        foreach (float value in std)
        {
            if (!(value > 0f))
            {
                throw new InvalidDataException("The processor's image_std must be positive.");
            }
        }
        return (mean, std, minPixels, maxPixels);
    }

    private static float[] Triple(JsonElement root, string name)
    {
        if (!root.TryGetProperty(name, out JsonElement array) || array.ValueKind != JsonValueKind.Array || array.GetArrayLength() != 3)
        {
            throw new InvalidDataException($"The processor config's '{name}' must hold three numbers.");
        }
        float[] values = new float[3];
        int at = 0;
        foreach (JsonElement item in array.EnumerateArray())
        {
            values[at++] = item.ValueKind == JsonValueKind.Number
                ? item.GetSingle()
                : throw new InvalidDataException($"'{name}' holds a non-number.");
        }
        return values;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
        {
            return;
        }
        Heads.Dispose();
        Trunk.Dispose();
        _tower.Dispose();
        _source.Dispose();
    }
}
