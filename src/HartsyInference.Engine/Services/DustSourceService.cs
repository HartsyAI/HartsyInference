using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Requests;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Multimodal;
using HartsyInference.LLM.Sampling;
using HartsyInference.LLM.Ssm;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Services;

/// <summary>Local Dust Research v1 source generation. Returns untrusted Sand3D text, never a mesh or executable action.</summary>
/// <remarks>Use the original noncommercial checkpoint with a dedicated backend. The service owns the model
/// and borrows the backend exclusively during each call. Check StoppedOnToken before saving a complete program.</remarks>
public sealed class DustSourceService : IDisposable
{
    internal const string SystemPrompt = "You are a Sandflow 3D model.";
    internal const string Header = """{"task":"generate","lang":"sand3d","version":"1.x.x","form":"parts","joints":false}""";
    private const int Context = 16384;
    private readonly ShardedSafeTensorSet _weights;
    private readonly Qwen35Model _model;
    private readonly Qwen35VisionTower _vision;
    private readonly ILlmTokenizer _tokenizer;
    private readonly IChatTemplate _template;
    private readonly VisionPlaceholderPrompt _markers;
    private int _active;

    /// <summary>Load an original single-file Dust 2B snapshot with local tokenizer, template and configuration.</summary>
    public DustSourceService(string directory)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(directory);
        string path = Path.Combine(directory, "config.json");
        Qwen35HfConfig config = Qwen35HfConfig.FromJson(File.ReadAllText(path));
        (string? bos, string? eos) = HfChatAssets.SpecialTokenLiterals(directory);
        (_tokenizer, _template) = HfChatAssets.Load(directory, HfStopIds.Read(directory, null), bos, eos, hfWhitespace: true);
        _markers = new VisionPlaceholderPrompt(_tokenizer);
        _weights = ShardedSafeTensorSet.OpenFiles([Path.Combine(directory, "model.safetensors")]);
        try
        {
            Dictionary<string, Tensor> tensors = _weights.Inventory.Keys.ToDictionary(k => k, k => _weights.GetTensor(k));
            _model = Qwen35Model.FromHuggingFace(tensors, config, Context, Qwen35HfConfig.LanguageModelPrefix(tensors));
            _vision = Qwen35VisionTower.Resolve(tensors, null, path, "Dust")
                ?? throw new InvalidDataException("The Dust checkpoint is missing its vision tower.");
        }
        catch
        {
            _model?.Dispose();
            _weights.Dispose();
            throw;
        }
    }

    /// <summary>Generate editable source from a description or one to four views of the same object.</summary>
    public VisionGeneration Generate(IBackend backend, string? description = null, IReadOnlyList<ImageData>? views = null,
        int maxTokens = 4096, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(backend);
        cancel.ThrowIfCancellationRequested();
        Validate(description, views, maxTokens);
        int state = Interlocked.CompareExchange(ref _active, 1, 0);
        ObjectDisposedException.ThrowIf(state == 2, this);
        if (state != 0)
            throw new InvalidOperationException("A Dust generation is already in progress.");

        List<Tensor> images = [];
        List<MRopeImageGrid> grids = [];
        try
        {
            double visionMs = 0;
            if (views is { Count: > 0 })
            {
                long start = Stopwatch.GetTimestamp();
                EncodeViews(backend, views, images, grids, cancel);
                visionMs = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            }
            int[] ids = PromptIds(_tokenizer, _template, description, [.. grids.Select(grid => grid.Tokens)]);
            if (ids.Length > Context - maxTokens)
                throw new ArgumentException("The Dust prompt and response budget exceed the context window.");
            cancel.ThrowIfCancellationRequested();
            SamplerChain greedy = SamplerChain.FromSteps([], greedy: true, seed: 0);
            try
            {
                backend.PreloadWeights(_model.EnumerateWeights());
                cancel.ThrowIfCancellationRequested();
                VisionGeneration output = Qwen35VlGenerator.Generate(_model, _tokenizer, backend, ids, _markers.ImagePadId,
                    images, [.. grids], maxTokens, greedy, cancel);
                return output with { PrefillMilliseconds = output.PrefillMilliseconds + visionMs };
            }
            finally
            {
                _model.ResetState();
                backend.FreeWeights(_model.EnumerateWeights());
                backend.FreeActivations();
            }
        }
        finally
        {
            foreach (Tensor image in images)
                image.Dispose();
            Volatile.Write(ref _active, 0);
        }
    }

    internal static void Validate(string? description, IReadOnlyList<ImageData>? views, int maxTokens)
    {
        if (maxTokens is < 1 or > 15000)
            throw new ArgumentOutOfRangeException(nameof(maxTokens));
        if (views is { Count: > 4 } || (views is { Count: > 0 }) != string.IsNullOrWhiteSpace(description))
            throw new ArgumentException("Supply either a description or one to four views.");
        if (description is { Length: > Context } || description?.Contains("<|", StringComparison.Ordinal) == true)
            throw new ArgumentException("Use a plain description without control markers.", nameof(description));
        if (views is null)
            return;
        foreach (ImageData view in views)
        {
            if (view is null || view.Width < 1 || view.Height < 1 || (long)view.Width * view.Height > int.MaxValue / 3 ||
                view.Rgb is null || view.Rgb.Length != view.Width * view.Height * 3 || view.Alpha is not null && !view.HasAlpha)
                throw new ArgumentException("Expected RGB24 with an optional matching alpha plane.", nameof(views));
        }
    }

    internal static int[] PromptIds(ILlmTokenizer tokenizer, IChatTemplate template, string? description, int[] counts)
    {
        // The snapshot's template escapes control tokens in user content. Insert the trusted image blocks
        // immediately before the user turn ends, retaining its exact header, blank line and assistant prefix.
        const string sentinel = "DUST_IMAGE_INPUT";
        string input = Header + "\n\n" + (counts.Length == 0 ? description : sentinel);
        int[] ids = template.Encode(tokenizer, [ChatMessage.System(SystemPrompt), ChatMessage.User(input)],
            addGenerationPrompt: true, enableThinking: false);
        if (counts.Length == 0)
            return ids;
        int[] marker = tokenizer.Encode(sentinel, addSpecial: false);
        int start = ids.AsSpan().LastIndexOf(marker);
        if (marker.Length == 0 || start < 0)
            throw new InvalidDataException("The Dust template dropped the image marker.");
        VisionPlaceholderPrompt placeholders = new(tokenizer);
        string blocks = string.Join("\n", counts.Select(n => placeholders.Render([n], labelFormat: null)));
        int[] images = tokenizer.Encode(blocks, addSpecial: true);
        return [.. ids.AsSpan(0, start), .. images, .. ids.AsSpan(start + marker.Length)];
    }

    internal static ImageData Prepare(ImageData image)
    {
        (int width, int height) = Qwen35VisionTower.FitReference(image.Width, image.Height, 512 * 512);
        if (image.Alpha is { } alpha)
        {
            byte[] white = new byte[image.Rgb.Length];
            Array.Fill(white, byte.MaxValue);
            image = FeatureImaging.CompositeRgb24(image with { Rgb = white, Alpha = null }, image, alpha, 0, 0);
        }
        return FeatureImaging.ResizeRgb24LanczosPil(image, width, height);
    }

    private void EncodeViews(IBackend backend, IReadOnlyList<ImageData> views, List<Tensor> tokens,
        List<MRopeImageGrid> grids, CancellationToken cancel)
    {
        try
        {
            backend.PreloadWeights(_vision.Encoder.EnumerateWeights());
            foreach (ImageData view in views)
            {
                cancel.ThrowIfCancellationRequested();
                ImageData sized = Prepare(view);
                using Tensor image = FeatureImaging.RgbToTensorZeroOne(sized.Rgb, sized.Width, sized.Height);
                using Tensor rgb = image.Reshape(new TensorShape(3, sized.Height, sized.Width));
                (Tensor encoded, MRopeImageGrid grid) = _vision.EncodeImage(backend, rgb);
                tokens.Add(encoded);
                grids.Add(grid);
            }
            backend.Sync();
            foreach (Tensor tensor in tokens)
                _ = tensor.AsReadOnlySpan<float>()[0];
        }
        finally
        {
            backend.FreeWeights(_vision.Encoder.EnumerateWeights());
            backend.FreeActivations();
        }
    }

    /// <summary>Release model state and the mapped snapshot when no generation is active.</summary>
    public void Dispose()
    {
        int state = Interlocked.CompareExchange(ref _active, 2, 0);
        if (state == 1)
            throw new InvalidOperationException("Cannot dispose a running Dust service.");
        if (state == 0)
        {
            _vision.Dispose();
            _model.Dispose();
            _weights.Dispose();
        }
    }
}
