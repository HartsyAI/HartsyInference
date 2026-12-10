using System.Diagnostics;
using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Requests;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Multimodal;
using HartsyInference.LLM.Sampling;
using HartsyInference.LLM.Ssm;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Features;

/// <summary>FLUX.3 Klein's prompt upsampler (<c>black-forest-labs/flux-3-image-klein-pup</c>, a Qwen3.5-9B vision-language fine-tune): turns a
/// short request, with the reference images of an edit and any boxes, into the full scene caption the image model is trained on. Ported from
/// BFL's <c>src/flux3/pup.py</c> (bfc8889): greedy, no thinking, presence penalty 1.5 for text-to-image.</summary>
/// <remarks>Loads the Hugging Face folder. The projections can be quantized on load into a one-time cache, since the BF16 model is 18.8 GB.
/// The weights are on the device only while a caption is being written, so the image model has the card to itself. BFL also passes each
/// reference through a JPEG at quality 92, which is not reproduced here.</remarks>
public sealed class Flux3PromptUpsampler : IPromptUpsampler
{
    /// <summary>Longest caption in tokens, and the context the prompt, its images and the caption share.</summary>
    public const int MaxCaptionTokens = 3584, ContextTokens = 8192;

    private const int CacheVersion = 1, ReferenceMultiple = 32, MaxReferences = 10, MaxAspectRatio = 200;
    private const float TextToImagePresencePenalty = 1.5f;
    private const string ModelType = "qwen3_5", HeadKey = "lm_head.weight", LogTag = "[Flux3 upsampler]";

    private readonly Qwen35Model _model;
    private readonly Qwen35VisionTower _vision;
    private readonly ILlmTokenizer _tokenizer;
    private readonly IChatTemplate _template;
    private readonly VisionPlaceholderPrompt _placeholders;
    private readonly IReadOnlyDictionary<string, string> _systemPrompts;
    private readonly IDisposable _weights;
    private int _disposed;

    private Flux3PromptUpsampler(Qwen35Model model, Qwen35VisionTower vision, ILlmTokenizer tokenizer, IChatTemplate template,
        IReadOnlyDictionary<string, string> systemPrompts, IDisposable weights)
    {
        _model = model;
        _vision = vision;
        _tokenizer = tokenizer;
        _template = template;
        _placeholders = new VisionPlaceholderPrompt(tokenizer);
        _systemPrompts = systemPrompts;
        _weights = weights;
    }

    /// <summary>Loads the upsampler folder for <paramref name="backend"/>. <paramref name="precision"/> is <c>native</c>, <c>q8_0</c>,
    /// <c>q6_k</c>, <c>q5_k</c> or <c>q4_k</c>; null picks the widest that fits the device's free memory.</summary>
    public static Flux3PromptUpsampler Load(string directory, IBackend backend, string? precision = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(directory);
        ArgumentNullException.ThrowIfNull(backend);
        string configJson = File.ReadAllText(Path.Combine(directory, HfCheckpointDirectory.ConfigFileName));
        using (JsonDocument document = JsonDocument.Parse(configJson))
        {
            if (document.RootElement.TryGetProperty("model_type", out JsonElement type) && type.GetString() != ModelType)
                throw new InvalidDataException($"'{directory}' is a '{type.GetString()}' checkpoint; the FLUX.3 prompt upsampler is a {ModelType} one.");
        }
        Qwen35HfConfig config = Qwen35HfConfig.FromJson(configJson);
        IReadOnlyDictionary<string, string> systemPrompts = JsonSerializer.Deserialize<Dictionary<string, string>>(
            File.ReadAllText(Path.Combine(directory, "system_prompts.json"))) ?? throw new InvalidDataException($"'{directory}' has an empty system_prompts.json.");
        DType? projections = precision is null ? FittingPrecision(config, backend) : DenseTextWeightPolicy.ParsePlainPrecision(precision);
        // The shared policy keeps a projection as stored when the backend cannot hold the type, which would be 18 GB here.
        if (projections is { } wanted && !backend.SupportsResidentQuant(wanted))
            throw new NotSupportedException($"{backend.Capabilities.Name} cannot hold {wanted.Name} weights; pick another upsampler precision, or native.");
        HfQuantCheckpoint checkpoint = HfQuantCheckpoint.Open(directory);
        IReadOnlyDictionary<string, Tensor> weights;
        IDisposable owner;
        try
        {
            string name = projections?.Name.ToLowerInvariant() ?? "native";
            (weights, owner) = HfQuantWeightCache.Load(checkpoint, w => DenseTextWeightPolicy.Target(w, IsProjection(w), backend, projections),
                GgufQuantCache.DefaultPath(directory, $"flux3-upsampler-{name}-v{CacheVersion}.gguf"), "qwen3_5", LogTag,
                new Dictionary<string, object>(StringComparer.Ordinal) { ["hartsy.flux3_upsampler.version"] = CacheVersion, ["hartsy.flux3_upsampler.precision"] = name },
                produceAhead: GgufQuantCache.ParallelProduceAhead);
        }
        catch
        {
            checkpoint.Dispose();
            throw;
        }
        Qwen35Model? model = null;
        Qwen35VisionTower? vision = null;
        try
        {
            model = Qwen35Model.FromHuggingFace(weights, config, ContextTokens, Qwen35HfConfig.LanguageModelPrefix(weights), HeadKey);
            vision = Qwen35VisionTower.Resolve(weights, null, Path.Combine(directory, HfCheckpointDirectory.ConfigFileName), "Flux3 upsampler")
                ?? throw new InvalidDataException($"'{directory}' holds no vision tower.");
            (string? bos, string? eos) = HfChatAssets.SpecialTokenLiterals(directory);
            (ILlmTokenizer tokenizer, IChatTemplate template) = HfChatAssets.Load(directory, HfStopIds.Read(directory, null), bos, eos, hfWhitespace: true);
            Logs.Info($"{LogTag} {Path.GetFileName(Path.TrimEndingDirectorySeparator(directory))}: {config.NumLayers} layers, projections {projections?.Name ?? "as stored"}.");
            return new Flux3PromptUpsampler(model, vision, tokenizer, template, systemPrompts, owner);
        }
        catch
        {
            vision?.Dispose();
            model?.Dispose();
            owner.Dispose();
            throw;
        }
    }

    /// <summary>The caption for <paramref name="prompt"/> and <paramref name="references"/>. A prompt with boxes, as region tags or a written
    /// table, comes back with the table after the caption and the caller's boxes unchanged; one that already is an upsampler's answer comes
    /// back as it is.</summary>
    public string Upsample(IBackend backend, string prompt, IReadOnlyList<ImageData> references, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentException.ThrowIfNullOrWhiteSpace(prompt);
        ArgumentNullException.ThrowIfNull(references);
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (references.Count > MaxReferences)
            throw new ArgumentException($"The FLUX.3 prompt upsampler reads at most {MaxReferences} references; got {references.Count}.", nameof(references));
        if (Flux3BoxTable.IsFinished(prompt))
            return prompt;
        (string text, string? boxes) = LayoutPromptBuilder.Split(prompt);
        bool edit = references.Count > 0;
        Stopwatch watch = Stopwatch.StartNew();
        List<Tensor> imageTokens = [];
        List<MRopeImageGrid> grids = [];
        try
        {
            if (edit)
                EncodeReferences(backend, references, imageTokens, grids);
            int[] ids = PromptIds(_tokenizer, _template, _systemPrompts, text, boxes, edit, [.. grids.Select(grid => grid.Tokens)]);
            int room = ContextTokens - ids.Length;
            if (room < 1)
                throw new ArgumentException($"The request is {ids.Length} tokens with its images; the upsampler holds {ContextTokens}.", nameof(prompt));
            string answer = Write(backend, ids, imageTokens, grids, Math.Min(MaxCaptionTokens, room), edit ? 0f : TextToImagePresencePenalty, cancel);
            if (answer.Length == 0)
                throw new InvalidOperationException("The FLUX.3 prompt upsampler wrote nothing.");
            Logs.Info($"{LogTag} {ids.Length} prompt tokens, {answer.Length} characters written in {watch.ElapsedMilliseconds} ms.");
            return boxes is null ? answer : Flux3BoxTable.Reconcile(answer, boxes);
        }
        finally
        {
            foreach (Tensor tensor in imageTokens) tensor.Dispose();
        }
    }

    /// <summary>The prompt as BFL renders it: the mode's system prompt, then a user turn of every image followed by the request.</summary>
    internal static int[] PromptIds(ILlmTokenizer tokenizer, IChatTemplate template, IReadOnlyDictionary<string, string> systemPrompts, string text,
        string? boxes, bool edit, IReadOnlyList<int> imageTokenCounts)
    {
        string mode = (edit ? "i2i" : "t2i") + (boxes is null ? "" : "_bbox");
        if (!systemPrompts.TryGetValue(mode, out string? system))
            throw new InvalidDataException($"The upsampler's system_prompts.json has no '{mode}' prompt.");
        string request = boxes is null ? text : Flux3BoxTable.UpsamplingInput(text, boxes);
        int[] ids = template.Encode(tokenizer, [ChatMessage.System(system), ChatMessage.User(edit ? EditScaffold(request, boxes is not null) : request)],
            addGenerationPrompt: true, enableThinking: false);
        if (imageTokenCounts.Count == 0)
            return ids;
        // The images open the user turn. They are placed as ids, because the template escapes control literals inside a message.
        int[] header = tokenizer.Encode("<|im_start|>user\n", addSpecial: true);
        int at = ids.AsSpan().LastIndexOf(header);
        if (at < 0)
            throw new InvalidOperationException("The upsampler's chat template rendered no user turn.");
        int[] images = tokenizer.Encode(new VisionPlaceholderPrompt(tokenizer).Render(imageTokenCounts, labelFormat: null), addSpecial: true);
        int split = at + header.Length;
        return [.. ids.AsSpan(0, split), .. images, .. ids.AsSpan(split)];
    }

    /// <summary><c>I2I_SCAFFOLD</c>.</summary>
    private static string EditScaffold(string request, bool boxes) => boxes
        ? "Reference images follow in attachment order: ref_image_0, ref_image_1, ...\n"
            + $"User editing instruction: {request}\nDecide the edit, imagine the target image, and output the annotation record."
        : "Reference images follow in order (the first image, the second image, ...).\n"
            + $"User request: {request}\nOutput the caption.";

    /// <summary><c>reference_size</c>: the size a reference is read at, on the 32-pixel grid and under 1 MP for one reference, 724² for two
    /// and 512² for more.</summary>
    public static (int Width, int Height) ReferenceSize(int width, int height, int references)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(width, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(height, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(references, 1);
        if (Math.Max(width, height) / (double)Math.Min(width, height) > MaxAspectRatio)
            throw new ArgumentException($"A {width}x{height} reference is beyond the upsampler's {MaxAspectRatio}:1 limit.", nameof(width));
        int cap = references switch { 1 => 1024 * 1024, 2 => 724 * 724, _ => 512 * 512 };
        int w = Round(width), h = Round(height);
        if ((long)w * h > cap)
        {
            double beta = Math.Sqrt((double)width * height / cap);
            (w, h) = (Floor(width / beta), Floor(height / beta));
        }
        if ((long)w * h > cap)
        {
            if (w == ReferenceMultiple)
                h = Floor(cap / (double)w);
            else
                w = Floor(cap / (double)h);
        }
        return (w, h);

        static int Round(int side) => Math.Max(ReferenceMultiple, (int)Math.Round(side / (double)ReferenceMultiple, MidpointRounding.ToEven) * ReferenceMultiple);
        static int Floor(double side) => Math.Max(ReferenceMultiple, (int)Math.Floor(side / ReferenceMultiple) * ReferenceMultiple);
    }

    private void EncodeReferences(IBackend backend, IReadOnlyList<ImageData> references, List<Tensor> tokens, List<MRopeImageGrid> grids)
    {
        backend.PreloadWeights(_vision.Encoder.EnumerateWeights());
        try
        {
            foreach (ImageData reference in references)
            {
                (int width, int height) = ReferenceSize(reference.Width, reference.Height, references.Count);
                ImageData sized = FeatureImaging.ResizeRgb24LanczosPil(reference, width, height);
                using Tensor image = FeatureImaging.RgbToTensorZeroOne(sized.Rgb, width, height);
                using Tensor rgb = image.Reshape(new TensorShape(3, height, width));
                (Tensor encoded, MRopeImageGrid grid) = _vision.EncodeImage(backend, rgb);
                tokens.Add(encoded);
                grids.Add(grid);
            }
            backend.Sync();
            MaterializeOnHost(tokens);
        }
        finally
        {
            backend.FreeWeights(_vision.Encoder.EnumerateWeights());
            backend.FreeActivations();
        }
    }

    /// <summary>Reading a tensor's data pointer copies it off the device, so the activation sweep cannot drop it.</summary>
    private static unsafe void MaterializeOnHost(List<Tensor> tensors)
    {
        foreach (Tensor tensor in tensors) _ = tensor.DataPointer;
    }

    private string Write(IBackend backend, int[] ids, IReadOnlyList<Tensor> imageTokens, IReadOnlyList<MRopeImageGrid> grids, int maxTokens,
        float presencePenalty, CancellationToken cancel)
    {
        SamplerChain sampler = SamplerChain.FromSteps([new PresencePenaltyStep(presencePenalty)], greedy: true, seed: 0);
        backend.PreloadWeights(_model.EnumerateWeights());
        try
        {
            VisionGeneration written = Qwen35VlGenerator.Generate(_model, _tokenizer, backend, ids, _placeholders.ImagePadId, imageTokens, [.. grids], maxTokens, sampler, cancel);
            if (!written.StoppedOnToken)
                Logs.Warning($"{LogTag} the caption was cut off at {maxTokens} tokens.");
            return written.Text.Trim();
        }
        finally
        {
            _model.ResetState();
            backend.FreeWeights(_model.EnumerateWeights());
            backend.FreeActivations();
        }
    }

    /// <summary>The trunk's matrices and the head. The recurrent gates are too small to matter, and the vision tower and embedding stay float.</summary>
    private static bool IsProjection(HfQuantWeight weight) => weight.Shape.Rank == 2 && weight.Name.EndsWith(".weight", StringComparison.Ordinal)
        && (weight.Name == HeadKey || (weight.Name.Contains(".layers.", StringComparison.Ordinal)
            && !weight.Name.EndsWith(".in_proj_a.weight", StringComparison.Ordinal) && !weight.Name.EndsWith(".in_proj_b.weight", StringComparison.Ordinal)));

    /// <summary>The widest projection type whose weights leave room for the context on the device; null keeps BF16. The CPU keeps BF16 too.</summary>
    private static DType? FittingPrecision(Qwen35HfConfig config, IBackend backend)
    {
        if (backend is CpuBackend)
            return null;
        const double parameters = 9.0e9;
        const long working = 2L << 30;
        double scale = (double)config.HiddenSize * config.HiddenSize * config.NumLayers / (4096.0 * 4096 * 32);
        long room = backend.FreeMemoryBytes() - working;
        if (room >= parameters * scale * 2)
            return null;
        foreach ((DType type, double bytes) in new[] { (DType.Q8_0, 1.07), (DType.Q6_K, 0.83), (DType.Q5_K, 0.69) })
        {
            if (room >= parameters * scale * bytes && backend.SupportsResidentQuant(type))
                return type;
        }
        return DType.Q4_K;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;
        _vision.Dispose();
        _model.Dispose();
        _weights.Dispose();
    }
}
