using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Engine.Placement;
using HartsyInference.LLM.Models.Qwen3Vl;
using HartsyInference.LLM.Sampling;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Features;

/// <summary>A Qwen3-VL dense chat model (<c>qwen3_vl</c>) loaded from a HuggingFace folder: the text decoder (LLM package), the vision tower
/// with its deepstack mergers (Diffusion package) and the image and video processors, all on one backend.</summary>
/// <remarks>
/// <para>Images and videos follow <c>Qwen3VLProcessor</c>: an image is one vision block (the still repeated over the temporal patch); a video is
/// one block per pair of frames, an odd last frame repeated, and every frame of a clip shares one size picked for the whole clip. The tower
/// attends within one temporal patch at a time, as transformers' per-frame <c>cu_seqlens</c> does. Resizing is bilinear where the reference
/// uses bicubic, so outputs match transformers exactly only for inputs already at a size the processor keeps.</para>
/// <para>Generic over the family: Duo's Intent (Qwen3-VL-32B) is one user of it, reading the captured hidden state of a
/// <see cref="Qwen3VlDecodeSession"/>.</para>
/// </remarks>
public sealed class Qwen3VlChatModel : IDisposable
{
    private static readonly string[] VisionPrefixes = ["model.visual.", "visual."];
    private static readonly float[] HalfMeanStd = [0.5f, 0.5f, 0.5f];

    private readonly IDisposable _weights;
    private readonly IReadOnlyDictionary<string, LowRankAdjunctTerm>? _visionDeltas;
    // The vision weights with their adjunct attached: views of the base tensors, uploaded under their own identity, freed here.
    private readonly List<Tensor> _adjunctViews;
    private readonly IBackend _backend;
    private readonly long _videoMinPixels;
    private readonly long _videoMaxPixels;
    private int _disposed;

    private Qwen3VlChatModel(Qwen3VlTextDecoder decoder, Qwen3VlVisionEncoder vision, Qwen3VlVisionConfig visionConfig,
        Qwen3VlImageProcessor processor, (long Min, long Max) video, ILlmTokenizer? tokenizer, IDisposable weights,
        IReadOnlyDictionary<string, LowRankAdjunctTerm>? visionDeltas, List<Tensor> adjunctViews, IBackend backend)
    {
        Decoder = decoder;
        Vision = vision;
        VisionConfig = visionConfig;
        Processor = processor;
        (_videoMinPixels, _videoMaxPixels) = video;
        Tokenizer = tokenizer;
        _weights = weights;
        _visionDeltas = visionDeltas;
        _adjunctViews = adjunctViews;
        _backend = backend;
    }

    /// <summary>The text decoder.</summary>
    public Qwen3VlTextDecoder Decoder { get; }

    /// <summary>The vision tower.</summary>
    public Qwen3VlVisionEncoder Vision { get; }

    /// <summary>The vision tower's shape.</summary>
    public Qwen3VlVisionConfig VisionConfig { get; }

    /// <summary>The image processor (smart resize, normalisation, patch layout) from <c>preprocessor_config.json</c>.</summary>
    public Qwen3VlImageProcessor Processor { get; }

    /// <summary>The folder's <c>tokenizer.json</c>, or null when it has none.</summary>
    public ILlmTokenizer? Tokenizer { get; }

    /// <summary>Opens a Qwen3-VL folder (<c>config.json</c>, safetensors shards, optional <c>tokenizer.json</c>, <c>preprocessor_config.json</c>,
    /// <c>video_preprocessor_config.json</c>) on <paramref name="backend"/> and makes the weights resident.</summary>
    /// <param name="weightsPath">Weights elsewhere than the folder's shards: a directory of shards or one safetensors file holding the whole
    /// model under transformers' keys (e.g. a single-file repack).</param>
    /// <exception cref="InvalidDataException">The weights lack the vision tower or the text model's embedding, final norm or untied head.</exception>
    public static Qwen3VlChatModel Open(string directory, IBackend backend, string? weightsPath = null) =>
        Open(directory, backend, new Qwen3VlChatModelOptions { WeightsPath = weightsPath });

    /// <summary>Opens a Qwen3-VL folder as <see cref="Open(string, IBackend, string?)"/> does, with the overrides in <paramref name="options"/>: an
    /// overlay on the text model, another tokenizer, other video pixel bounds. The model takes ownership of the overlay; it is disposed with the
    /// model, or here when the open fails.</summary>
    /// <exception cref="InvalidDataException">As the other overload, or the overlay names a weight the checkpoint lacks.</exception>
    public static Qwen3VlChatModel Open(string directory, IBackend backend, Qwen3VlChatModelOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        try
        {
            ArgumentNullException.ThrowIfNull(directory);
            ArgumentNullException.ThrowIfNull(backend);
            return OpenCore(directory, backend, options);
        }
        catch
        {
            options.TextAdapter?.Dispose();
            Release(options.VisionDeltas);
            throw;
        }
    }

    private static Qwen3VlChatModel OpenCore(string directory, IBackend backend, Qwen3VlChatModelOptions options)
    {
        string? weightsPath = options.WeightsPath;
        Qwen3VlTextAdapter? adapter = options.TextAdapter;
        Qwen3VlConfig config;
        Qwen3VlVisionConfig visionConfig;
        using (JsonDocument doc = JsonDocument.Parse(options.ConfigJson ?? File.ReadAllText(Path.Combine(directory, HfCheckpointDirectory.ConfigFileName))))
        {
            config = Qwen3VlConfig.FromJson(doc.RootElement);
            // transformers' Qwen3VLVisionPatchMerger runs nn.GELU() (exact) after the tanh-GELU blocks.
            visionConfig = Qwen3VlVisionConfig.FromJson(doc.RootElement.GetProperty("vision_config")) with { MergerExactGelu = true };
        }
        if (visionConfig.DeepstackVisualIndexes.Length != config.DeepstackLayers)
            throw new InvalidDataException($"vision_config declares {visionConfig.DeepstackVisualIndexes.Length} deepstack taps; the text model takes {config.DeepstackLayers}.");

        string source = weightsPath ?? directory;
        IReadOnlyList<string> files = Directory.Exists(source) ? HfCheckpointDirectory.WeightFiles(source) : [source];
        CheckpointSource weights = CheckpointSource.OpenShards(files);
        Qwen3VlTextDecoder? decoder = null;
        Qwen3VlVisionEncoder? vision = null;
        List<Tensor> adjunctViews = [];
        try
        {
            Qwen3VlTextLoadOptions textLoad = new()
            {
                ProjectionPrecision = options.ProjectionPrecision, HeadPrecision = options.HeadPrecision, QuantCachePath = options.QuantCachePath,
                Placement = Split(config, backend, options, weights.Weights, adapter?.VocabSize),
            };
            // The decoder owns the adapter from here on, also when it fails to build. A conversion reads the shards through its own cache.
            decoder = textLoad.Converts
                ? Qwen3VlTextDecoder.Open(source, config, backend, Interlocked.Exchange(ref adapter, null), textLoad)
                : Qwen3VlTextDecoder.FromWeights(weights.Weights, config, backend, adapter: Interlocked.Exchange(ref adapter, null), options: textLoad);
            vision = new Qwen3VlVisionEncoder(visionConfig);
            vision.LoadWeights(WithDeltas(VisionWeights(weights.Weights, source), options.VisionDeltas, source, adjunctViews));
            (long imageMin, long imageMax, float[] mean, float[] std, VisionResample resample) =
                ReadProcessor(Path.Combine(directory, "preprocessor_config.json"), 65_536, 16_777_216);
            (long videoMin, long videoMax, _, _, _) =
                ReadProcessor(Path.Combine(directory, "video_preprocessor_config.json"), 128 * 32 * 32, 32 * 32 * 768);
            (videoMin, videoMax) = options.VideoPixels ?? (videoMin, videoMax);
            Qwen3VlImageProcessor processor = new(visionConfig, (int)Math.Min(int.MaxValue, imageMin), (int)Math.Min(int.MaxValue, imageMax),
                imageMean: mean, imageStd: std, resample: resample);
            ILlmTokenizer? tokenizer = options.Tokenizer;
            string tokenizerPath = Path.Combine(directory, "tokenizer.json");
            if (tokenizer is null && File.Exists(tokenizerPath))
            {
                using FileStream stream = File.OpenRead(tokenizerPath);
                tokenizer = HfTokenizerJson.LoadByteLevelBpe(stream);
            }
            // Resident up front: without it a device backend uploads each weight on the op that first reads it. Under a split each stage
            // keeps what fits its device; the rest is uploaded when read.
            if (textLoad.Converts && !options.KeepPackedWeightCasts) DropPackedWeightCasts(backend, textLoad.Placement);
            if (backend is not CpuBackend) backend.PreloadWeights(vision.EnumerateWeights());
            decoder.PreloadWeights(backend);
            return new Qwen3VlChatModel(decoder, vision, visionConfig, processor, (videoMin, videoMax), tokenizer, weights, options.VisionDeltas, adjunctViews, backend);
        }
        catch
        {
            vision?.Dispose();
            decoder?.Dispose();
            adapter?.Dispose();
            foreach (Tensor view in adjunctViews) view.Dispose();
            weights.Dispose();
            throw;
        }
    }

    /// <summary>Encodes one RGB image <c>[3, H, W]</c> F32 in <c>[0, 1]</c> as a single vision block.</summary>
    public Qwen3VlEncodedVision EncodeImage(Tensor rgb)
    {
        ThrowIfDisposed();
        (Tensor pixels, int gridT, int gridH, int gridW) = Processor.Preprocess(rgb);
        using (pixels)
        {
            return EncodePatches(pixels, gridT, gridH, gridW);
        }
    }

    /// <summary>Encodes a video's frames (<c>[3, H, W]</c> F32 in <c>[0, 1]</c>, all one size, in time order) as one vision block per pair of
    /// frames; an odd last frame is repeated. Lead each block with its timestamp from <see cref="Qwen3VlPrompt.Timestamps"/>.</summary>
    public Qwen3VlEncodedVision EncodeVideo(IReadOnlyList<Tensor> frames)
    {
        ThrowIfDisposed();
        ArgumentNullException.ThrowIfNull(frames);
        int temporal = VisionConfig.TemporalPatchSize;
        if (frames.Count == 0) throw new ArgumentException("A video needs at least one frame.", nameof(frames));
        (int h, int w) = ClipSize(frames.Count, (int)frames[0].Shape[1], (int)frames[0].Shape[2], VisionConfig, _videoMinPixels, _videoMaxPixels);
        Tensor[] padded = [.. frames, .. Enumerable.Repeat(frames[^1], (temporal - frames.Count % temporal) % temporal)];
        List<Qwen3VlVisualFeatures> blocks = [];
        List<Tensor> owned = [];
        try
        {
            for (int b = 0; b < padded.Length / temporal; b++)
            {
                (Tensor pixels, int gridT, int gridH, int gridW) = Processor.Preprocess(padded.AsSpan(b * temporal, temporal).ToArray(), h, w);
                using (pixels)
                {
                    blocks.Add(EncodeBlock(pixels, gridH, gridW, owned));
                }
            }
            return new Qwen3VlEncodedVision(blocks, owned);
        }
        catch
        {
            foreach (Tensor t in owned) t.Dispose();
            throw;
        }
    }

    /// <summary>The one size every frame of a clip of <paramref name="frameCount"/> frames is resized to. transformers sizes the clip from
    /// its frame count before padding it to whole temporal patches, so the count here is the unpadded one. A single frame, which
    /// transformers' video resize refuses, is sized as one full temporal patch.</summary>
    internal static (int Height, int Width) ClipSize(int frameCount, int height, int width, Qwen3VlVisionConfig vision, long minPixels,
        long maxPixels) =>
        Qwen3VlImageProcessor.VideoSmartResize(Math.Max(frameCount, vision.TemporalPatchSize), height, width, vision.TemporalPatchSize,
            vision.PatchSize * vision.SpatialMergeSize, minPixels, maxPixels);

    /// <summary>Encodes processor output <c>[gridT · gridH · gridW, patchDim]</c> (transformers' <c>pixel_values</c> or
    /// <c>pixel_values_videos</c> for one image or video) as <paramref name="gridT"/> vision blocks, one per temporal patch.</summary>
    public unsafe Qwen3VlEncodedVision EncodePatches(Tensor pixelValues, int gridT, int gridH, int gridW)
    {
        ThrowIfDisposed();
        ArgumentNullException.ThrowIfNull(pixelValues);
        int perBlock = gridH * gridW;
        int patchDim = VisionConfig.PatchEmbedInDim;
        if (gridT < 1 || perBlock < 1 || pixelValues.DType != DType.F32 || pixelValues.ElementCount != (long)gridT * perBlock * patchDim)
            throw new ArgumentException($"pixel values {pixelValues.Shape} {pixelValues.DType} do not hold a {gridT}x{gridH}x{gridW} grid of {patchDim}-wide F32 patches.", nameof(pixelValues));
        List<Qwen3VlVisualFeatures> blocks = [];
        List<Tensor> owned = [];
        try
        {
            float* rows = (float*)pixelValues.DataPointer;
            for (int b = 0; b < gridT; b++)
            {
                // Borrowed rows of one temporal patch: the tower attends within it only.
                Tensor block = new(rows + (long)b * perBlock * patchDim, new TensorShape(perBlock, patchDim), DType.F32, pixelValues.Device);
                blocks.Add(EncodeBlock(block, gridH, gridW, owned));
            }
            return new Qwen3VlEncodedVision(blocks, owned);
        }
        catch
        {
            foreach (Tensor t in owned) t.Dispose();
            throw;
        }
    }

    /// <summary>A new decode session on this model's decoder and backend.</summary>
    public Qwen3VlDecodeSession OpenSession(Qwen3VlSessionOptions? options = null)
    {
        ThrowIfDisposed();
        return new Qwen3VlDecodeSession(Decoder, _backend, options);
    }

    /// <summary>Generates a reply to <paramref name="promptIds"/> with <paramref name="visuals"/> in <paramref name="session"/> (a new one when
    /// null). Null <paramref name="sampling"/> decodes greedily.</summary>
    /// <exception cref="InvalidOperationException">The folder has no <c>tokenizer.json</c>.</exception>
    public Qwen3VlGeneration Generate(int[] promptIds, IReadOnlyList<Qwen3VlVisualFeatures> visuals, int maxTokens,
        SamplingOptions? sampling = null, Qwen3VlDecodeSession? session = null, Action<string>? onDelta = null, CancellationToken cancel = default)
    {
        ThrowIfDisposed();
        ILlmTokenizer tokenizer = Tokenizer ?? throw new InvalidOperationException("The model folder has no tokenizer.json.");
        Qwen3VlGenerator generator = new(Decoder, tokenizer, _backend);
        return session is null
            ? generator.Generate(promptIds, visuals, maxTokens, sampling, onDelta, cancel)
            : generator.Generate(session, promptIds, visuals, maxTokens, sampling, onDelta, cancel);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        Vision.Dispose();
        Decoder.Dispose();
        foreach (Tensor view in _adjunctViews) view.Dispose();
        Release(_visionDeltas);
        _weights.Dispose();
    }

    private static void Release(IReadOnlyDictionary<string, LowRankAdjunctTerm>? deltas)
    {
        if (deltas is null) return;
        foreach (LowRankAdjunctTerm term in deltas.Values)
        {
            term.Down.Dispose();
            term.Up?.Dispose();
        }
    }

    /// <summary>Hangs each delta on its weight as an adjunct, so the tower's stored bytes stay as they are.</summary>
    private static Dictionary<string, Tensor> WithDeltas(Dictionary<string, Tensor> tower, IReadOnlyDictionary<string, LowRankAdjunctTerm>? deltas, string origin,
        List<Tensor> views)
    {
        foreach ((string name, LowRankAdjunctTerm term) in deltas ?? new Dictionary<string, LowRankAdjunctTerm>())
        {
            if (!tower.TryGetValue(name, out Tensor? weight) || weight.Shape.Rank != 2)
                throw new InvalidDataException($"A vision delta targets '{name}', which is not a linear weight of the tower in '{origin}'.");
            LowRankAdjunct adjunct = new() { Terms = [term] };
            adjunct.Validate(weight.Shape[0], weight.Shape[1], name);
            Tensor view = weight.WithLowRankAdjunct(adjunct);
            views.Add(view);
            tower[name] = view;
        }
        return tower;
    }

    private Qwen3VlVisualFeatures EncodeBlock(Tensor pixels, int gridH, int gridW, List<Tensor> owned)
    {
        Qwen3VlVisionEncoder.VisionOutput output = Vision.Forward(_backend, pixels, 1, gridH, gridW);
        owned.Add(output.MergedTokens);
        owned.AddRange(output.DeepstackFeatures);
        int merge = VisionConfig.SpatialMergeSize;
        return new Qwen3VlVisualFeatures(output.MergedTokens, output.DeepstackFeatures, gridH / merge, gridW / merge);
    }

    /// <summary>The layer split <paramref name="options"/> asks for, or null for one backend: explicit layer counts, or layers in proportion to
    /// each stage's room (free device memory less <see cref="PlacementPlanner.PerDeviceReserveBytes"/>, the vision tower charged to the first stage
    /// and the head to the last). A layer is charged its projections at the requested block type (16-bit otherwise) and its F32 KV cache at
    /// <see cref="Qwen3VlChatModelOptions.PlannedTokens"/>. A device stage whose share exceeds its room is logged: what does not fit is uploaded
    /// per use.</summary>
    private static LlmPlacement? Split(Qwen3VlConfig config, IBackend backend, Qwen3VlChatModelOptions options,
        IReadOnlyDictionary<string, Tensor> weights, int? vocab)
    {
        if (options.ExtraStageBackends is not { Count: > 0 } extra)
        {
            return options.StageLayers is null ? null
                : throw new ArgumentException("StageLayers splits the layers over ExtraStageBackends; none were given.", nameof(options));
        }
        if (options.PlannedTokens < 1)
            throw new ArgumentOutOfRangeException(nameof(options), options.PlannedTokens, "PlannedTokens must be at least 1.");
        IBackend[] backends = [backend, .. extra];
        int layers = config.Text.NumLayers;
        TransformerConfig text = config.Text;
        long kvCache = 2L * text.NumKvHeads * text.HeadDim * sizeof(float) * options.PlannedTokens;
        long perLayer = BlockBytes(options.ProjectionPrecision, (long)text.HiddenSize * text.HeadDim * (2L * text.NumHeads + 2L * text.NumKvHeads)
            + 3L * text.HiddenSize * text.IntermediateSize) + kvCache;
        long head = BlockBytes(options.HeadPrecision, (long)(vocab ?? text.VocabSize) * text.HiddenSize);
        long vision = weights.Where(w => VisionPrefixes.Any(p => w.Key.StartsWith(p, StringComparison.Ordinal)))
            .Sum(w => Tensor.ComputeByteSize(w.Value.Shape, w.Value.DType));
        long[] room = new long[backends.Length];
        for (int i = 0; i < backends.Length; i++)
        {
            long held = (i == 0 ? vision : 0) + (i == backends.Length - 1 ? head : 0);
            room[i] = Math.Max(0, backends[i].FreeMemoryBytes() - PlacementPlanner.PerDeviceReserveBytes - held);
        }
        IReadOnlyList<int> counts;
        if (options.StageLayers is { } explicitCounts)
        {
            if (explicitCounts.Count != backends.Length || explicitCounts.Any(c => c < 1) || explicitCounts.Sum() != layers)
                throw new ArgumentException($"StageLayers must give {backends.Length} positive counts summing to {layers}.", nameof(options));
            counts = explicitCounts;
        }
        else
        {
            IReadOnlyList<LlmStagePlan> plan = PlacementPlanner.LlmSplitPlan([.. backends.Select((_, i) => $"stage{i}")],
                [.. room.Select(r => (float)r)], layers, perLayer);
            counts = [.. plan.Select(p => p.EndLayer - p.StartLayer)];
        }
        List<LlmStage> stages = [];
        int start = 0;
        for (int i = 0; i < backends.Length; i++)
        {
            stages.Add(new LlmStage(backends[i], start, start + counts[i]));
            start += counts[i];
            long need = counts[i] * perLayer;
            if (backends[i] is not CpuBackend && need > room[i])
                Logs.Warning($"[Qwen3-VL] Stage {i} ({backends[i].Capabilities.Name}) needs about {need >> 20} MiB for {counts[i]} layers and their "
                    + $"{options.PlannedTokens}-token KV; {room[i] >> 20} MiB is free past the reserve, so the rest is uploaded per use.");
        }
        Logs.Info($"[Qwen3-VL] Layer split: {string.Join(" + ", stages.Select(s => $"{s.Backend.Capabilities.Name}[{s.StartLayer},{s.EndLayer})"))}, "
            + $"about {perLayer >> 20} MiB per layer with its KV.");
        return new LlmPlacement(stages);
    }

    /// <summary>Turns off cached 16-bit copies of packed weights on every device stage (see
    /// <see cref="Qwen3VlChatModelOptions.KeepPackedWeightCasts"/>).</summary>
    private static void DropPackedWeightCasts(IBackend backend, LlmPlacement? placement)
    {
        IEnumerable<IBackend> stages = placement is null ? [backend] : placement.Stages.Select(s => s.Backend).Distinct();
        foreach (IBackend stage in stages.Where(b => b is not CpuBackend && b.CacheWeightCasts))
        {
            stage.CacheWeightCasts = false;
            Logs.Info($"[Qwen3-VL] {stage.Capabilities.Name}: packed weights dequantize per prefill GEMM, no cached 16-bit copies.");
        }
    }

    /// <summary>Device bytes of <paramref name="elements"/> weights at <paramref name="precision"/>, or 16-bit when none is requested.</summary>
    private static long BlockBytes(DType? precision, long elements) => precision is { } p ? p.ComputeByteCount(elements) : elements * 2;

    /// <summary>The <c>visual.*</c> subtree re-rooted to the tower's bare keys.</summary>
    private static Dictionary<string, Tensor> VisionWeights(IReadOnlyDictionary<string, Tensor> weights, string origin)
    {
        foreach (string prefix in VisionPrefixes)
        {
            if (!weights.ContainsKey(prefix + "patch_embed.proj.weight")) continue;
            Dictionary<string, Tensor> bare = new(StringComparer.Ordinal);
            foreach ((string key, Tensor value) in weights)
            {
                if (key.StartsWith(prefix, StringComparison.Ordinal)) bare[key[prefix.Length..]] = value;
            }
            return bare;
        }
        throw new InvalidDataException($"'{origin}' holds no Qwen3-VL vision tower (model.visual.* or visual.*).");
    }

    /// <summary>A processor config's pixel bounds (<c>size.shortest_edge</c>/<c>longest_edge</c>, or the older <c>min_pixels</c>/<c>max_pixels</c>)
    /// and normalisation; the given bounds and 0.5 statistics when the file or a field is absent.</summary>
    /// <summary>The pixel range, mean, std and resize filter of a processor config; the filter is the config's <c>resample</c>, bicubic when the
    /// file has none or is missing, as the Hugging Face <c>Qwen2VLImageProcessor</c> it mirrors.</summary>
    private static (long Min, long Max, float[] Mean, float[] Std, VisionResample Resample) ReadProcessor(string path, long min, long max)
    {
        float[] mean = HalfMeanStd, std = HalfMeanStd;
        if (!File.Exists(path)) return (min, max, mean, std, VisionResampleNames.FromHuggingFace(null));
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(path));
        JsonElement root = doc.RootElement;
        if (root.TryGetProperty("size", out JsonElement size) && size.ValueKind == JsonValueKind.Object)
        {
            if (size.TryGetProperty("shortest_edge", out JsonElement s) && s.ValueKind == JsonValueKind.Number) min = s.GetInt64();
            if (size.TryGetProperty("longest_edge", out JsonElement l) && l.ValueKind == JsonValueKind.Number) max = l.GetInt64();
        }
        if (root.TryGetProperty("min_pixels", out JsonElement minPixels) && minPixels.ValueKind == JsonValueKind.Number) min = minPixels.GetInt64();
        if (root.TryGetProperty("max_pixels", out JsonElement maxPixels) && maxPixels.ValueKind == JsonValueKind.Number) max = maxPixels.GetInt64();
        if (root.TryGetProperty("image_mean", out JsonElement m) && m.ValueKind == JsonValueKind.Array) mean = [.. m.EnumerateArray().Select(static e => e.GetSingle())];
        if (root.TryGetProperty("image_std", out JsonElement d) && d.ValueKind == JsonValueKind.Array) std = [.. d.EnumerateArray().Select(static e => e.GetSingle())];
        long? resample = root.TryGetProperty("resample", out JsonElement r) && r.ValueKind == JsonValueKind.Number ? r.GetInt64() : null;
        return (min, max, mean, std, VisionResampleNames.FromHuggingFace(resample));
    }

    private void ThrowIfDisposed() => ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
}
