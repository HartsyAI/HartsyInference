using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Prompting.Dialects;
using HartsyInference.Engine.Features.DuoIntent;
using HartsyInference.Engine.Requests;
using HartsyInference.LLM.Models.Qwen3Vl;
using HartsyInference.LLM.Sampling;
using HartsyInference.ModelAssets.Duo;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Features;

/// <summary>Ideogram 4.6 dev's magic prompt: a LoRA on the Qwen3-VL-8B the pipeline encodes prompts with, which writes a short request out as
/// the JSON caption the transformer was trained on (the reference's <c>Qwen3VlLoraMagicPrompt</c>). Text-to-image takes two answers, a brief and
/// then the caption; an edit takes one, with the reference images in front of the model.</summary>
/// <remarks>The adapter folder is <c>magic_prompt_lora/</c> of an Ideogram 4.6 repository, or one with ComfyUI's LoRA file in place of the adapter pair
/// (<see cref="Ideogram46MagicPromptLora"/>). It also holds the system prompts the LoRA was trained
/// with and its sampling settings, so neither is copied here. The base weights come from the encoder file, which has to include the vision tower
/// and <c>lm_head</c>; the ComfyUI INT8 build does.</remarks>
public sealed class Ideogram46MagicPrompt : IIdeogram46MagicPrompt
{
    /// <summary>The reference's cap on one answer.</summary>
    public const int MaxNewTokens = 4096;

    private const int ReferenceMaxSide = 1024;
    private const string Brief = "text_to_image_brief", Caption = "text_to_image_caption", Edit = "image_to_image";

    /// <summary>The refusal for an INT8 encoder under the magic prompt's LoRA: the packed INT8 decode step disagrees with the CPU (1.35 relative RMS on
    /// the INT8 test; see ROADMAP). Until that is fixed the bf16 encoder is the one to use.</summary>
    internal const string Int8LoraRefusal = "The magic prompt over an INT8 Qwen3-VL encoder with its LoRA is refused on the GPU: its decode step "
        + "disagrees with the CPU (1.35 relative RMS). Ideogram 4.6 has no other encoder in the engine yet, so the magic prompt is unavailable there "
        + "until that is fixed.";

    /// <summary>Refuses an encoder file that carries ComfyUI's INT8 layout (a <c>.comfy_quant</c> per projection).</summary>
    /// <exception cref="NotSupportedException">The file is INT8; <see cref="Int8LoraRefusal"/>.</exception>
    internal static void RefuseInt8Encoder(string encoderPath)
    {
        using SafeTensorsLoader loader = new();
        loader.Load(encoderPath);
        if (loader.Descriptors.Keys.Any(key => key.EndsWith(".comfy_quant", StringComparison.Ordinal)))
        {
            throw new NotSupportedException(Int8LoraRefusal);
        }
    }

    /// <summary>The fields of <c>Qwen/Qwen3-VL-8B-Instruct</c>'s <c>config.json</c> (Apache-2.0) the loader reads; a single-file encoder ships none.</summary>
    internal const string Qwen3Vl8BConfig = """
        {
          "model_type": "qwen3_vl", "image_token_id": 151655, "video_token_id": 151656, "vision_start_token_id": 151652, "vision_end_token_id": 151653,
          "text_config": {
            "hidden_size": 4096, "num_hidden_layers": 36, "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
            "intermediate_size": 12288, "vocab_size": 151936, "max_position_embeddings": 262144, "rope_theta": 5000000, "rms_norm_eps": 1e-06,
            "attention_bias": false, "rope_scaling": { "mrope_interleaved": true, "mrope_section": [24, 20, 20], "rope_type": "default" }
          },
          "vision_config": {
            "depth": 27, "hidden_size": 1152, "intermediate_size": 4304, "num_heads": 16, "num_position_embeddings": 2304, "out_hidden_size": 4096,
            "patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 2, "in_channels": 3, "hidden_act": "gelu_pytorch_tanh",
            "deepstack_visual_indexes": [8, 16, 24]
          }
        }
        """;

    private readonly Qwen3VlChatModel _chat;
    private readonly IReadOnlyDictionary<string, string> _systemPrompts;
    private readonly SamplingOptions _sampling;
    private int _disposed;

    private Ideogram46MagicPrompt(Qwen3VlChatModel chat, IReadOnlyDictionary<string, string> systemPrompts, SamplingOptions sampling)
    {
        _chat = chat;
        _systemPrompts = systemPrompts;
        _sampling = sampling;
    }

    /// <summary>The prompt tokens the language model has read, over all its answers.</summary>
    public int TokensIn { get; private set; }

    /// <summary>The tokens it has written.</summary>
    public int TokensOut { get; private set; }

    /// <summary>One answer of the language model to a system prompt and a user text, with the reference images in front of the text.</summary>
    internal delegate string Answer(string systemPrompt, string userText);

    /// <summary>Opens the adapter in <paramref name="adapterFolder"/> over the encoder at <paramref name="encoderPath"/>.</summary>
    /// <param name="configJson">The base model's config when it is not Qwen3-VL-8B.</param>
    /// <exception cref="FileNotFoundException">The folder lacks one of the adapter's files.</exception>
    public static Ideogram46MagicPrompt Open(string adapterFolder, string encoderPath, IBackend backend, string? configJson = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(adapterFolder);
        ArgumentException.ThrowIfNullOrEmpty(encoderPath);
        ArgumentNullException.ThrowIfNull(backend);
        RefuseInt8Encoder(encoderPath);
        foreach (string file in new[] { "system_prompts.json", "generation_config.json", "tokenizer.json" })
        {
            if (!File.Exists(Path.Combine(adapterFolder, file)))
                throw new FileNotFoundException($"'{adapterFolder}' has no {file}. The magic prompt needs system_prompts.json, generation_config.json and tokenizer.json from the magic_prompt_lora folder of an Ideogram 4.6 repository, beside its LoRA.", file);
        }
        IReadOnlyDictionary<string, string> systemPrompts = ReadSystemPrompts(File.ReadAllText(Path.Combine(adapterFolder, "system_prompts.json")));
        SamplingOptions sampling = ReadSampling(File.ReadAllText(Path.Combine(adapterFolder, "generation_config.json")));
        ILlmTokenizer tokenizer;
        using (FileStream stream = File.OpenRead(Path.Combine(adapterFolder, "tokenizer.json"))) tokenizer = HfTokenizerJson.LoadByteLevelBpe(stream);
        configJson ??= Qwen3Vl8BConfig;
        // The chat model reads no processor_config.json; its defaults (mean and std 0.5, 65,536 to 16,777,216 pixels) are the values in the adapter folder's.
        // The chat model takes the factors over, also when it fails to open.
        Ideogram46MagicPromptLora lora = Ideogram46MagicPromptLora.Open(adapterFolder);
        Qwen3VlChatModel chat = Qwen3VlChatModel.Open(adapterFolder, backend, new Qwen3VlChatModelOptions
        {
            WeightsPath = encoderPath, ConfigJson = configJson, Tokenizer = tokenizer, TextAdapter = new Qwen3VlTextAdapter { Deltas = lora.Text }, VisionDeltas = lora.Vision,
        });
        return new Ideogram46MagicPrompt(chat, systemPrompts, sampling);
    }

    /// <summary>The caption for <paramref name="prompt"/>: a text-to-image caption framed for the given size, or with
    /// <paramref name="references"/> the instruction caption of an edit.</summary>
    /// <exception cref="InvalidDataException">The model's answer was not the JSON it was trained to write, or was cut off.</exception>
    public string Expand(string prompt, int width, int height, IReadOnlyList<ImageData> references, ulong seed, CancellationToken cancel = default)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        ArgumentNullException.ThrowIfNull(references);
        List<Qwen3VlEncodedVision> encoded = [];
        try
        {
            foreach (ImageData reference in references)
            {
                using Tensor pixels = ToVisionInput(reference);
                encoded.Add(_chat.EncodeImage(pixels));
            }
            string images = string.Concat(encoded.SelectMany(e => e.Blocks).Select(b => Qwen3VlPrompt.Image(b.MergedHeight * b.MergedWidth)));
            Qwen3VlVisualFeatures[] visuals = [.. encoded.SelectMany(e => e.Blocks)];
            SamplingOptions sampling = _sampling with { Seed = seed };
            return Run(_systemPrompts, prompt, width, height, [.. references.Select(r => (r.Width, r.Height))], (system, user) =>
            {
                int[] ids = _chat.Tokenizer!.Encode(Qwen3VlPrompt.UserTurn(images + user, system), addSpecial: true);
                Qwen3VlGeneration answer = _chat.Generate(ids, visuals, MaxNewTokens, sampling, cancel: cancel);
                TokensIn += answer.PromptTokens;
                TokensOut += answer.Tokens.Count;
                Logs.Info($"[Ideogram4] Magic prompt: {answer.PromptTokens} tokens in, {answer.Tokens.Count} out.");
                return !answer.HitTokenLimit ? answer.Text
                    : throw new InvalidDataException($"The magic prompt's answer was cut off at {MaxNewTokens} tokens; try another seed or a shorter request.");
            });
        }
        finally
        {
            foreach (Qwen3VlEncodedVision vision in encoded) vision.Dispose();
        }
    }

    /// <summary>The calls the LoRA was trained on (the reference's <c>expand_as_trained</c>), through <paramref name="answer"/>.</summary>
    internal static string Run(IReadOnlyDictionary<string, string> systemPrompts, string prompt, int width, int height,
        IReadOnlyList<(int Width, int Height)> references, Answer answer)
    {
        if (references.Count > 0)
            return Ideogram46Captions.ParseInstruction(answer(systemPrompts[Edit], Ideogram46Captions.EditTurn(prompt, references)));
        string brief = Ideogram46Captions.ParseBrief(answer(systemPrompts[Brief], Ideogram46Captions.TextToImageTurn(width, height, prompt)));
        return Ideogram46Captions.ParseCaption(answer(systemPrompts[Caption], Ideogram46Captions.TextToImageTurn(width, height, brief)));
    }

    /// <summary><c>system_prompts.json</c>: each of the three prompts under its name, as <c>{"text": ...}</c>.</summary>
    internal static IReadOnlyDictionary<string, string> ReadSystemPrompts(string json)
    {
        using JsonDocument document = JsonDocument.Parse(json);
        Dictionary<string, string> prompts = new(StringComparer.Ordinal);
        foreach (string name in new[] { Brief, Caption, Edit })
        {
            if (!document.RootElement.TryGetProperty(name, out JsonElement entry) || !entry.TryGetProperty("text", out JsonElement text))
                throw new InvalidDataException($"system_prompts.json has no '{name}' text.");
            prompts[name] = text.GetString()!;
        }
        return prompts;
    }

    /// <summary>The sampling settings of a Hugging Face <c>generation_config.json</c>.</summary>
    internal static SamplingOptions ReadSampling(string json)
    {
        using JsonDocument document = JsonDocument.Parse(json);
        JsonElement root = document.RootElement;
        float Number(string name, float fallback) => root.TryGetProperty(name, out JsonElement v) && v.ValueKind == JsonValueKind.Number ? v.GetSingle() : fallback;
        return new SamplingOptions
        {
            Greedy = !root.TryGetProperty("do_sample", out JsonElement sample) || sample.ValueKind != JsonValueKind.True,
            Temperature = Number("temperature", 1f), TopK = (int)Number("top_k", 0f), TopP = Number("top_p", 1f), RepetitionPenalty = Number("repetition_penalty", 1f),
        };
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 0) _chat.Dispose();
    }

    /// <summary>A reference as the model sees it: at most 1024 pixels on the long side. Training also re-encoded a shrunk one as JPEG at quality 90,
    /// which is left out here.</summary>
    private static Tensor ToVisionInput(ImageData image)
    {
        (int width, int height) = FeatureImaging.PilThumbnailSize(image.Width, image.Height, ReferenceMaxSide);
        byte[] rgb = width == image.Width && height == image.Height ? image.Rgb : FeatureImaging.ResizeRgb24BicubicPil(image, width, height);
        Tensor batch = FeatureImaging.RgbToTensorZeroOne(rgb, width, height);
        using (batch)
        {
            return batch.Reshape(new TensorShape(3, height, width)).To(batch.Device);
        }
    }
}
