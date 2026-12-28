using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Transformer;
using HartsyInference.LLM.Transformer.Dsa;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.GlmLoop;

/// <summary>Text-only generation on a CPU backend with the checkpoint's byte-level tokenizer and chat template.
/// The model owns its local mappings. The caller owns the backend and every sequence it creates.</summary>
public sealed class GlmLoopTextModel : HostReplayGenerationModel, IHostReferenceTextModel
{
    /// <summary>Root model type of GLM-5.4.</summary>
    public const string ModelType = "glm_loop";

    private readonly GlmLoopTextDecoder _decoder;
    private readonly GlmLoopCheckpoint _source;
    private readonly GlmLoopTextConfig _config;

    /// <inheritdoc />
    public ILlmTokenizer Tokenizer { get; }

    /// <inheritdoc />
    public IChatTemplate Template { get; }

    IGenerationModel IHostReferenceTextModel.Generation => this;

    private GlmLoopTextModel(IBackend backend, GlmLoopTextConfig config, GlmLoopCheckpoint source, ILlmTokenizer tokenizer,
        IChatTemplate template, int capacity, CancellationToken cancel)
        : base("GLM-5.4", config.Vocabulary, config.Attention.Dim, config.Schedule.Plan.Slots, backend, capacity,
            "GLM-5.4", "GLM-5.4 accepts text token IDs only.", batchDecode: false)
    {
        Capabilities = Capabilities with { CanSkipFinalForward = true };
        Tokenizer = tokenizer;
        Template = template;
        _source = source;
        _config = config;
        _decoder = new GlmLoopTextDecoder(backend, config, source, capacity, cancel);
    }

    /// <summary>Open a local text model on the caller's CPU backend. No assets are downloaded.</summary>
    public static GlmLoopTextModel Load(IBackend backend, string directory, int capacity) =>
        Load(backend, directory, capacity, null, null, CancellationToken.None);

    /// <summary>Reads the prompt assets before mapping weights so admission can use the actual prompt length.</summary>
    internal static (ILlmTokenizer Tokenizer, IChatTemplate Template) ReadPromptAssets(string directory, string? template = null)
    {
        using JsonDocument json = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(directory, "config.json")));
        GlmLoopTextConfig config = new(json.RootElement);
        return ReadPromptAssets(directory, json.RootElement, config.Vocabulary, template);
    }

    private static (ILlmTokenizer Tokenizer, IChatTemplate Template) ReadPromptAssets(string directory, JsonElement json, int vocabulary,
        string? template = null)
    {
        HfConfigFields root = new(json, "config", "GLM loop");
        int[] stops = root.Ints("eos_token_id");
        if (stops.Length == 0 || stops.Any(id => (uint)id >= (uint)vocabulary))
            throw new InvalidDataException("GLM-5.4 needs end token IDs in its vocabulary.");
        (string? bos, string? eos) = HfChatAssets.SpecialTokenLiterals(directory);
        return HfChatAssets.Load(directory, stops, bos, eos, hfWhitespace: true, template);
    }

    /// <summary>Reuses the tokenizer and template used for admission when supplied.</summary>
    internal static GlmLoopTextModel Load(IBackend backend, string directory, int capacity, ILlmTokenizer? tokenizer,
        IChatTemplate? template, CancellationToken cancel, Func<GlmLoopCheckpoint>? open = null)
    {
        ArgumentNullException.ThrowIfNull(backend);
        cancel.ThrowIfCancellationRequested();
        if (backend.Device != DeviceKind.Cpu) throw new NotSupportedException("GLM-5.4 currently requires a CPU backend.");
        using JsonDocument json = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(directory, "config.json")));
        GlmLoopTextConfig config = new(json.RootElement);
        if (capacity < 1 || capacity > config.MaxPositions) throw new ArgumentOutOfRangeException(nameof(capacity));
        if (tokenizer is null && template is null)
            (tokenizer, template) = ReadPromptAssets(directory, json.RootElement, config.Vocabulary);
        ArgumentNullException.ThrowIfNull(tokenizer);
        ArgumentNullException.ThrowIfNull(template);
        cancel.ThrowIfCancellationRequested();
        GlmLoopCheckpoint source = open is null ? new(directory) : open();
        try
        {
            return new GlmLoopTextModel(backend, config, source, tokenizer, template, capacity, cancel);
        }
        catch
        {
            source.Dispose();
            throw;
        }
    }

    /// <summary>F32 absorption and expansion matrices retained once per physical layer across all visits.</summary>
    internal long FoldedBytes => checked(_config.Schedule.Plan.PhysicalLayers * (long)_config.Attention.Heads
        * (_config.Attention.QkNopeDim + _config.Attention.VDim) * _config.Attention.KvLoraRank * sizeof(float));

    /// <inheritdoc />
    public override long EstimateSequenceBytes(int contextTokens)
    {
        // Each visit stores its latent. Charging all visits for index keys bounds even repeated and shared layers.
        DsaAttentionSettings attention = _config.Attention;
        return checked((long)contextTokens * Info.NumLayers * (attention.LatentDim + attention.Indexer!.HeadDim) * sizeof(float));
    }

    /// <inheritdoc />
    protected override HostReplaySequenceState CreateReplayState(int capacity)
    {
        DsaAttentionState[] states = _decoder.CreateStates(capacity);
        return new HostReplaySequenceState(capacity, Info.HiddenSize, Forward, Reset, Release);

        void Forward(ReadOnlySpan<int> ids, Span<float> hidden, CancellationToken cancel)
        {
            // Limit the simultaneous attention, expert and residual rows for a long prefill.
            const int chunk = 32;
            for (int start = 0; start < ids.Length; start += chunk)
            {
                ReadOnlySpan<int> part = ids.Slice(start, Math.Min(chunk, ids.Length - start));
                using Tensor result = _decoder.Append(part, states, project: false, cancel);
                result.AsReadOnlySpan<float>().CopyTo(hidden.Slice(start * Info.HiddenSize));
            }
        }

        void Reset()
        {
            foreach (DsaAttentionState state in states) state.Reset();
        }

        void Release()
        {
            foreach (DsaAttentionState state in states) state.Dispose();
        }
    }

    internal override bool InterruptibleDecode => true;

    /// <inheritdoc />
    protected override void ProjectRows(ReadOnlySpan<float> hidden, int rows, Span<float> logits) =>
        ProjectRows(hidden, rows, logits, CancellationToken.None);

    private protected override void ProjectRows(ReadOnlySpan<float> hidden, int rows, Span<float> logits, CancellationToken cancel)
    {
        using Tensor input = HostMath.Tensor(hidden, rows, Info.HiddenSize);
        using Tensor output = new(new TensorShape(rows, Info.VocabSize), DType.F32);
        _decoder.Project(output, input, cancel);
        output.AsReadOnlySpan<float>().CopyTo(logits);
    }

    /// <inheritdoc />
    protected override void DisposeModel()
    {
        _decoder.Dispose();
        _source.Dispose();
    }
}
