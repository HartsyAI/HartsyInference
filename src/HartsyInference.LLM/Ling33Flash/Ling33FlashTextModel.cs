using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.Ling33Flash;

/// <summary>Host generation adapter. Each active sequence owns independent KDA and latent caches.
/// Construction transfers checkpoint ownership to the model on success.</summary>
public sealed class Ling33FlashTextModel : HostReplayGenerationModel, IHostReferenceTextModel
{
    /// <summary>HF model type. The engine additionally pins the Ling-3.3-flash release metadata.</summary>
    public const string ModelType = "bailing_moe_v3_vl";

    private readonly HfQuantCheckpoint _checkpoint;
    private readonly JsonElement _config;
    private readonly Ling33FlashTextDecoder _projection;
    private readonly int _hidden;
    private readonly long _fixedCache, _positionCache;

    /// <summary>Adapts a mapped text checkpoint with its tokenizer and chat template to the host scheduler.</summary>
    public Ling33FlashTextModel(IBackend backend, HfQuantCheckpoint checkpoint, JsonElement config,
        ILlmTokenizer tokenizer, IChatTemplate template, int maxTokens)
        : this(backend, checkpoint, config, tokenizer, template, maxTokens,
            new HfConfigFields(config, "config", "Ling-3.3-flash").Object("text_config"))
    {
    }

    private Ling33FlashTextModel(IBackend backend, HfQuantCheckpoint checkpoint, JsonElement config,
        ILlmTokenizer tokenizer, IChatTemplate template, int maxTokens, HfConfigFields text)
        : base("Ling-3.3-flash", text.Int("vocab_size"), text.Int("hidden_size"), text.Int("num_hidden_layers"),
            backend, maxTokens, "Ling-3.3-flash", "Ling-3.3-flash supports unpadded text tokens only.", batchDecode: false)
    {
        ArgumentNullException.ThrowIfNull(tokenizer);
        ArgumentNullException.ThrowIfNull(template);
        Capabilities = Capabilities with { CanSkipFinalForward = true };
        Tokenizer = tokenizer;
        Template = template;
        _hidden = text.Int("hidden_size");
        int[] kinds = text.Ints("layer_group_size");
        int linear = kinds.Count(k => k == 1);
        long key = (long)text.Int("num_attention_heads") * text.Int("head_dim");
        _fixedCache = sizeof(float) * linear * key * (text.Int("head_dim") + 3L * (text.Int("short_conv_kernel_size") - 1));
        _positionCache = sizeof(float) * (kinds.Length - linear)
            * (text.Int("kv_lora_rank") + text.Int("qk_rope_head_dim") + 2L * text.Int("index_head_dim"));
        _checkpoint = checkpoint;
        _config = config.Clone();
        _projection = new Ling33FlashTextDecoder(backend, checkpoint, _config, maxTokens);
    }

    /// <inheritdoc/>
    public ILlmTokenizer Tokenizer { get; }

    /// <inheritdoc/>
    public IChatTemplate Template { get; }

    IGenerationModel IHostReferenceTextModel.Generation => this;

    /// <inheritdoc/>
    public override long EstimateSequenceBytes(int contextTokens) => _fixedCache + _positionCache * contextTokens;

    /// <inheritdoc/>
    protected override HostReplaySequenceState CreateReplayState(int capacity)
    {
        Ling33FlashTextDecoder decoder = new(OutputBackend, _checkpoint, _config, capacity);
        return new HostReplaySequenceState(capacity, _hidden,
            (ids, hidden, cancel) => decoder.ForwardHidden(ids, hidden, cancel), decoder.Reset, decoder.Dispose);
    }

    internal override bool InterruptibleDecode => true;

    /// <inheritdoc/>
    protected override void ProjectRows(ReadOnlySpan<float> hidden, int rows, Span<float> logits) =>
        ProjectRows(hidden, rows, logits, CancellationToken.None);

    private protected override void ProjectRows(ReadOnlySpan<float> hidden, int rows, Span<float> logits, CancellationToken cancel)
    {
        int vocab = logits.Length / rows;
        for (int i = 0; i < rows; i++)
            _projection.Project(hidden.Slice(i * _hidden, _hidden), cancel).AsSpan().CopyTo(logits.Slice(i * vocab, vocab));
    }

    /// <inheritdoc/>
    protected override void DisposeModel()
    {
        _projection.Dispose();
        _checkpoint.Dispose();
    }
}
