using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;
using HartsyInference.LLM.Transformer.Dsa;
using HartsyInference.LLM.Transformer.Kda;
using HartsyInference.ModelAssets.Checkpoints;

namespace HartsyInference.LLM.Ling33Flash;

/// <summary>Single-sequence Ling-3.3-flash text reference. Expands one decoder layer at a time and keeps only
/// its sequence caches between calls. The caller owns the backend and the memory-mapped HF checkpoint.</summary>
public sealed class Ling33FlashTextDecoder : IDisposable
{
    private readonly IBackend _backend;
    private readonly HfQuantCheckpoint _source;
    private readonly JsonElement _config;
    private readonly int _hidden, _vocab, _capacity;
    private readonly int[] _kinds;
    private readonly float _eps;
    private readonly KdaState?[] _kda;
    private readonly DsaAttentionState?[] _mla;
    private bool _disposed;

    /// <summary>Number of token positions cached by the sequence.</summary>
    public int Length { get; private set; }

    /// <summary>Accepts a complete local checkpoint. Choose a small capacity for short prompts to limit cache memory.</summary>
    public Ling33FlashTextDecoder(IBackend backend, HfQuantCheckpoint checkpoint, JsonElement config, int capacity)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(checkpoint);
        if (backend.Device != DeviceKind.Cpu)
            throw new NotSupportedException("The streaming Ling-3.3-flash text reference requires the CPU backend.");
        _backend = backend;
        _source = checkpoint;
        _config = config.Clone();
        HfConfigFields root = new(config, "config", "Ling-3.3-flash");
        HfConfigFields text = root.Object("text_config");
        if (root.OptionalString("model_type") != "bailing_moe_v3_vl" || text.OptionalString("model_type") != "bailing_hybrid"
            || text.Bool("use_attention_residual", false) || root.Bool("norm_query_embeds", false))
            throw new NotSupportedException("Expected a Ling text decoder with plain token embeddings and additive residuals.");
        _kinds = text.Ints("layer_group_size");
        int dense = text.Int("first_k_dense_replace");
        if (dense < 0 || dense > _kinds.Length || _kinds.Length == 0 || _kinds.Length != text.Int("num_hidden_layers")
            || _kinds.Any(k => k is not (0 or 1)) || _kinds.Take(dense).Contains(0))
            throw new InvalidDataException("Expected a dense KDA prefix followed by KDA and MLA expert layers.");
        if (capacity < 1 || capacity > text.Int("max_position_embeddings"))
            throw new ArgumentOutOfRangeException(nameof(capacity));
        _hidden = text.Int("hidden_size");
        _vocab = text.Int("vocab_size");
        _eps = (float)text.Double("rms_norm_eps");
        if (_hidden <= 0 || _vocab <= 0 || !float.IsFinite(_eps) || _eps <= 0)
            throw new InvalidDataException("Invalid Ling vocabulary, hidden size or norm epsilon.");
        Require("model.word_embeddings.weight", new(_vocab, _hidden));
        Require("lm_head.weight", new(_vocab, _hidden));
        Require("model.norm.weight", new(_hidden));
        _capacity = capacity;
        _kda = new KdaState?[_kinds.Length];
        _mla = new DsaAttentionState?[_kinds.Length];
    }

    /// <summary>Appends an unpadded sequence of token IDs. Returns the vocabulary logits of the last row.
    /// A failed layer or cancellation discards partially advanced caches to prevent mixing different histories.</summary>
    public float[] Forward(ReadOnlySpan<int> tokens, CancellationToken cancellationToken = default)
    {
        float[] hidden = new float[_hidden];
        ForwardHidden(tokens, hidden, cancellationToken, lastOnly: true);
        try
        {
            return Project(hidden, cancellationToken);
        }
        catch
        {
            Reset();
            throw;
        }
    }

    /// <summary>Writes all normalized hidden rows for the shared text generation pipeline.</summary>
    internal void ForwardHidden(ReadOnlySpan<int> tokens, Span<float> hidden, CancellationToken cancellationToken, bool lastOnly = false)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (tokens.IsEmpty || tokens.Length > _capacity - Length)
            throw new ArgumentException("Expected at least one token fitting in the remaining context.", nameof(tokens));
        foreach (int id in tokens)
            if ((uint)id >= _vocab) throw new ArgumentOutOfRangeException(nameof(tokens));
        cancellationToken.ThrowIfCancellationRequested();

        using Tensor rows = new(new TensorShape(tokens.Length, _hidden), DType.F32);
        using Tensor next = new(rows.Shape, DType.F32);
        using (Tensor embeddings = _source.Borrow("model.word_embeddings.weight"))
        {
            for (int t = 0; t < tokens.Length; t++)
            {
                using Tensor row = embeddings.SliceRows(tokens[t], 1);
                using Tensor value = row.CastTo(DType.F32);
                value.AsReadOnlySpan<float>().CopyTo(rows.AsSpan<float>()[(t * _hidden)..]);
            }
        }

        try
        {
            Tensor input = rows, output = next;
            for (int i = 0; i < _kinds.Length; i++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (_kinds[i] == 1)
                {
                    using Ling33FlashDenseLayer layer = new(_source, _config, i, allowExperts: true);
                    layer.Forward(_backend, input, output, _kda[i] ??= new KdaState(layer.Settings));
                }
                else
                {
                    RunMla(i, tokens.Length, input, output);
                }
                (input, output) = (output, input);
            }

            using Tensor selected = input.SliceRows(lastOnly ? tokens.Length - 1 : 0, lastOnly ? 1 : tokens.Length);
            using Tensor norm = _source.DequantizeF32("model.norm.weight");
            using Tensor final = new(selected.Shape, DType.F32);
            _backend.RmsNorm(final, selected, norm, _eps);
            final.AsReadOnlySpan<float>().CopyTo(hidden);
            Length += tokens.Length;
        }
        catch
        {
            Reset();
            throw;
        }
    }

    private void Require(string name, TensorShape shape)
    {
        if (!_source.Weights.TryGetValue(name, out HfQuantWeight? weight) || weight.Shape != shape
            || weight.Storage != HfWeightStorage.Plain
            || (weight.StoredDType != DType.F32 && weight.StoredDType != DType.BF16 && weight.StoredDType != DType.F16))
            throw new InvalidDataException($"Expected plain BF16, F16 or F32 '{name}' of shape {shape}.");
    }

    private void RunMla(int index, int tokens, Tensor input, Tensor output)
    {
        string prefix = $"model.layers.{index}.";
        Require(prefix + "input_layernorm.weight", new(_hidden));
        Require(prefix + "post_attention_layernorm.weight", new(_hidden));
        using Tensor inputNorm = _source.DequantizeF32(prefix + "input_layernorm.weight");
        using Tensor postNorm = _source.DequantizeF32(prefix + "post_attention_layernorm.weight");
        using Tensor normalized = new(input.Shape, DType.F32);
        using Tensor residual = new(input.Shape, DType.F32);
        _backend.RmsNorm(normalized, input, inputNorm, _eps);
        using (Ling33FlashMla layer = new(_backend, _source, _config, index, _capacity))
        {
            layer.Forward(normalized.AsReadOnlySpan<float>(), tokens, _mla[index] ??= layer.CreateState(), output.AsSpan<float>());
        }
        _backend.Add(residual, input, output);
        _backend.RmsNorm(normalized, residual, postNorm, _eps);
        using Tensor batched = normalized.Reshape(new TensorShape(1, tokens, _hidden));
        using Ling33FlashExperts experts = new(_source, _config, index);
        using Tensor delta = experts.Forward(_backend, batched);
        using Tensor unbatched = delta.Reshape(input.Shape);
        _backend.Add(output, residual, unbatched);
    }

    // Expanding the entire BF16 vocabulary head would require another 2.4 GiB.
    internal float[] Project(ReadOnlySpan<float> hidden, CancellationToken cancellationToken)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (hidden.Length != _hidden) throw new ArgumentException("Expected a single hidden row.", nameof(hidden));
        using Tensor final = HostMath.Tensor(hidden, 1, _hidden);
        using Tensor head = _source.Borrow("lm_head.weight");
        float[] logits = new float[_vocab];
        const int block = 2048;
        for (int start = 0; start < _vocab; start += block)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int count = Math.Min(block, _vocab - start);
            using Tensor slice = head.SliceRows(start, count);
            using Tensor weights = slice.CastTo(DType.F32);
            using Tensor projected = new(new TensorShape(1, count), DType.F32);
            _backend.Linear(projected, final, weights, null);
            projected.AsReadOnlySpan<float>().CopyTo(logits.AsSpan(start, count));
        }
        return logits;
    }

    /// <summary>Discards the active sequence and frees its caches.</summary>
    public void Reset()
    {
        foreach (KdaState? state in _kda) state?.Dispose();
        foreach (DsaAttentionState? state in _mla) state?.Dispose();
        Array.Clear(_kda);
        Array.Clear(_mla);
        Length = 0;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        Reset();
    }
}
