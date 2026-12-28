using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;
using HartsyInference.LLM.Transformer.Kda;
using HartsyInference.ModelAssets.Checkpoints;

namespace HartsyInference.LLM.Ling33Flash;

/// <summary>One of Ling-3.3-flash's initial dense decoder layers. The host F32 reference keeps the direct forget
/// projection folded and the causal convolution and recurrence state separate for each sequence.</summary>
public sealed class Ling33FlashDenseLayer : IDisposable
{
    private readonly List<Tensor> _owned = [];
    private readonly KdaWeights _attention;
    private readonly Tensor _inputNorm, _postNorm;
    private readonly Tensor? _gate, _up, _down;
    private readonly Ling33FlashExperts? _experts;
    private readonly int _intermediate;
    private readonly float _epsilon;
    private bool _disposed;

    /// <summary>Attention dimensions for creating a per-sequence <see cref="KdaState"/>.</summary>
    public KdaSettings Settings { get; }

    /// <summary>Materializes a single dense layer from the original model root config and native HF tensor names.
    /// The checkpoint may be disposed after construction. Sparse FFNs and MLA are rejected before reading any weights.</summary>
    public Ling33FlashDenseLayer(HfQuantCheckpoint checkpoint, JsonElement config, int layerIndex)
        : this(checkpoint, config, layerIndex, allowExperts: false)
    {
    }

    /// <summary>All KDA layers use the same attention. The text decoder supplies a streamed FFN after the dense prefix.</summary>
    internal Ling33FlashDenseLayer(HfQuantCheckpoint checkpoint, JsonElement config, int layerIndex, bool allowExperts)
    {
        ArgumentNullException.ThrowIfNull(checkpoint);
        HfConfigFields root = new(config, "config", "Ling-3.3-flash");
        HfConfigFields text = root.Object("text_config");
        if (root.OptionalString("model_type") != "bailing_moe_v3_vl" || text.OptionalString("model_type") != "bailing_hybrid")
            throw new InvalidDataException("Ling-3.3-flash requires a BailingMoeV3VL checkpoint with bailing_hybrid text.");
        int[] kinds = text.Ints("layer_group_size");
        if (kinds.Length != text.Int("num_hidden_layers") || kinds.Any(kind => kind is not (0 or 1)))
            throw new InvalidDataException("Ling-3.3-flash requires one KDA or MLA marker per layer.");
        if ((uint)layerIndex >= kinds.Length)
            throw new ArgumentOutOfRangeException(nameof(layerIndex));
        bool sparse = layerIndex >= text.Int("first_k_dense_replace");
        if (kinds[layerIndex] != 1 || (sparse && !allowExperts))
            throw new NotSupportedException($"Ling-3.3-flash layer {layerIndex} is not a dense KDA layer.");
        if (!text.Bool("no_kda_lora", false) || !text.Bool("kda_safe_gate", false)
            || text.Bool("use_attention_residual", false) || text.Bool("use_power_adaptive_activation", false)
            || text.OptionalString("hidden_act") != "silu")
            throw new NotSupportedException("Expected direct KDA gates, a bounded decay, additive residuals and a SiLU FFN.");

        int hidden = text.Int("hidden_size");
        _intermediate = text.Int("intermediate_size");
        _epsilon = (float)text.Double("rms_norm_eps");
        Settings = new KdaSettings(hidden, text.Int("num_attention_heads"), text.Int("head_dim"),
            text.Int("short_conv_kernel_size"), 0, (float)text.Double("kda_lower_bound"));
        if (hidden <= 0 || _intermediate <= 0 || Settings.Heads <= 0 || Settings.HeadDim <= 0 || Settings.ConvKernel < 2
            || !float.IsFinite(_epsilon) || _epsilon <= 0 || !float.IsFinite(Settings.GateLowerBound) || Settings.GateLowerBound >= 0
            || (long)Settings.Heads * Settings.HeadDim > int.MaxValue / 3)
            throw new InvalidDataException("Invalid Ling-3.3-flash dense decoder dimensions or normalization settings.");

        string prefix = $"model.layers.{layerIndex}.";
        try
        {
            _inputNorm = Own(Read("input_layernorm.weight", new(hidden)));
            _postNorm = Own(Read("post_attention_layernorm.weight", new(hidden)));
            _attention = LoadAttention();
            if (sparse)
            {
                _experts = new Ling33FlashExperts(checkpoint, config, layerIndex);
            }
            else
            {
                _gate = Own(Read("mlp.gate_proj.weight", new(_intermediate, hidden)));
                _up = Own(Read("mlp.up_proj.weight", new(_intermediate, hidden)));
                _down = Own(Read("mlp.down_proj.weight", new(hidden, _intermediate)));
            }
        }
        catch
        {
            Dispose();
            throw;
        }

        Tensor Read(string name, TensorShape shape)
        {
            string key = prefix + name;
            if (!checkpoint.Weights.TryGetValue(key, out HfQuantWeight? entry) || entry.Shape != shape)
                throw new InvalidDataException($"Expected Ling-3.3-flash tensor '{key}' of shape {shape}.");
            return checkpoint.DequantizeF32(key);
        }

        // Copy one projection at a time into the final layout to avoid three more expanded FP8 matrices.
        Tensor Stack(string suffix, int columns, bool taps)
        {
            Tensor fused = Own(new Tensor(new TensorShape(Settings.ConvDim, columns), DType.F32));
            int offset = 0;
            TensorShape shape = taps ? new(Settings.KeyDim, 1, columns) : new(Settings.KeyDim, columns);
            foreach (char component in "qkv")
            {
                using Tensor part = Read($"attention.{component}_{suffix}.weight", shape);
                part.AsReadOnlySpan<float>().CopyTo(fused.AsSpan<float>()[offset..]);
                offset += checked((int)part.ElementCount);
            }
            return fused;
        }

        KdaWeights LoadAttention()
        {
            int key = Settings.KeyDim;
            using Tensor log = Read("attention.A_log", new(Settings.Heads));
            Tensor dt = Own(Read("attention.dt_bias", new(key)));
            Tensor projection = Own(Read("attention.f_proj.weight", new(key, hidden)));
            float[] channels = new float[key];
            for (int head = 0; head < Settings.Heads; head++)
                channels.AsSpan(head * Settings.HeadDim, Settings.HeadDim).Fill(log.AsReadOnlySpan<float>()[head]);
            KdaLayer.FoldForgetGateInPlace(projection.AsSpan<float>(), channels, dt.AsSpan<float>(), hidden);
            return new KdaWeights(
                QkvProj: Stack("proj", hidden, false),
                ConvTaps: Stack("conv1d", Settings.ConvKernel, true),
                ForgetDown: null,
                ForgetUp: projection,
                ForgetBias: dt,
                BetaProj: Own(Read("attention.b_proj.weight", new(Settings.Heads, hidden))),
                OutGateProj: Own(Read("attention.g_proj.weight", new(key, hidden))),
                OutNorm: Own(Read("attention.o_norm.weight", new(Settings.HeadDim))),
                OutProj: Own(Read("attention.o_proj.weight", new(hidden, key))));
        }
    }

    /// <summary>Runs one unpadded F32 sequence of shape <c>[tokens, hidden]</c>, updating the supplied state.</summary>
    public void Forward(IBackend backend, Tensor input, Tensor output, KdaState state)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(input);
        ArgumentNullException.ThrowIfNull(output);
        ArgumentNullException.ThrowIfNull(state);
        if (input.Shape.Rank != 2 || input.Shape[1] != Settings.Hidden || input.Shape[0] <= 0 || input.Shape != output.Shape
            || input.DType != DType.F32 || output.DType != DType.F32)
            throw new ArgumentException($"Expected matching F32 [tokens, {Settings.Hidden}] input and output.");
        if (state.History.Shape != new TensorShape(Settings.ConvKernel - 1, Settings.ConvDim)
            || state.Recurrent.Shape != new TensorShape(Settings.Heads, Settings.HeadDim, Settings.HeadDim))
            throw new ArgumentException("The KDA state does not match this Ling layer.", nameof(state));

        using Tensor normalized = new(input.Shape, DType.F32);
        using Tensor delta = new(input.Shape, DType.F32);
        using Tensor residual = new(input.Shape, DType.F32);
        backend.RmsNorm(normalized, input, _inputNorm, _epsilon);
        KdaLayer.Forward(backend, Settings, _attention, normalized, delta, state, _epsilon, l2Eps: 1e-6f);
        backend.Add(residual, input, delta);
        backend.RmsNorm(normalized, residual, _postNorm, _epsilon);

        TensorShape batched = new(1, input.Shape[0], Settings.Hidden);
        using Tensor rows = normalized.Reshape(batched);
        if (_experts is not null)
        {
            using Tensor mixed = _experts.Forward(backend, rows);
            using Tensor unbatched = mixed.Reshape(input.Shape);
            backend.Add(output, residual, unbatched);
            return;
        }
        using Tensor result = delta.Reshape(batched);
        DenseGluFfn.Apply(backend, rows, _gate!, _up!, _down!, result, _intermediate, ActivationKind.Silu, 0f, 0f);
        backend.Add(output, residual, delta);
    }

    private Tensor Own(Tensor tensor)
    {
        _owned.Add(tensor);
        return tensor;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _experts?.Dispose();
        foreach (Tensor tensor in _owned) tensor.Dispose();
        _owned.Clear();
    }
}
