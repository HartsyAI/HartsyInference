using System.Globalization;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer.Quant;

namespace HartsyInference.LLM.Models.Mistral5;

/// <summary>CPU reference for the latent shortcut MoE and the parallel dense shared expert.</summary>
public sealed class Mistral5ShortcutMoe : IDisposable
{
    private readonly IBackend _backend;
    private readonly Mistral5Checkpoint _checkpoint;
    private readonly Mistral5Config _config;
    private readonly string _prefix;
    private readonly List<IDisposable> _owned = [];
    private readonly Mistral5Projection _gate, _latentDown, _latentUp, _sharedUp, _sharedDown;
    private readonly Tensor _bias, _latentNorm;
    private bool _disposed;

    /// <summary>Loads a shortcut MoE. The caller must retain the checkpoint for selected expert lookups.</summary>
    public Mistral5ShortcutMoe(IBackend backend, Mistral5Checkpoint checkpoint, int blockIndex)
        : this(backend, checkpoint, GetTargetPrefix(checkpoint, blockIndex), checkpoint.Config)
    {
    }

    /// <summary>Loads the routed and shared experts from an explicit layer namespace.</summary>
    internal Mistral5ShortcutMoe(IBackend backend, Mistral5Checkpoint checkpoint, string prefix, Mistral5Config config)
    {
        ArgumentNullException.ThrowIfNull(backend);
        if (backend.Device != DeviceKind.Cpu)
            throw new NotSupportedException("The Mistral 5 shortcut MoE reference currently requires a CPU backend.");
        _backend = backend;
        _checkpoint = checkpoint;
        _config = config;
        _prefix = prefix;

        int dim = _config.HiddenSize, latent = _config.ExpertLatentSize, expert = _config.ExpertIntermediateSize;
        try
        {
            _gate = Own(Mistral5Projection.Load(checkpoint, prefix + "gate", _config.Experts, dim));
            _latentDown = Own(Mistral5Projection.Load(checkpoint, prefix + "routed_expert_down_proj", latent, dim));
            _latentUp = Own(Mistral5Projection.Load(checkpoint, prefix + "routed_expert_up_proj", dim, latent));
            _sharedUp = Own(Mistral5Projection.Load(checkpoint, prefix + "shared_experts.w1", expert, dim));
            _sharedDown = Own(Mistral5Projection.Load(checkpoint, prefix + "shared_experts.w2", dim, expert));
            _bias = LoadVector(checkpoint, prefix + "router_biases", _config.Experts);
            _latentNorm = LoadVector(checkpoint, prefix + "routed_expert_norm.weight", latent);
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>Combines routed experts on the pre-mixer shortcut with the shared expert on the post-mixer input.</summary>
    public void Forward(Tensor output, Tensor shortcut, Tensor sharedInput)
        => Forward(output, shortcut, sharedInput, null);

    internal void Forward(Tensor output, Tensor shortcut, Tensor sharedInput, Mistral5ExpertWindow? expertWindow)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (shortcut.Shape.Rank != 2 || shortcut.Shape[1] != _config.HiddenSize || shortcut.Shape[0] <= 0
            || output.Shape != shortcut.Shape || sharedInput.Shape != shortcut.Shape || shortcut.DType != DType.F32
            || output.DType != DType.F32 || sharedInput.DType != DType.F32 || shortcut.Device != _backend.Device
            || output.Device != _backend.Device || sharedInput.Device != _backend.Device)
        {
            throw new ArgumentException("The Mistral 5 shortcut MoE needs matching F32 CPU [tokens, hidden] tensors.");
        }

        int tokens = checked((int)shortcut.Shape[0]);
        int latent = _config.ExpertLatentSize, expert = _config.ExpertIntermediateSize, top = _config.ExpertsPerToken;
        using Tensor logits = new(new TensorShape(tokens, _config.Experts), DType.F32);
        using Tensor indices = new(new TensorShape(tokens, top), DType.I32);
        using Tensor weights = new(indices.Shape, DType.F32);
        using Tensor routedInput = new(new TensorShape(tokens, latent), DType.F32);
        using Tensor routed = new(routedInput.Shape, DType.F32);
        using Tensor intermediate = new(new TensorShape(1, expert), DType.F32);
        using Tensor term = new(new TensorShape(1, latent), DType.F32);
        _gate.Forward(_backend, logits, shortcut);
        Mistral5Router.Route(_backend, _config, indices, weights, logits, _bias);
        _latentDown.Forward(_backend, routedInput, shortcut);
        ReadOnlySpan<int> ids = indices.AsReadOnlySpan<int>();
        ReadOnlySpan<float> factors = weights.AsReadOnlySpan<float>();
        for (int t = 0; t < tokens; t++)
        {
            using Tensor row = routedInput.SliceRows(t, 1);
            using Tensor result = routed.SliceRows(t, 1);
            for (int i = 0; i < top; i++)
            {
                int route = t * top + i;
                PackedMxfp4Expert e = _checkpoint.GetExpert(_prefix, _config, ids[route]);
                using Tensor up = e.Up.Packed, upScale = e.Up.Recipe.Scale!;
                using Tensor down = e.Down.Packed, downScale = e.Down.Recipe.Scale!;
                PackedMxfp4Expert selected = expertWindow?.Read(e) ?? e;
                Mistral5Expert.Forward(_backend, term, row, intermediate, selected, _config.FeedForwardClamp);
                if (i == 0)
                    _backend.Scale(result, term, factors[route]);
                else
                {
                    _backend.Scale(term, term, factors[route]);
                    _backend.Add(result, result, term);
                }
            }
        }
        _backend.RmsNorm(routed, routed, _latentNorm, _config.NormEpsilon);
        _latentUp.Forward(_backend, output, routed);

        using Tensor hidden = new(new TensorShape(tokens, expert), DType.F32);
        using Tensor shared = new(output.Shape, DType.F32);
        _sharedUp.Forward(_backend, hidden, sharedInput);
        Mistral5Expert.Activate(_backend, hidden, _config.FeedForwardClamp);
        _sharedDown.Forward(_backend, shared, hidden);
        _backend.Add(output, output, shared);
    }

    private static string GetTargetPrefix(Mistral5Checkpoint checkpoint, int blockIndex)
    {
        ArgumentNullException.ThrowIfNull(checkpoint);
        Mistral5Config config = checkpoint.Config;
        ArgumentOutOfRangeException.ThrowIfNegative(blockIndex);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(blockIndex, config.Blocks.Count);
        Mistral5Block block = config.Blocks[blockIndex];
        if (!block.UsesExperts)
            throw new ArgumentException("The selected block does not have a shortcut MoE.", nameof(blockIndex));
        return string.Create(CultureInfo.InvariantCulture, $"layers.{block.MixerSlot}.");
    }

    private Tensor LoadVector(Mistral5Checkpoint checkpoint, string key, int size)
    {
        using Tensor mapped = checkpoint.GetTensor(key);
        if (mapped.Shape != new TensorShape(size) || (mapped.DType != DType.BF16 && mapped.DType != DType.F32))
            throw new InvalidDataException($"Invalid Mistral 5 vector '{key}'.");
        return Own(mapped.CastTo(DType.F32));
    }

    private T Own<T>(T value) where T : IDisposable
    {
        _owned.Add(value);
        return value;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (IDisposable value in _owned)
            value.Dispose();
    }
}
