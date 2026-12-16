using HartsyInference.Core.Configuration;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.PyTorch;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.ThreeD.Models.TrellisV2;

/// <summary>The F32 weights of one TRELLIS.2 or Pixal3D flow checkpoint, checked against its <see cref="Trellis2FlowConfig"/>.
/// TRELLIS.2 tensors are BF16 and Pixal3D's F32; each is widened once at load, which is exact. Owns the safetensors mapping and
/// every widened copy.</summary>
public sealed class Trellis2FlowWeights : IDisposable
{
    /// <summary>The dense flow's complex RoPE buffer that upstream saves with the weights; <see cref="Trellis2RopeTable"/> rebuilds it.</summary>
    private const string RopePhasesKey = "rope_phases";

    private readonly List<IDisposable> _loaders;
    private readonly List<Tensor> _owned;
    private bool _disposed;

    private Trellis2FlowWeights(Trellis2FlowConfig config, Dictionary<string, Tensor> tensors, List<IDisposable> loaders, List<Tensor> owned)
    {
        Config = config;
        Tensors = tensors;
        _loaders = loaders;
        _owned = owned;
    }

    public Trellis2FlowConfig Config { get; }

    /// <summary>The tensors by upstream checkpoint key, all F32.</summary>
    public IReadOnlyDictionary<string, Tensor> Tensors { get; }

    /// <summary>Opens <paramref name="safetensorsPath"/> with the architecture in its <c>.json</c> sidecar and checks every tensor.</summary>
    /// <exception cref="FileNotFoundException">The checkpoint or its sidecar is missing.</exception>
    /// <exception cref="HartsyInferenceException">A tensor is missing, mis-shaped, or not in the architecture.</exception>
    /// <param name="linearDType">What the transformer blocks' linear weights (the 1.3 B parameters) are held as: F32 (exact widening of the checkpoint),
    /// F16 or BF16 (half the memory; the GEMM then runs in 16 bits with F32 accumulation). Null follows <see cref="EngineKnobs.FlowF16Weights"/>:
    /// F16 when set, otherwise F32. Norm gains, biases, modulation and the small embedder and output layers stay F32.</param>
    public static Trellis2FlowWeights Load(string safetensorsPath, DType? linearDType = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(safetensorsPath);
        if (!File.Exists(safetensorsPath))
            throw new FileNotFoundException($"TRELLIS.2 flow checkpoint not found: '{safetensorsPath}'.", safetensorsPath);
        string sidecar = Path.ChangeExtension(safetensorsPath, ".json");
        if (!File.Exists(sidecar))
            throw new FileNotFoundException($"TRELLIS.2 flow config not found beside the checkpoint: '{sidecar}'.", sidecar);
        Trellis2FlowConfig config = Trellis2FlowConfig.FromJson(File.ReadAllText(sidecar));

        SafeTensorsLoader loader = new();
        List<Tensor> owned = [];
        try
        {
            loader.Load(safetensorsPath);
            return FromTensors(config, ReadTensors(loader), [loader], owned, linearDType ?? (EngineKnobs.FlowF16Weights.Value ? DType.F16 : DType.F32));
        }
        catch
        {
            foreach (Tensor t in owned)
                t.Dispose();
            loader.Dispose();
            throw;
        }
    }

    /// <summary>Opens a torch zip checkpoint (<c>.pt</c>, a plain state dict as Grog3D's flows ship) for an architecture given in code, and checks every tensor. The dense flow's
    /// complex <c>rope_phases</c> buffer is not read. Tensors are read one at a time, the transformer blocks' linear weights straight to <paramref name="linearDType"/>, so the
    /// peak is the final size, not the file's.</summary>
    /// <param name="config">The architecture; a <c>.pt</c> carries none.</param>
    /// <param name="linearDType">As for <see cref="Load"/>.</param>
    /// <exception cref="FileNotFoundException">The checkpoint is missing.</exception>
    /// <exception cref="HartsyInferenceException">A tensor is missing, mis-shaped, or not in the architecture.</exception>
    public static Trellis2FlowWeights LoadPickle(string checkpointPath, Trellis2FlowConfig config, DType? linearDType = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(checkpointPath);
        ArgumentNullException.ThrowIfNull(config);
        if (!File.Exists(checkpointPath))
            throw new FileNotFoundException($"TRELLIS.2 flow checkpoint not found: '{checkpointPath}'.", checkpointPath);
        DType narrow = linearDType ?? (EngineKnobs.FlowF16Weights.Value ? DType.F16 : DType.F32);
        PytorchPickleLoader loader = new();
        List<Tensor> owned = [];
        try
        {
            loader.OpenLazy(checkpointPath);
            Dictionary<string, Tensor> tensors = new(loader.Descriptors.Count, StringComparer.Ordinal);
            foreach (KeyValuePair<string, PytorchTensorDescriptor> entry in loader.Descriptors)
            {
                if (entry.Key == RopePhasesKey)
                {
                    // Upstream's forward reads this buffer, the engine rebuilds it: refuse a file whose stored phases are not the rebuilt ones.
                    if (config.Dense)
                    {
                        using Tensor stored = loader.ReadTensor(entry.Key);
                        double worst = RopePhasesDifference(config, stored);
                        if (!(worst <= RopePhasesTolerance))
                            throw new HartsyInferenceException(
                                $"'{checkpointPath}' stores RoPE phases that differ from the rebuilt table by {worst:E2} (tolerance {RopePhasesTolerance:E0}); the engine does not read the stored ones.");
                    }

                    continue;
                }

                bool linear = narrow != DType.F32 && entry.Key.StartsWith("blocks.", StringComparison.Ordinal)
                    && entry.Key.EndsWith(".weight", StringComparison.Ordinal) && entry.Value.Shape.Rank == 2;
                Tensor t = loader.ReadTensor(entry.Key, linear ? narrow : DType.F32);
                owned.Add(t);
                tensors[entry.Key] = t;
            }

            return FromTensors(config, tensors, [loader], owned, narrow);
        }
        catch
        {
            foreach (Tensor t in owned)
                t.Dispose();
            loader.Dispose();
            throw;
        }
    }

    /// <summary>Checks and widens already-loaded <paramref name="tensors"/>; <paramref name="loaders"/> are released with the result.</summary>
    public static Trellis2FlowWeights FromTensors(
        Trellis2FlowConfig config, IReadOnlyDictionary<string, Tensor> tensors, IEnumerable<IDisposable>? loaders = null,
        DType? linearDType = null)
        => FromTensors(config, tensors, [.. loaders ?? []], [], linearDType ?? DType.F32);

    private static Trellis2FlowWeights FromTensors(
        Trellis2FlowConfig config, IReadOnlyDictionary<string, Tensor> tensors, List<IDisposable> loaders, List<Tensor> owned,
        DType linearDType)
    {
        if (linearDType != DType.F32 && linearDType != DType.F16 && linearDType != DType.BF16)
            throw new ArgumentOutOfRangeException(nameof(linearDType), linearDType, "Flow linear weights are held as F32, F16 or BF16.");
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(tensors);
        IReadOnlyList<ShapeVaeKeyMap.TensorSpec> specs = Trellis2FlowKeyMap.Specs(config);
        HashSet<string> expected = new(specs.Select(s => s.CheckpointKey), StringComparer.Ordinal);
        foreach (string key in tensors.Keys)
        {
            if (!expected.Contains(key))
                throw new HartsyInferenceException($"TRELLIS.2 flow checkpoint holds '{key}', which the architecture does not use.");
        }

        Dictionary<string, Tensor> resolved = ShapeVaeWeights.Resolve(specs, tensors, owned, "TRELLIS.2 flow", linearDType, IsBlockLinear);
        return new Trellis2FlowWeights(config, resolved, loaders, owned);
    }

    // The transformer blocks' linear weights: the matrices, not the rank-1 norm gains.
    private static bool IsBlockLinear(string key, Tensor t) =>
        key.StartsWith("blocks.", StringComparison.Ordinal) && key.EndsWith(".weight", StringComparison.Ordinal) && t.Shape.Rank == 2;

    private static Dictionary<string, Tensor> ReadTensors(SafeTensorsLoader loader)
    {
        Dictionary<string, Tensor> tensors = new(loader.Descriptors.Count);
        foreach (KeyValuePair<string, SafeTensorDescriptor> entry in loader.Descriptors)
        {
            if (entry.Key == RopePhasesKey && entry.Value.DType.IsComplex)
                continue;
            tensors[entry.Key] = loader.GetTensor(entry.Key);
        }

        return tensors;
    }

    /// <summary>Largest absolute difference allowed between a file's stored RoPE phases and <see cref="Trellis2RopeTable"/>'s.</summary>
    internal const double RopePhasesTolerance = 1e-5;

    /// <summary>The largest absolute difference between the dense flow's stored <c>rope_phases</c> (<paramref name="stored"/>: the complex buffer as interleaved F32,
    /// <c>[tokens, pairs, 2]</c>) and the table <see cref="Trellis2RopeTable"/> builds for <paramref name="config"/>; infinity when the shape is not the architecture's.
    /// Upstream pads the 3f rotated pairs of a head with zero phases, so the extra pairs hold 1 + 0i.</summary>
    internal static double RopePhasesDifference(Trellis2FlowConfig config, Tensor stored)
    {
        int tokens = config.DenseTokens, pairs = config.HeadDim / 2;
        if (stored.DType != DType.F32 || stored.ElementCount != (long)tokens * pairs * 2)
            return double.PositiveInfinity;
        using Trellis2RopeTable table = Trellis2RopeTable.Build(config.HeadDim, Trellis2RopeTable.DenseGridPositions(config.Resolution), tokens);
        ReadOnlySpan<float> cos = table.Cos.AsReadOnlySpan<float>(), sin = table.Sin.AsReadOnlySpan<float>(), have = stored.AsReadOnlySpan<float>();
        int rotated = (int)table.Cos.Shape[2];
        double worst = 0;
        for (int t = 0; t < tokens; t++)
        {
            for (int p = 0; p < pairs; p++)
            {
                float re = p < rotated ? cos[t * rotated + p] : 1f, im = p < rotated ? sin[t * rotated + p] : 0f;
                double d = Math.Max(Math.Abs(have[(t * pairs + p) * 2] - re), Math.Abs(have[(t * pairs + p) * 2 + 1] - im));
                worst = double.IsNaN(d) ? double.PositiveInfinity : Math.Max(worst, d);
            }
        }

        return worst;
    }

    /// <summary>The tensor <paramref name="key"/>, which <see cref="Load"/> has already shape-checked.</summary>
    internal Tensor this[string key] => Tensors[key];

    public void Dispose()
    {
        if (_disposed)
            return;
        _disposed = true;
        foreach (Tensor t in _owned)
            t.Dispose();
        _owned.Clear();
        foreach (IDisposable loader in _loaders)
            loader.Dispose();
        _loaders.Clear();
    }
}
