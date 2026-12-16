using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Models.UniversalBrain;

/// <summary>The patch tokenizer: each patch of samples read as a 1D signal through convolution blocks (convolution, GroupNorm, exact
/// GELU), the last block's channels × positions flattened and projected linearly to the token width.</summary>
public sealed class UniversalBrainPatchCnn
{
    private const string Family = "UniversalBrain";
    private const float GroupNormEps = 1e-5f;

    private readonly UniversalBrainConfig _config;
    private readonly Tensor[] _convWeight;
    private readonly Tensor[] _convBias;
    private readonly Tensor[] _normWeight;
    private readonly Tensor[] _normBias;
    private readonly Tensor _projWeight;
    private readonly Tensor _projBias;

    /// <summary>Reads the CNN under <paramref name="prefix"/> (<c>….input_proj.module</c>); tensors widened to F32 join <paramref name="owned"/>.</summary>
    public UniversalBrainPatchCnn(UniversalBrainConfig config, IReadOnlyDictionary<string, Tensor> weights, string prefix, ICollection<Tensor> owned)
    {
        _config = config;
        int blocks = config.CnnChannels.Count;
        _convWeight = new Tensor[blocks];
        _convBias = new Tensor[blocks];
        _normWeight = new Tensor[blocks];
        _normBias = new Tensor[blocks];
        int width = 1;
        int length = config.PatchSamples;
        for (int i = 0; i < blocks; i++)
        {
            int channels = config.CnnChannels[i];
            string conv = $"{prefix}.layers.{3 * i}";
            string norm = $"{prefix}.layers.{(3 * i) + 1}";
            _convWeight[i] = CheckpointTensors.RequireF32(weights, Family, $"{conv}.weight", owned, channels, width, config.CnnKernels[i]);
            _convBias[i] = CheckpointTensors.RequireF32(weights, Family, $"{conv}.bias", owned, channels);
            _normWeight[i] = CheckpointTensors.RequireF32(weights, Family, $"{norm}.weight", owned, channels);
            _normBias[i] = CheckpointTensors.RequireF32(weights, Family, $"{norm}.bias", owned, channels);
            length = ((length + (2 * config.CnnPaddings[i]) - config.CnnKernels[i]) / config.CnnStrides[i]) + 1;
            width = channels;
        }
        Flattened = width * length;
        _projWeight = CheckpointTensors.RequireF32(weights, Family, $"{prefix}.proj.weight", owned, config.Dim, Flattened);
        _projBias = CheckpointTensors.RequireF32(weights, Family, $"{prefix}.proj.bias", owned, config.Dim);
    }

    /// <summary>The width of the flattened last block, which the projection reads.</summary>
    public int Flattened { get; }

    /// <summary>Every weight the CNN reads, for a backend to keep resident.</summary>
    public IEnumerable<Tensor> EnumerateWeights()
    {
        for (int i = 0; i < _convWeight.Length; i++)
        {
            yield return _convWeight[i];
            yield return _convBias[i];
            yield return _normWeight[i];
            yield return _normBias[i];
        }
        yield return _projWeight;
        yield return _projBias;
    }

    /// <summary>Tokenizes <paramref name="patches"/> (<c>[N, 1, PatchSamples]</c>) into <c>[1, N, Dim]</c>; the caller owns the result and keeps the input.</summary>
    public Tensor Forward(IBackend backend, Tensor patches)
    {
        int n = (int)patches.Shape[0];
        Tensor current = patches;
        int length = _config.PatchSamples;
        try
        {
            for (int i = 0; i < _convWeight.Length; i++)
            {
                int pad = _config.CnnPaddings[i];
                int outLength = ((length + (2 * pad) - _config.CnnKernels[i]) / _config.CnnStrides[i]) + 1;
                int channels = _config.CnnChannels[i];
                using Tensor convolved = new(new TensorShape(n, channels, outLength), DType.F32);
                backend.Conv1d(convolved, current, _convWeight[i], _convBias[i], _config.CnnStrides[i], pad, pad, 1, 1);
                if (!ReferenceEquals(current, patches))
                {
                    current.Dispose();
                }
                current = null!;
                using Tensor normed = new(convolved.Shape, DType.F32);
                backend.GroupNorm(normed, convolved, _normWeight[i], _normBias[i], _config.CnnGroups, GroupNormEps);
                current = new Tensor(normed.Shape, DType.F32);
                backend.GeluErf(current, normed);
                length = outLength;
            }
            // The last block's result is only read under another shape, so its storage moves (no read-back of a device result, no second upload).
            using Tensor flat = current.IntoShape(new TensorShape(1, n, Flattened));
            current = null!;
            Tensor tokens = new(new TensorShape(1, n, _config.Dim), DType.F32);
            backend.Linear(tokens, flat, _projWeight, _projBias);
            return tokens;
        }
        catch
        {
            if (current is not null && !ReferenceEquals(current, patches))
            {
                current.Dispose();
            }
            throw;
        }
    }
}
