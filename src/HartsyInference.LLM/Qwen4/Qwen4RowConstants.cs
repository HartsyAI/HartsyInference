using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.LLM.Qwen4;

/// <summary>The per-row constants of a Qwen4 pass: the mean read weights <c>[rows, n]</c> and the identity comb <c>[rows, n, n]</c> of the gated
/// residual, one pair per backend so no host tensor is shared between devices. A decode pass (one row) reuses a model-wide instance; a longer
/// pass builds its own and disposes it, so no pass can free constants another is using.</summary>
internal sealed class Qwen4RowConstants(int rows, int n) : IDisposable
{
    private readonly Dictionary<IBackend, (Tensor Mean, Tensor Identity)> _perBackend = [];

    /// <summary>The mean read weights and identity comb for <paramref name="backend"/>, built on first use.</summary>
    internal (Tensor Mean, Tensor Identity) For(IBackend backend)
    {
        lock (_perBackend)
        {
            if (_perBackend.TryGetValue(backend, out (Tensor Mean, Tensor Identity) pair)) return pair;
            float[] mean = new float[rows * n], comb = new float[rows * n * n];
            Array.Fill(mean, 1f / n);
            for (int t = 0; t < rows; t++)
                for (int g = 0; g < n; g++) comb[(t * n + g) * n + g] = 1f;
            pair = (HostMath.Tensor(mean, rows, n), HostMath.Tensor(comb, rows, n, n));
            _perBackend[backend] = pair;
            return pair;
        }
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        lock (_perBackend)
        {
            foreach (KeyValuePair<IBackend, (Tensor Mean, Tensor Identity)> kv in _perBackend)
            {
                kv.Key.FreeWeights([kv.Value.Mean, kv.Value.Identity]);
                kv.Value.Mean.Dispose();
                kv.Value.Identity.Dispose();
            }
            _perBackend.Clear();
        }
    }
}
