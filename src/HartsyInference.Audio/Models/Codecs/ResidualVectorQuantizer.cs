using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Models.Codecs;

/// <summary>Residual Vector Quantization — the codebook stack at the heart of EnCodec, SoundStream, and most of their derivatives, greedily encoding against N learned KxD codebooks in sequence against the shrinking residual.</summary>
/// <remarks>
/// <para>The per-frame work is <c>O(N * K * D)</c> nearest-neighbor lookups. For the
/// EnCodec 24 kHz config (<c>K=1024, D=128, N=8</c>) that's ~1M flops per frame, ~75M
/// flops per second of audio — negligible compared to the SEANet encoder cost.</para>
///
/// <para>State-dict layout follows the <c>vector_quantize_pytorch::EuclideanCodebook</c>
/// convention used by EnCodec: <c>{prefix}.vq.layers.{q}._codebook.embed</c> for each
/// codebook <c>q</c>. The <c>cluster_size</c> / <c>embed_avg</c> buffers exist in
/// training checkpoints but aren't needed at inference.</para>
///
/// <para>Used by EnCodec (this file's primary consumer), and re-used by DAC (which
/// switches to L2-normalized cosine codebooks but keeps the same residual structure),
/// XCodec, and several other Section 4 codecs. The L2-norm variant is enabled via the
/// <see cref="L2Normalize"/> flag at construction.</para>
/// </remarks>
internal sealed unsafe class ResidualVectorQuantizer : IDisposable
{
    public int MaxCodebooks { get; }
    public int CodebookSize { get; }
    public int Dim { get; }
    public bool L2Normalize { get; }

    private Tensor?[] _codebooks;
    private List<Tensor> _owned = [];

    public ResidualVectorQuantizer(int maxCodebooks, int codebookSize, int dim, bool l2Normalize = false)
    {
        if (maxCodebooks <= 0) throw new ArgumentOutOfRangeException(nameof(maxCodebooks));
        if (codebookSize <= 0) throw new ArgumentOutOfRangeException(nameof(codebookSize));
        if (dim <= 0) throw new ArgumentOutOfRangeException(nameof(dim));
        MaxCodebooks = maxCodebooks;
        CodebookSize = codebookSize;
        Dim = dim;
        L2Normalize = l2Normalize;
        _codebooks = new Tensor?[maxCodebooks];
    }

    public void LoadWeights(IReadOnlyDictionary<string, Tensor> w, string prefix)
    {
        ReplaceCodebooks((q, owned) => CheckpointTensors.RequireF32(w, nameof(ResidualVectorQuantizer),
            $"{prefix}.vq.layers.{q}._codebook.embed", owned, CodebookSize, Dim));
    }

    /// <summary>Loads the first <see cref="MaxCodebooks"/> levels of one stacked table <c>[levels, K, D]</c> (any float
    /// dtype), as Flax and JAX checkpoints store a quantizer, into owned F32 codebooks.</summary>
    public void LoadStacked(Tensor embedding) => LoadStacked(embedding, static level => level.CastTo(DType.F32));

    /// <summary>The copier returns an independent F32 level. Tests can fail a later allocation.</summary>
    internal void LoadStacked(Tensor embedding, Func<Tensor, Tensor> copyLevel)
    {
        ArgumentNullException.ThrowIfNull(embedding);
        ArgumentNullException.ThrowIfNull(copyLevel);
        if (embedding.Shape.Rank != 3 || embedding.Shape[0] < MaxCodebooks || embedding.Shape[1] != CodebookSize
            || embedding.Shape[2] != Dim)
        {
            throw new InvalidDataException(
                $"The stacked codebooks are [>= {MaxCodebooks}, {CodebookSize}, {Dim}], not {embedding.Shape}.");
        }
        if (_codebooks[0] is not null) throw new InvalidOperationException("ResidualVectorQuantizer weights are already loaded.");
        ReplaceCodebooks((q, owned) =>
        {
            using Tensor rows = embedding.SliceRows(q, 1);
            using Tensor level = rows.Reshape(new TensorShape(CodebookSize, Dim));
            Tensor copy = copyLevel(level);
            owned.Add(copy);
            return copy;
        });
    }

    private void ReplaceCodebooks(Func<int, List<Tensor>, Tensor> read)
    {
        Tensor?[] next = new Tensor?[MaxCodebooks];
        List<Tensor> owned = new(MaxCodebooks);
        bool[] retained = new bool[_owned.Count];
        try
        {
            for (int q = 0; q < MaxCodebooks; q++) next[q] = read(q, owned);
            // A replacement dictionary can reuse a level or a view of it from EnumerateWeights.
            for (int i = 0; i < _owned.Count; i++) retained[i] = Retained(_owned[i], next);
        }
        catch
        {
            foreach (Tensor copy in owned) copy.Dispose();
            throw;
        }
        List<Tensor> previous = _owned;
        _codebooks = next;
        _owned = owned;
        for (int i = 0; i < previous.Count; i++)
        {
            if (retained[i]) owned.Add(previous[i]);
            else previous[i].Dispose();
        }

        static bool Retained(Tensor original, Tensor?[] levels)
        {
            foreach (Tensor? level in levels)
                if (ReferenceEquals(level, original) || level is { OwnsMemory: false } && level.DataPointer == original.DataPointer)
                    return true;
            return false;
        }
    }

    /// <summary>Sums the chosen codewords level by level, in level order, for frame-major codes <c>[frames, levels]</c>
    /// into <paramref name="output"/> <c>[frames, Dim]</c> on the host.</summary>
    public void DecodeFrameMajor(ReadOnlySpan<int> codes, int frames, int levels, Span<float> output)
    {
        if (_codebooks[0] is null) throw new InvalidOperationException("ResidualVectorQuantizer weights not loaded.");
        if (levels <= 0 || levels > MaxCodebooks)
            throw new ArgumentOutOfRangeException(nameof(levels), levels, $"levels must be in [1, {MaxCodebooks}].");
        if (codes.Length != frames * levels) throw new ArgumentException($"Expected {frames * levels} codes, got {codes.Length}.", nameof(codes));
        if (output.Length != frames * Dim) throw new ArgumentException($"Expected {frames * Dim} outputs, got {output.Length}.", nameof(output));
        output.Clear();
        for (int t = 0; t < frames; t++)
        {
            Span<float> row = output.Slice(t * Dim, Dim);
            for (int q = 0; q < levels; q++)
            {
                int index = codes[t * levels + q];
                if ((uint)index >= (uint)CodebookSize)
                    throw new ArgumentOutOfRangeException(nameof(codes), index, $"Code at frame {t}, level {q} is outside [0, {CodebookSize}).");
                ReadOnlySpan<float> word = _codebooks[q]!.AsReadOnlySpan<float>().Slice(index * Dim, Dim);
                for (int d = 0; d < Dim; d++) row[d] += word[d];
            }
        }
    }

    /// <summary>Greedy residual encoding of a continuous latent. <paramref name="latent"/> is channels-first <c>[batch, dim, T]</c>. Returns codes of shape <c>[nQ, batch, T]</c> as Int32 — the first axis indexes the codebook, matching the layout upstream EnCodec uses for its LM-side token sequences. <paramref name="nQ"/> selects how many of the available codebooks to use (Bark = 8 ⇒ 6 kbps; MusicGen-small = 4 ⇒ 3 kbps) and must be ≤ <see cref="MaxCodebooks"/>.</summary>
    public Tensor Encode(Tensor latent, int batch, int t, int nQ)
    {
        if (_codebooks[0] is null) throw new InvalidOperationException("ResidualVectorQuantizer weights not loaded.");
        if (nQ <= 0 || nQ > MaxCodebooks) throw new ArgumentOutOfRangeException(nameof(nQ), nQ, $"nQ must be in [1, {MaxCodebooks}].");

        Tensor codes = new(new TensorShape(nQ, batch, t), DType.I32);
        float* lp = (float*)latent.DataPointer;
        int* cp = (int*)codes.DataPointer;

        // Working residual buffer: [Dim] per (batch, t). Reused across timesteps.
        Span<float> residual = stackalloc float[Dim];

        for (int b = 0; b < batch; b++)
        {
            for (int ti = 0; ti < t; ti++)
            {
                for (int d = 0; d < Dim; d++)
                    residual[d] = lp[(b * Dim + d) * t + ti];

                if (L2Normalize) NormalizeInPlace(residual);

                for (int q = 0; q < nQ; q++)
                {
                    Tensor cb = _codebooks[q]!;
                    float* cbp = (float*)cb.DataPointer;
                    int idx = NearestCodewordIndex(cbp, residual);
                    cp[(q * batch + b) * t + ti] = idx;

                    for (int d = 0; d < Dim; d++)
                        residual[d] -= cbp[idx * Dim + d];
                }
            }
        }
        return codes;
    }

    /// <summary>Decoding: sum the chosen codewords across all codebooks per frame. <paramref name="codes"/> has shape <c>[nQ, batch, T]</c> Int32. Returns the reconstructed channels-first latent <c>[batch, dim, T]</c>.</summary>
    public Tensor Decode(Tensor codes, int batch, int t)
    {
        if (_codebooks[0] is null) throw new InvalidOperationException("ResidualVectorQuantizer weights not loaded.");
        if (codes.Shape.Rank != 3) throw new ArgumentException($"codes must be rank-3 [nQ, B, T], got {codes.Shape}.");
        int nQ = (int)codes.Shape[0];
        if (nQ > MaxCodebooks) throw new ArgumentException($"codes nQ ({nQ}) exceeds MaxCodebooks ({MaxCodebooks}).");
        if (codes.DType != DType.I32) throw new ArgumentException($"codes must be Int32, got {codes.DType}.");

        Tensor latent = new(new TensorShape(batch, Dim, t), DType.F32);
        float* lp = (float*)latent.DataPointer;
        int* cp = (int*)codes.DataPointer;

        long total = (long)batch * Dim * t;
        for (long i = 0; i < total; i++) lp[i] = 0f;

        for (int q = 0; q < nQ; q++)
        {
            Tensor cb = _codebooks[q]!;
            float* cbp = (float*)cb.DataPointer;
            for (int b = 0; b < batch; b++)
            {
                for (int ti = 0; ti < t; ti++)
                {
                    int idx = cp[(q * batch + b) * t + ti];
                    for (int d = 0; d < Dim; d++)
                        lp[(b * Dim + d) * t + ti] += cbp[idx * Dim + d];
                }
            }
        }
        return latent;
    }

    public IEnumerable<Tensor> EnumerateWeights()
    {
        for (int q = 0; q < MaxCodebooks; q++)
            if (_codebooks[q] is not null) yield return _codebooks[q]!;
    }

    /// <summary>Returns the index of the codeword with the smallest L2 distance to <paramref name="query"/>. Codebook is stored row-major as <c>[K, D]</c>.</summary>
    private int NearestCodewordIndex(float* codebookPtr, ReadOnlySpan<float> query)
    {
        int bestIdx = 0;
        float bestDist = float.MaxValue;
        for (int k = 0; k < CodebookSize; k++)
        {
            float dist = 0f;
            int rowBase = k * Dim;
            for (int d = 0; d < Dim; d++)
            {
                float diff = query[d] - codebookPtr[rowBase + d];
                dist += diff * diff;
                if (dist >= bestDist) break;     // early exit when partial distance already exceeds best
            }
            if (dist < bestDist)
            {
                bestDist = dist;
                bestIdx = k;
            }
        }
        return bestIdx;
    }

    /// <summary>Frees stacked copies and widened levels. F32 dictionary entries stay with their owner.</summary>
    public void Dispose()
    {
        foreach (Tensor copy in _owned) copy.Dispose();
        _owned.Clear();
        Array.Clear(_codebooks);
    }

    private static void NormalizeInPlace(Span<float> v)
    {
        double sumSq = 0d;
        for (int i = 0; i < v.Length; i++) sumSq += (double)v[i] * v[i];
        float invNorm = (float)(1.0 / Math.Sqrt(sumSq + 1e-12));
        for (int i = 0; i < v.Length; i++) v[i] *= invNorm;
    }
}
