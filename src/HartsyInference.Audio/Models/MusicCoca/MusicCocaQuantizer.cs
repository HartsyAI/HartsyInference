using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Tflite;

namespace HartsyInference.Audio.Models.MusicCoca;

/// <summary>MusicCoCa's 12-level residual vector quantizer rebuilt from <c>pretrained_vector_quantizer.tflite</c>. Each
/// level scores the residual against 1024 codes as <c>‖r‖² + (W·r + b)</c>, where the export folds <c>−2·codebook</c>
/// and <c>‖c‖²</c> into the dense layer, takes the first minimum, and subtracts that code from the residual.</summary>
internal sealed class MusicCocaQuantizer : IDisposable
{
    internal const string Fingerprint = "8addfaed667236082b1e7829274c82744ec33ab970904637662307a06c886328";

    /// <summary>The number of levels, one token each.</summary>
    public const int Levels = 12;

    private const int Width = 768;
    private const int Codes = 1024;

    private readonly MusicCocaGraph? _graph;
    private readonly int _width;
    private readonly int _codes;
    private readonly Tensor[] _scores;
    private readonly Tensor[] _scoreBiases;
    // The last level's code is never subtracted, so the export keeps no codebook for it.
    private readonly Tensor[] _codebooks;

    public MusicCocaQuantizer(string path)
    {
        _width = Width;
        _codes = Codes;
        _scores = new Tensor[Levels];
        _scoreBiases = new Tensor[Levels];
        _codebooks = new Tensor[Levels - 1];
        _graph = new MusicCocaGraph(path, Fingerprint);
        try
        {
            List<TfliteOperator> dense = _graph.OperatorsOf(TfliteBuiltinOperator.FullyConnected);
            List<TfliteOperator> gathers = _graph.OperatorsOf(TfliteBuiltinOperator.Gather);
            if (dense.Count != Levels || gathers.Count != Levels - 1)
            {
                throw new InvalidDataException("The quantizer graph does not have a dense layer per level and a "
                    + "codebook gather per level but the last.");
            }
            for (int level = 0; level < Levels; level++)
            {
                _scores[level] = _graph.Constant(dense[level], 1, Codes, Width);
                _scoreBiases[level] = _graph.Constant(dense[level], 2, Codes);
            }
            for (int level = 0; level < Levels - 1; level++)
            {
                _codebooks[level] = _graph.Constant(gathers[level], 0, Codes, Width);
            }
        }
        catch
        {
            _graph.Dispose();
            throw;
        }
    }

    /// <summary>A quantizer over caller-owned weights of any size, one score layer (<c>[codes, width]</c> plus
    /// <c>[codes]</c>) per level and one codebook (<c>[codes, width]</c>) per level but the last; for tests of the
    /// level logic without the checkpoint.</summary>
    internal MusicCocaQuantizer(Tensor[] scores, Tensor[] scoreBiases, Tensor[] codebooks)
    {
        if (scores.Length == 0 || scoreBiases.Length != scores.Length || codebooks.Length != scores.Length - 1)
        {
            throw new ArgumentException("A quantizer needs a score layer per level and a codebook per level but "
                + "the last.");
        }
        _scores = scores;
        _scoreBiases = scoreBiases;
        _codebooks = codebooks;
        _codes = checked((int)scores[0].Shape[0]);
        _width = checked((int)scores[0].Shape[1]);
    }

    /// <summary>Every weight the backend reads; the codebooks are read on the host.</summary>
    public IEnumerable<Tensor> EnumerateWeights() => _scores.Concat(_scoreBiases);

    /// <summary>Quantizes an embedding (upstream L2-normalizes it first) to one token id per level.</summary>
    public int[] Tokenize(IBackend backend, ReadOnlySpan<float> embedding)
    {
        if (embedding.Length != _width)
        {
            throw new ArgumentException($"The quantizer takes a {_width}-d embedding.", nameof(embedding));
        }
        using ExactGemmScope exact = new(backend);
        using Tensor residual = new(new TensorShape(1, _width), DType.F32);
        using Tensor scores = new(new TensorShape(1, _codes), DType.F32);
        embedding.CopyTo(residual.AsSpan<float>());
        Span<float> r = residual.AsSpan<float>();
        int levels = _scores.Length;
        int[] tokens = new int[levels];
        for (int level = 0; level < levels; level++)
        {
            float norm = 0f;
            for (int i = 0; i < _width; i++)
            {
                norm += r[i] * r[i];
            }
            backend.Linear(scores, residual, _scores[level], _scoreBiases[level]);
            ReadOnlySpan<float> s = scores.AsSpan<float>();
            int best = 0;
            float bestScore = s[0] + norm;
            for (int c = 1; c < _codes; c++)
            {
                float score = s[c] + norm;
                if (score < bestScore)
                {
                    bestScore = score;
                    best = c;
                }
            }
            tokens[level] = best;
            if (level == levels - 1)
            {
                break;
            }
            ReadOnlySpan<float> code = _codebooks[level].AsSpan<float>().Slice(best * _width, _width);
            for (int i = 0; i < _width; i++)
            {
                r[i] -= code[i];
            }
        }
        return tokens;
    }

    public void Dispose() => _graph?.Dispose();
}
