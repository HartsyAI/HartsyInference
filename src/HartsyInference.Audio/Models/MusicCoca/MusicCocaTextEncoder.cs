using HartsyInference.Audio.Layers;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Tflite;

namespace HartsyInference.Audio.Models.MusicCoca;

/// <summary>MusicCoCa's text tower rebuilt from <c>text_encoder.tflite</c>: token embedding plus a learned position
/// table, 12 pre-LayerNorm encoder layers (12 heads of 64, the 1/√64 query scale folded into the query weights, logits
/// capped at <c>50·tanh(x/50)</c>, exact GELU), then a LayerNorm, an attention pooler with a learned query per head (12
/// heads of 256) and a 3072→768 projection, and a final LayerNorm. The output is the raw 768-d embedding; callers
/// L2-normalize. The layers and pooler are the shared <see cref="CappedPreNormEncoder"/>; this class maps the graph's
/// constants onto it.</summary>
internal sealed class MusicCocaTextEncoder : IDisposable
{
    internal const string Fingerprint = "a4003fb2a6a770e8a2698ce3fb66a7aa59f14d55fc1121ad3f40ffc4381b8b98";
    private const int Width = 768;
    private const int Heads = 12;
    private const int HeadDim = 64;
    private const int Hidden = 3072;
    private const int PoolHeadDim = 256;
    private const int LayerCount = 12;
    private const int FullyConnectedPerLayer = 6;
    private const float Eps = 1e-6f;
    private const float LogitCap = 50f;

    private readonly MusicCocaGraph _graph;
    private readonly Tensor _tokenTable;
    private readonly Tensor _positionTable;
    private readonly CappedPreNormEncoder _encoder;

    public MusicCocaTextEncoder(string path)
    {
        _graph = new MusicCocaGraph(path, Fingerprint);
        try
        {
            TfliteOperator lookup = _graph.OperatorsOf(TfliteBuiltinOperator.EmbeddingLookup).Single();
            _tokenTable = _graph.Constant(lookup, 1, 16000, Width);
            _positionTable = _graph.Constant(_graph.Model.Subgraphs[0].Operators[lookup.Index + 1], 1,
                MusicCocaTokenizer.MaxLength, Width);
            List<TfliteOperator> linear = _graph.OperatorsOf(TfliteBuiltinOperator.FullyConnected);
            List<TfliteOperator> scales = AffineOps(TfliteBuiltinOperator.Mul);
            List<TfliteOperator> shifts = AffineOps(TfliteBuiltinOperator.Add);
            if (linear.Count != (LayerCount * FullyConnectedPerLayer) + 3 || scales.Count != (2 * LayerCount) + 2
                || shifts.Count != scales.Count)
            {
                throw new InvalidDataException("The text graph does not have the expected dense and LayerNorm layout.");
            }
            CappedPreNormEncoder.Layer[] layers = new CappedPreNormEncoder.Layer[LayerCount];
            for (int l = 0; l < LayerCount; l++)
            {
                // The export orders each layer's dense ops K, V, Q, O, up, down.
                int f = l * FullyConnectedPerLayer;
                layers[l] = new CappedPreNormEncoder.Layer(
                    Vector(scales[2 * l]), Vector(shifts[2 * l]),
                    Dense(linear[f + 2], Width, Width), Bias(linear[f + 2], Width),
                    Dense(linear[f], Width, Width), Bias(linear[f], Width),
                    Dense(linear[f + 1], Width, Width), Bias(linear[f + 1], Width),
                    Dense(linear[f + 3], Width, Width), Bias(linear[f + 3], Width),
                    Vector(scales[(2 * l) + 1]), Vector(shifts[(2 * l) + 1]),
                    Dense(linear[f + 4], Hidden, Width), Bias(linear[f + 4], Hidden),
                    Dense(linear[f + 5], Width, Hidden), Bias(linear[f + 5], Width));
            }
            int pool = LayerCount * FullyConnectedPerLayer;
            TfliteOperator query = _graph.OperatorsOf(TfliteBuiltinOperator.BatchMatmul)
                .Single(o => _graph.Model.HasConstantData(_graph.Model.Subgraphs[0].Tensors[o.Inputs[0]]));
            CappedPreNormEncoder.Pooler pooler = new(
                Vector(scales[2 * LayerCount]), Vector(shifts[2 * LayerCount]),
                Dense(linear[pool], Hidden, Width), Bias(linear[pool], Hidden),
                Dense(linear[pool + 1], Hidden, Width), Bias(linear[pool + 1], Hidden),
                _graph.Constant(query, 0, 1, Heads, 1, PoolHeadDim),
                Dense(linear[pool + 2], Width, Hidden), Bias(linear[pool + 2], Width),
                Vector(scales[(2 * LayerCount) + 1]), Vector(shifts[(2 * LayerCount) + 1]));
            _encoder = new CappedPreNormEncoder(Width, Heads, HeadDim, Hidden, Eps, LogitCap, Heads, PoolHeadDim,
                layers, pooler);
        }
        catch
        {
            _graph.Dispose();
            throw;
        }
    }

    /// <summary>Encodes the ids from <see cref="MusicCocaTokenizer.Encode"/> to the raw 768-d text embedding.</summary>
    public float[] Encode(IBackend backend, ReadOnlySpan<int> ids)
    {
        int n = ids.Length;
        if (n is 0 or > MusicCocaTokenizer.MaxLength)
        {
            throw new ArgumentOutOfRangeException(nameof(ids), n,
                $"The text graph takes 1 to {MusicCocaTokenizer.MaxLength} ids.");
        }
        using ExactGemmScope exact = new(backend);
        using Tensor x = Embed(ids);
        using Tensor result = _encoder.Encode(backend, x);
        return result.AsSpan<float>().ToArray();
    }

    /// <summary>Every weight the backend reads; the embedding tables are read on the host.</summary>
    public IEnumerable<Tensor> EnumerateWeights() => _encoder.EnumerateWeights();

    public void Dispose() => _graph.Dispose();

    private Tensor Embed(ReadOnlySpan<int> ids)
    {
        Tensor x = new(new TensorShape(ids.Length, Width), DType.F32);
        Span<float> rows = x.AsSpan<float>();
        ReadOnlySpan<float> tokens = _tokenTable.AsSpan<float>();
        ReadOnlySpan<float> positions = _positionTable.AsSpan<float>();
        int vocabulary = (int)_tokenTable.Shape[0];
        for (int t = 0; t < ids.Length; t++)
        {
            if ((uint)ids[t] >= (uint)vocabulary)
            {
                x.Dispose();
                throw new ArgumentOutOfRangeException(nameof(ids), ids[t],
                    $"Token id is outside the {vocabulary}-row table.");
            }
            ReadOnlySpan<float> token = tokens.Slice(ids[t] * Width, Width);
            ReadOnlySpan<float> position = positions.Slice(t * Width, Width);
            Span<float> row = rows.Slice(t * Width, Width);
            for (int c = 0; c < Width; c++)
            {
                row[c] = token[c] + position[c];
            }
        }
        return x;
    }

    private List<TfliteOperator> AffineOps(TfliteBuiltinOperator code) =>
        [.. _graph.OperatorsOf(code).Where(o => IsAffineVector(o))];

    private bool IsAffineVector(TfliteOperator op)
    {
        TfliteTensor operand = _graph.Model.Subgraphs[0].Tensors[op.Inputs[1]];
        return _graph.Model.HasConstantData(operand) && operand.Shape.SequenceEqual([1, 1, Width]);
    }

    private Tensor Vector(TfliteOperator op) => _graph.Constant(op, 1, Width);

    private Tensor Dense(TfliteOperator op, int rows, int columns) => _graph.Constant(op, 1, rows, columns);

    private Tensor Bias(TfliteOperator op, int rows) => _graph.Constant(op, 2, rows);
}
