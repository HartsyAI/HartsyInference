using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Rotary;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Streaming;

namespace HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;

/// <summary>One forward's self-attention over a <see cref="CameraFrameWindow"/>: a frame attends to the frames before it in the window and to itself.
/// The rotary position in time is the frame's slot. After the rotation, every group of four channels is multiplied by its frame's camera
/// matrix: the queries by <c>Pᵀ</c>, the keys and values by <c>P⁻¹</c>, and the attention's output by <c>P</c> before the output projection.</summary>
/// <remarks>Built once per forward and used by every block; the tables and matrices are the same for all of them. The transforms are
/// plain batched matrix products of <c>[frames, rows·C/4, 4]</c> by <c>[frames, 4, 4]</c>.</remarks>
internal sealed class CameraWindowAttention : IDisposable
{
    private const int Group = 4;
    private readonly IBackend _backend;
    private readonly CameraFrameWindow _window;
    private readonly int _slot, _frames, _length, _tokensPerFrame, _heads, _headDim;
    private readonly List<Tensor> _tables = [];
    private readonly Tensor _queryCos, _querySin, _keyCos, _keySin, _query, _keyValue, _output;

    /// <summary>Admits the frames of this forward to <paramref name="window"/> and prepares its tables.</summary>
    public CameraWindowAttention(IBackend backend, CameraFrameWindow window, WanRope rope, int firstFrame, IReadOnlyList<FrameCamera> cameras,
        int gridHeight, int gridWidth, int heads, int headDim)
    {
        if (headDim % Group != 0)
            throw new ArgumentException($"A camera transform needs a head size divisible by {Group}; got {headDim}.", nameof(headDim));
        _backend = backend;
        _window = window;
        (_heads, _headDim, _tokensPerFrame, _frames) = (heads, headDim, gridHeight * gridWidth, cameras.Count);
        _slot = window.Admit(firstFrame, cameras);
        _length = window.Length;
        try
        {
            (_queryCos, _querySin) = Keep(rope.BuildCosSin(_frames, gridHeight, gridWidth, offsetT: _slot));
            (_keyCos, _keySin) = Keep(rope.BuildCosSin(_length, gridHeight, gridWidth));
            (_query, _keyValue, _output) = Matrices();
            // Under the auto-promotion size, so without this every block would upload them again.
            backend.PreloadWeights(_tables);
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>The rotary tables of the forward's own frames.</summary>
    public (Tensor Cos, Tensor Sin) QueryTables => (_queryCos, _querySin);

    /// <summary>The self-attention of block <paramref name="layer"/> over <paramref name="input"/> <c>[frames·S, dim]</c>, with the block's projections.
    /// The input stays the caller's, who owns the result.</summary>
    public Tensor Forward(IBackend backend, AttentionLayer projections, Tensor input, int layer)
    {
        (Tensor q, Tensor k, Tensor v) = projections.ProjectSelf(backend, input, releaseInput: false);
        projections.NormalizeQk(backend, ref q, ref k);
        Store(layer, k, v);
        Rotate(q, _queryCos, _querySin);
        q = Transform(q, _query);
        Tensor attended;
        using (q)
        {
            (Tensor keys, Tensor values) = _window.Keys.JoinPrefix(layer, _length - 1);
            keys = Widen(keys);
            values = Widen(values);
            Rotate(keys, _keyCos, _keySin);
            keys = Transform(keys, _keyValue);
            values = Transform(values, _keyValue);
            using (keys)
            using (values)
                attended = Attend(q, keys, values);
        }
        return projections.ProjectOutput(backend, Transform(attended, _output));
    }

    /// <summary>Releases the tables; the window stays the caller's.</summary>
    public void Dispose()
    {
        _backend.FreeWeights(_tables);
        foreach (Tensor table in _tables) table.Dispose();
        _tables.Clear();
    }

    // Each frame's rows of the keys and values go into its slot, as they are: their rotation and their matrix change with the window.
    private void Store(int layer, Tensor keys, Tensor values)
    {
        if (_frames == 1)
        {
            _window.Keys.Set(layer, _slot, keys, values);
            return;
        }
        using (keys)
        using (values)
        {
            for (int f = 0; f < _frames; f++)
                _window.Keys.Set(layer, _slot + f, Rows(keys, f, 1), Rows(values, f, 1));
        }
    }

    private Tensor Attend(Tensor queries, Tensor keys, Tensor values)
    {
        AttentionLayer attention = AttentionLayer.Shared(_heads, _headDim);
        Tensor[] parts = new Tensor[_frames];
        try
        {
            for (int f = 0; f < _frames; f++)
            {
                int visible = _slot + f + 1;
                parts[f] = attention.AttendFlat(_backend, Rows(queries, f, 1), Rows(keys, 0, visible), Rows(values, 0, visible),
                    new TensorShape(_tokensPerFrame, _heads * _headDim), default);
            }
            if (_frames > 1) return StreamingTensors.Concat(_backend, parts, axis: 0);
            (Tensor only, parts[0]) = (parts[0], null!);
            return only;
        }
        finally
        {
            foreach (Tensor? part in parts) part?.Dispose();
        }
    }

    private Tensor Rows(Tensor source, int firstFrame, int frames) =>
        StreamingTensors.Slice(_backend, source, axis: 0, (long)firstFrame * _tokensPerFrame, (long)frames * _tokensPerFrame);

    private Tensor Widen(Tensor stored)
    {
        if (stored.DType == DType.F32) return stored;
        using (stored) return StreamingTensors.CastTo(_backend, stored, DType.F32);
    }

    private void Rotate(Tensor rows, Tensor cos, Tensor sin) =>
        _backend.Rotary(RotaryCall.Rows(rows, cos, sin, rows.Shape[0], _heads, _headDim, RotaryPairing.Interleaved, RopeTableLayout.InterleavedPair));

    // Takes over the rows and returns them with every group of four channels multiplied by its frame's matrix.
    private Tensor Transform(Tensor rows, Tensor matrices)
    {
        TensorShape shape = rows.Shape;
        long frames = matrices.Shape[0];
        using Tensor groups = rows.IntoShape(new TensorShape(frames, shape.ElementCount / (Group * frames), Group));
        Tensor product = new(groups.Shape, DType.F32);
        try
        {
            _backend.BatchedMatMul(product, groups, matrices);
            return product.IntoShape(shape);
        }
        catch
        {
            product.Dispose();
            throw;
        }
    }

    // The product above multiplies rows from the right, so each matrix is stored transposed: the queries' Pᵀ as P, the keys' P⁻¹ as its
    // transpose, the output's P as Pᵀ. Every view is taken relative to the newest frame's.
    private (Tensor Query, Tensor KeyValue, Tensor Output) Matrices()
    {
        Tensor query = Keep(new Tensor(new TensorShape(_frames, Group, Group), DType.F32));
        Tensor keyValue = Keep(new Tensor(new TensorShape(_length, Group, Group), DType.F32));
        Tensor output = Keep(new Tensor(new TensorShape(_frames, Group, Group), DType.F32));
        Span<float> queryValues = query.AsSpan<float>(), keyValues = keyValue.AsSpan<float>(), outputValues = output.AsSpan<float>();
        Span<double> projection = stackalloc double[CameraProjections.Values], inverse = stackalloc double[CameraProjections.Values];
        FrameCamera newest = _window.Camera(_length - 1);
        for (int slot = 0; slot < _length; slot++)
        {
            CameraProjections.Compute(_window.Camera(slot), newest, projection, inverse);
            int own = slot - _slot;
            for (int r = 0; r < Group; r++)
            {
                for (int c = 0; c < Group; c++)
                {
                    keyValues[CameraProjections.Values * slot + Group * r + c] = (float)inverse[Group * c + r];
                    if (own < 0) continue;
                    queryValues[CameraProjections.Values * own + Group * r + c] = (float)projection[Group * r + c];
                    outputValues[CameraProjections.Values * own + Group * r + c] = (float)projection[Group * c + r];
                }
            }
        }
        return (query, keyValue, output);
    }

    private Tensor Keep(Tensor table)
    {
        _tables.Add(table);
        return table;
    }

    private (Tensor Cos, Tensor Sin) Keep((Tensor Cos, Tensor Sin) tables) => (Keep(tables.Cos), Keep(tables.Sin));
}
