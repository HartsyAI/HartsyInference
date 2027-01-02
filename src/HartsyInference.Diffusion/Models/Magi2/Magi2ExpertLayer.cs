using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Experts;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Streaming;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Diffusion.Models.Magi2;

/// <summary>Runs the rows assigned to one expert. The layer borrows the checkpoint for its lifetime.</summary>
internal sealed class Magi2ExpertLayer
{
    /// <summary>Storage for the larger of the two decoded matrices, excluding transient codec workspace.</summary>
    internal const int ReadAheadBytes = 2 * Magi2ExpertMatrix.Intermediate * Magi2ExpertMatrix.HeadWidth * sizeof(ushort);

    internal ShardedSafeTensorSet Source { get; }
    private readonly Magi2ExpertMatrix _gateUp;
    private readonly Magi2ExpertMatrix _down;

    internal Magi2ExpertLayer(ShardedSafeTensorSet source, int layer, bool packed)
    {
        Source = source;
        _gateUp = Magi2ExpertMatrix.GateUp(source, layer, packed);
        _down = Magi2ExpertMatrix.Down(source, layer, packed);
    }

    /// <summary>Resolve a stable set of gate, down and up tensors only for an admitted expert.</summary>
    internal ExpertWeights Load(ExpertKey key, int head, List<Tensor> owned)
    {
        const int width = Magi2ExpertMatrix.Intermediate;
        Tensor pair = _gateUp.ReadBf16(head, key.Expert);
        owned.Add(pair);
        Tensor gate = pair.SliceRows(0, width);
        owned.Add(gate);
        Tensor up = pair.SliceRows(width, width);
        owned.Add(up);
        Tensor down = _down.ReadBf16(head, key.Expert);
        owned.Add(down);
        return new ExpertWeights(key, new(gate), new(down), new(up));
    }

    internal Magi2ExpertRead GateRead(int head, int expert, IBackend runner) =>
        new(_gateUp, head, expert, _gateUp.Packed && runner.SupportsW4A8ConvRot);

    /// <summary>Project a nonempty BF16 [tokens, head width] batch into a caller-owned BF16 output.</summary>
    internal void Forward(IBackend backend, Tensor output, Tensor input, int head, int expert, CancellationToken cancel = default,
        TensorReadAhead<Magi2ExpertRead>? reader = null, Magi2ExpertRead? next = null, ExpertWeights? cached = null)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(input);
        ArgumentNullException.ThrowIfNull(output);
        if (input.Shape.Rank != 2 || input.Shape[0] < 1 || input.Shape[1] != Magi2ExpertMatrix.HeadWidth ||
            input.DType != DType.BF16 || output.Shape != input.Shape || output.DType != DType.BF16)
            throw new ArgumentException("MAGI-2 routed input and output must be matching BF16 [tokens, 512] matrices.");

        cancel.ThrowIfCancellationRequested();
        using StageProfiler.Scope timing = StageProfiler.Begin(backend, "magi2.expert", cached is null ? "stream" : "resident");
        int count = checked((int)input.Shape[0]);
        using Tensor hidden = new(new TensorShape(count, Magi2ExpertMatrix.Intermediate), DType.F32);
        Magi2ExpertRead gateRead = GateRead(head, expert, backend);
        Magi2ExpertRead downRead = new(_down, head, expert, gateRead.Packed);
        using (Tensor? weights = cached is null ? gateRead.TakeOrLoad(reader, backend, downRead) : null)
        using (Tensor rows = new(input.Shape, DType.F32))
        {
            backend.CastToF32(rows, input);
            ProjectHidden(backend, hidden, rows, cached?.W1.Weight ?? weights!, cached?.W3.Weight);
        }

        cancel.ThrowIfCancellationRequested();
        using Tensor? down = cached is null ? downRead.TakeOrLoad(reader, backend, next) : null;
        using Tensor projected = new(output.Shape, DType.F32);
        backend.Linear(projected, hidden, cached?.W2.Weight ?? down!, null);
        backend.CastToBf16(output, projected);
    }

    /// <summary>Project and gate an expert's rows with BF16 rounding at both boundaries.</summary>
    internal static void ProjectHidden(IBackend backend, Tensor hidden, Tensor rows, Tensor weights, Tensor? upWeight = null)
    {
        using Tensor paired = new(new TensorShape(rows.Shape[0], 2 * hidden.Shape[1]), DType.F32);
        if (upWeight is null)
            backend.Linear(paired, rows, weights, null);
        else
        {
            using Tensor gate = new(hidden.Shape, DType.F32);
            using Tensor up = new(hidden.Shape, DType.F32);
            backend.Linear(gate, rows, weights, null);
            backend.Linear(up, rows, upWeight, null);
            backend.Concat(paired, [gate, up], 1);
        }
        RoundInPlace(backend, paired);
        Activate(backend, hidden, paired);
        RoundInPlace(backend, hidden);
    }

    /// <summary>Apply the clamped MAGI-2 gate to F32 [gate | up] rows.</summary>
    internal static void Activate(IBackend backend, Tensor output, Tensor paired)
    {
        if (output.Shape.Rank != 2 || paired.Shape != new TensorShape(output.Shape[0], 2 * output.Shape[1]) ||
            paired.DType != DType.F32 || output.DType != DType.F32)
            throw new ArgumentException("MAGI-2 activation requires F32 [rows, 2 * width] input and [rows, width] output.");

        using Tensor gate = new(output.Shape, DType.F32);
        using Tensor up = new(output.Shape, DType.F32);
        backend.Split([gate, up], paired, 1);
        backend.Clamp(gate, gate, float.NegativeInfinity, 7f);
        backend.Clamp(up, up, -7f, 7f);
        backend.AddScalar(up, up, 1f);
        backend.Scale(output, gate, 1.702f);
        backend.Sigmoid(output, output);
        backend.Mul(output, gate, output);
        backend.Mul(output, output, up);
    }

    /// <summary>Round F32 activations at a BF16 projection boundary.</summary>
    internal static void RoundInPlace(IBackend backend, Tensor tensor)
    {
        using Tensor rounded = new(tensor.Shape, DType.BF16);
        backend.CastToBf16(rounded, tensor);
        backend.CastToF32(tensor, rounded);
    }
}

/// <summary>The worker reads packed bytes for device expansion or decodes BF16 for the portable path.</summary>
internal readonly record struct Magi2ExpertRead(Magi2ExpertMatrix Matrix, int Head, int Expert, bool Packed = false)
{
    internal Tensor TakeOrLoad(TensorReadAhead<Magi2ExpertRead>? reader, IBackend backend, Magi2ExpertRead? next)
    {
        using StageProfiler.Scope timing = StageProfiler.Begin(backend, "magi2.expert", "wait_decode");
        Tensor data = reader is { Pending: true } ? reader.Take(this) : Load();
        // The next disk read can run during the current projection's scale reads, upload and CUDA decode.
        try
        {
            if (next is { } request)
                reader?.Start(request);
            if (!Packed)
                return data;
        }
        catch
        {
            data.Dispose();
            throw;
        }
        using (data)
            return Matrix.Decode(data, Head, Expert, backend);
    }

    internal Tensor Load() => Packed ? Matrix.Read(Head, Expert) : Matrix.ReadBf16(Head, Expert);
}
