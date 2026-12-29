using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Norm;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Streaming;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Diffusion.Models.Magi2;

/// <summary>Reference MAGI-2 MoE branch over modality-sorted BF16 token rows. Borrows the checkpoint.</summary>
internal sealed class Magi2MoeLayer
{
    private const int Modalities = 3;
    private const int Width = 6144;
    private const int Hidden = Magi2ExpertMatrix.Intermediate;
    private const int Heads = Magi2ExpertMatrix.HeadCount;
    private const int HeadWidth = Magi2ExpertMatrix.HeadWidth;
    private readonly ShardedSafeTensorSet _source;
    private readonly string _norm;
    private readonly Magi2Projection _split;
    private readonly Magi2Projection _merge;
    private readonly Magi2Projection _sharedUp;
    private readonly Magi2Projection _sharedDown;
    private readonly Magi2Projection _specificUp;
    private readonly Magi2Projection _specificDown;
    private readonly Magi2RoutedHead[] _heads = new Magi2RoutedHead[Heads];

    internal Magi2MoeLayer(ShardedSafeTensorSet source, int layer, bool packed)
    {
        ArgumentNullException.ThrowIfNull(source);
        _source = source;
        string prefix = $"block.layers.{layer}.mlp.";
        _norm = prefix + "pre_norm.weight";
        Magi2ExpertMatrix.Require(source, _norm, new TensorShape(Modalities * Width), DType.F32);
        _split = new(source, prefix + "split_linear", Heads * HeadWidth, Width, 1, packed);
        _merge = new(source, prefix + "merge_linear", Width, Heads * HeadWidth, 1, packed);
        _sharedUp = new(source, prefix + "shared_gate_up_proj", 2 * Hidden, Width, 1, packed);
        _sharedDown = new(source, prefix + "shared_down_proj", Width, Hidden, 1, packed);
        _specificUp = new(source, prefix + "modality_gate_up_proj", 2 * Hidden, Width, Modalities, packed);
        _specificDown = new(source, prefix + "modality_down_proj", Width, Hidden, Modalities, packed);
        for (int h = 0; h < Heads; h++)
            _heads[h] = new Magi2RoutedHead(source, layer, h, packed);
    }

    /// <summary>Run one feed-forward branch. Observed intermediates are borrowed for the duration of the callback.</summary>
    internal void Forward(IBackend backend, Tensor output, Tensor input, ReadOnlySpan<int> sizes,
        CancellationToken cancel = default, Action<string, Tensor>? observe = null, Action<int, Tensor>? observeIds = null,
        long readAheadBytes = 0)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(readAheadBytes);
        Validate(input, output, sizes);
        cancel.ThrowIfCancellationRequested();
        using Tensor x = new(input.Shape, DType.F32);
        using Tensor wide = new(input.Shape, DType.F32);
        backend.CastToF32(wide, input);
        backend.OffloadActivation(wide);
        int row = 0;
        for (int m = 0; m < Modalities; m++)
        {
            if (sizes[m] == 0)
                continue;
            using Tensor scale = _source.ReadCopy(_norm, m * Width * sizeof(float), new TensorShape(Width));
            using Tensor rows = wide.SliceRows(row, sizes[m]);
            using Tensor target = x.SliceRows(row, sizes[m]);
            // A single BF16 boundary crossing in the pre-norm can change the eighth selected expert.
            backend.NormModulate(new NormModulateCall(target, rows, NormKind.RmsNorm, NormAxis.LastDim, 1e-6f, scale));
            backend.OffloadActivation(target);
            row += sizes[m];
        }
        Magi2ExpertLayer.RoundInPlace(backend, x);
        observe?.Invoke("normalized", x);

        using Tensor routed = new(x.Shape, DType.F32);
        Routed(backend, routed, x, cancel, observe, observeIds, readAheadBytes);
        observe?.Invoke("routed", routed);
        using Tensor shared = new(x.Shape, DType.F32);
        Expert(backend, shared, x, _sharedUp, _sharedDown, 0, cancel);
        observe?.Invoke("shared", shared);
        using Tensor specific = new(x.Shape, DType.F32);
        backend.OffloadActivation(x);
        row = 0;
        for (int m = 0; m < Modalities; m++)
        {
            if (sizes[m] == 0)
                continue;
            using Tensor rows = x.SliceRows(row, sizes[m]);
            using Tensor target = specific.SliceRows(row, sizes[m]);
            Expert(backend, target, rows, _specificUp, _specificDown, m, cancel);
            backend.OffloadActivation(target);
            row += sizes[m];
        }
        observe?.Invoke("specific", specific);
        backend.Add(shared, shared, specific);
        Magi2ExpertLayer.RoundInPlace(backend, shared);
        backend.Add(routed, routed, shared);
        backend.CastToBf16(output, routed);
    }

    /// <summary>Reject invalid modality partitions before reading any projection.</summary>
    internal static void Validate(Tensor input, Tensor output, ReadOnlySpan<int> sizes)
    {
        if (input.Shape.Rank != 2 || input.Shape[0] < 1 || input.Shape[1] != Width || output.Shape != input.Shape ||
            input.DType != DType.BF16 || output.DType != DType.BF16)
            throw new ArgumentException("MAGI-2 MoE requires matching BF16 [tokens, 6144] input and output.");
        if (sizes.Length != Modalities || sizes[0] < 0 || sizes[1] < 0 || sizes[2] < 0 ||
            (long)sizes[0] + sizes[1] + sizes[2] != input.Shape[0])
            throw new ArgumentException("Expected three nonnegative modality lengths covering all token rows.", nameof(sizes));
    }

    private void Routed(IBackend backend, Tensor output, Tensor x, CancellationToken cancel,
        Action<string, Tensor>? observe, Action<int, Tensor>? observeIds, long readAheadBytes)
    {
        using Tensor split = new(new TensorShape(x.Shape[0], Heads * HeadWidth), DType.F32);
        using (Tensor weights = _split.Read())
            backend.Linear(split, x, weights, null);
        Magi2ExpertLayer.RoundInPlace(backend, split);
        observe?.Invoke("split", split);
        TensorShape shape = new(x.Shape[0], HeadWidth);
        using Tensor part = new(shape, DType.F32);
        using Tensor input = new(shape, DType.BF16);
        using Tensor result = new(shape, DType.BF16);
        using TensorReadAhead<Magi2ExpertRead>? reader = readAheadBytes >= Magi2ExpertLayer.ReadAheadBytes
            ? new TensorReadAhead<Magi2ExpertRead>(static request => request.Load())
            : null;
        Tensor[] heads = new Tensor[Heads];
        try
        {
            for (int h = 0; h < Heads; h++)
            {
                cancel.ThrowIfCancellationRequested();
                backend.SliceLastDim(part, split, h * HeadWidth);
                backend.CastToBf16(input, part);
                _heads[h].Forward(backend, result, input, cancel, observeIds, reader);
                heads[h] = new Tensor(shape, DType.F32);
                backend.CastToF32(heads[h], result);
            }
            backend.Concat(split, heads, 1);
        }
        finally
        {
            foreach (Tensor? head in heads)
                head?.Dispose();
        }
        observe?.Invoke("heads", split);
        cancel.ThrowIfCancellationRequested();
        using Tensor merge = _merge.Read();
        backend.Linear(output, split, merge, null);
        Magi2ExpertLayer.RoundInPlace(backend, output);
    }

    private static void Expert(IBackend backend, Tensor output, Tensor x, Magi2Projection up,
        Magi2Projection down, int group, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        using Tensor hidden = new(new TensorShape(x.Shape[0], Hidden), DType.F32);
        using (Tensor weights = up.Read(group))
            Magi2ExpertLayer.ProjectHidden(backend, hidden, x, weights);
        cancel.ThrowIfCancellationRequested();
        using Tensor projection = down.Read(group);
        backend.Linear(output, hidden, projection, null);
        Magi2ExpertLayer.RoundInPlace(backend, output);
    }
}
