using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Quant;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Diffusion.Models.Magi2;

/// <summary>Read one output-row group from a dense or modality-stacked MAGI-2 projection.</summary>
internal sealed class Magi2Projection
{
    private const int ScaleGroup = Magi2ExpertMatrix.ScaleGroup;
    private readonly ShardedSafeTensorSet _source;
    private readonly string _weight;
    private readonly string _relative;
    private readonly string _channel;
    private readonly string _codebook;
    private readonly int _groups;
    private readonly int _rows;
    private readonly int _columns;
    private readonly bool _packed;

    internal Magi2Projection(ShardedSafeTensorSet source, string key, int rows, int columns, int groups, bool packed)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rows);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(columns);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(groups);
        _source = source;
        _weight = key + ".weight";
        _relative = key + ".weight_s_rel";
        _channel = key + ".weight_s_channel";
        _codebook = key + ".weight_codebook";
        _groups = groups;
        _rows = rows;
        _columns = columns;
        _packed = packed;
        int total = checked(rows * groups);
        if (!packed)
        {
            Magi2ExpertMatrix.Require(source, _weight, new TensorShape(total, columns), DType.BF16);
            return;
        }
        if (columns % Magi2ExpertMatrix.RotationGroup != 0)
            throw new ArgumentException($"W4A8 columns do not fit the rotation for '{key}'.");
        Magi2ExpertMatrix.Require(source, _weight, new TensorShape(total, columns / 2), DType.I8);
        Magi2ExpertMatrix.Require(source, _relative, new TensorShape(total, columns / ScaleGroup), DType.F8E4M3);
        Magi2ExpertMatrix.Require(source, _channel, new TensorShape(total), DType.F32);
        Magi2ExpertMatrix.Require(source, _codebook, new TensorShape(16), DType.F32);
        Magi2ExpertMatrix.ValidateDescriptor(source, key + ComfyQuantDescriptor.Suffix, bank: false);
    }

    /// <summary>Return caller-owned BF16 rows for a single group.</summary>
    internal Tensor Read(int group = 0)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(group);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(group, _groups);
        long row = (long)group * _rows;
        if (!_packed)
            return _source.ReadCopy(_weight, row * _columns * sizeof(ushort), new TensorShape(_rows, _columns));

        int scales = _columns / ScaleGroup;
        using Tensor packed = _source.ReadCopy(_weight, row * (_columns / 2), new TensorShape(_rows, _columns / 2));
        using Tensor relative = _source.ReadCopy(_relative, row * scales, new TensorShape(_rows, scales));
        using Tensor channel = _source.ReadCopy(_channel, row * sizeof(float), new TensorShape(_rows));
        using Tensor codebook = _source.ReadTensor(_codebook);
        return W4A8ConvRotCodec.DequantToBf16(packed, relative, channel, codebook, null,
            ScaleGroup, Magi2ExpertMatrix.RotationGroup, roundToNearestEven: true);
    }
}
