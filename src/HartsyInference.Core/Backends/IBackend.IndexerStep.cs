using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Backends;

// One decode row of a pooled sparse-attention indexer (Qwen4's selection) with its row index read from a device position buffer, so a
// captured step appends and pools at whatever position it replays at.
public partial interface IBackend
{
    /// <summary>True when <see cref="IndexerAppendGroupMean"/> and <see cref="ScatterRowAtDeviceIndex"/> run on this backend.</summary>
    bool SupportsIndexerStep => false;

    /// <summary>Writes <paramref name="key"/> (<c>[dim]</c>) into row <c>p</c> of <paramref name="rawKeys"/> (<c>[rows, dim]</c>), where
    /// <c>p</c> is the second entry of the device position buffer <paramref name="devicePos"/>, then writes into <paramref name="mean"/> the
    /// mean of the <paramref name="groupSize"/> rows of the group holding <c>p</c>: summed in row order, then times <c>1 / groupSize</c>.
    /// Rows of the group past <c>p</c> are read as they stand; the mean is the group's once its last row is written.</summary>
    void IndexerAppendGroupMean(Tensor rawKeys, Tensor key, Tensor mean, ulong devicePos, int groupSize) =>
        throw NotSupportedPrimitive(nameof(IndexerAppendGroupMean));

    /// <summary>Writes <paramref name="row"/> into row <c>index[entry]</c> of <paramref name="table"/> (<c>[rows, width]</c>), the index read
    /// from the two-int device buffer <paramref name="index"/> (<see cref="AllocDevicePos"/>).</summary>
    void ScatterRowAtDeviceIndex(Tensor table, Tensor row, ulong index, int entry) =>
        throw NotSupportedPrimitive(nameof(ScatterRowAtDeviceIndex));
}
