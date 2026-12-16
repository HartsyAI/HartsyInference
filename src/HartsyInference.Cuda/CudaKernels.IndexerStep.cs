namespace HartsyInference.Cuda;

// One decode row of a pooled indexer with its row index on the device (Kernels/lm/indexer_step_f32.cu).
public sealed partial class CudaKernels
{
    private CudaModule? _indexerStepModule;
    private nint _indexerAppendGroupMean, _scatterRowDeviceIndex;

    /// <summary>True when indexer_step_f32.ptx loaded.</summary>
    public bool HasIndexerStepKernels => _scatterRowDeviceIndex != 0;

    // Optional module: without it the selection step runs eagerly on the multi-row ops.
    private void LoadIndexerStepKernels()
    {
        string path = Ptx("indexer_step_f32");
        if (!CanLoad(path)) return;
        _indexerStepModule = LoadOwnedModule(path);
        _indexerAppendGroupMean = _indexerStepModule.GetFunction("indexer_append_group_mean_f32");
        _scatterRowDeviceIndex = _indexerStepModule.GetFunction("scatter_row_device_index_f32");
    }

    /// <summary>The key into row <c>devicePos[1]</c> of the raw keys, then the mean of that row's group.</summary>
    public unsafe void LaunchIndexerAppendGroupMean(ulong rawKeys, ulong key, ulong mean, ulong devicePos, int groupSize, int dim, nint stream)
    {
        if (!HasIndexerStepKernels) throw new InvalidOperationException("indexer_step_f32.ptx not present in the Ptx folder.");
        ulong rA = rawKeys, kA = key, mA = mean, pA = devicePos;
        int gA = groupSize, dA = dim;
        void** a = stackalloc void*[6];
        a[0] = &rA; a[1] = &kA; a[2] = &mA; a[3] = &pA; a[4] = &gA; a[5] = &dA;
        CudaDriverApi.cuLaunchKernel(_indexerAppendGroupMean, (uint)((dim + 127) / 128), 1, 1, 128, 1, 1, 0, stream, (nint)a, 0).ThrowOnError();
    }

    /// <summary>The row into row <c>index[entry]</c> of the table.</summary>
    public unsafe void LaunchScatterRowDeviceIndex(ulong table, ulong row, ulong index, int entry, int width, nint stream)
    {
        if (!HasIndexerStepKernels) throw new InvalidOperationException("indexer_step_f32.ptx not present in the Ptx folder.");
        ulong tA = table, rA = row, iA = index;
        int eA = entry, wA = width;
        void** a = stackalloc void*[5];
        a[0] = &tA; a[1] = &rA; a[2] = &iA; a[3] = &eA; a[4] = &wA;
        CudaDriverApi.cuLaunchKernel(_scatterRowDeviceIndex, (uint)((width + 127) / 128), 1, 1, 128, 1, 1, 0, stream, (nint)a, 0).ThrowOnError();
    }
}
