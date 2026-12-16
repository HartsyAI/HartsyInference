// One decode row of a pooled sparse-attention indexer with its row index from a device buffer (IBackend.IndexerAppendGroupMean,
// IBackend.ScatterRowAtDeviceIndex), so a captured step appends and pools at the position it replays at.
//
//   indexer_append_group_mean_f32   rawKeys[p] = key, then mean = (rawKeys[g0] + ... + rawKeys[g0 + G - 1]) * (1 / G), g0 = p / G * G,
//                                   summed in row order (the strided copy, accumulations and scale of the multi-row pooling).
//   scatter_row_device_index_f32    table[index[entry]] = row.
//
// Each thread owns columns c, c + blockDim.x, ...: it writes row p's column and reads the group's columns, so no barrier is needed.
// Build: src/HartsyInference.Cuda/Kernels/lm/build.sh (nvrtc).

extern "C" __global__ void indexer_append_group_mean_f32(
    float* __restrict__ rawKeys, const float* __restrict__ key, float* __restrict__ mean, const int* __restrict__ devicePos,
    int groupSize, int dim)
{
    const int p = devicePos[1];
    const long long g0 = (long long)(p / groupSize) * groupSize;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < dim; c += gridDim.x * blockDim.x)
    {
        rawKeys[(long long)p * dim + c] = key[c];
        float sum = rawKeys[g0 * dim + c];
        for (int o = 1; o < groupSize; o++) sum = __fadd_rn(sum, rawKeys[(g0 + o) * dim + c]);
        mean[c] = __fmul_rn(sum, 1.0f / (float)groupSize);
    }
}

extern "C" __global__ void scatter_row_device_index_f32(
    float* __restrict__ table, const float* __restrict__ row, const int* __restrict__ index, int entry, int width)
{
    const long long r = index[entry];
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < width; c += gridDim.x * blockDim.x) table[r * width + c] = row[c];
}
