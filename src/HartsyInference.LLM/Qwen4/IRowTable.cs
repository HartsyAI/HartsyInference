namespace HartsyInference.LLM.Qwen4;

/// <summary>What the Qwen4 PLE layer reads from a table: its shape, its integer buffers and F32 rows. Implemented by a safetensors shard
/// (<see cref="SafeTensorFile"/>) and by a GGUF tensor (<see cref="Qwen4GgufWeights"/>), so the layer is one code path for both.</summary>
internal interface IRowTable
{
    /// <summary>Whether <see cref="ReadRowF32"/> may run from several threads at once; a file read through a shared stream may not.</summary>
    bool ConcurrentReads => false;

    /// <summary>The shape of the tensor under <paramref name="key"/>.</summary>
    int[] ShapeOf(string key);

    /// <summary>The integer buffer under <paramref name="key"/>.</summary>
    long[] ReadI64(string key);

    /// <summary>Rows <c>[firstRow, firstRow + rowCount)</c> of the 2-D tensor under <paramref name="key"/>, as F32, row-major.</summary>
    float[] ReadRowsF32(string key, long firstRow, int rowCount, out int width);

    /// <summary>Row <paramref name="row"/> as F32 into <paramref name="destination"/> (the row width), without allocating.</summary>
    void ReadRowF32(string key, long row, Span<float> destination)
    {
        ReadRowsF32(key, row, 1, out int width).AsSpan(0, width).CopyTo(destination);
    }

    /// <summary>Hints that these rows will be read soon, so a mapped table can start reading their pages together; false when the table or the OS
    /// took no hint. Never changes a result.</summary>
    bool PrefetchRows(string key, ReadOnlySpan<long> rows) => false;

    /// <summary>Tells the table every page of it is in memory (a finished warm-up), so it can skip hints. A later eviction only costs a page fault.</summary>
    void MarkResident()
    {
    }
}
