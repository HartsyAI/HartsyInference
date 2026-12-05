namespace HartsyInference.LLM.Qwen4;

/// <summary>What the Qwen4 PLE layer reads from a table: its shape, its integer buffers and F32 rows. Implemented by a safetensors shard
/// (<see cref="SafeTensorFile"/>) and by a GGUF tensor (<see cref="Qwen4GgufWeights"/>), so the layer is one code path for both.</summary>
internal interface IRowTable
{
    /// <summary>The shape of the tensor under <paramref name="key"/>.</summary>
    int[] ShapeOf(string key);

    /// <summary>The integer buffer under <paramref name="key"/>.</summary>
    long[] ReadI64(string key);

    /// <summary>Rows <c>[firstRow, firstRow + rowCount)</c> of the 2-D tensor under <paramref name="key"/>, as F32, row-major.</summary>
    float[] ReadRowsF32(string key, long firstRow, int rowCount, out int width);
}
