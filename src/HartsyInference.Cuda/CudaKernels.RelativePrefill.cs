namespace HartsyInference.Cuda;

public sealed partial class CudaKernels
{
    private nint _relativePrefill;

    /// <summary>True when the optional F32 relative prefill module loaded on this device.</summary>
    internal bool HasRelativePrefill => _relativePrefill != 0;

    private void LoadRelativePrefillKernel()
    {
        string path = Ptx("relative_prefill_f32");
        if (CanLoad(path)) _relativePrefill = LoadOwnedModule(path).GetFunction("relative_prefill_f32");
    }

    /// <summary>Launches 128-channel grouped attention, reusing global score storage only for long full histories.</summary>
    internal unsafe void LaunchRelativePrefill(ulong output, ulong query, ulong kv, ulong relative, ulong bias, ulong sinks,
        ulong gate, int rows, int prefix, int heads, int kvHeads, int extent, int window, ulong scratch, int columns, int batch, nint stream)
    {
        float scale = 1f / MathF.Sqrt(128);
        int offset = 0;
        void** args = stackalloc void*[] { &output, &query, &kv, &relative, &bias, &sinks, &gate, &prefix, &heads, &kvHeads,
            &extent, &window, &scale, &scratch, &columns, &offset };
        uint shared = scratch == 0 ? (uint)(columns * sizeof(float)) : 0;
        int items = rows * heads;
        for (; offset < items; offset += batch)
        {
            uint blocks = (uint)Math.Min(batch, items - offset);
            CudaDriverApi.cuLaunchKernel(_relativePrefill, blocks, 1, 1, 128, 1, 1, shared, stream, (nint)args, 0).ThrowOnError();
        }
    }
}
