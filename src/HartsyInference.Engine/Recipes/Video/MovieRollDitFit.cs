using HartsyInference.Core.Backends;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Placement;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Recipes.Video;

/// <summary>Whether a backend without weight streaming (Vulkan) can hold the whole MovieRoll DiT at the dtype it keeps it in.</summary>
/// <remarks>Such a backend holds the checkpoint's dtype, except what <see cref="MovieRollRecipe.DitHalfCastSources"/> casts to F16 at load (BF16
/// everywhere, FP32 only on CUDA), so the released FP32 file stays FP32. The size comes from the header's tensor inventory, not the file's length,
/// which a symbolic link reports as its own. Only the weights are judged. A backend with a streaming cache (CUDA) or without device memory (CPU) is
/// never refused and reads no header.</remarks>
internal static class MovieRollDitFit
{
    /// <summary>Why <paramref name="backend"/> cannot hold the DiT whose header inventory <paramref name="inventory"/> returns, or null.</summary>
    /// <param name="checkFree">True compares the DiT with the device's free memory as well as its size (at load); false with its size alone (at
    /// planning, where a model still cached may be evicted before the load).</param>
    public static string? Refusal(IBackend backend, Func<IEnumerable<SafeTensorDescriptor>> inventory, bool checkFree)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(inventory);
        if (backend.StreamingCache is not null) return null;
        DeviceMemoryUsage memory = backend.GetDeviceMemoryUsage();
        if (memory.TotalBytes <= 0) return null;
        if (checkFree)
        {
            // Blocks the allocator still reserves count as used on Vulkan; returned first, the free figure is what the upload gets.
            backend.TrimMemoryPool();
            memory = backend.GetDeviceMemoryUsage();
        }
        HeldDit dit = Held(inventory(), MovieRollRecipe.DitHalfCastSources(backend));
        long? available = checkFree ? memory.FreeBytes + Math.Max(0, memory.PoolReservedBytes - memory.PoolUsedBytes) : null;
        return Decide(backend.Capabilities.Name, memory.TotalBytes, available, dit);
    }

    /// <summary>The DiT's bytes as held: each tensor at its stored size, or at F16 when its dtype is in <paramref name="castSources"/>.</summary>
    public static HeldDit Held(IEnumerable<SafeTensorDescriptor> inventory, IReadOnlyCollection<DType> castSources)
    {
        long bytes = 0, f32 = 0;
        foreach (SafeTensorDescriptor tensor in inventory)
        {
            if (castSources.Contains(tensor.DType))
            {
                bytes += DType.F16.ComputeByteCount(tensor.Shape.ElementCount);
                continue;
            }
            bytes += tensor.ByteLength;
            if (tensor.DType == DType.F32) f32 += tensor.ByteLength;
        }
        return new HeldDit(bytes, f32);
    }

    /// <summary>The refusal for <paramref name="dit"/> on a non-streaming device, or null when it fits what is left after the per-device reserve.</summary>
    /// <param name="availableBytes">What the device can still hand out; null judges the device's size alone.</param>
    public static string? Decide(string backendName, long totalBytes, long? availableBytes, HeldDit dit)
    {
        long reserve = PlacementPlanner.PerDeviceReserveBytes;
        long room = Math.Min(totalBytes, availableBytes ?? totalBytes);
        long usable = Math.Max(0, room - reserve);
        if (dit.Bytes <= usable) return null;
        string have = availableBytes is long free ? $"{ByteFormat.GbF1(free)} free of {ByteFormat.GbF1(totalBytes)}" : ByteFormat.GbF1(totalBytes);
        string needs = dit.F32Bytes > 0
            ? $"{ByteFormat.GbF1(dit.Bytes)} ({ByteFormat.GbF1(dit.F32Bytes)} of it FP32, which only the CUDA backend casts to F16 at load)"
            : ByteFormat.GbF1(dit.Bytes);
        string change = dit.F32Bytes > 0 && dit.F16CopyBytes <= usable
            ? $"Load an F16 copy of the DiT instead ({ByteFormat.GbF1(dit.F16CopyBytes)}), written by tools/CheckpointRepacker: "
                + "CheckpointRepacker <dit>.safetensors <dit-f16>.safetensors --model movieroll --dtype fp16. Its output on this backend is not "
                + "parity-checked against CUDA. Or run on the CUDA backend, which streams the blocks and casts the released file to F16 at load."
            : "Run on the CUDA backend, which streams the blocks" + (dit.F32Bytes > 0 ? " and casts the released file to F16 at load." : ".");
        return $"MovieRoll cannot run on {backendName}: this backend has no weight streaming, so the whole DiT is uploaded at its checkpoint dtype and "
            + $"stays on the device. The DiT needs {needs}; the device has {have}, {ByteFormat.GbF1(usable)} usable after the {ByteFormat.GbF1(reserve)} "
            + $"kept for activations and the KV cache. {change}";
    }

    /// <summary>The DiT's bytes as a backend holds them, and how many of those are FP32 weights the backend does not cast.</summary>
    internal readonly record struct HeldDit(long Bytes, long F32Bytes)
    {
        /// <summary>The same DiT with its FP32 weights stored as F16: the size of an F16 copy.</summary>
        public long F16CopyBytes => Bytes - (F32Bytes / 2);
    }
}
