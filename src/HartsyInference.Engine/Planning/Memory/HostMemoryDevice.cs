using HartsyInference.Core.Backends;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>What the host check needs to know about the device a run is placed on: whether it can stream, its usable memory, the
/// dtypes it keeps resident, the VRAM policy, and whether it multiplies NVFP4 natively (which keeps a text encoder's groups packed).</summary>
internal readonly record struct HostMemoryDevice(bool CanStream, long UsableBytes, Func<DType, bool> ResidentQuant, VramPolicy Policy,
    bool NativeNvfp4)
{
    /// <summary>The device <paramref name="backend"/> drives, with <paramref name="usableBytes"/> of memory under
    /// <paramref name="policy"/>.</summary>
    public static HostMemoryDevice Of(IBackend backend, long usableBytes, VramPolicy policy) =>
        new(backend.StreamingCache is not null, usableBytes, backend.SupportsResidentQuant, policy, backend.Capabilities.NativeBlockScaledGemm);
}
