using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Engine.Tests.Services;

// The service schedules work on a pool thread. Follow its execution context across awaits.
// Dispose is observed before release. im2col is outside NativeBuffer and only lives for one convolution.
internal sealed class VisionStorageProbe(long native, long mapped) : TensorLifetimeProbe
{
    private readonly AsyncLocal<bool> _active = new() { Value = true };
    private readonly object _gate = new();
    internal long Native { get; private set; }
    internal long Scratch { get; private set; }
    internal long WithScratch { get; private set; }
    internal long Mapped { get; private set; }

    public override void OnCreated(Tensor tensor) => Sample(0);
    public override void OnMaterializing(Tensor tensor) => Sample(0);
    public override void OnDisposed(Tensor tensor, bool alreadyDisposed) => Sample(0);
    public override void OnCpuScratch(long bytes) => Sample(bytes);

    private void Sample(long scratch)
    {
        if (!_active.Value) return;
        long bytes = NativeBuffer.LiveBytes - native;
        lock (_gate)
        {
            Native = Math.Max(Native, bytes);
            Scratch = Math.Max(Scratch, scratch);
            WithScratch = Math.Max(WithScratch, bytes + scratch);
            Mapped = Math.Max(Mapped, MmapHandle.LiveMappedBytes - mapped);
        }
    }
}
