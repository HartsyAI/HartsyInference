using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Core.Tests.Tensors;

/// <summary><c>Tensor.HostStorageNeverMaterialized</c> is what lets a backend hand a partial scatter a zero-filled device buffer instead of an upload of the tensor's zeros. It must be true only when the
/// zeros are the whole truth: a tensor whose latest bytes live on a device (this backend's or another's: a pending sync callback, an extra binding, a dispose-only binding) or whose host buffer exists is not it.</summary>
public sealed class HostStorageNeverMaterializedTests
{
    private static Tensor Fresh() => new(new TensorShape(1L, 64), DType.F32);

    [Fact]
    public void AFreshLazyTensorIsNeverMaterialisedUntilTheHostTouchesIt()
    {
        using Tensor t = Fresh();
        Assert.True(t.HostStorageNeverMaterialized);
        _ = t.AsReadOnlySpan<float>()[0];   // materialises the zeroed host buffer
        Assert.False(t.HostStorageNeverMaterialized);
    }

    [Fact]
    public void ATensorWhoseLatestBytesAreOnADeviceIsNot()
    {
        using Tensor t = Fresh();
        t.SetGpuBinding(1, () => { }, () => { });
        Assert.False(t.HostStorageNeverMaterialized);   // a pending sync callback: another backend wrote it and a host read would copy its device buffer back
        t.ClearGpuBinding(1);
        Assert.True(t.HostStorageNeverMaterialized);
    }

    [Fact]
    public void ATensorHeldByASecondBackendIsNot()
    {
        using Tensor t = Fresh();
        t.SetGpuBinding(1, () => { }, () => { });
        t.SetGpuBinding(2, () => { }, () => { });   // a second owner lands in the overflow list
        t.ClearGpuBinding(1);                        // the first leaves; the second is promoted into the fast slot
        Assert.False(t.HostStorageNeverMaterialized);
        t.ClearGpuBinding(2);
        Assert.True(t.HostStorageNeverMaterialized);
    }
}
