using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Core.Tests.Tensors;

public sealed class TensorHostStorageTests
{
    [Fact]
    public void OnlyTheLiveOwnerReportsMaterializedBytes()
    {
        using Tensor original = new(new TensorShape(2, 64), DType.F32);
        Assert.True(original.OwnsMemory);
        Assert.Equal(0, original.OwnedHostBytes);
        original.AsSpan<float>()[0] = 42;
        Assert.Equal(512, original.OwnedHostBytes);
        using (Tensor view = original.SliceRows(0, 1))
        {
            Assert.Equal(0, view.OwnedHostBytes);
            Assert.Equal(42, view.AsReadOnlySpan<float>()[0]);
        }
        using Tensor moved = original.IntoShape(new TensorShape(4, 32));
        Assert.Equal(0, original.OwnedHostBytes);
        Assert.Equal(512, moved.OwnedHostBytes);
        moved.Dispose();
        Assert.Equal(0, moved.OwnedHostBytes);
    }
}
