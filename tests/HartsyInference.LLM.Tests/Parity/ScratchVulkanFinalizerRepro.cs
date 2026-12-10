using System.Runtime.CompilerServices;
using HartsyInference.Core.Backends.Attention;
using HartsyInference.Core.Tensors;
using HartsyInference.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Parity;

/// <summary>Scratch, not committed: does a forced collection after a Vulkan backend is disposed crash the process?</summary>
[Trait("Category", "Scratch")]
public sealed class ScratchVulkanFinalizerRepro(ITestOutputHelper output)
{
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void OneBackend(int kind)
    {
        using VulkanBackend backend = new();
        using Tensor q = new(new TensorShape(1, 2, 6, 64), DType.F32);
        using Tensor k = new(new TensorShape(1, 2, 9, 64), DType.F32);
        using Tensor v = new(k.Shape, DType.F32);
        using Tensor o = new(q.Shape, DType.F32);
        if (kind == 0) backend.ScaledDotProductAttention(o, q, k, v, null, 0.125f);
        else if (kind == 1) backend.ScaledDotProductAttention(o, q, k, v, null, 0.125f, allowF16: true);
        else
        {
            using Tensor mask = new(new TensorShape(1, 1, 1, 9), DType.F32);
            backend.ScaledDotProductAttention(o, q, k, v, mask, 0.125f, allowF16: true);
        }
        backend.Sync();
    }

    [VulkanTheory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public void CollectAfterDispose(int kind)
    {
        for (int i = 0; i < 20; i++)
        {
            OneBackend(kind);
            GC.Collect();
            GC.WaitForPendingFinalizers();
            GC.Collect();
        }
        output.WriteLine($"kind {kind}: survived 20 dispose-then-collect rounds");
    }
}
