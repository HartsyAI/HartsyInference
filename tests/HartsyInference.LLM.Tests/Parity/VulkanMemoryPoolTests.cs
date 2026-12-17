using HartsyInference.Core.Tensors;
using HartsyInference.Vulkan;
using Xunit;

namespace HartsyInference.LLM.Tests.Parity;

/// <summary>Where the Vulkan memory pool puts small buffers that live on.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class VulkanMemoryPoolTests
{
    private const int SmallBuffers = 24;
    private const long Megabyte = 1024 * 1024, LargeBytes = 256 * Megabyte;

    /// <summary>Small results made after a large one was freed, and kept, must not hold the large one's block: a trim gives it back to the driver.</summary>
    [VulkanFact]
    public void SmallBuffersThatLiveOnDoNotHoldALargeFreedBlock()
    {
        using VulkanBackend backend = new();
        using Tensor small = Filled(Megabyte);
        List<Tensor> kept = [];
        try
        {
            using (Tensor large = Filled(LargeBytes)) Scaled(backend, large).Dispose();
            backend.Sync();
            for (int i = 0; i < SmallBuffers; i++) kept.Add(Scaled(backend, small));
            backend.TrimMemoryPool();

            (long used, long reserved, _, _) = backend.MemoryStats;
            Assert.True(used >= SmallBuffers * Megabyte, $"The kept results are not on the device: {used / Megabyte} MB used.");
            Assert.True(reserved < LargeBytes, $"{reserved / Megabyte} MB still reserved for {used / Megabyte} MB in use.");
        }
        finally
        {
            foreach (Tensor tensor in kept) tensor.Dispose();
        }
    }

    private static Tensor Scaled(VulkanBackend backend, Tensor input)
    {
        Tensor output = new(input.Shape, DType.F32);
        backend.Scale(output, input, 2f);
        return output;
    }

    private static Tensor Filled(long bytes)
    {
        Tensor tensor = new(new TensorShape(bytes / sizeof(float)), DType.F32);
        tensor.AsSpan<float>().Fill(1f);
        return tensor;
    }
}
