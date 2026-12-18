using HartsyInference.Core.Backends.Host;
using HartsyInference.Core.Imaging;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Vulkan;

// Colour conversions on the device (Shaders/oklab_clip_gamut.comp.glsl).
public sealed partial class VulkanBackend
{
    /// <inheritdoc />
    public void ClipOkLabGamut(Tensor output, Tensor input, in OkLabNormalization normalization)
    {
        using OpScope _op = EnterOp();
        long pixels = OkLabGamutReference.Validate(output, input, normalization);
        if (input.ElementCount > uint.MaxValue)
            throw new NotSupportedException($"Vulkan ClipOkLabGamut addresses at most {uint.MaxValue} elements; got {input.Shape}.");
        VulkanBuffer inBuf = GetBuffer(input);
        VulkanBuffer outBuf = _xfer.AllocateDevice((ulong)(input.ElementCount * sizeof(float)));
        try
        {
            VulkanKernel kernel = GetKernel("oklab_clip_gamut", 2, _default1DSpec);
            Span<byte> pcBytes = stackalloc byte[(int)VulkanDescriptorManager.PushConstantRangeBytes];
            Authoring.PushConstants pc = new(pcBytes);
            pc.U32((uint)pixels);
            pc.F32(normalization.MeanL); pc.F32(normalization.MeanA); pc.F32(normalization.MeanB);
            pc.F32(normalization.StdL); pc.F32(normalization.StdA); pc.F32(normalization.StdB);
            Dispatch(kernel, [inBuf.Handle, outBuf.Handle], pc.Written, GroupCount(pixels, LocalX1D));
            CacheOutput(output, outBuf);
        }
        catch (Exception ex)
        {
            Logs.Error("Vulkan ClipOkLabGamut dispatch failed", ex);
            outBuf.Dispose();
            throw;
        }
    }
}
