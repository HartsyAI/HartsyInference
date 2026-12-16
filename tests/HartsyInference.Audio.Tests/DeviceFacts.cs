using HartsyInference.Audio.Tests.VoiceIsolator;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Audio.Tests;

/// <summary>Real-weights fact that also needs a CUDA device; reported as skipped (never passed) when the weights or the device are missing.
/// The device check is the shared probe in tests/Shared/GpuDeviceFacts.cs (the same one <c>CudaDeviceFactAttribute</c> uses). With
/// <c>HARTSY_REQUIRE_REAL_WEIGHTS=1</c> it always runs, so either one missing is a failure.</summary>
public sealed class CudaRealWeightsFactAttribute : RealWeightsFactAttribute
{
    public CudaRealWeightsFactAttribute(params string[] environmentVariables) : base(environmentVariables)
    {
        if (Skip is null && !Required && GpuDevices.CudaFailure is { } failure) Skip = $"SKIPPED: no usable CUDA device ({failure}); GPU check did not run.";
    }
}

/// <summary>Real-weights fact that also needs a Vulkan device; reported as skipped (never passed) when the weights or the device are missing.
/// The device check is the shared probe in tests/Shared/GpuDeviceFacts.cs (the same one <c>VulkanDeviceFactAttribute</c> uses). With
/// <c>HARTSY_REQUIRE_REAL_WEIGHTS=1</c> it always runs, so either one missing is a failure.</summary>
public sealed class VulkanRealWeightsFactAttribute : RealWeightsFactAttribute
{
    public VulkanRealWeightsFactAttribute(params string[] environmentVariables) : base(environmentVariables)
    {
        if (Skip is null && !Required && GpuDevices.VulkanFailure is { } failure) Skip = $"SKIPPED: no usable Vulkan device ({failure}); GPU check did not run.";
    }
}

/// <summary>A fact that needs one local file and a CUDA device; reported as skipped (never passed) when either is
/// missing.</summary>
public sealed class CudaPresentFileFactAttribute : FactAttribute
{
    public CudaPresentFileFactAttribute(string path)
    {
        if (!File.Exists(path)) Skip = $"SKIPPED: '{path}' is not on this machine; the GPU check did not run.";
        else if (GpuDevices.CudaFailure is { } failure) Skip = $"SKIPPED: no usable CUDA device ({failure}); GPU check did not run.";
    }
}

/// <summary>A fact that needs one local file and a Vulkan device; reported as skipped (never passed) when either is
/// missing.</summary>
public sealed class VulkanPresentFileFactAttribute : FactAttribute
{
    public VulkanPresentFileFactAttribute(string path)
    {
        if (!File.Exists(path)) Skip = $"SKIPPED: '{path}' is not on this machine; the GPU check did not run.";
        else if (GpuDevices.VulkanFailure is { } failure) Skip = $"SKIPPED: no usable Vulkan device ({failure}); GPU check did not run.";
    }
}
