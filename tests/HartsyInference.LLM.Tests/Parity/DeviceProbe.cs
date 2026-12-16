using HartsyInference.Cuda;
using HartsyInference.Vulkan;

namespace HartsyInference.LLM.Tests.Parity;

internal static class DeviceProbe
{
    public static bool CudaReady => Cached.CudaFailure is null;
    public static bool VulkanReady => Cached.VulkanFailure is null;
    /// <summary>Whether the Vulkan device has VK_NV_cooperative_matrix2, which the coopmat2 GEMM needs.</summary>
    public static bool VulkanCoopMat2Ready => Cached.VulkanCoopMat2;
    public static string? CudaFailure => Cached.CudaFailure;
    public static string? VulkanFailure => Cached.VulkanFailure;

    /// <summary>Why a CUDA test needing <paramref name="devices"/> devices cannot run here, or null when it can. The device count is probed only
    /// when more than one device is needed.</summary>
    public static string? CudaSkipReason(int devices)
    {
        if (!CudaReady) return $"SKIPPED: no usable CUDA device or block-op PTX ({CudaFailure}); GPU check did not run.";
        if (devices > 1 && CudaTopology.Probe().Count < devices) return $"SKIPPED: fewer than {devices} CUDA devices; the multi-device check did not run.";
        return null;
    }

    /// <summary>Why a check of an sm_80 kernel module cannot run here, or null when it can: no CUDA device, a device below SM 8.0 (the
    /// module is skipped there by design), or a PTX file missing from the build. A module that is present on an SM 8.0 card must load, so the
    /// test asserts its route rather than skipping on a load failure.</summary>
    public static string? CudaSm80KernelSkipReason(params string[] ptxFiles)
    {
        if (CudaSkipReason(1) is { } noDevice) return noDevice;
        if (CudaTopology.ProbeDevice(0) is { } device && device.CcMajor < 8)
            return $"SKIPPED: SM {device.CcMajor}.{device.CcMinor} is below 8.0, where these kernels are not loaded by design.";
        string ptx = CudaPtxDirectory.Resolve();
        foreach (string file in ptxFiles)
            if (!File.Exists(Path.Combine(ptx, file))) return $"SKIPPED: {file} is not in {ptx}.";
        return null;
    }

    private static class Cached
    {
        public static readonly string? CudaFailure = ProbeCuda();
        public static readonly string? VulkanFailure = ProbeVulkan();
        public static readonly bool VulkanCoopMat2 = VulkanFailure is null && ProbeVulkanCoopMat2();
    }

    // A probe: any failure to open the device or read its kernels means this lane is not available here; the reason is reported.
    private static string? ProbeCuda()
    {
        try
        {
            string ptx = CudaPtxDirectory.Resolve();
            if (!File.Exists(Path.Combine(ptx, "hadamard.ptx")) || !File.Exists(Path.Combine(ptx, "fp8_block_linear.ptx")))
                return $"missing in {ptx}";
            using CudaBackend backend = new(0, ptx);
            return null;
        }
        catch (Exception ex)
        {
            return $"{ex.GetType().Name}: {ex.Message}";
        }
    }

    private static string? ProbeVulkan()
    {
        try
        {
            string spv = Path.Combine(AppContext.BaseDirectory, "Spirv");
            if (!File.Exists(Path.Combine(spv, "hadamard.spv")) || !File.Exists(Path.Combine(spv, "fp8_block_linear.spv")))
                return "hadamard.spv / fp8_block_linear.spv not built";
            using VulkanBackend backend = new();
            return null;
        }
        catch (Exception ex)
        {
            return $"{ex.GetType().Name}: {ex.Message}";
        }
    }

    private static bool ProbeVulkanCoopMat2()
    {
        using VulkanBackend backend = new();
        return backend.Vk.HasCooperativeMatrix2;
    }
}
