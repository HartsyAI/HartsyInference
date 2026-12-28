using System.Runtime.InteropServices;
using HartsyInference.Core.Logging;

namespace HartsyInference.Cuda;

/// <summary>Optional physical framebuffer reading. Windows can report a larger CUDA allocation budget through paging.
/// Match the UUID because CUDA ordinals and NVML indices are not interchangeable.</summary>
internal static partial class WindowsGpuMemory
{
    private const string Library = "nvml.dll";

    [StructLayout(LayoutKind.Sequential)]
    private struct Memory
    {
        internal ulong Total;
        internal ulong Free;
        internal ulong Used;
    }

    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [LibraryImport(Library, EntryPoint = "nvmlInit_v2")]
    private static partial int Initialize();

    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [LibraryImport(Library, EntryPoint = "nvmlShutdown")]
    private static partial int Shutdown();

    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [LibraryImport(Library, EntryPoint = "nvmlDeviceGetHandleByUUID", StringMarshalling = StringMarshalling.Utf8)]
    private static partial int Device(string uuid, out nint device);

    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [LibraryImport(Library, EntryPoint = "nvmlDeviceGetMemoryInfo")]
    private static partial int Read(nint device, out Memory memory);

    internal static long? PhysicalFree(CudaContext context)
    {
        if (!OperatingSystem.IsWindows()) return null;
        try
        {
            string uuid = $"GPU-{Guid.ParseExact(context.QueryDeviceUuid(), "N"):D}";
            if (Initialize() != 0) return null;
            try
            {
                if (Device(uuid, out nint handle) != 0 || Read(handle, out Memory memory) != 0
                    || memory.Total == 0 || memory.Free > memory.Total || memory.Total > long.MaxValue)
                    return null;
                return (long)memory.Free;
            }
            finally
            {
                _ = Shutdown();
            }
        }
        catch (Exception ex) when (ex is DllNotFoundException or EntryPointNotFoundException or BadImageFormatException or CudaException)
        {
            Logs.Debug($"[Memory] Physical GPU reading unavailable ({ex.Message}). Using the CUDA allocation budget.");
            return null;
        }
    }
}
