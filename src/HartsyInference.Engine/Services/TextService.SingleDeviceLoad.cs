using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Runtime;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Services;

/// <summary>Backend reuse for one-device loads and the shared MOSS-VL and Unlimited-SVG load steps.</summary>
public sealed partial class TextService
{
    /// <summary>Called after unloading the previous model. A split can leave its last stage in the slot, and
    /// a host-only directory can leave a CPU backend in a GPU slot. Neither can serve a different device.</summary>
    internal static void RetireMismatchedBackend(TextDeviceSlot slot, string deviceKey)
    {
        if (slot.ExtraStageBackends is not null || slot.Backend is { } backend && backend.Device.ToString() != deviceKey)
            DisposeStageBackends(slot);
    }

    private IBackend SingleDeviceBackend(TextDeviceSlot slot, string deviceKey)
    {
        if (deviceKey.Contains('+')) throw new NotSupportedException("This model requires a single device.");
        RetireMismatchedBackend(slot, deviceKey);
        return slot.Backend ??= CreateBackendFor(deviceKey);
    }

    /// <summary>The selector has been resolved before taking the slot and its device gate.</summary>
    private IBackend BackendForSingleDeviceLoad(TextDeviceSlot slot, string deviceKey, TextRequest request, string modelName)
    {
        if (ResolveShardDevices(deviceKey).Length >= 2)
            Logs.Warning($"[TextService] {modelName} loads on one device. Using '{deviceKey}' only.");
        IBackend backend = SingleDeviceBackend(slot, deviceKey);
        if (request.Memory is { } memory) MemoryDevices.ValidateBackend(backend, memory);
        ApplyCacheWeightCastsOverride(slot, request, [backend]);
        return backend;
    }

    /// <summary>Gives back what a load that failed part-way left resident in the backend's cache: disposing the host tensors does not release it, and with the
    /// slot's model unset the next unload would skip the device cleanup.</summary>
    private static void FreeAfterFailedLoad(IBackend backend, string modelName)
    {
        try { backend.FreeAllDeviceMemory(); }
        catch (Exception freeError) { Logs.Warning($"[TextService] Freeing device memory after a failed {modelName} load failed: {freeError.Message}"); }
    }

    /// <summary>Clears what belonged to the slot's previous model once a one-device vision-language model is loaded from <paramref name="path"/>.</summary>
    private static void MarkSingleDeviceModelLoaded(TextDeviceSlot slot, string path)
    {
        slot.Scheduler = null;
        slot.PlannedPlacement = null;
        slot.PlacementRequested = null;
        slot.PreloadRedundantWeightSplitsApplied = null;
        slot.LoadedPath = path;
    }

    /// <summary>Refuses a checkpoint folder on the CPU when the host cannot hold it widened: the CPU path keeps every projection as F32, <paramref name="widen"/>
    /// times the shards on disk (2 for BF16), plus a fixed 4 GB margin for activations and the mapped shards' pages.</summary>
    /// <param name="availableKb">Free host RAM in KiB; below zero means unknown, and nothing is refused. Zero is a known, exhausted budget.</param>
    /// <param name="remedy">The advice the message ends with.</param>
    internal static void EnsureRamHeadroomForWidenedShardsOnCpu(string folder, long availableKb, string modelName, long widen, string remedy)
    {
        if (availableKb < 0 || !Directory.Exists(folder))
            return;
        long shardBytes = Directory.EnumerateFiles(folder, "*.safetensors").Sum(LinkedFileLength.Of);
        const long MarginBytes = 4L << 30;
        long requiredBytes = widen * shardBytes + MarginBytes;
        long availableBytes = availableKb * 1024;
        if (availableBytes < requiredBytes)
            throw new HartsyInferenceException(
                $"Not enough free host RAM to load {modelName} '{Path.GetFileName(folder.TrimEnd(Path.DirectorySeparatorChar))}' on the CPU: "
                + $"{availableBytes / (double)(1L << 30):0.0} GB free, need about {requiredBytes / (double)(1L << 30):0.0} GB "
                + $"(the {shardBytes / (double)(1L << 30):0.0} GB of shards widened to F32, plus a margin). {remedy}");
    }
}
