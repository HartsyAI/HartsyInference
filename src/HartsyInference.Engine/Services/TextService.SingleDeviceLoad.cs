using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Runtime;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Services;

/// <summary>The steps the vision-language models that load on one device (MOSS-VL, Unlimited-SVG) share: no stage backends left over, a backend built for
/// the first listed device, and the slot's scheduler and placement state cleared once the model is in.</summary>
public sealed partial class TextService
{
    /// <summary>The backend a one-device vision-language load builds on: stage backends of the previous model are disposed, and a composite device key
    /// ("cuda:0+cuda:1") is cut to its first device with a warning, since these models have no layer split and a composite key passed whole would land on ordinal 0 unannounced.</summary>
    /// <param name="deviceKey">The slot's device key; replaced by the first device when it named a split.</param>
    /// <param name="modelName">The model's name for the warning.</param>
    private IBackend BackendForSingleDeviceLoad(TextDeviceSlot slot, ref string deviceKey, TextRequest request, string modelName)
    {
        if (slot.ExtraStageBackends is not null)
            DisposeStageBackends(slot);
        string buildSelector = string.IsNullOrWhiteSpace(request.Device) ? PrimaryDeviceKey() : request.Device.Trim().ToLowerInvariant();
        string[] shardDevices = ResolveShardDevices(deviceKey);
        if (shardDevices.Length >= 2)
        {
            Logs.Warning($"[TextService] '{deviceKey}' requests a {shardDevices.Length}-way split, but {modelName} loads on one device. "
                + $"Loading on '{shardDevices[0]}' only; the rest of the device list is ignored.");
            deviceKey = shardDevices[0];
            buildSelector = shardDevices[0];
        }

        if (request.Memory is { Devices: not null } or { PrimaryDevice: not null }) buildSelector = deviceKey;
        IBackend backend = slot.Backend ??= CreateBackendFor(buildSelector);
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
