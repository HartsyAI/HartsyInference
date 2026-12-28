using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;

namespace HartsyInference.Engine.Services;

public sealed partial class FxService
{
    /// <summary>Price the same local separator and runner as generation without opening a recording,
    /// fetching a release or warming the audio cache. A tensor table cannot verify the file digest.</summary>
    internal MemoryFit PreviewMemory(ModelSpec spec, MemoryPolicy? request, VramTier tier)
    {
        MemoryFit Unknown(string reason) => new() { Verdict = MemoryFitVerdict.Unknown, EffectiveTier = tier, Reason = reason };
        AudioModelSelector selector = AudioModelSelector.Parse(spec);
        if (DeFormerVariant(spec, selector, null) is not { } variant)
            return Unknown(PrimaryModelAdmission.MissingProfile(Modality.Fx));

        MemoryPolicy memory = _engine.ResolvePrimaryMemory(request);
        bool gpu = _engine.PrimaryIsGpu;
        if (string.IsNullOrWhiteSpace(selector.LocalPath))
            return Unknown("DeFormer needs a local .safetensors or .pt release for the selected variant.");

        try
        {
            AudioPlacement.Validate(_engine, memory, supportsLayerSharding: false);
            string device = gpu ? BackendFactory.CanonicalDeviceKey(_engine.PlacementSelector) : "cpu";
            AudioJob job = DeFormerJob(variant, selector.LocalPath, memory, cpu: !gpu, samples: 0, verify: null);
            if (_engine.AudioRuntime.PreviewWeights(job, out AudioLoadProfile? profile, out long reclaimable) is not { } state)
                return Unknown("Audio is busy. Preview again after the current request finishes.");
            if (profile is null)
                return Unknown("The cached DeFormer runner has no weight inventory. Unload it and preview again.");
            string source = state.Cached ? "Cached" : "Cold";
            string reason = $"{source} {variant.Id} on {device} needs at least {MemoryReservation.Size(profile.RequiredHostBytes(state.Cached))} "
                + "additional private memory for weights and separation. Clip buffers and the full peak are unknown. "
                + "The loader verifies the checkpoint digest on a cold load.";
            if (gpu) reason += " Device weights and workspace are unknown.";
            return AudioHostPreview.Assess("deformer", profile, state.Cached, reclaimable, _engine.HostMemoryProbe(), tier,
                reason, device: device);
        }
        catch (NotSupportedException error)
        {
            return Unknown(error.Message);
        }
        catch (Exception error) when (error is IOException or InvalidDataException or UnauthorizedAccessException)
        {
            return Unknown("Cannot read the local DeFormer inventory. Check the selected S or M release and its tensor table.");
        }
    }
}
