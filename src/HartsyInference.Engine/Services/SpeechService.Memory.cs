using System.Text.Json;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;

namespace HartsyInference.Engine.Services;

public sealed partial class SpeechService
{
    /// <summary>Read the selected local voice without acquiring assets or opening a device.</summary>
    internal Func<string, AudioLoadProfile?> PiperInventory { get; set; } = PiperWeightInventory.Read;

    // Reader diagnostics can include absolute paths or tokenizer input. Audio errors also log
    // the full exception chain, so keep those details out of the replacement exception.
    private sealed class KyutaiInventoryException() : HartsyInferenceException(
        "Cannot read the local Kyutai TTS inventory. Check the 1.6B backbone, Mimi codec, tokenizer and selected voice.");

    /// <summary>Translate only local inventory failures. Admission, cancellation and execution errors propagate unchanged.</summary>
    private static T ReadKyutaiInventory<T>(Func<T> read)
    {
        try
        {
            return read();
        }
        catch (Exception ex) when (ex.GetType() == typeof(HartsyInferenceException)
            || ex is IOException or UnauthorizedAccessException or InvalidDataException or JsonException
                or UnsupportedModelException or ArgumentException or FormatException or OverflowException)
        {
            throw new KyutaiInventoryException();
        }
    }

    private sealed record SpeechSelection(TtsModelDescriptor Descriptor, string Variant, string Repo, string Key,
        MemoryPolicy? Memory, Func<AudioLoadProfile?>? ReadProfile)
    {
        internal long EstimateWeightBytes() => ReadProfile is null
            ? AudioWeightFootprint.Estimate(Repo, "tts", Descriptor.PromotesHalfToF32)
            : ReadProfile() is { } voice ? checked(voice.MappedBytes + voice.MaterializedBytes) : 0;
    }

    /// <summary>Both a forecast and a load must choose the same voice, runner key and allowed devices.</summary>
    private SpeechSelection Select(ModelSpec spec, string? voice, MemoryPolicy? request, string? text, bool preview = false)
    {
        AudioModelSelector selector = AudioModelSelector.Parse(spec);
        TtsModelDescriptor descriptor = TtsCatalog.Resolve(selector.Id);
        bool kyutai = descriptor == KyutaiTtsModel.Descriptor;
        if (kyutai) _ = KyutaiTtsModel.VoiceFile(voice);
        bool kyutaiCpu = kyutai && !_engine.PrimaryIsGpu;
        MemoryPolicy? memory = null;
        if (request is not null || _engine.MemoryPolicy is not null)
        {
            memory = _engine.ResolvePrimaryMemory(request);
            // Only the known minimum can be compared with a Kyutai RAM cap. All other audio
            // restrictions still apply, and a passing minimum cannot authorize capped synthesis.
            AudioPlacement.Validate(_engine, kyutaiCpu ? memory with { RamLimit = null } : memory, descriptor.SupportsLayerSharding);
        }
        string variant = ResolveVariant(selector, descriptor, voice);
        // Bare Piper, piper:default and its named default open exactly the same two files.
        if (descriptor == PiperModel.Descriptor) variant = PiperModel.ResolveVoice(variant);
        string repo = descriptor.ResolveRepo(variant);
        string tag = descriptor.ResolveCacheTag?.Invoke(variant) ?? "";
        string key = repo + (tag.Length > 0 ? "|" + tag : "") + (descriptor.VoiceSelectsWeights ? "|" + variant : "");
        Func<AudioLoadProfile?>? read = descriptor == PiperModel.Descriptor ? () => PiperInventory(variant)
            : kyutaiCpu ? () => ReadKyutaiInventory(KyutaiInventory)?.ToAudioLoadProfile() : null;
        SpeechSelection selected = new(descriptor, variant, repo, key, memory, read);
        if (!preview && kyutaiCpu && memory?.RamLimitBytes is long cap)
        {
            AudioRuntime runtime = _engine.AudioRuntime;
            AudioJob job = new(runtime.Tts, key) { ReadProfile = read, HostWindow = PlanKyutai(selected, text, voice)?.Window };
            if (runtime.PreviewWeights(job, out AudioLoadProfile? profile) is { } state && profile is not null)
                CheckKyutaiLimit(profile, state.Cached, cap);
            throw new NotSupportedException("The full Kyutai speech CPU peak is unknown. A hard RAM cap cannot be enforced.");
        }
        return selected;
    }

    internal MemoryFit PreviewMemory(ModelSpec spec, MemoryEstimateRequest request, VramTier tier)
    {
        if (spec.LocalPath is not null && spec.Catalog is null)
            throw new ArgumentException("Speech previews require a catalog selector, such as piper:en_US-lessac-medium.");
        MemoryFit Unknown(string reason) => new() { Verdict = MemoryFitVerdict.Unknown, EffectiveTier = tier, Reason = reason };
        SpeechSelection selection;
        try
        {
            selection = Select(spec, request.Voice, request.Memory, request.SpeechText, preview: true);
        }
        catch (NotSupportedException unsupported)
        {
            return Unknown(unsupported.Message);
        }
        if (selection.ReadProfile is null || _engine.PrimaryIsGpu)
            return Unknown("CPU speech memory profiles are available for Piper and Kyutai TTS 1.6B.");
        AudioRuntime runtime = _engine.AudioRuntime;
        KyutaiCall? kyutai = PlanKyutai(selection, request.SpeechText, request.Voice);
        AudioJob job = new(runtime.Tts, selection.Key)
        {
            Memory = selection.Memory, ReadProfile = selection.ReadProfile, HostWindow = kyutai?.Window,
        };
        if (runtime.SpeechUnloadConflict(job) is string conflict) return Unknown(conflict);
        AudioLoadProfile? profile;
        bool cached;
        long reclaimable;
        try
        {
            if (runtime.PreviewWeights(job, out profile, out reclaimable) is not { } state)
                return Unknown("Audio is busy. Preview again after the current request finishes.");
            cached = state.Cached;
        }
        catch (KyutaiInventoryException invalid)
        {
            return Unknown(invalid.Message);
        }
        if (profile is null && kyutai is not null)
            return Unknown("No verified local Kyutai TTS inventory. Check the 1.6B backbone and matching Mimi codec files.");
        if (profile is null)
            return Unknown("No verified local Piper inventory for the selected voice. Check its ONNX or converted weights and matching configuration.");

        HostMemoryReading machine = _engine.HostMemoryProbe();
        long? room = machine.LoadRoom(allowStorage: true);
        long? commit = machine.AvailableCommitBytes;
        long required = profile.RequiredHostBytes(cached);
        (long pending, long pendingCommit) = MemoryReservation.PendingHost();
        AudioMemoryPlan plan = new("cpu", cached, profile.MappedBytes, profile.MaterializedBytes, profile.DecodeCacheBytes,
            required, room.HasValue ? Math.Max(0, room.Value - pending) : null,
            commit.HasValue ? Math.Max(0, commit.Value - pendingCommit) : null, 0, null, 0, null, 0)
        {
            SourceBufferBytes = profile.SourceBufferBytes,
            LoadScratchBytes = cached ? 0 : profile.LoadScratchBytes,
            VoiceBytes = profile.VoiceBytes,
            SpeechFrames = kyutai?.Frames,
            ReclaimableHostBytes = reclaimable,
        };
        string source = cached ? "Cached" : "Cold";
        string reason = $"{source} Piper on CPU needs {MemoryReservation.Size(required)} additional private memory for the voice weights. "
            + "Later conversions, phonemization and synthesis workspace are unprofiled.";
        if (kyutai is not null)
        {
            string workload = kyutai.Frames is > 0 && profile.DecodeCacheBytes > 0
                ? $"Includes conditioning and cache for {kyutai.Frames} scheduled frames."
                : "Supply speech text and install the tokenizer and selected voice locally to include conditioning and KV.";
            reason = $"{source} Kyutai speech on CPU needs at least {MemoryReservation.Size(required)} additional private memory. "
                + $"{workload} Codec output, streaming queues and other workspaces have an unknown peak.";
            if (selection.Memory?.RamLimitBytes is not null) reason += " A hard RAM cap cannot be enforced.";
        }
        if (room is null && required > 0) reason += " Available RAM is unknown.";
        MemoryFit fit = Unknown(reason) with
        {
            Audio = plan,
            Estimate = new MemoryEstimate
            {
                FamilyId = kyutai is null ? "piper" : "kyutaitts",
                Accuracy = MemoryEstimateAccuracy.HeaderOnly,
                Phases = [new MemoryPhase(MemoryComponent.Stage, checked(profile.MappedBytes + profile.MaterializedBytes),
                    required - (cached ? 0 : profile.MaterializedBytes), profile.MaterializedBytes, profile.MappedBytes > 0)],
            },
        };
        List<MemoryClaim> claims = [];
        profile.AddHostClaims(claims, cached, room, commit);
        try
        {
            if (kyutai is not null && selection.Memory?.RamLimitBytes is long cap)
                CheckKyutaiLimit(profile, cached, cap);
            RecipeMemoryAdmission.ValidateClaims(claims, (pending, pendingCommit));
            return fit;
        }
        catch (OutOfHostMemoryException refused)
        {
            long deficit = AudioRuntime.HostDeficit(required, room, commit, (pending, pendingCommit));
            if (selection.Memory?.RamLimitBytes is null && deficit > 0 && reclaimable >= deficit)
                return fit with { Reason = $"Unloading idle audio models could release up to {MemoryReservation.Size(reclaimable)}. "
                    + "The engine will recheck RAM and commit before loading. " + reason };
            return fit with { Verdict = MemoryFitVerdict.Infeasible, Reason = refused.Message };
        }
    }
}
