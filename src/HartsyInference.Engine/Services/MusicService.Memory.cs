using System.Text.Json;
using HartsyInference.Audio.Models.Music;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Services;

public sealed partial class MusicService
{
    /// <summary>Local header probe separated from the loader so model-free tests never inspect the configured cache.</summary>
    internal Func<MusicGenHostProfile?> MusicGenInventoryReader { get; set; } = MusicGenHostProfile.ReadLocal;

    /// <summary>AudioGen uses separate decoder, codec and T5 checkpoints.</summary>
    internal Func<MusicGenHostProfile?> AudioGenInventoryReader { get; set; } = AudioGenInventory.ReadLocal;

    /// <summary>Open Small loads the DiT, conditioner, Oobleck and T5 from four local mappings.</summary>
    internal Func<StableAudioHostProfile?> StableAudioInventoryReader { get; set; } = StableAudioMusicModel.ReadSmallInventory;

    private static bool HasMusicProfile(AudioModelSelector selector)
    {
        MusicModelDescriptor? model = MusicCatalog.TryResolve(selector.Id);
        return model == StableAudioMusicModel.Descriptor || model == MusicCatalog.AudioGen
            || model == MusicCatalog.MusicGen && model.CacheKey(selector) == MusicGenHostProfile.Small;
    }

    /// <summary>Local-only preview. A warm estimate belongs to the runner, even if its source file was replaced.</summary>
    internal MemoryFit PreviewMemory(ModelSpec spec, MusicRequest request, VramTier tier, bool assumed = false)
    {
        MemoryFit Unknown(string reason) => new() { Verdict = MemoryFitVerdict.Unknown, EffectiveTier = tier, Reason = reason };
        AudioModelSelector selector = AudioModelSelector.Parse(spec);
        MemoryPolicy memory = _engine.ResolvePrimaryMemory(request.Memory);
        if (spec.Modality != Modality.Music || !HasMusicProfile(selector) || _engine.PrimaryIsGpu)
            return Unknown("CPU music memory profiles cover combined F32 MusicGen Small, AudioGen Medium and Stable Audio Open Small.");

        // Open Small's distilled sampler has no guidance branch.
        if (MusicCatalog.Resolve(selector.Id) == StableAudioMusicModel.Descriptor) assumed = request.Duration is null;
        request = MusicDefaultsForProfile(selector, request);
        if (!TryInventory(selector, request, out MusicHostProfile? profile, out bool cached, out string reason))
            return Unknown(reason);
        MemoryFit fit = profile!.Preview(request, _engine.HostMemoryProbe(), NormalizeReserve(memory), tier, cached, assumed);
        if (fit.Verdict == MemoryFitVerdict.Infeasible) return fit;
        try
        {
            AudioRuntime.ValidatePolicy(_engine.Backend, memory, stages: null);
            if (memory.Prefetch == "on")
                throw new NotSupportedException("Music runners do not implement explicit weight prefetch.");
            return fit;
        }
        catch (NotSupportedException unsupported)
        {
            return fit with { Reason = unsupported.Message, Host = fit.Host! with { Reason = unsupported.Message } };
        }
    }

    private static MusicRequest MusicDefaultsForProfile(AudioModelSelector selector, MusicRequest request)
    {
        IMusicRecipe recipe = ResolveRecipe(selector);
        return WithRecipeDefaults(selector, recipe, selector.Variant, recipe.ConstraintsFor(selector.Variant), request);
    }

    private static MemoryPolicy NormalizeReserve(MemoryPolicy memory) =>
        memory.RamReserveBytes == 0 ? memory with { RamReserve = null } : memory;

    private bool TryInventory(AudioModelSelector selector, MusicRequest request, out MusicHostProfile? profile,
        out bool cached, out string reason)
    {
        MusicModelDescriptor descriptor = MusicCatalog.Resolve(selector.Id);
        bool audioGen = descriptor == MusicCatalog.AudioGen;
        bool stable = descriptor == StableAudioMusicModel.Descriptor;
        string key = descriptor.CacheKey(selector) + MusicLoadContext.SingleDeviceSuffix(request);
        profile = null;
        cached = false;
        if (_engine.AudioRuntime.PreviewMusic(key) is not { } snapshot)
        {
            reason = "Audio is busy. Preview again after the current request finishes.";
            return false;
        }
        cached = snapshot.Cached;
        try
        {
            profile = cached ? snapshot.Profile : stable ? StableAudioInventoryReader()
                : audioGen ? AudioGenInventoryReader() : MusicGenInventoryReader();
            reason = stable ? "No verified local F32 Stable Audio Open Small transformer, conditioner, VAE and T5 inventory."
                : audioGen ? "No verified local AudioGen Medium decoder, EnCodec and T5 inventory."
                : "No verified local combined F32 MusicGen Small checkpoint inventory.";
            return profile is not null;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or InvalidDataException or JsonException
            or HartsyInferenceException or NotSupportedException or ArgumentException or OverflowException)
        {
            reason = stable ? "Cannot read Stable Audio Open Small headers. Check the local transformer, conditioner, VAE and T5 files."
                : audioGen ? "Cannot read the AudioGen Medium checkpoint headers. Check the local decoder, EnCodec and T5 files."
                : "Cannot read the MusicGen Small checkpoint header. Check the local safetensors file.";
            return false;
        }
    }

    // A complete hard limit remains unsupported. A limit below this verified minimum cannot work.
    private void CheckMusicLimit(AudioModelSelector selector, MusicRequest request, MemoryPolicy memory, long limit)
    {
        request = MusicDefaultsForProfile(selector, request);
        if (!TryInventory(selector, request, out MusicHostProfile? profile, out bool cached, out _)) return;
        MemoryFit fit = profile!.Preview(request, default, NormalizeReserve(memory), VramTier.Auto, cached, assumed: false);
        long peak = checked(profile.OwnedBytes + fit.Host!.Music!.WorkspaceBytes + (memory.AllowsStorage ? 0 : profile.MappedBytes));
        if (peak > limit) throw new OutOfHostMemoryException(fit.Reason, peak, limit, limit);
    }

    /// <summary>Use the cached pipeline's own inventory under the audio generation lock.</summary>
    private MemoryReservation? ReserveResidentMusic(string key, MusicRequest request, CancellationToken cancel)
    {
        if (_engine.AudioRuntime.Music.Resident(key) is not MusicRunner { HostProfile: { } profile }) return null;
        MemoryPolicy memory = NormalizeReserve(request.Memory ?? new MemoryPolicy());
        return profile.Plan(request).Admission.Reserve(_engine.HostMemoryProbe(), memory, cancel, cached: true);
    }

    /// <summary>One cold attempt inside the audio generation lock. Hold the request's workspace through synthesis.</summary>
    private sealed class MusicRun(InferenceEngine engine, MusicRequest request, CancellationToken cancel) : IDisposable
    {
        private readonly MemoryPolicy _memory = NormalizeReserve(request.Memory ?? new MemoryPolicy());
        private MemoryReservation? _lease;

        internal void BeforeLoad(MusicHostProfile profile) =>
            _lease = profile.Plan(request).Admission.Reserve(engine.HostMemoryProbe(), _memory, cancel, cached: false);

        internal async Task<IMusicRunner> BeforePublishAsync(Task<IMusicRunner> loading)
        {
            IMusicRunner runner = await loading.ConfigureAwait(false);
            try
            {
                cancel.ThrowIfCancellationRequested();
                if (_lease is not null && runner is MusicRunner { HostProfile: { } profile })
                {
                    HostMemoryReading machine = engine.HostMemoryProbe();
                    _lease.Materialized("host", profile.OwnedBytes);
                    _lease.Materialized("commit", profile.OwnedBytes);
                    _lease.Recheck("host", machine.LoadRoom(_memory.AllowsStorage));
                    _lease.Recheck("commit", machine.AvailableCommitBytes);
                    cancel.ThrowIfCancellationRequested();
                }
                return runner;
            }
            catch
            {
                MusicGenCleanup cleanup = new();
                cleanup.Dispose(runner);
                cleanup.Finish(false);
                throw;
            }
        }

        public void Dispose() => _lease?.Dispose();
    }
}
