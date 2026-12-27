using HartsyInference.Audio.Models.Kyutai;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Planning.Memory;

namespace HartsyInference.Engine.Services;

public sealed partial class SpeechService
{
    internal Func<KyutaiTtsHostProfile?> KyutaiInventory { get; set; } = KyutaiTtsModel.ReadInventory;
    internal Func<string, int?> KyutaiFrameBudget { get; set; } = KyutaiTtsModel.LocalFrameBudget;
    internal Func<string?, long> KyutaiVoiceBytes { get; set; } = static voice =>
        KyutaiTtsModel.LocalVoicePath(voice) is { } path ? VoiceSize(KyutaiTtsHostProfile.VoiceFrames(path)) : 0;

    private static long VoiceSize(int frames) => checked((long)frames * MoshiConditioner.SpeakerDim * sizeof(float));

    /// <summary>Only local headers and the selected tokenizer are needed before opening the weight mappings.
    /// On a warm hit use the runner's own tokenizer and voice cache, even if its source files changed.</summary>
    private sealed class KyutaiCall
    {
        private readonly SpeechService _service;
        private readonly string? _text, _voice;
        private readonly Func<ITtsRunner?> _runner;
        private readonly bool _weightsOnly;
        internal AudioHostWindow Window { get; }
        internal int? Frames { get; private set; }

        internal KyutaiCall(SpeechService service, string? text, string? voice, Func<ITtsRunner?> runner, bool weightsOnly = false)
        {
            _service = service;
            _text = text;
            _voice = voice;
            _runner = runner;
            _weightsOnly = weightsOnly;
            Window = new(() => service._engine.HostMemoryProbe(), Project);
        }

        private AudioLoadProfile Project(AudioLoadProfile weights) => _weightsOnly
            ? weights with { VoiceBytes = 0, DecodeCacheBytes = 0 }
            : ReadKyutaiInventory(() => ProjectRequest(weights));

        private AudioLoadProfile ProjectRequest(AudioLoadProfile weights)
        {
            StreamingTtsRunner? loaded = _runner() as StreamingTtsRunner;
            int? held = loaded?.KyutaiCachedVoiceFrames?.Invoke(_voice);
            long extra = held.HasValue ? 0 : _service.KyutaiVoiceBytes(_voice);
            int voiceFrames = held ?? checked((int)(extra / VoiceSize(1)));
            Frames = _text is null ? null : loaded?.KyutaiFrameBudget?.Invoke(_text) ?? _service.KyutaiFrameBudget(_text);
            long cache = voiceFrames > 0 && Frames is > 0
                ? KyutaiTtsHostProfile.CacheBytes(voiceFrames, Frames.Value) : weights.DecodeCacheBytes;
            long retained = loaded?.KyutaiRetainedVoiceBytes?.Invoke() ?? (held.HasValue ? VoiceSize(held.Value) : 0);
            return weights with
            {
                MaterializedBytes = checked(weights.MaterializedBytes + retained),
                VoiceBytes = extra, DecodeCacheBytes = cache,
            };
        }

        internal void BeforeLoad(KyutaiTtsHostProfile? actual) => Window.BeforeLoad(actual?.ToAudioLoadProfile());

        /// <summary>Bind to the individual request, never to a cached runner. Check the live voice
        /// before transposition and use the exact emitted frame count after bulk generation frees KV.</summary>
        internal TtsJob Bind(TtsJob job) => job with
        {
            BeforeKyutaiVoice = rows => Window.Claim(checked(VoiceSize(rows)
                + (Frames is > 0 ? KyutaiTtsHostProfile.CacheBytes(rows, Frames.Value) : 0))),
            BeforeKyutaiGenerate = (rows, frames) => Window.Claim(KyutaiTtsHostProfile.CacheBytes(rows, frames)),
            KyutaiCrossReady = frames => Window.Claim(KyutaiTtsHostProfile.AfterCrossBytes(frames)),
            KyutaiSelfReady = frames => Window.Claim(KyutaiTtsHostProfile.DepthBytes(frames)),
            KyutaiDecoded = frames => Window.RetireTo(KyutaiTtsHostProfile.DepthBytes(frames)),
            BeforeKyutaiDecode = frames => Window.Claim(KyutaiTtsHostProfile.CodecBytes(frames)),
            BeforeKyutaiChunk = (prior, frames) => Window.Claim(KyutaiTtsHostProfile.StreamChunkBytes(prior, frames)),
        };

        /// <summary>A lease pins weights between calls, but must compete for memory again for every utterance.</summary>
        internal Func<TtsJob, float[]> Pinned(ITtsRunner runner, IBackend backend)
        {
            AudioLoadProfile? weights = Window.Weights;
            SpeechService service = _service;
            return job =>
            {
                _ = KyutaiTtsModel.VoiceFile(job.Voice);
                KyutaiCall call = new(service, job.Text, job.Voice, () => runner);
                using AudioHostWindow window = call.Window;
                window.Begin(weights, cached: true, publish: null, job.Cancel);
                return runner.Synthesize(backend, call.Bind(job));
            };
        }
    }

    private KyutaiCall? PlanKyutai(SpeechSelection selection, string? text, string? voice, bool weightsOnly = false) =>
        selection.Descriptor == KyutaiTtsModel.Descriptor && !_engine.PrimaryIsGpu
            ? new KyutaiCall(this, text, voice, () => _engine.AudioRuntime.Tts.Resident(selection.Key), weightsOnly) : null;

    private static void CheckKyutaiLimit(AudioLoadProfile profile, bool cached, long limit)
    {
        // A policy limit includes resident weights. Live free room only needs the incremental request.
        long full = checked((cached ? profile.MaterializedBytes : 0) + profile.RequiredHostBytes(cached));
        if (full > limit)
            throw new OutOfHostMemoryException(MemoryReservation.LimitReason("Kyutai speech CPU memory", full, limit, loadOnly: true),
                full, limit, limit);
    }
}
