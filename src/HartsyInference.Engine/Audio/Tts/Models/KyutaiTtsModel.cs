using System.Runtime.CompilerServices;
using System.Threading.Channels;
using HartsyInference.Audio.Cache;
using HartsyInference.Audio.Models.Codecs;
using HartsyInference.Audio.Models.Codecs.Mimi;
using HartsyInference.Audio.Models.Kyutai;
using HartsyInference.Audio.Streaming;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Runtime;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Audio;

/// <summary>Kyutai TTS (kyutai/tts-1.6b-en_fr) — a Moshi delayed-streams model: the Helium backbone steps once per
/// 12.5 Hz frame over summed text + previous-audio embeddings while the depformer emits the 32 Mimi codebooks, which
/// Mimi decodes to 24 kHz. Voice is a pre-embedded speaker from <c>kyutai/tts-voices</c>, not a raw reference clip.
///
/// <para>Synthesis mirrors moshi's <c>script_to_entries</c>: one entry per word, SentencePiece-tokenized, with
/// per-word articulation padding and the Main speaker token on the first word; the CFG-distilled guidance
/// coefficient (2.0) is a conditioning input, not a second forward.</para></summary>
internal static class KyutaiTtsModel
{
    private const string Repo = "kyutai/tts-1.6b-en_fr";
    private const string VoicesRepo = "kyutai/tts-voices";
    // Checkpoint-pinned asset names for this repo revision (the DSM release uses hashed filenames). The
    // '1e68beda@240' tag pins the voice-embedding version to the backbone it was trained against.
    private const string BackboneFile = "dsm_tts_1e68beda@240.safetensors";
    internal const string MimiFile = "tokenizer-e351c8d8-checkpoint125.safetensors";
    internal const string SpmFile = "tokenizer_spm_8k_en_fr_audio.model";
    private const string VoiceSuffix = ".1e68beda@240.safetensors";
    // Kyutai's CC0 voice donations can ship with offline installations.
    private const string DefaultVoice = "voice-donations/0a67_enhanced.wav";

    private const int InitialPadding = 2;
    private const int MaxPadding = 8;

    /// <summary>Allow the slowest scheduler path to reach EndStep and flush the delayed audio.
    /// The first token shares the new-word step. Later tokens and forced padding overlap.</summary>
    internal static int FrameBudget(IEnumerable<KyutaiTextScheduler.Entry> entries)
    {
        const int endStep = 1, textLead = 16, finalPadding = 4, positionLimit = 499;
        int frames = InitialPadding + endStep + textLead + finalPadding;
        foreach (KyutaiTextScheduler.Entry entry in entries)
        {
            frames += 1 + Math.Max(MaxPadding, Math.Max(entry.Tokens.Count - 1, entry.Padding));
            if (frames >= positionLimit)
            {
                return positionLimit;
            }
        }
        return frames;
    }

    internal static TtsModelDescriptor Descriptor { get; } = new TtsModelDescriptor
    {
        ResolveRepo = _ => Repo,
        ResolveFiles = (_, _) => Task.FromResult<IReadOnlyList<AudioModelFile>>(
        [
            new AudioModelFile(SpmFile),
            new AudioModelFile(MimiFile),
            new AudioModelFile(VoiceFile(null), Repo: VoicesRepo),
            new AudioModelFile(BackboneFile),
        ]),
        LoadAsync = async (context, _, cancel) =>
        {
            string dsmPath = await AudioModelCache.GetAsync(Repo, BackboneFile, category: "tts", ct: cancel).ConfigureAwait(false);
            string mimiPath = await AudioModelCache.GetAsync(Repo, MimiFile, category: "tts", ct: cancel).ConfigureAwait(false);
            string spmPath = await AudioModelCache.GetAsync(Repo, SpmFile, category: "tts", ct: cancel).ConfigureAwait(false);
            return LoadLocal(dsmPath, mimiPath, spmPath, context.BeforeKyutaiLoad, cancel);
        },
    };

    /// <summary>Read the same two inventories as a cold load without acquiring any assets.</summary>
    internal static KyutaiTtsHostProfile? ReadInventory()
    {
        string directory = AudioModelCache.RepoDirectoryPath(Repo, "tts");
        string? dsm = AudioModelCache.FindLocalFile(directory, BackboneFile, []);
        string? mimi = AudioModelCache.FindLocalFile(directory, MimiFile, []);
        return dsm is null || mimi is null ? null : KyutaiTtsHostProfile.Read(dsm, mimi);
    }

    /// <summary>Canonical key for the local file, download and transposed voice cache.</summary>
    internal static string VoiceFile(string? voice)
    {
        string name = string.IsNullOrEmpty(voice) || voice.Equals("default", StringComparison.OrdinalIgnoreCase)
            ? DefaultVoice : voice;
        if (Path.IsPathRooted(name) || name.Contains(':') || name.Contains('\\') || name.Contains('\0')
            || name.Split('/').Any(static part => part.TrimEnd() is "" or "." or ".."))
            throw new ArgumentException("A Kyutai voice must be a relative path within the voice repository.", nameof(voice));
        return name.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase) ? name : name + VoiceSuffix;
    }

    /// <summary>The selected local voice, including the versioned suffix used during synthesis.</summary>
    internal static string? LocalVoicePath(string? voice) =>
        AudioModelCache.FindLocalFile(AudioModelCache.RepoDirectoryPath(VoicesRepo, "tts"), VoiceFile(voice), []);

    private static Task<string> EnsureVoiceAsync(string file, CancellationToken cancel) =>
        AudioModelCache.GetAsync(VoicesRepo, file, category: "tts", ct: cancel);

    /// <summary>Compute the cold request's actual frame budget when its tokenizer is available.</summary>
    internal static int? LocalFrameBudget(string text)
    {
        string? path = AudioModelCache.FindLocalFile(AudioModelCache.RepoDirectoryPath(Repo, "tts"), SpmFile, []);
        if (path is null) return null;
        using KyutaiSttTokenizer tokenizer = new(path);
        return Budget(tokenizer, text);
    }

    private static int Budget(KyutaiSttTokenizer tokenizer, string text)
    {
        List<KyutaiTextScheduler.Entry> entries = Entries(tokenizer.Encode, text);
        return entries.Count == 0 ? 0 : FrameBudget(entries);
    }

    // moshi script_to_entries with padding_between=1 and the Main speaker token on the first word.
    internal static List<KyutaiTextScheduler.Entry> Entries(Func<string, IReadOnlyList<int>> encode, string text)
    {
        List<KyutaiTextScheduler.Entry> entries = [];
        if (string.IsNullOrWhiteSpace(text)) return entries;
        foreach (string word in text.Split(' ', StringSplitOptions.RemoveEmptyEntries))
        {
            List<int> ids = [.. encode(word)];
            if (ids.Count == 0) continue;
            // Both the main stream and the scheduler's lookahead index fixed-size embedding tables.
            // The extra row at TextCard is reserved for the generator's initial token.
            if (ids.Exists(static id => id < 0 || id >= MoshiTtsGenerator.TextCard))
                throw new InvalidDataException("Kyutai TTS requires the matching 8k SentencePiece tokenizer.");
            if (entries.Count == 0) ids.Insert(0, KyutaiTextScheduler.Main);
            entries.Add(new KyutaiTextScheduler.Entry(ids, word, ids.Count));
        }
        return entries;
    }

    /// <summary>Admit the actual open files before constructing private weights. Only a complete runner owns the session.</summary>
    internal static StreamingTtsRunner LoadLocal(string dsmPath, string mimiPath, string spmPath,
        Action<KyutaiTtsHostProfile?>? beforeLoad, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        Session session = new();
        try
        {
            session.Load(dsmPath, mimiPath, spmPath, beforeLoad, cancel);
            cancel.ThrowIfCancellationRequested();
            Logs.Info("[Audio][Kyutai-TTS] Loaded kyutai/tts-1.6b-en_fr (Helium backbone + Mimi DSM, 24 kHz).");
            return new StreamingTtsRunner(session.SampleRate, session.Synthesize, session.SynthesizeStream, session)
            {
                KyutaiFrameBudget = session.RequestFrames,
                KyutaiCachedVoiceFrames = session.CachedVoiceFrames,
                KyutaiRetainedVoiceBytes = session.RetainedVoiceBytes,
            };
        }
        catch
        {
            try { session.Dispose(); }
            catch (Exception error) { Logs.Warning($"[Audio][Kyutai-TTS] Cleanup also failed: {error.Message}"); }
            throw;
        }
    }

    /// <summary>Stop a backpressured producer before awaiting it when a listener disconnects.
    /// Keep the session and its decoder state alive until the producer has actually stopped.</summary>
    internal static async IAsyncEnumerable<AudioChunk> StreamChunks(StreamingCodecDecoder<Mimi> decoder,
        Action<CancellationToken> produce, [EnumeratorCancellation] CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        using CancellationTokenSource stop = CancellationTokenSource.CreateLinkedTokenSource(cancel);
        Task producer = Task.Run(() =>
        {
            try
            {
                stop.Token.ThrowIfCancellationRequested();
                produce(stop.Token);
            }
            finally { decoder.Complete(); }
        }, CancellationToken.None);
        bool drained = false;
        try
        {
            await foreach (AudioChunk chunk in decoder.ReadAllAsync(cancel).ConfigureAwait(false))
            {
                cancel.ThrowIfCancellationRequested();
                yield return chunk;
            }
            drained = true;
        }
        finally
        {
            if (!drained)
            {
                stop.Cancel();
                decoder.Complete();
            }
            try { await producer.ConfigureAwait(false); }
            catch (ChannelClosedException) when (!drained) { }
            catch (OperationCanceledException error) when (!drained && error.CancellationToken == stop.Token) { }
        }
    }

    /// <summary>A loaded Kyutai TTS model: generator + Mimi codec + SentencePiece tokenizer, plus a cache of transposed voice embeddings. Owns the weight loaders and disposes everything together.</summary>
    private sealed unsafe class Session : IDisposable
    {
        private readonly MoshiTtsGenerator _generator = new();
        private readonly Mimi _codec = new(MimiConfig.Mimi24kHzDsm);
        private readonly SafeTensorsLoader _dsm = new(), _mimi = new();
        private KyutaiSttTokenizer? _tokenizer;
        private readonly Dictionary<string, Tensor> _voices = new(StringComparer.Ordinal);
        private readonly object _voiceLock = new();
        private int _disposed;

        public int SampleRate => 24_000;

        public void Load(string dsmPath, string mimiPath, string spmPath, Action<KyutaiTtsHostProfile?>? beforeLoad, CancellationToken cancel)
        {
            _dsm.Load(dsmPath);
            _mimi.Load(mimiPath);
            cancel.ThrowIfCancellationRequested();
            KyutaiTtsHostProfile? inventory = KyutaiTtsHostProfile.Read(_dsm.Descriptors, _mimi.Descriptors);
            beforeLoad?.Invoke(inventory);
            cancel.ThrowIfCancellationRequested();
            if (inventory is null)
                KyutaiTtsHostProfile.ValidateUnprofiled(_dsm.Descriptors, _mimi.Descriptors);
            _tokenizer = new KyutaiSttTokenizer(spmPath);
            _generator.LoadWeights(_dsm.GetAllTensors());
            _generator.SetZeroToken(-1);   // moshi ScaledEmbedding zero token → zero contribution
            cancel.ThrowIfCancellationRequested();
            _codec.LoadWeights(_mimi.GetAllTensors(), expectedCodebookSize: MoshiTtsGenerator.AudioCard);
        }

        public int RequestFrames(string text) => Budget(_tokenizer!, text);

        public long RetainedVoiceBytes()
        {
            lock (_voiceLock)
                return _voices.Values.Sum(static tensor => tensor.OwnedHostBytes);
        }

        public int? CachedVoiceFrames(string? voice)
        {
            lock (_voiceLock)
                return _voices.TryGetValue(VoiceFile(voice), out Tensor? value) ? checked((int)value.Shape[1]) : null;
        }

        /// <summary>Everything <see cref="Synthesize"/> and <see cref="SynthesizeStream"/> need before the actual generation loop runs — text tokenization/scheduling and the two conditioning tensors. Factored out so the two entry points can never drift apart on how a job maps to a generation call; the caller owns disposing <see cref="Cross"/>/<see cref="SumCond"/>.</summary>
        private readonly record struct GenerationPrep(Tensor Cross, Tensor SumCond, List<KyutaiTextScheduler.Entry> Entries,
            int MaxFrames, KyutaiTextScheduler Scheduler);

        private GenerationPrep? Prepare(IBackend backend, TtsJob job)
        {
            List<KyutaiTextScheduler.Entry> entries = Entries(_tokenizer!.Encode, job.Text);
            if (entries.Count == 0)
            {
                return null;
            }

            Tensor voice = GetVoice(VoiceFile(job.Voice), job.BeforeKyutaiVoice, job.Cancel);
            int capacity = FrameBudget(entries);
            job.Cancel.ThrowIfCancellationRequested();
            job.BeforeKyutaiGenerate?.Invoke(checked((int)voice.Shape[1]), capacity);
            KyutaiTextScheduler scheduler = new KyutaiTextScheduler(secondStreamAhead: 2, maxPadding: MaxPadding, initialPadding: InitialPadding);
            Tensor cross = _generator.Conditioner.ComputeCross(backend, voice);
            try
            {
                // CFG-distilled guidance is a conditioning input. The upstream TTS default is 2.0.
                Tensor sumCond = _generator.Conditioner.ComputeSum(backend, MoshiConditioner.CfgBin(2.0f));
                return new GenerationPrep(cross, sumCond, entries, capacity, scheduler);
            }
            catch
            {
                cross.Dispose();
                throw;
            }
        }

        public float[] Synthesize(IBackend backend, TtsJob job)
        {
            if (Prepare(backend, job) is not { } prep)
            {
                return [];
            }
            int[,] codes;
            using (prep.Cross)
            using (prep.SumCond)
                codes = _generator.GenerateCore(job.Cancel, backend, prep.Scheduler, prep.Entries, prep.Cross, prep.SumCond,
                    maxFrames: prep.MaxFrames, audioTemp: 0.6f, seed: job.Seed,
                    onCrossReady: job.KyutaiCrossReady, onSelfReady: job.KyutaiSelfReady);
            int frames = codes.GetLength(1);
            if (frames == 0)
            {
                Logs.Warning("[Audio][Kyutai-TTS] Generation produced no audio frames.");
                return [];
            }

            job.Cancel.ThrowIfCancellationRequested();
            job.BeforeKyutaiDecode?.Invoke(frames);
            using Tensor codeTensor = new(new TensorShape(1, MoshiTtsGenerator.NumCodebooks, frames), DType.I32);
            int* codePtr = (int*)codeTensor.DataPointer;
            for (int k = 0; k < MoshiTtsGenerator.NumCodebooks; k++)
            {
                for (int f = 0; f < frames; f++)
                {
                    codePtr[(long)k * frames + f] = codes[k, f];
                }
            }
            using Tensor audioTensor = _codec.Decode(backend, codeTensor, batch: 1, tFrames: frames);
            job.KyutaiDecoded?.Invoke(0);
            int samples = (int)audioTensor.Shape[audioTensor.Shape.Rank - 1];
            float[] audio = new float[samples];
            fixed (float* destination = audio)
            {
                Buffer.MemoryCopy((void*)audioTensor.DataPointer, destination, (long)samples * 4, (long)samples * 4);
            }
            Logs.Info($"[Audio][Kyutai-TTS] {prep.Entries.Count} words → {frames} frames → {samples / (double)SampleRate:0.0}s.");
            return audio;
        }

        /// <summary>Streaming counterpart to <see cref="Synthesize"/>: runs the same generation loop on a background thread and decodes+emits audio every <c>FramesPerChunk</c> frames instead of once at the end. Decodes via <see cref="Mimi.DecodeStreaming"/> with one <see cref="MimiDecoderStreamState"/> shared across every chunk of this call (created fresh per utterance, disposed with the decoder below), which carries the codec's causal-conv/transformer-KV/transpose-conv-overlap state across chunk boundaries — this reconstructs (to float rounding) what a single monolithic <c>Decode</c> over the whole utterance would have produced, verified by <c>MimiStreamParityTests</c> at chunk sizes down to 1 frame. 6 frames @ 12.5 Hz = 480 ms; tune after a real listen test (plan Phase 1 acceptance criteria) rather than by further guessing — state-carrying removed the boundary-quality floor that motivated a larger chunk.</summary>
        public async IAsyncEnumerable<AudioChunk> SynthesizeStream(IBackend backend, TtsJob job, [EnumeratorCancellation] CancellationToken cancel)
        {
            const int FramesPerChunk = 6;
            if (Prepare(backend, job) is not { } prep)
            {
                yield break;
            }
            using Tensor cross = prep.Cross;
            using Tensor sumCond = prep.SumCond;
            using MimiDecoderStreamState decodeState = new();
            int generatingFrames = prep.MaxFrames;
            using StreamingCodecDecoder<Mimi> decoder = new(_codec, backend,
                (codec, be, codes, batch, tFrames) =>
                {
                    job.BeforeKyutaiChunk?.Invoke(decodeState.Transformer.Length, tFrames);
                    Tensor pcm = codec.DecodeStreaming(be, codes, batch, tFrames, decodeState);
                    try
                    {
                        job.KyutaiDecoded?.Invoke(generatingFrames);
                        return pcm;
                    }
                    catch
                    {
                        pcm.Dispose();
                        throw;
                    }
                }, SampleRate);

            void Produce(CancellationToken stop)
            {
                List<int[]> pending = new(FramesPerChunk);
                _generator.GenerateCore(stop, backend, prep.Scheduler, prep.Entries, cross, sumCond,
                    maxFrames: prep.MaxFrames, audioTemp: 0.6f, seed: job.Seed,
                    onValidFrame: frame =>
                    {
                        stop.ThrowIfCancellationRequested();
                        pending.Add(frame);
                        if (pending.Count < FramesPerChunk) return;
                        SubmitPending(decoder, pending, stop);
                        pending.Clear();
                    }, onCrossReady: job.KyutaiCrossReady, onSelfReady: job.KyutaiSelfReady);
                generatingFrames = 0;
                if (pending.Count > 0) SubmitPending(decoder, pending, stop);
                else job.KyutaiDecoded?.Invoke(0);
            }

            await foreach (AudioChunk chunk in StreamChunks(decoder, Produce, cancel).ConfigureAwait(false))
                yield return chunk;
            Logs.Info($"[Audio][Kyutai-TTS] {prep.Entries.Count} words → streamed.");
        }

        /// <summary>Packs one accumulated batch of generator frames into the <c>[1,NumCodebooks,n]</c> layout <see cref="Mimi.Decode"/> expects and submits it — blocking (this always runs on the background producer thread from <see cref="SynthesizeStream"/>, never a request thread) so the bounded channel's backpressure genuinely paces generation against how fast the consumer drains chunks.</summary>
        private static void SubmitPending(StreamingCodecDecoder<Mimi> decoder, List<int[]> frames, CancellationToken cancel)
        {
            int n = frames.Count;
            cancel.ThrowIfCancellationRequested();
            using Tensor codeTensor = new(new TensorShape(1, MoshiTtsGenerator.NumCodebooks, n), DType.I32);
            int* codePtr = (int*)codeTensor.DataPointer;
            for (int k = 0; k < MoshiTtsGenerator.NumCodebooks; k++)
            {
                for (int f = 0; f < n; f++)
                {
                    codePtr[(long)k * n + f] = frames[f][k];
                }
            }
            decoder.SubmitChunkAsync(codeTensor, n, cancel).AsTask().GetAwaiter().GetResult();
        }

        /// <summary>Loads (and caches) a voice embedding transposed to the conditioner's [1,T,512] layout; the tts-voices files ship <c>speaker_wavs</c> channels-first.</summary>
        private Tensor GetVoice(string voiceName, Action<int>? beforeVoice, CancellationToken cancel)
        {
            lock (_voiceLock)
            {
                if (_voices.TryGetValue(voiceName, out Tensor? cached))
                {
                    return cached;
                }
                string path = EnsureVoiceAsync(voiceName, cancel).GetAwaiter().GetResult();
                using SafeTensorsLoader loader = new();
                loader.Load(path);
                int frames = KyutaiTtsHostProfile.VoiceFrames(loader.Descriptors);
                cancel.ThrowIfCancellationRequested();
                beforeVoice?.Invoke(frames);
                using Tensor speakerWavs = loader.GetTensor("speaker_wavs");
                const int speakerDim = MoshiConditioner.SpeakerDim;
                Tensor voice = new(new TensorShape(1, frames, speakerDim), DType.F32);
                try
                {
                    float* destination = (float*)voice.DataPointer;
                    float* source = (float*)speakerWavs.DataPointer;
                    for (int c = 0; c < speakerDim; c++)
                    {
                        for (int t = 0; t < frames; t++)
                            destination[(long)t * speakerDim + c] = source[(long)c * frames + t];
                    }
                    _voices.Add(voiceName, voice);
                    return voice;
                }
                catch
                {
                    voice.Dispose();
                    throw;
                }
            }
        }

        public void Dispose()
        {
            if (Interlocked.Exchange(ref _disposed, 1) != 0)
            {
                return;
            }
            lock (_voiceLock)
            {
                // This session creates the codec's entire tensor dictionary from its own mapping.
                // Other Mimi callers retain ownership of any tensors they supplied.
                CompositeDisposable parts = new([_generator, _tokenizer, .. _voices.Values,
                    .. _codec.EnumerateWeights(includePartialEncoder: true), _mimi, _dsm]);
                _voices.Clear();
                parts.Dispose();
            }
        }
    }
}
