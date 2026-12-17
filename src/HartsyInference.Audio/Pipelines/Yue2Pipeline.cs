using HartsyInference.Audio.Models.Codecs.Oobleck;
using HartsyInference.Audio.Models.Music;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.Audio.Dsp;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Audio.Pipelines;

/// <summary>One YuE2 song request: what to write and how hard to think about it.</summary>
public sealed record Yue2Request
{
    /// <summary>Style tags — genre, instrumentation, mood, tempo.</summary>
    public string Style { get; init; } = "";

    /// <summary>Lyrics, with the usual <c>[verse]</c> / <c>[chorus]</c> section markers.</summary>
    public string Lyrics { get; init; } = "";

    /// <summary>How much symbolic planning to do before writing audio.</summary>
    public Yue2Cot Cot { get; init; } = Yue2Cot.Full;

    /// <summary>An externally supplied or edited ABC score. When set, the planning pass is skipped and this score
    /// is used verbatim. Ignored by <see cref="Yue2Cot.Off"/>.</summary>
    public string Abc { get; init; } = "";

    public long Seed { get; init; } = 831_001;

    /// <summary>Upper bound on song length. The model may stop earlier; it is a budget, not a target, and a prompt
    /// that leaves less context than this asks for shortens it further — see <see cref="Yue2Result.BudgetSeconds"/>.
    /// Accepted up to <see cref="Yue2Protocol.MaxDurationSeconds"/>.</summary>
    public double MaxDurationSeconds { get; init; } = Yue2Protocol.DefaultDurationSeconds;

    public Yue2Sampling AbcSampling { get; init; } = Yue2Sampling.Abc;

    public Yue2Sampling SemanticSampling { get; init; } = Yue2Sampling.Semantic;

    /// <summary>Guidance for the semantic pass. Null takes the release default for the chosen mode — 1.01 for
    /// <see cref="Yue2Cot.Off"/> (the only guided mode) and 1.0 otherwise.</summary>
    public float? CfgScale { get; init; }

    public int OdeSteps { get; init; } = 32;

    /// <summary>True when <c>Generate</c> plans the score itself: planning is on and no score was supplied.</summary>
    public bool PlansScore => Cot != Yue2Cot.Off && Abc.Trim().Length == 0;
}

/// <summary>What a YuE2 generation produced, beyond the audio itself.</summary>
/// <param name="BudgetSeconds">Song length the semantic pass was actually allowed, which is below the requested
/// duration when the prompt and score left less context than it asked for. The audio can still be shorter than this
/// — the model ends where it wants to — but it can never be longer.</param>
public sealed record Yue2Result(float[] Left, float[] Right, int SampleRate, string? Abc, bool AbcTruncated,
    bool SemanticTruncated, double BudgetSeconds)
{
    public double DurationSeconds => Left.Length / (double)SampleRate;
}

/// <summary>What a prompt and score leave for audio: the score's own token count, the conditioning prefix it sits
/// in, and the resulting audio budget in tokens and seconds.</summary>
public readonly record struct Yue2Budget(int ScoreTokens, int PrefixTokens, int BudgetTokens, double BudgetSeconds);

/// <summary>Drives a full YuE2 song: plan a score, write semantic codec tokens under guidance, flow-match those
/// into acoustic latents, and decode 48 kHz stereo.</summary>
/// <remarks><para>The acoustic stage re-prefills the AR stack once per chunk over
/// <c>prefix ‖ codec ‖ MUSIC_END</c>. That end token is appended <b>unconditionally</b> — the sampler stops
/// <i>before</i> emitting it, and a run that hits its token budget never saw it at all, but the acoustic model was
/// trained with it present either way.</para>
/// <para>Where the weights live follows <see cref="LowVramPolicy"/>. Off leaves the backend alone entirely: weights are uploaded by their first use and stay,
/// as they always did. On runs one stage's weights at a time (the language model for the score, the semantic tokens and each chunk's prefill, the acoustic stack
/// for the flow, the VAE decoder for the waveform) and frees them as the stage ends. Auto measures the free memory once per run, against the weights plus the KV
/// caches, the acoustic prefix buffers and a decode tile, and takes the resident path when they fit. A backend that reports no memory figure (the CPU backend) therefore
/// runs one stage at a time under auto, and decodes in the small tile: the samples there agree with the large tile within float rounding, not bit for bit.</para>
/// <para>Sampling draws from the engine's own RNG, so a seed reproduces our output but not the reference
/// implementation's. Parity tests inject the reference's noise and run at temperature zero rather than trying to
/// match torch's generator.</para></remarks>
public sealed class Yue2Pipeline : IDisposable
{
    private readonly Yue2Config _config;
    private readonly Yue2Tokenizer _tokenizer;
    private readonly Yue2ArLm _ar;
    private readonly Yue2AcousticTransformer _acoustic;
    private readonly OobleckVae _vae;
    private readonly StageResidency _residency;
    private int _disposed;

    public Yue2Pipeline(Yue2Config config, Yue2Tokenizer tokenizer, Yue2ArLm ar, Yue2AcousticTransformer acoustic, OobleckVae vae)
    {
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(tokenizer);
        ArgumentNullException.ThrowIfNull(ar);
        ArgumentNullException.ThrowIfNull(acoustic);
        ArgumentNullException.ThrowIfNull(vae);
        _config = config; _tokenizer = tokenizer; _ar = ar; _acoustic = acoustic; _vae = vae;
        _residency = new StageResidency(AllStageWeights, preloadResident: false);
    }

    public int SampleRate => _config.SampleRate;

    /// <summary>Plans the score only, returning the ABC text. Useful on its own: the score can be edited and fed
    /// back through <see cref="Yue2Request.Abc"/>.</summary>
    public (string Abc, int[] Ids, bool Truncated) PlanScore(IBackend backend, Yue2Request request,
        Action<int, int>? onProgress = null, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        ThrowIfDisposed();
        if (request.Cot == Yue2Cot.Off) return ("", [], false);
        int[] promptIds = _tokenizer.Encode(Yue2Protocol.PromptText(request.Cot, request.Style, request.Lyrics));
        int[] prefix = Yue2Protocol.TokenPrefix(request.Cot, promptIds, null);
        request.AbcSampling.Validate();
        StagePlacement placement = Place(backend, () => (StageResidency.WeightBytes(ArWeights(planned: true)),
            Yue2MemoryPlan.Estimate(_config, new Yue2MemoryInputs(prefix.Length, request.AbcSampling.MaxTokens, prefix.Length, 0, 0,
                Yue2AcousticTransformer.PrefixDType(backend), 0)).ScoreCache));
        try
        {
            return _residency.Run(backend, placement, ArWeights(planned: true),
                () => PlanScoreStage(backend, request, prefix, onProgress, cancel));
        }
        catch (Exception ex)
        {
            _residency.Fail(backend, placement, ex);
            throw;
        }
    }

    /// <summary>The score pass itself, for a caller that already holds the language model's weights.</summary>
    private (string Abc, int[] Ids, bool Truncated) PlanScoreStage(IBackend backend, Yue2Request request, int[] prefix,
        Action<int, int>? onProgress, CancellationToken cancel)
    {
        (List<int> ids, bool truncated) = Sample(backend, prefix, null, 1f, request.AbcSampling,
            Yue2Phase.Abc, legacyOff: false, request.Seed, onProgress, cancel);
        return (_tokenizer.Decode(ids), [.. ids], truncated);
    }

    /// <summary>What the context leaves for audio once the instruction, style, lyrics and score are in place.
    ///
    /// <para>Asked separately so a caller editing a score can be told how much song it still leaves room for,
    /// rather than discovering it from a take that stops mid-phrase. The arithmetic is the same as
    /// <see cref="Generate"/>'s, and with the same <paramref name="request"/> it reports the same numbers; the
    /// score is taken from <see cref="Yue2Request.Abc"/>, so an unplanned one counts as empty.</para></summary>
    public Yue2Budget BudgetFor(Yue2Request request)
    {
        ArgumentNullException.ThrowIfNull(request);
        ThrowIfDisposed();
        Yue2Cot cot = request.Cot;
        int[] promptIds = _tokenizer.Encode(Yue2Protocol.PromptText(cot, request.Style, request.Lyrics));
        int[] abcIds = cot != Yue2Cot.Off && request.Abc.Trim().Length > 0 ? _tokenizer.Encode(request.Abc) : [];
        int[] prefix = Yue2Protocol.TokenPrefix(cot, promptIds, cot == Yue2Cot.Off ? null : abcIds);
        float cfgScale = request.CfgScale ?? Yue2Protocol.DefaultCfgScale(cot);
        int[]? negative = cfgScale == 1f ? null
            : Yue2Protocol.NegativePrefix(cot, _tokenizer.Encode(Yue2Protocol.Instruction(cot)),
                cot == Yue2Cot.Off ? null : abcIds);
        int requested = Math.Min(request.SemanticSampling.MaxTokens, Yue2Protocol.TokensForSeconds(request.MaxDurationSeconds));
        int budget = Yue2Protocol.BudgetForPrefix(requested, prefix.Length, negative?.Length ?? 0);
        return new Yue2Budget(abcIds.Length, Math.Max(prefix.Length, negative?.Length ?? 0), budget,
            budget / (double)Yue2Protocol.FramesPerSecond);
    }

    /// <summary>Generates a complete song.</summary>
    public Yue2Result Generate(IBackend backend, Yue2Request request,
        Action<string, int, int>? onProgress = null, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(request);
        ThrowIfDisposed();
        request.AbcSampling.Validate();
        request.SemanticSampling.Validate();

        Yue2Cot cot = request.Cot;
        int[] promptIds = _tokenizer.Encode(Yue2Protocol.PromptText(cot, request.Style, request.Lyrics));
        int[] instructionIds = _tokenizer.Encode(Yue2Protocol.Instruction(cot));
        int[] suppliedAbc = cot != Yue2Cot.Off && !request.PlansScore ? _tokenizer.Encode(request.Abc) : [];
        float cfgScale = request.CfgScale ?? Yue2Protocol.DefaultCfgScale(cot);

        StagePlacement placement = Place(backend, () => MeasureRun(backend, request, promptIds, instructionIds, suppliedAbc, cfgScale));
        try
        {
            return GenerateIn(backend, request, promptIds, instructionIds, suppliedAbc, cfgScale, placement, onProgress, cancel);
        }
        catch (Exception ex)
        {
            _residency.Fail(backend, placement, ex);
            throw;
        }
    }

    private Yue2Result GenerateIn(IBackend backend, Yue2Request request, int[] promptIds, int[] instructionIds, int[] suppliedAbc,
        float cfgScale, StagePlacement placement, Action<string, int, int>? onProgress, CancellationToken cancel)
    {
        Yue2Cot cot = request.Cot;

        // ── 1. The score and 2. the semantic codec tokens: one stretch on the language model ──
        string? abcText = null;
        int[] abcIds = [];
        bool abcTruncated = false;
        int[] prefix = [];
        int budget = 0;
        List<int> semantic = [];
        bool semanticTruncated = false;
        _residency.Run(backend, placement, ArWeights(planned: request.PlansScore), () =>
        {
            if (cot != Yue2Cot.Off)
            {
                if (!request.PlansScore)
                {
                    abcText = request.Abc;
                    abcIds = suppliedAbc;
                }
                else
                {
                    // Through the same score pass as PlanScore rather than a second copy of it, so a score asked for on its own and a score
                    // planned on the way to audio can never drift apart.
                    (abcText, abcIds, bool truncated) = PlanScoreStage(backend, request,
                        Yue2Protocol.TokenPrefix(cot, promptIds, null),
                        onProgress is null ? null : (done, total) => onProgress("plan", done, total), cancel);
                    abcTruncated = truncated;
                }
            }

            prefix = Yue2Protocol.TokenPrefix(cot, promptIds, cot == Yue2Cot.Off ? null : abcIds);
            int[]? negative = cfgScale == 1f ? null
                : Yue2Protocol.NegativePrefix(cot, instructionIds, cot == Yue2Cot.Off ? null : abcIds);

            // What was asked for, then what the context can actually hold behind this prefix. Both branches of a guided
            // run are prefilled into their own cache, so the longer of the two is what binds.
            int requested = Math.Min(request.SemanticSampling.MaxTokens, Yue2Protocol.TokensForSeconds(request.MaxDurationSeconds));
            budget = Yue2Protocol.BudgetForPrefix(requested, prefix.Length, negative?.Length ?? 0);
            if (budget < 1)
            {
                throw new InvalidOperationException(
                    $"YuE2's prompt and score fill the {Yue2Protocol.Context}-token context "
                    + $"({Math.Max(prefix.Length, negative?.Length ?? 0)} tokens) and leave no room for music. "
                    + "Shorten the lyrics or the score.");
            }
            Yue2Sampling semanticSampling = request.SemanticSampling with { MaxTokens = budget };
            semanticSampling = semanticSampling with { MinTokens = Math.Min(semanticSampling.MinTokens, budget) };
            (semantic, semanticTruncated) = Sample(backend, prefix, negative, cfgScale, semanticSampling,
                Yue2Phase.Semantic, cot == Yue2Cot.Off, request.Seed,
                onProgress is null ? null : (done, total) => onProgress("semantic", done, total), cancel);
        });
        if (semantic.Count == 0)
            throw new InvalidOperationException("YuE2 produced no codec tokens; try a longer duration or a different seed.");

        int[] codec = new int[semantic.Count];
        for (int i = 0; i < codec.Length; i++) codec[i] = semantic[i] - Yue2Protocol.CodecOffset;

        // ── 3. Acoustic flow ──
        float[] latents = Synthesize(backend, prefix, codec, request, placement, onProgress, cancel);

        // ── 4. Waveform ──
        (float[] left, float[] right) = Decode(backend, latents, codec.Length, placement, onProgress, cancel);
        return new Yue2Result(left, right, SampleRate, abcText, abcTruncated, semanticTruncated,
            budget / (double)Yue2Protocol.FramesPerSecond);
    }

    /// <summary>Decides where this run's stage weights live: the request the low-VRAM policy makes, and under auto the weights and working set <paramref name="measure"/>
    /// reports. Nothing is measured, and the backend is not touched, for the other requests.</summary>
    private StagePlacement Place(IBackend backend, Func<(long Weights, long Working)> measure)
    {
        StageResidencyRequest request = StageResidency.RequestFor(LowVramPolicy.Resolve(backend));
        (long weights, long working) = request == StageResidencyRequest.Auto ? measure() : (0, 0);
        return _residency.Plan(backend, request, weights, working);
    }

    /// <summary>The language model's weights for a pass, each held once. The full head is needed only to plan a score: the semantic pass reads its own slice of it.</summary>
    private IEnumerable<Tensor> ArWeights(bool planned) => _ar.EnumerateWeights(includeFullHead: planned, includeRedundantSplits: false);

    /// <summary>Every stage's weights, in the form a residency free takes.</summary>
    private IEnumerable<IEnumerable<Tensor>> AllStageWeights()
    {
        yield return _ar.EnumerateWeights();
        yield return _acoustic.EnumerateWeights();
        yield return _vae.EnumerateDecoderWeights();
    }

    /// <summary>The weights a run touches and the most it adds beside them at once, for the fit test.</summary>
    private (long Weights, long Working) MeasureRun(IBackend backend, Yue2Request request, int[] promptIds, int[] instructionIds,
        int[] suppliedAbc, float cfgScale)
    {
        long weights = StageResidency.WeightBytes(ArWeights(request.PlansScore)) + StageResidency.WeightBytes(_acoustic.EnumerateWeights())
            + StageResidency.WeightBytes(_vae.EnumerateDecoderWeights());
        return (weights, EstimateRun(backend, request, promptIds, instructionIds, suppliedAbc, cfgScale).ResidentWorking);
    }

    /// <summary>The caches and buffers a run can hold beside its weights, at their largest: a planned score is taken at its token budget.</summary>
    private Yue2MemoryEstimate EstimateRun(IBackend backend, Yue2Request request, int[] promptIds, int[] instructionIds,
        int[] suppliedAbc, float cfgScale)
    {
        Yue2Cot cot = request.Cot;
        int[] score = cot == Yue2Cot.Off ? [] : new int[request.PlansScore ? request.AbcSampling.MaxTokens : suppliedAbc.Length];
        int promptPrefix = Yue2Protocol.TokenPrefix(cot, promptIds, null).Length;
        int prefix = Yue2Protocol.TokenPrefix(cot, promptIds, cot == Yue2Cot.Off ? null : score).Length;
        int negative = cfgScale == 1f ? 0
            : Yue2Protocol.NegativePrefix(cot, instructionIds, cot == Yue2Cot.Off ? null : score).Length;
        int requested = Math.Min(request.SemanticSampling.MaxTokens, Yue2Protocol.TokensForSeconds(request.MaxDurationSeconds));
        int budget = Yue2Protocol.BudgetForPrefix(requested, prefix, negative);
        long tile = _vae.TileActivationBytes(budget, OobleckVae.CoreFramesFor(false), OobleckVae.DefaultHaloFrames);
        return Yue2MemoryPlan.Estimate(_config, new Yue2MemoryInputs(promptPrefix, request.PlansScore ? score.Length : 0, prefix, negative,
            requested, Yue2AcousticTransformer.PrefixDType(backend), tile));
    }

    /// <summary>What <see cref="Generate"/> would weigh <paramref name="request"/> against free memory: the weights it touches and the caches and buffers beside them.</summary>
    internal (long Weights, Yue2MemoryEstimate Estimate) EstimateMemory(IBackend backend, Yue2Request request)
    {
        ThrowIfDisposed();
        int[] promptIds = _tokenizer.Encode(Yue2Protocol.PromptText(request.Cot, request.Style, request.Lyrics));
        int[] instructionIds = _tokenizer.Encode(Yue2Protocol.Instruction(request.Cot));
        int[] suppliedAbc = request.Cot != Yue2Cot.Off && !request.PlansScore ? _tokenizer.Encode(request.Abc) : [];
        float cfgScale = request.CfgScale ?? Yue2Protocol.DefaultCfgScale(request.Cot);
        (long weights, _) = MeasureRun(backend, request, promptIds, instructionIds, suppliedAbc, cfgScale);
        return (weights, EstimateRun(backend, request, promptIds, instructionIds, suppliedAbc, cfgScale));
    }

    /// <summary>Runs one autoregressive pass, optionally under classifier-free guidance.</summary>
    /// <remarks>Guidance keeps two independent caches rather than a padded batch: the positive and negative
    /// prefixes have different lengths, and the released implementation prefills and decodes each separately.</remarks>
    private (List<int> Ids, bool Truncated) Sample(IBackend backend, int[] prefix, int[]? negative, float cfgScale,
        Yue2Sampling sampling, Yue2Phase phase, bool legacyOff, long seed,
        Action<int, int>? onProgress, CancellationToken cancel)
    {
        int longest = Math.Max(prefix.Length, negative?.Length ?? 0);
        if (longest + sampling.MaxTokens > Yue2Protocol.Context)
        {
            throw new InvalidOperationException(
                $"YuE2's prompt ({longest} tokens) plus its {sampling.MaxTokens}-token budget exceeds the "
                + $"{Yue2Protocol.Context}-token context. Shorten the lyrics or the duration.");
        }

        using IKvCache positiveCache = _ar.CreateCache(prefix.Length + sampling.MaxTokens);
        using IKvCache? negativeCache = negative is null ? null : _ar.CreateCache(negative.Length + sampling.MaxTokens);
        int baseId = Yue2Protocol.Window(phase).Base;
        float[] conditional = Yue2ArLm.AllocateLogits(phase);
        float[]? unconditional = negative is null ? null : Yue2ArLm.AllocateLogits(phase);
        float[] scores = Yue2ArLm.AllocateLogits(phase);

        _ar.Forward(backend, prefix, posStart: 0, positiveCache, conditional, phase, cancel);
        if (negative is not null) _ar.Forward(backend, negative, posStart: 0, negativeCache!, unconditional!, phase, cancel);

        uint rng = DeterministicRng.Seed(unchecked((int)seed));
        List<int> history = [];
        int end = phase == Yue2Phase.Abc ? Yue2Protocol.AbcEnd : Yue2Protocol.MusicEnd;
        bool truncated = true;
        for (int step = 0; step < sampling.MaxTokens; step++)
        {
            cancel.ThrowIfCancellationRequested();
            if (unconditional is null)
            {
                conditional.AsSpan().CopyTo(scores);
            }
            else
            {
                for (int i = 0; i < scores.Length; i++)
                    scores[i] = unconditional[i] + cfgScale * (conditional[i] - unconditional[i]);
            }

            Yue2LogitProcessor.Apply(scores, sampling, System.Runtime.InteropServices.CollectionsMarshal.AsSpan(history),
                step, phase, legacyOff, baseId);
            int token = baseId + (sampling.Temperature == 0 ? ArgMax(scores) : Draw(scores, ref rng));
            onProgress?.Invoke(step + 1, sampling.MaxTokens);
            if (token == end) { truncated = false; break; }
            history.Add(token);

            if (step + 1 >= sampling.MaxTokens) break;
            _ar.Forward(backend, [token], prefix.Length + step, positiveCache, conditional, phase);
            if (negative is not null) _ar.Forward(backend, [token], negative!.Length + step, negativeCache!, unconditional!, phase);
        }
        return (history, truncated);
    }

    /// <summary>Flow-matches every acoustic chunk, returning frame-major <c>[frames, 64]</c> latents.</summary>
    private float[] Synthesize(IBackend backend, int[] prefix, int[] codec, Yue2Request request, StagePlacement placement,
        Action<string, int, int>? onProgress, CancellationToken cancel)
    {
        int latentDim = _config.LatentDim;
        // One draw for the whole song, sliced per chunk — drawing per chunk would change every result.
        float[] noise = new float[codec.Length * latentDim];
        // A separate stream from the sampler's, so changing the token budget does not reshuffle the noise.
        uint noiseRng = DeterministicRng.Seed(unchecked((int)request.Seed) ^ 0x5F37_2B19);
        for (int i = 0; i < noise.Length; i++) noise[i] = DeterministicRng.NextGaussian(ref noiseRng);

        (int Start, int End)[] ranges = Yue2Protocol.ChunkRanges(codec.Length, prefix.Length);
        float[] latents = new float[noise.Length];
        int stepsDone = 0, stepsTotal = ranges.Length * request.OdeSteps;

        // The prefill's logits are never read here — only the KV cache it fills is — but Forward needs somewhere to
        // put them, and at 184704 floats that is 739 KB a chunk if it is re-allocated per iteration.
        float[] logits = Yue2ArLm.AllocateLogits(Yue2Phase.Semantic);
        foreach ((int start, int end) in ranges)
        {
            cancel.ThrowIfCancellationRequested();

            // prefix + this chunk's codec + MUSIC_END, which the acoustic model always expects to be present.
            int[] arTokens = new int[prefix.Length + (end - start) + 1];
            prefix.CopyTo(arTokens, 0);
            for (int i = start; i < end; i++) arTokens[prefix.Length + (i - start)] = codec[i] + Yue2Protocol.CodecOffset;
            arTokens[^1] = Yue2Protocol.MusicEnd;

            // Sized to EXACTLY the prefix length: the cache hands back its whole capacity buffer, and the acoustic
            // stack concatenates it onto its own keys, so any unpopulated tail would be attended over.
            using IKvCache cache = _ar.CreateCache(arTokens.Length);
            _residency.Run(backend, placement, ArWeights(planned: false),
                () => _ar.Forward(backend, arTokens, posStart: 0, cache, logits, Yue2Phase.Semantic, cancel));
            (Tensor Key, Tensor Value)[] arPrefix = _ar.ExportPrefix(cache);

            int offset = start * latentDim, length = (end - start) * latentDim;
            int baseStep = stepsDone;
            // The solve copies each layer of the cache, widened, into its own buffers before the first step and reads only those afterwards, so the cache
            // gives a layer back as soon as it is copied rather than at the end of the chunk.
            float[] chunk = _residency.Run(backend, placement, _acoustic.EnumerateWeights(), () => Yue2FlowSolver.Solve(backend, _acoustic,
                noise.AsSpan(offset, length), arPrefix, arTokens.Length, request.OdeSteps,
                onProgress is null ? null : (done, _) => onProgress("acoustic", baseStep + done, stepsTotal), cancel, cache.ReleaseLayer));
            chunk.CopyTo(latents, offset);
            stepsDone += request.OdeSteps;
        }
        return latents;
    }

    /// <summary>Decodes frame-major latents to stereo channels.</summary>
    private (float[] Left, float[] Right) Decode(IBackend backend, float[] latents, int frames, StagePlacement placement,
        Action<string, int, int>? onProgress, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        int latentDim = _config.LatentDim;
        using Tensor input = new(new TensorShape(1, latentDim, frames), DType.F32);
        Span<float> destination = input.AsSpan<float>();
        for (int f = 0; f < frames; f++)
        {
            for (int c = 0; c < latentDim; c++) destination[c * frames + f] = latents[f * latentDim + c];
        }

        // Tiled, as the release decodes by default: every core keeps its halo of context, so the samples match a whole-song decode within float rounding,
        // and the decoder's activations are bounded by a tile instead of growing with the song.
        // A run that keeps one stage at a time takes the smaller tile, whose samples agree with the larger one within rounding too.
        int core = OobleckVae.CoreFramesFor(placement == StagePlacement.Sequential);
        using Tensor audio = _residency.Run(backend, placement, _vae.EnumerateDecoderWeights(),
            () => _vae.DecodeTiled(backend, input, core, OobleckVae.DefaultHaloFrames, cancel,
                onProgress is null ? null : (done, total) => onProgress("decode", done, total)));
        int samples = (int)audio.Shape[audio.Shape.Rank - 1];
        ReadOnlySpan<float> decoded = audio.AsReadOnlySpan<float>();
        float[] left = new float[samples], right = new float[samples];
        for (int i = 0; i < samples; i++)
        {
            left[i] = Math.Clamp(decoded[i], -1f, 1f);
            right[i] = Math.Clamp(decoded[samples + i], -1f, 1f);
        }
        return (left, right);
    }

    private static int ArgMax(ReadOnlySpan<float> scores)
    {
        int best = 0;
        float bestValue = float.NegativeInfinity;
        for (int i = 0; i < scores.Length; i++)
        {
            if (scores[i] > bestValue) { bestValue = scores[i]; best = i; }
        }
        return best;
    }

    /// <summary>Multinomial draw over the already-filtered distribution.</summary>
    private static int Draw(ReadOnlySpan<float> scores, ref uint rng)
    {
        float max = float.NegativeInfinity;
        for (int i = 0; i < scores.Length; i++)
        {
            if (scores[i] > max) max = scores[i];
        }
        double total = 0;
        for (int i = 0; i < scores.Length; i++)
        {
            if (float.IsFinite(scores[i])) total += Math.Exp(scores[i] - max);
        }
        double target = DeterministicRng.NextUniform(ref rng) * total, running = 0;
        for (int i = 0; i < scores.Length; i++)
        {
            if (!float.IsFinite(scores[i])) continue;
            running += Math.Exp(scores[i] - max);
            if (running >= target) return i;
        }
        return ArgMax(scores);
    }

    private void ThrowIfDisposed() => ObjectDisposedException.ThrowIf(_disposed != 0, this);

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        // First: freeing what a resident run left behind reads the stacks' weights.
        _residency.Release();
        _ar.Dispose();
        _acoustic.Dispose();
        _vae.Dispose();
    }
}
