using System.Diagnostics;
using HartsyInference.Audio.Dsp.Cleanup;
using HartsyInference.Audio.Models.Music;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Audio.Pipelines;

/// <summary>A song from ACE Music V1 Flash.</summary>
/// <param name="Song">The plan, the score and the music tokens behind the audio.</param>
public sealed record AceFlashResult(float[] Left, float[] Right, AceFlashSong Song)
{
    /// <summary>Whether cleanup found and removed the frame pattern; null when cleanup was off.</summary>
    public bool? PatternRemoved { get; init; }
}

/// <summary>ACE Music V1 Flash from a description and lyrics to 48 kHz stereo: the language model writes a plan, a score if asked, and music tokens,
/// the flow stage turns them into audio latents and the decoder into samples. The stages take turns on the device, so the card needs room for
/// the largest one, not for all of them.</summary>
/// <remarks>The pipeline owns the models and the disposables it is given; the weights come from a checkpoint that stays open.</remarks>
public sealed class AceFlashPipeline : IDisposable
{
    /// <summary>The credit the model's licence asks every product that uses it to show.</summary>
    public const string Attribution = "ACE Music (https://acemusic.ai)";

    /// <summary>The terms of the weights a user has to know before building on them.</summary>
    public const string Licence = "Its weights are under the ACE Music v1 Flash Community License: show the credit \"ACE Music\" with a link to "
        + "https://acemusic.ai, and a service whose main purpose is making music from its users' prompts needs a separate licence from ACE Music.";

    private const int PromptLimit = 512, LyricLimit = 2048;

    private readonly IAceFlashWriter _writer;
    private readonly GgufTokenizer _conditionTokenizer;
    private readonly AceFlashTextEncoder _promptEncoder, _lyricEncoder;
    private readonly AceFlashFlowModel _flow;
    private readonly AceFlashDecoder _decoder;
    private int _disposed;

    private AceFlashPipeline(IAceFlashWriter writer, GgufTokenizer conditionTokenizer, AceFlashTextEncoder promptEncoder,
        AceFlashTextEncoder lyricEncoder, AceFlashFlowModel flow, AceFlashDecoder decoder)
    {
        _writer = writer;
        _conditionTokenizer = conditionTokenizer;
        _promptEncoder = promptEncoder;
        _lyricEncoder = lyricEncoder;
        _flow = flow;
        _decoder = decoder;
    }

    /// <summary>Builds the pipeline from a language model and the tensors of the other stages, which must outlive it. The
    /// pipeline owns <paramref name="writer"/> from then on; when this fails, the caller still does.</summary>
    /// <param name="flow">The flow stage and its text encoders: the ComfyUI file, or the release's <c>dit/weights.safetensors</c>.</param>
    /// <param name="decoder">The audio decoder: the ComfyUI file, or the release's <c>decoder/weights.safetensors</c>.</param>
    /// <param name="conditionTokenizerJson">The <c>tokenizer.json</c> of the text encoders, which is not the language model's.</param>
    public static AceFlashPipeline Load(AceFlashLanguageModel writer, IReadOnlyDictionary<string, Tensor> flow,
        IReadOnlyDictionary<string, Tensor> decoder, ReadOnlySpan<byte> conditionTokenizerJson) =>
        Load((IAceFlashWriter)writer, flow, decoder, conditionTokenizerJson);

    internal static AceFlashPipeline Load(IAceFlashWriter writer, IReadOnlyDictionary<string, Tensor> flow,
        IReadOnlyDictionary<string, Tensor> decoder, ReadOnlySpan<byte> conditionTokenizerJson)
    {
        ArgumentNullException.ThrowIfNull(writer);
        ArgumentNullException.ThrowIfNull(flow);
        List<IDisposable> built = [];
        try
        {
            using MemoryStream json = new(conditionTokenizerJson.ToArray(), writable: false);
            GgufTokenizer tokenizer = HfTokenizerJson.LoadByteLevelBpe(json, eosToken: "<|endoftext|>");
            bool comfy = flow.ContainsKey("text_encoders.prompt_encoder.norm.weight");
            AceFlashTextEncoder Encoder(string name, int limit)
            {
                string prefix = comfy ? $"text_encoders.{name}" : name;
                AceFlashTextEncoder encoder = AceFlashTextEncoder.Load(flow, prefix, comfy ? prefix : $"{name}.transformer", limit);
                built.Add(encoder);
                return encoder;
            }
            AceFlashTextEncoder prompt = Encoder("prompt_encoder", PromptLimit), lyrics = Encoder("lyrics_encoder", LyricLimit);
            AceFlashFlowModel model = AceFlashFlowModel.Load(flow);
            built.Add(model);
            return new AceFlashPipeline(writer, tokenizer, prompt, lyrics, model, AceFlashDecoder.Load(decoder));
        }
        catch
        {
            foreach (IDisposable item in built) item.Dispose();
            throw;
        }
    }

    /// <summary>Writes one song.</summary>
    /// <param name="progress">Gets the stage (<c>plan</c>, <c>score</c>, <c>tokens</c>, <c>flow</c>, <c>decode</c> or <c>cleanup</c>), what is done of it and how much it has; the
    /// language model may finish before its limit.</param>
    /// <exception cref="ArgumentException">See <see cref="AceFlashSongRequest.Validate"/>.</exception>
    public AceFlashResult Generate(IBackend backend, AceFlashSongRequest request, Action<string, int, int>? progress = null,
        CancellationToken cancel = default) => Generate(backend, request, AudioCleanupLevel.Off, progress, cancel);

    /// <summary>Writes one song with optional audio cleanup before loudness adjustment.</summary>
    public AceFlashResult Generate(IBackend backend, AceFlashSongRequest request, AudioCleanupLevel cleanup,
        Action<string, int, int>? progress = null, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(request);
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        request.Validate();
        Stopwatch clock = Stopwatch.StartNew();
        Action<AceFlashStage, int, int>? writing = progress is null ? null : (stage, done, limit) => progress(stage switch
        {
            AceFlashStage.Plan => "plan",
            AceFlashStage.Score => "score",
            _ => "tokens",
        }, done, limit);
        AceFlashSong song = Stage(backend, _writer.EnumerateWeights(), () => _writer.Write(backend, request, writing, cancel));
        Report($"plan, {(song.Score is null ? "no score" : "score")} and {song.Codes.Length} music tokens for {song.Duration:0.##} s planned");

        AceFlashCondition condition = AceFlashCondition.From(song.Plan, song.Duration, request.Caption.Trim(), (request.Lyrics ?? "").Trim());
        using Tensor prompt = Encode(_promptEncoder, condition.Prompt), lyrics = Encode(_lyricEncoder, condition.Lyrics);
        Report("text conditions");

        cancel.ThrowIfCancellationRequested();
        using Tensor latents = Stage(backend, _flow.EnumerateWeights(), () =>
        {
            if (!request.WholeSong)
            {
                return OnHost(backend, AceFlashWindows.Render(backend, _flow, song.Codes, prompt, lyrics, request.Seed, request.Steps,
                    request.Shift, (done, all) => progress?.Invoke("flow", done, all), cancel));
            }
            using AceFlashFlowModel.Song prepared = _flow.Prepare(backend, song.Codes, prompt, lyrics);
            using Tensor noise = new(new TensorShape(1, song.Codes.Length, AceFlashFlowModel.Channels), DType.F32);
            AceFlashNoise.Draw(song.Codes.Length, request.Seed).CopyTo(noise.AsSpan<float>());
            return OnHost(backend, AceFlashSolver.Solve(backend, noise, prepared.Velocity, request.Steps, request.Shift,
                done => progress?.Invoke("flow", done, request.Steps), cancel));
        });
        Report($"flow stage, {request.Steps} intervals, {(request.WholeSong ? "the whole song at once" : "in windows")}");

        (float[] left, float[] right) = Stage(backend, _decoder.EnumerateWeights(), () =>
            _decoder.Decode(backend, latents, (done, chunks) => progress?.Invoke("decode", done, chunks), cancel));
        Report("audio decoder");
        bool? patternRemoved = null;
        if (cleanup != AudioCleanupLevel.Off)
        {
            progress?.Invoke("cleanup", 0, 1);
            AudioCleanupSettings settings = new() { Level = cleanup, PeriodSamples = AceFlashDecoder.SamplesPerFrame };
            AudioCleanupResult cleaned = AudioCleanup.Apply([left, right], AceFlashDecoder.SampleRate, settings, cancel);
            (left, right, patternRemoved) = (cleaned.Channels[0], cleaned.Channels[1], cleaned.PatternRemoved);
            progress?.Invoke("cleanup", 1, 1);
            Report($"cleanup ({cleanup}), frame pattern {(cleaned.PatternRemoved ? "removed" : "not found")}");
        }
        float gain = AceFlashMaster.Apply(left, right);
        Report($"loudness, {left.Length / (double)AceFlashDecoder.SampleRate:0.0} s of audio, gain {gain:0.00}");
        return new AceFlashResult(left, right, song) { PatternRemoved = patternRemoved };

        Tensor Encode(AceFlashTextEncoder encoder, string text)
        {
            int[] ids = _conditionTokenizer.Encode(text, addSpecial: true);
            if (ids.Length > encoder.Limit)
                Logs.Warning($"[ACE Music Flash] a condition text has {ids.Length} tokens and the flow stage "
                    + $"reads {encoder.Limit}; the rest is left out.");
            return Stage(backend, encoder.EnumerateWeights(), () => OnHost(backend, encoder.Encode(backend, ids)));
        }

        void Report(string what)
        {
            Logs.Info($"[ACE Music Flash] {what}: {clock.Elapsed.TotalSeconds:0.0} s");
            clock.Restart();
        }
    }

    /// <summary>Runs one stage with its weights on the device and takes them off after it, with everything else the stage left there.</summary>
    private static T Stage<T>(IBackend backend, IEnumerable<Tensor> weights, Func<T> run)
    {
        return WeightPlacement.Run(weights, Place, Release, run);

        void Place(IEnumerable<Tensor> placed)
        {
            try
            {
                backend.PreloadWeights(placed);
            }
            catch
            {
                Release(placed);
                throw;
            }
        }

        void Release(IEnumerable<Tensor> placed)
        {
            backend.Sync();
            backend.FreeWeights(placed);
            backend.ReleaseAttentionExecutionCache();
            backend.FreeActivations();
        }
    }

    /// <summary>The same tensor with its values read back, so it survives the end of the stage that made it.</summary>
    private static Tensor OnHost(IBackend backend, Tensor tensor)
    {
        backend.Sync();
        _ = tensor.AsReadOnlySpan<float>();
        return tensor;
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _writer.Dispose();
        _promptEncoder.Dispose();
        _lyricEncoder.Dispose();
        _flow.Dispose();
        _decoder.Dispose();
    }
}
