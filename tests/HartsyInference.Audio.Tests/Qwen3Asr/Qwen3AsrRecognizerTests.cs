using System.Reflection;
using HartsyInference.Audio.Models.Qwen3Asr;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.Audio.Tests.Qwen3Asr;

/// <summary>The whole recognition path and the Duo chunk transcriber on the tiny random recogniser and aligner, with small
/// token ids standing in for the tokenizer: chunking and offsets, the aligner's timestamp slots, the refused languages, the
/// live token cap, and a BF16-stored checkpoint. The models are random, so this checks the plumbing, not recognition.</summary>
public sealed unsafe class Qwen3AsrRecognizerTests
{
    private const int AudioStart = 58;
    private const int AudioEnd = 59;
    private const int AudioPad = 60;
    private const int Timestamp = 61;

    private static readonly string Dir = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen3Asr");

    [Fact]
    public void Transcribe_GivesOneTimedWordPerUnit_OnTheSegmentGrid()
    {
        using Tiny tiny = Tiny.Open(new TinyPrompts("English"));
        using CpuBackend backend = new();
        Qwen3AsrTranscription heard = tiny.Recognizer.Transcribe(backend, Wave(32_000, -1), new Qwen3AsrOptions { MaxNewTokens = 3 });
        Assert.Equal("English", heard.Language);
        Assert.Equal(3, heard.GeneratedTokens);
        Assert.True(heard.HitTokenLimit);
        Assert.False(heard.AlignmentSkipped);
        Assert.Equal(3, heard.Words.Count);
        Assert.Equal(heard.Text, string.Join(' ', heard.Words.Select(w => w.Text)));
        // 30 classes of 80 ms bound every time; the repair keeps them in the classes' range.
        Assert.All(heard.Words, w => Assert.InRange(w.StartSeconds, 0, 29 * 0.08));
        Assert.All(heard.Words, w => Assert.InRange(w.EndSeconds, 0, 29 * 0.08));
        Assert.Equal(3, tiny.Prompts.LastAlignedWords);
    }

    [Fact]
    public void LongAudio_IsCutAtTheQuietPoint_AndEachChunksWordsAreShiftedByItsOffset()
    {
        using Tiny tiny = Tiny.Open(new TinyPrompts("English"));
        using CpuBackend backend = new();
        float[] audio = Wave(41_600, 22_400);
        Qwen3AsrOptions split = new() { MaxNewTokens = 2, MaxChunkSeconds = 1.5 };
        IReadOnlyList<(float[] Samples, double OffsetSeconds)> chunks = Qwen3AsrText.SplitAudio(audio, 16_000, 1.5);
        Assert.Equal(2, chunks.Count);
        Assert.Equal(1.4, chunks[1].OffsetSeconds, 9);
        Qwen3AsrTranscription whole = tiny.Recognizer.Transcribe(backend, audio, split);
        List<Qwen3AsrWord> expected = [];
        foreach ((float[] samples, double offset) in chunks)
        {
            Qwen3AsrTranscription part = tiny.Recognizer.Transcribe(backend, samples, split with { MaxChunkSeconds = 100 });
            expected.AddRange(part.Words.Select(w => w with
            {
                StartSeconds = Math.Round(w.StartSeconds + offset, 3, MidpointRounding.ToEven),
                EndSeconds = Math.Round(w.EndSeconds + offset, 3, MidpointRounding.ToEven),
            }));
        }
        Assert.Equal(4, whole.Words.Count);
        Assert.Equal(expected, whole.Words);
        Assert.Equal(4, whole.GeneratedTokens);
        Assert.Equal("English", whole.Language);
    }

    [Fact]
    public void DetectedJapanese_KeepsTheText_WithoutWordTimes_ButForcedJapaneseWordTimesAreRefused()
    {
        using Tiny tiny = Tiny.Open(new TinyPrompts("Japanese"));
        using CpuBackend backend = new();
        Qwen3AsrTranscription heard = tiny.Recognizer.Transcribe(backend, Wave(24_000, -1), new Qwen3AsrOptions { MaxNewTokens = 2 });
        Assert.Equal("Japanese", heard.Language);
        Assert.NotEmpty(heard.Text);
        Assert.Empty(heard.Words);
        Assert.True(heard.AlignmentSkipped);
        Assert.Throws<NotSupportedException>(() =>
            tiny.Recognizer.Transcribe(backend, Wave(24_000, -1), new Qwen3AsrOptions { Language = "japanese" }));
        Qwen3AsrTranscription text = tiny.Recognizer.Transcribe(backend, Wave(24_000, -1),
            new Qwen3AsrOptions { Language = "japanese", WordTimes = false, MaxNewTokens = 2 });
        Assert.Equal("Japanese", text.Language);
    }

    [Fact]
    public void Transcribe_StopsWhenCancelled()
    {
        using Tiny tiny = Tiny.Open(new TinyPrompts("English"));
        using CpuBackend backend = new();
        using CancellationTokenSource cancelled = new();
        cancelled.Cancel();
        Assert.ThrowsAny<OperationCanceledException>(() => tiny.Recognizer.Transcribe(backend, Wave(24_000, -1), cancel: cancelled.Token));
    }

    [Theory]
    [InlineData("English")]
    [InlineData("Japanese")]
    public void Transcriber_StepsTheChunkClock_AndAdvancesWhateverTheLanguage(string language)
    {
        using Tiny tiny = Tiny.Open(new TinyPrompts(language), ownedByCaller: false);
        using CpuBackend backend = new();
        DuoUserSpeechOptions options = new() { ContextChunks = 2, HoldBackSeconds = 0 };
        using Qwen3AsrDuoUserSpeechTranscriber transcriber = new(tiny.Recognizer, backend, options);
        Assert.Equal(16 + 29, transcriber.LiveTokenLimit);
        Assert.Equal(130, Qwen3AsrDuoUserSpeechTranscriber.TokenLimit(new DuoUserSpeechOptions().ContextChunks));
        float[] stream = Wave(4 * 11_334, -1);
        int offset = 0;
        for (int i = 0; i < 4; i++)
        {
            int length = i % 3 == 0 ? 11_333 : 11_334;
            DuoUserSpeechChunk chunk = transcriber.Step(stream.AsSpan(offset, length));
            offset += length;
            Assert.Equal(i, chunk.ChunkIndex);
            Assert.False(chunk.IsStandIn);
            Assert.Equal("qwen3-asr", chunk.Source);
            Assert.False(chunk.DecodeSkipped);
            if (language == "Japanese") Assert.Empty(chunk.Words);
            Assert.All(chunk.NewlyFinal, w => Assert.True(w.IsFinal));
        }
        Assert.Equal(transcriber.LiveTokenLimit, tiny.Prompts.LastGenerated);
        transcriber.Flush();
    }

    /// <summary>A conversation releases its recogniser while it holds the device slot, which is not re-entrant: opened for that, the
    /// transcriber's release does not take the slot again (on a GPU it would wait on itself), while a decode still takes it.</summary>
    [Theory]
    [InlineData(false, 1)]
    [InlineData(true, 0)]
    public void Release_TakesTheDeviceSlotOnlyWhenTheOwnerDoesNotHoldIt(bool disposedInsideDeviceSlot, int takenByRelease)
    {
        using Tiny tiny = Tiny.Open(new TinyPrompts("English"), ownedByCaller: false);
        using CpuBackend backend = new();
        int taken = 0;
        Qwen3AsrDuoUserSpeechTranscriber transcriber = new(tiny.Recognizer, backend, new DuoUserSpeechOptions { HoldBackSeconds = 0 },
            () =>
            {
                taken++;
                return new CancellationTokenSource();
            }, disposedInsideDeviceSlot: disposedInsideDeviceSlot);
        transcriber.Step(Wave(11_333, -1));
        Assert.Equal(1, taken);
        transcriber.Dispose();
        Assert.Equal(1 + takenByRelease, taken);
    }

    /// <summary>With the aligner on another device, a step holds each stage's device only around that stage (the recogniser's, then the
    /// aligner's), never both for the whole decode, so the recogniser's card is free while the aligner runs; the release still takes both.</summary>
    [Fact]
    public void AnAlignerOnAnotherDevice_HoldsEachStagesDeviceOnlyAroundThatStage()
    {
        using Tiny tiny = Tiny.Open(new TinyPrompts("English"), ownedByCaller: false);
        using CpuBackend backend = new();
        using CpuBackend alignerCpu = new();
        IBackend card = DispatchProxy.Create<IBackend, OnDevice>();
        ((OnDevice)(object)card).Kind = DeviceKind.Cuda(1);
        IBackend aligner = HartsyInference.Diffusion.Tests.ForwardingBackend.Create(alignerCpu, intercept: card,
            intercepted: new HashSet<string>(StringComparer.Ordinal) { "get_Device" });
        List<DeviceKind> stages = [];
        int whole = 0;
        Qwen3AsrDuoUserSpeechTranscriber transcriber = new(tiny.Recognizer, backend, new DuoUserSpeechOptions { HoldBackSeconds = 0 },
            () =>
            {
                whole++;
                return new CancellationTokenSource();
            }, alignerBackend: aligner, acquireStage: stage =>
            {
                stages.Add(stage.Device);
                return new CancellationTokenSource();
            });
        transcriber.Step(Wave(11_333, -1));
        Assert.Equal([DeviceKind.Cpu, DeviceKind.Cuda(1)], stages);
        Assert.Equal(0, whole);
        transcriber.Dispose();
        Assert.Equal(1, whole);
    }

    /// <summary>Reports a device of its own; the forwarder sends it only the device getter.</summary>
    public class OnDevice : DispatchProxy
    {
        internal DeviceKind Kind { get; set; }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args) =>
            targetMethod?.Name == "get_Device" ? Kind : throw new NotSupportedException(targetMethod?.Name);
    }

    [Fact]
    public void Bf16StoredCheckpoint_GivesTheF32Results()
    {
        using SafeTensorsLoader loader = new();
        loader.Load(Path.Combine(Dir, "asr_tiny.safetensors"));
        Dictionary<string, Tensor> f32 = loader.GetAllTensors();
        Dictionary<string, Tensor> bf16 = [];
        try
        {
            foreach ((string key, Tensor t) in f32) bf16[key] = ToBf16(t);
            Qwen3AsrConfig config = Qwen3AsrConfig.FromJson(File.ReadAllText(Path.Combine(Dir, "asr_config.json")));
            using SafeTensorsLoader expected = new();
            expected.Load(Path.Combine(Dir, "tiny_expected.safetensors"));
            Dictionary<string, Tensor> reference = expected.GetAllTensors();
            using CpuBackend backend = new();
            using Qwen3AsrThinker fromBf16 = new(config);
            fromBf16.LoadWeights(bf16);
            using Tensor rows = fromBf16.EncodeAudio(backend, reference["mel_250"], 250, Qwen3AsrAttentionSpan.Full);
            float encoder = Qwen3AsrReferenceTests.RelativeError(Qwen3AsrReferenceTests.Read(rows), Qwen3AsrReferenceTests.Read(reference["enc_full_250"]));
            int[] prompt = Qwen3AsrReferenceTests.Ints(reference["asr_prompt"]);
            float logits = Qwen3AsrReferenceTests.RelativeError(fromBf16.Logits(backend, prompt, rows),
                Qwen3AsrReferenceTests.Read(reference["asr_prompt_logits"]));
            Assert.True(encoder < 2e-5f, $"encoder from BF16: relative error {encoder:E3}");
            Assert.True(logits < 1e-2f, $"logits from BF16: relative error {logits:E3}");
            int[] greedy = fromBf16.Greedy(backend, prompt, rows, [], 8, out _);
            Assert.Equal(Qwen3AsrReferenceTests.Ints(reference["asr_greedy"]), greedy);
        }
        finally
        {
            foreach (Tensor t in bf16.Values) t.Dispose();
        }
    }

    /// <summary>Speech-like noise of <paramref name="samples"/> samples, silent for 0.1 s from <paramref name="quietAt"/> (none when
    /// negative).</summary>
    private static float[] Wave(int samples, int quietAt)
    {
        float[] audio = new float[samples];
        for (int i = 0; i < samples; i++) audio[i] = (float)(0.2 * Math.Sin(0.05 * i) * Math.Sin(0.0013 * i) + 0.05 * Math.Sin(0.71 * i));
        if (quietAt >= 0) Array.Clear(audio, quietAt, 1_600);
        return audio;
    }

    private static Tensor ToBf16(Tensor t)
    {
        if (t.DType != DType.F32) return t;
        Tensor b = new(t.Shape, DType.BF16);
        float* src = (float*)t.DataPointer;
        ushort* dst = (ushort*)b.DataPointer;
        for (long i = 0; i < t.ElementCount; i++) dst[i] = (ushort)(BitConverter.SingleToUInt32Bits(src[i]) >> 16);
        return b;
    }

    /// <summary>Small ids for the tiny models: the recogniser prompt <c>1 2 3 start pad… end 4 5</c>, the decode
    /// <c>language L&lt;asr_text&gt;w… </c>, and the aligner input <c>start pad… end (word ts ts)…</c>.</summary>
    private sealed class TinyPrompts(string language) : IQwen3AsrPrompts
    {
        public int[] StopIds => [];

        public int LastAlignedWords { get; private set; }

        public int LastGenerated { get; private set; }

        public int[] RecognizerPrompt(int audioTokens, string? context, string? forcedLanguage) =>
            [1, 2, 3, AudioStart, .. Enumerable.Repeat(AudioPad, audioTokens), AudioEnd, 4, 5];

        public int[] AlignerPrompt(int audioTokens, IReadOnlyList<string> words)
        {
            LastAlignedWords = words.Count;
            List<int> ids = [AudioStart, .. Enumerable.Repeat(AudioPad, audioTokens), AudioEnd];
            for (int i = 0; i < words.Count; i++) ids.AddRange([10 + i % 5, Timestamp, Timestamp]);
            return [.. ids];
        }

        public string Decode(IReadOnlyList<int> ids)
        {
            LastGenerated = ids.Count;
            return $"language {language}{Qwen3AsrText.AsrTextTag}" + string.Join(' ', ids.Select(id => $"w{id}"));
        }
    }

    /// <summary>The tiny recogniser and aligner behind a <see cref="Qwen3AsrRecognizer"/>, with their weight files.</summary>
    private sealed class Tiny : IDisposable
    {
        private readonly SafeTensorsLoader _asr;
        private readonly SafeTensorsLoader _aligner;
        private readonly bool _ownsRecognizer;

        private Tiny(SafeTensorsLoader asr, SafeTensorsLoader aligner, Qwen3AsrRecognizer recognizer, TinyPrompts prompts, bool owns)
        {
            _asr = asr;
            _aligner = aligner;
            Recognizer = recognizer;
            Prompts = prompts;
            _ownsRecognizer = owns;
        }

        public Qwen3AsrRecognizer Recognizer { get; }

        public TinyPrompts Prompts { get; }

        public static Tiny Open(TinyPrompts prompts, bool ownedByCaller = true)
        {
            SafeTensorsLoader asr = new();
            asr.Load(Path.Combine(Dir, "asr_tiny.safetensors"));
            SafeTensorsLoader aligner = new();
            aligner.Load(Path.Combine(Dir, "aligner_tiny.safetensors"));
            Qwen3AsrThinker recognizer = new(Qwen3AsrConfig.FromJson(File.ReadAllText(Path.Combine(Dir, "asr_config.json"))));
            recognizer.LoadWeights(asr.GetAllTensors());
            Qwen3AsrThinker alignerModel = new(Qwen3AsrConfig.FromJson(File.ReadAllText(Path.Combine(Dir, "aligner_config.json"))));
            alignerModel.LoadWeights(aligner.GetAllTensors());
            return new Tiny(asr, aligner, new Qwen3AsrRecognizer(recognizer, alignerModel, prompts, null), prompts, ownedByCaller);
        }

        public void Dispose()
        {
            // The transcriber test hands the recogniser to the transcriber, which disposes it.
            if (_ownsRecognizer) Recognizer.Dispose();
            _asr.Dispose();
            _aligner.Dispose();
        }
    }
}
