using HartsyInference.Core.Backends;
using HartsyInference.Core.Models;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Music;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>What the ACE-Step 1.5 and Stable Audio pipelines do around the VAE decode: the weights and latents are released on every path, the token and
/// the progress callback reach the decoder, and the part size is the shared default. A stand-in decoder that works in parts, so no weights are needed.</summary>
public sealed class AudioDecodeStageTests
{
    private const int Hop = 4;

    private static unsafe bool IsAlive(Tensor tensor)
    {
        try
        {
            return tensor.DataPointer != null;
        }
        catch (ObjectDisposedException)
        {
            return false;
        }
    }

    private static AceStepPipeline15 AcePipeline(IBackend backend, IAudioLatentDecoder decoder)
    {
        AceStep15Config config = new();
        return new AceStepPipeline15(backend, new AceStep15Dit(config), new AceStep15ConditionEncoder(config), decoder, config);
    }

    private static Tensor FrameMajor(int frames) => new(new TensorShape(1, frames, new AceStep15Config().LatentChannels), DType.F32);

    /// <summary>ACE-Step v1's decode is the mel and then each channel: a tick after each, so the decode stage moves, and the mel is released.</summary>
    [Fact]
    public void AceStepV1ReportsTheMelAndEachChannelOfItsDecode()
    {
        List<string> order = [];
        Tensor mel = new(new TensorShape(1, 2, 1, 1), DType.F32);

        (float[] left, float[] right) = AceStepPipeline.DecodeSteps(() => { order.Add("mel"); return mel; },
            (_, channel) => { order.Add($"channel {channel}"); return [channel]; }, (done, total) => order.Add($"{done}/{total}"));

        Assert.Equal(["mel", "1/3", "channel 0", "2/3", "channel 1", "3/3"], order);
        Assert.Equal([0f], left);
        Assert.Equal([1f], right);
        Assert.False(IsAlive(mel));
    }

    [Fact]
    public void AceStepFreesTheWeightsAndTheLatentsWhenTheDecodeFails()
    {
        using ResidencyRecorder recorder = ResidencyRecorder.Create();
        PartsDecoder decoder = new(parts: 3) { FailAtPart = 2 };
        using AceStepPipeline15 pipeline = AcePipeline(recorder.Backend, decoder);
        Tensor z = FrameMajor(12);

        Assert.Throws<InvalidOperationException>(() => pipeline.DecodeLatents(z, 12, onPart: null, CancellationToken.None));

        Assert.Equal(["preload", "free"], recorder.Calls.Select(c => c.Kind));
        Assert.Equal(recorder.Calls[0].Tensors, recorder.Calls[1].Tensors);
        Assert.NotEmpty(recorder.Calls[0].Tensors);
        Assert.Empty(recorder.Held);
        Assert.False(IsAlive(z));
        Assert.False(IsAlive(decoder.Latent!));
    }

    [Fact]
    public void AceStepFreesTheWeightsAndTheLatentsAfterASuccessfulDecodeToo()
    {
        using ResidencyRecorder recorder = ResidencyRecorder.Create();
        PartsDecoder decoder = new(parts: 1);
        using AceStepPipeline15 pipeline = AcePipeline(recorder.Backend, decoder);
        Tensor z = FrameMajor(12);

        (float[] left, float[] right) = pipeline.DecodeLatents(z, 12, onPart: null, CancellationToken.None);

        Assert.Equal(12 * Hop, left.Length);
        Assert.All(left, x => Assert.Equal(1f, x));
        Assert.All(right, x => Assert.Equal(2f, x));
        Assert.Equal(["preload", "free"], recorder.Calls.Select(c => c.Kind));
        Assert.Empty(recorder.Held);
        Assert.False(IsAlive(z));
        Assert.False(IsAlive(decoder.Latent!));
        Assert.False(IsAlive(decoder.Audio!));
    }

    [Fact]
    public void AceStepGivesTheDecoderItsTokenTheSharedPartSizeAndTheProgressCallback()
    {
        using ResidencyRecorder recorder = ResidencyRecorder.Create();
        PartsDecoder decoder = new(parts: 3);
        using AceStepPipeline15 pipeline = AcePipeline(recorder.Backend, decoder);
        using CancellationTokenSource cancel = new();
        List<(int Done, int Total)> ticks = [];

        pipeline.DecodeLatents(FrameMajor(12), 12, (done, total) => ticks.Add((done, total)), cancel.Token);

        Assert.Equal(IAudioLatentDecoder.DefaultPartFrames, decoder.CoreFrames);
        Assert.Equal(cancel.Token, decoder.Token);
        Assert.Equal([(1, 3), (2, 3), (3, 3)], ticks);
    }

    [Fact]
    public void AceStepStopsBetweenPartsAndStillFreesTheWeights()
    {
        using ResidencyRecorder recorder = ResidencyRecorder.Create();
        PartsDecoder decoder = new(parts: 3);
        using AceStepPipeline15 pipeline = AcePipeline(recorder.Backend, decoder);
        using CancellationTokenSource cancel = new();
        int done = 0;

        Assert.Throws<OperationCanceledException>(() => pipeline.DecodeLatents(FrameMajor(12), 12, (finished, _) =>
        {
            done = finished;
            cancel.Cancel();
        }, cancel.Token));

        Assert.Equal(1, done);
        Assert.Equal(1, decoder.PartsRun);
        Assert.Equal(["preload", "free"], recorder.Calls.Select(c => c.Kind));
    }

    private static StableAudioPipeline StablePipeline(IBackend backend, IAudioLatentDecoder decoder, SafeTensorsLoader file, out StableAudioDit dit, out Tensor text)
    {
        file.Load(Path.Combine(AppContext.BaseDirectory, "Fixtures", "stable_audio_open1_tiny", "tiny.safetensors"));
        Dictionary<string, Tensor> all = file.GetAllTensors();
        StableAudioDitConfig config = new()
        {
            HiddenSize = 64, NumLayers = 1, NumHeads = 2, CrossKvHeads = 2, HeadDim = 32, FfInner = 256, RopeDim = 32, QkNorm = true,
            IoChannels = 4, CondTokenDim = 32, GlobalCondDim = 32, HasSecondsStart = false, TimingMaxSeconds = 512, PromptTokens = 12,
            MaxLatentTokens = 24, SampleRate = 16, VaeDownsample = Hop,
        };
        dit = new StableAudioDit(config);
        dit.LoadWeights(all.Where(kv => kv.Key.StartsWith("small.model.", StringComparison.Ordinal))
            .ToDictionary(kv => kv.Key["small.model.".Length..], kv => kv.Value));
        StableAudioNumberEmbedder total = new(0f, 512f);
        total.LoadWeights(all, "conditioner.conditioners.seconds_total");
        Tensor source = all["text"];
        text = new Tensor(source.Shape, DType.F32);
        source.AsReadOnlySpan<float>().CopyTo(text.AsSpan<float>());
        return new StableAudioPipeline(backend, dit, decoder, total, config);
    }

    [Fact]
    public void StableAudioFreesTheVaeWeightsWhenTheDecodeFails()
    {
        using ResidencyRecorder recorder = ResidencyRecorder.Create();
        PartsDecoder decoder = new(parts: 1) { FailAtPart = 1 };
        using SafeTensorsLoader file = new();
        using StableAudioPipeline pipeline = StablePipeline(recorder.Backend, decoder, file, out StableAudioDit dit, out Tensor text);
        using StableAudioDit ownedDit = dit;
        using Tensor ownedText = text;

        Assert.Throws<InvalidOperationException>(() => pipeline.Generate(text, 6, steps: 2, seed: 3));

        Assert.Equal("free", recorder.Calls[^1].Kind);
        Assert.Equal(decoder.Weights, recorder.Calls[^1].Tensors);
        Assert.DoesNotContain(decoder.Weights[0], recorder.Held);
        ownedDit.Dispose();
        Assert.Empty(recorder.Held);
        Assert.False(IsAlive(decoder.Latent!));
    }

    [Fact]
    public void StableAudioGivesTheDecoderItsTokenTheSharedPartSizeAndTheProgressCallback()
    {
        using ResidencyRecorder recorder = ResidencyRecorder.Create();
        PartsDecoder decoder = new(parts: 2);
        using SafeTensorsLoader file = new();
        using StableAudioPipeline pipeline = StablePipeline(recorder.Backend, decoder, file, out StableAudioDit dit, out Tensor text);
        using StableAudioDit ownedDit = dit;
        using Tensor ownedText = text;
        using CancellationTokenSource cancel = new();
        List<(int Done, int Total)> ticks = [];

        (float[] left, _, _, _) = pipeline.Generate(text, 6, onDecodePart: (done, total) => ticks.Add((done, total)), steps: 2, seed: 3, cancel: cancel.Token);

        Assert.Equal(IAudioLatentDecoder.DefaultPartFrames, decoder.CoreFrames);
        Assert.Equal(cancel.Token, decoder.Token);
        Assert.Equal([(1, 2), (2, 2)], ticks);
        Assert.Equal(96, left.Length);
    }

    [Fact]
    public void StableAudioStopsAfterAPartWhenTheTokenIsSet()
    {
        using ResidencyRecorder recorder = ResidencyRecorder.Create();
        PartsDecoder decoder = new(parts: 3);
        using SafeTensorsLoader file = new();
        using StableAudioPipeline pipeline = StablePipeline(recorder.Backend, decoder, file, out StableAudioDit dit, out Tensor text);
        using StableAudioDit ownedDit = dit;
        using Tensor ownedText = text;
        using CancellationTokenSource cancel = new();

        Assert.Throws<OperationCanceledException>(() => pipeline.Generate(text, 6, onDecodePart: (_, _) => cancel.Cancel(), steps: 2, seed: 3, cancel: cancel.Token));

        Assert.Equal(1, decoder.PartsRun);
        Assert.Equal("free", recorder.Calls[^1].Kind);
        Assert.DoesNotContain(decoder.Weights[0], recorder.Held);
        ownedDit.Dispose();
        Assert.Empty(recorder.Held);
    }

    /// <summary>Decodes in <c>parts</c> parts like the real one: the token is checked before each, the callback runs after each, and a latent of N frames
    /// becomes <c>[1, 2, N · 4]</c> with the first channel one and the second two.</summary>
    private sealed class PartsDecoder(int parts) : IAudioLatentDecoder
    {
        public Tensor[] Weights { get; } = [new Tensor(new TensorShape(4), DType.F32)];

        public int FailAtPart { get; init; }

        public int PartsRun { get; private set; }

        public int CoreFrames { get; private set; }

        public CancellationToken Token { get; private set; }

        public Tensor? Latent { get; private set; }

        public Tensor? Audio { get; private set; }

        public Tensor Decode(IBackend backend, Tensor latent) => throw new NotSupportedException("The pipelines decode in parts.");

        public Tensor DecodeInParts(IBackend backend, Tensor latent, int coreFrames, CancellationToken cancel, Action<int, int>? onPart)
        {
            Latent = latent;
            CoreFrames = coreFrames;
            Token = cancel;
            for (int part = 1; part <= parts; part++)
            {
                cancel.ThrowIfCancellationRequested();
                if (part == FailAtPart) throw new InvalidOperationException("the decoder failed");
                PartsRun++;
                onPart?.Invoke(part, parts);
            }
            int samples = (int)latent.Shape[2] * Hop;
            Audio = new Tensor(new TensorShape(1, 2, samples), DType.F32);
            Span<float> pcm = Audio.AsSpan<float>();
            pcm[..samples].Fill(1f);
            pcm[samples..].Fill(2f);
            return Audio;
        }

        public IEnumerable<Tensor> EnumerateWeights() => Weights;
    }
}
