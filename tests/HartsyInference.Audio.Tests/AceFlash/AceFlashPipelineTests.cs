using System.Reflection;
using HartsyInference.Audio.Models.Music;
using HartsyInference.Audio.Pipelines;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Audio.Tests.AceFlash;

/// <summary>The stages of ACE Music V1 Flash in order on tiny random weights: what is on the device when, and what a cancel, a failure or an
/// earlier song leaves behind. The language model is scripted; its own tests are <see cref="AceFlashSongWriterTests"/>.</summary>
public sealed class AceFlashPipelineTests : IDisposable
{
    private const int TextWidth = 12, Frames = 100;

    private readonly Dictionary<string, Tensor> _encoders = [];
    private readonly CheckpointSource _flow = Open("ace_flash_flow_tiny.safetensors"), _decoder = Open("ace_flash_decoder_tiny.safetensors");
    private readonly CpuBackend _cpu = new();
    private readonly Device _device;
    private readonly IBackend _backend;
    private readonly ScriptedWriter _writer = new();
    private readonly AceFlashPipeline _pipeline;

    public AceFlashPipelineTests()
    {
        IBackend proxy = DispatchProxy.Create<IBackend, Device>();
        _device = (Device)(object)proxy;
        _backend = ForwardingBackend.Create(_cpu, intercept: proxy,
            intercepted: new HashSet<string>(StringComparer.Ordinal) { nameof(IBackend.PreloadWeights), nameof(IBackend.FreeWeights) });
        foreach (string name in (string[])["prompt_encoder", "lyrics_encoder"])
        {
            TinyQwen35Weights.AddTrunk(_encoders, $"{name}.transformer.layers", $"{name}.norm.weight", TextWidth, 4, seed: name.Length);
            _encoders[$"{name}.embed_tokens.weight"] = TinyQwen35Weights.Random(new Random(3), TinyTokenizerJson.Bytes + 1, TextWidth);
        }
        Dictionary<string, Tensor> flow = new(_flow.Weights);
        foreach ((string name, Tensor tensor) in _encoders) flow[name] = tensor;
        _pipeline = AceFlashPipeline.Load(_writer, flow, _decoder.Weights, TinyTokenizerJson.Build(["<|endoftext|>"]));
    }

    private static AceFlashSongRequest Request => new() { Caption = "Warm folk", Lyrics = "[Verse]\nMorning light", Seed = 5, Steps = 2 };

    private static CheckpointSource Open(string name) =>
        CheckpointSource.Open(Path.Combine(AppContext.BaseDirectory, "Fixtures", "AceFlash", name), new CheckpointOpenOptions());

    [Fact]
    public void Stages_TakeTurnsOnTheDevice()
    {
        List<string> stages = [];
        AceFlashResult result = _pipeline.Generate(_backend, Request, (stage, _, _) =>
        {
            if (stages.LastOrDefault() != stage) stages.Add(stage);
        });
        Assert.Equal(["music tokens", "flow", "decoder"], stages);
        // The language model, both text encoders, the flow stage and the decoder: each alone, and nothing after the last.
        Assert.Equal((5, 1), (_device.Placements, _device.MostStagesAtOnce));
        Assert.Empty(_device.Placed);
        Assert.NotEmpty(result.Left);
        Assert.Equal(result.Left.Length, result.Right.Length);
        Assert.All(result.Left, sample => Assert.True(float.IsFinite(sample)));
    }

    /// <summary>The same request gives the same samples after another song, after a cancel in any stage and after a failure.</summary>
    [Theory]
    [InlineData("music tokens")]
    [InlineData("flow")]
    [InlineData("decoder")]
    public void ACancel_FreesTheStageAndLeavesThePipelineUsable(string at)
    {
        // The decoder looks for a cancel before each chunk of 128 frames, so it needs a second one.
        if (at == "decoder") _writer.Frames = 2 * Frames;
        AceFlashResult first = _pipeline.Generate(_backend, Request);
        using CancellationTokenSource stop = new();
        Assert.ThrowsAny<OperationCanceledException>(() => _pipeline.Generate(_backend, Request, (stage, _, _) =>
        {
            if (stage == at) stop.Cancel();
        }, stop.Token));
        Assert.Empty(_device.Placed);
        AceFlashResult other = _pipeline.Generate(_backend, Request with { Seed = 6 });
        Assert.NotEqual(first.Left, other.Left);
        AceFlashResult again = _pipeline.Generate(_backend, Request);
        Assert.Equal(first.Left, again.Left);
        Assert.Equal(first.Right, again.Right);
        Assert.Empty(_device.Placed);
    }

    /// <summary>A card that is full fails while a stage's weights go up, with some of them already there.</summary>
    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    [InlineData(5)]
    public void AFailedPlacement_LeavesNothingOnTheDevice(int stage)
    {
        _device.FailAt = stage;
        Assert.Throws<OutOfVramException>(() => _pipeline.Generate(_backend, Request));
        Assert.Empty(_device.Placed);
        _device.FailAt = 0;
        Assert.NotEmpty(_pipeline.Generate(_backend, Request).Left);
    }

    [Fact]
    public void AFailingStage_LeavesNothingOnTheDevice()
    {
        _writer.Failure = new InvalidOperationException("no music");
        Assert.Throws<InvalidOperationException>(() => _pipeline.Generate(_backend, Request));
        Assert.Equal(1, _device.Placements);
        Assert.Empty(_device.Placed);
    }

    /// <summary>A song longer than one window is rendered in two, or in one piece when asked.</summary>
    [Fact]
    public void ALongSong_IsRenderedInWindowsUnlessAskedWhole()
    {
        _writer.Frames = AceFlashWindows.WindowFrames + 40;
        HashSet<int> windowed = [], whole = [];
        AceFlashResult parts = _pipeline.Generate(_backend, Request with { Steps = 1 }, (stage, _, all) => { if (stage == "flow") windowed.Add(all); });
        AceFlashResult one = _pipeline.Generate(_backend, Request with { Steps = 1, WholeSong = true }, (stage, _, all) => { if (stage == "flow") whole.Add(all); });
        Assert.Equal([2], windowed);
        Assert.Equal([1], whole);
        Assert.Equal(one.Left.Length, parts.Left.Length);
        Assert.NotEqual(one.Left, parts.Left);
        Assert.Empty(_device.Placed);
    }

    [Fact]
    public void ABadSetting_IsRefusedBeforeAnyStage()
    {
        foreach (float shift in (float[])[0, -1, float.NaN, float.PositiveInfinity])
            Assert.Throws<ArgumentOutOfRangeException>(() => _pipeline.Generate(_backend, Request with { Shift = shift }));
        Assert.Throws<ArgumentOutOfRangeException>(() => _pipeline.Generate(_backend, Request with { Steps = 0 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => _pipeline.Generate(_backend, Request with { Bpm = 301 }));
        Assert.Equal(0, _device.Placements);
    }

    public void Dispose()
    {
        _pipeline.Dispose();
        Assert.True(_writer.Disposed);
        _flow.Dispose();
        _decoder.Dispose();
        foreach (Tensor tensor in _encoders.Values) tensor.Dispose();
        _cpu.Dispose();
    }

    /// <summary>Keeps the set of weights the stages have placed.</summary>
    public class Device : DispatchProxy
    {
        internal HashSet<Tensor> Placed { get; } = new(ReferenceEqualityComparer.Instance);

        internal int Placements { get; private set; }

        internal int MostStagesAtOnce { get; private set; }

        /// <summary>The placement that fails half way, from 1; 0 is none.</summary>
        internal int FailAt { get; set; }

        protected override object? Invoke(MethodInfo? method, object?[]? args)
        {
            Tensor[] weights = [.. (IEnumerable<Tensor>)args![0]!];
            if (method!.Name == nameof(IBackend.FreeWeights))
            {
                Placed.ExceptWith(weights);
                return null;
            }
            MostStagesAtOnce = Math.Max(MostStagesAtOnce, Placed.Count == 0 ? 1 : 2);
            bool full = ++Placements == FailAt;
            Placed.UnionWith(full ? weights.Take((weights.Length + 1) / 2) : weights);
            return full ? throw new OutOfVramException(1, 0) : null;
        }
    }

    /// <summary>Writes the same plan for every request, and music tokens from its seed.</summary>
    private sealed class ScriptedWriter : IAceFlashWriter
    {
        private readonly Tensor _weight = new(new TensorShape(1), DType.F32);

        public int Frames { get; set; } = AceFlashPipelineTests.Frames;

        public Exception? Failure { get; set; }

        public bool Disposed { get; private set; }

        public IEnumerable<Tensor> EnumerateWeights() => [_weight];

        public AceFlashSong Write(IBackend backend, AceFlashSongRequest request, Action<AceFlashStage, int, int>? progress, CancellationToken cancel)
        {
            if (Failure is not null) throw Failure;
            progress?.Invoke(AceFlashStage.Music, 1, Frames);
            cancel.ThrowIfCancellationRequested();
            Random random = new(request.Seed);
            // The tiny flow stage knows twenty music tokens.
            return new AceFlashSong(AceFlashPlan.Parse("<think>\nduration: 60\nlanguage: en\n</think>"), 60, null, false,
                [.. Enumerable.Range(0, Frames).Select(_ => random.Next(20))]);
        }

        public void Dispose()
        {
            Disposed = true;
            _weight.Dispose();
        }
    }
}
