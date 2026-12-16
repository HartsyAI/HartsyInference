using System.Runtime.CompilerServices;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using Xunit;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>The process-wide host-memory counters this class reads; its tests run alone so no other test moves them.</summary>
[CollectionDefinition(Name, DisableParallelization = true)]
public sealed class HostMemoryCountersCollection
{
    public const string Name = "HostMemoryCounters";
}

/// <summary>A text unload gives back every host allocation the Qwen4 trunk owned: after a text turn, its retained follow-up and an image turn,
/// then an unload through the text service, the
/// live native-buffer bytes, the mapped checkpoint bytes and the streamed host copies are where they were before the load, and the trunk's managed
/// objects are already collected when the unload returns. The first cycle
/// warms what a process keeps once (static tables), so the second is compared against the state after the first.</summary>
[Collection(HostMemoryCountersCollection.Name)]
public sealed class Qwen4UnloadReleaseTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), "hartsy-qwen4-unload-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        if (Directory.Exists(_root)) Directory.Delete(_root, recursive: true);
    }

    [Fact]
    public async Task LoadAnswerUnload_OnTheCpu_ReturnsHostCountersToBaseline()
    {
        if (!File.Exists(Qwen4TextPathTests.TinyGgufPath()))
        {
            Assert.Fail("tests/HartsyInference.LLM.Tests/Fixtures/Qwen4/tiny_gguf/tiny_qwen4exp_f32.gguf is missing; it is part of the repository.");
        }
        string path = Qwen4TextPathTests.WriteTokenizedTiny(_root, withMrope: true);
        Qwen4TextPathTests.WriteTinyMmproj(Path.Combine(_root, "mmproj-tiny-qwen4exp-f32.gguf"), Qwen4TextPathTests.TinyHidden);
        using InferenceEngine engine = new("cpu");
        ModelSpec spec = new() { Requested = path, Modality = Modality.Text, LocalPath = path };
        long mappedBefore = MmapHandle.LiveMappedBytes;

        await Answer(engine, spec);
        Assert.True(engine.Text.Unload(), "the first unload freed nothing");
        Assert.Equal(mappedBefore, MmapHandle.LiveMappedBytes);
        Counters warm = Counters.Read();

        await Answer(engine, spec);
        WeakReference model = ModelOf(engine);
        Counters loaded = Counters.Read();
        Assert.True(loaded.Mapped > warm.Mapped, "the loaded checkpoint is not counted as mapped, so the check below has no power");
        Assert.True(loaded.Native > warm.Native, "the loaded trunk holds no counted native buffers, so the check below has no power");
        Assert.True(engine.Text.Unload(), "the second unload freed nothing");
        Counters unloaded = Counters.Read();
        // Checked before this test collects anything: the unload's own collection must already have found the model unreachable.
        Assert.False(model.IsAlive, "the unloaded model's managed objects survived the unload's own collection");

        Assert.Equal(warm.Mapped, unloaded.Mapped);
        Assert.Equal(warm.Native, unloaded.Native);
        Assert.Equal(warm.HostCopies, unloaded.HostCopies);
    }

    /// <summary>The per-request free (<see cref="TextRequest.AlwaysFreeMemory"/>) gives the model back when its request returns: the trunk is
    /// already collected, and the counters are where they were before the request.</summary>
    [Fact]
    public async Task AlwaysFreeMemory_ReturnsTheModelWhenTheRequestEnds()
    {
        string path = Qwen4TextPathTests.WriteTokenizedTiny(_root);
        using InferenceEngine engine = new("cpu");
        ModelSpec spec = new() { Requested = path, Modality = Modality.Text, LocalPath = path };
        TextRequest request = Request([new TextMessage { Role = TextRole.User, Content = "hi" }], "always-free") with { AlwaysFreeMemory = true };
        await engine.Text.GenerateAsync(spec, request);
        Counters before = Counters.Read();
        WeakReference? model = null;
        // The load's own log line runs on the request's thread while the model is on the slot: the one moment a test can see it.
        Logs.SetLogger((_, message) =>
        {
            if (model is null && message.Contains("Loaded GGUF SSM model", StringComparison.Ordinal)) model = ModelOf(engine);
        });
        try
        {
            await engine.Text.GenerateAsync(spec, request);
        }
        finally
        {
            Logs.SetLogger((_, message) => Console.Error.WriteLine(message));
        }

        Assert.NotNull(model);
        Assert.False(model.IsAlive, "the per-request free left the model's managed objects alive after the request");
        Assert.Equal(before, Counters.Read());
    }

    /// <summary>A weak reference to the loaded trunk, taken in its own frame so this test holds no strong one.</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static WeakReference ModelOf(InferenceEngine engine) =>
        new(((TextService)engine.Text).SlotFor("cpu")?.SsmModel?.Model ?? throw new InvalidOperationException("no model is loaded on the cpu slot"));

    /// <summary>A turn, its retained follow-up on the same conversation key, and an image turn through the sidecar tower.</summary>
    private static async Task Answer(InferenceEngine engine, ModelSpec spec)
    {
        TextResult first = await engine.Text.GenerateAsync(spec, Request([new TextMessage { Role = TextRole.User, Content = "hi" }], "unload-text"));
        Assert.True(first.CompletionTokens >= 1, "the trunk produced no reply token");
        TextResult followUp = await engine.Text.GenerateAsync(spec, Request(
        [
            new TextMessage { Role = TextRole.User, Content = "hi" },
            new TextMessage { Role = TextRole.Assistant, Content = first.Text },
            new TextMessage { Role = TextRole.User, Content = "hi hi" },
        ], "unload-text"));
        Assert.True(followUp.CompletionTokens >= 1, "the follow-up produced no reply token");
        byte[] rgb = new byte[8 * 8 * 3];
        for (int i = 0; i < rgb.Length; i++) rgb[i] = (byte)(i * 37);
        TextResult image = await engine.Text.GenerateAsync(spec, Request(
            [new TextMessage { Role = TextRole.User, Content = "what is this?", Images = [new ImageData { Rgb = rgb, Width = 8, Height = 8 }] }],
            "unload-image"));
        Assert.True(image.CompletionTokens >= 1, "the image turn produced no reply token");
    }

    private static TextRequest Request(IReadOnlyList<TextMessage> messages, string key) => new()
    {
        Messages = messages,
        Device = "cpu",
        Temperature = 0,
        MaxTokens = 2,
        PrefixCacheKey = key,
    };

    private readonly record struct Counters(long Native, long Mapped, long HostCopies)
    {
        public static Counters Read() => new(NativeBuffer.LiveBytes, MmapHandle.LiveMappedBytes, StreamedWeightHostCopies.ProcessBytesHeld);
    }
}
