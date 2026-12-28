using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Exceptions;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Tests.Services;

[Collection(HostMemoryCountersCollection.Name)]
public sealed class Ling33FlashTextPathTests
{
    private const long Room = 16L << 30;
    private const long Headroom = 4L << 30;
    // 5.25 GiB of dense, expert, conversion and activation windows, plus KDA and MLA state at 2048 positions.
    private const long WorkingSet = (5L << 30) + (1L << 28) + 344_162_304;

    [Fact]
    public void StreamingRequiresBothPhysicalRoomAndAnOperatorBudget()
    {
        const long small = 1L << 30;
        Assert.Throws<HartsyInferenceException>(() => Ling33FlashHostPlanner.Plan(small, Room));
        Assert.Throws<HartsyInferenceException>(() => Ling33FlashHostPlanner.Plan(Room, small));
        Assert.Throws<HartsyInferenceException>(() => Ling33FlashHostPlanner.Plan(Room, null));
        Assert.Equal(MemoryFitVerdict.Streamed, Ling33FlashHostPlanner.Plan(Room, Room).Verdict);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void EvenALargeHostStreamsAndOnlyClaimsPrivateBytes(bool cached)
    {
        const long large = 1L << 40;
        HostMemoryReading Probe() => new(large, large, WorkingSet);
        StreamedTextMemory.Admission admission = Ling33FlashHostPlanner.Memory.Assess(large, new MemoryPolicy(), Probe, default, cached);
        Assert.Equal(MemoryFitVerdict.Streamed, admission.RequireFit().Verdict);
        Assert.Equal(566_681_940_319L, admission.Plan.MappedBytes);
        Assert.Equal(WorkingSet, admission.Plan.WorkingSetBytes);
        Assert.Equal(cached, admission.Load.Cached);
        Assert.Equal(Headroom, admission.Load.ReserveBytes);
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
        using (admission.Acquire(Probe, default))
            Assert.Equal((WorkingSet, WorkingSet), MemoryReservation.PendingHost());
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }

    [Fact]
    public void ACompetingClaimCanBlockTheLastByteBeforeAcquisition()
    {
        HostMemoryReading Probe() => new(Room, WorkingSet + Headroom, WorkingSet);
        StreamedTextMemory.Admission forecast = Ling33FlashHostPlanner.Memory.Assess(Room, new MemoryPolicy(), Probe, default, cached: false);
        Assert.Equal(MemoryFitVerdict.Streamed, forecast.Plan.Verdict);
        using (MemoryReservation other = MemoryReservation.Acquire([new MemoryClaim("commit", 1, WorkingSet)]))
        {
            Assert.Throws<OutOfHostMemoryException>(() => forecast.Acquire(Probe, default));
            Assert.Equal((0L, 1L), MemoryReservation.PendingHost());
            StreamedTextMemory.Admission blocked = Ling33FlashHostPlanner.Memory.Assess(Room, new MemoryPolicy(), Probe, default, cached: false);
            Assert.True(blocked.Load.BlockedByReservation);
            Assert.Equal(MemoryFitVerdict.Infeasible, blocked.Plan.Verdict);
            Assert.Equal(1, blocked.Load.PendingCommitBytes);
        }
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }

    [Fact]
    public void ContextIncludesTheSparePositionAndUsesTheActualForcedCount()
    {
        TextRequest request = Prompt() with { Messages = [], RawTokenIds = [1], MaxTokens = 2046, PrefixCacheCapacityHint = 2048 };
        StreamedTextContext context = Ling33FlashHostPlanner.Context;
        context.Validate(new MemoryPolicy(), request);
        context.Validate(new MemoryPolicy(), request with { ForcedTokenIds = [1], MaxTokens = int.MaxValue });
        Assert.Throws<NotSupportedException>(() => context.Validate(new MemoryPolicy(), request with { MaxTokens = 2047 }));
    }

    private static TextRequest Prompt() => new()
    {
        Messages = [new TextMessage { Role = TextRole.User, Content = "Hello" }],
        Device = "cpu", MaxTokens = 1, Temperature = 0,
    };

    [Theory]
    [InlineData("raw", "2048")]
    [InlineData("forced", "2048")]
    [InlineData("hint", "2048")]
    [InlineData("image", "text")]
    [InlineData("video", "video")]
    [InlineData("tools", "tool")]
    [InlineData("storage", "storage")]
    [InlineData("cpu", "CPU")]
    [InlineData("fallback", "CPU")]
    public async Task UnsupportedWorkIsRefusedByBothPathsBeforeReadingWeights(string scenario, string reason)
    {
        // A slot named after a GPU must not silently fall back to the CPU when the request forbids that.
        string device = scenario is "cpu" or "fallback" ? "vulkan:0" : "cpu";
        using Fixture fixture = new(Room, device);
        ImageData image = new() { Width = 8, Height = 8, Rgb = new byte[192] };
        TextRequest prompt = Prompt() with { Device = device };
        TextMessage message = prompt.Messages[0];
        TextRequest request = scenario switch
        {
            "raw" => prompt with { Messages = [], RawTokenIds = new int[2047] },
            "forced" => prompt with { Messages = [], RawTokenIds = [1], ForcedTokenIds = new int[2047] },
            "hint" => prompt with { PrefixCacheCapacityHint = 2049 },
            "image" => prompt with { Messages = [message with { Images = [image] }] },
            "video" => prompt with { Messages = [message with { VideoFrames = [new TimedImage { Image = image, TimestampSeconds = 0 }] }] },
            "tools" => prompt with { Tools = [new ToolDefinition { Name = "example" }] },
            "storage" => prompt with { Memory = new MemoryPolicy { StorageOffload = "off" } },
            "cpu" => prompt with { Memory = new MemoryPolicy { CpuCompute = "off" } },
            "fallback" => prompt with { Memory = new MemoryPolicy { CpuFallback = "off" } },
            _ => throw new ArgumentOutOfRangeException(nameof(scenario)),
        };
        NotSupportedException preview = await Assert.ThrowsAsync<NotSupportedException>(() => fixture.Preview(request));
        Assert.Contains(reason, preview.Message, StringComparison.OrdinalIgnoreCase);
        NotSupportedException load = await Assert.ThrowsAsync<NotSupportedException>(() => fixture.Generate(request));
        Assert.Equal(preview.Message, load.Message);
        fixture.AssertPreserved();
    }

    [Theory]
    [InlineData("zero", MemoryFitVerdict.Infeasible)]
    [InlineData("unknown", MemoryFitVerdict.Unknown)]
    [InlineData("commit", MemoryFitVerdict.Infeasible)]
    [InlineData("limit", MemoryFitVerdict.Infeasible)]
    [InlineData("reserve", MemoryFitVerdict.Infeasible)]
    public async Task ForecastAndLoadAgreeBeforeReleaseVerification(string resource, MemoryFitVerdict verdict)
    {
        using Fixture fixture = new(Room);
        long? available = resource switch { "zero" => 0, "unknown" => null, _ => WorkingSet + Headroom };
        fixture.Engine.HostMemoryProbe = () => new HostMemoryReading(Room, available, resource == "commit" ? WorkingSet - 1 : WorkingSet);
        TextRequest request = Prompt() with
        {
            Memory = resource switch
            {
                "limit" => new MemoryPolicy { RamLimit = FormattableString.Invariant($"{WorkingSet + Headroom - 1}") },
                "reserve" => new MemoryPolicy { RamReserve = "5GiB" },
                _ => null,
            },
        };
        MemoryFit fit = await fixture.Preview(request);
        Assert.Equal(verdict, fit.Verdict);
        Assert.Equal(WorkingSet, fit.Host!.Load!.RequiredBytes);
        Assert.Equal(WorkingSet, fit.Host.Load.CommitBytes);
        Assert.Equal(resource == "reserve" ? 5L << 30 : Headroom, fit.Host.Load.ReserveBytes);
        Exception error = verdict == MemoryFitVerdict.Unknown
            ? await Assert.ThrowsAsync<NotSupportedException>(() => fixture.Generate(request))
            : await Assert.ThrowsAsync<HartsyInferenceException>(() => fixture.Generate(request));
        Assert.Contains(fit.Reason, error.Message);
        fixture.AssertPreserved();
    }

    [Theory]
    [InlineData(null, "disabled")]
    [InlineData(1L, "memory")]
    public async Task RefusedLoadLeavesTheExistingSlotIntact(long? budget, string reason)
    {
        using Fixture fixture = new(budget);
        TextRequest request = Prompt();
        if (budget is null)
        {
            HartsyInferenceException disabled = await Assert.ThrowsAsync<HartsyInferenceException>(() => fixture.Preview(request));
            Assert.Contains(reason, disabled.Message, StringComparison.OrdinalIgnoreCase);
        }
        else
            Assert.Equal(MemoryFitVerdict.Infeasible, (await fixture.Preview(request)).Verdict);
        HartsyInferenceException ex = await Assert.ThrowsAsync<HartsyInferenceException>(() => fixture.Generate(request));
        Assert.Contains(reason, ex.Message, StringComparison.OrdinalIgnoreCase);
        fixture.AssertPreserved();
    }

    [Fact]
    public async Task InvalidReleaseUnwindsTheReservationWithoutEviction()
    {
        using Fixture fixture = new(Room);
        HartsyInferenceException pin = Assert.Throws<HartsyInferenceException>(() => Ling33FlashHostPlanner.RequireRelease(fixture.Model.LocalPath!));
        HartsyInferenceException preview = await Assert.ThrowsAsync<HartsyInferenceException>(() => fixture.Preview(Prompt()));
        Assert.Equal(pin.Message, preview.Message);
        fixture.AssertPreserved();
        HartsyInferenceException load = await Assert.ThrowsAsync<HartsyInferenceException>(() => fixture.Generate(Prompt()));
        Assert.Equal(pin.Message, load.Message);
        fixture.AssertPreserved();
    }

    // Enough to route to Ling. No tokenizer or real shard can be opened if admission runs in the wrong order.
    private sealed class Fixture : IDisposable
    {
        private readonly DirectoryInfo _root = Directory.CreateTempSubdirectory();
        private readonly TextDeviceSlot _slot;
        private readonly CpuBackend _previous = new();
        internal InferenceEngine Engine { get; }
        internal ModelSpec Model { get; }

        internal Fixture(long? budget, string device = "cpu")
        {
            File.WriteAllText(Path.Combine(_root.FullName, "config.json"), """{"model_type":"bailing_moe_v3_vl"}""");
            File.WriteAllText(Path.Combine(_root.FullName, "model.safetensors.index.json"), "{}");
            Engine = new InferenceEngine("cpu", new EngineOptions { Ling33FlashStreamingBudgetBytes = budget });
            Engine.HostMemoryProbe = () => new HostMemoryReading(Room, Room, Room);
            _slot = ((TextService)Engine.Text).EnsureSlot(device);
            _slot.Backend = _previous;
            _slot.LoadedPath = "previous";
            Model = new ModelSpec { Requested = _root.FullName, Modality = Modality.Text, LocalPath = _root.FullName };
        }

        internal Task<MemoryFit> Preview(TextRequest request) => Engine.MemoryEstimation.AssessAsync(Model, new(1, 1) { Text = request });
        internal Task Generate(TextRequest request) => Engine.Text.GenerateAsync(Model, request);

        internal void AssertPreserved()
        {
            Assert.Same(_previous, _slot.Backend);
            Assert.Equal("previous", _slot.LoadedPath);
            Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
        }

        public void Dispose()
        {
            Engine.Dispose();
            _root.Delete(recursive: true);
        }
    }
}
