using HartsyInference.Core.Exceptions;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Tests.Services;

public sealed class Mistral5WarmReuseTests
{
    [Fact]
    public void AddingAnImageToAWarmTextDecoderCanRequireMappedProjections()
    {
        // Nano header estimates for 4,097 positions, a 32-token chunk and a 56 × 28 image.
        const long widened = 17_226_046_964, mapped = 9_339_739_636, media = 3_441_308_672;
        MemoryPolicy policy = new() { RamLimit = "20GiB", RamReserve = "2GiB" };

        Assert.True(TextService.CanReuseMistral5(32, 4097, widened, 0, policy));
        Assert.False(TextService.CanReuseMistral5(36, 4097, widened, media, policy));
        Assert.True(TextService.CanReuseMistral5(36, 4097, mapped, media, policy));
    }

    [Fact]
    public void TighteningTheTextOnlyLimitRefusesReuseWithoutReplacingTheWarmDecoder()
    {
        MemoryPolicy policy = new() { RamLimit = "18GiB", RamReserve = "2GiB" };
        const long working = 16L << 30;

        Assert.True(TextService.CanReuseMistral5(32, 4097, working, 0, policy));
        Assert.Throws<HartsyInferenceException>(() =>
            TextService.CanReuseMistral5(32, 4097, working, 0, policy with { RamLimit = "15GiB" }));
    }

    [Fact]
    public void WarmImageNeedsLiveRoomForScratchAndMediaEvenWithoutAPolicyCap()
    {
        const long media = 512, scratch = 256;
        MemoryPolicy policy = new() { RamReserve = "128" };
        HostMemoryReading exact = new(null, 896, 768);

        Assert.True(TextService.CanReuseMistral5(32, 32, 2048, media, policy));
        Assert.True(TextService.FitsMistral5Host(exact, scratch + media, policy));
        Assert.False(TextService.FitsMistral5Host(exact with { AvailableBytes = 895 }, scratch + media, policy));
        Assert.False(TextService.FitsMistral5Host(exact with { AvailableCommitBytes = 767 }, scratch + media, policy));
        Assert.False(TextService.FitsMistral5Host(exact with { AnonymousRoomBytes = 895 }, scratch + media, policy));
        Assert.False(TextService.FitsMistral5Host(default, scratch + media, policy));
    }

    [Fact]
    public void WarmReplacementCountsTheResidentDecoderAgainstTheCapButNotAgainstFreeMemory()
    {
        TextDeviceSlot slot = new();
        TextRequest request = new() { Messages = [] };
        MemoryPolicy policy = new() { RamLimit = "1024", RamReserve = "128" };
        HostMemoryReading room = new(8192, 4096, 4096);
        try
        {
            Assert.True(slot.Lock.Wait(0));
            Assert.False(TextService.CanReleaseMistral5(slot, request, policy, room, 768, retained: 128));
            Assert.True(TextService.CanReleaseMistral5(slot, request, policy, room, 768, retained: 129));
            Assert.False(TextService.CanReleaseMistral5(slot, request, policy, room, 897, retained: 129));
            Assert.False(TextService.CanReleaseMistral5(slot, request, policy with { RamLimit = null }, room, 768, retained: 129));
            Assert.False(TextService.CanReleaseMistral5(slot, request, policy with { Retention = "keep" }, room, 768, retained: 129));
            slot.EnterLease();
            Assert.False(TextService.CanReleaseMistral5(slot, request, policy, room, 768, retained: 129));
            slot.ExitLease();
            slot.KeepUntilUnload = true;
            Assert.False(TextService.CanReleaseMistral5(slot, request, policy, room, 768, retained: 129));
        }
        finally
        {
            slot.Lock.Dispose();
        }
    }

    [Theory]
    [InlineData(24, 16, 20)] // Widened to widened.
    [InlineData(20, 16, 12)] // Widened to mapped.
    [InlineData(20, 9, 12)] // Mapped to mapped.
    public void GrowingImageContextReplacesOnlyAnIdleDecoderWhenOverlapWouldExceedTheLimit(int cap, long previous, long next)
    {
        TextDeviceSlot slot = new();
        TextRequest request = new() { Messages = [] };
        HostMemoryReading room = new(64L << 30, 48L << 30, 48L << 30);
        try
        {
            Assert.True(slot.Lock.Wait(0));
            MemoryPolicy policy = new() { RamLimit = $"{cap}GiB", RamReserve = "2GiB" };
            long retained = previous << 30, required = next << 30;
            Assert.False(TextService.CanReuseMistral5(4098, 4097, retained, 0, policy));
            Assert.True(TextService.ReleaseBeforeMistral5Load(slot, request, policy, room, required, retained, false));
            Assert.False(TextService.ReleaseBeforeMistral5Load(slot, request, policy, room, required, 0, false));
            Assert.Throws<HartsyInferenceException>(() =>
                TextService.ReleaseBeforeMistral5Load(slot, request, policy, room, required, retained, true));
            slot.EnterLease();
            Assert.Throws<HartsyInferenceException>(() =>
                TextService.ReleaseBeforeMistral5Load(slot, request, policy, room, required, retained, false));
            Assert.True(slot.HasLeases);
            slot.ExitLease();
        }
        finally
        {
            slot.Lock.Dispose();
        }
    }

    [Theory]
    [InlineData(23, true)]
    [InlineData(17, false)]
    public void LongerImageTurnCanKeepTheWarmDecoderUntilMappedLoadSucceeds(int freeGiB, bool widenedFitsHost)
    {
        // Nano at 4,097 positions, then 4,098 with a 56 × 28 image. Retained bytes exclude the old run scratch.
        const long retained = 16_991_146_992, widened = 20_667_366_328, mapped = 12_784_401_336;
        TextDeviceSlot slot = new();
        TextRequest request = new() { Messages = [], AlwaysFreeMemory = false };
        MemoryPolicy policy = new() { RamLimit = "30GiB", RamReserve = "2GiB" };
        HostMemoryReading room = new(64L << 30, (long)freeGiB << 30, 48L << 30);
        try
        {
            Assert.True(slot.Lock.Wait(0));
            Assert.Equal(widenedFitsHost, TextService.FitsMistral5Host(room, widened, policy));
            Assert.True(TextService.ShouldMapMistral5(slot, request, policy, room, widened, retained, growingImage: true, deployed: false));
            Assert.True(TextService.FitsMistral5Host(room, mapped, policy));
            Assert.False(TextService.FitsMistral5Host(room with { AvailableCommitBytes = mapped - 1 }, mapped, policy));
            Assert.False(TextService.ReleaseBeforeMistral5Load(slot, request, policy, room, mapped, retained, false));

            MemoryPolicy tight = policy with { RamLimit = "31923031975" }; // One byte short with both decoders and the reserve.
            Assert.Throws<HartsyInferenceException>(() =>
                TextService.ReleaseBeforeMistral5Load(slot, request, tight, room, mapped, retained, false));
        }
        finally
        {
            slot.Lock.Dispose();
        }
    }

    [Fact]
    public void OnlyAnIdleImageSlotThatCannotReleaseEarlyTriesMappingForOverlap()
    {
        TextDeviceSlot slot = new();
        TextRequest request = new() { Messages = [], AlwaysFreeMemory = false };
        MemoryPolicy policy = new() { RamLimit = "1024", RamReserve = "128" };
        HostMemoryReading room = new(4096, 2048, 2048);
        bool ShouldMap(TextRequest turn, MemoryPolicy limits, bool growingImage = true, bool deployed = false) =>
            TextService.ShouldMapMistral5(slot, turn, limits, room, 768, 129, growingImage, deployed);

        try
        {
            Assert.False(ShouldMap(request, policy));
            Assert.True(slot.Lock.Wait(0));
            Assert.True(ShouldMap(request, policy));
            Assert.False(ShouldMap(request, policy with { RamLimit = "1025" }));
            Assert.False(ShouldMap(request, policy with { Retention = "keep" }));
            Assert.False(ShouldMap(request, policy with { AllowFallback = false }));
            Assert.False(ShouldMap(request, policy, growingImage: false));
            Assert.False(ShouldMap(request, policy, deployed: true));
            Assert.False(ShouldMap(request with { AlwaysFreeMemory = null }, policy));
            Assert.False(ShouldMap(request with { AlwaysFreeMemory = true }, policy));
            slot.EnterLease();
            Assert.False(ShouldMap(request, policy));
            slot.ExitLease();
            slot.KeepUntilUnload = true;
            Assert.False(ShouldMap(request, policy));
        }
        finally
        {
            slot.Lock.Dispose();
        }
    }

    [Fact]
    public void MappedReplacementReclaimsOnlyAnIdleUnpinnedSlotWhenBothModelsCannotFit()
    {
        TextDeviceSlot slot = new();
        TextRequest request = new() { Messages = [] };
        MemoryPolicy policy = new() { RamReserve = "128" };
        HostMemoryReading room = new(4096, 895, 768);
        try
        {
            Assert.False(TextService.CanReleaseMistral5(slot, request, policy, room, 768));
            Assert.True(slot.Lock.Wait(0));
            Assert.True(TextService.CanReleaseMistral5(slot, request, policy, room, 768));
            Assert.False(TextService.CanReleaseMistral5(slot, request, policy, room with { AvailableBytes = 896 }, 768));
            Assert.False(TextService.CanReleaseMistral5(slot, request, policy, room with { TotalBytes = 895 }, 768));
            Assert.False(TextService.CanReleaseMistral5(slot, request, policy, default, 768));
            Assert.False(TextService.CanReleaseMistral5(slot, request, policy with { RamLimit = "895" }, room, 768));
            Assert.False(TextService.CanReleaseMistral5(slot, request, policy with { Retention = "keep" }, room, 768));
            Assert.False(TextService.CanReleaseMistral5(slot, request, policy with { AllowFallback = false }, room, 768));
            Assert.False(TextService.CanReleaseMistral5(slot, request with { AlwaysFreeMemory = false }, policy, room, 768));
            slot.EnterLease();
            Assert.False(TextService.CanReleaseMistral5(slot, request, policy, room, 768));
            slot.ExitLease();
            slot.KeepUntilUnload = true;
            Assert.False(TextService.CanReleaseMistral5(slot, request, policy, room, 768));
        }
        finally
        {
            slot.Lock.Dispose();
        }
    }

    [Fact]
    public void ReuseIncludesTheReserveAndAcceptsExactContextAndMemoryLimits()
    {
        MemoryPolicy policy = new() { RamLimit = "1024", RamReserve = "128" };

        Assert.True(TextService.CanReuseMistral5(32, 32, 768, 128, policy));
        Assert.False(TextService.CanReuseMistral5(32, 32, 768, 129, policy));
        Assert.False(TextService.CanReuseMistral5(33, 32, 768, 128, policy));
        Assert.True(TextService.CanReuseMistral5(32, 32, 768, 129, policy with { RamLimit = null }));
    }
}
