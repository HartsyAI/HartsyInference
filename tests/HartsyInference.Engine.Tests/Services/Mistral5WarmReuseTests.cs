using HartsyInference.Engine.Planning.Memory;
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
    public void ReuseIncludesTheReserveAndAcceptsExactContextAndMemoryLimits()
    {
        MemoryPolicy policy = new() { RamLimit = "1024", RamReserve = "128" };

        Assert.True(TextService.CanReuseMistral5(32, 32, 768, 128, policy));
        Assert.False(TextService.CanReuseMistral5(32, 32, 768, 129, policy));
        Assert.False(TextService.CanReuseMistral5(33, 32, 768, 128, policy));
        Assert.True(TextService.CanReuseMistral5(32, 32, 768, 129, policy with { RamLimit = null }));
    }
}
