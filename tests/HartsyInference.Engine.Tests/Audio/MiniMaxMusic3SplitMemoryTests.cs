using HartsyInference.Core.Exceptions;
using HartsyInference.Engine.Audio;
using Xunit;

namespace HartsyInference.Engine.Tests.Audio;

public sealed class MiniMaxMusic3SplitMemoryTests
{
    [Fact]
    public void RefusesUnknownAndInsufficientMemoryBeforeUpload()
    {
        const long gib = 1L << 30;
        Assert.Throws<OutOfVramException>(() => MiniMaxMusic3MusicModel.VerifyDeviceBudget(0, 0, gib, "unknown"));
        Assert.Throws<OutOfVramException>(() => MiniMaxMusic3MusicModel.VerifyDeviceBudget(5 * gib, 12 * gib, 2 * gib, "secondary"));
        MiniMaxMusic3MusicModel.VerifyDeviceBudget(10 * gib, 12 * gib, 2 * gib, "secondary");
    }
}
