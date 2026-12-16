using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Recipes;
using Xunit;

namespace HartsyInference.Engine.Tests.Audio.Music;

/// <summary>What a loader built before it failed is freed, newest first; what the runner took over is left alone. And the loaders read one duration number.</summary>
public sealed class LoadScopeTests
{
    private sealed class Part(string name, List<string> log) : IDisposable
    {
        public void Dispose() => log.Add(name);
    }

    [Fact]
    public void AFailedLoadFreesEveryPartNewestFirstAndSkipsWhatIsNotDisposable()
    {
        List<string> log = [];

        Assert.Throws<InvalidOperationException>(() => LoadThatFails(log));

        Assert.Equal(["vae", "loader"], log);
    }

    private static void LoadThatFails(List<string> log)
    {
        using LoadScope scope = new();
        scope.Add(new Part("loader", log));
        scope.Add("not disposable");
        scope.Add(new Part("vae", log));
        throw new InvalidOperationException("a later part failed to load");
    }

    [Fact]
    public void ACommittedLoadFreesNothing()
    {
        List<string> log = [];

        using (LoadScope scope = new())
        {
            scope.Add(new Part("loader", log));
            scope.Commit();
        }

        Assert.Empty(log);
    }

    [Theory]
    [InlineData("musicgen", 30)]
    [InlineData("audiogen", 30)]
    [InlineData("acestep", 600)]
    [InlineData("yue", 300)]
    [InlineData("heartmula", 300)]
    public void ALoaderThatClampsReadsTheNumberTheRequestCheckEnforces(string family, double seconds)
    {
        Assert.Equal(seconds, MusicRecipeRegistry.MaxDurationSeconds(family));
        Assert.Equal(MusicRecipeRegistry.Resolve(family)!.Constraints.MaxDurationSeconds, MusicRecipeRegistry.MaxDurationSeconds(family));
    }

    [Fact]
    public void AFamilyWithNoLimitHasNoNumberToRead() =>
        Assert.Throws<InvalidOperationException>(() => MusicRecipeRegistry.MaxDurationSeconds("controlfoley"));
}
