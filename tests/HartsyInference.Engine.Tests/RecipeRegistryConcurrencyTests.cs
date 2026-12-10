using HartsyInference.Engine.Recipes;
using HartsyInference.ModelAssets.Metadata;
using Xunit;

namespace HartsyInference.Engine.Tests;

/// <summary>The recipe registries are process-wide and test classes run in parallel: one class registers a fake family while another resolves
/// a real one. <c>Resolve</c> must never see a registration half done, and a registered recipe must be found once <c>Register</c> returns. Each
/// test runs resolvers on half the cores (leaving room for the test classes running beside it) while it registers recipes of unique names (they match nothing else, so the families other tests use are
/// unchanged).</summary>
public sealed class RecipeRegistryConcurrencyTests
{
    private const int Registrations = 400;

    [Fact]
    public void VideoResolveIsSafeWhileRecipesRegister() =>
        Stress(name => VideoRecipeRegistry.Register(new RaceVideo(name)), name => VideoRecipeRegistry.Resolve(name) is not null,
            () => VideoRecipeRegistry.Resolve("registry-race-none"));

    [Fact]
    public void ImageResolveIsSafeWhileRecipesRegister() =>
        Stress(name => RecipeRegistry.Register(new RaceImage(name)), name => RecipeRegistry.Resolve(name) is not null,
            () => RecipeRegistry.Resolve("registry-race-none"));

    [Fact]
    public void MusicResolveIsSafeWhileRecipesRegister() =>
        Stress(name => MusicRecipeRegistry.Register(new RaceMusic(name)), name => MusicRecipeRegistry.Resolve(name) is not null,
            () => MusicRecipeRegistry.Resolve("registry-race-none"));

    /// <summary>Registers <see cref="Registrations"/> recipes while resolvers on half the cores walk the whole registry (a family nobody registers);
    /// any exception a resolver meets fails the test, and every registered recipe must resolve afterwards.</summary>
    private static void Stress(Action<string> register, Func<string, bool> found, Action resolveMissing)
    {
        string prefix = $"registry-race-{Guid.NewGuid():N}-";
        using CancellationTokenSource stop = new();
        int threads = Math.Max(1, Environment.ProcessorCount / 2);
        using Barrier start = new(threads + 1);
        Task[] resolvers = [.. Enumerable.Range(0, threads).Select(_ => Task.Factory.StartNew(() =>
        {
            start.SignalAndWait();
            while (!stop.IsCancellationRequested)
            {
                resolveMissing();
            }
        }, TaskCreationOptions.LongRunning))];
        try
        {
            start.SignalAndWait();
            for (int i = 0; i < Registrations; i++)
            {
                register(prefix + i);
            }
        }
        finally
        {
            stop.Cancel();
        }
        Task.WaitAll(resolvers);
        Assert.All(Enumerable.Range(0, Registrations), i => Assert.True(found(prefix + i), $"{prefix}{i} is not resolvable after Register returned."));
    }

    private sealed class RaceVideo(string name) : IVideoRecipe
    {
        public string Name => name;

        public bool Matches(string familyId) => familyId == name;

        public IVideoRecipePipeline Construct(RecipeContext context) => throw new NotSupportedException();

        public VideoDefaults Defaults { get; } = new() { Steps = 20, CfgScale = 5f, Width = 512, Height = 512, Frames = 81, Fps = 16 };

        public VideoConstraints Constraints { get; } = new() { Frames = FrameGrid.StepPlusOne(4, FrameNormalization.SnapNearest) };

        public PromptProfile? Prompt => null;
    }

    private sealed class RaceImage(string name) : IArchitectureRecipe
    {
        public string Name => name;

        public bool Matches(string familyId) => familyId == name;

        public IRecipePipeline Construct(RecipeContext context) => throw new NotSupportedException();

        public ImageDefaults Defaults { get; } = new() { Steps = 20, CfgScale = 5f, Width = 512, Height = 512 };

        public PromptProfile? Prompt => null;
    }

    private sealed class RaceMusic(string name) : IMusicRecipe
    {
        public string Name => name;

        public bool Matches(string familyId) => familyId == name;

        public MusicDefaults Defaults { get; } = new() { Duration = 30 };

        public MusicConstraints Constraints { get; } = new();
    }
}
