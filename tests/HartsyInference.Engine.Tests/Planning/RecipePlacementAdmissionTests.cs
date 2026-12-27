using HartsyInference.Core.Backends;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Cuda;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

/// <summary>Recipe placement checks must agree with the device roles used at construction.</summary>
public sealed class RecipePlacementAdmissionTests
{
    private static readonly MemoryPolicy Split = new() { Mode = "split" };
    private static readonly MemoryPolicy Layers = new() { SplitMode = "layer" };
    private static readonly MemoryPolicy Components = new() { SplitMode = "component" };
    private const string Primary = "cuda:0";

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void TextOnlyLayerAndTensorRanksCannotChangeRecipeAdmission(int degree)
    {
        PlacementConfig engine = new()
        {
            ShardDevices = [Primary, "cuda:1"],
            ShardRatios = degree == 1 ? [1f, 2f] : null,
            TensorParallelDegree = degree,
        };
        MemoryPolicy single = new() { Devices = [Primary], MultiGpu = "off", VramLimit = "4GiB" };
        Assert.True(RecipeMemoryAdmission.ForRecipe(engine).IsSingle);
        RecipeMemoryAdmission.ValidatePlacement(single, Primary, engine);
        Assert.Throws<NotSupportedException>(() => RecipeMemoryAdmission.ValidatePlacement(Split, Primary, engine));
        Assert.Throws<NotSupportedException>(() => RecipeMemoryAdmission.ValidatePlacement(Layers, Primary, engine));
        // The engine-wide placement remains intact for text requests.
        Assert.Equal(2, engine.ShardDevices.Count);
        Assert.Throws<ArgumentException>(() => MemoryDevices.ValidatePlacement(single, Primary, engine));
    }

    [Fact]
    public void ActiveComponentAndDitDevicesStillEnforceTheAllowlistAndBudget()
    {
        PlacementConfig engine = new() { ShardDevices = [Primary, "cuda:1"] };
        PlacementConfig component = engine with { VaeDevice = "cuda:2" };
        MemoryPolicy allowed = new() { Devices = [Primary, "cuda:2"] };
        Assert.False(RecipeMemoryAdmission.ForRecipe(component).IsSingle);
        RecipeMemoryAdmission.ValidatePlacement(allowed, Primary, component);
        Assert.Throws<ArgumentException>(() => RecipeMemoryAdmission.ValidatePlacement(allowed, Primary, engine with { EnableDitSharding = true }));
        Assert.Throws<ArgumentException>(() => RecipeMemoryAdmission.ValidatePlacement(allowed with { MultiGpu = "off" }, Primary, component));
        Assert.Throws<NotSupportedException>(() => RecipeMemoryAdmission.ValidatePlacement(allowed with { VramReserve = "1GiB" }, Primary, component));
    }

    [Fact]
    public void OtherRolesCannotSatisfyAnExplicitComponentOrLayerRequest()
    {
        PlacementConfig cfg = new() { CfgParallelDevice = "cuda:1", TextEncoderDevice = "cuda", VaeDevice = "cpu" };
        Assert.Throws<NotSupportedException>(() => RecipeMemoryAdmission.ValidatePlacement(Components, Primary, cfg));
        Assert.Throws<NotSupportedException>(() => RecipeMemoryAdmission.ValidatePlacement(Components, Primary,
            cfg with { TextEncoderDevice = "cuda:2" }, MemoryCapabilities.None));
        PlacementConfig dit = new() { EnableDitSharding = true, ShardDevices = ["cuda:1", "cuda"], VaeDevice = "cuda:2" };
        Assert.Throws<NotSupportedException>(() => RecipeMemoryAdmission.ValidatePlacement(Layers, Primary, dit, MemoryCapabilities.DitSharding));
    }

    [Theory]
    [InlineData("cuda", "cuda:0")]
    [InlineData("cuda:00", "cuda:0")]
    [InlineData("cuda:2", "cuda:2")]
    [InlineData("vulkan:2", "vulkan:2")]
    public void PrimaryAliasesKeepSingleDeviceLimits(string alias, string primary)
    {
        PlacementConfig config = new() { VaeDevice = alias, TextEncoderDevice = alias, CfgParallelDevice = primary };
        MemoryPolicy memory = new() { VramLimit = "4GiB", VramReserve = "512MiB" };
        Assert.True(RecipeMemoryAdmission.ValidatePlacement(memory, primary, config).IsSingle);
        Assert.True(RecipeMemoryAdmission.EffectivePlacement(config, primary, primary, false).IsSingle);
        Assert.Throws<NotSupportedException>(() => RecipeMemoryAdmission.ValidatePlacement(Components, primary, config));
    }

    [Fact]
    public void ComponentSplitRequiresAnExecutorForTheSelectedRole()
    {
        PlacementConfig vae = new() { VaeDevice = "cuda:1" };
        PlacementConfig encoder = new() { TextEncoderDevice = "cuda:1" };
        IArchitectureRecipe flux3 = new Flux3Recipe();
        Assert.Throws<NotSupportedException>(() => RecipeMemoryAdmission.ValidatePlacement(Components, Primary, vae, flux3.MemorySupports));
        IArchitectureRecipe sd15 = new Sd15Recipe();
        Assert.Throws<NotSupportedException>(() => RecipeMemoryAdmission.ValidatePlacement(Components, Primary, vae, sd15.MemorySupports));
        Assert.Throws<NotSupportedException>(() => RecipeMemoryAdmission.ValidatePlacement(Split, Primary, encoder, sd15.MemorySupports));
        foreach (IArchitectureRecipe recipe in new IArchitectureRecipe[] { new SdxlRecipe(), new MiniMaxH3ImageRecipe(), new MossImageRecipe() })
        {
            RecipeMemoryAdmission.ValidatePlacement(Components, Primary, vae, recipe.MemorySupports);
            RecipeMemoryAdmission.ValidatePlacement(Components, Primary, encoder, recipe.MemorySupports);
        }
        MemoryCapabilities[] partial = [new MingImageRecipe().MemorySupports, new PixVidRecipe().MemorySupports,
            new FastFramesRecipe().MemorySupports];
        foreach (MemoryCapabilities capabilities in partial)
        {
            RecipeMemoryAdmission.ValidatePlacement(Components, Primary, encoder, capabilities);
            Assert.Throws<NotSupportedException>(() => RecipeMemoryAdmission.ValidatePlacement(Split, Primary, vae, capabilities));
            PlacementConfig both = encoder with { VaeDevice = "cuda:1" };
            NotSupportedException error = Assert.Throws<NotSupportedException>(() =>
                RecipeMemoryAdmission.ValidatePlacement(Components, Primary, both, capabilities));
            Assert.Contains("VAE", error.Message);
            Func<MemoryComponent, bool> primary = RecipeDevicePlan.OnPrimary(both, capabilities, Primary);
            Assert.True(primary(MemoryComponent.Vae));
            Assert.False(primary(MemoryComponent.TextEncoder));
        }
    }

    [Fact]
    public void ControlNetUsesThePrimaryForwardAndCannotReuseTheShardedEntry()
    {
        PlacementConfig split = new() { EnableDitSharding = true, ShardDevices = [Primary, "cuda:1"] };
        ImageRequest request = new()
        {
            Prompt = "control",
            ControlNets = [new ControlNetConditioning { Model = "test", Image = new() { Width = 1, Height = 1, Rgb = [0, 0, 0] } }],
        };
        foreach (IArchitectureRecipe recipe in new IArchitectureRecipe[] { new QwenImageRecipe(), new Flux1Recipe() })
        {
            PlacementConfig actual = RecipeMemoryAdmission.ForImage(split, recipe, request);
            Assert.True(actual.IsSingle);
            Assert.NotEqual(split.CacheKey(), actual.CacheKey());
            Assert.Throws<NotSupportedException>(() =>
                RecipeMemoryAdmission.ValidateSplit(Layers, Primary, actual, recipe.MemorySupports, false));
            Assert.Same(split, RecipeMemoryAdmission.ForImage(split, recipe, request with { ControlNets = null }));
        }
    }

    [Fact]
    public void LayerSplitRequiresBothAShardBackendAndRecipeSupport()
    {
        PlacementConfig dit = new() { EnableDitSharding = true, ShardDevices = [Primary, "cuda:1"] };
        Assert.Same(dit, RecipeMemoryAdmission.ForRecipe(dit));
        RecipeMemoryAdmission.ValidatePlacement(Layers, Primary, dit, MemoryCapabilities.DitSharding);
        RecipeMemoryAdmission.ValidatePlacement(new(), Primary, dit, MemoryCapabilities.None);
        Assert.Throws<NotSupportedException>(() => RecipeMemoryAdmission.ValidatePlacement(Layers, Primary, dit, MemoryCapabilities.BlockStreaming));
        Assert.Throws<NotSupportedException>(() => RecipeMemoryAdmission.ValidatePlacement(Split, Primary, dit, MemoryCapabilities.None));
    }

    [Fact]
    public void OnlyRunnableCfgAndContextRanksCountTowardAForcedSplit()
    {
        PlacementConfig cfg = new() { CfgParallelDevice = "cuda:1" };
        RecipeMemoryAdmission.ValidatePlacement(Split, Primary, cfg, MemoryCapabilities.CfgParallel);
        Assert.Throws<NotSupportedException>(() => RecipeMemoryAdmission.ValidatePlacement(Split, Primary, cfg, MemoryCapabilities.ContextParallel));
        PlacementConfig ranks = new() { ContextParallelDevices = ["cuda", "cuda:1"] };
        RecipeMemoryAdmission.ValidatePlacement(Split, Primary, ranks, MemoryCapabilities.ContextParallel);
        Assert.Throws<NotSupportedException>(() => RecipeMemoryAdmission.ValidatePlacement(Split, Primary,
            ranks with { ContextParallelDevices = [Primary, "cuda:1", "cuda:2"] }, MemoryCapabilities.ContextParallel));
        Assert.Throws<NotSupportedException>(() => RecipeMemoryAdmission.ValidatePlacement(Split, Primary, ranks, MemoryCapabilities.CfgParallel));
        Assert.Throws<NotSupportedException>(() => RecipeMemoryAdmission.ValidatePlacement(Split, Primary,
            ranks with { ContextParallelDevices = ["cuda:1", Primary] }, MemoryCapabilities.ContextParallel));
        Assert.Throws<NotSupportedException>(() => RecipeMemoryAdmission.ValidatePlacement(Split, Primary,
            ranks with { ContextParallelDevices = [Primary, "cuda:1", "cuda"] }, MemoryCapabilities.ContextParallel));
    }

    [Fact]
    public void RestrictedRecipesNeverTreatABareRankedSecondaryAsOrdinalZero()
    {
        MemoryPolicy restricted = new() { Devices = [Primary, "vulkan:0"] };
        PlacementConfig[] placements =
        [
            new() { VaeDevice = "vulkan" },
            new() { TextEncoderDevice = "Vulkan" },
            new() { CfgParallelDevice = "vulkan" },
            new() { EnableDitSharding = true, ShardDevices = [Primary, "vulkan"] },
            new() { ContextParallelDevices = [Primary, "vulkan"] },
        ];
        foreach (PlacementConfig placement in placements)
        {
            ArgumentException denied = Assert.Throws<ArgumentException>(() =>
                RecipeMemoryAdmission.ValidatePlacement(restricted, Primary, placement));
            Assert.Contains("explicit permitted ordinal", denied.Message);
            Assert.Same(placement, RecipeMemoryAdmission.ValidatePlacement(new(), Primary, placement));
        }
        RecipeMemoryAdmission.ValidatePlacement(restricted, Primary, new() { VaeDevice = "vulkan:0" });
        Assert.Throws<ArgumentException>(() => RecipeMemoryAdmission.ValidatePlacement(
            restricted, Primary, new() { VaeDevice = "vulkan:1" }));
        Assert.True(RecipeMemoryAdmission.ValidatePlacement(
            restricted, Primary, new() { ShardDevices = [Primary, "vulkan"] }).IsSingle);
    }

    [Fact]
    public void RestrictedVulkanAliasesKeepTheIdentityUsedByTheEngine()
    {
        PlacementConfig component = new() { VaeDevice = "vulkan" };
        PlacementConfig alias = RecipeMemoryAdmission.ValidatePlacement(
            new() { Devices = ["vulkan:3"], MultiGpu = "off" }, "vulkan:3", component, engineSelector: "vulkan");
        Assert.True(alias.IsSingle);
        PlacementConfig pinned = RecipeMemoryAdmission.ValidatePlacement(
            new() { Devices = [Primary, "vulkan:0"] }, Primary, component, engineSelector: Primary, pinSecondaries: true);
        Assert.Equal("vulkan:0", pinned.VaeDevice);
    }

    [Fact]
    public void RankedVulkanComponentsUseTheActualPrimaryOrdinal()
    {
        const string ranked = "vulkan:61329";
        PlacementConfig placement = new() { TextEncoderDevice = ranked, VaeDevice = "vulkan:0" };
        Func<MemoryComponent, bool> onPrimary = RecipeDevicePlan.OnPrimary(placement, MemoryCapabilities.ComponentPlacement, ranked);
        Assert.True(onPrimary(MemoryComponent.TextEncoder));
        Assert.False(onPrimary(MemoryComponent.Vae));
        Assert.True(RecipeDevicePlan.OnPrimary(placement, MemoryCapabilities.None, ranked)(MemoryComponent.Vae));
        Assert.False(RecipeMemoryAdmission.IsOtherDevice(ranked, "vulkan"));
        Assert.False(RecipeMemoryAdmission.IsOtherDevice(Primary, "cuda"));
    }

    [Fact]
    public void ShardsContributeOnlyLiveUnreservedHeadroomOncePerEffectiveGpu()
    {
        PlacementConfig placement = new()
        {
            EnableDitSharding = true,
            ShardDevices = ["cuda:61033", "cuda:61034", "cuda", "cuda:061034", "cuda:61035"],
        };
        long reserve = PlacementPlanner.PerDeviceReserveBytes;
        List<int> queried = [];
        GpuTopologyInfo? Probe(int ordinal)
        {
            queried.Add(ordinal);
            return new GpuTopologyInfo(ordinal, "fixture", reserve + 1000, reserve + 100, 8, 0, 1)
            {
                PhysicalFreeBytes = ordinal == 61034 ? reserve + 70 : null,
            };
        }
        using MemoryReservation held = MemoryReservation.Acquire([new MemoryClaim("cuda:61034", 20, 70)]);
        Assert.Equal(50L, MemoryEstimationService.PooledShardBytes(placement, Primary, false, Probe));
        Assert.Equal(61034, Assert.Single(queried));
        queried.Clear();
        Assert.Equal(150L, MemoryEstimationService.PooledShardBytes(placement, Primary, true, Probe));
        Assert.Equal(new[] { 61034, 61035 }, queried);
        Assert.Throws<NotSupportedException>(() => RecipeMemoryAdmission.ValidatePlacement(
            new() { VramLimit = "4GiB" }, Primary, placement, MemoryCapabilities.DitSharding));
    }

    [Fact]
    public void UnusedThirdStageCannotSatisfyTwoStageSplitAndMissingTelemetryIsNotZero()
    {
        PlacementConfig placement = new() { EnableDitSharding = true, ShardDevices = [Primary, "cuda", "cuda:61036"] };
        Assert.Throws<NotSupportedException>(() => RecipeMemoryAdmission.ValidatePlacement(
            Layers, Primary, placement, MemoryCapabilities.DitSharding, nWay: false));
        RecipeMemoryAdmission.ValidatePlacement(Layers, Primary, placement, MemoryCapabilities.DitSharding, nWay: true);
        Assert.Equal(0L, MemoryEstimationService.PooledShardBytes(placement, Primary, false, _ => throw new InvalidOperationException()));
        Assert.Null(MemoryEstimationService.PooledShardBytes(placement, Primary, true, _ => null));
        Assert.Equal(0L, MemoryEstimationService.PooledShardBytes(placement, Primary, true,
            ordinal => new GpuTopologyInfo(ordinal, "full", 8L << 30, 0, 8, 0, 1)));
    }

    [Theory]
    [InlineData(LeverState.On)]
    [InlineData(LeverState.Off)]
    public void BlockShardingCannotMoveThePrimaryActivationToAPooledDevice(LeverState unload)
    {
        MemoryFit Forecast(long activation)
        {
            MemoryEstimate estimate = new()
            {
                FamilyId = "blocks", Accuracy = MemoryEstimateAccuracy.Recipe,
                Phases = [new MemoryPhase(MemoryComponent.Denoiser, 80, activation, 25, Streamable: true)],
            };
            VramPolicy policy = VramPolicy.For(VramTier.Auto) with { PhaseUnload = unload };
            return MemoryFitJudge.Judge(estimate, policy, true, 50, 150, static _ => true);
        }
        MemoryFit failed = Forecast(51);
        Assert.Equal(MemoryFitVerdict.Infeasible, failed.Verdict);
        Assert.Contains("primary GPU", failed.Reason);
        MemoryFit fits = Forecast(30);
        Assert.Equal(MemoryFitVerdict.Resident, fits.Verdict);
        Assert.Contains("separate fit check", fits.Reason);
    }
}
