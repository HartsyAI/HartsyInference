using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Image;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

/// <summary>Each physical device must fit its own simultaneous phases before any pipeline loads.</summary>
public sealed class RecipeDevicePlanTests
{
    private static readonly VramPolicy Policy = VramPolicy.For(VramTier.Auto);
    private static readonly MemoryEstimate Estimate = new()
    {
        Accuracy = MemoryEstimateAccuracy.Recipe,
        FamilyId = "component-fixture",
        Phases =
        [
            new MemoryPhase(MemoryComponent.TextEncoder, 90, 10, 0, false),
            new MemoryPhase(MemoryComponent.Denoiser, 70, 5, 20, true),
            new MemoryPhase(MemoryComponent.Vae, 50, 30, 0, false),
        ],
    };

    private static RecipeDevicePlan Components() => RecipeDevicePlan.Create(Estimate,
        new PlacementConfig { TextEncoderDevice = "cuda:61029", VaeDevice = "cuda:061029" },
        MemoryCapabilities.ComponentPlacement, "cuda:61028");

    [Theory]
    [InlineData(LeverState.On, 100)]
    [InlineData(LeverState.Off, 170)]
    public void SharedRolesHoldOnePeakPerPhysicalDevice(LeverState unload, long expected)
    {
        RecipeDevicePlan plan = Components();
        Assert.Equal(75, plan.Primary.PeakResidentBytes);
        VramPolicy policy = Policy with { PhaseUnload = unload };
        MemoryClaim claim = Assert.Single(plan.SecondaryClaims(policy, key => (key, 200), false));
        Assert.Equal("cuda:61029", claim.Resource);
        Assert.Equal(expected, claim.RequiredBytes);
        Assert.Equal(30, Assert.Single(plan.SecondaryClaims(policy, key => (key, 200), true)).RequiredBytes);
        Assert.Equal(5, RecipeDevicePlan.WorkingBytes(plan.Primary));
    }

    [Fact]
    public void SecondaryCannotHideAFullPrimaryAndPrimaryCannotCoverAnotherDevice()
    {
        RecipeDevicePlan plan = Components();
        using IBackend gpu = DispatchProxy.Create<IBackend, RecipeStreamingBudgetTests.TestDevice>();
        HostMemoryFit host = new()
        {
            Estimate = new HostMemoryEstimate { Declared = true, OwnedBytes = 0, MappedBytes = 0, Parts = [] },
            Verdict = HostMemoryVerdict.Fits,
            Reason = "ample",
        };
        void Preview(long primary, long? secondary) => RecipeMemoryAdmission.Preview(new HostMemoryReading(200, 200, 200),
            new HostMemoryDevice(true, primary, static _ => true, Policy, false), gpu, new(), host, plan.Primary,
            false, primary, plan.SecondaryClaims(Policy, key => (key, secondary), false));

        Assert.Contains("cuda:61028", Assert.Throws<OutOfVramException>(() => Preview(0, 1000)).Message);
        Assert.Contains("cuda:61029", Assert.Throws<OutOfVramException>(() => Preview(1000, 0)).Message);
        Assert.Contains("unknown", Assert.Throws<NotSupportedException>(() => Preview(1000, null)).Message);
        Preview(75, 200);
        using (MemoryReservation held = MemoryReservation.Acquire([new MemoryClaim("cuda:61029", 150, 200)]))
            Assert.Throws<OutOfVramException>(() => Preview(75, 200));
        Preview(75, 200);
        Assert.Equal(200, MemoryReservation.Available("cuda:61029", 200));
    }

    [Fact]
    public void ReplicasDoNotDivideWeightsAndDisabledRanksDoNotReserve()
    {
        PlacementConfig cfg = new() { CfgParallelDevice = "cuda:2" };
        RecipeDevicePlan plan = RecipeDevicePlan.Create(Estimate, cfg, MemoryCapabilities.CfgParallel, "cuda:0");
        Assert.Equal(75, Assert.Single(plan.Secondary).Value.PeakResidentBytes);
        Assert.Equal(3, plan.Primary.Phases.Count);
        PlacementConfig cp = new() { ContextParallelDevices = ["cuda:0", "cuda:1"] };
        plan = RecipeDevicePlan.Create(Estimate, cp, MemoryCapabilities.ContextParallel, "cuda:0");
        Assert.Single(plan.Secondary);
        PlacementConfig extra = cp with { ContextParallelDevices = ["cuda:0", "cuda:1", "cuda:2"] };
        Assert.Empty(RecipeDevicePlan.Create(Estimate, extra, MemoryCapabilities.ContextParallel, "cuda:0").Secondary);
        Assert.All(plan.Secondary.Values, replica => Assert.Equal(75, replica.PeakResidentBytes));
        Assert.Empty(RecipeDevicePlan.Create(Estimate, cp, MemoryCapabilities.ContextParallel, "cuda:1").Secondary);
        Assert.Empty(RecipeDevicePlan.Create(Estimate, cfg, MemoryCapabilities.None, "cuda:0").Secondary);
    }

    [Theory]
    [InlineData(LeverState.On)]
    [InlineData(LeverState.Off)]
    public void SdxlVaeSharesItsCardWithAResidentGuidanceReplica(LeverState unload)
    {
        PlacementConfig placement = new() { CfgParallelDevice = "cuda:61027", VaeDevice = "cuda:061027" };
        IArchitectureRecipe recipe = new SdxlRecipe();
        RecipeDevicePlan plan = RecipeDevicePlan.Create(Estimate, placement, recipe.MemorySupports, "cuda:0");
        VramPolicy policy = Policy with { PhaseUnload = unload };
        Assert.False(plan.Primary.RetainDenoiser);
        Assert.True(Assert.Single(plan.Secondary).Value.RetainDenoiser);
        // Each phase fits in 100 bytes alone. The 70-byte replica persists beside 50 + 30 for VAE.
        MemoryClaim claim = Assert.Single(plan.SecondaryClaims(policy, key => (key, 100), false));
        Assert.Equal(150, claim.RequiredBytes);
        Assert.Throws<OutOfVramException>(() => MemoryReservation.Acquire([claim]));
        Assert.Equal(30, Assert.Single(plan.SecondaryClaims(policy, key => (key, 100), true)).RequiredBytes);
        Assert.Equal(100, MemoryReservation.Available(claim.Resource, 100));
    }

    [Fact]
    public void OnlyComponentsThatExecuteOnCpuChargeTheirHostWorkspace()
    {
        PlacementConfig cpu = new() { VaeDevice = "cpu" };
        PlacementConfig gpu = new() { VaeDevice = "cuda:0" };
        const MemoryCapabilities canMove = MemoryCapabilities.ComponentPlacement;
        Assert.Equal(30, RecipeDevicePlan.CpuWorkingBytes(Estimate, cpu, canMove, false));
        Assert.Equal(0, RecipeDevicePlan.CpuWorkingBytes(Estimate, cpu, canMove | MemoryCapabilities.TextEncoderOnly, false));
        Assert.Equal(10, RecipeDevicePlan.CpuWorkingBytes(Estimate, gpu, canMove, true));
        Assert.Equal(30, RecipeDevicePlan.CpuWorkingBytes(Estimate, gpu, MemoryCapabilities.None, true));
    }

    [Fact]
    public void MeasuredUnetSizeAndItsWorkspaceDoNotPayTheSplitAllowanceTwice()
    {
        const long weight = 10_269_854_736;
        const long workspace = 1_090_519_040;
        const long usable = 10_342_957_056;
        const long free = 11_900_000_000;
        MemoryEstimate sdxl = Estimate with
        {
            FamilyId = "sdxl",
            Phases = [new MemoryPhase(MemoryComponent.Denoiser, weight, workspace, 0, false),
                new MemoryPhase(MemoryComponent.Vae, 334_615_452, 3840L << 20, 0, false)],
        };
        long capacity = RecipeMemoryAdmission.StagedCapacity(usable, new(), "cuda:61223", free, sdxl, Policy);
        Assert.Equal(usable + workspace, capacity);
        Assert.True(sdxl.PeakResidentBytes <= capacity);
        Assert.True((sdxl with { RetainDenoiser = true }).PeakResidentBytes > capacity);
        Assert.Equal(weight - 1, RecipeMemoryAdmission.StagedCapacity(usable, new(), "cuda:61223", weight - 1, sdxl, Policy));
        Assert.Equal(8L << 30, RecipeMemoryAdmission.StagedCapacity(usable, new() { VramLimit = "8GiB" }, "cuda:61223", free, sdxl, Policy));
    }

    [Fact]
    public void AShardedTransformerRetainsPrimaryWorkspaceAndUnshardedRoles()
    {
        RecipeDevicePlan plan = RecipeDevicePlan.Create(Estimate, PlacementConfig.Single, MemoryCapabilities.DitSharding, "cuda:0");
        Assert.Equal(170, plan.ForAdmission(true).PeakBytes(false, static _ => true));
        Assert.Equal(5, Components().ForAdmission(true).PeakResidentBytes);
        Assert.Equal(75, Components().ForAdmission(false).PeakResidentBytes);
    }
}
