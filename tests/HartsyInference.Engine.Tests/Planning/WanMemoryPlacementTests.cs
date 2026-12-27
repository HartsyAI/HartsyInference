using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Variants;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

public sealed class WanMemoryPlacementTests
{
    private static readonly PlacementConfig Components = new() { TextEncoderDevice = "cuda:1", VaeDevice = "cuda:2" };
    private static readonly PlacementConfig Context = new() { ContextParallelDevices = ["cuda:0", "cuda:1"] };
    private static readonly MemoryPolicy Split = new() { Mode = "split" };

    [Fact]
    public void DelegatedVariantsKeepTheirOwnExecutorCapabilities()
    {
        IVideoRecipe wan = new WanVideoRecipe();
        (ModelVariant Variant, IVideoRecipe Recipe)[] variants =
        [
            (WanVideoVariants.Vace, new WanVaceRecipe()),
            (WanVideoVariants.Animate, new WanAnimateRecipe()),
            (WanVideoVariants.Animate2, new WanAnimate2Recipe()),
            (WanVideoVariants.S2V, new WanS2VRecipe()),
            (WanVideoVariants.Bernini, new BerniniRecipe()),
        ];
        foreach ((ModelVariant variant, IVideoRecipe delegated) in variants)
        {
            MemoryCapabilities capabilities = wan.MemorySupportsFor(new ResolvedModelVariant("wan", variant, ModelVariantSource.Structure, "fixture"));
            Assert.Equal(delegated.MemorySupports, capabilities);
            Assert.Throws<NotSupportedException>(() => RecipeMemoryAdmission.ValidateSplit(Split, "cuda:0", Context, capabilities, false));
            if (variant == WanVideoVariants.Bernini) continue;
            Assert.False(capabilities.HasFlag(MemoryCapabilities.ComponentPlacement));
            Assert.True(WanVideoRecipe.EffectivePlacement(Components, capabilities, null, 81).IsSingle);
            Assert.Throws<NotSupportedException>(() => RecipeMemoryAdmission.ValidateSplit(
                new MemoryPolicy { SplitMode = "component" }, "cuda:0", Components, capabilities, false));
        }
    }

    [Theory]
    [InlineData("vace_patch_embedding.weight", 16, MemoryCapabilities.None)]
    [InlineData("pose_patch_embedding.weight", 16, MemoryCapabilities.BlockStreaming)]
    [InlineData("audio_injector.weight", 16, MemoryCapabilities.None)]
    [InlineData("blocks.0.cross_attn.k_img.weight", 36, MemoryCapabilities.ComponentPlacement)]
    [InlineData("blocks.0.self_attn.q.weight", 16, MemoryCapabilities.ComponentPlacement | MemoryCapabilities.BlockStreaming
        | MemoryCapabilities.ContextParallel | MemoryCapabilities.CfgParallel)]
    public void GenericWanHeaderAssignsTheRealPhaseOwners(string marker, int channels, MemoryCapabilities expected)
    {
        DirectoryInfo root = Directory.CreateTempSubdirectory("hartsy-wan-placement-");
        try
        {
            string path = Path.Combine(root.FullName, "wan.safetensors");
            using Tensor patch = new(new TensorShape([8, channels, 1, 2, 2]), DType.F32);
            using Tensor feature = new(new TensorShape(8, 8), DType.F32);
            SafeTensorsWriter.Save(path, new Dictionary<string, Tensor> { ["patch_embedding.weight"] = patch, [marker] = feature });
            ModelSpec spec = new() { Requested = WanVideoRecipe.Wan21_14BCompatClassId, Modality = Modality.Video, LocalPath = path };
            MemoryCapabilities actual = CheckpointMemoryProfile.For(spec).Capabilities;
            Assert.Equal(expected, actual);
            Func<MemoryComponent, bool> local = RecipeDevicePlan.OnPrimary(Components, actual, "cuda:0");
            Assert.True(local(MemoryComponent.Denoiser));
            Assert.Equal(!expected.HasFlag(MemoryCapabilities.ComponentPlacement), local(MemoryComponent.Vae));
            Assert.Equal(!expected.HasFlag(MemoryCapabilities.ComponentPlacement), local(MemoryComponent.TextEncoder));
        }
        finally
        {
            root.Delete(recursive: true);
        }
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ExpertSwapCannotSatisfyAForcedReplicaSplitButAllowsARealComponentSplit(bool context)
    {
        MemoryCapabilities capabilities = new WanVideoRecipe().MemorySupports;
        VideoRequest request = new() { Prompt = "", VideoSwapModel = "low.safetensors" };
        Assert.Equal(MemoryCapabilities.ComponentPlacement, WanVideoRecipe.ForExpertSwap(capabilities, request));
        PlacementConfig configured = context ? Context : new PlacementConfig { CfgParallelDevice = "cuda:1" };
        PlacementConfig normal = WanVideoRecipe.EffectivePlacement(configured, capabilities, null, 81);
        RecipeMemoryAdmission.ValidateSplit(Split, "cuda:0", normal, capabilities, false);
        PlacementConfig swapped = WanVideoRecipe.EffectivePlacement(configured, capabilities, request, 81);
        Assert.True(swapped.IsSingle);
        Assert.Throws<NotSupportedException>(() => RecipeMemoryAdmission.ValidateSplit(Split, "cuda:0", swapped, capabilities, false));
        PlacementConfig components = WanVideoRecipe.EffectivePlacement(configured with { VaeDevice = "cuda:2" }, capabilities, request, 81);
        Assert.Equal("cuda:2", components.VaeDevice);
        RecipeMemoryAdmission.ValidateSplit(Split, "cuda:0", components, capabilities, false);
        Assert.False(configured.IsSingle);
    }

    [Fact]
    public void ContextParallelismNeedsTwoLatentFrames()
    {
        MemoryCapabilities capabilities = new WanVideoRecipe().MemorySupports;
        Assert.True(WanVideoRecipe.EffectivePlacement(Context, capabilities, null, 1).IsSingle);
        Assert.True(WanVideoRecipe.EffectivePlacement(Context, capabilities, null, 81, stepCacheActive: true).IsSingle);
        Assert.False(WanVideoRecipe.EffectivePlacement(Context, capabilities, null, 5).IsSingle);
    }
}
