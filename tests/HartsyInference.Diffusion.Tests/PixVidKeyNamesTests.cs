using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.ModelAssets.CheckpointConverters;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>PixVid's key names, and that no Wan layout the shared converter already reads is taken for them.</summary>
public sealed class PixVidKeyNamesTests
{
    private static readonly string[] _prefixes = ["", "model.diffusion_model.", "diffusion_model.", "transformer.", "model."];

    private static string[] Original =>
    [
        "patch_embedding.weight", "text_embedding.0.weight", "time_embedding.0.weight", "time_projection.1.weight",
        "head.head.weight", "head.modulation", "blocks.0.self_attn.q.weight", "blocks.0.self_attn.norm_q.weight",
        "blocks.0.cross_attn.k.weight", "blocks.0.ffn.0.weight", "blocks.0.norm3.weight", "blocks.0.modulation",
    ];

    /// <summary>One block and the shared layers of each Wan layout the converter reads, under the names their files use.</summary>
    public static TheoryData<string, string[]> WanLayouts => new()
    {
        { "original", Original },
        { "image-to-video", [.. Original, "img_emb.proj.0.weight", "img_emb.proj.1.weight", "blocks.0.cross_attn.k_img.weight"] },
        { "diffusers", ["patch_embedding.weight", "condition_embedder.time_proj.weight", "blocks.0.attn1.to_q.weight",
            "blocks.0.ffn.net.0.proj.weight", "proj_out.weight", "scale_shift_table"] },
        { "VACE", [.. Original, "vace_patch_embedding.weight", "vace_blocks.0.before_proj.weight", "vace_blocks.0.self_attn.q.weight"] },
        { "Animate", [.. Original, "pose_patch_embedding.weight", "motion_encoder.dec.direction.weight",
            "face_encoder.conv1_local.conv.weight", "face_adapter.fuser_blocks.0.linear1_kv.weight"] },
        { "S2V", [.. Original, "casual_audio_encoder.weights", "audio_injector.injector.0.q.weight", "frame_packer.proj.weight"] },
        { "Matrix-Game", [.. Original, "blocks.0.cam_injector_layer1.weight", "blocks.0.action_model.keyboard_embed.0.weight"] },
    };

    [Theory]
    [MemberData(nameof(WanLayouts))]
    public void NoWanLayoutIsTakenForPixVid(string layout, string[] keys)
    {
        foreach (string prefix in _prefixes)
            Assert.False(PixVidKeyNames.Matches(keys.Select(key => prefix + key)), $"{layout} under '{prefix}'");
    }

    /// <summary>The tiny checkpoint carries every released key name; they map onto exactly the names the transformer and the head load.</summary>
    [Fact]
    public void EveryReleasedKeyMapsToAnEngineName()
    {
        using PixVidReference reference = PixVidReference.Tiny();
        using TinyWanCheckpoint wan = new(inChannels: 3, patchHeight: 4, patchWidth: 4, withProjection: false);
        IEnumerable<string> keys = reference.Weights.Keys;

        Assert.Equal(wan.Weights.Keys.Order(), keys.Where(key => !key.StartsWith("pixel_head.") && !key.StartsWith("lift.")).Order());
        Assert.Equal(["lift.mean", "lift.scale", "lift.std"], keys.Where(key => key.StartsWith("lift.")).Order());
        string[] layers = ["bottleneck", "output", "up_blocks.0.conv", "up_blocks.0.transpose", "up_blocks.1.conv", "up_blocks.1.transpose"];
        Assert.Equal(layers.SelectMany(layer => new[] { $"pixel_head.{layer}.bias", $"pixel_head.{layer}.weight" }).Order(),
            keys.Where(key => key.StartsWith("pixel_head.")).Order());
        foreach (string prefix in _prefixes)
            Assert.Equal("blocks.17.attn2.to_out.0.bias", PixVidKeyNames.MapKey(prefix + "block_list.17.cross_attn.wo.bias"));
    }

    [Theory]
    [InlineData("block_list.0.self_attn.camera.weight")]
    [InlineData("block_list.0.self_attn.norm_v.weight")]
    [InlineData("block_list.0.self_attn.norm_q.bias")]
    [InlineData("block_list.0.cross_attn.norm_k.bias")]
    [InlineData("block_list.0.modulation_x.bias")]
    [InlineData("block_list.x.self_attn.wq.weight")]
    [InlineData("head.norm.weight")]
    [InlineData("head.up_list.0.extra.weight")]
    [InlineData("head.conv_list.weight")]
    [InlineData("head.bottleneck.scale")]
    [InlineData("lift.gamma")]
    [InlineData("w_camera.weight")]
    public void AKeyTheEngineDoesNotKnowIsRefused(string unknown)
    {
        using Tensor one = new(new TensorShape(1), DType.F32);
        Dictionary<string, Tensor> weights = new()
        {
            ["w_x.weight"] = one, ["block_list.0.self_attn.wq.weight"] = one, ["head.bottleneck.weight"] = one,
            [unknown] = one,
        };

        Assert.Contains(unknown, Assert.Throws<InvalidDataException>(() => WanVideoCheckpointConverter.Convert(weights)).Message);
    }

    /// <summary>A loader that does not know the pixel head must stop with the reason, not with a missing key.</summary>
    [Fact]
    public void ATransformerWithoutThePixelHeadRefusesTheCheckpoint()
    {
        using PixVidReference reference = PixVidReference.Tiny();
        using WanVideoTransformer transformer = new(reference.Config);

        NotSupportedException error = Assert.Throws<NotSupportedException>(() => transformer.LoadWeights(reference.Weights));
        Assert.Contains(nameof(Models.Heads.ConvPixelHead), error.Message);
    }
}
