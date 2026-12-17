using System.Text;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Planning;
using HartsyInference.ModelAssets.Quant;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.Engine.Tests;

/// <summary>The planner accepts the Comfy-Org <c>minimax_h3_fl2va_pruned_w6a8</c> DiT: its header, laid out as the published file's
/// (every block linear and the video head <c>w6a8_int8</c> group 32 with <c>s_rel</c>/<c>s_channel</c>, the token refiner
/// <c>int8_tensorwise</c>), passes the H3 structure checks once each grouped weight is read at its logical shape, and its hash
/// binds the FL2VA base profile.</summary>
public sealed class MiniMaxH3W6A8PlannerTests
{
    private const string W6A8 = "{\"format\": \"w6a8_int8\", \"group_size\": 32, \"convrot\": true, \"convrot_groupsize\": 256}";
    private const string Int8 = "{\"format\": \"int8_tensorwise\", \"convrot\": true, \"convrot_groupsize\": 256}";

    [Fact]
    public void PublishedW6A8LayoutPassesTheH3StructureChecks()
    {
        Dictionary<string, SafeTensorDescriptor> raw = W6A8Header(out Dictionary<string, string> blobs);
        IReadOnlyDictionary<string, SafeTensorDescriptor> view =
            GroupedInt8HeaderView.Apply(raw, blob => Encoding.UTF8.GetBytes(blobs[blob.Name]), "w6a8");

        List<VideoPlanIssue> issues = [];
        VideoProfileResolver.ValidateH3Structure(view, issues);

        Assert.Empty(issues);
        Assert.Equal(new TensorShape(21504, 5376), view["blocks.49.attn.qkv_proj.weight"].Shape);
        Assert.Equal(new TensorShape(5376, 14336), view["blocks.0.mlp.fc2.weight"].Shape);
        Assert.Equal(new TensorShape(96, 5376), view["final_layer.video_out.weight"].Shape);
        Assert.Equal("grouped-int8-convrot", VideoProfileResolver.DetectFormat(view));
    }

    /// <summary>What main reported for this file: the packed widths fail the shape checks and the grouped layers lack a
    /// weight_scale. Read without the logical view, the same header still refuses.</summary>
    [Fact]
    public void PackedWidthsWithoutTheLogicalViewStillRefuse()
    {
        List<VideoPlanIssue> issues = [];
        VideoProfileResolver.ValidateH3Structure(W6A8Header(out _), issues);

        Assert.Contains(issues, static i => i.Code == "video.checkpoint.tensor_shape_invalid"
            && i.Message.Contains("'blocks.0.attn.qkv_proj.weight' must be [21504,5376]", StringComparison.Ordinal));
    }

    [Fact]
    public void PublishedW6A8HashBindsTheFl2VaBaseProfile()
    {
        Assert.True(VideoProfileManifest.TryGetByHash(
            "AC746A2E41628AB25AFD44D2B22A7FAB8D7E66CD07A01BF89ED9D74B0D3F0C35", out VideoKnownArtifact? known));
        Assert.Equal(VideoProfileArtifactRole.Main, known!.Role);
        Assert.Equal(VideoTaskFamily.Fl2Va, known.Task);
        Assert.Equal(VideoAccelerationKind.None, known.Acceleration);
        Assert.Equal("minimax-h3-fl2va-base-w6a8", known.Id);
    }

    /// <summary>The tensor inventory of the published w6a8 file (dtypes and shapes as its header lists them).</summary>
    private static Dictionary<string, SafeTensorDescriptor> W6A8Header(out Dictionary<string, string> blobs)
    {
        Dictionary<string, SafeTensorDescriptor> d = new(StringComparer.Ordinal);
        blobs = new Dictionary<string, string>(StringComparer.Ordinal);
        void Add(string name, DType dtype, params long[] shape) => d[name] = new SafeTensorDescriptor
        {
            Name = name, DType = dtype, Shape = new TensorShape(shape), DataOffset = 0,
            ByteLength = new TensorShape(shape).ElementCount * dtype.SizeInBytes,
        };
        void Grouped(string stem, long rows, long k, Dictionary<string, string> b)
        {
            Add(stem + ".weight", DType.I8, rows, k * 3 / 4);
            Add(stem + ".weight_s_rel", DType.F8E4M3, rows, k / 32);
            Add(stem + ".weight_s_channel", DType.F32, rows);
            Add(stem + ".comfy_quant", DType.U8, W6A8.Length);
            b[stem + ".comfy_quant"] = W6A8;
        }
        void Int8Layer(string stem, long rows, long k, Dictionary<string, string> b)
        {
            Add(stem + ".weight", DType.I8, rows, k);
            Add(stem + ".weight_scale", DType.F32, rows, 1);
            Add(stem + ".comfy_quant", DType.U8, Int8.Length);
            b[stem + ".comfy_quant"] = Int8;
        }

        Add("adaln_t_table", DType.F32, 1025, 8);
        Add("video_patch_proj.weight", DType.F32, 5376, 96);
        Add("video_patch_proj.bias", DType.F32, 5376);
        Add("audio_patch_proj.weight", DType.F32, 5376, 32);
        Add("audio_patch_proj.bias", DType.F32, 5376);
        Add("condition_proj.weight", DType.BF16, 5376, 5120);
        Add("condition_proj.bias", DType.BF16, 5376);
        Add("rope.inv_freq", DType.F32, 16);
        for (int i = 0; i < 50; i++)
        {
            string p = $"blocks.{i}";
            Add(p + ".norm1.weight", DType.BF16, 5376);
            Add(p + ".norm2.weight", DType.BF16, 5376);
            Add(p + ".attn.q_norm.weight", DType.BF16, 128);
            Add(p + ".attn.k_norm.weight", DType.BF16, 128);
            Add(p + ".adaln_proj.linear.weight", DType.F16, 96768, 8);
            Add(p + ".adaln_proj.linear.bias", DType.F16, 96768);
            Grouped(p + ".attn.qkv_proj", 21504, 5376, blobs);
            Grouped(p + ".attn.out_proj", 5376, 7168, blobs);
            Grouped(p + ".mlp.fc1", 28672, 5376, blobs);
            Grouped(p + ".mlp.fc2", 5376, 14336, blobs);
        }
        for (int i = 0; i < 2; i++)
        {
            string p = $"token_refiner.blocks.{i}";
            Add(p + ".norm1.weight", DType.BF16, 5376);
            Add(p + ".norm2.weight", DType.BF16, 5376);
            Add(p + ".attn.q_norm.weight", DType.BF16, 128);
            Add(p + ".attn.k_norm.weight", DType.BF16, 128);
            Int8Layer(p + ".attn.qkv_proj", 21504, 5376, blobs);
            Int8Layer(p + ".attn.out_proj", 5376, 7168, blobs);
            Int8Layer(p + ".mlp.fc1", 28672, 5376, blobs);
            Int8Layer(p + ".mlp.fc2", 5376, 14336, blobs);
        }
        Add("token_refiner.final_norm.weight", DType.BF16, 5376);
        Add("final_layer.norm.weight", DType.BF16, 5376);
        Add("final_layer.adaln_proj.linear.weight", DType.F16, 10752, 8);
        Add("final_layer.adaln_proj.linear.bias", DType.F16, 10752);
        Add("final_layer.audio_out.weight", DType.F32, 32, 5376);
        Add("final_layer.audio_out.bias", DType.F32, 32);
        Grouped("final_layer.video_out", 96, 5376, blobs);
        Add("final_layer.video_out.bias", DType.F32, 96);
        return d;
    }
}
