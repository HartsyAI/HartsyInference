using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Tests.PlacementChecks;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ThreeD.Models.Hunyuan3D;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

[Collection(GlobalLogSink.Name)]
public sealed class Hunyuan3DHostProfileTests
{
    // Header inventory of the released F16 mini, original / multiview and guidance checkpoints.
    // Only the descriptors are synthesized. The file sizes include each checkpoint's own header.
    [Theory]
    [InlineData(8, false, 1325, 3_819_958_234L, 7_639_553_284L)]
    [InlineData(16, false, 1645, 4_928_151_562L, 9_855_866_116L)]
    [InlineData(16, true, 1649, 4_930_777_530L, 9_861_117_188L)]
    public void ReleasedLayoutsWidenOnceAndSkipTheMaskToken(int depth, bool guidance, int count, long mapped, long owned)
    {
        Hunyuan3DConfig config = Hunyuan3DConfig.Hunyuan3D2 with
        {
            DepthDouble = depth, DepthSingle = 2 * depth, GuidanceEmbed = guidance,
        };
        Dictionary<string, SafeTensorDescriptor> tensors = Layout(config, DType.F16);
        Assert.Equal(count, tensors.Count);
        Hunyuan3DHostProfile profile = Assert.IsType<Hunyuan3DHostProfile>(Hunyuan3DHostProfile.FromHeaders(config, [Header(tensors, mapped)]));
        Assert.Equal(mapped, profile.MappedBytes);
        Assert.Equal(owned, profile.OwnedBytes);
        Assert.Equal(owned + mapped, profile.PhysicalBytes);
    }

    [Fact]
    public void ShardOrderSelectsTheConversionButEveryMappingSurvives()
    {
        Hunyuan3DConfig config = Hunyuan3DConfig.Hunyuan3D2;
        Dictionary<string, SafeTensorDescriptor> all = Layout(config, DType.F32);
        const string key = "model.cond_in.weight";
        const string disjoint = "vae.geo_decoder.output_proj.weight";
        SafeTensorHeader first = Header(all, 10_000_000_000L);
        SafeTensorHeader second = Header(new()
        {
            [key] = TensorInfo(key, DType.BF16, all[key].Shape),
            [disjoint] = all[disjoint],
        }, 4_000_000);
        all.Remove(disjoint);
        const long split = (16L * 3 + 2) * 1024 * 1024 * sizeof(float);
        Hunyuan3DHostProfile Profile(params SafeTensorHeader[] shards) =>
            Assert.IsType<Hunyuan3DHostProfile>(Hunyuan3DHostProfile.FromHeaders(config, shards));
        Hunyuan3DHostProfile bf16 = Profile(first, second);
        Assert.Equal(first.FileLength + second.FileLength, bf16.MappedBytes);
        Assert.Equal(split + 1024L * 1536 * sizeof(float), bf16.OwnedBytes);
        Hunyuan3DHostProfile f32 = Profile(second, first);
        Assert.Equal(bf16.MappedBytes, f32.MappedBytes);
        Assert.Equal(split, f32.OwnedBytes);
        Assert.Null(Hunyuan3DHostProfile.FromHeaders(config, [first]));
        // GetAllTensors refuses an unreadable shard before a later key can replace it.
        all[key] = TensorInfo(key, DType.C64, all[key].Shape);
        Assert.Null(Hunyuan3DHostProfile.FromHeaders(config, [first, second]));
    }

    [Fact]
    public void FlashVdmUsesOnlyTheExternalVaeButMapsTheWholeOriginal()
    {
        Hunyuan3DConfig config = Hunyuan3DConfig.Hunyuan3D2 with { GuidanceEmbed = true };
        SafeTensorHeader main = Header(Layout(config, DType.F16), 4_930_777_530L);
        Dictionary<string, SafeTensorDescriptor> turbo = [];
        AddVae(turbo, DType.F16, turbo: true);
        Assert.Equal(262, turbo.Count);
        SafeTensorHeader replacement = Header(turbo, 407_410_402);
        Hunyuan3DConfig effective = config with { GeoDownsample = 2, GeoMlpRatio = 1, GeoLnPost = false };
        Hunyuan3DHostProfile profile = Assert.IsType<Hunyuan3DHostProfile>(
            Hunyuan3DHostProfile.FromHeaders(effective, [main], replacement));
        Assert.Equal(main.FileLength + replacement.FileLength, profile.MappedBytes);
        Assert.Equal(9_861_117_188L - 856_851_460 + 814_761_988, profile.OwnedBytes);
        Assert.Null(Hunyuan3DHostProfile.FromHeaders(config, [main], replacement));
        turbo.Remove("post_kl.weight");
        Assert.Null(Hunyuan3DHostProfile.FromHeaders(effective, [main], replacement));
    }

    [Fact]
    public void UnknownLayoutsCannotCertifyTheLoad()
    {
        Hunyuan3DConfig config = Hunyuan3DConfig.Hunyuan3D2;
        Dictionary<string, SafeTensorDescriptor> tensors = Layout(config, DType.F16);
        SafeTensorHeader file = Header(tensors, 4_928_151_562L);
        Assert.Null(Hunyuan3DHostProfile.FromHeaders(config with { PlainDit = new(8, 2, 4, 1) }, [file]));
        const string name = "vae.transformer.resblocks.0.attn.c_qkv.weight";
        tensors[name] = TensorInfo(name, DType.F16, new(1024, 3072));
        Assert.Null(Hunyuan3DHostProfile.FromHeaders(config, [file]));
        tensors[name] = TensorInfo(name, DType.I8, new(3072, 1024));
        Assert.Null(Hunyuan3DHostProfile.FromHeaders(config, [file]));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void UnpricedWeightsStillRequireTheFieldOnLoadAndReuse(bool plain)
    {
        DirectoryInfo directory = Directory.CreateTempSubdirectory();
        try
        {
            string path = Path.Combine(directory.FullName, "shape.safetensors");
            using Tensor marker = new(new TensorShape(1), DType.F32);
            SafeTensorsWriter.Save(path, new Dictionary<string, Tensor> { ["model.training_counter"] = marker });
            string yaml = Path.Combine(directory.FullName, "config.yaml");
            if (plain) File.WriteAllText(yaml, PlainConfig);
            Assert.Null(Hunyuan3DHostProfile.Read(path, null));
            Hunyuan3DHostProfile profile = Assert.IsType<Hunyuan3DHostProfile>(Hunyuan3DHostProfile.ReadForAdmission(path, null));
            Assert.True(profile.FieldOnly);
            Assert.Equal(plain, profile.Config!.PlainDit is not null);
            Assert.Equal(new FileInfo(path).Length, profile.MappedBytes);
            const long field = 4L << 30;
            HostMemoryReading exact = new(16L << 30, field, field);
            foreach (bool cached in new[] { false, true })
            {
                MeshWorkspaceBudget work = Assert.IsType<MeshWorkspaceBudget>(profile.Workspace(1024, true, null, cached));
                Assert.True(work.FieldOnly);
                Assert.Equal(field, work.RequiredBytes);
                MemoryFit preview = profile.Preview(exact, new(), VramTier.Auto, cached, work);
                Assert.Equal(MemoryFitVerdict.Unknown, preview.Verdict);
                Assert.Contains("weight costs are unknown", preview.Reason);
                Assert.Equal(field, preview.Host!.Estimate.FirmBytes);
                Assert.DoesNotContain(preview.Host.Estimate.Parts, part => part.Name.Contains("F32 weights"));
                using (MemoryReservation? lease = profile.Reserve(exact, new(), default, cached, work))
                {
                    Assert.NotNull(lease);
                    Assert.Equal((field, field), MemoryReservation.PendingHost());
                    MemoryFit competing = profile.Preview(exact, new(), VramTier.Auto, cached, work);
                    Assert.Equal(MemoryFitVerdict.Infeasible, competing.Verdict);
                    Assert.True(competing.Host!.Load!.BlockedByReservation);
                }
                HostMemoryReading shortByOne = cached ? exact with { AvailableBytes = field - 1 }
                    : exact with { AvailableCommitBytes = field - 1 };
                MemoryFit blocked = profile.Preview(shortByOne, new(), VramTier.Auto, cached, work);
                Assert.Equal(MemoryFitVerdict.Infeasible, blocked.Verdict);
                Assert.Contains("scalar field", blocked.Reason);
                Assert.Equal(blocked.Reason, Assert.Throws<OutOfHostMemoryException>(
                    () => profile.Reserve(shortByOne, new(), default, cached, work)).Message);
                Assert.Throws<OutOfHostMemoryException>(() => profile.Reserve(exact, new() { RamLimit = "3GiB" }, default, cached, work));
                Assert.Throws<NotSupportedException>(() => profile.Reserve(exact, new() { RamLimit = "8GiB" }, default, cached, work));
                Assert.Throws<NotSupportedException>(() => profile.Reserve(exact, new() { VramLimit = "8GiB" }, default, cached, work));
                Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
            }
            File.WriteAllText(yaml, "model: unsupported");
            Assert.Throws<UnsupportedModelException>(() => Hunyuan3DHostProfile.ReadForAdmission(path, null));
        }
        finally { directory.Delete(recursive: true); }
    }

    private const string PlainConfig = """
        model:
          target: hy3dshape.models.denoisers.hunyuandit.HunYuanDiTPlain
          params:
            input_size: 4096
            in_channels: 64
            hidden_size: 2048
            context_dim: 1024
            depth: 21
            num_heads: 16
            qk_norm: true
            qk_norm_type: rms
            qkv_bias: false
            num_moe_layers: 6
            num_experts: 8
            moe_top_k: 2
        vae:
          params:
            num_latents: 4096
            num_freqs: 8
            include_pi: false
            heads: 16
            width: 1024
            num_decoder_layers: 16
            qkv_bias: false
            qk_norm: true
            scale_factor: 1.0039506158752403
        conditioner:
          params:
            main_image_encoder:
              type: DinoImageEncoder
              kwargs:
                config:
                  hidden_size: 1024
                  num_hidden_layers: 24
                  use_swiglu_ffn: false
                image_size: 518
        scheduler:
          target: hy3dshape.schedulers.FlowMatchEulerDiscreteScheduler
        image_processor:
          params:
            size: 512
        """;

    private static SafeTensorHeader Header(Dictionary<string, SafeTensorDescriptor> tensors, long length) => new()
    {
        Tensors = tensors, Metadata = null, FileLength = length, HeaderLength = 0, DataStart = 8,
    };

    private static SafeTensorDescriptor TensorInfo(string name, DType type, TensorShape shape) => new()
    {
        Name = name, Shape = shape, DType = type, DataOffset = 0, ByteLength = type.ComputeByteCount(shape.ElementCount),
    };

    private static void Pair(Dictionary<string, SafeTensorDescriptor> tensors, DType type, string key, int rows, int? columns = null)
    {
        tensors.Add(key + ".weight", TensorInfo(key + ".weight", type, columns is int n ? new(rows, n) : new(rows)));
        tensors.Add(key + ".bias", TensorInfo(key + ".bias", type, new(rows)));
    }

    private static Dictionary<string, SafeTensorDescriptor> Layout(Hunyuan3DConfig config, DType type)
    {
        Dictionary<string, SafeTensorDescriptor> tensors = [];
        void Add(string name, TensorShape shape) => tensors.Add(name, TensorInfo(name, type, shape));
        void Layer(string name, int rows, int? columns = null) => Pair(tensors, type, name, rows, columns);
        const string dino = "conditioner.main_image_encoder.model.";
        Add(dino + "embeddings.mask_token", new(1, 1536));
        Add(dino + "embeddings.cls_token", new(1, 1, 1536));
        Add(dino + "embeddings.position_embeddings", new(1, 1370, 1536));
        Add(dino + "embeddings.patch_embeddings.projection.weight", new(1536, 3, 14, 14));
        Add(dino + "embeddings.patch_embeddings.projection.bias", new(1536));
        Layer(dino + "layernorm", 1536);
        for (int i = 0; i < 40; i++)
        {
            string p = $"{dino}encoder.layer.{i}.";
            Layer(p + "norm1", 1536);
            Layer(p + "norm2", 1536);
            Add(p + "layer_scale1.lambda1", new(1536));
            Add(p + "layer_scale2.lambda1", new(1536));
            foreach (string name in new[] { "attention.key", "attention.query", "attention.value", "output.dense" })
                Layer(p + "attention." + name, 1536, 1536);
            Layer(p + "mlp.weights_in", 8192, 1536);
            Layer(p + "mlp.weights_out", 1536, 4096);
        }

        Layer("model.cond_in", 1024, 1536);
        Layer("model.latent_in", 1024, 64);
        Layer("model.time_in.in_layer", 1024, 256);
        Layer("model.time_in.out_layer", 1024, 1024);
        if (config.GuidanceEmbed)
        {
            Layer("model.guidance_in.in_layer", 1024, 256);
            Layer("model.guidance_in.out_layer", 1024, 1024);
        }
        for (int i = 0; i < config.DepthDouble; i++)
        {
            foreach (string stream in new[] { "txt", "img" })
            {
                string p = $"model.double_blocks.{i}.{stream}_";
                Layer(p + "mod.lin", 6144, 1024);
                Layer(p + "mlp.0", 4096, 1024);
                Layer(p + "mlp.2", 1024, 4096);
                Layer(p + "attn.proj", 1024, 1024);
                Layer(p + "attn.qkv", 3072, 1024);
                Add(p + "attn.norm.key_norm.scale", new(64));
                Add(p + "attn.norm.query_norm.scale", new(64));
            }
        }
        for (int i = 0; i < config.DepthSingle; i++)
        {
            string p = $"model.single_blocks.{i}.";
            Layer(p + "modulation.lin", 3072, 1024);
            Layer(p + "linear1", 7168, 1024);
            Layer(p + "linear2", 1024, 5120);
            Add(p + "norm.key_norm.scale", new(64));
            Add(p + "norm.query_norm.scale", new(64));
        }
        Layer("model.final_layer.adaLN_modulation.1", 2048, 1024);
        Layer("model.final_layer.linear", 64, 1024);
        AddVae(tensors, type, turbo: false);
        return tensors;
    }

    private static void AddVae(Dictionary<string, SafeTensorDescriptor> tensors, DType type, bool turbo)
    {
        string vae = turbo ? "" : "vae.";
        void Layer(string name, int rows, int? columns = null) => Pair(tensors, type, vae + name, rows, columns);
        void Matrix(string name, int rows, int columns) => tensors.Add(vae + name, TensorInfo(vae + name, type, new(rows, columns)));
        Layer("post_kl", 1024, 64);
        for (int i = 0; i <= 16; i++)
        {
            bool cross = i == 16;
            int width = cross && turbo ? 512 : 1024;
            int intermediate = cross && turbo ? 512 : 4096;
            string p = cross ? "geo_decoder.cross_attn_decoder." : $"transformer.resblocks.{i}.";
            Layer(p + "ln_1", width);
            Layer(p + "ln_2", width);
            if (cross)
            {
                Layer(p + "ln_3", width);
                Matrix(p + "attn.c_q.weight", width, width);
                Matrix(p + "attn.c_kv.weight", 2 * width, width);
            }
            else Matrix(p + "attn.c_qkv.weight", 3072, 1024);
            if (!cross || !turbo)
            {
                Layer(p + "attn.attention.q_norm", 64);
                Layer(p + "attn.attention.k_norm", 64);
            }
            Layer(p + "attn.c_proj", width, width);
            Layer(p + "mlp.c_fc", intermediate, width);
            Layer(p + "mlp.c_proj", width, intermediate);
        }
        int g = turbo ? 512 : 1024;
        if (turbo) Layer("geo_decoder.latents_proj", g, 1024);
        else Layer("geo_decoder.ln_post", g);
        Layer("geo_decoder.output_proj", 1, g);
        Layer("geo_decoder.query_proj", g, 51);
    }
}
