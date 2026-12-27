using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ThreeD.Pipelines;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

public sealed class IdolConditioningProfileTests
{
    private const string Models = "HARTSY_IDOL_MODELS";
    private const long DinoFile = 1_681_247_696;
    private const long VaeFile = 336_211_292;

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void FirstResidualKeepsOnlyTheDinoOutputAlongsidePixelsPlanesAndIm2Col(bool comfy)
    {
        Dictionary<string, SafeTensorDescriptor> dino = Dino();
        Assert.Equal(615, dino.Count);
        Assert.Equal(1_681_185_280, dino.Values.Sum(t => t.ByteLength));
        IdolConditioningProfile profile = Assert.IsType<IdolConditioningProfile>(Read(dino, Vae(comfy)));
        // The BF16 pretraining mask remains in the file but is never widened.
        Assert.Equal(3_362_365_440L, profile.DinoOwnedBytes);
        Assert.Equal(DinoFile, profile.DinoMappedBytes);
        Assert.Equal(VaeFile, profile.VaeMappedBytes);
        Assert.Equal(20_997_120, profile.FeatureBytes);
        const long planes = 3L * 128 * 1024 * 1024 * sizeof(float);
        Assert.Equal(329_639_424, profile.DinoWorkspaceBytes);
        const long im2col = 268_369_920;
        Assert.Equal(profile.FeatureBytes + 12_582_912 + planes + im2col, profile.VaeWorkspaceBytes);

        const string key = "layer.31.mlp.gate_proj.weight";
        dino[key] = TensorInfo(key, DType.F32, new(5120, 1280));
        IdolConditioningProfile borrowed = Assert.IsType<IdolConditioningProfile>(Read(dino, Vae(comfy), DinoFile + 5120 * 1280 * 2));
        Assert.Equal(profile.DinoOwnedBytes - 5120 * 1280 * sizeof(float), borrowed.DinoOwnedBytes);
        Assert.Equal(profile.VaeWorkspaceBytes, borrowed.VaeWorkspaceBytes);
    }

    [Fact]
    public void UnverifiedEncodersAndConvolutionsStayUnpriced()
    {
        Dictionary<string, SafeTensorDescriptor> dino = Dino(), vae = Vae(true);
        const string key = "encoder.down.0.block.0.conv1.weight";
        vae[key] = TensorInfo(key, DType.F16, new(128, 128, 3, 3));
        Assert.Null(Read(dino, vae));
        vae[key] = TensorInfo(key, DType.F32, new(128, 128, 1, 1));
        Assert.Null(Read(dino, vae));
        vae = Vae(true);
        vae.Remove("decoder.mid.attn_1.q.weight");
        Assert.Null(Read(dino, vae));
        dino.Remove("layer.31.mlp.gate_proj.weight");
        Assert.Null(Read(dino, Vae(true)));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void TruncatedWeightsAreInvalidEvenWhenTheirLayoutIsUnknown(bool truncateDino)
    {
        Dictionary<string, SafeTensorDescriptor> dino = Dino(), vae = Vae(true);
        Dictionary<string, SafeTensorDescriptor> tensors = truncateDino ? dino : vae;
        const string key = "truncated";
        tensors[key] = new SafeTensorDescriptor { Name = key, DType = DType.F32, Shape = new(1), DataOffset = 0, ByteLength = 0 };
        Assert.Contains(key, Assert.Throws<InvalidDataException>(() => Read(dino, vae)).Message);
    }

    [Fact]
    public void MissingAndCorruptLocalSidecarsAreDistinct()
    {
        DirectoryInfo folder = Directory.CreateTempSubdirectory();
        try
        {
            string dino = Path.Combine(folder.FullName, IdolImageTo3DPipeline.DinoFile);
            string vae = Path.Combine(folder.FullName, IdolImageTo3DPipeline.VaeFile);
            Directory.CreateDirectory(Path.GetDirectoryName(dino)!);
            Directory.CreateDirectory(Path.GetDirectoryName(vae)!);
            File.WriteAllBytes(dino, [1]);
            Assert.Null(IdolConditioningProfile.Read(folder.FullName));
            File.WriteAllBytes(vae, [1]);
            InvalidDataException error = Assert.Throws<InvalidDataException>(() => IdolConditioningProfile.Read(folder.FullName));
            Assert.Contains(Path.GetFileName(dino), error.Message);
            Assert.DoesNotContain(folder.FullName, error.Message);
        }
        finally { folder.Delete(recursive: true); }
    }

    private sealed class IdolHeadersFactAttribute : FactAttribute
    {
        public IdolHeadersFactAttribute()
        {
            if (string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable(Models)))
                Skip = $"Set {Models} to the directory containing the idol folder to inspect the local headers.";
        }
    }

    [IdolHeadersFact]
    public void ReleasedConditioningHeadersMatchTheSharedCpuFloor()
    {
        string directory = Path.Combine(Environment.GetEnvironmentVariable(Models)!, "idol");
        IdolConditioningProfile profile = Assert.IsType<IdolConditioningProfile>(IdolConditioningProfile.Read(directory));
        Assert.Equal(new IdolConditioningProfile(3_362_365_440L, DinoFile, 20_997_120, VaeFile, 1_912_562_688L, 329_639_424L), profile);
    }

    private static IdolConditioningProfile? Read(Dictionary<string, SafeTensorDescriptor> dino,
        Dictionary<string, SafeTensorDescriptor> vae, long dinoBytes = DinoFile) =>
        IdolConditioningProfile.FromHeaders(Header(dino, dinoBytes), Header(vae, VaeFile));

    private static SafeTensorHeader Header(Dictionary<string, SafeTensorDescriptor> tensors, long length) => new()
    {
        Tensors = tensors, Metadata = null, FileLength = length, HeaderLength = 0, DataStart = 8,
    };

    private static SafeTensorDescriptor TensorInfo(string key, DType type, TensorShape shape) => new()
    {
        Name = key, Shape = shape, DType = type, DataOffset = 0, ByteLength = Tensor.ComputeByteSize(shape, type),
    };

    private static Dictionary<string, SafeTensorDescriptor> Dino()
    {
        Dictionary<string, SafeTensorDescriptor> header = [];
        void Add(string key, TensorShape shape) => header[key] = TensorInfo(key, DType.BF16, shape);
        void Pair(string prefix, TensorShape shape)
        {
            Add(prefix + ".weight", shape);
            Add(prefix + ".bias", new(shape[0]));
        }

        Pair("embeddings.patch_embeddings", new(1280, 3, 16, 16));
        Add("embeddings.cls_token", new(1, 1, 1280));
        Add("embeddings.mask_token", new(1, 1, 1280));
        Add("embeddings.register_tokens", new(1, 4, 1280));
        for (int layer = 0; layer < 32; layer++)
        {
            string prefix = $"layer.{layer}.";
            foreach (string name in new[] { "q", "v", "o" }) Pair(prefix + $"attention.{name}_proj", new(1280, 1280));
            Add(prefix + "attention.k_proj.weight", new(1280, 1280));
            Pair(prefix + "norm1", new(1280));
            Pair(prefix + "norm2", new(1280));
            Add(prefix + "layer_scale1.lambda1", new(1280));
            Add(prefix + "layer_scale2.lambda1", new(1280));
            Pair(prefix + "mlp.up_proj", new(5120, 1280));
            Pair(prefix + "mlp.gate_proj", new(5120, 1280));
            Pair(prefix + "mlp.down_proj", new(1280, 5120));
        }
        Pair("norm", new(1280));
        return header;
    }

    private static Dictionary<string, SafeTensorDescriptor> Vae(bool comfy)
    {
        Dictionary<string, SafeTensorDescriptor> header = [];
        void Add(string key, TensorShape shape) => header[key] = TensorInfo(key, DType.F32, shape);
        const string counter = "bn.num_batches_tracked";
        header[counter] = TensorInfo(counter, DType.I64, new TensorShape([]));
        Add("bn.running_mean", new(128));
        Add("bn.running_var", new(128));
        Add("encoder.conv_in.weight", new(128, 3, 3, 3));
        Add("encoder.conv_in.bias", new(128));
        if (comfy) Add("decoder.mid.attn_1.q.weight", new(512, 512, 1, 1));
        string block = comfy ? "encoder.down.0.block.0." : "encoder.down_blocks.0.resnets.0.";
        Add(block + "norm1.weight", new(128));
        Add(block + "norm1.bias", new(128));
        Add(block + "conv1.weight", new(128, 128, 3, 3));
        Add(block + "conv1.bias", new(128));
        return header;
    }
}
