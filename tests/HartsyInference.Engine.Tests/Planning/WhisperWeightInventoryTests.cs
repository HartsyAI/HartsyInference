using HartsyInference.Audio.Models.Whisper;
using HartsyInference.Audio.Pipelines;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Dispatch;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

/// <summary>Batch Whisper inventories, with metadata only and no dependence on a model cache.</summary>
public sealed class WhisperWeightInventoryTests
{
    [Theory]
    [InlineData("distil-whisper/distil-large-v3", true)]
    [InlineData("distil-whisper/distil-large-v3.5", false)]
    public void DistilledHeadersWithDifferentStorageHaveTheSameExecutionShape(string repo, bool half)
    {
        WhisperConfig config = WhisperPipeline.InferConfig(repo);
        Dictionary<string, SafeTensorDescriptor> tensors = Weights(config, half ? DType.F16 : DType.F32);
        Assert.Equal(539, tensors.Count);
        SafeTensorHeader header = Header(tensors);
        WhisperWeightInventory inventory = WhisperWeightInventory.Read(repo, config, header);
        const long full = 3_025_623_040;
        Assert.True(inventory.TiedOutput);
        Assert.Equal(header.FileLength, inventory.MappedBytes);
        Assert.Equal(half ? full : 0, inventory.MaterializedBytes);
        Assert.Equal(half ? 0 : full, inventory.BorrowedBytes);
        Assert.Equal(header.FileLength + (half ? full : 0), inventory.HostWeightBytes);
        Assert.Equal(2_547_875_840L, inventory.EncoderDeviceBytes);
        Assert.Equal(475_453_440L, inventory.DecoderDeviceBytes);
        Assert.Equal(full - 448L * 1280 * sizeof(float), inventory.DeviceWeightBytes);
        Assert.Equal(39_895_040L, inventory.DecodeCacheBytes);
    }

    [Fact]
    public void SeparateOutputMovesTheDeviceProjectionWithoutDuplicatingTheHostLookupTable()
    {
        const string repo = "openai/whisper-tiny.en";
        WhisperConfig config = WhisperPipeline.InferConfig(repo);
        Dictionary<string, SafeTensorDescriptor> tensors = Weights(config, DType.F32);
        WhisperWeightInventory tied = WhisperWeightInventory.Read(repo, config, Header(tensors));
        int d = config.HiddenSize;
        Put(tensors, "proj_out.weight", DType.BF16, config.VocabSize, d);
        Put(tensors, "model.encoder.layers.0.self_attn.k_proj.bias", DType.F16, d);
        Put(tensors, "model.decoder.layers.0.self_attn.k_proj.bias", DType.F16, d);
        Put(tensors, "ignored.weight", DType.F16, 2048);
        WhisperWeightInventory separate = WhisperWeightInventory.Read(repo, config, Header(tensors));
        Assert.False(separate.TiedOutput);
        Assert.Equal(tied.DecoderDeviceBytes, separate.DecoderDeviceBytes);
        Assert.Equal(tied.EncoderDeviceBytes + d * sizeof(float), separate.EncoderDeviceBytes);
        Assert.Equal(tied.BorrowedBytes, separate.BorrowedBytes);
        Assert.Equal((config.VocabSize + 1L) * d * sizeof(float), separate.MaterializedBytes);
        Assert.Equal(tied.MappedBytes + ((config.VocabSize + 2L) * d + 2048) * 2, separate.MappedBytes);
    }

    [Fact]
    public void SurplusPositionRowsOnlyOccupyHostMemory()
    {
        const string repo = "openai/whisper-tiny";
        WhisperConfig config = WhisperPipeline.InferConfig(repo);
        Dictionary<string, SafeTensorDescriptor> tensors = Weights(config, DType.F16);
        WhisperWeightInventory baseline = WhisperWeightInventory.Read(repo, config, Header(tensors));
        Put(tensors, "model.encoder.embed_positions.weight", DType.F16, config.MaxAudioPositions + 2, config.HiddenSize);
        Put(tensors, "model.decoder.embed_positions.weight", DType.F16, config.MaxTextPositions + 1, config.HiddenSize);
        WhisperWeightInventory extra = WhisperWeightInventory.Read(repo, config, Header(tensors));
        Assert.Equal(baseline.MaterializedBytes + 3L * config.HiddenSize * sizeof(float), extra.MaterializedBytes);
        Assert.Equal(baseline.DeviceWeightBytes, extra.DeviceWeightBytes);
        Assert.Equal(baseline.DecodeCacheBytes, extra.DecodeCacheBytes);
    }

    [Fact]
    public void RejectsInvalidShapesMissingWeightsAndUnsupportedStorage()
    {
        const string repo = "openai/whisper-tiny";
        WhisperConfig config = WhisperPipeline.InferConfig(repo);
        Dictionary<string, SafeTensorDescriptor> tensors = Weights(config, DType.F32);
        void Read() => WhisperWeightInventory.Read(repo, config, Header(tensors));
        const string key = "model.decoder.embed_tokens.weight";
        Put(tensors, key, DType.F32, config.VocabSize - 1, config.HiddenSize);
        Assert.Contains(key, Assert.Throws<InvalidDataException>(Read).Message);
        Put(tensors, key, DType.I8, config.VocabSize, config.HiddenSize);
        Assert.Contains(key, Assert.Throws<NotSupportedException>(Read).Message);
        tensors.Remove(key);
        Assert.Contains(key, Assert.Throws<InvalidDataException>(Read).Message);
    }

    [Theory]
    [InlineData("whisperstreaming:tiny")]
    [InlineData("whisper:unlisted/whisper-tiny")]
    [InlineData("moonshine")]
    public void UnknownOrNonBatchRequestsDoNotFallBackToAnotherCheckpoint(string selector)
    {
        ModelSpec spec = new() { Modality = Modality.Transcribe, Requested = selector };
        Assert.False(WhisperWeightInventory.TryRead(spec, out WhisperWeightInventory? inventory, out string reason));
        Assert.Null(inventory);
        Assert.NotEmpty(reason);
    }

    private static SafeTensorHeader Header(Dictionary<string, SafeTensorDescriptor> tensors) => new()
    {
        Tensors = tensors, Metadata = null, HeaderLength = 65_528, DataStart = 65_536,
        FileLength = 65_536 + tensors.Values.Sum(t => t.ByteLength),
    };

    private static Dictionary<string, SafeTensorDescriptor> Weights(WhisperConfig config, DType type)
    {
        Dictionary<string, SafeTensorDescriptor> tensors = new(StringComparer.Ordinal);
        int d = config.HiddenSize;
        int f = config.IntermediateSize;
        void Add(string name, params long[] shape) => Put(tensors, "model." + name, type, shape);
        void Linear(string name, int rows, int cols, bool bias = true)
        {
            Add(name + ".weight", rows, cols);
            if (bias) Add(name + ".bias", rows);
        }
        void Norm(string name)
        {
            Add(name + ".weight", d);
            Add(name + ".bias", d);
        }
        void Attention(string name)
        {
            Norm(name + "_layer_norm");
            Linear(name + ".q_proj", d, d);
            Linear(name + ".k_proj", d, d, bias: false);
            Linear(name + ".v_proj", d, d);
            Linear(name + ".out_proj", d, d);
        }
        void Stack(string name, int count)
        {
            Norm(name + ".layer_norm");
            for (int i = 0; i < count; i++)
            {
                string block = $"{name}.layers.{i}.";
                Attention(block + "self_attn");
                if (name == "decoder") Attention(block + "encoder_attn");
                Linear(block + "fc1", f, d);
                Linear(block + "fc2", d, f);
                Norm(block + "final_layer_norm");
            }
        }
        Add("encoder.conv1.weight", d, config.NumMelBins, 3);
        Add("encoder.conv1.bias", d);
        Add("encoder.conv2.weight", d, d, 3);
        Add("encoder.conv2.bias", d);
        Add("encoder.embed_positions.weight", config.MaxAudioPositions, d);
        Add("decoder.embed_positions.weight", config.MaxTextPositions, d);
        Add("decoder.embed_tokens.weight", config.VocabSize, d);
        Stack("encoder", config.EncoderLayers);
        Stack("decoder", config.DecoderLayers);
        return tensors;
    }

    private static void Put(Dictionary<string, SafeTensorDescriptor> tensors, string key, DType type, params long[] dimensions)
    {
        TensorShape shape = new(dimensions);
        tensors[key] = new SafeTensorDescriptor
        {
            Name = key, Shape = shape, DType = type, ByteLength = Tensor.ComputeByteSize(shape, type), DataOffset = 0,
        };
    }
}
