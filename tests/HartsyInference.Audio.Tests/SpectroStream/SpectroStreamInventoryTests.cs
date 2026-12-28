using HartsyInference.Audio.Models.Codecs.SpectroStream;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.Audio.Tests.SpectroStream;

[CollectionDefinition(nameof(SpectroStreamCounters), DisableParallelization = true)]
public sealed class SpectroStreamCounters;

/// <summary>Compares header-only accounting with the tiny decoder's retained tensors and CPU stream state.</summary>
[Collection(nameof(SpectroStreamCounters))]
public sealed class SpectroStreamInventoryTests
{
    private const string First = "params/decoder/input_layer/conv1x1_first/conv/kernel";
    private const string Last = "params/decoder/output_layer/base_conv_last/conv/kernel";
    private const string Bias = "params/decoder/output_layer/base_conv_last/conv/bias";

    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    public void LiveDecoderAndStreamMatchTheirHeadersAndRelease(int levels)
    {
        SpectroStreamConfig config = SpectroStreamFixtures.Tiny with { RvqTruncation = levels };
        SafeTensorHeader header = SafeTensorHeaderReader.Read(SpectroStreamFixtures.TinyWeights);
        (long retained, long preload) = SpectroStreamDecoder.WeightBytes(config, header.Tensors);
        using CpuBackend backend = new();
        using SafeTensorsLoader loader = new();
        loader.Load(SpectroStreamFixtures.TinyWeights);
        Assert.Equal((retained, preload), SpectroStreamDecoder.WeightBytes(config, loader.Descriptors, out long peak));
        Assert.True(peak >= retained);
        long before = NativeBuffer.LiveBytes;
        using (SpectroStreamDecoder decoder = SpectroStreamDecoder.Load(config, loader))
        {
            using (Tensor borrowed = loader.GetTensor(First))
                Assert.Equal(header.Tensors[First].Shape, borrowed.Shape);
            loader.Dispose();
            Assert.Equal(before + retained, NativeBuffer.LiveBytes);
            Assert.All(decoder.EnumerateWeights(), weight => Assert.Equal(DType.F32, weight.DType));
            Assert.Equal(preload, decoder.EnumerateWeights().Sum(weight => weight.ElementCount * sizeof(float)));
            Assert.Equal(retained, preload + (long)levels * config.CodebookSize * config.NumFeatures * sizeof(float));
            long history = SpectroStreamDecoder.HistoryBytes(config);
            using (SpectroStreamDecoderStream stream = decoder.CreateStream(backend))
            {
                long actual = stream.Histories.Concat(stream.Tails).Sum(t => (t?.ElementCount ?? 0) * sizeof(float));
                Assert.Equal(history, actual);
                Assert.Equal(before + retained + history, NativeBuffer.LiveBytes);
            }
            Assert.Equal(before + retained, NativeBuffer.LiveBytes);
        }
        Assert.Equal(before, NativeBuffer.LiveBytes);
    }

    [Fact]
    public void OnlyOneKernelCastOverlapsTheRetainedPrefix()
    {
        SpectroStreamConfig config = SpectroStreamFixtures.Tiny;
        Dictionary<string, SafeTensorDescriptor> tensors = F32Table();
        (long retained, long preload) = SpectroStreamDecoder.WeightBytes(config, tensors, out long direct);
        Assert.Equal(retained, direct);
        tensors[First] = As(tensors[First], DType.BF16);
        tensors[Bias] = As(tensors[Bias], DType.F16);
        foreach (DType type in new[] { DType.F16, DType.BF16, DType.F64, DType.F8E4M3, DType.F8E5M2 })
        {
            tensors[Last] = As(tensors[Last], type);
            Assert.Equal((retained, preload), SpectroStreamDecoder.WeightBytes(config, tensors, out long peak));
            Assert.Equal(retained + tensors[Last].Shape.ElementCount * sizeof(float), peak);
        }
    }

    [Fact]
    public void RejectsIncompleteOrUnconvertiblePayloads()
    {
        SpectroStreamConfig config = SpectroStreamFixtures.Tiny;
        Dictionary<string, SafeTensorDescriptor> tensors = F32Table();
        SafeTensorDescriptor original = tensors[Bias];
        tensors.Remove(Bias);
        Assert.Contains(Bias, Assert.Throws<InvalidDataException>(() => SpectroStreamDecoder.WeightBytes(config, tensors)).Message);
        tensors[Bias] = As(original, DType.F32, bytes: 0);
        Assert.Throws<InvalidDataException>(() => SpectroStreamDecoder.WeightBytes(config, tensors));
        tensors[Bias] = As(original, DType.I32);
        Assert.Throws<NotSupportedException>(() => SpectroStreamDecoder.WeightBytes(config, tensors));
        tensors[Bias] = original;
        tensors[Last] = As(tensors[Last], DType.F32, shape: new TensorShape(tensors[Last].Shape.ElementCount));
        Assert.Throws<InvalidDataException>(() => SpectroStreamDecoder.WeightBytes(config, tensors));
        Assert.Throws<InvalidDataException>(() => SpectroStreamDecoder.WeightBytes(config with { NumQuantizers = 3 }, F32Table()));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void FailedLastLayerDisposesPartialConversionsAndKeepsSource(bool invalidType)
    {
        SpectroStreamConfig config = SpectroStreamFixtures.Tiny;
        using SafeTensorsLoader loader = new();
        loader.Load(SpectroStreamFixtures.TinyWeights);
        Dictionary<string, Tensor> source = loader.GetAllTensors();
        try
        {
            TensorShape shape = source[Last].Shape;
            if (!invalidType)
            {
                config = config with { DecoderBaseKernel = 2 };
                shape = new TensorShape(2, 2, shape[2], shape[3]);
            }
            source[Last].Dispose();
            Tensor replacement = source[Last] = new Tensor(shape, invalidType ? DType.I32 : DType.F32);
            if (invalidType) replacement.AsSpan<int>()[0] = 1;
            else replacement.AsSpan<float>()[0] = 1f;
            long before = NativeBuffer.LiveBytes;
            if (invalidType) Assert.Throws<HartsyInferenceException>(() => new SpectroStreamDecoder(config, source));
            else Assert.Throws<NotSupportedException>(() => new SpectroStreamDecoder(config, source));
            Assert.Equal(before, NativeBuffer.LiveBytes);
            if (invalidType) Assert.Equal(1, replacement.AsReadOnlySpan<int>()[0]);
            else Assert.Equal(1f, replacement.AsReadOnlySpan<float>()[0]);
        }
        finally
        {
            foreach (Tensor tensor in source.Values) tensor.Dispose();
        }
    }

    private static Dictionary<string, SafeTensorDescriptor> F32Table() =>
        SafeTensorHeaderReader.Read(SpectroStreamFixtures.TinyWeights).Tensors
            .ToDictionary(pair => pair.Key, pair => As(pair.Value, DType.F32));

    private static SafeTensorDescriptor As(SafeTensorDescriptor source, DType dtype, TensorShape? shape = null, long? bytes = null) =>
        new()
        {
            Name = source.Name, DataOffset = source.DataOffset, DType = dtype, Shape = shape ?? source.Shape,
            ByteLength = bytes ?? dtype.ComputeByteCount((shape ?? source.Shape).ElementCount),
        };
}
