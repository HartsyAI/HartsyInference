using System.Reflection;
using System.Text.Json;
using HartsyInference.Audio.Models.Whisper;
using HartsyInference.Audio.Pipelines;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Audio.Tests.Whisper;

[CollectionDefinition(nameof(WhisperDecodeCounters), DisableParallelization = true)]
public sealed class WhisperDecodeCounters;

[Collection(nameof(WhisperDecodeCounters))]
public sealed class WhisperDecodeMemoryTests : IDisposable
{
    private const int Width = 8, Layers = 2, Positions = 12, Rows = 9;
    private const long CrossBytes = 2L * sizeof(float) * Layers * Rows * Width;
    private const long SelfBytes = 2L * sizeof(float) * Layers * Positions * Width;
    private readonly CpuBackend _cpu = new();
    private readonly Tensor _encoded = new(new TensorShape(1, Rows, Width), DType.F32);
    private readonly WhisperDecoder _decoder;
    private readonly Dictionary<string, Tensor> _weights = [];

    public WhisperDecodeMemoryTests()
    {
        WhisperConfig config = new()
        {
            HiddenSize = Width, NumHeads = 2, DecoderLayers = Layers, MaxTextPositions = Positions,
            IntermediateSize = 16, VocabSize = 32, MaxAudioPositions = Rows + 4,
        };
        _decoder = new WhisperDecoder(config);
        _encoded.AsSpan<float>().Clear();
        void Add(string name, params long[] shape)
        {
            Tensor weight = new(new TensorShape(shape), DType.F32);
            weight.AsSpan<float>().Clear();
            _weights.Add("model.decoder." + name, weight);
        }
        void Norm(string name)
        {
            Add(name + ".weight", Width);
            Add(name + ".bias", Width);
        }
        Add("embed_tokens.weight", config.VocabSize, Width);
        Add("embed_positions.weight", Positions, Width);
        Norm("layer_norm");
        for (int i = 0; i < Layers; i++)
        {
            string prefix = $"layers.{i}.";
            foreach (string block in new[] { "self_attn", "encoder_attn" })
            {
                Norm(prefix + block + "_layer_norm");
                foreach (string projection in new[] { "q_proj", "k_proj", "v_proj", "out_proj" })
                {
                    string key = prefix + block + "." + projection;
                    Add(key + ".weight", Width, Width);
                    if (projection != "k_proj") Add(key + ".bias", Width);
                }
            }
            Norm(prefix + "final_layer_norm");
            Add(prefix + "fc1.weight", config.IntermediateSize, Width);
            Add(prefix + "fc1.bias", config.IntermediateSize);
            Add(prefix + "fc2.weight", Width, config.IntermediateSize);
            Add(prefix + "fc2.bias", Width);
        }
        _decoder.LoadWeights(_weights);
    }

    [Fact]
    public void EveryPassClaimsActualRowsAndRetiresOnlyWrittenCaches()
    {
        long before = Baseline();
        List<long> pending = [];
        WhisperOptions options = new()
        {
            PendingDecodeBytes = bytes =>
            {
                if (bytes == CrossBytes + SelfBytes) Assert.Equal(before, NativeBuffer.LiveBytes);
                if (bytes == SelfBytes) Assert.Equal(before + CrossBytes, NativeBuffer.LiveBytes);
                if (bytes == 0) Assert.True(NativeBuffer.LiveBytes >= before + CrossBytes + SelfBytes);
                pending.Add(bytes);
            },
        };
        void Pass(WhisperAttentionProbe? probe)
        {
            using WhisperDecoder.DecodeState state = _decoder.StartDecodeWithBudget(_cpu, _encoded, options.PendingDecodeBytes);
            Assert.Equal(before + CrossBytes, NativeBuffer.LiveBytes);
            _decoder.DecodeStep(_cpu, [1, 2], state, probe).Dispose();
            Assert.Equal(before + CrossBytes + SelfBytes, NativeBuffer.LiveBytes);
            if (probe is null) _decoder.DecodeStep(_cpu, [3], state).Dispose();
            Assert.Equal(before + CrossBytes + SelfBytes, NativeBuffer.LiveBytes);
        }
        Pass(null);
        Pass(new WhisperAttentionProbe([new WhisperAlignmentHead(1, 0)], Rows));
        Assert.Equal(new[] { CrossBytes + SelfBytes, SelfBytes, 0L, CrossBytes + SelfBytes, SelfBytes, 0L }, pending);
        Assert.Equal(before, NativeBuffer.LiveBytes);
    }

    [Theory]
    [InlineData(CrossBytes + SelfBytes)]
    [InlineData(SelfBytes)]
    [InlineData(0L)]
    public void RefusalReleasesCurrentStateAndPermitsRetry(long rejectAt)
    {
        long before = Baseline();
        OperationCanceledException stop = new("injected cancellation");
        void Check(long pending)
        {
            if (pending == rejectAt) throw stop;
        }
        Assert.Same(stop, Assert.Throws<OperationCanceledException>(() =>
        {
            using WhisperDecoder.DecodeState state = _decoder.StartDecodeWithBudget(_cpu, _encoded, Check);
            _decoder.DecodeStep(_cpu, [1], state).Dispose();
        }));
        Assert.Equal(before, NativeBuffer.LiveBytes);
        using (WhisperDecoder.DecodeState retry = _decoder.StartDecode(_cpu, _encoded))
        {
            _decoder.DecodeStep(_cpu, [1], retry).Dispose();
        }
        Assert.Equal(before, NativeBuffer.LiveBytes);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void FailedCrossProjectionNeverCreditsPartialState(bool cuda)
    {
        int projections = 0;
        IBackend backend = ForwardingBackend.Create(cuda ? EagerDevice() : _cpu, (_, _, _, _) =>
        {
            if (++projections == 4) throw new OutOfMemoryException("injected value projection failure");
            return false;
        });
        List<long> pending = [];
        long before = Baseline();
        Assert.Throws<OutOfMemoryException>(() => _decoder.StartDecodeWithBudget(backend, _encoded, pending.Add));
        Assert.Equal(new[] { CrossBytes + SelfBytes }, pending);
        Assert.Equal(before, NativeBuffer.LiveBytes);
    }

    [Fact]
    public void FailedFirstAppendKeepsSelfPendingAndReleasesTemporaryBuffers()
    {
        IBackend backend = ForwardingBackend.Create(_cpu, intercept: DispatchProxy.Create<IBackend, CacheProbe>(),
            intercepted: new HashSet<string> { nameof(IBackend.KvCacheAppend) });
        List<long> pending = [];
        long before = Baseline();
        using (WhisperDecoder.DecodeState state = _decoder.StartDecodeWithBudget(backend, _encoded, pending.Add))
        {
            Assert.Throws<OutOfMemoryException>(() => _decoder.DecodeStep(backend, [1], state));
        }
        Assert.Equal(new[] { CrossBytes + SelfBytes, SelfBytes }, pending);
        Assert.Equal(before, NativeBuffer.LiveBytes);
    }

    [Fact]
    public void VulkanDecodeDoesNotRetireAPendingClaim()
    {
        IBackend backend = EagerDevice(vulkan: true);
        List<long> pending = [];
        using WhisperDecoder.DecodeState state = _decoder.StartDecodeWithBudget(backend, _encoded, pending.Add);
        _decoder.DecodeStep(backend, [1], state).Dispose();
        Assert.Empty(pending);
    }

    [Fact]
    public void CudaClaimsEachPassAndRetiresBothCachesBeforeTheFirstStep()
    {
        IBackend backend = EagerDevice();
        List<long> pending = [];
        long before = Baseline();
        void Check(long bytes)
        {
            Assert.Equal(before + (bytes == 0 ? SelfBytes + CrossBytes : 0), NativeBuffer.LiveBytes);
            pending.Add(bytes);
        }
        void Pass(WhisperAttentionProbe? probe)
        {
            using WhisperDecoder.DecodeState state = _decoder.StartDecodeWithBudget(backend, _encoded, Check);
            Assert.Equal(0L, pending[^1]);
            _decoder.DecodeStep(backend, [1, 2], state, probe).Dispose();
            if (probe is null) _decoder.DecodeStep(backend, [3], state).Dispose();
        }
        Pass(null);
        Pass(new WhisperAttentionProbe([new WhisperAlignmentHead(1, 0)], Rows));
        Assert.Equal(new[] { SelfBytes + CrossBytes, 0L, SelfBytes + CrossBytes, 0L }, pending);
        Assert.Equal(before, NativeBuffer.LiveBytes);
    }

    [Fact]
    public void CudaCancellationAfterPublicationDisposesBothCaches()
    {
        IBackend backend = EagerDevice();
        OperationCanceledException stop = new("cancel after allocation");
        long before = Baseline();
        Assert.Same(stop, Assert.Throws<OperationCanceledException>(() =>
            _decoder.StartDecodeWithBudget(backend, _encoded, bytes =>
            {
                if (bytes == 0) throw stop;
            })));
        Assert.Equal(before, NativeBuffer.LiveBytes);
    }

    // Back each simulated CUDA allocation with a native CPU buffer so the callbacks can check its lifetime.
    private IBackend EagerDevice(bool vulkan = false)
    {
        IBackend proxy = DispatchProxy.Create<IBackend, CacheProbe>();
        ((CacheProbe)proxy).Device = vulkan ? DeviceKind.Vulkan() : DeviceKind.Cuda();
        HashSet<string> intercepted = ["get_Device"];
        if (!vulkan) intercepted.Add(nameof(IBackend.ResidentAllocateKv));
        return ForwardingBackend.Create(_cpu, intercept: proxy, intercepted: intercepted);
    }

    public class CacheProbe : DispatchProxy
    {
        private int _appends;
        internal DeviceKind Device { get; set; }

        protected override object? Invoke(MethodInfo? method, object?[]? args)
        {
            if (method?.Name == "get_Device") return Device;
            if (method?.Name == nameof(IBackend.ResidentAllocateKv))
            {
                ((Tensor)args![0]!).AsSpan<float>().Clear();
                return null;
            }
            if (method?.Name != nameof(IBackend.KvCacheAppend)) throw new NotSupportedException();
            if (++_appends == 2) throw new OutOfMemoryException("injected self value failure");
            ((Tensor)args![0]!).AsSpan<float>().Clear();
            return null;
        }
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void FilePipelineReleasesConvertedAndMappedWeightsImmediately(bool half)
    {
        DirectoryInfo folder = Directory.CreateTempSubdirectory();
        try
        {
            long casts = WriteCheckpoint(folder.FullName, half);
            long fileSize = new FileInfo(Path.Combine(folder.FullName, "model.safetensors")).Length;
            long before = Baseline(), mapped = MmapHandle.LiveMappedBytes;
            for (int pass = 0; pass < 2; pass++)
            {
                using WhisperPipeline pipeline = WhisperPipeline.LoadFromDirectory(folder.FullName);
                Assert.Equal(before + casts, NativeBuffer.LiveBytes);
                Assert.Equal(mapped + fileSize, MmapHandle.LiveMappedBytes);
                Assert.Single(pipeline.EnumerateWeights(), t => t.Shape == new TensorShape(51_865, Width));
                pipeline.Dispose();
                Assert.Equal(before, NativeBuffer.LiveBytes);
                Assert.Equal(mapped, MmapHandle.LiveMappedBytes);
            }
        }
        finally { folder.Delete(recursive: true); }
    }

    [Fact]
    public void MissingLateWeightAndInvalidTokenizerReleaseCastsAndMapping()
    {
        DirectoryInfo folder = Directory.CreateTempSubdirectory();
        try
        {
            WriteCheckpoint(folder.FullName, half: true, incomplete: true);
            long before = Baseline(), mapped = MmapHandle.LiveMappedBytes;
            Assert.Throws<KeyNotFoundException>(() => WhisperPipeline.LoadFromDirectory(folder.FullName));
            Assert.Equal(before, NativeBuffer.LiveBytes);
            Assert.Equal(mapped, MmapHandle.LiveMappedBytes);

            WriteCheckpoint(folder.FullName, half: true);
            File.WriteAllText(Path.Combine(folder.FullName, "added_tokens.json"), "{");
            Assert.ThrowsAny<JsonException>(() => WhisperPipeline.LoadFromDirectory(folder.FullName));
            Assert.Equal(before, NativeBuffer.LiveBytes);
            Assert.Equal(mapped, MmapHandle.LiveMappedBytes);
        }
        finally { folder.Delete(recursive: true); }
    }

    private long WriteCheckpoint(string folder, bool half, bool incomplete = false)
    {
        const int vocab = 51_865;
        File.WriteAllText(Path.Combine(folder, "config.json"), JsonSerializer.Serialize(new
        {
            vocab_size = vocab, d_model = Width, encoder_layers = 1, decoder_layers = Layers, encoder_attention_heads = 2,
            encoder_ffn_dim = 16, max_source_positions = Rows, max_target_positions = Positions, num_mel_bins = 80,
        }));
        File.WriteAllText(Path.Combine(folder, "vocab.json"), """{"a":0,"<|endoftext|>":50257}""");
        File.WriteAllText(Path.Combine(folder, "merges.txt"), "#version: 0.2\n");
        Dictionary<string, Tensor> tensors = [];
        DType dtype = half ? DType.F16 : DType.F32;
        try
        {
            foreach ((string name, Tensor source) in _weights)
            {
                if (incomplete && name == "model.decoder.layers.1.fc2.bias") continue;
                TensorShape shape = name == "model.decoder.embed_tokens.weight" ? new TensorShape(vocab, Width) : source.Shape;
                tensors[name] = new Tensor(shape, dtype);
                if (name.StartsWith("model.decoder.layer_norm.", StringComparison.Ordinal)
                    || name.StartsWith("model.decoder.layers.0.", StringComparison.Ordinal)
                        && !name.Contains(".encoder_attn", StringComparison.Ordinal))
                {
                    tensors[name.Replace("model.decoder.", "model.encoder.", StringComparison.Ordinal)] = new Tensor(shape, dtype);
                }
            }
            tensors["model.encoder.conv1.weight"] = new Tensor(new TensorShape(Width, 80, 3), dtype);
            tensors["model.encoder.conv2.weight"] = new Tensor(new TensorShape(Width, Width, 3), dtype);
            tensors["model.encoder.conv1.bias"] = new Tensor(new TensorShape(Width), dtype);
            tensors["model.encoder.conv2.bias"] = new Tensor(new TensorShape(Width), DType.F32);
            tensors["model.encoder.embed_positions.weight"] = new Tensor(new TensorShape(Rows, Width), dtype);
            SafeTensorsWriter.Save(Path.Combine(folder, "model.safetensors"), tensors);
            return tensors.Values.Where(t => t.DType != DType.F32).Sum(t => t.ElementCount * sizeof(float));
        }
        finally
        {
            foreach (Tensor t in tensors.Values) t.Dispose();
        }
    }

    private static long Baseline()
    {
        GC.Collect();
        GC.WaitForPendingFinalizers();
        return NativeBuffer.LiveBytes;
    }

    public void Dispose()
    {
        _decoder.Dispose();
        foreach (Tensor weight in _weights.Values) weight.Dispose();
        _encoded.Dispose();
        _cpu.Dispose();
    }
}
