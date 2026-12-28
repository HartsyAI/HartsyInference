using System.Reflection;
using HartsyInference.Audio.Models.Whisper;
using HartsyInference.Audio.Pipelines;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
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

    [Fact]
    public void FailedCrossProjectionNeverCreditsPartialState()
    {
        int projections = 0;
        IBackend backend = ForwardingBackend.Create(_cpu, (_, _, _, _) =>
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
    public void DeviceDecodeDoesNotReportHostCacheBytes()
    {
        IBackend backend = ForwardingBackend.Create(_cpu, intercept: DispatchProxy.Create<IBackend, CacheProbe>(),
            intercepted: new HashSet<string> { "get_Device" });
        List<long> pending = [];
        using WhisperDecoder.DecodeState state = _decoder.StartDecodeWithBudget(backend, _encoded, pending.Add);
        _decoder.DecodeStep(backend, [1], state).Dispose();
        Assert.Empty(pending);
    }

    public class CacheProbe : DispatchProxy
    {
        private int _appends;

        protected override object? Invoke(MethodInfo? method, object?[]? args)
        {
            if (method?.Name == "get_Device") return DeviceKind.Cuda();
            if (method?.Name != nameof(IBackend.KvCacheAppend)) throw new NotSupportedException();
            if (++_appends == 2) throw new OutOfMemoryException("injected self value failure");
            ((Tensor)args![0]!).AsSpan<float>().Clear();
            return null;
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
