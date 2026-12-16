using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Pipelines.MovieRoll;
using HartsyInference.Core.Numerics;
using HartsyInference.Diffusion.Utilities;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Two generations through one <see cref="MovieRollPipeline"/>, as a SwarmUI instance runs them, on the tiny DiT and VAE over the CPU backend wrapped in a
/// device that counts placed weights and a pool: the second run's free-memory readings equal the first's (a decoder left resident by <c>vram.keepModels</c> once
/// changed the plan and so the clip), and the decode starts with the denoise's buffers returned.</summary>
[Trait("Category", "SyntheticSmoke")]
[Collection(MovieRollGenerateCollection.Name)]
public sealed class MovieRollRunToRunMemoryTests
{
    private const int Channels = 4;
    private const int Height = 2;
    private const int Width = 3;
    private const int Blocks = 2;
    private const int Hidden = 32;
    private const long Capacity = 1L << 40;

    private static readonly MovieRollSamplerOptions Options = new()
    {
        ChunkFrames = 1, FirstChunkFrames = 2, NumChunks = 3, FullHistoryBlocks = 1, ContextNoise = 0f,
        KvRecomputeEnabled = false, Cfg = null,
    };

    [Fact]
    public void TheSecondGenerationPlansOnTheMemoryTheFirstDidAndDecodesTheSameFrames()
    {
        using Fixture fixture = new();
        using MovieRollPipeline pipeline = new(fixture.Device.Backend, fixture.Dit, fixture.Vae, MovieRollSchedule.Base(4, 2, 5.0));

        Run first = fixture.Generate(pipeline);
        // The profile keeps models resident, which once left the decoder on the device; MovieRoll's decoder is exempt, so nothing stays placed.
        Assert.True(VramLevers.KeepResident(fixture.Device.Backend));
        Assert.Equal(0, fixture.Device.ResidentBytes);
        Run second = fixture.Generate(pipeline);
        Assert.Equal(0, fixture.Device.ResidentBytes);

        Assert.NotEmpty(first.FreeReadings);
        Assert.Equal(first.FreeReadings, second.FreeReadings);
        // A tiny clip's headroom is the 6 GiB floor, so no capacity flips its KV type: the readings check the plan, the frames only the reuse.
        Assert.Equal(first.Frames, second.Frames);
    }

    [Fact]
    public void TheDecodeStartsWithTheDenoisesBuffersReturnedToTheDriver()
    {
        using Fixture fixture = new();
        using MovieRollPipeline pipeline = new(fixture.Device.Backend, fixture.Dit, fixture.Vae, MovieRollSchedule.Base(4, 2, 5.0));

        for (int run = 0; run < 2; run++)
        {
            fixture.Generate(pipeline);
            // Nothing but the decoder is placed when it is placed, and the pool holds nothing the DiT freed.
            Assert.Equal(0, fixture.Device.PoolBytesAtVaePlacement);
            Assert.True(Capacity == fixture.Device.FreeBytesAtVaePlacement,
                $"run {run + 1}: {Capacity - fixture.Device.FreeBytesAtVaePlacement} bytes placed at the decode start: {fixture.Device.PlacedAtVaePlacement}");
        }
    }

    private sealed record Run(long[] FreeReadings, float[] Frames);

    /// <summary>Weights count against the capacity while placed; a freed weight's bytes go to the pool, which counts as used until it is trimmed (as
    /// <c>cuMemGetInfo</c> counts a stream-ordered pool's reserve). The compute is the CPU backend's.</summary>
    private sealed class FakeDevice
    {
        private readonly Dictionary<Tensor, long> _placed = new(ReferenceEqualityComparer.Instance);
        private readonly HashSet<Tensor> _vaeWeights;

        public FakeDevice(CpuBackend inner, IEnumerable<Tensor> vaeWeights)
        {
            _vaeWeights = new HashSet<Tensor>(vaeWeights, ReferenceEqualityComparer.Instance);
            // The CPU backend computes; the members that place weights and read memory go to the proxy, which keeps this device's books.
            IBackend books = DispatchProxy.Create<IBackend, Proxy>();
            ((Proxy)(object)books).Device = this;
            Backend = ForwardingBackend.Create(inner, intercept: books, intercepted: Proxy.Members);
        }

        public IBackend Backend { get; }

        public long ResidentBytes { get; private set; }

        public long PoolBytes { get; private set; }

        public long FreeBytes => Capacity - ResidentBytes - PoolBytes;

        public List<long> FreeReadings { get; } = [];

        public long PoolBytesAtVaePlacement { get; private set; } = -1;

        public long FreeBytesAtVaePlacement { get; private set; } = -1;

        /// <summary>The weights still placed when the decoder is placed, for a failure message.</summary>
        public string PlacedAtVaePlacement { get; private set; } = "";

        public IStreamingWeightCache Cache { get; } = new NoUploadCache();

        public void Place(IEnumerable<Tensor> weights)
        {
            Tensor[] all = [.. weights];
            if (all.Length > 0 && _vaeWeights.Contains(all[0]))
            {
                PoolBytesAtVaePlacement = PoolBytes;
                FreeBytesAtVaePlacement = FreeBytes;
                PlacedAtVaePlacement = string.Join(", ", _placed.Keys.Select(t => $"{t.Shape} {t.DType}"));
            }
            foreach (Tensor weight in all)
            {
                if (_placed.ContainsKey(weight)) continue;
                long bytes = weight.DType.ComputeByteCount(weight.ElementCount);
                _placed[weight] = bytes;
                ResidentBytes += bytes;
            }
        }

        public void Free(IEnumerable<Tensor> weights)
        {
            foreach (Tensor weight in weights)
            {
                if (!_placed.Remove(weight, out long bytes)) continue;
                ResidentBytes -= bytes;
                PoolBytes += bytes;
            }
        }

        public void Trim() => PoolBytes = 0;

        public long ReadFree()
        {
            FreeReadings.Add(FreeBytes);
            return FreeBytes;
        }
    }

    public class Proxy : DispatchProxy
    {
        /// <summary>The members this proxy serves; the forwarder sends every other one to the CPU backend.</summary>
        internal static readonly IReadOnlySet<string> Members = new HashSet<string>(StringComparer.Ordinal)
        {
            "get_StreamingCache", "FreeMemoryBytes", "GetVramInfo", "GetDeviceMemoryUsage", "PreloadWeights", "FreeWeights", "TrimMemoryPool",
        };

        internal object? Device { get; set; }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            FakeDevice device = (FakeDevice)Device!;
            switch (targetMethod!.Name)
            {
                case "get_StreamingCache":
                    return device.Cache;
                case "FreeMemoryBytes":
                    return device.ReadFree();
                case "GetVramInfo":
                    return (device.FreeBytes, Capacity);
                case "GetDeviceMemoryUsage":
                    return new DeviceMemoryUsage(device.FreeBytes, Capacity, device.PoolBytes, 0, device.ResidentBytes, 0);
                case "PreloadWeights":
                    device.Place((IEnumerable<Tensor>)args![0]!);
                    return null;
                case "FreeWeights":
                    device.Free((IEnumerable<Tensor>)args![0]!);
                    return null;
                case "TrimMemoryPool":
                    device.Trim();
                    return null;
                default:
                    throw new NotSupportedException($"{targetMethod.Name} is forwarded to the CPU backend, not served here.");
            }
        }
    }

    /// <summary>A streaming cache with room for every block: the scope keeps them all resident and streams none.</summary>
    private sealed class NoUploadCache : IStreamingWeightCache
    {
        public StreamingUploadToken BeginUploadAsync(IEnumerable<Tensor> weights) => throw new NotSupportedException();

        public void AwaitWeights(StreamingUploadToken token) => throw new NotSupportedException();

        public void EvictAsync(IEnumerable<Tensor> weights) => throw new NotSupportedException();

        public long QueryAvailableWeightCacheBytes(long activationReserve) => long.MaxValue;

        public void DrainAndReleasePool()
        {
        }
    }

    private sealed class Fixture : IDisposable
    {
        private readonly SafeTensorsLoader _dit = new();
        private readonly SafeTensorsLoader _vae = new();
        private readonly CpuBackend _cpu = new();

        public Fixture()
        {
            _dit.Load(Path.Combine(AppContext.BaseDirectory, "Fixtures", "hy15_dit_tiny.safetensors"));
            Dit = new HunyuanVideo15Dit(new HunyuanVideo15Config
            {
                NumBlocks = Blocks, HiddenSize = Hidden, NumHeads = 2, LatentChannels = Channels, TextDim = 24, ByT5Dim = 16, RopeAxesDim = [4, 6, 6],
            });
            Dit.LoadWeights(HunyuanVideo15CheckpointConverter.Convert(
                _dit.GetAllTensors()
                    .Where(pair => !pair.Key.StartsWith("ref.", StringComparison.Ordinal) && !pair.Key.StartsWith("in.", StringComparison.Ordinal)
                        && !pair.Key.StartsWith("win.", StringComparison.Ordinal) && !pair.Key.StartsWith("rec.", StringComparison.Ordinal))
                    .ToDictionary(pair => pair.Key, pair => pair.Value),
                Blocks, Hidden));
            Qwen = _dit.GetTensor("in.qwen");
            ByT5 = _dit.GetTensor("in.byt5");

            _vae.Load(Path.Combine(AppContext.BaseDirectory, "Fixtures", "hy15_vae_tiny_z4.safetensors"));
            Vae = new HunyuanVideo15Vae(new HunyuanVideo15VaeConfig
            {
                LatentChannels = Channels, BlockOutChannels = [4, 8, 16, 32, 32], LayersPerBlock = 2,
                SpatialCompression = 16, TemporalCompression = 4, ScalingFactor = 2f,
            });
            Vae.LoadWeights(_vae.GetAllTensors()
                .Where(pair => pair.Key.StartsWith("encoder.", StringComparison.Ordinal) || pair.Key.StartsWith("decoder.", StringComparison.Ordinal))
                .ToDictionary(pair => pair.Key, pair => pair.Value));
            Device = new FakeDevice(_cpu, Vae.EnumerateWeights());
        }

        public FakeDevice Device { get; }
        public HunyuanVideo15Dit Dit { get; }
        public HunyuanVideo15Vae Vae { get; }
        public Tensor Qwen { get; }
        public Tensor ByT5 { get; }

        /// <summary>One generation, seed 7, with the device's free-memory readings it made.</summary>
        public Run Generate(MovieRollPipeline pipeline)
        {
            Device.FreeReadings.Clear();
            long next = 7;
            using Tensor frames = pipeline.Generate(Options, Qwen, ByT5, null, null, Height, Width,
                count => TorchCompatibleNoise.Randn(new TensorShape([1L, Channels, count, Height, Width]), next++));
            return new Run([.. Device.FreeReadings], frames.AsReadOnlySpan<float>().ToArray());
        }

        public void Dispose()
        {
            Dit.Dispose();
            _cpu.Dispose();
            _vae.Dispose();
            _dit.Dispose();
        }
    }
}

/// <summary>The MovieRoll test classes that generate or set engine-wide knobs (a dump path, the profile switch): run one at a time, so a knob one sets
/// does not reach another's generation.</summary>
[CollectionDefinition(Name)]
public sealed class MovieRollGenerateCollection
{
    public const string Name = "MovieRollGenerate";
}
