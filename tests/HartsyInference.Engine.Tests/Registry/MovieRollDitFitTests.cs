using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Memory.Vram.Streaming;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.Engine.Tests.Registry;

/// <summary>The MovieRoll DiT's device fit on a backend without weight streaming: sized from the header at the dtype it is held in, refused before any
/// upload with the F16 copy named when it would fit; a streaming (CUDA) or memoryless (CPU) backend is never refused.</summary>
public sealed class MovieRollDitFitTests
{
    private const long Mb = 1L << 20;
    private const long Gb = 1L << 30;
    private const long ReleasedDitBytes = 33_291_800_480;
    private const long Rtx4090Bytes = 24_564 * Mb;

    [Fact]
    public void ReleasedF32Dit_OnA24GbCard_IsRefusedWithTheF16CopyInstruction()
    {
        string? refusal = MovieRollDitFit.Decide("Vulkan", Rtx4090Bytes, 23_500 * Mb, new MovieRollDitFit.HeldDit(ReleasedDitBytes, ReleasedDitBytes));

        Assert.NotNull(refusal);
        Assert.StartsWith("MovieRoll cannot run on Vulkan: this backend has no weight streaming", refusal);
        Assert.Contains("31.0 GB (31.0 GB of it FP32, which only the CUDA backend casts to F16 at load)", refusal);
        Assert.Contains("22.9 GB free of 24.0 GB, 20.9 GB usable", refusal);
        Assert.Contains("CheckpointRepacker <dit>.safetensors <dit-f16>.safetensors --model movieroll --dtype fp16", refusal);
        Assert.Contains("(15.5 GB)", refusal);
        Assert.Contains("not parity-checked against CUDA", refusal);
    }

    [Fact]
    public void F16Copy_OnA24GbCard_IsNotRefused()
    {
        // The repacked copy: every FP32 weight stored as F16, nothing left in FP32.
        Assert.Null(MovieRollDitFit.Decide("Vulkan", Rtx4090Bytes, 23_500 * Mb, new MovieRollDitFit.HeldDit(ReleasedDitBytes / 2, 0)));
        Assert.Null(MovieRollDitFit.Decide("Vulkan", Rtx4090Bytes, null, new MovieRollDitFit.HeldDit(ReleasedDitBytes / 2, 0)));
    }

    [Fact]
    public void F32Dit_WhoseF16CopyDoesNotFitEither_PointsAtCudaOnly()
    {
        string? refusal = MovieRollDitFit.Decide("Vulkan", 12 * Gb, null, new MovieRollDitFit.HeldDit(ReleasedDitBytes, ReleasedDitBytes));

        Assert.NotNull(refusal);
        Assert.DoesNotContain("CheckpointRepacker", refusal);
        Assert.EndsWith("Run on the CUDA backend, which streams the blocks and casts the released file to F16 at load.", refusal);
    }

    [Fact]
    public void FreeMemory_RefusesADitTheCardsSizeWouldHold()
    {
        MovieRollDitFit.HeldDit copy = new(ReleasedDitBytes / 2, 0);
        // 48 GB card with 10 GB free: the load-time check (free given) refuses; the planning check (size only) does not.
        string? refusal = MovieRollDitFit.Decide("Vulkan", 48 * Gb, 10 * Gb, copy);
        Assert.NotNull(refusal);
        Assert.Contains("10.0 GB free of 48.0 GB", refusal);
        Assert.Null(MovieRollDitFit.Decide("Vulkan", 48 * Gb, null, copy));
    }

    [Fact]
    public void Held_KeepsUncastDtypesAtTheirStoredSize_AndCastsTheCastSourcesToF16()
    {
        SafeTensorDescriptor[] inventory =
        [
            Descriptor("a", DType.F32, 1000),
            Descriptor("b", DType.BF16, 1000),
            Descriptor("c", DType.F16, 1000),
        ];

        // Off CUDA only BF16 is cast (to the same width), so FP32 stays FP32.
        MovieRollDitFit.HeldDit vulkan = MovieRollDitFit.Held(inventory, [DType.BF16]);
        Assert.Equal(4000 + 2000 + 2000, vulkan.Bytes);
        Assert.Equal(4000, vulkan.F32Bytes);
        Assert.Equal(2000 + 2000 + 2000, vulkan.F16CopyBytes);

        // CUDA's cast sources: everything is held as F16.
        MovieRollDitFit.HeldDit cuda = MovieRollDitFit.Held(inventory, [DType.BF16, DType.F32]);
        Assert.Equal(6000, cuda.Bytes);
        Assert.Equal(0, cuda.F32Bytes);
    }

    [Fact]
    public void Construct_OnANonStreamingCardTooSmallForTheF32Dit_RefusesBeforeAnyUpload()
    {
        using TempDit file = TempDit.Write(DType.F32);
        // 4 MiB of FP32 weights against 3 MiB usable (the 2 GiB reserve on top): refused; its 2 MiB F16 copy would fit, so the copy is named.
        FakeDevice device = FakeDevice.Create(totalBytes: 2 * Gb + 3 * Mb, freeBytes: 2 * Gb + 3 * Mb);

        NotSupportedException error = Assert.Throws<NotSupportedException>(() =>
            new MovieRollRecipe().Construct(new RecipeContext { CheckpointPath = file.Path, Backend = device.Backend }));

        Assert.StartsWith("MovieRoll cannot run on Vulkan stand-in: this backend has no weight streaming", error.Message);
        Assert.Contains("of it FP32", error.Message);
        Assert.Contains("--model movieroll --dtype fp16", error.Message);
        // Only the fit's own questions reached the device: nothing was preloaded, uploaded or run.
        Assert.Empty(device.Calls.Except(FakeDevice.FitQueries));
        // The pool is trimmed before the free memory the decision uses is read.
        int trim = device.Calls.IndexOf("TrimMemoryPool");
        Assert.True(trim >= 0 && device.Calls.LastIndexOf("GetDeviceMemoryUsage") > trim, string.Join(", ", device.Calls));
    }

    [Fact]
    public void DeviceRefusal_ReadsTheHeaderInventory_AndRefusesOnTheCardsSize()
    {
        using TempDit file = TempDit.Write(DType.F32);
        IVideoDeviceCheck check = new MovieRollRecipe();

        // Size only at planning: a card whose size holds the DiT is not refused however little is free now.
        Assert.Null(check.DeviceRefusal(FakeDevice.Create(totalBytes: 4 * Gb, freeBytes: 0).Backend, file.Path));
        Assert.NotNull(check.DeviceRefusal(FakeDevice.Create(totalBytes: 2 * Gb + 3 * Mb, freeBytes: 2 * Gb + 3 * Mb).Backend, file.Path));
    }

    [Fact]
    public void DeviceRefusal_ThroughASymbolicLink_CountsTheTargetsTensors()
    {
        // A link reports its own length, which fit any card under the file-length check this replaces.
        using TempDit file = TempDit.Write(DType.F32);
        string link = Path.Combine(Path.GetDirectoryName(file.Path)!, "linked-dit.safetensors");
        try
        {
            File.CreateSymbolicLink(link, file.Path);
        }
        catch (Exception error) when (error is UnauthorizedAccessException or IOException)
        {
            return;   // Windows without the symbolic-link privilege or developer mode
        }
        Assert.True(new FileInfo(link).Length < 1024 * 1024, "the link should report its own length, not the 4 MiB target's");

        IVideoDeviceCheck check = new MovieRollRecipe();
        string? refusal = check.DeviceRefusal(FakeDevice.Create(totalBytes: 2 * Gb + 3 * Mb, freeBytes: 2 * Gb + 3 * Mb).Backend, link);
        Assert.NotNull(refusal);
        Assert.Contains("of it FP32", refusal);
    }

    [Fact]
    public void Construct_OnANonStreamingCardThatHoldsTheF16Dit_PassesTheFit()
    {
        // Not through Construct: the VAE it loads after the fit is a side-model download.
        using TempDit file = TempDit.Write(DType.F16);
        FakeDevice device = FakeDevice.Create(totalBytes: 2 * Gb + 3 * Mb, freeBytes: 2 * Gb + 3 * Mb);
        Assert.Null(MovieRollDitFit.Refusal(device.Backend,
            () => ModelAssets.Checkpoints.CheckpointHeader.Read(file.Path).Descriptors.Values, checkFree: true));
    }

    [Fact]
    public void StreamingBackend_IsNeverRefused_AndReadsNoHeader()
    {
        // CUDA's shape: a streaming cache. The inventory must not even be read.
        FakeDevice device = FakeDevice.Create(totalBytes: 1 * Gb, freeBytes: 0, streams: true);
        Assert.Null(MovieRollDitFit.Refusal(device.Backend, () => throw new InvalidOperationException("read the header"), checkFree: true));
        Assert.DoesNotContain("GetDeviceMemoryUsage", device.Calls);
    }

    [Fact]
    public void CpuBackend_IsNeverRefused_AndReadsNoHeader()
    {
        using CpuBackend cpu = new();
        Assert.Null(MovieRollDitFit.Refusal(cpu, () => throw new InvalidOperationException("read the header"), checkFree: true));
    }

    private static SafeTensorDescriptor Descriptor(string name, DType dtype, long elements) => new()
    {
        Name = name,
        DType = dtype,
        Shape = new TensorShape(elements),
        DataOffset = 0,
        ByteLength = dtype.ComputeByteCount(elements),
    };

    /// <summary>A one-tensor safetensors file of 1,048,576 elements in a temporary folder, deleted on dispose.</summary>
    private sealed class TempDit : IDisposable
    {
        private readonly string _directory;

        private TempDit(string directory, string path)
        {
            _directory = directory;
            Path = path;
        }

        public string Path { get; }

        public static TempDit Write(DType dtype)
        {
            string directory = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "movieroll-dit-fit-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(directory);
            string path = System.IO.Path.Combine(directory, "movieroll-dit.safetensors");
            using Tensor weight = new(new TensorShape(1024, 1024), dtype);
            SafeTensorsWriter.Save(path, new Dictionary<string, Tensor>(StringComparer.Ordinal) { ["double_blocks.0.img_mlp.fc1.weight"] = weight });
            return new TempDit(directory, path);
        }

        public void Dispose() => Directory.Delete(_directory, recursive: true);
    }

    /// <summary>A device backend as the fit sees one: it answers the memory and capability questions, has a streaming cache only when asked to, and
    /// records every member called; anything else goes to the CPU backend and is recorded too.</summary>
    public class FakeDevice : DispatchProxy
    {
        /// <summary>What the fit itself asks.</summary>
        internal static readonly string[] FitQueries = ["get_StreamingCache", "GetDeviceMemoryUsage", "GetVramInfo", "get_Capabilities", "TrimMemoryPool"];

        private readonly CpuBackend _cpu = new();
        private long _total;
        private long _free;
        private IStreamingWeightCache? _cache;

        public IBackend Backend { get; private set; } = null!;

        public List<string> Calls { get; } = [];

        public static FakeDevice Create(long totalBytes, long freeBytes, bool streams = false)
        {
            IBackend proxy = Create<IBackend, FakeDevice>();
            FakeDevice device = (FakeDevice)(object)proxy;
            device.Backend = proxy;
            device._total = totalBytes;
            device._free = freeBytes;
            device._cache = streams ? Create<IStreamingWeightCache, Untouched>() : null;
            return device;
        }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            ArgumentNullException.ThrowIfNull(targetMethod);
            Calls.Add(targetMethod.Name);
            return targetMethod.Name switch
            {
                "get_StreamingCache" => _cache,
                "GetDeviceMemoryUsage" => new DeviceMemoryUsage(_free, _total, -1, -1, -1, -1),
                "GetVramInfo" => (_free, _total),
                "get_Capabilities" => new BackendCapabilities { Name = "Vulkan stand-in" },
                _ => targetMethod.Invoke(_cpu, args),
            };
        }
    }

    /// <summary>A streaming cache no test may use.</summary>
    public class Untouched : DispatchProxy
    {
        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args) =>
            throw new InvalidOperationException($"The streaming cache was used: {targetMethod?.Name}.");
    }
}
