using HartsyInference.Core.Configuration;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Core.Tests.Residency;

/// <summary>On CUDA a weight marked <see cref="Tensor.RetainHostCopy"/> re-uploads from its host copy, not its file.</summary>
[Trait("Category", "GpuIntegration")]
[Collection(MappedReadCounterCollection.Name)]
public sealed unsafe class TextEncoderHostCopyGpuTests : IDisposable
{
    private const int Elements = 1 << 20;
    private readonly string _path = Path.Combine(Path.GetTempPath(), $"text-encoder-host-copy-{Guid.NewGuid():N}.bin");
    private readonly float[] _values = new float[Elements];

    public TextEncoderHostCopyGpuTests()
    {
        for (int i = 0; i < Elements; i++) _values[i] = i * 0.25f - 3f;
        byte[] bytes = new byte[Elements * sizeof(float)];
        Buffer.BlockCopy(_values, 0, bytes, 0, bytes.Length);
        File.WriteAllBytes(_path, bytes);
    }

    public void Dispose() => File.Delete(_path);

    [CudaFact]
    public void AReUploadAfterFreeReadsTheHostCopyNotTheFile()
    {
        using IDisposable knobs = KnobProfileScope.Push(KnobProfile.Create("text-encoder-host-copy").With(EngineKnobs.TextEncoderHostCopyMb, 64L));
        using CudaBackend backend = GpuDevices.OpenCuda();
        using MmapHandle handle = MmapHandle.OpenRead(_path);
        Tensor weight = new(handle.PointerAt(0), new TensorShape(Elements), DType.F32) { RetainHostCopy = true };
        weight.SetKeepAlive(handle);

        long before = MappedTensorReads.BytesRead;
        backend.PreloadWeights([weight]);
        long firstUpload = MappedTensorReads.BytesRead - before;
        Assert.Equal(DeviceValues(backend, weight), _values);
        backend.FreeWeights([weight]);

        before = MappedTensorReads.BytesRead;
        backend.PreloadWeights([weight]);
        long secondUpload = MappedTensorReads.BytesRead - before;

        Assert.Equal(Elements * sizeof(float), firstUpload);
        Assert.Equal(0, secondUpload);
        Assert.Equal(DeviceValues(backend, weight), _values);
        backend.FreeWeights([weight]);
    }

    [CudaFact]
    public void WithCopiesOffEveryUploadReadsTheFile()
    {
        using IDisposable knobs = KnobProfileScope.Push(KnobProfile.Create("text-encoder-host-copy-off").With(EngineKnobs.TextEncoderHostCopyMb, 0L));
        using CudaBackend backend = GpuDevices.OpenCuda();
        using MmapHandle handle = MmapHandle.OpenRead(_path);
        Tensor weight = new(handle.PointerAt(0), new TensorShape(Elements), DType.F32) { RetainHostCopy = true };
        weight.SetKeepAlive(handle);

        backend.PreloadWeights([weight]);
        backend.FreeWeights([weight]);
        long before = MappedTensorReads.BytesRead;
        backend.PreloadWeights([weight]);

        Assert.Equal(Elements * sizeof(float), MappedTensorReads.BytesRead - before);
        Assert.Equal(DeviceValues(backend, weight), _values);
        backend.FreeWeights([weight]);
    }

    /// <summary>The weight's device copy read back through a kernel, which takes the cached device buffer.</summary>
    private static float[] DeviceValues(CudaBackend backend, Tensor weight)
    {
        using Tensor output = new(weight.Shape, DType.F32);
        backend.Scale(output, weight, 1f);
        return output.AsReadOnlySpan<float>().ToArray();
    }

    /// <summary>A fact reported as skipped, never passed, when no CUDA device opens.</summary>
    private sealed class CudaFactAttribute : FactAttribute
    {
        public CudaFactAttribute()
        {
            if (GpuDevices.CudaFailure is { } failure)
                Skip = $"SKIPPED: no usable CUDA device ({failure}).";
        }
    }
}

/// <summary>Tests that read the process-wide mapped-read counter run one at a time.</summary>
[CollectionDefinition(Name, DisableParallelization = true)]
public sealed class MappedReadCounterCollection
{
    public const string Name = "Mapped read counter";
}
