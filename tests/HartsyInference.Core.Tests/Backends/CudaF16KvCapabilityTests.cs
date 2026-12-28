using HartsyInference.Cuda;
using Xunit;

namespace HartsyInference.Core.Tests.Backends;

/// <summary>PTX header checks run without CUDA or a shipped kernel payload.</summary>
public sealed class CudaF16KvCapabilityTests : IDisposable
{
    private readonly DirectoryInfo _directory = Directory.CreateTempSubdirectory("hartsy-kv-");

    [Theory]
    [InlineData("flash_attn_causal_f16")]
    [InlineData("kv_scatter_f16")]
    [InlineData("flash_attn_decode_gqa")]
    public void EveryModuleMustBePresentAndReadable(string missing)
    {
        foreach (string name in new[] { "flash_attn_causal_f16", "kv_scatter_f16", "flash_attn_decode_gqa" })
            if (name != missing) Write(name, "75");

        Assert.False(Supports(CudaArch.Ampere));
        Write(missing, "unknown");
        Assert.False(Supports(CudaArch.Ampere));
        Write(missing, "75");
        Assert.False(Supports(CudaArch.Turing));
        Assert.True(Supports(CudaArch.Ampere));
    }

    [Fact]
    public void IneligibleBaselineRemainsTheLoaderFallbackWithoutGrantingCapability()
    {
        Write("flash_attn_causal_f16", "80");
        Write("kv_scatter_f16", "75");
        Write("flash_attn_decode_gqa", "90a");
        Assert.False(Supports(CudaArch.Ada));
        Assert.True(Supports(CudaArch.Hopper));
        Assert.False(Supports(CudaArch.BlackwellConsumer));
        Assert.Equal("flash_attn_decode_gqa.ptx",
            Path.GetFileName(CudaKernels.PtxPath(_directory.FullName, "flash_attn_decode_gqa", CudaArch.BlackwellConsumer)));
    }

    [Fact]
    public void TunedModuleUsesItsHeaderAndRequiresExactCapabilityAboveTheFloor()
    {
        Write("flash_attn_causal_f16", "80");
        Write("kv_scatter_f16", "75");
        Write("flash_attn_decode_gqa.sm80", "89");
        Assert.False(Supports(CudaArch.Ampere));
        Assert.True(Supports(CudaArch.Ada));
        Assert.False(Supports(CudaArch.Hopper));
        Write("flash_attn_decode_gqa.sm75", "75");
        Assert.True(Supports(CudaArch.Hopper));
        Assert.Equal("flash_attn_decode_gqa.sm80.ptx",
            Path.GetFileName(CudaKernels.PtxPath(_directory.FullName, "flash_attn_decode_gqa", CudaArch.Ada)));
    }

    private bool Supports(int sm) => CudaBackend.CanLoadF16KvCache(_directory.FullName, sm);

    private void Write(string name, string target) =>
        File.WriteAllText(Path.Combine(_directory.FullName, $"{name}.ptx"), $".version 8.0\n.target sm_{target}\n");

    public void Dispose() => _directory.Delete(recursive: true);
}
