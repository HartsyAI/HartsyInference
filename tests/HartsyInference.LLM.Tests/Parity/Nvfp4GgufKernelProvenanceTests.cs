using System.Security.Cryptography;
using System.Text;
using Xunit;

namespace HartsyInference.LLM.Tests.Parity;

/// <summary>The shipped GGUF NVFP4 dequant kernel is the PTX its source compiles to: both files are pinned by hash (line endings normalised, since the working
/// copy is CRLF under autocrlf), so an edit to one without the other fails here.</summary>
/// <remarks>Built with the repository's nvrtc route (CUDA 13.0.88, <c>--gpu-architecture=compute_75</c>, ISA 9.0), as <c>Kernels/dequant/build.sh</c> does;
/// the same route reproduces the shipped <c>dequant_q4_0_to_f16.ptx</c> byte for byte. Its value table and scale decode follow ggml
/// <c>dequantize_row_nvfp4</c> at llama.cpp 66a3b01b; <c>Nvfp4GgufCudaTests</c> runs it against the host codec on a device.</remarks>
public sealed class Nvfp4GgufKernelProvenanceTests
{
    private const string SourceSha256 = "78efed4cbc875f9dee8641a25a76d4b4c03571b001a81c7e38b45bbe0f84ede5";
    private const string PtxSha256 = "1de88749d1380a8723653c5329548680a82b88dbe294378d9cc485f7cf6d4c9d";

    private static string ShippedPtx => Path.Combine(AppContext.BaseDirectory, "Ptx", "dequant_nvfp4_gguf_to_f16.ptx");

    private static string Cuda(params string[] parts)
    {
        for (DirectoryInfo? dir = new(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            string candidate = Path.Combine([dir.FullName, "src", "HartsyInference.Cuda", .. parts]);
            if (File.Exists(candidate)) return candidate;
        }
        throw new FileNotFoundException($"src/HartsyInference.Cuda/{string.Join('/', parts)} is not above {AppContext.BaseDirectory}.");
    }

    private static string Hash(string path) =>
        Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(File.ReadAllText(path).Replace("\r\n", "\n", StringComparison.Ordinal))));

    [Fact]
    public void ShippedPtx_AndItsSource_AreThePinnedPair()
    {
        Assert.Equal(SourceSha256, Hash(Cuda("Kernels", "dequant", "dequant_nvfp4_gguf_to_f16.cu")));
        Assert.Equal(PtxSha256, Hash(ShippedPtx));
    }

    [Fact]
    public void ShippedPtx_DeclaresTheIsaTheFleetDriverLoads_TheTuringFloor_AndTheEntryTheBackendBinds()
    {
        string ptx = File.ReadAllText(ShippedPtx);
        Assert.Contains(".version 9.0", ptx, StringComparison.Ordinal);
        Assert.Contains(".target sm_75", ptx, StringComparison.Ordinal);
        Assert.Contains(".visible .entry dequant_nvfp4_gguf_to_f16(", ptx, StringComparison.Ordinal);
        Assert.Contains("V13.0.88", ptx, StringComparison.Ordinal);
    }

    [Fact]
    public void BuildScript_ListsTheKernel()
    {
        string script = File.ReadAllText(Cuda("Kernels", "dequant", "build.sh"));
        Assert.Contains("\"dequant_nvfp4_gguf_to_f16\"", script, StringComparison.Ordinal);
    }
}
