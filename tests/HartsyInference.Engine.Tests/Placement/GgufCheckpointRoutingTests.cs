using System.Runtime.CompilerServices;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.Engine.Tests.Placement;

/// <summary>Explicit text paths accepted by the GGUF loader must pass the same policy checks as a .gguf file.</summary>
public sealed class GgufCheckpointRoutingTests : IDisposable
{
    private readonly DirectoryInfo _root = Directory.CreateTempSubdirectory("hartsy-text-magic-");

    public void Dispose() => _root.Delete(recursive: true);

    private string WriteHeader(string file, string architecture)
    {
        string path = Path.Combine(_root.FullName, file);
        using GgufWriter writer = new(path);
        writer.SetMetadata("general.architecture", architecture);
        writer.Flush();
        return path;
    }

    [Theory]
    [InlineData("model.bin", "cpu", false)]
    [InlineData("model", "cpu", true)]
    [InlineData("model.safetensors", "cuda:61330", false)]
    [InlineData("model.bin", "cuda:61330", true)]
    public async Task RenamedMossVlChecksServerPolicyInPreviewAndLoad(string file, string device, bool warm)
    {
        string path = WriteHeader(file, "moss_vl");
        Assert.Equal(new TextInputCapabilities(true, true, true), TextService.InputCapabilities(path));
        MemoryPolicy server = device == "cpu"
            ? new() { StorageOffload = "off" }
            : new() { MultiGpu = "off", VramLimit = "1" };
        using InferenceEngine engine = new("cpu", new EngineOptions { Memory = server });
        ModelSpec spec = new() { Requested = path, LocalPath = path, Modality = Modality.Text };
        TextRequest input = new()
        {
            Device = device, Messages = [new TextMessage { Role = TextRole.User, Content = "hello" }], MaxTokens = 1,
            Memory = warm && device == "cpu" ? new() { RamLimit = "1MiB" } : null,
        };
        TextDeviceSlot slot = ((TextService)engine.Text).EnsureSlot(device);
        if (warm)
        {
            // Only the presence of an existing decoder matters. Neither route may enter it.
            slot.LoadedPath = path;
            slot.MossVl = (MossVlRuntime)RuntimeHelpers.GetUninitializedObject(typeof(MossVlRuntime));
        }
        try
        {
            NotSupportedException preview = await Assert.ThrowsAsync<NotSupportedException>(() =>
                engine.MemoryEstimation.AssessAsync(spec, new MemoryEstimateRequest(1, 1) { Text = input }));
            NotSupportedException load = await Assert.ThrowsAsync<NotSupportedException>(() =>
                engine.Text.GenerateAsync(spec, input));
            Assert.Equal(preview.Message, load.Message);
            Assert.Contains(warm && device == "cpu" ? "RAM budget" : "moss_vl", load.Message);
            Assert.Null(slot.Backend);
            Assert.Equal(warm ? path : null, slot.LoadedPath);
        }
        finally
        {
            slot.MossVl = null;
            slot.LoadedPath = null;
        }
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void BareAutoUsesTheServerAllowlistAndStillChecksFallback(bool preview)
    {
        using InferenceEngine engine = new("auto", new EngineOptions { Memory = new() { Devices = ["cuda:61329"] } });
        TextService service = (TextService)engine.Text;
        TextRequest request = new() { Messages = [], Device = " Auto " };
        Assert.Equal("cuda:61329", service.ResolveAuto(null, request, preview).Device);
        Assert.Throws<ArgumentException>(() => service.ResolveAuto(null, request with { Device = "cuda:0" }, preview));
        using InferenceEngine cpu = new("cpu", new EngineOptions { Memory = new() { CpuFallback = "off" } });
        Assert.Throws<ArgumentException>(() => ((TextService)cpu.Text).ResolveAuto(null, request, preview));
    }

    [Theory]
    [InlineData(null)]
    [InlineData("auto")]
    public void RenamedCheckpointsParticipateInAutoFallbackAndPlacementGates(string? device)
    {
        string looped = WriteHeader("looped.bin", "nanbeige");
        using InferenceEngine engine = new("auto", new EngineOptions { Memory = new() { Devices = ["cuda:2", "cuda:3"] } });
        TextService service = (TextService)engine.Text;
        TextRequest input = new() { Messages = [], Device = device, Placement = "auto", Memory = new() { RamLimit = "1GiB" } };
        Assert.Equal("cpu", service.ResolveAuto(looped, input, preview: true).Device);
        Assert.Equal("cpu", service.ResolveAuto(looped, input, preview: false).Device);

        string dense = WriteHeader("dense", "llama");
        MemoryPolicy allowed = new() { Devices = ["cuda:2", "cuda:3"] };
        Assert.Equal([2, 3], service.LoadGateOrdinalsFor(new TextDeviceSlot(), "cuda:2", dense, allowed).OrderBy(i => i));
    }

    [Fact]
    public void OtherFormatsAndDirectoriesStayOutsideGgufDispatch()
    {
        string safe = Path.Combine(_root.FullName, "model.safetensors");
        File.WriteAllBytes(safe, [2, 0, 0, 0, 0, 0, 0, 0, (byte)'{', (byte)'}']);
        Assert.False(TextService.IsGgufCheckpoint(safe));
        Assert.False(TextService.IsGgufCheckpoint(_root.FullName));
        Assert.False(TextService.IsGgufCheckpoint(Path.Combine(_root.FullName, "missing.gguf")));
        Assert.True(TextService.IsGgufCheckpoint(WriteHeader("MODEL.GGUF", "llama")));
    }
}
