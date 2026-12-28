using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Generation;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

/// <summary>Directory loaders must check restrictions before opening weights or using a previously loaded runner.</summary>
public sealed class DirectoryMemoryPolicyTests
{
    private static bool Check(string type, MemoryPolicy policy, string device = "cuda:0", string? placement = "auto",
        IReadOnlyList<string>? stages = null) =>
        HfTextDirectoryLoader.ValidateDirectoryPolicy(new HfCheckpointInfo("fixture", "config.json", null, null, type, null),
            policy, device, placement, stages ?? [], static _ => null);

    [Fact]
    public void StreamingOptInUsesTheSameBudgetWithoutRelaxingHostLimits()
    {
        string[] devices = ["cuda:1"];
        MemoryPolicy policy = new() { RamLimit = "12GiB", Devices = devices };
        EngineOptions options = EngineOptions.ForMemory(policy, "16.5GiB");
        devices[0] = "cuda:0";
        Assert.Equal(12L << 30, options.Memory!.RamLimitBytes);
        Assert.Equal("cuda:1", Assert.Single(options.Memory.Devices!));
        Assert.Equal(33L << 29, options.Hy4FlashStreamingBudgetBytes);
        Assert.Equal(options.Hy4FlashStreamingBudgetBytes, options.Ling33FlashStreamingBudgetBytes);
        Assert.Equal(options.Hy4FlashStreamingBudgetBytes, options.Glm54StreamingBudgetBytes);
        Assert.Null(EngineOptions.ForMemory(policy, null).Glm54StreamingBudgetBytes);
    }

    [Theory]
    [InlineData("auto")]
    [InlineData("0")]
    [InlineData("0.5")]
    [InlineData("1GB")]
    [InlineData("")]
    public void StreamingNeedsAnExplicitPositiveBudget(string size) =>
        Assert.Throws<ArgumentException>(() => EngineOptions.ForMemory(null, size));

    [Fact]
    public void ManualCudaChecksOnlyTheRanksTheDirectoryWillUse()
    {
        List<int> probes = [];
        bool CheckLive(string type, string device, MemoryPolicy policy, params string[] stages) =>
            HfTextDirectoryLoader.ValidateDirectoryPolicy(new HfCheckpointInfo("fixture", "config.json", null, null, type, null),
                policy, device, "auto", stages, ordinal =>
                {
                    probes.Add(ordinal);
                    return BackendFactory.CudaKernelRefusal(ordinal, ordinal == 1 ? 61 : 80);
                });
        Assert.True(CheckLive("deepseek_v41", "cuda:1", new()));
        Assert.Throws<ArgumentException>(() => CheckLive("maxwell_moe", "cuda:1", new() { Devices = ["cuda:0"] }));
        Assert.Empty(probes);
        Assert.Throws<NotSupportedException>(() => CheckLive("maxwell_moe", "cuda:1", new()));
        Assert.Equal([1], probes);
        probes.Clear();
        Assert.Throws<NotSupportedException>(() => CheckLive("kimi_k31", "cuda:0", new(), "cuda:0", "cuda:1"));
        Assert.Equal([0, 1], probes);
    }

    [Theory]
    [InlineData("maxwell_moe")]
    [InlineData("ernie5_5_moe")]
    [InlineData("glm5_next")]
    [InlineData("moss_vl")]
    [InlineData("deepseek_vl_v2")]
    public void UnprofiledLoadersRejectUnverifiableLimitsAndOffloadRestrictions(string type)
    {
        Assert.False(Check(type, new() { Devices = ["cuda:0"], MultiGpu = "off" }));
        Assert.Throws<NotSupportedException>(() => Check(type, new() { VramLimit = "1" }));
        Assert.Throws<NotSupportedException>(() => Check(type, new() { VramReserve = "1GiB" }));
        Assert.Throws<NotSupportedException>(() => Check(type, new() { RamLimit = "1" }));
        Assert.Throws<NotSupportedException>(() => Check(type, new() { RamReserve = "1GiB" }, "cpu"));
        Assert.Throws<NotSupportedException>(() => Check(type, new() { PinnedRamLimit = "0" }));
        Assert.Throws<NotSupportedException>(() => Check(type, new() { CpuOffload = "off" }));
        Assert.Throws<NotSupportedException>(() => Check(type, new() { StorageOffload = "off" }));
        Assert.Throws<NotSupportedException>(() => Check(type, new() { Mode = "gpu" }));
        Assert.Throws<NotSupportedException>(() => Check(type, new(), placement: "offload"));
        Assert.Throws<ArgumentException>(() => Check(type, new() { CpuCompute = "off" }, "cpu"));
    }

    [Fact]
    public void CacheLimitsAndStageRestrictionsApplyToTheActualDirectoryExecutor()
    {
        const string ernie = "ernie5_5_moe";
        Assert.Throws<NotSupportedException>(() => Check(ernie, new() { ExpertCacheVram = "0" }));
        Assert.Throws<NotSupportedException>(() => Check("maxwell_moe", new() { ExpertCacheRam = "1GiB" }));
        Assert.Throws<ArgumentException>(() => Check(ernie, new() { Devices = ["cuda:0"] }, "cuda:0+cuda:1"));
        Assert.Throws<ArgumentException>(() => Check(ernie, new() { MultiGpu = "off" }, stages: ["cuda:0", "cuda:1"]));
        Assert.Throws<ArgumentException>(() => Check(ernie, new() { PrimaryDevice = "cuda:1" }, stages: ["cuda:0", "cuda:1"]));
        Assert.Throws<NotSupportedException>(() => Check(ernie, new() { SplitMode = "layer" }));
        Assert.False(Check(ernie, new() { SplitMode = "layer", CpuOffload = "off", StorageOffload = "off" },
            "cuda:0+cuda:1", "split"));
        Assert.False(Check("kimi_k31", new() { SplitMode = "tensor" }, stages: ["cuda:0", "cuda:1"]));
        Assert.True(Check("deepseek_v41", new() { RamLimit = "24GiB" }, "cpu"));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task ServerBudgetRefusesBeforeWarmReuseOrEvictionAndAgreesWithPreview(bool sameModel)
    {
        DirectoryInfo root = Directory.CreateTempSubdirectory("hartsy-directory-policy-");
        try
        {
            File.WriteAllText(Path.Combine(root.FullName, "config.json"), """{"model_type":"maxwell_moe"}""");
            File.WriteAllBytes(Path.Combine(root.FullName, "model.safetensors"), []);
            using InferenceEngine engine = new("cpu", new EngineOptions { Memory = new() { RamLimit = "1" } });
            TextDeviceSlot slot = ((TextService)engine.Text).EnsureSlot("cpu");
            string previous = sameModel ? root.FullName : "previous";
            slot.LoadedPath = previous;
            Resident resident = new();
            slot.HostReference = resident;
            ModelSpec spec = new() { Requested = root.FullName, LocalPath = root.FullName, Modality = Modality.Text };
            TextRequest request = new()
            {
                Messages = [new TextMessage { Role = TextRole.User, Content = "Hello" }],
                MaxTokens = 1, Memory = new() { RamLimit = "auto" },
            };
            NotSupportedException preview = await Assert.ThrowsAsync<NotSupportedException>(() =>
                engine.MemoryEstimation.AssessAsync(spec, new MemoryEstimateRequest(1, 1) { Text = request }));
            NotSupportedException execution = await Assert.ThrowsAsync<NotSupportedException>(() =>
                engine.Text.GenerateAsync(spec, request));
            Assert.Equal(preview.Message, execution.Message);
            Assert.Contains("RAM", execution.Message);
            Assert.Same(resident, slot.HostReference);
            Assert.Equal(previous, slot.LoadedPath);
        }
        finally
        {
            root.Delete(recursive: true);
        }
    }

    private sealed class Resident : IHostReferenceTextModel
    {
        public IGenerationModel Generation => throw new InvalidOperationException();
        public ILlmTokenizer Tokenizer => throw new InvalidOperationException();
        public IChatTemplate Template => throw new InvalidOperationException();
        public void Dispose() { }
    }
}
