using HartsyInference.Core.Exceptions;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.Models.Ergo;
using HartsyInference.ModelAssets.Checkpoints;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>The Ergo Text path on a tiny directory (the checkpoint the LLM parity tests use, with the tiny tokenizer and Ergo's own template and tokenizer config): probing, the support gate, the refusals,
/// the admission, and a request served through the engine's Text service on the CPU.</summary>
public sealed class ErgoTextPathTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), "hartsy-ergo-text-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        if (Directory.Exists(_root)) Directory.Delete(_root, recursive: true);
    }

    private static string Fixture(params string[] parts) => Path.Combine([AppContext.BaseDirectory, "Fixtures", "Ergo", .. parts]);

    /// <summary>A directory of <paramref name="layout"/> with everything the Text path needs; <paramref name="without"/> leaves one file out.</summary>
    private string Directory_(string layout, string? without = null)
    {
        string dir = Path.Combine(_root, layout + "-" + (without ?? "all"));
        Directory.CreateDirectory(dir);
        foreach (string file in Directory.EnumerateFiles(Fixture("tiny", layout))) File.Copy(file, Path.Combine(dir, Path.GetFileName(file)));
        File.Copy(Fixture("tokenizer_tiny.json"), Path.Combine(dir, "tokenizer.json"));
        File.Copy(Fixture("chat_template.jinja"), Path.Combine(dir, "chat_template.jinja"));
        File.Copy(Fixture("tokenizer_config.json"), Path.Combine(dir, "tokenizer_config.json"));
        if (without is not null) File.Delete(Path.Combine(dir, without));
        return dir;
    }

    private static HfCheckpointInfo Probe(string dir) => HfCheckpointDirectory.TryProbe(dir) ?? throw new InvalidOperationException("not probed as a Hugging Face checkpoint");

    [Theory]
    [InlineData("bf16")]
    [InlineData("mxfp4")]
    public void TheDirectory_IsRecognisedAsErgo_AndPassesTheSupportGate(string layout)
    {
        HfCheckpointInfo info = Probe(Directory_(layout));

        Assert.Equal("ergo", info.ModelType);
        Assert.True(HfTextDirectoryLoader.IsErgo(info));
        HfTextDirectoryLoader.RequireSupported(info);
    }

    [Theory]
    [InlineData("chat_template.jinja")]
    [InlineData("tokenizer.json")]
    [InlineData("tokenizer_config.json")]
    [InlineData("model.safetensors.index.json")]
    public void AMissingFile_IsRefusedByName_BeforeAnythingIsUnloaded(string missing)
    {
        HfCheckpointInfo info = Probe(Directory_("mxfp4"));
        File.Delete(Path.Combine(info.Root, missing));
        HfCheckpointInfo changed = HfCheckpointDirectory.TryProbe(info.Root) ?? info;

        HartsyInferenceException ex = Assert.Throws<HartsyInferenceException>(() => HfTextDirectoryLoader.RequireSupported(changed));

        Assert.Contains(missing == "model.safetensors.index.json" ? "index" : missing, ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void ALayoutTheEngineDoesNotImplement_IsRefusedByNameAtTheGate()
    {
        string dir = Directory_("mxfp4");
        string config = File.ReadAllText(Path.Combine(dir, "config.json")).Replace("\"moe_latent_size\": 0", "\"moe_latent_size\": 64");
        File.WriteAllText(Path.Combine(dir, "config.json"), config);

        HartsyInferenceException ex = Assert.Throws<HartsyInferenceException>(() => HfTextDirectoryLoader.RequireSupported(Probe(dir)));

        Assert.Contains("moe_latent_size", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void TensorParallelism_AndNonCudaSplits_AreRefusedByName()
    {
        Assert.Throws<NotSupportedException>(() => TextService.RequireRunnableErgoPlacement(["cuda:0"], tensorParallelDegree: 2));
        NotSupportedException split = Assert.Throws<NotSupportedException>(() => TextService.RequireRunnableErgoPlacement(["cuda:0", "vulkan:0"], 1));
        Assert.Contains("CUDA devices only", split.Message, StringComparison.Ordinal);
        Assert.Throws<NotSupportedException>(() => TextService.RequireRunnableErgoPlacement(["vulkan:0"], 1));
        TextService.RequireRunnableErgoPlacement(["cpu"], 1);
        TextService.RequireRunnableErgoPlacement(["cuda:0"], 1);
        TextService.RequireRunnableErgoPlacement(["cuda:0", "cuda:1"], 1);
    }

    [Fact]
    public void TheAdmission_RefusesARequestOverTheContextLimit_ByName_AndAdmitsOneWithin()
    {
        ErgoHfConfig config = ErgoHfConfig.Load(Fixture("tiny", "mxfp4", "config.json"));
        ErgoAdmission admission = ErgoAdmission.For(config, maxContextTokens: 100);

        Assert.Null(admission.Check(promptTokens: 60, maxNewTokens: 39));
        string? refusal = admission.Check(promptTokens: 60, maxNewTokens: 40);
        Assert.NotNull(refusal);
        Assert.Contains("admits at most 100 tokens", refusal, StringComparison.Ordinal);
        Assert.Throws<HartsyInferenceException>(() => admission.Require(1000, 1));
        // 2 (K and V) x 2 KV heads x 16 head_dim x 4 bytes of F32 per token per layer.
        Assert.Equal(256, admission.KvBytesPerTokenPerLayer);
        Assert.Equal(100, ErgoAdmission.For(config, maxContextTokens: 1_000_000).MaxContextTokens > config.MaxPositionEmbeddings ? 0 : 100);
    }

    [Theory]
    [InlineData("bf16")]
    [InlineData("mxfp4")]
    public async Task ARequest_IsServedThroughTheTextService_OnTheCpu(string layout)
    {
        string dir = Directory_(layout);
        using InferenceEngine engine = new("cpu");
        ModelSpec spec = new() { Requested = dir, Modality = Modality.Text, LocalPath = dir };
        TextRequest request = new()
        {
            Messages = [new TextMessage { Role = TextRole.User, Content = "hello\n\nthere" }],
            Device = "cpu",
            Temperature = 0,
            MaxTokens = 6,
        };

        TextResult result = await engine.Text.GenerateAsync(spec, request);

        Assert.True(result.PromptTokens > 20, $"the rendered prompt is {result.PromptTokens} tokens");
        Assert.InRange(result.CompletionTokens, 1, 6);
        // The reply is parsed by its control-token ids: no marker literal reaches the text or the reasoning.
        Assert.DoesNotContain("<ctrl", result.Text + result.Reasoning, StringComparison.Ordinal);
        Assert.DoesNotContain("<eos>", result.Text + result.Reasoning, StringComparison.Ordinal);
    }

    [Fact]
    public async Task ARequestOverTheContextLimit_IsRefusedByName_AndTheModelStaysUsable()
    {
        string dir = Directory_("mxfp4");
        using InferenceEngine engine = new("cpu");
        ModelSpec spec = new() { Requested = dir, Modality = Modality.Text, LocalPath = dir };
        TextRequest tooLong = new() { Messages = [new TextMessage { Role = TextRole.User, Content = "hi" }], Device = "cpu", Temperature = 0, MaxTokens = 100_000 };
        TextRequest fine = tooLong with { MaxTokens = 2 };

        HartsyInferenceException ex = await Assert.ThrowsAsync<HartsyInferenceException>(() => engine.Text.GenerateAsync(spec, tooLong));
        TextResult after = await engine.Text.GenerateAsync(spec, fine);

        Assert.Contains("admits at most", ex.Message, StringComparison.Ordinal);
        Assert.InRange(after.CompletionTokens, 1, 2);
    }
}
