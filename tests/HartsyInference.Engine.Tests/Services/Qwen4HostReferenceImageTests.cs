using HartsyInference.Engine;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using Xunit;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>A Qwen4 safetensors directory runs on the host reference, whose text route takes no image: an image request is refused by name
/// rather than answered with the image dropped.</summary>
public sealed class Qwen4HostReferenceImageTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "qwen4-hostref-image-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        if (Directory.Exists(_dir)) Directory.Delete(_dir, recursive: true);
    }

    [Fact]
    public async Task ImageRequest_OnASafetensorsDirectory_IsRefusedByName()
    {
        string llmFixtures = LlmFixtures();
        Directory.CreateDirectory(_dir);
        foreach (string file in Directory.GetFiles(Path.Combine(llmFixtures, "tiny", "model")))
            File.Copy(file, Path.Combine(_dir, Path.GetFileName(file)));
        File.Copy(Path.Combine(llmFixtures, "chat", "tiktoken.model"), Path.Combine(_dir, "tiktoken.model"));
        using InferenceEngine engine = new("cpu");
        ModelSpec spec = new() { Requested = _dir, Modality = Modality.Text, LocalPath = _dir };
        ImageData image = new() { Rgb = new byte[8 * 8 * 3], Width = 8, Height = 8 };
        TextRequest request = new()
        {
            Messages = [new TextMessage { Role = TextRole.User, Content = "what is this?", Images = [image] }],
            Device = "cpu",
            Temperature = 0,
            MaxTokens = 2,
        };

        Exception ex = await Assert.ThrowsAnyAsync<Exception>(() => engine.Text.GenerateAsync(spec, request));

        Assert.Contains("runs on the host reference", ex.Message);
        Assert.Contains("refused rather than dropped", ex.Message);
    }

    /// <summary>The Qwen4 fixtures the LLM tests commit.</summary>
    private static string LlmFixtures()
    {
        for (string? dir = AppContext.BaseDirectory; dir is not null; dir = Path.GetDirectoryName(dir))
        {
            string candidate = Path.Combine(dir, "tests", "HartsyInference.LLM.Tests", "Fixtures", "Qwen4");
            if (File.Exists(Path.Combine(candidate, "chat", "tiktoken.model"))) return candidate;
        }
        throw new DirectoryNotFoundException("tests/HartsyInference.LLM.Tests/Fixtures/Qwen4 is not in the repository.");
    }
}
