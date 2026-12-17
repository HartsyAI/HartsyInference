using HartsyInference.Core.Exceptions;
using HartsyInference.Engine;
using HartsyInference.Engine.Dispatch;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>The decision service reads a release directory as Nemotron Decision, Clef or Clef-2 from the files it holds, not from the model name.</summary>
public sealed class DecisionServiceRoutingTests : IDisposable
{
    private readonly string _directory = Path.Combine(Path.GetTempPath(), "decision-routing-" + Guid.NewGuid().ToString("N"));

    public DecisionServiceRoutingTests() => Directory.CreateDirectory(_directory);

    public void Dispose() => Directory.Delete(_directory, recursive: true);

    private async Task<string> Decide()
    {
        using InferenceEngine engine = new("cpu");
        return await engine.Decisions.DecideAsync(
            new ModelSpec { Requested = "x", Modality = Modality.Decision, LocalPath = _directory }, """{"state":"s","questions":{"q":{"type":"noul","instructions":"i"}}}""");
    }

    [Fact]
    public async Task ADirectoryNamingNemotronForDecision_IsReadAsANemotronRelease()
    {
        File.WriteAllText(Path.Combine(_directory, "config.json"), """{"architectures":["NemotronForDecision"]}""");
        File.WriteAllText(Path.Combine(_directory, "decision.json"), "{}");

        FileNotFoundException ex = await Assert.ThrowsAsync<FileNotFoundException>(Decide);

        Assert.Contains("not a Nemotron Decision release", ex.Message);
    }

    [Fact]
    public async Task AnyOtherDirectory_IsReadAsAClefRelease()
    {
        File.WriteAllText(Path.Combine(_directory, "config.json"), """{"architectures":["Qwen3_5ForConditionalGeneration"]}""");

        HartsyInferenceException ex = await Assert.ThrowsAsync<HartsyInferenceException>(Decide);

        Assert.Contains("not a Clef release", ex.Message);
    }

    [Fact]
    public async Task AQwen4Directory_IsReadAsAClef2Release()
    {
        File.WriteAllText(Path.Combine(_directory, "config.json"), """{"architectures":["Qwen4MoeForConditionalGeneration"],"model_type":"qwen4_moe"}""");

        HartsyInferenceException ex = await Assert.ThrowsAsync<HartsyInferenceException>(Decide);

        Assert.Contains("not a Clef-2 release", ex.Message);
    }

    [Fact]
    public async Task ANemotronConfigWithoutTheDecisionContract_IsRefusedNamingTheMissingFile()
    {
        File.WriteAllText(Path.Combine(_directory, "config.json"), """{"architectures":["NemotronForDecision"]}""");
        File.WriteAllBytes(Path.Combine(_directory, "model.safetensors"), []);

        FileNotFoundException ex = await Assert.ThrowsAsync<FileNotFoundException>(Decide);

        Assert.Contains("'decision.json' is missing", ex.Message);
    }

    [Fact]
    public async Task AnUnknownArchitecture_IsRefusedByName()
    {
        File.WriteAllText(Path.Combine(_directory, "config.json"), """{"architectures":["SomethingElseForDecision"]}""");

        HartsyInferenceException ex = await Assert.ThrowsAsync<HartsyInferenceException>(Decide);

        Assert.Contains("SomethingElseForDecision", ex.Message);
    }
}
