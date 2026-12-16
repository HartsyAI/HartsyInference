using HartsyInference.Core.Exceptions;
using HartsyInference.Engine;
using HartsyInference.Engine.Dispatch;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>The decision service reads a release directory as Nemotron Decision or as Clef from the files it holds, not from the model name.</summary>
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
    public async Task ANemotronConfigWithoutTheDecisionContract_IsNotMistakenForOne()
    {
        File.WriteAllText(Path.Combine(_directory, "config.json"), """{"architectures":["NemotronForDecision"]}""");

        await Assert.ThrowsAsync<HartsyInferenceException>(Decide);
    }
}
