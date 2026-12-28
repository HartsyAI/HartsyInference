using System.Reflection;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Requests;
using Xunit;

namespace HartsyInference.Engine.Tests.Audio.Music;

/// <summary>A new <see cref="MusicRequest"/> property must be either a row of the validator's table (so a family that does not read it is told) or named here with the reason it needs none.</summary>
public sealed class MusicRequestRuleCoverageTests
{
    private static readonly Dictionary<string, string> Exempt = new(StringComparer.Ordinal)
    {
        [nameof(MusicRequest.Prompt)] = "every family reads it",
        [nameof(MusicRequest.Duration)] = "checked against the family's limit, not by an input row",
        [nameof(MusicRequest.Seed)] = "every family reads it",
        [nameof(MusicRequest.WavFormat)] = "the service writes the WAV for every family",
        [nameof(MusicRequest.Memory)] = "validated by the engine before opening any model runner",
        [nameof(MusicRequest.Vram)] = "an engine lever, not a model input",
        [nameof(MusicRequest.Settings)] = "an engine setting, not a model input",
        [nameof(MusicRequest.RepaintStart)] = "only meaningful with Repaint, which has a row",
        [nameof(MusicRequest.RepaintEnd)] = "only meaningful with Repaint, which has a row",
        [nameof(MusicRequest.ReferenceStartSeconds)] = "only meaningful with ReferenceAudio, which has a row",
        [nameof(MusicRequest.ReferenceEndSeconds)] = "only meaningful with ReferenceAudio, which has a row",
        [nameof(MusicRequest.LmTemperature)] = "follows LmModel, which has a row",
        [nameof(MusicRequest.LmCfgScale)] = "follows LmModel, which has a row",
        [nameof(MusicRequest.LmTopK)] = "follows LmModel, which has a row",
        [nameof(MusicRequest.LmTopP)] = "follows LmModel, which has a row",
        [nameof(MusicRequest.LmNegativePrompt)] = "follows LmModel, which has a row",
        [nameof(MusicRequest.Thinking)] = "follows LmModel, which has a row",
    };

    /// <summary>The public properties that are neither a table row nor exempt.</summary>
    private static List<string> Unlisted(IEnumerable<string> ruleNames)
    {
        HashSet<string> listed = [.. ruleNames];
        return [.. typeof(MusicRequest).GetProperties(BindingFlags.Public | BindingFlags.Instance)
            .Select(p => p.Name)
            .Where(name => !listed.Contains(name) && !Exempt.ContainsKey(name))];
    }

    [Fact]
    public void EveryPropertyIsARowOrExemptWithAReason()
    {
        Assert.True(Unlisted(MusicRequestValidator.RuleNames).Count == 0,
            "MusicRequest properties with no validator row and no exemption: "
            + string.Join(", ", Unlisted(MusicRequestValidator.RuleNames))
            + ". Add a row to MusicRequestValidator, or list the property in this test with the reason it needs none.");
    }

    [Fact]
    public void ARemovedRowIsNamedByTheCheck()
    {
        List<string> missing = Unlisted(MusicRequestValidator.RuleNames.Where(name => name != nameof(MusicRequest.Bpm)));

        Assert.Equal([nameof(MusicRequest.Bpm)], missing);
    }

    [Fact]
    public void NoExemptionNamesAPropertyThatIsGoneOrThatHasARow()
    {
        string[] properties = [.. typeof(MusicRequest).GetProperties().Select(p => p.Name)];

        Assert.All(Exempt.Keys, name => Assert.Contains(name, properties));
        Assert.Empty(Exempt.Keys.Intersect(MusicRequestValidator.RuleNames));
    }
}
