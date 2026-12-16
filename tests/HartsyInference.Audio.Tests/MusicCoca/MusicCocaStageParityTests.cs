using HartsyInference.Audio.Models.MusicCoca;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.MusicCoca;

/// <summary>Per-stage parity of the engine's MusicCoCa text path on the CPU against upstream's own code: the fixture
/// is written by <c>tools/magenta/dump_musiccoca_text.py</c>, which runs <c>magenta_rt.musiccoca</c>
/// (magenta-realtime @ 2adbefaa) under LiteRT in the <c>hartsy-ref:magenta</c> image on google/magenta-realtime-3
/// @ d432ee58 and records what upstream fed each graph and read back.</summary>
[Trait("Category", "Integration")]
public sealed class MusicCocaStageParityTests
{
    private readonly ITestOutputHelper _output;

    public MusicCocaStageParityTests(ITestOutputHelper output) => _output = output;

    [PresentFileFact(MusicCocaGoldenTests.Probe)]
    public void Tokenizer_MatchesUpstreamIdsForEveryPrompt()
    {
        MusicCocaStages.Reference reference = MusicCocaStages.Load();
        MusicCocaTokenizer tokenizer = new(Path.Combine(MusicCocaGoldenTests.Directory, "spm.model"));
        List<string> mismatches = [];

        for (int p = 0; p < reference.Prompts.Length; p++)
        {
            int[] mine = tokenizer.Encode(reference.Prompts[p]);
            if (!mine.SequenceEqual(reference.Ids[p]))
            {
                mismatches.Add($"{MusicCocaStages.Show(reference.Prompts[p])}: engine [{string.Join(',', mine)}] "
                    + $"upstream [{string.Join(',', reference.Ids[p])}]");
            }
        }

        foreach (string m in mismatches)
        {
            _output.WriteLine(m);
        }
        Assert.Empty(mismatches);
    }

    [PresentFileFact(MusicCocaGoldenTests.Probe)]
    public void Stages_MatchUpstreamOnUpstreamInputs()
    {
        MusicCocaStages.Reference reference = MusicCocaStages.Load();

        MusicCocaStages.Outputs outputs = MusicCocaStages.Run(new CpuBackend(), reference);

        MusicCocaStages.AssertMatchesUpstream(outputs, reference, _output);
    }
}
