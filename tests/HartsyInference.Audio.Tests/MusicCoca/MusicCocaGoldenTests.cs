using HartsyInference.Audio.Models.MusicCoca;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.MusicCoca;

/// <summary>The engine's MusicCoCa text path against the token lists in upstream's <c>tests/test_musiccoca.py</c>
/// (magenta/magenta-realtime @ 2adbefaa), which upstream computes with LiteRT on google/magenta-realtime-3 @ d432ee58.
/// The style tokens are the end of the whole chain (tokenizer, text tower, mapper, normalize, 12-level argmin), so a
/// match is strong evidence; a near tie in one level would show as a single differing token.</summary>
[Trait("Category", "Integration")]
public sealed class MusicCocaGoldenTests
{
    internal const string Directory = @"E:\Models\magenta-realtime-3\resources\musiccoca";
    internal const string Probe = Directory + @"\text_encoder.tflite";

    private readonly ITestOutputHelper _output;

    public MusicCocaGoldenTests(ITestOutputHelper output) => _output = output;

    /// <summary>Prompt, tokens without the mapper, tokens with the mapper at seed 0.</summary>
    internal static readonly (string Prompt, int[] Plain, int[] Mapped)[] Goldens =
    [
        ("a jazz piano trio", [555, 267, 511, 181, 700, 612, 531, 222, 66, 350, 740, 357],
            [555, 333, 237, 468, 451, 244, 82, 624, 719, 466, 168, 601]),
        ("heavy metal guitar riff", [322, 0, 613, 476, 823, 518, 769, 425, 970, 840, 986, 278],
            [270, 797, 578, 144, 653, 254, 942, 760, 89, 390, 437, 303]),
        ("ambient electronic", [796, 540, 708, 572, 505, 66, 387, 947, 101, 204, 139, 440],
            [369, 867, 202, 38, 413, 255, 213, 905, 340, 893, 300, 725]),
        ("disco funk", [660, 597, 771, 56, 264, 215, 748, 497, 175, 934, 902, 175],
            [660, 1016, 208, 530, 589, 702, 376, 54, 203, 444, 36, 246]),
    ];

    [PresentFileFact(Probe)]
    public void StyleTokens_MatchUpstreamGoldens()
    {
        IBackend backend = new CpuBackend();
        using MusicCocaTextModel model = new(Directory);
        List<string> mismatches = [];

        foreach ((string prompt, int[] plain, int[] mapped) in Goldens)
        {
            int[] tokens = model.Tokenize(backend, model.Embed(backend, prompt));
            int[] mappedTokens = model.Tokenize(backend, model.Embed(backend, prompt, mapperSeed: 0));
            _output.WriteLine($"{prompt}: [{string.Join(',', tokens)}] mapper [{string.Join(',', mappedTokens)}]");
            if (!tokens.SequenceEqual(plain))
            {
                mismatches.Add($"{prompt} (no mapper)");
            }
            if (!mappedTokens.SequenceEqual(mapped))
            {
                mismatches.Add($"{prompt} (mapper seed 0)");
            }
        }

        Assert.Empty(mismatches);
    }
}
