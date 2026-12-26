using System.Text;
using HartsyInference.Audio.Phonemizer;
using Xunit;

namespace HartsyInference.Audio.Tests;

public sealed class PiperPhonemeIdMapTests
{
    [Fact]
    public void JoeVowelsMatchPiper15WithOverlappingPrefixes()
    {
        PhonemeIdMap map = Load("""
            {
                "phoneme_id_map": {
                    "a":[14], "e":[18], "o":[27], "ɔ":[54], "ɪ":[74], "ʊ":[100],
                    "aɪ":[161], "aʊ":[162], "ɔɪ":[163], "eɪ":[164], "oʊ":[165]
                },
                "vowel_clusters": [["a","ɪ"],["a","ʊ"],["e","ɪ"],["o","ʊ"],["ɔ","ɪ"]]
            }
            """);

        Assert.Equal([1, 0, 54, 0, 163, 0, 161, 0, 162, 0, 164, 0, 165, 0, 2], map.Encode("ɔɔɪaɪaʊeɪoʊ"));
        Assert.Equal([1, 0, 14, 0, 18, 0, 27, 0, 54, 0, 74, 0, 100, 0, 2], map.Encode("aeoɔ ɪʊ"));
    }

    [Fact]
    public void UnconfiguredPairsCannotOverwriteSingleSymbols()
    {
        PhonemeIdMap config = Load("""{"phoneme_id_map":{"a":[4],"b":[5],"ab":[42]}}""");
        PhonemeIdMap bare = PhonemeIdMap.FromPhonemeMap(new Dictionary<string, int[]> { ["ab"] = [42], ["a"] = [4], ["b"] = [5] });

        Assert.Equal([1, 0, 4, 0, 5, 0, 2], config.Encode("ab"));
        Assert.Equal(config.Encode("ab"), bare.Encode("ab"));
    }

    [Fact]
    public void LongestMatchWinsAndInsertsOnlyOnePadAfterMultipleIds()
    {
        PhonemeIdMap map = Load("""
            {
                "phoneme_id_map": {"^":[7], "_":[8,9], "$":[6], "ab":[40], "abc":[41,42], "a":[10]},
                "vowel_clusters": [["a","b"], ["a","b","c"]]
            }
            """);

        Assert.Equal([7, 8, 9, 41, 42, 8, 9, 40, 8, 9, 10, 8, 9, 6], map.Encode("abcaba"));
    }

    [Fact]
    public void AnUnknownClusterIsSkippedAsOneEvenWhenItsComponentsAreKnown()
    {
        PhonemeIdMap map = Load("""{"phoneme_id_map":{"a":[4],"b":[5]},"vowel_clusters":[["a","b"]]}""");
        Assert.Equal([1, 0, 5, 0, 2], map.Encode("abb"));
    }

    [Fact]
    public void ACodepointMayNeedTwoUtf16Units()
    {
        PhonemeIdMap map = Load("""{"phoneme_id_map":{"𐐀":[3],"𐐀a":[7]},"vowel_clusters":["𐐀a"]}""");
        Assert.Equal([1, 0, 3, 0, 7, 0, 2], map.Encode("𐐀𐐀a"));
    }

    [Theory]
    [InlineData("[]")]
    [InlineData("[\"a\"]")]
    [InlineData("[\"a\",\"\"]")]
    [InlineData("[\"a\",null]")]
    [InlineData("[\"ab\",\"c\"]")]
    public void InvalidClustersFailDuringConfiguration(string malformed)
    {
        string config = "{\"phoneme_id_map\":{},\"vowel_clusters\":[" + malformed + "]}";
        Assert.Throws<System.Text.Json.JsonException>(() => Load(config));
    }

    private static PhonemeIdMap Load(string config)
    {
        using MemoryStream stream = new(Encoding.UTF8.GetBytes(config));
        return PhonemeIdMap.FromPiperConfig(stream);
    }
}
