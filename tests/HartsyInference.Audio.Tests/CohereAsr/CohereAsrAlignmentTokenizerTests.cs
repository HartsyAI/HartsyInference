using System.Text.Json;
using HartsyInference.Audio.Models.CohereAsr;
using HartsyInference.Audio.Tests.VoiceIsolator;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.CohereAsr;

/// <summary>The words the aligner times, split and normalized as upstream does, on the 28 transcripts in the model repo's <c>samples.json</c> (14 languages):
/// the words that hold labels must be, in order, the words upstream timed. Needs the tokenizers only, not the weights.
///
/// <para>One known difference: for Japanese and Chinese, the outputs recorded in <c>samples.json</c> leave out every character the decoder tokenizer has no
/// piece for (a run of byte-fallback pieces: 磁, 飞, 玛 ...), while <c>processing_cohere_asr_v2.py</c> at the pinned transformers commit joins such a run back into its characters
/// and times each one, as this port does. The recorded words are therefore checked as an ordered subsequence of ours there, and equal everywhere else.</para></summary>
public sealed class CohereAsrAlignmentTokenizerTests(ITestOutputHelper output)
{
    [RealWeightsFact("HARTSY_COHERE_ASR_DIR")]
    public void Words_MatchTheWordsUpstreamTimed_OnAllTranscripts()
    {
        string folder = Environment.GetEnvironmentVariable("HARTSY_COHERE_ASR_DIR")!;
        CohereAsrAlignmentTokenizer tokenizer = CohereAsrAlignmentTokenizer.FromFolder(folder);
        using JsonDocument samples = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(folder, "tests", "samples.json")));
        int clips = 0, words = 0, mismatches = 0, droppedCharacters = 0;
        foreach (JsonElement sample in samples.RootElement.GetProperty("samples").EnumerateArray())
        {
            string language = sample.GetProperty("language").GetString()!;
            string name = sample.GetProperty("audio").GetString()!;
            foreach (string mode in new[] { "verbatim", "clean" })
            {
                JsonElement output1 = sample.GetProperty("outputs").GetProperty(mode);
                string text = output1.GetProperty("transcript").GetString()!;
                string[] expected = [.. output1.GetProperty("words").EnumerateArray().Select(static w => w[0].GetString()!)];
                string[] actual = [.. tokenizer.Words(text, language is "ja" or "zh").Where(static w => w.Labels.Length > 0).Select(static w => w.Word)];
                clips++;
                words += expected.Length;
                bool noSpace = language is "ja" or "zh";
                if (!expected.SequenceEqual(actual))
                {
                    if (noSpace && IsSubsequence(expected, actual))
                    {
                        droppedCharacters += actual.Length - expected.Length;
                    }
                    else
                    {
                        mismatches++;
                        output.WriteLine($"{name} ({mode}): upstream [{string.Join("|", expected)}] vs ours [{string.Join("|", actual)}]");
                    }
                }
                // Without a language the script decides, and must agree with the language for these clips.
                Assert.Equal(language is "ja" or "zh", CohereAsrAlignmentTokenizer.IsChineseOrJapaneseScript(text));
            }
        }
        output.WriteLine($"{clips} transcripts, {words} words, {mismatches} transcripts with a different word list; {droppedCharacters} out-of-vocabulary characters that samples.json leaves out and we time.");
        Assert.Equal(0, mismatches);
    }

    private static bool IsSubsequence(string[] sub, string[] full)
    {
        int next = 0;
        foreach (string word in full)
        {
            if (next < sub.Length && sub[next] == word)
            {
                next++;
            }
        }
        return next == sub.Length;
    }

    [RealWeightsFact("HARTSY_COHERE_ASR_DIR")]
    public void Labels_DropPunctuation_CaseFold_AndKeepDecimals()
    {
        CohereAsrAlignmentTokenizer tokenizer = CohereAsrAlignmentTokenizer.FromFolder(Environment.GetEnvironmentVariable("HARTSY_COHERE_ASR_DIR")!);
        // Punctuation alone has no labels; case and "ß" fold; a decimal point between digits stays, a full stop does not.
        (string Word, int[] Labels)[] spoken = [.. tokenizer.Words("Hello, WORLD! — 3.14 Straße.", noSpace: false)];
        Assert.Equal(["Hello,", "WORLD!", "—", "3.14", "Straße."], spoken.Select(static w => w.Word));
        Assert.Empty(spoken[2].Labels);
        Assert.Equal(spoken[0].Labels, tokenizer.Words("hello", false)[0].Labels);
        Assert.Equal(spoken[1].Labels, tokenizer.Words("world", false)[0].Labels);
        Assert.Equal(tokenizer.Words("strasse", false)[0].Labels, spoken[4].Labels);
        Assert.NotEqual(tokenizer.Words("314", false)[0].Labels, spoken[3].Labels);
        Assert.DoesNotContain(tokenizer.BlankId, spoken.SelectMany(static w => w.Labels));
    }

    /// <summary>The ids of the 27 strings the <c>tokenizers</c> library (0.23.3, see <c>make_charsmap_cases.py</c>) encoded: the normalizer and the BPE together.</summary>
    [RealWeightsFact("HARTSY_COHERE_ASR_DIR")]
    public void Encode_GivesTheIdsTheTokenizersLibraryGave_OnEveryFixtureCase()
    {
        CohereAsrAlignmentTokenizer tokenizer = CohereAsrAlignmentTokenizer.FromFolder(Environment.GetEnvironmentVariable("HARTSY_COHERE_ASR_DIR")!);
        using JsonDocument cases = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(AppContext.BaseDirectory, "Fixtures", "CohereAsr", "charsmap_cases.json")));
        int count = 0;
        foreach (JsonElement c in cases.RootElement.EnumerateArray())
        {
            string text = c.GetProperty("text").GetString()!;
            int[] expected = [.. c.GetProperty("ids").EnumerateArray().Select(static id => id.GetInt32())];
            Assert.True(expected.SequenceEqual(tokenizer.Encode(text)), $"ids differ for \"{text}\"");
            count++;
        }
        Assert.Equal(27, count);
    }

    [Fact]
    public void ChineseOrJapaneseScript_NeedsMostLettersToBeHanOrKana()
    {
        Assert.True(CohereAsrAlignmentTokenizer.IsChineseOrJapaneseScript("ロスB数が小さいほど、"));
        Assert.True(CohereAsrAlignmentTokenizer.IsChineseOrJapaneseScript("今天天气很好"));
        Assert.False(CohereAsrAlignmentTokenizer.IsChineseOrJapaneseScript("Hello 世界 and more words"));
        Assert.False(CohereAsrAlignmentTokenizer.IsChineseOrJapaneseScript("لا تجعل القماش"));
        Assert.False(CohereAsrAlignmentTokenizer.IsChineseOrJapaneseScript(string.Empty));
    }
}
