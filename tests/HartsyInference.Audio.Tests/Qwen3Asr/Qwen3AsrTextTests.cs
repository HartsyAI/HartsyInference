using System.Text.Json;
using HartsyInference.Audio.Models.Qwen3Asr;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.Audio.Tests.Qwen3Asr;

/// <summary>The Qwen3-ASR text helpers, tokenizer and config reader against upstream: <c>logic_expected.json</c> holds the
/// outputs of the functions of QwenLM/Qwen3-ASR at 7c6daf7 run from their source text, and the ids of the released tokenizer
/// (Hugging Face <c>Qwen2TokenizerFast</c> on the files of Qwen/Qwen3-ForcedAligner-0.6B at c7cbfc2). The <c>released_*</c>
/// fixtures are those checkpoints' own <c>config.json</c> and <c>tokenizer_config.json</c>.</summary>
public sealed class Qwen3AsrTextTests
{
    private static readonly string Dir = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen3Asr");

    private static readonly Lazy<JsonDocument> Expected =
        new(() => JsonDocument.Parse(File.ReadAllText(Path.Combine(Dir, "logic_expected.json"))));

    private static JsonElement Case(string name) => Expected.Value.RootElement.GetProperty(name);

    [Fact]
    public void FixRepetitions_MatchesUpstream()
    {
        foreach (JsonElement c in Case("repetitions").EnumerateArray())
        {
            Assert.Equal(c[1].GetString(), Qwen3AsrText.FixRepetitions(c[0].GetString()!));
        }
    }

    [Fact]
    public void ParseOutput_MatchesUpstream()
    {
        foreach (JsonElement c in Case("parse").EnumerateArray())
        {
            (string language, string text) = Qwen3AsrText.ParseOutput(c[0].GetString());
            Assert.Equal(c[1][0].GetString(), language);
            Assert.Equal(c[1][1].GetString(), text);
        }
        Assert.Equal(("English", "language French<asr_text>x"), Qwen3AsrText.ParseOutput("language French<asr_text>x", "English"));
    }

    [Fact]
    public void SplitWords_MatchesUpstream_AndRefusesJapaneseAndKorean()
    {
        foreach (JsonElement c in Case("tokenize").EnumerateArray())
        {
            string[] expected = [.. c[1].EnumerateArray().Select(e => e.GetString()!)];
            Assert.Equal(expected, Qwen3AsrText.SplitWords(c[0].GetString()!, "English"));
        }
        Assert.Throws<NotSupportedException>(() => Qwen3AsrText.SplitWords("x", "Japanese"));
        Assert.Throws<NotSupportedException>(() => Qwen3AsrText.SplitWords("x", "korean"));
    }

    [Fact]
    public void FixTimestamps_MatchesUpstream()
    {
        foreach (JsonElement c in Case("fix_timestamp").EnumerateArray())
        {
            double[] input = [.. c[0].EnumerateArray().Select(e => e.GetDouble())];
            int[] expected = [.. c[1].EnumerateArray().Select(e => e.GetInt32())];
            Assert.Equal(expected, Qwen3AsrText.FixTimestamps(input));
        }
    }

    [Fact]
    public void SplitAudio_CutsAtTheSameQuietSamples_AsUpstream()
    {
        JsonElement split = Case("split");
        float[] wave = new float[16_000 * 23];
        for (int i = 0; i < wave.Length; i++) wave[i] = (float)(0.1 * Math.Sin(0.37 * i) + 0.05 * Math.Sin(0.011 * i));
        foreach (JsonElement silence in split.GetProperty("silences").EnumerateArray())
        {
            Array.Clear(wave, silence[0].GetInt32(), silence[1].GetInt32() - silence[0].GetInt32());
        }
        foreach (string name in (string[])["long", "short"])
        {
            JsonElement c = split.GetProperty(name);
            IReadOnlyList<(float[] Samples, double OffsetSeconds)> chunks = Qwen3AsrText.SplitAudio(
                wave.AsSpan(0, c[0].GetInt32()), 16_000, split.GetProperty("max_chunk_sec").GetDouble(),
                split.GetProperty("search_expand_sec").GetDouble());
            JsonElement[] expected = [.. c[1].EnumerateArray()];
            Assert.Equal(expected.Length, chunks.Count);
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.Equal(expected[i][0].GetInt32(), chunks[i].Samples.Length);
                Assert.Equal(expected[i][1].GetDouble(), chunks[i].OffsetSeconds, 9);
            }
        }
    }

    [Fact]
    public void NormalizeRange_ScalesOnlyAudioPastFullScale()
    {
        Assert.Equal([0.5f, -0.25f], Qwen3AsrText.NormalizeRange([0.5f, -0.25f]));
        Assert.Equal([1f, -0.5f], Qwen3AsrText.NormalizeRange([4f, -2f]));
    }

    [Fact]
    public void Tokenizer_PromptsAndDecoding_MatchTheReleasedTokenizer()
    {
        JsonElement tok = Case("tokenizer");
        using Qwen3AsrTokenizer tokenizer = new(new Qwen2Tokenizer(),
            Qwen3AsrTokenizer.ReadAddedTokens(File.ReadAllText(Path.Combine(Dir, "released_aligner_tokenizer_config.json"))));
        Assert.Equal(Ints(tok.GetProperty("asr_prompt_ids")), tokenizer.RecognizerPrompt(5));
        string[] words = ["Hello", "there", "Please", "naïve", "isn't", "你", "好"];
        Assert.Equal(Ints(tok.GetProperty("aligner_ids")), tokenizer.AlignerPrompt(2, words));
        Assert.Equal(tok.GetProperty("answer_decoded").GetString(), tokenizer.Decode(Ints(tok.GetProperty("answer_ids"))));
        Assert.Equal(tok.GetProperty("mixed_decoded").GetString(), tokenizer.Decode(Ints(tok.GetProperty("mixed_ids"))));
        int[] forced = tokenizer.RecognizerPrompt(1, forcedLanguage: "English");
        Assert.Equal(151_704, forced[^1]);
    }

    /// <summary>The tokenizer as the recogniser opens it, from checkpoint folders on disk. Skips unless
    /// <c>HARTSY_QWEN3_ASR_TOKENIZER_DIR</c> names a folder with the released <c>vocab.json</c>, <c>merges.txt</c> and the
    /// aligner's <c>tokenizer_config.json</c> (a recogniser or aligner folder).</summary>
    [SkippableTokenizerFolderFact]
    [Trait("Category", "Integration")]
    public void Tokenizer_FromCheckpointFiles_MatchesTheReleasedTokenizer()
    {
        JsonElement tok = Case("tokenizer");
        string folder = Environment.GetEnvironmentVariable(SkippableTokenizerFolderFactAttribute.Variable)!;
        using Qwen3AsrTokenizer tokenizer = Qwen3AsrTokenizer.FromDirectories(folder);
        Assert.Equal(Ints(tok.GetProperty("asr_prompt_ids")), tokenizer.RecognizerPrompt(5));
        Assert.Equal(Ints(tok.GetProperty("aligner_ids")), tokenizer.AlignerPrompt(2, ["Hello", "there", "Please", "naïve", "isn't", "你", "好"]));
        Assert.Equal(tok.GetProperty("answer_decoded").GetString(), tokenizer.Decode(Ints(tok.GetProperty("answer_ids"))));
    }

    [Fact]
    public void Tokenizer_OfTheRecognizerAlone_RefusesTheAlignerPrompt()
    {
        IReadOnlyDictionary<int, (string Content, bool Special)> added =
            Qwen3AsrTokenizer.ReadAddedTokens(File.ReadAllText(Path.Combine(Dir, "released_recognizer_tokenizer_config.json")));
        Assert.False(added.ContainsKey(151_705));
        using Qwen3AsrTokenizer tokenizer = new(new Qwen2Tokenizer(), added);
        Assert.Throws<InvalidOperationException>(() => tokenizer.AlignerPrompt(2, ["Hello"]));
    }

    [Fact]
    public void Config_ReadsTheReleasedRecognizerAndAligner()
    {
        Qwen3AsrConfig asr = Qwen3AsrConfig.FromJson(File.ReadAllText(Path.Combine(Dir, "released_recognizer_config.json")));
        Assert.False(asr.IsForcedAligner);
        Assert.Equal((128, 480, 1024, 16, 24, 2048), (asr.Audio.NumMelBins, asr.Audio.DownsampleHiddenSize, asr.Audio.DModel,
            asr.Audio.Heads, asr.Audio.Layers, asr.Audio.OutputDim));
        Assert.Equal(16, asr.Audio.ConvFrequencyRows);
        Assert.Equal(13, asr.Audio.TokensPerChunk);
        Assert.Equal((2048, 28, 16, 8, 128, 6144, 151_936), (asr.Text.HiddenSize, asr.Text.NumLayers, asr.Text.NumHeads,
            asr.Text.NumKvHeads, asr.Text.HeadDim, asr.Text.IntermediateSize, asr.Text.VocabSize));
        Assert.False(asr.Text.TieWordEmbeddings);
        Assert.Equal((151_676, 151_669, 151_670), (asr.AudioTokenId, asr.AudioStartTokenId, asr.AudioEndTokenId));

        Qwen3AsrConfig aligner = Qwen3AsrConfig.FromJson(File.ReadAllText(Path.Combine(Dir, "released_aligner_config.json")));
        Assert.True(aligner.IsForcedAligner);
        Assert.Equal((5000, 152_064, 1024), (aligner.Text.VocabSize, aligner.EmbeddingRows, aligner.Text.HiddenSize));
        Assert.Equal((151_705, 80d), (aligner.TimestampTokenId, aligner.TimestampSegmentMs));
        Assert.Equal(1024, aligner.Audio.OutputDim);
    }

    [Theory]
    [InlineData(0, 0)]
    [InlineData(1, 1)]
    [InlineData(99, 13)]
    [InlineData(100, 13)]
    [InlineData(101, 14)]
    [InlineData(150, 20)]
    [InlineData(18_000, 2_340)]
    public void AudioTokens_FollowUpstreamLengthFormula(int frames, int tokens)
    {
        Qwen3AsrConfig asr = Qwen3AsrConfig.FromJson(File.ReadAllText(Path.Combine(Dir, "released_recognizer_config.json")));
        Assert.Equal(tokens, asr.Audio.AudioTokens(frames));
    }

    private static int[] Ints(JsonElement array) => [.. array.EnumerateArray().Select(e => e.GetInt32())];
}
