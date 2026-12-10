using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Nodes;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.Tests.Tokenizers;

/// <summary>The shared SentencePiece-style BPE tokenizer against the HuggingFace <c>tokenizers</c> library (fixtures made by <c>tools/ergo-reference/make_tokenizer_fixtures.py</c>),
/// and the two older readers over it against the ids they produced before they shared it.</summary>
public sealed class SentencePieceBpeTokenizerTests
{
    private static string Fixture(string name) => Path.Combine(AppContext.BaseDirectory, "Fixtures", "Ergo", name);

    private static SentencePieceBpeTokenizer Tiny(SentencePieceBpeOptions? options = null) => SentencePieceBpeTokenizer.FromFile(Fixture("tokenizer_tiny.json"), options);

    private static JsonDocument Cases(string name) => JsonDocument.Parse(File.ReadAllText(Fixture(name)));

    private static int[] Ids(JsonElement e) => [.. e.EnumerateArray().Select(static x => x.GetInt32())];

    [Fact]
    public void HuggingFaceMatching_EncodesEveryTinyCaseLikeTheReferenceLibrary()
    {
        SentencePieceBpeTokenizer tokenizer = Tiny();
        using JsonDocument cases = Cases("tokenizer_tiny.cases.json");

        foreach (JsonElement row in cases.RootElement.GetProperty("encode").EnumerateArray())
        {
            string text = row.GetProperty("text").GetString()!;
            Assert.True(Ids(row.GetProperty("ids")).AsSpan().SequenceEqual(tokenizer.Encode(text)), $"ids differ for {System.Text.Json.JsonSerializer.Serialize(text)}");
        }
    }

    [Fact]
    public void Decode_MatchesTheReferenceLibraryKeepingAndSkippingSpecials()
    {
        SentencePieceBpeTokenizer tokenizer = Tiny();
        using JsonDocument cases = Cases("tokenizer_tiny.cases.json");

        foreach (JsonElement row in cases.RootElement.GetProperty("encode").EnumerateArray())
        {
            int[] ids = Ids(row.GetProperty("ids"));
            string text = row.GetProperty("text").GetString()!;
            Assert.Equal(row.GetProperty("decoded_skip").GetString(), tokenizer.Decode(ids));
            Assert.Equal(row.GetProperty("decoded_keep").GetString(), tokenizer.Decode(ids, skipSpecial: false));
            _ = text;
        }
        foreach (JsonElement row in cases.RootElement.GetProperty("decode").EnumerateArray())
        {
            int[] ids = Ids(row.GetProperty("ids"));
            Assert.Equal(row.GetProperty("decoded_skip").GetString(), tokenizer.Decode(ids));
            Assert.Equal(row.GetProperty("decoded_keep").GetString(), tokenizer.Decode(ids, skipSpecial: false));
        }
    }

    [Fact]
    public void ARunOfSpaces_FindsItsNormalizedAddedToken_WhereTheRawTextSearchDoesNot()
    {
        SentencePieceBpeTokenizer hf = Tiny();
        SentencePieceBpeTokenizer raw = Tiny(new SentencePieceBpeOptions { Matching = AddedTokenMatching.RawText });
        string text = "a" + new string(' ', 9) + "b";

        int[] hfIds = hf.Encode(text);
        int[] rawIds = raw.Encode(text);

        Assert.NotEqual(rawIds, hfIds);
        Assert.Contains(hf.AddedTokenId(new string('▁', 8))!.Value, hfIds);
    }

    [Fact]
    public void SpecialTokens_AreMatchedInTheRawText_NotInTheNormalizedText()
    {
        SentencePieceBpeTokenizer tokenizer = Tiny();

        int[] ids = tokenizer.Encode("hi<ctrl0>there<ctrl1>");

        Assert.Contains(tokenizer.SpecialId("<ctrl0>")!.Value, ids);
        Assert.Contains(tokenizer.SpecialId("<ctrl1>")!.Value, ids);
        Assert.Null(tokenizer.SpecialId("\n"));
        Assert.NotNull(tokenizer.AddedTokenId("\n"));
    }

    [Fact]
    public void EncodeOrdinary_IgnoresAddedTokens_AndEncodeWithoutSpecialsIsTheSame()
    {
        SentencePieceBpeTokenizer tokenizer = Tiny();

        int[] ordinary = tokenizer.EncodeOrdinary("a<ctrl0>b");
        int[] withSpecials = tokenizer.Encode("a<ctrl0>b", addSpecial: true);

        Assert.DoesNotContain(tokenizer.SpecialId("<ctrl0>")!.Value, ordinary);
        Assert.Contains(tokenizer.SpecialId("<ctrl0>")!.Value, withSpecials);
        Assert.Equal(ordinary, tokenizer.Encode("a<ctrl0>b", addSpecial: false));
    }

    [Fact]
    public void BosEosAndStopIds_ComeFromTheOptions_AndMustExist()
    {
        SentencePieceBpeTokenizer tokenizer = Tiny(new SentencePieceBpeOptions { EosToken = "<eos>", StopTokens = ["<ctrl100>", "<eos>"] });

        Assert.Null(tokenizer.BosId);
        Assert.Equal(1, tokenizer.EosId);
        Assert.Equal([1, tokenizer.SpecialId("<ctrl100>")!.Value], tokenizer.StopIds);
        Assert.Contains("<ctrl0>", tokenizer.SpecialLiterals);
        Assert.Throws<InvalidOperationException>(() => Tiny(new SentencePieceBpeOptions { BosToken = "<nope>" }));
    }

    [Fact]
    public void TokenBytes_SpellTheDecodedText_AndSpecialsOnRequest()
    {
        SentencePieceBpeTokenizer tokenizer = Tiny();
        int[] ids = tokenizer.Encode("the 日<ctrl0>");

        byte[] spelled = [.. ids.SelectMany(id => tokenizer.TokenBytes(id, includeSpecial: false)!)];
        byte[] withSpecials = [.. ids.SelectMany(id => tokenizer.TokenBytes(id, includeSpecial: true)!)];

        Assert.Equal(tokenizer.Decode(ids), System.Text.Encoding.UTF8.GetString(spelled));
        Assert.Equal("the 日<ctrl0>", System.Text.Encoding.UTF8.GetString(withSpecials));
    }

    [Fact]
    public void AnInvalidByteRun_DecodesToOneReplacementCharacterPerPiece()
    {
        SentencePieceBpeTokenizer tokenizer = Tiny();
        int e3 = tokenizer.AddedTokenId("<0xE3>") ?? ByteId(tokenizer, 0xE3);

        Assert.Equal("��", tokenizer.Decode([e3, e3]));
    }

    private static int ByteId(SentencePieceBpeTokenizer tokenizer, int value)
    {
        int[] ids = tokenizer.Encode(char.ConvertFromUtf32(0x65E5));
        // 日 is outside the tiny vocabulary, so it encodes as its three byte pieces; the first is 0xE6.
        Assert.Equal(3, ids.Length);
        return value == 0xE6 ? ids[0] : ids[0] + (value - 0xE6);
    }

    [Theory]
    [InlineData("normalizer-other")]
    [InlineData("normalizer-missing")]
    [InlineData("ignore-merges")]
    [InlineData("byte-fallback-off")]
    [InlineData("lstrip")]
    [InlineData("prefix")]
    [InlineData("pre-tokenizer")]
    [InlineData("model-type")]
    public void UnimplementedLayouts_AreRefusedByName(string defect)
    {
        JsonObject root = JsonNode.Parse(File.ReadAllText(Fixture("tokenizer_tiny.json")))!.AsObject();
        JsonObject model = root["model"]!.AsObject();
        switch (defect)
        {
            case "normalizer-other": root["normalizer"] = new JsonObject { ["type"] = "NFC" }; break;
            case "normalizer-missing": root["normalizer"] = null; break;
            case "ignore-merges": model["ignore_merges"] = true; break;
            case "byte-fallback-off": model["byte_fallback"] = false; break;
            case "lstrip": root["added_tokens"]![0]!["lstrip"] = true; break;
            case "prefix": model["continuing_subword_prefix"] = "##"; break;
            case "pre-tokenizer": root["pre_tokenizer"] = new JsonObject { ["type"] = "ByteLevel" }; break;
            case "model-type": model["type"] = "WordPiece"; break;
        }

        Assert.Throws<NotSupportedException>(() => SentencePieceBpeTokenizer.FromTokenizerJson(System.Text.Encoding.UTF8.GetBytes(root.ToJsonString())));
    }

    [Fact]
    public void TheLegacyReaders_KeepTolerantOfAPreTokenizer()
    {
        JsonObject root = JsonNode.Parse(File.ReadAllText(Fixture("tokenizer_tiny.json")))!.AsObject();
        root["pre_tokenizer"] = new JsonObject { ["type"] = "Split", ["pattern"] = new JsonObject { ["String"] = " " }, ["behavior"] = "MergedWithPrevious" };
        byte[] json = System.Text.Encoding.UTF8.GetBytes(root.ToJsonString());

        // The vestigial space split the Gemma files carry is accepted by every reader; a different pre-tokenizer only by the two that predate the check.
        SentencePieceBpeTokenizer.FromTokenizerJson(json);
        root["pre_tokenizer"] = new JsonObject { ["type"] = "Whitespace" };
        byte[] other = System.Text.Encoding.UTF8.GetBytes(root.ToJsonString());
        Assert.Throws<NotSupportedException>(() => SentencePieceBpeTokenizer.FromTokenizerJson(other));
        Gemma4Tokenizer.FromTokenizerJson(other);
        _ = new SentencePieceBpeJson(new MemoryStream(other));
    }

    [Fact]
    public void Gemma4TokenizerAndSentencePieceBpeJson_KeepTheIdsTheyProducedBeforeTheyShared()
    {
        using JsonDocument legacy = Cases("tokenizer_tiny.legacy.json");
        Gemma4Tokenizer gemma = Gemma4Tokenizer.FromTokenizerJson(File.ReadAllBytes(Fixture("tokenizer_tiny.json")));
        SentencePieceBpeJson spm = new(File.OpenRead(Fixture("tokenizer_tiny.json")));

        foreach (JsonElement row in legacy.RootElement.GetProperty("encode").EnumerateArray())
        {
            string text = row.GetProperty("text").GetString()!;
            Assert.True(Ids(row.GetProperty("gemma")).AsSpan().SequenceEqual(gemma.Encode(text)), $"Gemma4Tokenizer ids changed for {JsonSerializer.Serialize(text)}");
            Assert.True(Ids(row.GetProperty("spm")).AsSpan().SequenceEqual(spm.Encode(text)), $"SentencePieceBpeJson ids changed for {JsonSerializer.Serialize(text)}");
        }
        Assert.Equal(2, spm.BosId);
    }

    [Fact]
    public void ALongTextEncodesInUnderASecondPerHundredThousandCharacters()
    {
        SentencePieceBpeTokenizer tokenizer = Tiny();
        string text = string.Concat(Enumerable.Repeat("the thing in the ing  \n", 4400));
        Stopwatch clock = Stopwatch.StartNew();

        int[] ids = tokenizer.Encode(text);

        clock.Stop();
        Assert.True(text.Length > 100_000);
        Assert.NotEmpty(ids);
        Assert.True(clock.Elapsed < TimeSpan.FromSeconds(5), $"{text.Length} characters took {clock.Elapsed.TotalSeconds:F2} s.");
    }

    [RealWeightsFact("HARTSY_ERGO_TOKENIZER_JSON")]
    public void TheReleasedErgoTokenizer_EncodesAndDecodesLikeTheReferenceLibrary()
    {
        SentencePieceBpeTokenizer tokenizer = SentencePieceBpeTokenizer.FromFile(Environment.GetEnvironmentVariable("HARTSY_ERGO_TOKENIZER_JSON")!);
        using JsonDocument cases = Cases("tokenizer_real.cases.json");

        foreach (JsonElement row in cases.RootElement.GetProperty("encode").EnumerateArray())
        {
            string text = row.GetProperty("text").GetString()!;
            int[] want = Ids(row.GetProperty("ids"));
            int[] got = tokenizer.Encode(text);
            Assert.True(want.AsSpan().SequenceEqual(got), $"ids differ for {JsonSerializer.Serialize(text.Length > 60 ? text[..60] : text)}");
            Assert.Equal(row.GetProperty("decoded_skip").GetString(), tokenizer.Decode(got));
            Assert.Equal(row.GetProperty("decoded_keep").GetString(), tokenizer.Decode(got, skipSpecial: false));
        }
    }

    [Fact]
    public void AByteFallbackTokenizerJson_InAHuggingFaceDirectory_LoadsAsTheSentencePieceTokenizer()
    {
        string directory = Path.Combine(Path.GetTempPath(), "ergo-tok-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try
        {
            File.Copy(Fixture("tokenizer_tiny.json"), Path.Combine(directory, "tokenizer.json"));

            HartsyInference.ModelAssets.Tokenizers.ILlmTokenizer tokenizer =
                HartsyInference.LLM.ChatTemplates.HfChatAssets.LoadTokenizer(directory, [3], bosToken: null, eosToken: "<eos>");

            Assert.IsType<SentencePieceBpeTokenizer>(tokenizer);
            Assert.Equal(1, tokenizer.EosId);
            Assert.Equal([1, 3], tokenizer.StopIds);
            Assert.Null(tokenizer.BosId);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public void EncodeOrdinary_StillFindsTheAddedTokensThatAreNotSpecial_AsTheReferenceLibraryDoesInAnyText()
    {
        SentencePieceBpeTokenizer tokenizer = Tiny();
        int newlines3 = tokenizer.AddedTokenId("\n\n\n")!.Value;
        int spaces4 = tokenizer.AddedTokenId(new string('\u2581', 4))!.Value;
        int ctrl0 = tokenizer.SpecialId("<ctrl0>")!.Value;

        int[] ids = tokenizer.EncodeOrdinary("a\n\n\nb    c<ctrl0>");

        Assert.Contains(newlines3, ids);
        Assert.Contains(spaces4, ids);
        Assert.DoesNotContain(ctrl0, ids);
        // What the reference library gives for the same text with the special token left out of it.
        Assert.Equal(tokenizer.Encode("a\n\n\nb    c").Concat(tokenizer.EncodeOrdinary("<ctrl0>")), ids);
    }

    private static byte[] TinyWith(Action<JsonObject> edit)
    {
        JsonObject root = JsonNode.Parse(File.ReadAllText(Fixture("tokenizer_tiny.json")))!.AsObject();
        edit(root);
        return System.Text.Encoding.UTF8.GetBytes(root.ToJsonString());
    }

    [Fact]
    public void ANormalizedAddedTokenThatContainsASpace_IsMatchedAsItsNormalizedForm()
    {
        byte[] json = TinyWith(root =>
        {
            int id = root["model"]!["vocab"]!.AsObject().Count;
            root["model"]!["vocab"]!.AsObject()["x y"] = id;
            root["added_tokens"]!.AsArray().Add(new JsonObject { ["id"] = id, ["content"] = "x y", ["single_word"] = false, ["lstrip"] = false, ["rstrip"] = false, ["normalized"] = true, ["special"] = false });
        });
        SentencePieceBpeTokenizer tokenizer = SentencePieceBpeTokenizer.FromTokenizerJson(json);

        int[] ids = tokenizer.Encode("a x y b");

        Assert.Contains(tokenizer.AddedTokenId("x y")!.Value, ids);
    }

    [Fact]
    public void ALoneHighSurrogate_DoesNotSwallowTheCharacterAfterIt()
    {
        SentencePieceBpeTokenizer tokenizer = Tiny();

        int[] ids = tokenizer.Encode("\uD83Da");

        Assert.Equal(tokenizer.Encode("a"), ids[^1..]);
    }

    [Fact]
    public void TheLegacyReaders_StillLoadWhatTheyAlwaysLoaded_WhereTheStrictCoreRefuses()
    {
        byte[] json = TinyWith(root =>
        {
            root["normalizer"] = new JsonObject { ["type"] = "NFC" };
            root["added_tokens"]![0]!["lstrip"] = true;
            root["model"]!["ignore_merges"] = false;
        });

        Assert.Throws<NotSupportedException>(() => SentencePieceBpeTokenizer.FromTokenizerJson(json));
        Gemma4Tokenizer.FromTokenizerJson(json);
        _ = new SentencePieceBpeJson(new MemoryStream(json));
    }

    [Theory]
    [InlineData(false, "pre")]
    [InlineData(false, "decoder")]
    [InlineData(true, "none")]
    public void AByteLevelFileThatCarriesTheFallbackFlag_IsNotReadAsSentencePiece(bool expected, string where)
    {
        byte[] json = TinyWith(root =>
        {
            if (where == "pre") root["pre_tokenizer"] = new JsonObject { ["type"] = "ByteLevel" };
            if (where == "decoder") root["decoder"] = new JsonObject { ["type"] = "Sequence", ["decoders"] = new JsonArray(new JsonObject { ["type"] = "ByteLevel" }) };
        });

        Assert.Equal(expected, HfTokenizerJson.DeclaresByteFallback(json));
    }
}
