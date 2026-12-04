using System.Text.Json.Nodes;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.ModelAssets.Tests.Tokenizers;

/// <summary>NFC on tokenizer input: lone surrogates become U+FFFD instead of throwing (what the byte-level encoder already did without NFC),
/// valid surrogate pairs pass unchanged, and decomposed text composes, through a <c>tokenizer.json</c> that declares an NFC normalizer.</summary>
public sealed class NfcTextTests
{
    private static readonly ILlmTokenizer Nfc = Load(nfc: true), Plain = Load(nfc: false);

    [Fact]
    public void LoneSurrogates_EncodeAsReplacementCharacter()
    {
        // A Fact, not a Theory: test runners cannot serialise a string holding a lone surrogate as a case name.
        foreach (string text in new[] { "a\uD83Db", "a\uDE00b", "\uD83D", "x\uDE00\uD83D" })
        {
            string replaced = NfcText.ReplaceLoneSurrogates(text);
            Assert.DoesNotContain(replaced, char.IsSurrogate);
            Assert.Equal(Plain.Encode(replaced, addSpecial: true), Nfc.Encode(text, addSpecial: true));
            // Without NFC the byte-level encoder already turned it into U+FFFD's bytes; the ids do not change.
            Assert.Equal(Plain.Encode(text, addSpecial: true), Nfc.Encode(text, addSpecial: true));
            Assert.True(NfcText.IsComposed(text));
        }
    }

    [Fact]
    public void ValidPair_IsUnchanged()
    {
        const string Text = "ok \U0001F600 done";
        Assert.Same(Text, NfcText.ReplaceLoneSurrogates(Text));
        Assert.Equal(Text, NfcText.Compose(Text));
        Assert.Equal(Plain.Encode(Text, addSpecial: true), Nfc.Encode(Text, addSpecial: true));
    }

    [Fact]
    public void DecomposedText_Composes()
    {
        const string Decomposed = "Café", Composed = "Café";
        Assert.False(NfcText.IsComposed(Decomposed));
        Assert.Equal(Composed, NfcText.Compose(Decomposed));
        Assert.Equal(Plain.Encode(Composed, addSpecial: true), Nfc.Encode(Decomposed, addSpecial: true));
        Assert.NotEqual(Plain.Encode(Decomposed, addSpecial: true), Nfc.Encode(Decomposed, addSpecial: true));
    }

    /// <summary>A byte-level BPE with the 256 byte symbols and one merge, with or without an NFC normalizer.</summary>
    private static ILlmTokenizer Load(bool nfc)
    {
        JsonObject vocab = [];
        for (int b = 0; b < 256; b++) vocab[ByteLevelCodec.EncodeBytes([(byte)b])] = b;
        vocab["ab"] = 256;
        JsonObject root = new()
        {
            ["normalizer"] = nfc ? new JsonObject { ["type"] = "NFC" } : null,
            ["pre_tokenizer"] = new JsonObject { ["type"] = "ByteLevel", ["add_prefix_space"] = false, ["use_regex"] = true },
            ["model"] = new JsonObject { ["type"] = "BPE", ["vocab"] = vocab, ["merges"] = new JsonArray(new JsonArray("a", "b")) },
            ["added_tokens"] = new JsonArray(),
        };
        using MemoryStream stream = new(System.Text.Encoding.UTF8.GetBytes(root.ToJsonString()));
        return HfTokenizerJson.LoadByteLevelBpe(stream);
    }
}
