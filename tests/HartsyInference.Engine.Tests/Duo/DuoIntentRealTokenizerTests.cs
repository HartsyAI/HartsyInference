using System.Text.Json;
using HartsyInference.Engine.Features.DuoIntent;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.Engine.Tests.Duo;

/// <summary>The Intent's text side on the released tokenizer (Duo-1.0-causal-base@345945e <c>intent_adapter/tokenizer.json</c>) against goldens
/// that upstream's own code produced with transformers' tokenizer (<c>tests/python-reference/duo_intent_protocol_oracle.py</c>): the system
/// prefix and its selected rows for a Chinese and an English description, two rendered conversation turns with video runs, and the user-speech
/// alignment, chunk texts and gate for two transcripts. Runs when <c>DUO_INTENT_ADAPTER_DIR</c> names the adapter folder; the tokenizer
/// (11 MB, MiniMax H3 licence) is not committed.</summary>
public sealed class DuoIntentRealTokenizerTests
{
    private const string AdapterVariable = "DUO_INTENT_ADAPTER_DIR";
    private static readonly Lazy<JsonElement> Golden = new(() =>
    {
        using FileStream stream = File.OpenRead(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Duo", "duo_intent_real_tokenizer.json"));
        return JsonDocument.Parse(stream).RootElement.Clone();
    });

    private static readonly Lazy<DuoIntentTokens> Tokens = new(() =>
    {
        using FileStream stream = File.OpenRead(Path.Combine(Environment.GetEnvironmentVariable(AdapterVariable)!, "tokenizer.json"));
        return new DuoIntentTokens(HfTokenizerJson.LoadByteLevelBpe(stream));
    });

    [AdapterFact]
    public void TokenizerLength_IsTheResizedVocabulary()
    {
        int length = DuoIntentModel.TokenizerLength(Path.Combine(Environment.GetEnvironmentVariable(AdapterVariable)!, "tokenizer.json"));
        Assert.Equal(Golden.Value.GetProperty("tokenizer_length").GetInt32(), length);
    }

    [AdapterFact]
    public void DecomposedText_EncodesAsComposed_AndHasNoOffsets()
    {
        foreach (JsonElement item in Golden.Value.GetProperty("decomposed").EnumerateArray())
        {
            string text = item.GetProperty("text").GetString()!;
            Assert.Equal(Ints(item.GetProperty("input_ids")), Tokens.Value.Encode(text));
            Assert.Throws<NotSupportedException>(() => Tokens.Value.EncodeWithOffsets(text));
        }
    }

    [AdapterFact]
    public void ReleasedAdapter_BecomesTheTextOverlay()
    {
        string folder = Environment.GetEnvironmentVariable(AdapterVariable)!;
        using HartsyInference.ModelAssets.Duo.DuoIntentAdapterFile file = HartsyInference.ModelAssets.Duo.DuoIntentAdapterFile.Open(folder);
        using HartsyInference.LLM.Models.Qwen3Vl.Qwen3VlTextAdapter overlay = DuoIntentModel.ToTextAdapter(file, 151_681);
        Assert.Equal(151_681, overlay.VocabSize);
        Assert.Equal([151676, 151677, 151679, 151680], overlay.ReplacedTokenIds);
        Assert.Equal(4 * 5120, overlay.ReplacedTokenRows.Length);
        Assert.Equal(257, overlay.Deltas.Count);
        Assert.Contains("layers.63.self_attn.o_proj.weight", overlay.Deltas.Keys);
        Assert.All(overlay.Deltas.Values, term => Assert.Equal(2f, term.Scale));
        Assert.Equal(151_681, overlay.Deltas[HartsyInference.LLM.Models.Qwen3Vl.Qwen3VlTextAdapter.LmHeadKey].Up!.Shape[0]);
    }

    [AdapterFact]
    public void SystemPrefix_SelectsUpstreamsRows()
    {
        foreach (JsonElement prefix in Golden.Value.GetProperty("prefixes").EnumerateArray())
        {
            DuoIntentPrefix got = DuoIntentPrefix.Build(Tokens.Value, "<chunk_708>", prefix.GetProperty("description").GetString()!);
            Assert.Equal(prefix.GetProperty("rendered").GetString(),
                DuoIntentText.Render([new DuoIntentMessage("system", got.SystemContent)], generationPrompt: false));
            Assert.Equal(Ints(prefix.GetProperty("input_ids")), got.InputIds);
            Assert.Equal(prefix.GetProperty("keep").EnumerateArray().Select(e => e.GetBoolean()), got.Keep);
            JsonElement[] groups = [.. prefix.GetProperty("groups").EnumerateArray()];
            Assert.Equal(groups[0].GetProperty("end").GetInt32() - groups[0].GetProperty("start").GetInt32(), got.DescriptionRows);
            Assert.Equal(groups[1].GetProperty("end").GetInt32() - groups[1].GetProperty("start").GetInt32(), got.CueRows);
        }
    }

    [AdapterFact]
    public void ConversationTurns_TokenizeAsUpstream()
    {
        foreach (JsonElement turn in Golden.Value.GetProperty("turns").EnumerateArray())
        {
            DuoIntentMessage[] messages = [.. turn.GetProperty("messages").EnumerateArray()
                .Select(m => new DuoIntentMessage(m.GetProperty("role").GetString()!, m.GetProperty("content").GetString()!))];
            int[] ids = Tokens.Value.Encode(DuoIntentText.Render(messages, generationPrompt: true));
            Assert.Equal(Ints(turn.GetProperty("input_ids")), ids);
            Assert.Equal(turn.GetProperty("decoded").GetString(), Tokens.Value.Decode(ids));
        }
        // The user turn's video run as next_intent_states writes it, for the chunks the golden turns hold.
        string user = Golden.Value.GetProperty("turns")[1].GetProperty("messages")[4].GetProperty("content").GetString()!;
        Assert.Equal(DuoIntentText.UserVideo(1, 9, 6) + "<blank>", user);
    }

    [AdapterFact]
    public void UserSpeech_AlignsChunksAndGatesAsUpstream()
    {
        foreach (JsonElement case_ in Golden.Value.GetProperty("alignments").EnumerateArray())
        {
            JsonElement transcript = case_.GetProperty("transcript");
            string text = transcript.GetProperty("text").GetString()!;
            DuoAlignedItem[] items = [.. transcript.GetProperty("aligned_items").EnumerateArray()
                .Select(i => new DuoAlignedItem(i.GetProperty("text").GetString()!, i.GetProperty("start_ms").GetDouble(), i.GetProperty("end_ms").GetDouble()))];
            JsonElement crop = case_.GetProperty("crop");
            DuoSpeechCrop got = DuoUserSpeech.Crop(text, items, case_.GetProperty("duration").GetDouble())!;
            Assert.Equal(crop.GetProperty("frame_start").GetInt32(), got.FrameStart);
            Assert.Equal(crop.GetProperty("frame_stop").GetInt32(), got.FrameStop);
            Assert.Equal(crop.GetProperty("chunks").GetInt32(), got.Chunks);
            Assert.Equal(crop.GetProperty("start").GetDouble(), got.Start);
            DuoUserToken[] tokens = DuoUserSpeech.AlignedTokens(Tokens.Value, text, items, got.Start);
            JsonElement[] want = [.. case_.GetProperty("tokens").EnumerateArray()];
            Assert.Equal(want.Length, tokens.Length);
            for (int i = 0; i < want.Length; i++)
            {
                Assert.Equal(want[i].GetProperty("token_id").GetInt32(), tokens[i].TokenId);
                Assert.Equal(want[i].GetProperty("start_ms").GetDouble(), tokens[i].StartMs);
                Assert.Equal(want[i].GetProperty("end_ms").GetDouble(), tokens[i].EndMs);
                Assert.Equal(want[i].GetProperty("commit_ms").GetDouble(), tokens[i].CommitMs);
            }
            int[][] chunks = DuoUserSpeech.TokenChunks(tokens, got.Chunks);
            Assert.Equal(case_.GetProperty("body_ids").EnumerateArray().Select(Ints), chunks);
            Assert.Equal(case_.GetProperty("body_texts").EnumerateArray().Select(e => e.GetString()), DuoUserSpeech.BodyTexts(Tokens.Value, chunks));
            foreach ((string field, int start) in new[] { ("gate", 0), ("gate_from_7", 7) })
            {
                JsonElement gate = case_.GetProperty(field);
                DuoSpeechGate mine = DuoUserSpeech.Gate(tokens, got.Chunks, start);
                Assert.Equal(gate.GetProperty("release_block").GetInt32(), mine.ReleaseBlock);
                Assert.Equal(gate.GetProperty("first_user_start_block").GetInt32(), mine.FirstUserStartBlock);
                Assert.Equal(gate.GetProperty("first_user_end_ms").GetDouble(), mine.FirstUserEndMs);
            }
        }
    }

    private static int[] Ints(JsonElement element) => [.. element.EnumerateArray().Select(e => e.GetInt32())];

    /// <summary>Skipped, never passed, when <c>DUO_INTENT_ADAPTER_DIR</c> does not name a folder holding <c>tokenizer.json</c>.</summary>
    private sealed class AdapterFactAttribute : FactAttribute
    {
        public AdapterFactAttribute()
        {
            string? folder = Environment.GetEnvironmentVariable(AdapterVariable);
            if (string.IsNullOrWhiteSpace(folder) || !File.Exists(Path.Combine(folder, "tokenizer.json")))
                Skip = $"SKIPPED: {AdapterVariable} does not name the Duo intent_adapter folder; the real-tokenizer goldens did not run.";
        }
    }
}
