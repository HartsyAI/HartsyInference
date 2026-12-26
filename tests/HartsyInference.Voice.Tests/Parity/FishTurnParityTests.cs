using System.Text.Json;
using HartsyInference.Voice.Turns.Fish;
using Xunit;

namespace HartsyInference.Voice.Tests.Parity;

/// <summary>Set HARTSY_FISH_ATD_TRACES to the examples folder at fishaudio/realtime1-mini-atd revision
/// 3fd38d6f911f669452215168e4f97811acee70f7. These checks use only the recorded logits.</summary>
public sealed class FishTurnParityTests
{
    private const string TraceVariable = "HARTSY_FISH_ATD_TRACES";
    private static readonly string[] Names =
    [
        "<|background_user_silent|>", "<|background_user_speak|>", "<|background_third_party|>",
        "<|user_turn_taken|>", "<|user_backchannel|>", "<|user_turn_end_eager|>", "<|user_turn_resumed|>", "<|user_turn_end|>"
    ];

    [TraceFact]
    [Trait("Category", "Integration")]
    public void RecordedLogitsMatchAllTurnEventsAndCacheBoundaries()
    {
        Replay("preroll0", new FishTurnDecoder(0), 26, 0);
        Replay("preroll4", new FishTurnDecoder(), 26, 4);
        Replay("multiturn_reset", new FishTurnDecoder(4, 40, 50), 107, 4);
    }

    private static void Replay(string name, FishTurnDecoder decoder, int expectedRows, int context)
    {
        string path = Path.Combine(Environment.GetEnvironmentVariable(TraceVariable)!, $"reference_chunks_{name}.jsonl");
        float[] scores = new float[8];
        int rows = 0;
        FishTurnToken lastBackground = FishTurnToken.Silent;
        foreach (string line in File.ReadLines(path))
        {
            using JsonDocument document = JsonDocument.Parse(line);
            JsonElement row = document.RootElement;
            Assert.Equal(rows++, row.GetProperty("chunk").GetInt32());
            Assert.Equal(context++, row.GetProperty("ctx_chunk").GetInt32());
            for (int i = 0; i < scores.Length; i++)
            {
                scores[i] = row.GetProperty("logits").GetProperty(Names[i]).GetSingle();
            }
            FishTurnDecision result = decoder.Decode(scores);
            Assert.Equal(row.GetProperty("raw").GetString(), Names[(int)result.Raw]);
            Assert.Equal(row.GetProperty("aggregated").GetString(), Names[(int)result.Aggregated]);
            Assert.Equal(row.GetProperty("decoded").GetString(), Names[(int)result.Decoded]);
            if (result.Raw <= FishTurnToken.ThirdParty)
            {
                lastBackground = result.Raw;
            }
            bool reset = row.GetProperty("reset_reason").ValueKind != JsonValueKind.Null;
            Assert.Equal(reset ? lastBackground : (FishTurnToken?)null, result.ResetPrefix);
            if (reset)
            {
                context = 0;
            }
        }
        Assert.Equal(expectedRows, rows);
    }

    private sealed class TraceFactAttribute : FactAttribute
    {
        public TraceFactAttribute()
        {
            if (!Directory.Exists(Environment.GetEnvironmentVariable(TraceVariable)))
            {
                Skip = $"Set {TraceVariable} to the Realtime1-Mini ATD examples directory.";
            }
        }
    }
}
