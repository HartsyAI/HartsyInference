using System.Text.Json;
using HartsyInference.LLM.Models.Dexter1;
using Xunit;

namespace HartsyInference.LLM.Tests.Dexter1;

/// <summary>The episode logic against SteelmanLabs' own <c>episode.py</c>, run unchanged on seeded histories
/// (<c>tools/parity/dump_dexter_episode_reference.py</c>, transformers 5.6.2 image, numpy 2): the click placement, the observation history with its
/// read window, the input frame slots, the source-frame offsets and the task text. Inputs and expected outputs are in
/// <c>Fixtures/Dexter1/dexter_episode.json</c>; a call upstream refuses must be refused here.</summary>
public sealed class DexterEpisodeParityTests
{
    private static readonly JsonElement Reference = JsonDocument.Parse(
        File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Dexter1", "dexter_episode.json"))).RootElement;

    private static float[] Floats(JsonElement rows)
    {
        List<float> values = [];
        foreach (JsonElement row in rows.EnumerateArray())
        {
            if (row.ValueKind == JsonValueKind.Array)
            {
                values.AddRange(row.EnumerateArray().Select(v => (float)v.GetDouble()));
            }
            else
            {
                values.Add((float)row.GetDouble());
            }
        }
        return [.. values];
    }

    private static double[] Doubles(JsonElement list) => list.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static int[] Ints(JsonElement list) => list.EnumerateArray().Select(v => v.GetInt32()).ToArray();

    /// <summary>A call upstream refuses. The reference records <c>ValueError</c> for every refusal in this file. The port maps it to one of two
    /// named .NET refusals: <see cref="ArgumentException"/> (a bad argument, or a time or a switch out of order) and
    /// <see cref="InvalidOperationException"/> (the history cannot answer yet: empty, no frame for a read row, an instruction after the newest
    /// observation). Any other exception, or a return, fails the test.</summary>
    private static void AssertRefused(JsonElement result, Action call)
    {
        Assert.Equal("ValueError", result.GetProperty("error").GetString());
        Exception? thrown = Record.Exception(call);
        Assert.True(thrown is ArgumentException or InvalidOperationException,
            $"upstream refuses with ValueError; the port returned or threw {thrown?.GetType().Name ?? "nothing"}");
    }

    [Fact]
    public void TheFixtureNamesTheUpstreamCommitAndHash()
    {
        JsonElement upstream = Reference.GetProperty("upstream");
        Assert.Equal("SteelmanLabs/dexter-1", upstream.GetProperty("repo").GetString());
        Assert.Equal("d0599e341ebfc1e4327d3c1020105bc5c9c7f20e", upstream.GetProperty("commit").GetString());
        Assert.Matches("^[0-9a-f]{64}$", upstream.GetProperty("episode_py_sha256").GetString()!);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    public void AHistoryThatKeepsNoFrameIsRefused(int framesKept)
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new DexterObservationHistory<string>([0], 0, framesKept, 10));
    }

    [Fact]
    public void PlacedClicksEqualUpstreamsOnEveryScenario()
    {
        int checkedCases = 0, refused = 0;
        foreach (JsonElement c in Reference.GetProperty("placements").EnumerateArray())
        {
            float[] states = Floats(c.GetProperty("states"));
            double[] times = Doubles(c.GetProperty("times"));
            double? origin = c.GetProperty("origin_s").ValueKind == JsonValueKind.Null ? null : c.GetProperty("origin_s").GetDouble();
            JsonElement result = c.GetProperty("result");
            Func<float[]> place = () => DexterClickPlacement.PlaceHistoryClicks(states, times, c.GetProperty("src_period_s").GetDouble(),
                c.GetProperty("control_hz").GetInt32(), c.GetProperty("click_hold_ms").GetInt32(), origin);
            if (result.TryGetProperty("error", out _))
            {
                AssertRefused(result, () => place());
                refused++;
            }
            else
            {
                Assert.Equal(Floats(result.GetProperty("ok")), place());
                checkedCases++;
            }
        }
        Assert.True(checkedCases >= 60, $"only {checkedCases} scenarios placed clicks");
        Assert.True(refused >= 1, "no scenario exercised a refusal");
    }

    [Fact]
    public void HistoriesReadTheSameWindowsAsUpstream()
    {
        int windows = 0, refused = 0;
        foreach (JsonElement h in Reference.GetProperty("histories").EnumerateArray())
        {
            Assert.Equal(Ints(h.GetProperty("offsets")), DexterEpisodeTiming.NativeOffsets(h.GetProperty("obs_history").GetInt32(),
                h.GetProperty("stride").GetInt32(), h.GetProperty("native_fps").GetInt32(), h.GetProperty("control_hz").GetInt32()));
            DexterObservationHistory<string> history = new(
                Ints(h.GetProperty("offsets")), h.GetProperty("input_frame_stride_ms").GetInt32(), h.GetProperty("frames_kept").GetInt32(),
                h.GetProperty("control_hz").GetInt32());
            foreach (JsonElement entry in h.GetProperty("log").EnumerateArray())
            {
                JsonElement frame = entry[1];
                string? handle = frame.ValueKind == JsonValueKind.Null ? null : frame.GetInt32().ToString();
                history.Append(handle, Floats(entry[2]), entry[3].GetInt32(), entry[4].GetDouble());
            }
            JsonElement switches = h.GetProperty("switches"), switchResults = h.GetProperty("switch_results");
            for (int i = 0; i < switches.GetArrayLength(); i++)
            {
                Action switchTask = () => history.SwitchTask(switches[i][1].GetString()!, switches[i][0].GetInt32());
                if (switchResults[i].TryGetProperty("error", out _))
                {
                    AssertRefused(switchResults[i], switchTask);
                }
                else
                {
                    switchTask();
                }
            }
            int hold = h.GetProperty("click_hold_ms").GetInt32();
            foreach (JsonElement read in h.GetProperty("reads").EnumerateArray())
            {
                (windows, refused) = CheckRead(history, read, hold, windows, refused);
            }
            foreach (JsonElement query in h.GetProperty("queries").EnumerateArray())
            {
                int frameId = query.GetProperty("frame_id").GetInt32();
                Assert.Equal(query.GetProperty("task").GetString(), history.TaskInForce("configured", frameId));
                JsonElement start = query.GetProperty("instruction_start");
                if (start.TryGetProperty("error", out _))
                {
                    AssertRefused(start, () => history.InstructionStart(frameId));
                }
                else
                {
                    Assert.Equal(start.GetProperty("ok").GetDouble(), history.InstructionStart(frameId));
                }
            }
            if (h.GetProperty("after_drop").ValueKind != JsonValueKind.Null)
            {
                history.DropNewest();
                JsonElement dropped = h.GetProperty("after_drop");
                Assert.Equal(dropped.GetProperty("length").GetInt32(), history.Count);
                foreach (JsonElement read in dropped.GetProperty("reads").EnumerateArray())
                {
                    (windows, refused) = CheckRead(history, read, hold, windows, refused);
                }
            }
        }
        Assert.True(windows >= 60, $"only {windows} windows were read");
        Assert.True(refused >= 1, "no scenario exercised a refusal");
    }

    private static (int Windows, int Refused) CheckRead(
        DexterObservationHistory<string> history, JsonElement read, int hold, int windows, int refused)
    {
        int end = read.GetProperty("end").GetInt32();
        JsonElement result = read.GetProperty("result");
        if (result.TryGetProperty("error", out _))
        {
            AssertRefused(result, () => history.ReadWindow(end, hold));
            return (windows, refused + 1);
        }
        JsonElement expected = result.GetProperty("ok");
        DexterHistoryWindow<string> window = history.ReadWindow(end, hold);
        Assert.Equal(expected.GetProperty("frames").EnumerateArray().Select(f => f.GetInt32().ToString()).ToArray(), window.Frames);
        Assert.Equal(Ints(expected.GetProperty("input_frame_ids")), window.InputFrameIds);
        Assert.Equal(Ints(expected.GetProperty("frame_ids")), window.FrameIds);
        Assert.Equal(Doubles(expected.GetProperty("times")), window.Times);
        JsonElement states = expected.GetProperty("states");
        Assert.Equal(states.GetArrayLength(), window.States.Count);
        for (int i = 0; i < window.States.Count; i++)
        {
            Assert.Equal(Floats(states[i]), window.States[i]);
        }
        return (windows + 1, refused);
    }

    [Fact]
    public void InputFrameSlotsAndNativeOffsetsEqualUpstreams()
    {
        foreach (JsonElement c in Reference.GetProperty("slots").EnumerateArray())
        {
            (int earlier, int newest) =
                DexterEpisodeTiming.InputFrameSlots(Doubles(c.GetProperty("times")), c.GetProperty("stride_ms").GetInt32());
            Assert.Equal(Ints(c.GetProperty("result")), new[] { earlier, newest });
        }
        foreach (JsonElement c in Reference.GetProperty("offsets").EnumerateArray())
        {
            Assert.Equal(Ints(c.GetProperty("result")), DexterEpisodeTiming.NativeOffsets(c.GetProperty("obs_history").GetInt32(),
                c.GetProperty("stride").GetInt32(), c.GetProperty("native_fps").GetInt32(), c.GetProperty("control_hz").GetInt32()));
        }
    }

    [Fact]
    public void TaskPromptsEqualUpstreams()
    {
        foreach (JsonElement c in Reference.GetProperty("prompts").EnumerateArray())
        {
            JsonElement device = c.GetProperty("device");
            string task = c.GetProperty("task").GetString()!;
            Assert.Equal(c.GetProperty("result").GetString(), DexterTaskPrompt.Format(task,
                device.ValueKind == JsonValueKind.Null ? null : device.GetString(),
                c.GetProperty("width").GetInt32(), c.GetProperty("height").GetInt32()));
            JsonElement split = c.GetProperty("split");
            (string? bakedDevice, string instruction) = DexterTaskPrompt.SplitBakedDevice(task);
            Assert.Equal(split[0].ValueKind == JsonValueKind.Null ? null : split[0].GetString(), bakedDevice);
            Assert.Equal(split[1].GetString(), instruction);
        }
    }
}
