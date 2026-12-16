using System.Text.Json;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Models.Dexter1;

namespace HartsyInference.LLM.Tests.Dexter1;

/// <summary>The host side against SteelmanLabs' own code run on the same small inputs. <c>Fixtures/Dexter1/dexter_reference.json</c> is the
/// output of <c>tools/parity/dump_dexter_reference.py</c>, run unchanged upstream (<c>build_prefix_layout</c>, <c>HeadsOnly</c>,
/// <c>StepExpert.decode</c>, <c>ActionCoordinates</c>) in the reference container: torch 2.7.1+cpu, transformers 5.25.1, float32, CPU, 2026-12-16.
/// Run here on the CPU backend. These tests compare the code with upstream; nothing in them is computed by the code under test.</summary>
public sealed class DexterUpstreamParityTests : IDisposable
{
    internal static readonly JsonDocument Reference = JsonDocument.Parse(
        File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Dexter1", "dexter_reference.json")));

    private readonly CpuBackend _backend = new();

    public void Dispose()
    {
        _backend.Dispose();
    }

    internal static float[] Floats(JsonElement array) => array.EnumerateArray().Select(e => e.GetSingle()).ToArray();

    internal static int[] Ints(JsonElement array) => array.EnumerateArray().Select(e => e.GetInt32()).ToArray();

    private static int[] Axes(JsonElement positions)
    {
        int[][] rows = positions.EnumerateArray().Select(row => Ints(row)).ToArray();
        int[] axisMajor = new int[rows.Length * 3];
        for (int slot = 0; slot < rows.Length; slot++)
        {
            for (int axis = 0; axis < 3; axis++)
            {
                axisMajor[(axis * rows.Length) + slot] = rows[slot][axis];
            }
        }
        return axisMajor;
    }

    private static DexterConfig LayoutConfig(JsonElement layout, int rows)
    {
        // chunk 8 / offset 3 is the one case that changes the marker grid; the others use the shipped 4 and 2.
        bool wide = layout.GetProperty("name").GetString() == "chunk8";
        return DexterPrefixLayoutTests.Tiny with { HistoryRows = rows, ChunkSize = wide ? 8 : 4, ActionOffset = wide ? 3 : 2 };
    }

    internal static (DexterPrefixLayout Layout, List<string> Texts) Build(JsonElement layout)
    {
        float[] box = Floats(layout.GetProperty("fovea_box"));
        double[] times = layout.GetProperty("row_times").EnumerateArray().Select(e => e.GetDouble()).ToArray();
        int[] frame = Ints(layout.GetProperty("frame_grid")), fovea = Ints(layout.GetProperty("fovea_grid"));
        List<string> texts = [];
        DexterPrefixLayoutBuilder builder = new(LayoutConfig(layout, times.Length), 100, 101, text =>
        {
            texts.Add(text);
            return text.Select(c => 1000 + c).ToArray();
        });
        DexterPrefixLayout built = builder.Build(new DexterLayoutInputs
        {
            PromptIds = Ints(layout.GetProperty("prompt")),
            RowTimes = times,
            CursorUnitXy = Floats(layout.GetProperty("cursor_unit_xy")),
            FrameRows = frame[0], FrameCols = frame[1], FoveaRows = fovea[0], FoveaCols = fovea[1], FoveaBox = box,
        });
        return (built, texts);
    }

    public static IEnumerable<object[]> LayoutNames() =>
        Reference.RootElement.GetProperty("layouts").EnumerateArray().Select(l => new object[] { l.GetProperty("name").GetString()! });

    internal static JsonElement Layout(string name) =>
        Reference.RootElement.GetProperty("layouts").EnumerateArray().First(l => l.GetProperty("name").GetString() == name);

    [Fact]
    public void TheReferenceWasRunWithTheRecordedVersions()
    {
        JsonElement versions = Reference.RootElement.GetProperty("versions");

        Assert.Equal("2.7.1+cpu", versions.GetProperty("torch").GetString());
        Assert.Equal("SteelmanLabs/dexter-1 @ d0599e341", versions.GetProperty("upstream").GetString());
        Assert.Equal(4, Reference.RootElement.GetProperty("layouts").GetArrayLength());
    }

    [Fact]
    public void TheTimeMarkerTextIsUpstreamsForEveryRoundingCase()
    {
        foreach (JsonProperty entry in Reference.RootElement.GetProperty("timestamps").EnumerateObject())
        {
            double seconds = double.Parse(entry.Name, System.Globalization.CultureInfo.InvariantCulture);
            Assert.Equal(entry.Value.GetString(), DexterTimestamp.Format(seconds));
        }
    }

    [Theory]
    [MemberData(nameof(LayoutNames))]
    public void ThePrefixLayoutIsUpstreamsSlotForSlot(string name)
    {
        JsonElement expected = Layout(name);

        (DexterPrefixLayout layout, List<string> texts) = Build(expected);

        Assert.Equal(expected.GetProperty("length").GetInt32(), layout.Length);
        Assert.Equal(expected.GetProperty("prompt_length").GetInt32(), layout.PromptLength);
        Assert.Equal(Ints(expected.GetProperty("token_ids")), layout.TextIds);
        Assert.Equal(Ints(expected.GetProperty("segment")), layout.Segments.Select(s => (int)s));
        Assert.Equal(Ints(expected.GetProperty("index")), layout.Indices);
        Assert.Equal(Axes(expected.GetProperty("positions")), layout.Positions);
        Assert.Equal(expected.GetProperty("marker_texts").EnumerateArray().Select(e => e.GetString()), texts);
        AssertClose(Floats(expected.GetProperty("image_positions")), layout.ImageCentres, 1e-6f);
        AssertClose(Floats(expected.GetProperty("image_sizes")), layout.ImageSizes, 1e-6f);
    }

    internal static void AssertClose(float[] expected, float[] actual, float tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(MathF.Abs(expected[i] - actual[i]) <= tolerance, $"[{i}] expected {expected[i]}, got {actual[i]}");
        }
    }

    [Fact]
    public void TheHeadsMatchUpstreamsHeadsOnRandomWeights()
    {
        DexterHeadsReference.Differences worst = DexterHeadsReference.Run(_backend);

        Assert.True(worst.Scores <= 1e-4f, $"patch scores {worst.Scores}");
        Assert.True(worst.Status <= 1e-4f, $"status probabilities {worst.Status}");
        Assert.True(worst.Gesture <= 1e-4f, $"gesture logits {worst.Gesture}");
        Assert.True(worst.Pointer <= 1e-3f, $"pointer {worst.Pointer}");
    }

    [Fact]
    public void EveryGestureAtEveryScreenDecodesToTheRowsUpstreamsStepExpertWrites()
    {
        JsonElement steps = Reference.RootElement.GetProperty("steps");
        DexterActionCoordinates coordinates = new(DexterConfig.FromJson(DexterTestConfig.Shipped));
        int checkedCases = 0;

        foreach (JsonElement c in steps.GetProperty("cases").EnumerateArray())
        {
            float[] pointer = Floats(c.GetProperty("pointer_xy"));
            float[] logits = new float[7];
            logits[c.GetProperty("gesture").GetInt32()] = 5f;

            DexterStep step = DexterStepDecoder.Decode(coordinates, pointer[0], pointer[1], logits, c.GetProperty("left_held").GetBoolean(), 4,
                c.GetProperty("width").GetInt32(), c.GetProperty("height").GetInt32());

            // Upstream's rows are the signed model space (-1 released, +1 pressed, +1 scroll up, -3 scroll down); the unit rows are (v + 1) / 2.
            float[] expected = Floats(c.GetProperty("unit_rows")).Select(v => (v + 1f) / 2f).ToArray();
            AssertClose(expected, step.Rows, 2e-5f);
            checkedCases++;
        }

        Assert.Equal(56, checkedCases);
    }

    [Fact]
    public void TheThreePublishedActionsAt1280x800ComeBackThroughTheEncodingUnchanged()
    {
        // tests/server/fixtures/parity/results_mlx.json of the upstream repo: the pointer of each recorded fire and its four action rows.
        (float X, float Y)[] published =
        [
            (0.4354328513145447f, 0.5069801211357117f), (0.38945823907852173f, 0.7675323486328125f), (0.29495206475257874f, 0.2658323049545288f),
        ];
        DexterActionCoordinates coordinates = new(DexterConfig.FromJson(DexterTestConfig.Shipped));
        float[] up = new float[7];
        up[(int)DexterGesture.Up] = 5f;

        foreach ((float x, float y) in published)
        {
            DexterStep step = DexterStepDecoder.Decode(coordinates, x, y, up, leftHeld: false, 4, 1280, 800);

            AssertClose(Enumerable.Range(0, 4).SelectMany(_ => new[] { x, y, 0f, 0f, 0f }).ToArray(), step.Rows, 2e-5f);
        }
    }
}
