using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Features;
using HartsyInference.LLM.Models.Dexter1;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests.Dexter;

/// <summary>A fact that is reported as skipped, not passed, unless the checkpoint folder and the reference file are named.</summary>
internal sealed class DexterRealParityFactAttribute : FactAttribute
{
    public DexterRealParityFactAttribute()
    {
        if (string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable("DEXTER_REAL_PARITY_DIR"))
            || string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable("DEXTER_REAL_PARITY_REFERENCE")))
        {
            Skip = "SKIPPED: DEXTER_REAL_PARITY_DIR and DEXTER_REAL_PARITY_REFERENCE are not set; the run needs the weights and the reference.";
        }
    }
}

/// <summary>The released Dexter-1 0.8B against SteelmanLabs' own code on the same saved screen: the vision tower on the frame and on the
/// crop, the prefix layout and its gathered embeddings, the language trunk's final hidden states, and the pointer, status and gesture scores.
/// The reference comes from <c>tools/parity/dump_dexter_trunk_reference.py</c> (float32, CPU, upstream unchanged). This test loads the same
/// weights through <see cref="DexterModel"/> and runs the engine on the CPU backend.
///
/// Environment (skipped unless the first two are set):
///   DEXTER_REAL_PARITY_DIR        the checkpoint folder (<c>pretrained_model/</c> and <c>processor/</c>)
///   DEXTER_REAL_PARITY_REFERENCE  the safetensors file the script wrote
///
/// The metric is relative L2, ||engine - upstream|| / ||upstream||, over the whole tensor and, for the hidden states, per row (worst and
/// median). The test only reads pixels and returns numbers; nothing here moves a mouse or touches a screen.</summary>
public sealed class DexterTrunkRealWeightsTests(ITestOutputHelper output)
{
    [DexterRealParityFact]
    [Trait("Category", "RealWeights")]
    public void TrunkAndHeadsMatchUpstream()
    {
        string dir = Environment.GetEnvironmentVariable("DEXTER_REAL_PARITY_DIR")!;
        DexterReferenceFile reference = new(Environment.GetEnvironmentVariable("DEXTER_REAL_PARITY_REFERENCE")!);
        using DexterModel model = DexterModel.Load(dir);
        using CpuBackend backend = new();

        float[] frame = reference.Floats("frame"), crop = reference.Floats("crop");
        int[] frameGrid = JsonSerializer.Deserialize<int[]>(reference.Meta("frame_grid"))!;
        int[] foveaGrid = JsonSerializer.Deserialize<int[]>(reference.Meta("fovea_grid"))!;
        int[] screen = JsonSerializer.Deserialize<int[]>(reference.Meta("screen"))!;
        (float[] frameTokens, int frameRows, int frameCols) = model.EncodeFrame(backend, frame, screen[1], screen[0]);
        int cropSide = model.Vision.FoveaCropPixels;
        (float[] foveaTokens, int foveaRows, int foveaCols) = model.EncodeCrop(backend, crop, cropSide, cropSide);
        Assert.Equal((frameGrid[0], frameGrid[1]), (frameRows, frameCols));
        Assert.Equal((foveaGrid[0], foveaGrid[1]), (foveaRows, foveaCols));
        // Bounds are about ten times the numbers measured on 2026-12-16 (F32, CPU, 1280x800 frame): tokens 6.5e-6 and 4.0e-6,
        // hidden 1.9e-6, worst row 3.3e-5, gesture 7.6e-6, status 7.2e-7.
        Assert.True(Report("frame tokens", reference.Floats("frame_tokens"), frameTokens) < 1e-4);
        Assert.True(Report("crop tokens", reference.Floats("fovea_tokens"), foveaTokens) < 1e-4);

        float[] state = reference.Floats("projection_state");
        float[] times = reference.Floats("row_times");
        Dictionary<string, int[]> markers = JsonSerializer.Deserialize<Dictionary<string, int[]>>(reference.Meta("marker_ids"))!;
        DexterPrefixLayoutBuilder builder = new(
            model.Config, int.Parse(reference.Meta("vision_start_id")), int.Parse(reference.Meta("vision_end_id")), text => markers[text]);
        float[] box = reference.Floats("fovea_box");
        DexterPrefixLayout layout = builder.Build(new DexterLayoutInputs
        {
            PromptIds = reference.Ints("prompt_ids"),
            RowTimes = times.Select(t => (double)t).ToArray(),
            CursorUnitXy = Enumerable.Range(0, times.Length)
                .SelectMany(r => new[] { (state[r * 5] + 1f) / 2f, (state[(r * 5) + 1] + 1f) / 2f }).ToArray(),
            FrameRows = frameRows,
            FrameCols = frameCols,
            FoveaRows = foveaRows,
            FoveaCols = foveaCols,
            FoveaBox = box,
        });
        Assert.Equal(int.Parse(reference.Meta("length")), layout.Length);
        // The reference's token_ids hold the text slots' ids in order (our TextIds); segment, index and positions have one entry per slot.
        Assert.Equal(reference.Ints("token_ids"), layout.TextIds);
        Assert.Equal(reference.Ints("segment"), layout.Segments.Select(s => (int)s).ToArray());
        Assert.Equal(reference.Ints("index"), layout.Indices);
        // The reference lists three positions per slot; the engine keeps them axis by axis.
        Assert.Equal(reference.Ints("positions"), AxisMajorToSlotMajor(layout));

        using Tensor hidden = model.Hidden(backend, layout, frameTokens, foveaTokens, state);
        ReadOnlySpan<float> ours = hidden.AsReadOnlySpan<float>();
        float[] expected = reference.Floats("hidden");
        Assert.True(Report("trunk hidden states", expected, ours.ToArray()) < 1e-4);
        Assert.True(PerRow("trunk hidden states", expected, ours.ToArray(), model.Trunk.Hidden) < 1e-3);

        DexterHeadReadout read = model.Heads.Read(backend, hidden, layout);
        float[] pointer = reference.Floats("pointer_xy"), status = reference.Floats("status_logits"), gesture = reference.Floats("gesture_logits");
        output.WriteLine($"pointer ours ({read.PointerX:F5}, {read.PointerY:F5}) upstream ({pointer[0]:F5}, {pointer[1]:F5})");
        float gestureWorst = Worst(gesture, read.GestureLogits), statusWorst = Worst(Softmax(status), read.StatusProbabilities);
        output.WriteLine($"gesture logits max |difference| {gestureWorst:E3}");
        output.WriteLine($"status probabilities max |difference| {statusWorst:E3}");
        Assert.InRange(read.PointerX, pointer[0] - 1e-4f, pointer[0] + 1e-4f);
        Assert.InRange(read.PointerY, pointer[1] - 1e-4f, pointer[1] + 1e-4f);
        Assert.True(gestureWorst < 1e-4f);
        Assert.True(statusWorst < 1e-5f);
    }

    private static int[] AxisMajorToSlotMajor(DexterPrefixLayout layout)
    {
        int length = layout.Length;
        int[] slotMajor = new int[length * 3];
        for (int slot = 0; slot < length; slot++)
        {
            for (int axis = 0; axis < 3; axis++)
            {
                slotMajor[(slot * 3) + axis] = layout.Positions[(axis * length) + slot];
            }
        }
        return slotMajor;
    }

    private double Report(string name, float[] expected, float[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        double difference = 0, norm = 0, worst = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double d = actual[i] - expected[i];
            difference += d * d;
            norm += (double)expected[i] * expected[i];
            worst = Math.Max(worst, Math.Abs(d));
        }
        double relative = Math.Sqrt(difference / norm);
        output.WriteLine($"{name}: relative L2 {relative:E3}, max |difference| {worst:E3}");
        return relative;
    }

    private double PerRow(string name, float[] expected, float[] actual, int width)
    {
        List<double> errors = [];
        for (int row = 0; row < expected.Length / width; row++)
        {
            double difference = 0, norm = 0;
            for (int i = row * width; i < (row + 1) * width; i++)
            {
                double d = actual[i] - expected[i];
                difference += d * d;
                norm += (double)expected[i] * expected[i];
            }
            errors.Add(Math.Sqrt(difference / norm));
        }
        errors.Sort();
        output.WriteLine($"{name}, per row relative L2: median {errors[errors.Count / 2]:E3}, worst {errors[^1]:E3}");
        return errors[^1];
    }

    private static float Worst(float[] expected, float[] actual)
    {
        float worst = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            worst = Math.Max(worst, Math.Abs(expected[i] - actual[i]));
        }
        return worst;
    }

    private static float[] Softmax(float[] logits)
    {
        float top = logits.Max();
        float[] e = logits.Select(v => MathF.Exp(v - top)).ToArray();
        float sum = e.Sum();
        return e.Select(v => v / sum).ToArray();
    }
}
