using HartsyInference.LLM.Models.Dexter1;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests.Dexter;

/// <summary>The 8-bit frame and fovea work against SteelmanLabs' own <c>episode.py</c> (<c>resize_native</c>, <c>render_fovea</c>, run unchanged by
/// <c>tools/parity/dump_dexter_frames_reference.py</c> on seeded screens of five sizes, six cursors each). Gated on
/// <c>DEXTER_FRAMES_REFERENCE</c>. The filter is Pillow's bilinear; torchvision's own 8-bit kernel differs from it by one level on a few pixels,
/// so the bound is one level and at most 0.1% of the values; the fovea and window boxes must be exact.</summary>
public sealed class DexterScreenFramesRealTests(ITestOutputHelper output)
{
    [DexterFramesFact]
    public void ResizedFramesAndFoveasMatchUpstreamToOneLevel()
    {
        DexterReferenceFile reference = new(Environment.GetEnvironmentVariable("DEXTER_FRAMES_REFERENCE")!);
        System.Text.Json.JsonElement cases = System.Text.Json.JsonDocument.Parse(reference.Meta("cases")).RootElement;
        System.Text.Json.JsonElement spec = System.Text.Json.JsonDocument.Parse(reference.Meta("spec")).RootElement;
        int crop = spec.GetProperty("fovea_crop_px").GetInt32(), render = spec.GetProperty("fovea_render_px").GetInt32();
        foreach (System.Text.Json.JsonElement c in cases.EnumerateArray())
        {
            string name = c.GetProperty("name").GetString()!;
            int height = c.GetProperty("height").GetInt32(), width = c.GetProperty("width").GetInt32();
            int gridHeight = c.GetProperty("resized")[0].GetInt32(), gridWidth = c.GetProperty("resized")[1].GetInt32();
            byte[] frame = Interleave(reference.Bytes($"{name}.frame"), width, height);
            byte[] resized = DexterScreenFrames.ResizeNative(frame, width, height, gridWidth, gridHeight);
            Compare($"{name} resized {width}x{height} -> {gridWidth}x{gridHeight}", resized,
                Interleave(reference.Bytes($"{name}.resized"), gridWidth, gridHeight), exact: false);
            int index = 0;
            foreach (System.Text.Json.JsonElement cursor in c.GetProperty("fovea").EnumerateArray())
            {
                (byte[] image, float[] box) = DexterScreenFrames.RenderFovea(
                    frame, width, height, (float)cursor[0].GetDouble(), (float)cursor[1].GetDouble(), crop, render);
                Compare($"{name} fovea{index}", image,
                    Interleave(reference.Bytes($"{name}.fovea{index}"), render, render), exact: true);
                float[] expectedBox = reference.Floats($"{name}.box{index}");
                Assert.Equal(expectedBox.Length, box.Length);
                for (int k = 0; k < box.Length; k++)
                {
                    Assert.True(MathF.Abs(box[k] - expectedBox[k]) <= 1e-6f, $"{name} box{index}[{k}]: {box[k]} against {expectedBox[k]}");
                }
                index++;
            }
        }
    }

    /// <summary>Exact equality when <paramref name="exact"/>; otherwise every value within one level, and at most 0.1% of the values
    /// one level off.</summary>
    private void Compare(string label, byte[] ours, byte[] upstream, bool exact)
    {
        Assert.Equal(upstream.Length, ours.Length);
        int off = 0, worst = 0;
        for (int i = 0; i < ours.Length; i++)
        {
            int d = Math.Abs(ours[i] - upstream[i]);
            off += d != 0 ? 1 : 0;
            worst = Math.Max(worst, d);
        }
        output.WriteLine($"{label}: {off} of {ours.Length} values differ, largest difference {worst}");
        if (exact)
        {
            Assert.Equal(0, off);
            return;
        }
        Assert.True(worst <= 1, $"{label}: largest difference {worst}");
        Assert.True(off * 1000L <= ours.Length, $"{label}: {off} of {ours.Length} values differ, more than 0.1%");
    }

    private static byte[] Interleave(byte[] planar, int width, int height)
    {
        int plane = width * height;
        byte[] rgb = new byte[plane * 3];
        for (int i = 0; i < plane; i++)
        {
            for (int c = 0; c < 3; c++)
            {
                rgb[(i * 3) + c] = planar[(c * plane) + i];
            }
        }
        return rgb;
    }

    private sealed class DexterFramesFactAttribute : FactAttribute
    {
        public DexterFramesFactAttribute()
        {
            string? path = Environment.GetEnvironmentVariable("DEXTER_FRAMES_REFERENCE");
            if (string.IsNullOrEmpty(path) || !File.Exists(path))
            {
                Skip = "SKIPPED: DEXTER_FRAMES_REFERENCE is not set; the run needs the reference file.";
            }
        }
    }
}
