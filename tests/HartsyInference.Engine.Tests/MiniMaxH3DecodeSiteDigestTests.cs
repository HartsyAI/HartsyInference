using System.Diagnostics;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Tests;

/// <summary>Skips unless <c>ffmpeg</c> on PATH is the 7.1 build the digests below were recorded with: the decode
/// and ffmpeg-side scaling are only byte-stable within one ffmpeg build, so another version would fail on the
/// digest, not on the code under test. A skip is reported, never counted as a pass.</summary>
public sealed class Ffmpeg71FactAttribute : FactAttribute
{
    public Ffmpeg71FactAttribute()
    {
        string? version = FfmpegVersion();
        if (version is null)
        {
            Skip = "SKIPPED: ffmpeg is not on PATH; the MiniMax-H3 decode-site digests did not run.";
        }
        else if (!version.StartsWith("ffmpeg version 7.1", StringComparison.Ordinal))
        {
            Skip = $"SKIPPED: the MiniMax-H3 decode-site digests were recorded with ffmpeg 7.1; PATH has '{version}'.";
        }
    }

    private static string? FfmpegVersion()
    {
        try
        {
            using Process p = Process.Start(new ProcessStartInfo("ffmpeg", "-version")
            {
                RedirectStandardOutput = true, RedirectStandardError = true, UseShellExecute = false,
            })!;
            string first = p.StandardOutput.ReadLine() ?? "";
            p.WaitForExit(10_000);
            return p.ExitCode == 0 ? first : null;
        }
        catch
        {
            return null;
        }
    }
}

/// <summary>Pins what MiniMax-H3's six ffmpeg decode sites and its two mask temporal-resample copies return, on clips
/// ffmpeg generates here (lossless FFV1 video with a PCM sine track, so the input is exact). The digests were recorded
/// by running this same file against base commit <c>1fcb4b6ff</c> (before the sites shared <c>DecodeClip</c> and
/// <c>TemporalSample</c>) with ffmpeg 7.1 (gyan.dev essentials build), and the refactored code must reproduce every one.
/// The private entry points are reached by reflection so the identical file runs on both commits. None of the six
/// sites decodes audio (the decoder returns video frames only), so the sine track checks only that a muxed clip
/// decodes the same; the reference site's soundtrack is passed through untouched and is checked by identity.</summary>
public sealed class MiniMaxH3DecodeSiteDigestTests
{
    /// <summary>Recorded at base <c>1fcb4b6ff</c> with ffmpeg 7.1 (gyan.dev essentials build, Windows), twice, identical
    /// both times. Control and mask source share a digest because they are called with the same clip and arguments,
    /// and 12-to-1 and 1-to-1 masks share one because a single target frame reads source frame zero either way.</summary>
    private static readonly Dictionary<string, string> Recorded = new(StringComparer.Ordinal)
    {
        ["reference"] = "5C5B20DDF230B4A5ADACFBB944A81EB1EFDDFAA3B2CC59EE1F6CC0FAEB4AA60C",
        ["guide"] = "B6AFAD3EC725670DA47B3787A91C736F87808706AA579FFB6288D7B7825153AA",
        ["maskSource"] = "29317A2226467B39BD4FD776EF720973ACA65AE5D013A3AACF5A901744DCFFB1",
        ["control"] = "29317A2226467B39BD4FD776EF720973ACA65AE5D013A3AACF5A901744DCFFB1",
        ["visibility"] = "E7DC24E9D006298CDE8A6DA32932481B64B2364E2F1CA892ACDBE1D4DD64FE95",
        ["mask12to1"] = "41474A2D35B7E103E532F593C7572B56C07A95D165AD3D79ABC136DD0027D24E5F7E01285CAA89F9BBDD636A746B037578683F8B1F56896B154C0BF5D8E6B3DF",
        ["mask12to4"] = "B21F091DD367A6B55545760BF2E72D8EE75CFCD7B7587A94CF3263447F3176913407EDA4917900F5A9851A362F13142F3730BE5B570B64D29AB787310CB4CFC3",
        ["mask12to12"] = "351F4FA707520C189126083B6ADFDFFF9ECB943457EE941209AFDC4F9A23C55CC9D10B68AE0C26C61F3933D7D774608F68FC3F09AB420400373B3A14556EE8E9",
        ["mask12to20"] = "A9F298592946F9C677E5FC0B5C2309B9A92918EED08086D7B05BE6CE01CF14879319789432FE6E7A79C0084A953CEFC4B789E986CA241910F2E0088227605855",
        ["mask1to1"] = "41474A2D35B7E103E532F593C7572B56C07A95D165AD3D79ABC136DD0027D24E5F7E01285CAA89F9BBDD636A746B037578683F8B1F56896B154C0BF5D8E6B3DF",
        ["mask1to5"] = "75C46108C1426043C00FD4C02158441ABB199BBADA6DBD5505FA5A271574D424DD4317174226BEB25110210F8BD48F91F3286281738BAEBA5867BD15A9D7567A",
        ["values1to1"] = "40853B0ED57D4896E9B7AB07E5DC93D22F06B0698D5AC03337D83F053B41B3FE3EEC650C03E2CFAF49B7290B83374421A823FFC5CEB6F3B23BDBDC0FD7ADE882",
        ["values1to5"] = "CCC82D7698C610EEB21FD350B95A35AE0D2136135AD38A2BB54116E5C2CBEED23496CD9C6756187A9EAAB7D4C0F3622B70A40FD3909C6885395B96358D4E421F",
        ["values5to5"] = "CF4E18CD65CAD1BE553DD2CFFE191AE46A6994BDB5010DC8CC79B35653D39498593761C879F0CBA5F372170D049C0CBE4D05C20844AFED435F6BAECCE7F1DCD3",
        ["values3to9"] = "58F22C55A64AC485D36E8C872C7574B93B05C0858064CC8E427D6CE065D4C3817F95277913BA4DBA400E14F3BD72486C811700AFE1ED5097D9F60803005FB2E6",
        ["values9to3"] = "5CAB77E4EA43094B5869706C4A8B965D161176AB83617B2022B1700061F9C5854427F7AE1169E75A7124A8C9168F991B23E3B99EEAD9C628900E3A2D83D27A67",
        ["values7to4"] = "9FA3BAFC1FAC95808729892736BF0C221954CCAFFB9208AF4F34E5E1555F161049A0A98B70625A1FB518FA6909599BF539765ECA366B96CB6252033669FC63A6",
        ["values4to7"] = "1A717D23D31BADCC370482E1A846CB4D375AA3145B35C9D7B2C1EA205FDEE0184E265B773D4021814C1EAC3CF330D74A0E195BA01905613397DCCCDEB5766F6E",
        ["values2to13"] = "1FDCBB9511CB815D385DAB9411565AA9AEA0D366BAA5818335A7DC319037B8FCB0022D321C5B311219D410E9EF5994BB767DA7BACF5AA4B9EA2C7A2266D6196D",
    };

    private static void Check(string name, string actual)
    {
        Assert.True(Recorded.TryGetValue(name, out string? expected),
            $"No digest recorded for {name}; actual {actual}.");
        Assert.True(expected == actual, $"{name}: expected {expected}, got {actual}.");
    }

    /// <summary>Checks every case before failing, so one mismatch does not hide the others.</summary>
    private static void CheckAll(IEnumerable<(string Name, string Digest)> seen)
    {
        string[] wrong = seen
            .Where(static s => !Recorded.TryGetValue(s.Name, out string? expected) || expected != s.Digest)
            .Select(static s => $"[\"{s.Name}\"] = \"{s.Digest}\",")
            .ToArray();
        Assert.True(wrong.Length == 0, "Digests differ from the recording:\n" + string.Join("\n", wrong));
    }

    private static object? Invoke(string method, params object?[] args)
    {
        MethodInfo info = typeof(MiniMaxH3RecipePipeline).GetMethod(method, BindingFlags.NonPublic | BindingFlags.Static)
            ?? throw new MissingMethodException(nameof(MiniMaxH3RecipePipeline), method);
        try
        {
            return info.Invoke(null, args);
        }
        catch (TargetInvocationException ex) when (ex.InnerException is not null)
        {
            throw ex.InnerException;
        }
    }

    private static VideoClip MakeClip(int frames)
    {
        string path = Path.Combine(Path.GetTempPath(), $"hartsy-h3-digest-{Guid.NewGuid():N}.mkv");
        double seconds = frames / 24.0;
        string args = "-v error -f lavfi -i testsrc=size=64x48:rate=24 -f lavfi -i sine=frequency=440:sample_rate=32000 "
            + $"-frames:v {frames} -t {seconds.ToString(System.Globalization.CultureInfo.InvariantCulture)} "
            + $"-c:v ffv1 -pix_fmt bgr0 -c:a pcm_s16le -threads 1 -fflags +bitexact \"{path}\"";
        using (Process gen = Process.Start(new ProcessStartInfo("ffmpeg", args) { UseShellExecute = false })!)
        {
            gen.WaitForExit();
            Assert.True(gen.ExitCode == 0, $"ffmpeg could not generate the test clip (exit {gen.ExitCode}).");
        }
        try
        {
            return new VideoClip { Data = File.ReadAllBytes(path), Format = "mkv" };
        }
        finally
        {
            File.Delete(path);
        }
    }

    private static string Digest(IEnumerable<byte[]> frames, params int[] header)
    {
        using IncrementalHash hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        hash.AppendData(MemoryMarshal.AsBytes(header.AsSpan()));
        foreach (byte[] frame in frames)
        {
            hash.AppendData(BitConverter.GetBytes(frame.Length));
            hash.AppendData(frame);
        }
        return Convert.ToHexString(hash.GetHashAndReset());
    }

    private static string Digest(ReadOnlySpan<float> values, params int[] header)
    {
        using IncrementalHash hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        hash.AppendData(MemoryMarshal.AsBytes(header.AsSpan()));
        hash.AppendData(MemoryMarshal.AsBytes(values));
        return Convert.ToHexString(hash.GetHashAndReset());
    }

    private static string MaskDigest(float[]? rows, float[]? features) =>
        Digest(rows ?? [], rows?.Length ?? -1) + Digest(features ?? [], features?.Length ?? -1);

    [Ffmpeg71Fact]
    public void ReferenceVideo_DecodesAsBefore()
    {
        AudioClip soundtrack = new AudioClip { Data = [1, 2, 3], Format = "wav" };
        object prepared = Invoke("PrepareReferenceVideo", new ReferenceVideo { Video = MakeClip(12), Audio = soundtrack },
            12, 64, 48, VideoReferenceSizing.Native, CancellationToken.None)!;
        Type type = prepared.GetType();
        IReadOnlyList<byte[]> frames = (IReadOnlyList<byte[]>)type.GetProperty("Frames")!.GetValue(prepared)!;
        int width = (int)type.GetProperty("Width")!.GetValue(prepared)!;
        int height = (int)type.GetProperty("Height")!.GetValue(prepared)!;
        Assert.Same(soundtrack, type.GetProperty("Soundtrack")!.GetValue(prepared));
        Check("reference", Digest(frames, width, height, frames.Count));
    }

    [Ffmpeg71Fact]
    public void GuideVideo_DecodesAsBefore()
    {
        VideoRequest request = new VideoRequest
        {
            Prompt = "digest",
            Guides = [new VideoGuide { FrameIndex = 0, Video = MakeClip(12) }],
        };
        IReadOnlyList<MiniMaxH3RecipePipeline.PreparedGuide> guides =
            MiniMaxH3RecipePipeline.PrepareGuides(request, 32, 24, 22, CancellationToken.None);
        MiniMaxH3RecipePipeline.PreparedGuide guide = Assert.Single(guides);
        Check("guide", Digest(guide.VisualFrames!, guide.FrameIndex, guide.VisualFrames!.Count));
    }

    [Ffmpeg71Fact]
    public void MaskVideo_DecodesAndResamplesAsBefore()
    {
        VideoClip clip12 = MakeClip(12);
        VideoClip clip1 = MakeClip(1);
        // Source 12 decoded frames onto 1, 4 (down), 12 (equal) and 20 (up) latent frames; a 1-frame clip onto 1 and 5.
        List<(string Name, string Digest)> seen = [];
        foreach ((string name, VideoClip clip, int latentT) in new[]
        {
            ("mask12to1", clip12, 1), ("mask12to4", clip12, 4), ("mask12to12", clip12, 12), ("mask12to20", clip12, 20),
            ("mask1to1", clip1, 1), ("mask1to5", clip1, 5),
        })
        {
            object?[] args = [new VideoDenoiseMask { MaskVideo = clip }, latentT, 6, 8, CancellationToken.None, null];
            float[]? rows = (float[]?)Invoke("PrepareVideoMaskRows", args);
            seen.Add((name, MaskDigest(rows, (float[]?)args[5])));
        }
        CheckAll(seen);
    }

    [Ffmpeg71Fact]
    public void MaskSourceVideo_DecodesAsBefore()
    {
        // 16 requested frames from a 12-frame clip: the last decoded frame is held for the remainder.
        IReadOnlyList<byte[]> frames = (IReadOnlyList<byte[]>)Invoke("PrepareVideoMaskSource",
            new VideoDenoiseMask { SourceVideo = MakeClip(12) }, 32, 24, 16, CancellationToken.None)!;
        Check("maskSource", Digest(frames, frames.Count));
    }

    [Ffmpeg71Fact]
    public void ControlVideo_DecodesAsBefore()
    {
        IReadOnlyList<byte[]> frames = (IReadOnlyList<byte[]>)Invoke("DecodeControlFrames",
            MakeClip(12), 32, 24, 16, CancellationToken.None)!;
        Check("control", Digest(frames, frames.Count));
    }

    [Ffmpeg71Fact]
    public void VisibilityVideo_DecodesAsBefore()
    {
        using Tensor visibility = (Tensor)Invoke("DecodeVisibilityLatent",
            MakeClip(12), 12, 4, 6, 8, CancellationToken.None)!;
        Check("visibility", Digest(visibility.AsReadOnlySpan<float>(), (int)visibility.ElementCount));
    }

    /// <summary>The frame-value copy of the temporal resample needs no ffmpeg, so it runs everywhere: 1 frame, equal
    /// counts, upsampling and downsampling, with a distinct value per source entry so a wrong index or weight shows.</summary>
    [Fact]
    public void FrameValueMask_ResamplesAsBefore()
    {
        List<(string Name, string Digest)> seen = [];
        foreach ((int count, int latentT) in new[] { (1, 1), (1, 5), (5, 5), (3, 9), (9, 3), (7, 4), (4, 7), (2, 13) })
        {
            float[] values = Enumerable.Range(0, count).Select(static i => 0.05f + 0.11f * i).ToArray();
            object?[] args = [values, latentT, 6, 8, null];
            float[]? rows = (float[]?)Invoke("PackFrameValueMask", args);
            seen.Add(($"values{count}to{latentT}", MaskDigest(rows, (float[]?)args[4])));
        }
        CheckAll(seen);
    }
}
