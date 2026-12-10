using System.Globalization;
using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Duo;
using HartsyInference.Diffusion.Models.Music;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Engine.Features.DuoConversation;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.Duo;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests.Duo;

/// <summary>L3b parity: the streamed codec decode against upstream inclusionAI/Duo's own code on tiny seeded codecs. The fixture is written by
/// <c>tests/python-reference/duo_l3b_codec_stream_oracle.py</c>: the video side is upstream's <c>StreamingVideoCodec</c> with the <c>native</c>
/// backend (one block late, 7- and 12-latent windows, the end-of-stream window with the last two latents repeated) on the L3 tiny video VAE; the
/// audio side is upstream's <c>AudioVAE.decode_block</c> (each block decoded alone and cut to the clock) on a tiny BigVGAN. The engine side is the
/// product's own <see cref="DuoVideoStreamDecoder.ForH3"/> and <see cref="DuoAudioStreamDecoder.ForH3"/> as the recipe wires them, and the
/// conversation's per-block trim.
/// <para>Bounds, fixed before measuring: relRMS at most 1e-5 for every decoder window's float pixels and every block's audio (F32 summation order
/// gives about 1e-7 per op); every published RGB byte within one level of upstream's, with at most 0.1 % of bytes one level apart (rounding of
/// values that sit on a half step).</para></summary>
public sealed class DuoCodecStreamParityTests(ITestOutputHelper output)
{
    private const string Folder = "Fixtures/Duo";
    private const double Bound = 1e-5;
    private static readonly float[] PixelMean = [0.485f, 0.456f, 0.406f];
    private static readonly float[] PixelStd = [0.229f, 0.224f, 0.225f];

    [Fact]
    public void FixtureIsTheUpstreamRecord()
    {
        using JsonDocument meta = Meta();
        Assert.Equal("inclusionAI/Duo", meta.RootElement.GetProperty("source").GetString());
        Assert.Equal("068e357ede2bdea233b408645301e522f560da73", meta.RootElement.GetProperty("commit").GetString());
        // The vocoder is scaled off its clamp, so the comparison sees the waveform, not the bound.
        Assert.True(meta.RootElement.GetProperty("audio").GetProperty("clamped_samples").GetInt32() < 100);
    }

    /// <summary>Each window the stream hands the decoder, decoded by the engine, against upstream's <c>decode_temporal</c> output after upstream's
    /// own revert (ImageNet denormalize, clamp to [0, 1]); the engine's [-1, 1] output is mapped to [0, 1].</summary>
    [Fact]
    public void EveryDecoderWindowMatchesUpstream()
    {
        using JsonDocument meta = Meta();
        using SafeTensorsLoader io = Open();
        using MiniMaxH3VideoVaeDecoder decoder = VideoDecoder(io);
        IBackend backend = TestBackends.Cpu;
        int windows = meta.RootElement.GetProperty("video").GetProperty("windows").GetInt32();
        int stride = meta.RootElement.GetProperty("video").GetProperty("pixel_stride").GetInt32();
        for (int k = 0; k < windows; k++)
        {
            using Tensor latent = Batched(io.GetTensor($"video.window{k}.latent"));
            using Tensor pixels = decoder.Decode(backend, latent);
            using Tensor raw = io.GetTensor($"video.window{k}.pixels");
            Overlaps(meta.RootElement, "windows", k, out int frames, out int tiles);
            Assert.True(tiles > 0, $"window {k}: no tile overlap holds a value outside [0, 1]");
            float[] got = Strided(pixels, stride);
            float[] wanted = Unit(raw.AsSpan<float>());
            (double rel, float max) = Compare(got, wanted);
            output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"window {k} ({latent.Shape[2]} latents -> {pixels.Shape[2]} frames): relRMS {rel:0.0e0}, max abs {max:0.0e0}"));
            output.WriteLine("  per frame: " + string.Join(" ", PerFrame(got, wanted, (int)pixels.Shape[2])
                .Select(r => r.ToString("0.0e0", CultureInfo.InvariantCulture))));
            Assert.True(rel <= Bound, $"window {k}: relRMS {rel:0.00e0}");
        }
    }

    /// <summary>One latent frame through the tiled decode (the single-frame branch an image decode takes) against upstream's
    /// <c>_adaptive_decode</c>, last frame. With the clamp before the tile blend this fails: the overlap holds values outside [0, 1].</summary>
    [Fact]
    public void ATiledSingleFrameDecodeClampsAfterTheBlend()
    {
        using JsonDocument meta = Meta();
        using SafeTensorsLoader io = Open();
        using MiniMaxH3VideoVaeDecoder decoder = VideoDecoder(io);
        int stride = meta.RootElement.GetProperty("video").GetProperty("pixel_stride").GetInt32();
        using Tensor latent = Batched(io.GetTensor("video.still.latent"));
        using Tensor pixels = decoder.Decode(TestBackends.Cpu, latent);
        using Tensor raw = io.GetTensor("video.still.pixels");
        Overlaps(meta.RootElement, "still", -1, out _, out int tiles);
        Assert.True(tiles > 0, "still: no tile overlap holds a value outside [0, 1]");
        Assert.Equal(1, pixels.Shape[2]);
        (double rel, float max) = Compare(Strided(pixels, stride), Unit(raw.AsSpan<float>()));
        output.WriteLine(string.Create(CultureInfo.InvariantCulture, $"still frame, tiled across: relRMS {rel:0.0e0}, max abs {max:0.0e0}"));
        Assert.True(rel <= Bound, $"still frame: relRMS {rel:0.00e0}");
    }

    /// <summary>Twelve latents at one spatial tile through three temporal chunks against upstream's <c>decode_temporal</c>: only the frame blend
    /// separates a clamp before it from one after it. With the clamp before the blend this fails.</summary>
    [Fact]
    public void AMultiChunkDecodeClampsAfterTheFrameBlend()
    {
        using JsonDocument meta = Meta();
        using SafeTensorsLoader io = Open();
        using MiniMaxH3VideoVaeDecoder decoder = VideoDecoder(io);
        int stride = meta.RootElement.GetProperty("video").GetProperty("pixel_stride").GetInt32();
        Overlaps(meta.RootElement, "temporal", -1, out int frames, out int tiles);
        Assert.True(frames > 0 && tiles == 0, $"temporal: frame overlaps outside [0, 1] {frames}, tile blends {tiles}; need some and none");
        using Tensor latent = Batched(io.GetTensor("video.temporal.latent"));
        using Tensor pixels = decoder.Decode(TestBackends.Cpu, latent);
        using Tensor raw = io.GetTensor("video.temporal.pixels");
        (double rel, float max) = Compare(Strided(pixels, stride), Unit(raw.AsSpan<float>()));
        output.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"12 latents, one tile ({pixels.Shape[2]} frames): relRMS {rel:0.0e0}, max abs {max:0.0e0}; {frames} frame-overlap values outside [0, 1]"));
        Assert.True(rel <= Bound, $"temporal: relRMS {rel:0.00e0}");
    }

    /// <summary>The stream's publish schedule and its RGB against upstream's packets: nothing for the first chunk, each later chunk publishes the
    /// previous block, and the end publishes the last.</summary>
    [Fact]
    public void TheVideoStreamPublishesUpstreamsBlocks()
    {
        using JsonDocument meta = Meta();
        using SafeTensorsLoader io = Open();
        using MiniMaxH3VideoVaeDecoder decoder = VideoDecoder(io);
        IBackend backend = TestBackends.Cpu;
        using DuoVideoStreamDecoder stream = DuoVideoStreamDecoder.ForH3(decoder, backend);
        JsonElement video = meta.RootElement.GetProperty("video");
        int chunks = video.GetProperty("chunks").GetInt32();
        List<IReadOnlyList<DuoDecodedBlock>> calls = [];
        for (int i = 0; i < chunks; i++)
        {
            using Tensor chunk = Batched(io.GetTensor($"video.chunk{i}"));
            calls.Add(stream.OnChunk(chunk));
        }
        calls.Add(stream.End());

        JsonElement[] schedule = [.. video.GetProperty("schedule").EnumerateArray()];
        Assert.Equal(schedule.Length, calls.Count);
        for (int call = 0; call < calls.Count; call++)
        {
            int[] blocks = [.. schedule[call].GetProperty("blocks").EnumerateArray().Select(e => e.GetInt32())];
            Assert.Equal(blocks, calls[call].Select(b => b.Block).ToArray());
            foreach (DuoDecodedBlock published in calls[call])
            {
                using Tensor want = io.GetTensor($"video.rgb{published.Block}");
                ReadOnlySpan<byte> expected = want.AsSpan<byte>();
                Assert.Equal(expected.Length, published.Rgb.Length);
                int apart = 0, worst = 0;
                for (int i = 0; i < expected.Length; i++)
                {
                    int d = Math.Abs(published.Rgb[i] - expected[i]);
                    worst = Math.Max(worst, d);
                    apart += d == 0 ? 0 : 1;
                }
                output.WriteLine($"call {call} publishes block {published.Block}: {published.Frames} frames, {apart} of {expected.Length} bytes "
                    + $"differ, largest {worst} level(s)");
                Assert.True(worst <= 1, $"block {published.Block}: a byte differs by {worst} levels");
                Assert.True(apart <= expected.Length / 1000, $"block {published.Block}: {apart} bytes differ");
            }
        }
    }

    /// <summary>Each audio block through the product's stream (no context, no lookahead, as the recipe wires it) and the conversation's trim to
    /// the clock, against upstream's <c>decode_block</c>.</summary>
    [Fact]
    public void EveryAudioBlockMatchesUpstream()
    {
        using JsonDocument meta = Meta();
        using SafeTensorsLoader io = Open();
        List<Tensor> widened = [];
        using Disposer release = new(widened);
        using MiniMaxH3AudioVaeDecoder decoder = AudioDecoder(meta.RootElement, io, widened);
        IBackend backend = TestBackends.Cpu;
        DuoCodecSpec spec = DuoCodecSpec.Get("duo_5_17");
        using DuoAudioStreamDecoder stream = DuoAudioStreamDecoder.ForH3(decoder, backend, spec, lookaheadSteps: 0, contextSteps: 0);
        JsonElement[] blocks = [.. meta.RootElement.GetProperty("audio").GetProperty("blocks").EnumerateArray()];
        List<float[]> decoded = [];
        for (int b = 0; b < blocks.Length; b++)
        {
            using Tensor latent = io.GetTensor($"audio.latent{b}");
            Publish(decoded, stream.OnBlock(Rows(latent)));
        }
        Publish(decoded, stream.End());
        Assert.Equal(blocks.Length, decoded.Count);

        for (int b = 0; b < blocks.Length; b++)
        {
            AudioBuffer trimmed = DuoConversationSession.BlockAudio(b, decoded[b]);
            using Tensor want = io.GetTensor($"audio.wave{b}");
            int samples = blocks[b].GetProperty("samples").GetInt32();
            Assert.Equal((2L, (long)samples), (want.Shape[0], want.Shape[1]));
            float[] got = [.. trimmed.Channels[0], .. trimmed.Channels[1]];
            (double rel, float max) = Compare(got, want.AsSpan<float>());
            output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"audio block {b}: {samples} samples per channel, relRMS {rel:0.0e0}, max abs {max:0.0e0}"));
            Assert.True(rel <= Bound, $"audio block {b}: relRMS {rel:0.00e0}");
        }
    }

    /// <summary>relRMS of each frame of a <c>[3, frames, ...]</c> pixel array, to show where a window differs.</summary>
    private static double[] PerFrame(float[] actual, float[] expected, int frames)
    {
        int perFrame = expected.Length / 3 / frames;
        double[] result = new double[frames];
        for (int f = 0; f < frames; f++)
        {
            double diff = 0, norm = 0;
            for (int c = 0; c < 3; c++)
            {
                for (int i = 0; i < perFrame; i++)
                {
                    int at = (((c * frames) + f) * perFrame) + i;
                    diff += (actual[at] - expected[at]) * (double)(actual[at] - expected[at]);
                    norm += expected[at] * (double)expected[at];
                }
            }
            result[f] = Math.Sqrt(diff / norm);
        }
        return result;
    }

    private static void Publish(List<float[]> decoded, float[] block)
    {
        if (block.Length > 0)
        {
            decoded.Add(block);
        }
    }

    /// <summary>A <c>[2, 32, steps]</c> latent as the stream's rows, [channel][step][width].</summary>
    private static float[] Rows(Tensor latent)
    {
        int channels = (int)latent.Shape[0], width = (int)latent.Shape[1], steps = (int)latent.Shape[2];
        ReadOnlySpan<float> src = latent.AsSpan<float>();
        float[] rows = new float[src.Length];
        for (int c = 0; c < channels; c++)
        {
            for (int s = 0; s < steps; s++)
            {
                for (int w = 0; w < width; w++)
                {
                    rows[(((c * steps) + s) * width) + w] = src[(((c * width) + w) * steps) + s];
                }
            }
        }
        return rows;
    }

    /// <summary>The engine's [-1, 1] pixels <c>[1, 3, F, H, W]</c> as [0, 1] RGB, sampled every <paramref name="stride"/>th row and column,
    /// as the fixture stores upstream's.</summary>
    private static float[] Strided(Tensor pixels, int stride)
    {
        int c = (int)pixels.Shape[1], f = (int)pixels.Shape[2], h = (int)pixels.Shape[3], w = (int)pixels.Shape[4];
        ReadOnlySpan<float> src = pixels.AsSpan<float>();
        List<float> picked = [];
        for (int ci = 0; ci < c; ci++)
        {
            for (int fi = 0; fi < f; fi++)
            {
                for (int y = 0; y < h; y += stride)
                {
                    for (int x = 0; x < w; x += stride)
                    {
                        picked.Add((src[(((((ci * f) + fi) * h) + y) * w) + x] + 1f) / 2f);
                    }
                }
            }
        }
        return [.. picked];
    }

    /// <summary>How many values of the frame and tile overlaps upstream's own <c>blend</c> received lie outside [0, 1] after the denormalize, for
    /// one decode of the fixture (recorded by the oracle). A clamp before the blend and one after it differ only there.</summary>
    private static void Overlaps(JsonElement meta, string decode, int index, out int frames, out int tiles)
    {
        JsonElement counts = meta.GetProperty("video").GetProperty("overlap_values_outside_unit").GetProperty(decode);
        JsonElement one = index < 0 ? counts : counts[index];
        frames = one.GetProperty("frames").GetInt32();
        tiles = one.GetProperty("tiles").GetInt32();
    }

    /// <summary>Upstream's raw decoder pixels <c>[3, F, h, w]</c> through its own revert: the ImageNet denormalize, then the clamp to [0, 1].</summary>
    private static float[] Unit(ReadOnlySpan<float> raw)
    {
        float[] unit = new float[raw.Length];
        int plane = raw.Length / 3;
        for (int i = 0; i < raw.Length; i++)
        {
            int c = i / plane;
            unit[i] = Math.Clamp((raw[i] * PixelStd[c]) + PixelMean[c], 0f, 1f);
        }
        return unit;
    }

    private static Tensor Batched(Tensor t)
    {
        using (t)
        {
            long[] dims = [1, .. Enumerable.Range(0, t.Shape.Rank).Select(i => t.Shape[i])];
            Tensor batched = new(new TensorShape(dims), DType.F32);
            t.AsSpan<float>().CopyTo(batched.AsSpan<float>());
            return batched;
        }
    }

    private static MiniMaxH3VideoVaeDecoder VideoDecoder(SafeTensorsLoader io)
    {
        MiniMaxH3VideoVaeDecoder decoder = new(new MiniMaxH3VideoVaeConfig { Heads = 2, DimHead = 8, NumLayers = 1, TileSize = 64, TileOverlapMin = 16 });
        decoder.LoadWeights(Weights(io, "video.w."));
        return decoder;
    }

    private static MiniMaxH3AudioVaeDecoder AudioDecoder(JsonElement meta, SafeTensorsLoader io, List<Tensor> widened)
    {
        JsonElement config = meta.GetProperty("audio").GetProperty("config");
        MiniMaxH3AudioVaeDecoder decoder = new(new MiniMaxH3AudioVaeConfig
        {
            DecoderInputChannels = config.GetProperty("latent_dim").GetInt32(),
            DecoderDim = config.GetProperty("decoder_dim").GetInt32(),
        });
        // The fixture stores the parameters as BF16 to stay small; the released file is F32, so the engine reads them widened, as it reads the release.
        // The decoder borrows some of them, so the widened copies live as long as the test's decoder.
        Dictionary<string, Tensor> weights = Weights(io, "audio.w.");
        foreach (string key in weights.Keys.ToList())
        {
            if (weights[key].DType != DType.F32)
            {
                Tensor wide = weights[key].CastTo(DType.F32);
                widened.Add(wide);
                weights[key] = wide;
            }
        }
        decoder.LoadWeights(weights);
        return decoder;
    }

    private static Dictionary<string, Tensor> Weights(SafeTensorsLoader io, string prefix) =>
        io.GetAllTensors().Where(kv => kv.Key.StartsWith(prefix, StringComparison.Ordinal)).ToDictionary(kv => kv.Key[prefix.Length..], kv => kv.Value);

    private static (double RelRms, float MaxAbs) Compare(ReadOnlySpan<float> actual, ReadOnlySpan<float> expected)
    {
        Assert.Equal(expected.Length, actual.Length);
        double diff = 0, norm = 0;
        float maxAbs = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double d = actual[i] - expected[i];
            diff += d * d;
            norm += (double)expected[i] * expected[i];
            maxAbs = MathF.Max(maxAbs, MathF.Abs((float)d));
        }
        return (Math.Sqrt(diff / norm), maxAbs);
    }

    /// <summary>Disposes the widened weights after the decoder that borrows them (declared before it, so disposed after it).</summary>
    private sealed class Disposer(List<Tensor> tensors) : IDisposable
    {
        public void Dispose() => tensors.ForEach(t => t.Dispose());
    }

    private static JsonDocument Meta() => JsonDocument.Parse(File.ReadAllText(Path.Combine(Folder, "duo_l3b_codec_stream.json")));

    private static SafeTensorsLoader Open()
    {
        SafeTensorsLoader loader = new();
        loader.Load(Path.Combine(Folder, "duo_l3b_codec_stream.safetensors"));
        return loader;
    }
}
