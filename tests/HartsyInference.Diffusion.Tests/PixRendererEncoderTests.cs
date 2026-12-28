using System.Diagnostics;
using System.IO.Compression;
using System.Text.Json;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>CPU F32 parity with the publisher's encoders on deterministic pixels. The reference always sees the complete video.</summary>
public sealed class PixRendererEncoderTests(ITestOutputHelper log)
{
    private const string Appearance = "HARTSY_PIXRENDERER_APPEARANCE";
    private const string Structure = "HARTSY_PIXRENDERER_STRUCTURE";

    [Theory]
    [InlineData(true, 1)]
    [InlineData(false, 1, 4, 8)]
    [InlineData(false, 5, 8)]
    [InlineData(false, 9, 4)]
    [InlineData(false, 1, 12)]
    public void TinyCheckpoints_MatchTorchInEveryChunk(bool appearance, params int[] chunks) => Check(appearance, null, chunks);

    [RealWeightsFact(Appearance)]
    [Trait("Category", "Integration")]
    public void AppearanceCheckpoint_MatchesTorch() => Check(true, Environment.GetEnvironmentVariable(Appearance), [1]);

    [RealWeightsFact(Structure)]
    [Trait("Category", "Integration")]
    public void StructureCheckpoint_MatchesTorch()
    {
        string? path = Environment.GetEnvironmentVariable(Structure);
        Check(false, path, [1, 4, 8]);
        Check(false, path, [9, 4]);
    }

    private void Check(bool appearance, string? path, int[] chunks)
    {
        string name = appearance ? "appearance" : "structure";
        using FileStream file = File.OpenRead(Path.Combine(AppContext.BaseDirectory, "Fixtures", "PixRendererEncoders", name + ".json.gz"));
        using GZipStream gzip = new(file, CompressionMode.Decompress);
        using JsonDocument fixture = JsonDocument.Parse(gzip);
        JsonElement data = fixture.RootElement;
        float[] expected = [.. data.GetProperty(path is null ? "tiny" : "released").EnumerateArray().Select(static x => x.GetSingle())];
        using ShardedSafeTensorSet? checkpoint = path is null ? null : ShardedSafeTensorSet.OpenFiles([path]);
        Dictionary<string, Tensor> weights = new(StringComparer.Ordinal);
        try
        {
            foreach (JsonProperty property in data.GetProperty("shapes").EnumerateObject())
            {
                string key = property.Name;
                long[] dims = [.. property.Value.EnumerateArray().Select(static x => x.GetInt64())];
                weights[key] = checkpoint?.GetTensor(key) ?? TinyWeight(key, dims, weights.Count);
            }
            using PixRendererEncoder encoder = new(new CpuBackend(), weights, appearance);
            int offset = 0, output = 0;
            foreach (int count in chunks)
            {
                using Tensor input = Pixels(count, offset, appearance);
                if (offset != 0)
                {
                    Assert.Throws<OperationCanceledException>(() => encoder.Encode(input, new CancellationToken(true)));
                    using Tensor resized = new(new TensorShape([1, 3, count, 16, 48]), DType.F32);
                    Assert.Throws<ArgumentException>(() => encoder.Encode(resized, default));
                }
                Stopwatch timer = Stopwatch.StartNew();
                using Tensor result = encoder.Encode(input, default);
                timer.Stop();
                int frames = (count + 3) / 4;
                Assert.Equal(new TensorShape([1, 48, frames, 2, 3]), result.Shape);
                float worst = 0f;
                ReadOnlySpan<float> got = result.AsReadOnlySpan<float>();
                for (int c = 0; c < 48; c++)
                {
                    int start = c * expected.Length / 48 + output * 6;
                    for (int i = 0; i < frames * 6; i++)
                        worst = Math.Max(worst, Math.Abs(got[c * frames * 6 + i] - expected[start + i]));
                }
                log.WriteLine($"{name} {count} frames at {offset}, {timer.Elapsed.TotalMilliseconds:F2} ms, max abs {worst:E3}, first {got[0]:G8}");
                Assert.True(worst < 5e-5f, $"{name} at {offset} has max abs {worst:E3}");
                offset += count;
                output += frames;
            }
            Assert.Equal(expected.Length, output * 48 * 6);
            using Tensor invalid = Pixels(1, 0, false);
            if (appearance)
            {
                using Tensor second = encoder.Encode(invalid, default);
                Assert.Equal(new TensorShape([1, 48, 1, 2, 3]), second.Shape);
            }
            else Assert.Throws<ArgumentException>(() => encoder.Encode(invalid, default));
        }
        finally
        {
            foreach (Tensor weight in weights.Values) weight.Dispose();
        }
    }

    private static Tensor TinyWeight(string key, long[] dims, int index)
    {
        Tensor weight = new(new TensorShape(dims), DType.F32);
        Span<float> data = weight.AsSpan<float>();
        float bias = key.Contains("norm", StringComparison.Ordinal) ? 1f : 0f;
        for (int i = 0; i < data.Length; i++) data[i] = bias + ((i * 73 + index * 47) % 257 - 128) / 1024f;
        if (key.Contains(".short_time.", StringComparison.Ordinal)) data.Fill(0.5f);
        return weight;
    }

    private static Tensor Pixels(int count, int start, bool appearance)
    {
        Tensor input = new(new TensorShape([1, 3, count, 32, 48]), DType.F32);
        Span<float> values = input.AsSpan<float>();
        int frames = appearance ? 1 : 13;
        for (int channel = 0; channel < 3; channel++)
        {
            int index = (channel * frames + start) * 32 * 48;
            for (int i = 0; i < count * 32 * 48; i++) values[channel * count * 32 * 48 + i] = ((index + i) * 187 % 257 - 128) / 128f;
        }
        return input;
    }
}
