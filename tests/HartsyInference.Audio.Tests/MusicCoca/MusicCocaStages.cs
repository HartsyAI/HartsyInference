using System.Text.Json;
using HartsyInference.Audio.Models.MusicCoca;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.MusicCoca;

/// <summary>Runs every stage of the MusicCoCa text path on one backend with upstream's own stage inputs from the
/// fixture (written by <c>tools/magenta/dump_musiccoca_text.py</c>), and checks the outputs against upstream or
/// against another backend's run. Each stage gets the upstream inputs, so an error in one stage cannot hide or mask
/// another.</summary>
internal static class MusicCocaStages
{
    // The measured CPU F32 worst cases are 1.9e-5 (text tower) and 1.0e-5 (mapper) over outputs of O(1) to O(10);
    // LiteRT's own two resolvers differ by 8e-6. The bounds leave about 5x headroom.
    public const double RawTolerance = 1e-4;
    public const double MapperTolerance = 5e-5;
    public const double EmbeddingTolerance = 1e-5;
    public const double MinCosine = 0.9999999;

    private const string Fixture = "Fixtures/Magenta/musiccoca_text.safetensors";
    private const string Meta = "Fixtures/Magenta/musiccoca_text.json";
    private const int Width = MusicCocaTextModel.Width;

    /// <summary>The fixture: prompts, upstream rows by name, and upstream token ids.</summary>
    internal sealed record Reference(string[] Prompts, Dictionary<string, float[]> Rows, int[][] Ids)
    {
        public float[] Row(string key, int p) => Rows[key].AsSpan(p * Width, Width).ToArray();

        public int[] Tokens(string key, int p) =>
            [.. Rows[key].AsSpan(p * MusicCocaQuantizer.Levels, MusicCocaQuantizer.Levels).ToArray()
                .Select(f => (int)f)];
    }

    /// <summary>One backend's stage outputs per prompt: raw text output, mapper output, and the quantizer tokens of
    /// upstream's plain and mapped quantizer inputs.</summary>
    internal sealed record Outputs(float[][] Raw, float[][] Mapped, int[][] Tokens, int[][] TokensMapped);

    public static Reference Load()
    {
        string root = AppContext.BaseDirectory;
        using JsonDocument meta = JsonDocument.Parse(File.ReadAllText(Path.Combine(root, Meta)));
        string[] prompts = [.. meta.RootElement.GetProperty("prompt_list").EnumerateArray()
            .Select(e => e.GetString()!)];
        int[][] ids = [.. meta.RootElement.GetProperty("prompts").EnumerateArray()
            .Select(e => e.GetProperty("ids").EnumerateArray().Select(i => i.GetInt32()).ToArray())];
        Dictionary<string, float[]> rows = [];
        using SafeTensorsLoader loader = new();
        loader.Load(Path.Combine(root, Fixture));
        foreach (string name in loader.Descriptors.Keys)
        {
            using Tensor tensor = loader.GetTensor(name);
            rows[name] = tensor.DType == DType.F32
                ? tensor.AsSpan<float>().ToArray()
                : [.. tensor.AsSpan<int>().ToArray().Select(i => (float)i)];
        }
        Assert.Equal(prompts.Length, ids.Length);
        return new Reference(prompts, rows, ids);
    }

    /// <summary>Runs every stage of every fixture prompt on <paramref name="backend"/> with one loaded model.</summary>
    public static Outputs Run(IBackend backend, Reference reference)
    {
        using MusicCocaTextModel model = new(MusicCocaGoldenTests.Directory);
        using MusicCocaQuantizer quantizer = new(
            Path.Combine(MusicCocaGoldenTests.Directory, "pretrained_vector_quantizer.tflite"));
        int count = reference.Prompts.Length;
        Outputs outputs = new(new float[count][], new float[count][], new int[count][], new int[count][]);
        for (int p = 0; p < count; p++)
        {
            outputs.Raw[p] = model.EncodeIds(backend, reference.Ids[p]);
            outputs.Mapped[p] = model.Map(backend, reference.Row("mapper_input", p), reference.Row("mapper_noise", p));
            outputs.Tokens[p] = quantizer.Tokenize(backend, reference.Row("quantizer_input", p));
            outputs.TokensMapped[p] = quantizer.Tokenize(backend, reference.Row("quantizer_input_mapper", p));
        }
        return outputs;
    }

    /// <summary>Asserts <paramref name="outputs"/> against upstream with the stage bounds; logs every prompt.</summary>
    public static void AssertMatchesUpstream(Outputs outputs, Reference reference, ITestOutputHelper log)
    {
        double rawWorst = 0, mapperWorst = 0, embeddingWorst = 0, cosineWorst = 1;
        List<string> failures = [];
        for (int p = 0; p < reference.Prompts.Length; p++)
        {
            (double rawDiff, double rawCos) = Compare(outputs.Raw[p], reference.Row("raw", p));
            (double mapDiff, double mapCos) = Compare(outputs.Mapped[p], reference.Row("mapper_output", p));
            bool noiseSame = MusicCocaTextModel.MapperNoise(0).AsSpan()
                .SequenceEqual(reference.Row("mapper_noise", p));
            float[] raw = [.. outputs.Raw[p]];
            float[] mapped = [.. outputs.Mapped[p]];
            MusicCocaTextModel.Normalize(raw);
            MusicCocaTextModel.Normalize(mapped);
            (double embDiff, _) = Compare(raw, reference.Row("embedding", p));
            (double embMapDiff, _) = Compare(mapped, reference.Row("embedding_mapper", p));
            embeddingWorst = Math.Max(embeddingWorst, Math.Max(embDiff, embMapDiff));
            log.WriteLine($"{Show(reference.Prompts[p])} n={reference.Ids[p].Length}: raw max|d| {rawDiff:E2} cos "
                + $"{rawCos:F9}; mapper max|d| {mapDiff:E2} cos {mapCos:F9}; unit embeddings max|d| {embDiff:E2} / "
                + $"{embMapDiff:E2}; noise {(noiseSame ? "bit-equal" : "DIFFERS")}");
            rawWorst = Math.Max(rawWorst, rawDiff);
            mapperWorst = Math.Max(mapperWorst, mapDiff);
            cosineWorst = Math.Min(cosineWorst, Math.Min(rawCos, mapCos));
            if (!noiseSame)
            {
                failures.Add($"{Show(reference.Prompts[p])}: mapper noise");
            }
            if (!outputs.Tokens[p].SequenceEqual(reference.Tokens("tokens", p)))
            {
                failures.Add($"{Show(reference.Prompts[p])}: quantizer tokens");
            }
            if (!outputs.TokensMapped[p].SequenceEqual(reference.Tokens("tokens_mapper", p)))
            {
                failures.Add($"{Show(reference.Prompts[p])}: quantizer tokens (mapper)");
            }
        }
        log.WriteLine($"worst: raw {rawWorst:E2}, mapper {mapperWorst:E2}, unit embedding {embeddingWorst:E2}, "
            + $"cosine {cosineWorst:F9}");
        Assert.Empty(failures);
        Assert.True(rawWorst <= RawTolerance, $"Text tower max |d| {rawWorst:E2} > {RawTolerance:E0}.");
        Assert.True(mapperWorst <= MapperTolerance, $"Mapper max |d| {mapperWorst:E2} > {MapperTolerance:E0}.");
        Assert.True(embeddingWorst <= EmbeddingTolerance,
            $"Unit embedding max |d| {embeddingWorst:E2} > {EmbeddingTolerance:E0}.");
        Assert.True(cosineWorst >= MinCosine, $"Worst cosine {cosineWorst:F9} < {MinCosine}.");
    }

    /// <summary>Asserts two backends' stage outputs agree: tokens equal, values within <paramref name="tolerance"/>.
    /// </summary>
    public static void AssertSame(Outputs actual, Outputs expected, double tolerance, ITestOutputHelper log)
    {
        double rawWorst = 0, mapperWorst = 0;
        for (int p = 0; p < actual.Raw.Length; p++)
        {
            rawWorst = Math.Max(rawWorst, Compare(actual.Raw[p], expected.Raw[p]).MaxAbs);
            mapperWorst = Math.Max(mapperWorst, Compare(actual.Mapped[p], expected.Mapped[p]).MaxAbs);
            Assert.Equal(expected.Tokens[p], actual.Tokens[p]);
            Assert.Equal(expected.TokensMapped[p], actual.TokensMapped[p]);
        }
        log.WriteLine($"against the CPU: raw max|d| {rawWorst:E2}, mapper max|d| {mapperWorst:E2}");
        Assert.True(rawWorst <= tolerance, $"Text tower differs from the CPU by {rawWorst:E2} > {tolerance:E0}.");
        Assert.True(mapperWorst <= tolerance, $"Mapper differs from the CPU by {mapperWorst:E2} > {tolerance:E0}.");
    }

    public static string Show(string prompt) => prompt.Length > 32 ? $"'{prompt[..32]}...'" : $"'{prompt}'";

    private static (double MaxAbs, double Cosine) Compare(float[] a, float[] b)
    {
        double max = 0, dot = 0, na = 0, nb = 0;
        for (int i = 0; i < a.Length; i++)
        {
            max = Math.Max(max, Math.Abs((double)a[i] - b[i]));
            dot += (double)a[i] * b[i];
            na += (double)a[i] * a[i];
            nb += (double)b[i] * b[i];
        }
        return (max, dot / Math.Sqrt(na * nb));
    }
}
