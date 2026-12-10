using System.Globalization;
using System.Text;
using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Duo;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests.Duo;

/// <summary>L1b parity: the cached multi-block Duo rollout against upstream inclusionAI/Duo's own streaming path (<c>MediaSession</c>: prefill,
/// eviction to the history window, denoise, commit) on a tiny seeded two-layer model with audio rows. The fixture is written by
/// <c>tests/python-reference/duo_l1b_rollout_oracle.py</c> at the commit it records; upstream's seeded noise is replayed. The engine side is
/// the product's own chunk session over a cache sized by the product's window rule, so prefill, commit and eviction are the code a run uses.
/// Eight blocks under a 51-frame window (two clean blocks behind the current one) evict five times. Two samplers: the causal release's Euler
/// steps and the distilled release's consistency re-noise.
/// <para>The bound is fixed before measuring: relRMS at most 1e-5 for every step's video and audio prediction and every block's clean latents,
/// the L3 bound. The engine and upstream sum in different orders in F32, about 1e-7 per op; a wrong mask, position, AdaLN row or history moves
/// these outputs by 1e-3 to 1e-1 (the oracle records that dropping the window alone moves the clean video by 0.9 to 6 percent past the first
/// eviction).</para></summary>
public sealed class DuoRolloutParityTests(ITestOutputHelper output)
{
    private const string Folder = "Fixtures/Duo";
    private const string Commit = "068e357ede2bdea233b408645301e522f560da73";
    private const double Bound = 1e-5;
    private const int TextWidth = 5120;

    [Fact]
    public void FixtureIsTheUpstreamRecord()
    {
        using JsonDocument meta = Meta();
        Assert.Equal("inclusionAI/Duo", meta.RootElement.GetProperty("source").GetString());
        Assert.Equal(Commit, meta.RootElement.GetProperty("commit").GetString());
        foreach (JsonProperty sensitivity in meta.RootElement.GetProperty("sensitivity").EnumerateObject())
        {
            double[] moved = sensitivity.Value.GetProperty("clean_video_rel_rms_full_history_vs_window").EnumerateArray().Select(e => e.GetDouble()).ToArray();
            // Past the first eviction (block 3) the history window must move the outputs far beyond the bound, or this comparison is blind to it.
            Assert.All(moved.Skip(3), m => Assert.True(m > 100 * Bound, $"{sensitivity.Name}: the window moves the clean video by only {m}."));
        }
    }

    [Theory]
    [InlineData("euler")]
    [InlineData("consistency")]
    public void RolloutMatchesUpstreamBlockByBlock(string name)
    {
        using JsonDocument meta = Meta();
        using SafeTensorsLoader io = Open();
        Run run = Run.Of(meta.RootElement, name);
        using MiniMaxH3Transformer transformer = Transformer(meta.RootElement, io);
        IBackend backend = TestBackends.Cpu;
        DuoSampleInput sample = Sample(meta.RootElement);
        using DuoStreamCache cache = Cache(transformer, backend, sample, run.WindowFrames);
        DuoChunkSession session = new(transformer, backend, sample, DuoRopePolicy.New, cache);

        Dictionary<(int Block, int Step), (float[] Video, float[] Audio)> predictions = [];
        Dictionary<(int Block, int Step), string> histories = [];
        session.StepPredictions = (block, step, video, audio) =>
        {
            predictions[(block, step)] = (video, audio);
            histories[(block, step)] = HistoryBlocks(cache.Groups);
        };
        float[] text = Floats(io, "text");
        int shared = sample.SharedDescriptionRows + sample.SharedCueRows;
        session.Prefill(text[..(shared * TextWidth)], Floats(io, "reference_rows"));

        StringBuilder table = new();
        table.AppendLine($"{name}: {run.Steps} steps, shift {run.Shift}, window {run.WindowFrames} frames; relRMS (max abs) per head, bound {Bound:0e0}");
        table.AppendLine("| block | history at denoise | " + string.Join(" | ", Enumerable.Range(0, run.Steps).Select(s => $"step {s} video | step {s} audio"))
            + " | clean video | clean audio |");
        List<(string What, double RelRms)> all = [];
        int cursor = shared;
        for (int block = 0; block < sample.Blocks.Count; block++)
        {
            int rows = sample.Blocks[block].BodyTextRows;
            float[] body = text[(cursor * TextWidth)..((cursor + rows) * TextWidth)];
            cursor += rows;
            string prefix = $"{name}.b{block}";
            float[] noiseVideo = Floats(io, $"{prefix}.noise_video"), noiseAudio = Floats(io, $"{prefix}.noise_audio");
            DuoRenoise? renoise = run.Stage == "causal" ? null : new DuoRenoise(Floats(io, $"{prefix}.renoise_video"), Floats(io, $"{prefix}.renoise_audio"));
            (float[] video, float[] audio) = session.GenerateBlock(block, body, noiseVideo, noiseAudio, run.Steps, run.Shift, renoise: renoise);

            // Every step reads the history upstream's denoise read, and after the commit the cache holds what upstream's does.
            string history = histories[(block, 0)];
            for (int step = 0; step < run.Steps; step++)
            {
                Assert.Equal(run.HistoryAtDenoise[block], histories[(block, step)]);
            }
            Assert.Equal(run.HistoryAfterCommit[block], HistoryBlocks(cache.Groups));

            List<string> cells = [$"{block}", history];
            for (int step = 0; step < run.Steps; step++)
            {
                (float[] v, float[] a) = predictions[(block, step)];
                cells.Add(Cell(Compare(v, Floats(io, $"{prefix}.s{step}.pred_video")), $"b{block} s{step} video", all));
                cells.Add(Cell(Compare(a, Floats(io, $"{prefix}.s{step}.pred_audio")), $"b{block} s{step} audio", all));
            }
            cells.Add(Cell(Compare(video, Floats(io, $"{prefix}.clean_video")), $"b{block} clean video", all));
            cells.Add(Cell(Compare(audio, Floats(io, $"{prefix}.clean_audio")), $"b{block} clean audio", all));
            table.AppendLine("| " + string.Join(" | ", cells) + " |");
        }
        output.WriteLine(table.ToString());

        List<(string What, double RelRms)> over = all.Where(x => x.RelRms > Bound).ToList();
        Assert.True(over.Count == 0, over.Count == 0 ? "" : $"{name}: {over.Count} of {all.Count} outputs pass the bound, the first at {over[0].What} "
            + $"(relRMS {over[0].RelRms:0.00e0}), the worst at {over.MaxBy(x => x.RelRms).What} (relRMS {over.Max(x => x.RelRms):0.00e0}).");
    }

    [Theory]
    [InlineData("euler")]
    [InlineData("consistency")]
    public void ChunkLayoutsMatchUpstream(string name)
    {
        using JsonDocument meta = Meta();
        DuoSampleInput sample = Sample(meta.RootElement);
        JsonElement blocks = meta.RootElement.GetProperty("runs").GetProperty(name).GetProperty("blocks");
        for (int block = 0; block < sample.Blocks.Count; block++)
        {
            foreach ((string key, bool clean) in new[] { ("denoise_layout", false), ("commit_layout", true) })
            {
                JsonElement want = blocks[block].GetProperty(key);
                DuoLayout layout = DuoLayoutBuilder.BuildChunk(sample, block, DuoRopePolicy.New, clean);
                string what = $"{name} block {block} {key}";
                // Live rows compare raw. Padding is tagged 0 upstream (materialize_media clamps) and -1 here; AdalnRow reads both as row 0.
                int[] tags = Ints(want.GetProperty("tags"));
                Assert.Equal(tags.Length, layout.Tags.Length);
                Assert.Equal(tags[..layout.LiveRows], layout.Tags[..layout.LiveRows]);
                Assert.All(tags[layout.LiveRows..], t => Assert.Equal(0, t));
                Assert.All(layout.Tags[layout.LiveRows..], t => Assert.Equal(-1, t));
                Assert.Equal(Ints(want.GetProperty("time_ids")), layout.TimeIds);
                double[] positions = want.GetProperty("positions").EnumerateArray().Select(e => e.GetDouble()).ToArray();
                Assert.Equal(positions.Length, layout.Positions.Length);
                for (int i = 0; i < positions.Length; i++)
                {
                    Assert.True(Math.Abs(positions[i] - layout.Positions[i]) <= 1e-9, $"{what}: position {i} is {layout.Positions[i]}, upstream {positions[i]}.");
                }
                Assert.Equal(Groups(want.GetProperty("groups")), layout.Groups.Select(Describe).ToArray());
            }
        }
    }

    /// <summary>The clean blocks the cache holds, as <c>block ids</c>, with the reference and shared rows the prefill committed.</summary>
    private static string HistoryBlocks(IReadOnlyList<DuoGroup> groups)
    {
        int reference = groups.Where(g => g.Kind == DuoGroupKind.Reference).Sum(g => g.End - g.Start);
        int shared = groups.Where(g => g.Kind == DuoGroupKind.Shared).Sum(g => g.End - g.Start);
        IEnumerable<int> clean = groups.Where(g => g.Kind == DuoGroupKind.Clean).Select(g => g.Block).Distinct();
        return $"ref {reference}, shared {shared}, clean [{string.Join(",", clean)}]";
    }

    private static string UpstreamHistory(JsonElement groups)
    {
        int reference = 0, shared = 0;
        List<int> clean = [];
        foreach (JsonElement g in groups.EnumerateArray())
        {
            int rows = g.GetProperty("end").GetInt32() - g.GetProperty("start").GetInt32();
            switch (g.GetProperty("kind").GetString())
            {
                case "reference": reference += rows; break;
                case "shared": shared += rows; break;
                case "clean":
                    int block = g.GetProperty("block").GetInt32();
                    if (!clean.Contains(block))
                    {
                        clean.Add(block);
                    }
                    break;
            }
        }
        return $"ref {reference}, shared {shared}, clean [{string.Join(",", clean)}]";
    }

    private static string[] Groups(JsonElement groups) => groups.EnumerateArray().Select(g =>
    {
        string kind = g.GetProperty("kind").GetString()!;
        string modality = g.TryGetProperty("modality", out JsonElement m) && m.ValueKind == JsonValueKind.String ? m.GetString()! : "none";
        int block = kind == "padding" ? -1 : g.GetProperty("block").GetInt32();
        return $"{kind}/{modality}/{block}/{g.GetProperty("start").GetInt32()}-{g.GetProperty("end").GetInt32()}";
    }).ToArray();

    private static string Describe(DuoGroup g) =>
        $"{g.Kind.ToString().ToLowerInvariant()}/{g.Modality.ToString().ToLowerInvariant()}/{g.Block}/{g.Start}-{g.End}";

    private static int[] Ints(JsonElement values) => values.EnumerateArray().Select(e => e.GetInt32()).ToArray();

    private static string Cell((double RelRms, float MaxAbs) m, string what, List<(string, double)> all)
    {
        all.Add((what, m.RelRms));
        return string.Create(CultureInfo.InvariantCulture, $"{m.RelRms:0.0e0} ({m.MaxAbs:0.0e0})");
    }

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

    /// <summary>The conversation as the product builds it: the two shared spans as one description span (the engine's convention), and each
    /// block's clock, frame starts and audio steps from <see cref="DuoBlockStream.BlockInput"/>.</summary>
    private static DuoSampleInput Sample(JsonElement meta)
    {
        int[] hw = Ints(meta.GetProperty("reference_latent_hw"));
        DuoGrid reference = new(1, hw[0], hw[1]);
        int[] bodies = Ints(meta.GetProperty("body_rows"));
        return new DuoSampleInput
        {
            SampleId = 0, SharedDescriptionRows = Ints(meta.GetProperty("shared_rows")).Sum(), SharedCueRows = 0, Reference = reference,
            Blocks = bodies.Select((rows, block) => DuoBlockStream.BlockInput(block, rows, reference with { Frames = 5 })).ToArray(),
            CleanBlocks = 0, NoisyBlocks = [],
        };
    }

    /// <summary>A cache sized by the run-folder route's rule for <paramref name="windowFrames"/>.</summary>
    private static DuoStreamCache Cache(MiniMaxH3Transformer transformer, IBackend backend, DuoSampleInput sample, int windowFrames)
    {
        MiniMaxH3Config config = transformer.Config;
        int rows = DuoRunInput.WindowCacheRows(sample, windowFrames, sample.Blocks.Count);
        return new DuoStreamCache(backend, config.NumLayers, config.NumAttentionHeads * config.AttentionHeadDim, rows);
    }

    private static MiniMaxH3Transformer Transformer(JsonElement meta, SafeTensorsLoader io)
    {
        JsonElement config = meta.GetProperty("config");
        MiniMaxH3Transformer transformer = new(new MiniMaxH3Config
        {
            HiddenSize = config.GetProperty("hiddenSize").GetInt32(),
            NumLayers = config.GetProperty("numLayers").GetInt32(),
            TokenRefinerNumLayers = config.GetProperty("tokenRefinerNumLayers").GetInt32(),
            NumAttentionHeads = config.GetProperty("numAttentionHeads").GetInt32(),
            AttentionHeadDim = config.GetProperty("attentionHeadDim").GetInt32(),
            FfnHiddenSize = config.GetProperty("ffnHiddenSize").GetInt32(),
            TextDim = config.GetProperty("textDim").GetInt32(),
            TimeEmbedHiddenSize = config.GetProperty("timeEmbedHiddenSize").GetInt32(),
            TimeEmbedDim = config.GetProperty("timeEmbedDim").GetInt32(),
            NormEps = config.GetProperty("normEps").GetSingle(),
            QkNormEps = config.GetProperty("qkNormEps").GetSingle(),
            FinalNormEps = config.GetProperty("finalNormEps").GetSingle(),
            RopeInvFreqLen = config.GetProperty("ropeInvFreqLen").GetInt32(),
            HasAudio = true,
            LatentsDim = 24,
            OutputHeadCount = 4,
        });
        Dictionary<string, Tensor> weights = io.GetAllTensors().Where(kv => kv.Key.StartsWith("w.", StringComparison.Ordinal))
            .ToDictionary(kv => kv.Key[2..], kv => kv.Value);
        transformer.LoadWeights(weights);
        return transformer;
    }

    private static float[] Floats(SafeTensorsLoader io, string name)
    {
        using Tensor t = io.GetTensor(name);
        return t.AsSpan<float>().ToArray();
    }

    private static JsonDocument Meta() => JsonDocument.Parse(File.ReadAllText(Path.Combine(Folder, "duo_l1b_rollout.json")));

    private static SafeTensorsLoader Open()
    {
        SafeTensorsLoader loader = new();
        loader.Load(Path.Combine(Folder, "duo_l1b_rollout.safetensors"));
        return loader;
    }

    private sealed record Run(string Stage, int Steps, double Shift, int WindowFrames, string[] HistoryAtDenoise, string[] HistoryAfterCommit)
    {
        public static Run Of(JsonElement meta, string name)
        {
            JsonElement run = meta.GetProperty("runs").GetProperty(name);
            string[] History(string key) => run.GetProperty("blocks").EnumerateArray().Select(b => UpstreamHistory(b.GetProperty(key))).ToArray();
            return new Run(run.GetProperty("stage").GetString()!, run.GetProperty("steps").GetInt32(), run.GetProperty("shift").GetDouble(),
                run.GetProperty("window_frames").GetInt32(), History("history_at_denoise"), History("kv_after_commit"));
        }
    }
}
