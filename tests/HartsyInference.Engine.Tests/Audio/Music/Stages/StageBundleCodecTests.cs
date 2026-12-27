using System.Reflection;
using System.Text;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.Engine.Tests.Audio.Music.Stages;

/// <summary>The stage bundle's file format, with no model and no fixture: written from numbers, read back, and damaged one field at a time. A damaged or foreign file has to be a client
/// error that names what is wrong, never a crash or a quiet wrong song.</summary>
public sealed class StageBundleCodecTests
{
    private static readonly StageSchema Schema = Yue2StageSchema.Schema;
    private static readonly CheckpointIdentity Identity = new("yue2_3b_bf16.safetensors", 7_800_000_000, new string('a', 64));

    private static float[] Latents(int frames, float value = 0.25f) => [.. Enumerable.Range(0, frames * 64).Select(i => value + i * 1e-3f)];

    private static Yue2StagesBuilder Made() => new();

    /// <summary>The stages of a small finished song.</summary>
    public sealed class Yue2StagesBuilder
    {
        public int[] ScoreIds { get; set; } = [11, 12, 13];
        public string ScoreText { get; set; } = "X:1\nK:C\nCDEF|\n";
        public int[]? Codec { get; set; } = [5, 6, 7, 8];
        public float[]? Latents { get; set; } = StageBundleCodecTests.Latents(4);
        public bool SemanticTruncated { get; set; }
        public double Budget { get; set; } = 12.5;

        internal StageOutputs Outputs() => Yue2StageSchema.ToOutputs(new HartsyInference.Audio.Pipelines.Yue2Stages
        {
            ScoreText = ScoreText, ScoreIds = ScoreIds, Codec = Codec, Latents = Latents, SemanticTruncated = SemanticTruncated, BudgetSeconds = Budget,
        }, 64);
    }

    private static StageBundle Bundle(StageOutputs outputs, IReadOnlyDictionary<string, string>? request = null) => new(
        StageBundleCodec.CurrentVersion, Yue2StageSchema.Family, Identity, "2.0.0-test", request ?? new Dictionary<string, string> { ["Prompt"] = "la la", ["Seed"] = "7" }, outputs);

    private static byte[] Written(Yue2StagesBuilder? stages = null) => StageBundleCodec.Write(Schema, Bundle((stages ?? Made()).Outputs()));

    /// <summary>The bytes with the metadata edited by <paramref name="edit"/>; the arrays are carried over unchanged.</summary>
    private static byte[] WithMetadata(byte[] bytes, Action<Dictionary<string, string>> edit, Func<SafeTensorsBlobEntry, SafeTensorsBlobEntry?>? entries = null,
        IEnumerable<SafeTensorsBlobEntry>? extra = null)
    {
        SafeTensorsBlobContents contents = SafeTensorsBlob.Read(bytes, new SafeTensorsBlobLimits(1 << 24), "test");
        Dictionary<string, string> metadata = new(contents.Metadata, StringComparer.Ordinal);
        edit(metadata);
        List<SafeTensorsBlobEntry> list = [];
        foreach (string name in contents.Names)
        {
            contents.TryGet(name, out SafeTensorDescriptor descriptor);
            SafeTensorsBlobEntry entry = new(name, descriptor.DType, [.. Enumerable.Range(0, descriptor.Shape.Rank).Select(d => descriptor.Shape[d])], contents.Data(name).ToArray());
            if ((entries is null ? entry : entries(entry)) is { } kept) list.Add(kept);
        }
        if (extra is not null) list.AddRange(extra);
        return SafeTensorsBlob.Write(list, metadata);
    }

    private static string Reads(byte[] bytes)
        => Assert.Throws<StageBundleException>(() => StageBundleCodec.Read(Schema, bytes)).Message;

    [Fact]
    public void ABundleReadsBackAsItWasWritten()
    {
        StageBundle read = StageBundleCodec.Read(Schema, Written());

        Assert.Equal(StageBundleCodec.CurrentVersion, read.FormatVersion);
        Assert.Equal("yue2", read.Family);
        Assert.Equal(Identity, read.Checkpoint);
        Assert.Equal("2.0.0-test", read.EngineVersion);
        Assert.Equal("la la", read.Request["Prompt"]);
        Assert.Equal(["score", "semantic", "acoustic"], read.Outputs.Held);
        Assert.Equal("X:1\nK:C\nCDEF|\n", read.Outputs.ScoreText);
        HartsyInference.Audio.Pipelines.Yue2Stages stages = Yue2StageSchema.ToStages(read.Outputs);
        Assert.Equal([11, 12, 13], stages.ScoreIds);
        Assert.Equal([5, 6, 7, 8], stages.Codec!);
        Assert.Equal(Latents(4), stages.Latents);
        Assert.Equal(12.5, stages.BudgetSeconds);
    }

    [Fact]
    public void ABundleHoldsOnlyTheStagesThatRan()
    {
        byte[] scoreOnly = Written(new Yue2StagesBuilder { Codec = null, Latents = null });
        byte[] semanticOnly = Written(new Yue2StagesBuilder { Latents = null });

        Assert.Equal(["score"], StageBundleCodec.Read(Schema, scoreOnly).Outputs.Held);
        Assert.Equal(["score", "semantic"], StageBundleCodec.Read(Schema, semanticOnly).Outputs.Held);
        Assert.Null(Yue2StageSchema.ToStages(StageBundleCodec.Read(Schema, semanticOnly).Outputs).Latents);
    }

    [Fact]
    public void ASongWithoutAScoreStillHoldsTheScoreStage()
    {
        byte[] bytes = Written(new Yue2StagesBuilder { ScoreIds = [], ScoreText = "" });

        StageBundle read = StageBundleCodec.Read(Schema, bytes);

        Assert.Equal("score", read.Outputs.Held[0]);
        Assert.Empty(Yue2StageSchema.ToStages(read.Outputs).ScoreIds);
    }

    [Fact]
    public void TheDefaultResumeStageFollowsTheLastStageHeld()
    {
        Assert.Equal(["semantic", "acoustic", "decode"], Schema.ResumeStages);
        Assert.Equal("acoustic", Schema.Outputs[1].ResumeStage);
    }

    public static TheoryData<string, Func<byte[], byte[]>, string> Damage() => new()
    {
        { "another format version", b => WithMetadata(b, m => m["hartsy.stages.version"] = "2"), "format 2" },
        { "a version that is no number", b => WithMetadata(b, m => m["hartsy.stages.version"] = "one"), "not a number" },
        { "another family", b => WithMetadata(b, m => m["hartsy.stages.family"] = "ace"), "'ace' family" },
        { "no family note", b => WithMetadata(b, m => m.Remove("hartsy.stages.family")), "hartsy.stages.family" },
        { "no request note", b => WithMetadata(b, m => m.Remove("hartsy.stages.request")), "hartsy.stages.request" },
        { "a request that is not json", b => WithMetadata(b, m => m["hartsy.stages.request"] = "{not json"), "hartsy.stages.request" },
        { "a request field this engine does not know", b => WithMetadata(b, m => m["hartsy.stages.request"] = "{\"Surprise\":\"1\"}"), "'Surprise'" },
        { "a checkpoint note that is not json", b => WithMetadata(b, m => m["hartsy.stages.checkpoint"] = "yue2"), "hartsy.stages.checkpoint" },
        { "stages that are not a leading run", b => WithMetadata(b, m => m["hartsy.stages.held"] = "[\"semantic\"]"), "leading run" },
        { "an unknown stage", b => WithMetadata(b, m => m["hartsy.stages.held"] = "[\"score\",\"mix\"]"), "leading run" },
        { "no stages", b => WithMetadata(b, m => m["hartsy.stages.held"] = "[]"), "leading run" },
        { "no hash note", b => WithMetadata(b, m => m.Remove("hartsy.stages.hashes")), "hartsy.stages.hashes" },
        { "no score text note", b => WithMetadata(b, m => m.Remove("hartsy.stages.score")), "hartsy.stages.score" },
        { "a changed score text", b => WithMetadata(b, m => m["hartsy.stages.score"] = "X:1\nK:D\n"), "score text" },
        {
            "an array the stages do not have",
            b => WithMetadata(b, _ => { }, extra: [SafeTensorsBlobEntry.FromInts("extra", [1, 2], 2)]), "'extra'"
        },
        { "a missing array", b => WithMetadata(b, _ => { }, e => e.Name == "latents" ? null : e), "no array 'latents'" },
        {
            "an array of another type",
            b => WithMetadata(b, _ => { }, e => e.Name == "semantic_ids" ? SafeTensorsBlobEntry.FromFloats("semantic_ids", [5, 6, 7, 8], 4) : e), "semantic_ids"
        },
        {
            "an array of another rank",
            b => WithMetadata(b, _ => { }, e => e.Name == "latents" ? SafeTensorsBlobEntry.FromFloats("latents", Latents(4), 4 * 64) : e), "latents"
        },
        {
            "a flipped byte in an array",
            b => WithMetadata(b, _ => { }, e => e.Name == "semantic_ids" ? e with { Data = Flip(e.Data) } : e), "does not match its hash"
        },
        { "a missing array hash", b => WithMetadata(b, m => m["hartsy.stages.hashes"] = "{}"), "does not match its hash" },
        { "bytes that are no safetensors file", _ => Encoding.UTF8.GetBytes("this is not a bundle at all"), "safetensors" },
        { "an empty file", _ => [], "safetensors" },
        { "a file cut short", b => b[..(b.Length / 2)], "safetensors" },
        { "a header that claims more than the file holds", b => { byte[] copy = [.. b]; copy[7] = 0x7F; return copy; }, "safetensors" },
    };

    private static ReadOnlyMemory<byte> Flip(ReadOnlyMemory<byte> data)
    {
        byte[] copy = data.ToArray();
        copy[0] ^= 0x01;
        return copy;
    }

    [Theory]
    [MemberData(nameof(Damage))]
    public void ADamagedBundleIsAClientErrorThatNamesWhatIsWrong(string what, Func<byte[], byte[]> damage, string fragment)
    {
        string message = Reads(damage(Written()));

        Assert.True(message.Contains(fragment, StringComparison.Ordinal), $"{what}: '{message}' should mention '{fragment}'.");
    }

    public static TheoryData<string, Yue2StagesBuilder, string> BadContent() => new()
    {
        { "a codec id outside the codec", new Yue2StagesBuilder { Codec = [5, 40000, 7, 8] }, "outside the codec" },
        { "a negative codec id", new Yue2StagesBuilder { Codec = [5, -1, 7, 8] }, "outside the codec" },
        { "no codec tokens", new Yue2StagesBuilder { Codec = [], Latents = null }, "holds 0 tokens" },
        { "a score id outside the vocabulary", new Yue2StagesBuilder { ScoreIds = [1, 999_999_999, 3] }, "outside the text vocabulary" },
        { "latents with another frame count", new Yue2StagesBuilder { Latents = Latents(5) }, "one frame per token" },
        {
            "latents with a value that is not finite",
            new Yue2StagesBuilder { Latents = [.. Latents(4).Select((v, i) => i == 100 ? float.NaN : v)] }, "not a finite number"
        },
        { "an infinite latent", new Yue2StagesBuilder { Latents = [.. Latents(4).Select((v, i) => i == 3 ? float.PositiveInfinity : v)] }, "not a finite number" },
        { "a budget longer than any song", new Yue2StagesBuilder { Budget = 1e9 }, "budgetSeconds" },
        { "a negative budget", new Yue2StagesBuilder { Budget = -1 }, "budgetSeconds" },
    };

    [Theory]
    [MemberData(nameof(BadContent))]
    public void ContentThatTheFamilyCannotContinueFromIsRefusedByName(string what, Yue2StagesBuilder stages, string fragment)
    {
        string message = Reads(Written(stages));

        Assert.True(message.Contains(fragment, StringComparison.Ordinal), $"{what}: '{message}' should mention '{fragment}'.");
    }

    [Fact]
    public void ALatentArrayOfAnotherWidthIsRefusedBeforeItIsUsed()
    {
        StageOutputs good = Made().Outputs();
        Dictionary<string, StageArray> arrays = new(good.Arrays) { ["latents"] = StageArray.OfFloats(Latents(4), 8, 32) };
        byte[] bytes = StageBundleCodec.Write(Schema, Bundle(new StageOutputs(good.Held, good.ScoreText, arrays, good.Limits)));

        string message = Reads(bytes);

        Assert.Contains("[4, 64]", message);
    }

    [Fact]
    public void ALatentArrayWithTheRightFramesAndAnotherWidthIsRefusedByItsShape()
    {
        StageOutputs good = Made().Outputs();
        Dictionary<string, StageArray> arrays = new(good.Arrays) { ["latents"] = StageArray.OfFloats(Latents(4)[..(4 * 32)], 4, 32) };
        byte[] bytes = StageBundleCodec.Write(Schema, Bundle(new StageOutputs(good.Held, good.ScoreText, arrays, good.Limits)));

        string message = Reads(bytes);

        Assert.Contains("'latents' is [4, 32]; it must be [4, 64]", message);
    }

    [Fact]
    public void ABundleOverTheFamilysLimitIsRefusedBeforeAnythingIsAllocated()
    {
        byte[] huge = new byte[(12 << 20) + 1];

        string message = Reads(huge);

        Assert.Contains("safetensors", message);
        Assert.Contains($"over the {12 << 20}-byte limit", message);
    }

    [Fact]
    public void ABundleHoldsNoFolderAndNoUserName()
    {
        string marker = "SecretMarkerFolder";
        MusicRequest request = new()
        {
            Prompt = "words",
            Memory = new() { PrimaryDevice = "cuda:987", RamLimit = "12345MiB" },
            Decoder = $@"C:\Users\{Environment.UserName}\{marker}\decoder.safetensors",
            Loras = new LoraStack { Entries = [new LoraEntry { Model = $@"D:\{marker}\loras\style.safetensors", Weight = 0.5 }] },
        };
        string dir = Directory.CreateTempSubdirectory(marker).FullName;
        try
        {
            string file = Path.Combine(dir, "yue2_test.safetensors");
            File.WriteAllBytes(file, SafeTensorsBlob.Write([SafeTensorsBlobEntry.FromFloats("w", [1f], 1)]));
            CheckpointIdentity identity = CheckpointIdentity.Of(file);
            StageBundle bundle = new(1, "yue2", identity, "2.0.0", MusicRequestFields.Describe(request), Made().Outputs());

            string text = Encoding.UTF8.GetString(StageBundleCodec.Write(Schema, bundle));

            Assert.DoesNotContain(marker, text, StringComparison.OrdinalIgnoreCase);
            Assert.DoesNotContain("cuda:987", text);
            Assert.DoesNotContain("12345MiB", text);
            if (Environment.UserName.Length >= 4) Assert.DoesNotContain(Environment.UserName, text, StringComparison.OrdinalIgnoreCase);
            Assert.Contains("yue2_test.safetensors", text);
            Assert.Contains("style.safetensors@0.5", text);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>A new request property must be stored in the bundle or named here with the reason it is not, so a bundle never silently drops a setting a resume would need.</summary>
    [Fact]
    public void EveryRequestPropertyIsStoredOrExemptWithAReason()
    {
        string[] properties = [.. typeof(MusicRequest).GetProperties(BindingFlags.Public | BindingFlags.Instance).Select(p => p.Name)];

        string[] unlisted = [.. properties.Where(name => !MusicRequestFields.IsKnown(name) && !MusicRequestFields.Exempt.Contains(name))];

        Assert.True(unlisted.Length == 0, "MusicRequest properties neither stored nor exempt in MusicRequestFields: " + string.Join(", ", unlisted));
        Assert.All(MusicRequestFields.Exempt, name => Assert.Contains(name, properties));
    }

    [Fact]
    public void EveryStoredFieldRoundTripsAsText()
    {
        MusicRequest request = new()
        {
            Prompt = "p", Genre = "g", Duration = 30.5, Seed = 9, InferSteps = 12, CfgScale = 1.5, Temperature = 0.8, TopK = 40, TopP = 0.9, RepetitionPenalty = 1.1,
            Yue2Cot = "full", Yue2Abc = "X:1\n", Yue2PenaltyWindow = 64, Yue2MinTokens = 10, WavFormat = HartsyInference.Audio.Io.WavSampleFormat.Float32,
            Cleanup = "buzz",
        };

        SortedDictionary<string, string> fields = MusicRequestFields.Describe(request);
        MusicRequest again = new() { Prompt = "" };
        foreach ((string name, string value) in fields) again = MusicRequestFields.Set(again, name, value);

        Assert.Equal(fields, MusicRequestFields.Describe(again));
    }

    [Fact]
    public void ASettingThatIsNoValueThisEngineReadsIsRefusedByName()
    {
        StageBundleException error = Assert.Throws<StageBundleException>(() => MusicRequestFields.Set(new MusicRequest { Prompt = "" }, "Duration", "long"));

        Assert.Contains("Duration", error.Message);
    }

    [Fact]
    public void ACheckpointIdentityNamesTheFileAndHashesItsHeader()
    {
        string dir = Directory.CreateTempSubdirectory("identity").FullName;
        try
        {
            string a = Path.Combine(dir, "a.safetensors");
            string b = Path.Combine(dir, "b.safetensors");
            File.WriteAllBytes(a, SafeTensorsBlob.Write([SafeTensorsBlobEntry.FromFloats("w", [1f, 2f], 2)]));
            File.WriteAllBytes(b, SafeTensorsBlob.Write([SafeTensorsBlobEntry.FromFloats("w", [9f, 9f], 2)]));
            string other = Path.Combine(dir, "c.safetensors");
            File.WriteAllBytes(other, SafeTensorsBlob.Write([SafeTensorsBlobEntry.FromFloats("v", [1f, 2f], 2)]));

            CheckpointIdentity first = CheckpointIdentity.Of(a);

            Assert.Equal("a.safetensors", first.FileName);
            Assert.Equal(new FileInfo(a).Length, first.Size);
            Assert.Equal(64, first.HeaderSha256.Length);
            Assert.Equal(first.HeaderSha256, CheckpointIdentity.Of(b).HeaderSha256);
            Assert.NotEqual(first.HeaderSha256, CheckpointIdentity.Of(other).HeaderSha256);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void ABlobHonoursItsLimitsBeforeParsing()
    {
        byte[] bytes = SafeTensorsBlob.Write([SafeTensorsBlobEntry.FromFloats("w", [1f, 2f], 2)]);

        Assert.Throws<HartsyInference.Core.Exceptions.HartsyInferenceException>(() => SafeTensorsBlob.Read(bytes, new SafeTensorsBlobLimits(bytes.Length - 1), "test"));
        Assert.Throws<HartsyInference.Core.Exceptions.HartsyInferenceException>(() => SafeTensorsBlob.Read(bytes, new SafeTensorsBlobLimits(1 << 20, MaxTensors: 0), "test"));
        Assert.Equal([1f, 2f], SafeTensorsBlob.Read(bytes, new SafeTensorsBlobLimits(1 << 20), "test").Floats("w"));
    }
}
