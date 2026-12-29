using System.Text;
using System.Text.Json;
using HartsyInference.Audio.Io;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests.Shared;
using Xunit;
using Capture = HartsyInference.GenCapture.Program;

namespace HartsyInference.Cli.Tests;

/// <summary>Manifest commands reload the process-wide settings file.</summary>
[CollectionDefinition("GenerationCaptures", DisableParallelization = true)]
public sealed class GenerationCaptureCollection;

/// <summary>Runs the generation evidence commands against tiny local captures.</summary>
[Collection("GenerationCaptures")]
public sealed class GenerationEvidenceTests : IDisposable
{
    private const string Header = "index\ttoken_id\tlogprob\ttop_id\ttop_logprob\n";
    private const string Scores = Header + "0\t42\t-0.25\t42\t-0.25\n";
    private static readonly string BaseCommit = new('a', 40);
    private static readonly string CandidateCommit = new('b', 40);
    private readonly string _root = Directory.CreateTempSubdirectory("capture-").FullName;
    private readonly string _baseline;
    private readonly string _candidate;
    private readonly string _inputs;
    private readonly string _model;

    public GenerationEvidenceTests()
    {
        _baseline = Directory.CreateDirectory(Path.Combine(_root, "base")).FullName;
        _candidate = Directory.CreateDirectory(Path.Combine(_root, "candidate")).FullName;
        _model = Path.Combine(_root, "model");
        _inputs = Path.Combine(_root, "request");
        File.WriteAllText(_model, "checkpoint");
        File.WriteAllText(_inputs, "prompt, seed 1");
    }

    [Fact]
    public void CpuManifestReadsSettingsBeforeRecordingEachCapture()
    {
        string? previous = KnobFile.ExplicitPath;
        try
        {
            string settings = Path.Combine(_root, "settings.json");
            KnobFile.ExplicitPath = settings;
            File.WriteAllText(settings, """{"settings":{"numerics.cpuThreads":1}}""");
            Pair("text.tsv", Encoding.UTF8.GetBytes(Scores));
            Assert.Equal(0, Compare("text.tsv"));
            Assert.Contains(HartsyInference.GenCapture.CaptureManifest.Hash(settings),
                File.ReadAllText(Path.Combine(_baseline, "manifest.json")));
            File.WriteAllText(settings, """{"settings":{"numerics.cpuThreads":2}}""");
            Record(_candidate, CandidateCommit);
            Assert.NotEqual(0, Compare("text.tsv"));
        }
        finally
        {
            KnobFile.ExplicitPath = previous;
            KnobFile.Reload();
        }
    }

    [Fact]
    public void ManifestLoadsTheSpecifiedSettingsFileAndRejectsAnUnreadableSelection()
    {
        string? previous = KnobFile.ExplicitPath;
        try
        {
            string settings = Path.Combine(_root, "isolated settings.json");
            string[] args = ["manifest", "--dir", _baseline, "--commit", BaseCommit, "--backend", "cpu",
                "--model", _model, "--inputs", _inputs, "--settings-file", settings];
            File.WriteAllText(Path.Combine(_baseline, "text.tsv"), Scores);
            Assert.NotEqual(0, Capture.Main(args));
            File.WriteAllText(settings, """{"settings":{"numerics.cpuThreads":1}}""");
            Assert.Equal(0, Capture.Main(args));
            using JsonDocument recorded = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(_baseline, "manifest.json")));
            Assert.Equal(settings, recorded.RootElement.GetProperty("settingsFile").GetString());
            Assert.Equal(HartsyInference.GenCapture.CaptureManifest.Hash(settings),
                recorded.RootElement.GetProperty("settingsSha256").GetString());
            Assert.NotEqual(0, Capture.Main([.. args[..^1], " "]));
            Assert.NotEqual(0, Capture.Main([.. args, "--settings-file", settings]));
        }
        finally
        {
            KnobFile.ExplicitPath = previous;
            KnobFile.Reload();
        }
    }

    [Fact]
    public void BothForcedAndTopLogProbabilitiesMustMeetTheDeclaredLimit()
    {
        Pair("text.tsv", Encoding.UTF8.GetBytes(Header + "0\t42\t-3\t99\t-0.25\n"),
            Encoding.UTF8.GetBytes(Header + "0\t42\t-3.05\t99\t-0.25\n"));
        Assert.Equal(0, Compare("text.tsv", "--logprob-tol", "0.1"));
        Assert.NotEqual(0, Compare("text.tsv", "--logprob-tol", "0.01"));
        File.WriteAllText(Path.Combine(_candidate, "text.tsv"), Header + "0\t42\t-3\t99\t-0.2\n");
        Record(_candidate, CandidateCommit);
        Assert.NotEqual(0, Compare("text.tsv", "--logprob-tol", "0.01"));
    }

    [Theory]
    [InlineData(Header)]
    [InlineData("SKIPPED\n")]
    [InlineData(Header + "1\t42\t-0.25\t42\t-0.25\n")]
    [InlineData(Header + "0\t42\tNaN\t42\t-0.25\n")]
    [InlineData(Header + "0\t-1\t-0.25\t42\t-0.25\n")]
    [InlineData(Header + "0\t42\t-0.25\t42\tInfinity\n")]
    [InlineData(Header + "0\t42\t0.25\t42\t0.25\n")]
    [InlineData(Header + "0\t42\t-0.1\t99\t-0.25\n")]
    [InlineData(Header + "0\t42\t-0.5\t42\t-0.25\n")]
    public void MatchingInvalidScoresCannotPass(string payload)
    {
        Pair("text.tsv", Encoding.UTF8.GetBytes(payload));
        Assert.NotEqual(0, Compare("text.tsv"));
    }

    [Theory]
    [InlineData("0\t99\t-0.25\t42\t-0.25\n")]
    [InlineData("0\t42\t-0.25\t99\t-0.25\n")]
    public void TokenIdentityIsIndependentOfTheTolerance(string row)
    {
        Pair("text.tsv", Encoding.UTF8.GetBytes(Scores), Encoding.UTF8.GetBytes(Header + row));
        Assert.NotEqual(0, Compare("text.tsv", "--logprob-tol", "100"));
    }

    [Fact]
    public void EmptyPartialNonFiniteAndZeroDumpsFailEvenWhenIdentical()
    {
        foreach (byte[] bytes in new byte[][] { [], [1, 2], BitConverter.GetBytes(float.NaN),
            BitConverter.GetBytes(float.PositiveInfinity), BitConverter.GetBytes(0f) })
        {
            Pair("data.bin", bytes);
            Assert.NotEqual(0, Compare("data.bin"));
        }
        Pair("data.bin", BitConverter.GetBytes(1f));
        Assert.Equal(0, Compare("data.bin"));
    }

    [Theory]
    [InlineData("--max-abs", "NaN")]
    [InlineData("--max-rel", "Infinity")]
    [InlineData("--logprob-tol", "-1")]
    [InlineData("--pcm-lsb", "0.25")]
    [InlineData("--png-levels", "-1")]
    [InlineData("--logprob-toll", "0")]
    public void InvalidLimitsCannotSilentlySelectTheDefaults(string key, string value)
    {
        Pair("text.tsv", Encoding.UTF8.GetBytes(Scores));
        Assert.NotEqual(0, Compare("text.tsv", key, value));
    }

    [Fact]
    public void AHashOnlyFileCannotSatisfyTheRequiredArtifact()
    {
        Pair("log.txt", "completed"u8.ToArray());
        Assert.NotEqual(0, Compare("log.txt"));
        Assert.NotEqual(0, Compare("missing.tsv"));
        Assert.Equal(0, Capture.Main(["compare", "--baseline", _baseline, "--candidate", _candidate]));
    }

    [Theory]
    [InlineData("model")]
    [InlineData("inputs")]
    [InlineData("commit")]
    [InlineData("extra")]
    public void InconsistentCapturedIdentitiesOrFileSetsAreRejected(string mismatch)
    {
        Pair("text.tsv", Encoding.UTF8.GetBytes(Scores));
        if (mismatch == "model") File.AppendAllText(_model, "-replacement");
        if (mismatch == "inputs") File.AppendAllText(_inputs, "-changed");
        if (mismatch == "extra") File.WriteAllText(Path.Combine(_candidate, "other.txt"), "extra");
        Record(_candidate, mismatch == "commit" ? BaseCommit : CandidateCommit);
        Assert.NotEqual(0, Compare("text.tsv"));
    }

    [Fact]
    public void TwoCopiesOfTheSameRevisionCannotCountAsAnAB()
    {
        Pair("text.tsv", Encoding.UTF8.GetBytes(Scores));
        Record(_candidate, BaseCommit);
        Assert.NotEqual(0, Capture.Main(["compare", "--baseline", _baseline, "--candidate", _candidate,
            "--require", "text.tsv", "--baseline-commit", BaseCommit, "--candidate-commit", BaseCommit]));
    }

    [Theory]
    [InlineData("deleted")]
    [InlineData("edited")]
    [InlineData("missing-manifest")]
    public void ChangingBothArmsAfterRecordingCannotPass(string change)
    {
        Pair("text.tsv", Encoding.UTF8.GetBytes(Scores));
        Assert.Equal(0, Compare("text.tsv"));
        foreach (string dir in new[] { _baseline, _candidate })
        {
            string path = Path.Combine(dir, "text.tsv");
            if (change == "deleted") File.Delete(path);
            if (change == "edited") File.AppendAllText(path, "1\t1\t-1\t1\t-1\n");
            if (change == "missing-manifest") File.Delete(Path.Combine(dir, "manifest.json"));
        }
        Assert.NotEqual(0, Compare("text.tsv"));
    }

    [Fact]
    public void NonFiniteTensorOrExtraOutputCannotHideInATensorBundle()
    {
        using Tensor tensor = new(new TensorShape(1), DType.F32);
        Dictionary<string, Tensor> weights = new() { ["primary"] = tensor };
        void Write(string dir) => SafeTensorsWriter.Save(Path.Combine(dir, "layer.safetensors"), weights);
        foreach (float value in new[] { float.NegativeInfinity, 3f })
        {
            tensor.AsSpan<float>()[0] = value;
            Write(_baseline);
            Write(_candidate);
            RecordBoth();
            Assert.Equal(float.IsFinite(value), Compare("layer.safetensors") == 0);
        }
        weights.Add("extra", tensor);
        Write(_candidate);
        Record(_candidate, CandidateCommit);
        Assert.NotEqual(0, Compare("layer.safetensors"));
    }

    [Fact]
    public void ExactComparisonKeepsDoublePrecision()
    {
        using Tensor tensor = new(new TensorShape(1), DType.F64);
        Dictionary<string, Tensor> weights = new() { ["value"] = tensor };
        tensor.AsSpan<double>()[0] = 1d;
        SafeTensorsWriter.Save(Path.Combine(_baseline, "layer.safetensors"), weights);
        tensor.AsSpan<double>()[0] = 1.0000000001d;
        SafeTensorsWriter.Save(Path.Combine(_candidate, "layer.safetensors"), weights);
        RecordBoth();
        Assert.Equal(0, Compare("layer.safetensors"));
        Assert.NotEqual(0, Compare("layer.safetensors", "--max-abs", "0", "--max-rel", "0"));
    }

    [Fact]
    public void DiscreteTensorValuesAreExactEvenBeyondFloatPrecision()
    {
        using Tensor tensor = new(new TensorShape(1), DType.I32);
        Dictionary<string, Tensor> weights = new() { ["ids"] = tensor };
        tensor.AsSpan<int>()[0] = 16777216;
        SafeTensorsWriter.Save(Path.Combine(_baseline, "ids.safetensors"), weights);
        SafeTensorsWriter.Save(Path.Combine(_candidate, "ids.safetensors"), weights);
        RecordBoth();
        Assert.Equal(0, Compare("ids.safetensors"));
        tensor.AsSpan<int>()[0]++;
        SafeTensorsWriter.Save(Path.Combine(_candidate, "ids.safetensors"), weights);
        Record(_candidate, CandidateCommit);
        Assert.NotEqual(0, Compare("ids.safetensors", "--max-abs", "10"));
    }

    [Fact]
    public void MatchingTruncatedWavesCannotBeZeroPaddedToAgreement()
    {
        using MemoryStream wave = new();
        WavFile.WriteMono16(wave, [0.25f, 0.5f], 16000);
        Pair("clip.wav", wave.ToArray()[..^2]);
        Assert.NotEqual(0, Compare("clip.wav"));
    }

    [Fact]
    public void ImageAndAudioCompareDecodedValuesAndRejectZeroPrimaryOutputs()
    {
        Pair("frame.png", TestPngBuilder.Build(1, 1, 8, 2, [[10, 0, 1]]),
            TestPngBuilder.Build(1, 1, 8, 2, [[11, 0, 1]]));
        Assert.NotEqual(0, Compare("frame.png"));
        Assert.Equal(0, Compare("frame.png", "--png-levels", "1"));
        Pair("frame.png", TestPngBuilder.Build(1, 1, 8, 2, [[0, 0, 0]]));
        Assert.NotEqual(0, Compare("frame.png"));
        foreach (float value in new[] { 0f, 0.25f })
        {
            WavFile.WriteMono16(Path.Combine(_baseline, "clip.wav"), [value, -value], 16000);
            WavFile.WriteMono16(Path.Combine(_candidate, "clip.wav"), [value, -value], 16000);
            RecordBoth();
            Assert.Equal(value != 0, Compare("clip.wav") == 0);
        }
    }

    private void Pair(string file, byte[] baseline, byte[]? candidate = null)
    {
        File.WriteAllBytes(Path.Combine(_baseline, file), baseline);
        File.WriteAllBytes(Path.Combine(_candidate, file), candidate ?? baseline);
        RecordBoth();
    }

    private void RecordBoth()
    {
        Record(_baseline, BaseCommit);
        Record(_candidate, CandidateCommit);
    }

    private void Record(string dir, string commit) =>
        Assert.Equal(0, Capture.Main(["manifest", "--dir", dir, "--commit", commit, "--backend", "cpu",
            "--model", _model, "--inputs", _inputs]));

    private int Compare(string file, params string[] limits) =>
        Capture.Main(["compare", "--baseline", _baseline, "--candidate", _candidate, "--require", file,
            "--baseline-commit", BaseCommit, "--candidate-commit", CandidateCommit, .. limits]);

    public void Dispose() => Directory.Delete(_root, recursive: true);
}
