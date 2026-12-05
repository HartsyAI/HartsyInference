using System.ComponentModel;
using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Tests.Parity;
using HartsyInference.ModelAssets.Gguf;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>Opt-in real-weight probe of the 35B-A3B qwen4exp GGUF on CUDA. It loads the checkpoint through
/// <see cref="Qwen4GgufWeights"/> and <see cref="Qwen4GgufConfig"/>, runs greedy decoding over raw token ids, recomputes the full
/// logits at every step, and records timings, sampled VRAM, the top-5 ids and logits at each step, and the decoded ids.
/// Every step's logits must be finite.</summary>
/// <remarks>Environment (nothing is read from the repository, so no paths are committed):
/// <list type="bullet">
/// <item><c>QWEN4_GGUF_PATH</c>: shard 1 of the split GGUF (<c>*-00001-of-00003.gguf</c>); the other shards are found beside it. Unset or missing skips the test.</item>
/// <item><c>QWEN4_IDS</c> or <c>QWEN4_IDS_FILE</c>: the prompt as raw token ids, comma or space separated (the file holds the same text). One is required on a run.</item>
/// <item><c>QWEN4_TOKENS</c>: tokens to generate, default 32.</item>
/// <item><c>QWEN4_PROBE_OUT</c>: file the JSON record is written to. Optional; without it the record is not written.</item>
/// <item><c>QWEN4_NVSMI_INDEX</c>: the <c>nvidia-smi</c> index sampled for VRAM, default 0 (the 3060 on the one-GPU PC).</item>
/// </list>
/// No CUDA device or block-op PTX skips the test with the reason, as <see cref="CudaFactAttribute"/> does.</remarks>
[Trait("Category", "GpuIntegration")]
public sealed class Qwen4GgufCudaProbeTests
{
    private const string GgufVariable = "QWEN4_GGUF_PATH";
    private const string IdsVariable = "QWEN4_IDS";
    private const string IdsFileVariable = "QWEN4_IDS_FILE";
    private const string TokensVariable = "QWEN4_TOKENS";
    private const string OutVariable = "QWEN4_PROBE_OUT";
    private const string NvsmiVariable = "QWEN4_NVSMI_INDEX";
    private const int DefaultTokens = 32;
    private const int TopK = 5;
    private const int SampleIntervalMs = 250;

    /// <summary>Runs the probe only when <c>QWEN4_GGUF_PATH</c> names an existing file and a CUDA device opens. Otherwise it is reported
    /// as skipped with the reason, never passed. (<see cref="RealWeightsFactAttribute"/> is sealed and checks only the file, so it is not reused.)</summary>
    private sealed class Qwen4GgufCudaFactAttribute : FactAttribute
    {
        public Qwen4GgufCudaFactAttribute()
        {
            string? path = Environment.GetEnvironmentVariable(GgufVariable);
            if (string.IsNullOrWhiteSpace(path) || !File.Exists(path))
                Skip = $"SKIPPED: {GgufVariable} is unset or not an existing file; real-weight check did not run.";
            else if (!DeviceProbe.CudaReady)
                Skip = $"SKIPPED: no usable CUDA device or block-op PTX ({DeviceProbe.CudaFailure}); Qwen4 probe did not run.";
        }
    }

    [Qwen4GgufCudaFact]
    public void GreedyDecode_RealWeights_TopFiveAndTimings_AreFinite()
    {
        string ggufPath = Environment.GetEnvironmentVariable(GgufVariable)!;
        if (!Path.GetFileName(ggufPath).Contains("-00001-of-", StringComparison.Ordinal))
            throw new InvalidOperationException($"{GgufVariable} must name shard 1 (*-00001-of-NNNNN.gguf); the other shards are found beside it.");
        int[] prompt = ReadPromptIds();
        int newTokens = ReadTokenCount();
        int nvsmiIndex = ReadNvsmiIndex();

        VramSampler sampler = new(nvsmiIndex);
        Qwen4ProbeRecord record;
        try
        {
            using IBackend backend = new CudaBackend(0, CudaPtxDirectory.Resolve());

            Stopwatch load = Stopwatch.StartNew();
            Qwen4Config cfg = ReadConfig(ggufPath);
            Qwen4Weights weights = Qwen4GgufWeights.Load(ggufPath, cfg);
            using Qwen4Model model = Qwen4Model.FromWeights(backend, weights);
            double loadMs = load.Elapsed.TotalMilliseconds;

            List<Qwen4ProbeStep> steps = new(newTokens);
            List<int> sequence = [.. prompt];
            for (int step = 0; step < newTokens; step++)
            {
                if (sequence.Any(id => id < 0 || id >= cfg.VocabSize))
                    throw new InvalidOperationException($"A token id is outside the vocabulary (0..{cfg.VocabSize - 1}).");

                long started = Stopwatch.GetTimestamp();
                float[] logits = model.Logits([.. sequence]);
                double ms = Stopwatch.GetElapsedTime(started).TotalMilliseconds;

                // The full [seq, vocab] logits are recomputed each step; the next token is read from the last row.
                float[] last = new float[cfg.VocabSize];
                Array.Copy(logits, (sequence.Count - 1) * cfg.VocabSize, last, 0, cfg.VocabSize);
                for (int i = 0; i < last.Length; i++)
                {
                    if (!float.IsFinite(last[i]))
                        throw new InvalidOperationException($"Step {step}: logit {i} is {last[i]}; every logit must be finite.");
                }

                (int[] topIds, float[] topLogits) = TopKOf(last, TopK);
                int next = topIds[0];
                steps.Add(new Qwen4ProbeStep(step, sequence.Count, ms, next, topIds, topLogits));
                sequence.Add(next);
            }

            double prefillMs = steps[0].Ms;
            // Each step recomputes the whole sequence, so the per-token cost is the mean over the steps after the prefill.
            double msPerToken = steps.Count > 1 ? steps.Skip(1).Average(s => s.Ms) : prefillMs;
            record = new Qwen4ProbeRecord(
                Checkpoint: Path.GetFileName(ggufPath),
                Architecture: "qwen4exp",
                Backend: $"cuda:0 (nvidia-smi index {nvsmiIndex})",
                PromptTokens: prompt.Length,
                NewTokens: newTokens,
                LoadMs: loadMs,
                PrefillMs: prefillMs,
                MsPerToken: msPerToken,
                TokensPerSecond: 1000.0 / msPerToken,
                PromptIds: prompt,
                DecodedIds: steps.Select(s => s.Token).ToArray(),
                Steps: steps,
                Vram: default,
                TimestampUtc: DateTimeOffset.UtcNow.ToString("O", CultureInfo.InvariantCulture));
        }
        finally
        {
            sampler.Stop();
        }

        record = record with { Vram = sampler.Report() };
        string outPath = Environment.GetEnvironmentVariable(OutVariable) ?? "";
        if (outPath.Length > 0)
        {
            JsonSerializerOptions options = new() { WriteIndented = true, PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower };
            File.WriteAllText(outPath, JsonSerializer.Serialize(record, options));
        }
    }

    /// <summary>Reads the checkpoint's config from its metadata. The vocabulary size is the token-embedding dimension that is not the hidden size.</summary>
    private static Qwen4Config ReadConfig(string ggufPath)
    {
        using GgufModelLoader.LoadedGgufModel handle = GgufModelLoader.Load(ggufPath);
        int hidden = handle.Metadata.GetInteger("qwen4exp.embedding_length");
        Tensor embed = handle.Weights["token_embd.weight"];
        long vocab = embed.Shape[0] == hidden ? embed.Shape[1] : embed.Shape[0];
        if (embed.Shape[0] != hidden && embed.Shape[1] != hidden)
            throw new InvalidDataException("token_embd.weight has neither dimension equal to the hidden size.");
        return Qwen4GgufConfig.Read(handle.Metadata, checked((int)vocab));
    }

    private static int[] ReadPromptIds()
    {
        string? inline = Environment.GetEnvironmentVariable(IdsVariable);
        string? file = Environment.GetEnvironmentVariable(IdsFileVariable);
        string? raw = !string.IsNullOrWhiteSpace(inline)
            ? inline
            : !string.IsNullOrWhiteSpace(file) ? File.ReadAllText(file) : null;
        if (raw is null)
            throw new InvalidOperationException($"Set {IdsVariable} (token ids, comma or space separated) or {IdsFileVariable} (a file of them).");
        int[] ids = raw
            .Split([',', ' ', '\t', '\r', '\n', '[', ']'], StringSplitOptions.RemoveEmptyEntries)
            .Select(s => int.Parse(s, NumberStyles.Integer, CultureInfo.InvariantCulture))
            .ToArray();
        if (ids.Length == 0) throw new InvalidOperationException("The prompt holds no token ids.");
        return ids;
    }

    private static int ReadTokenCount()
    {
        string? raw = Environment.GetEnvironmentVariable(TokensVariable);
        if (string.IsNullOrWhiteSpace(raw)) return DefaultTokens;
        if (!int.TryParse(raw, NumberStyles.Integer, CultureInfo.InvariantCulture, out int n) || n < 1)
            throw new InvalidOperationException($"{TokensVariable} must be a positive integer, got '{raw}'.");
        return n;
    }

    private static int ReadNvsmiIndex()
    {
        string? raw = Environment.GetEnvironmentVariable(NvsmiVariable);
        if (string.IsNullOrWhiteSpace(raw)) return 0;
        if (!int.TryParse(raw, NumberStyles.Integer, CultureInfo.InvariantCulture, out int n) || n < 0)
            throw new InvalidOperationException($"{NvsmiVariable} must be a non-negative integer, got '{raw}'.");
        return n;
    }

    /// <summary>The <paramref name="k"/> largest values with their indices, largest first; a tie keeps the lower index.</summary>
    private static (int[] Ids, float[] Values) TopKOf(ReadOnlySpan<float> row, int k)
    {
        int[] ids = new int[k];
        float[] values = new float[k];
        int n = 0;
        for (int i = 0; i < row.Length; i++)
        {
            float v = row[i];
            if (n == k && v <= values[k - 1]) continue;
            int pos = n < k ? n++ : k - 1;
            while (pos > 0 && values[pos - 1] < v)
            {
                values[pos] = values[pos - 1];
                ids[pos] = ids[pos - 1];
                pos--;
            }
            values[pos] = v;
            ids[pos] = i;
        }
        return (ids, values);
    }

    /// <summary>Samples the device's used memory on a background thread, one <c>nvidia-smi</c> query per interval.</summary>
    private sealed class VramSampler
    {
        private readonly int _index;
        private readonly object _gate = new();
        private readonly Thread _thread;
        private volatile bool _stop;
        private int? _baseline;
        private int? _peak;
        private int _samples;

        internal VramSampler(int index)
        {
            _index = index;
            _thread = new Thread(Run) { IsBackground = true };
            _thread.Start();
        }

        internal void Stop()
        {
            _stop = true;
            _thread.Join();
        }

        internal VramReport Report()
        {
            lock (_gate)
                return new VramReport(_index, _baseline, _peak, _samples, SampleIntervalMs);
        }

        private void Run()
        {
            while (!_stop)
            {
                int? used = QueryUsedMiB(_index);
                if (used is int mib)
                {
                    lock (_gate)
                    {
                        _baseline ??= mib;
                        _peak = Math.Max(_peak ?? mib, mib);
                        _samples++;
                    }
                }
                Thread.Sleep(SampleIntervalMs);
            }
        }

        private static int? QueryUsedMiB(int index)
        {
            try
            {
                ProcessStartInfo info = new("nvidia-smi")
                {
                    RedirectStandardOutput = true,
                    UseShellExecute = false,
                    CreateNoWindow = true,
                };
                info.ArgumentList.Add("--query-gpu=memory.used");
                info.ArgumentList.Add("--format=csv,noheader,nounits");
                info.ArgumentList.Add("-i");
                info.ArgumentList.Add(index.ToString(CultureInfo.InvariantCulture));
                using Process? process = Process.Start(info);
                if (process is null) return null;
                string output = process.StandardOutput.ReadToEnd();
                process.WaitForExit(5000);
                return int.TryParse(output.Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out int mib) ? mib : null;
            }
            catch (Win32Exception)
            {
                return null;
            }
        }
    }
}

/// <summary>One greedy step: the sequence length it recomputed, its time, the token it chose, and the top-5 ids and logits.</summary>
internal sealed record Qwen4ProbeStep(int Step, int SeqLen, double Ms, int Token, int[] Top5Ids, float[] Top5Logits);

/// <summary>Sampled device memory in MiB. <c>BaselineMiB</c> is the first sample, taken before the model loads; <c>PeakMiB</c> the highest sample.
/// Null when <c>nvidia-smi</c> could not be run.</summary>
internal sealed record VramReport(int GpuIndex, int? BaselineMiB, int? PeakMiB, int Samples, int IntervalMs);

/// <summary>The JSON record of one probe run. Nothing in it is an absolute path: the checkpoint is named by its file name.</summary>
internal sealed record Qwen4ProbeRecord(
    string Checkpoint,
    string Architecture,
    string Backend,
    int PromptTokens,
    int NewTokens,
    double LoadMs,
    double PrefillMs,
    double MsPerToken,
    double TokensPerSecond,
    int[] PromptIds,
    int[] DecodedIds,
    IReadOnlyList<Qwen4ProbeStep> Steps,
    VramReport? Vram,
    string TimestampUtc);
