using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.LLM.Ssm;
using HartsyInference.LLM.Tests.Parity;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Ssm;

/// <summary>The real SenseNova-Loop-9B GGUF (Q4_K_M or Q8_0) on the CUDA backend against the real BF16 checkpoint run layerwise under the checkpoint's own
/// <c>modeling_sensenova_loop.py</c> (<c>tools/sensenova_loop/real_checkpoint_reference.py</c>, transformers 5.18.0, torch 2.11). The dumper writes the
/// token ids of a rendered chat prompt and the final-norm hidden states and every position's logits; this test feeds the same ids through
/// <see cref="Qwen35Model"/> and compares. It is the first check of the GGUF route on the real file (value-head un-tiling, slot aliasing, the trained
/// routers, YaRN at the real dimensions), which the tiny-file tests cannot be.</summary>
/// <remarks>A quantized model differs from the BF16 reference by its own rounding, so the bounds are about the file's quantization, not about the port. They
/// are provisional, set from the one prompt measured on 2026-12-03 (RTX 3060, TF32 GEMMs, mean KL against the BF16 reference: Q4_K_M 0.057, Q8_0 1.1e-3) with
/// about 2.5x headroom, and are not a derived tolerance. Needs a free card (the Q4_K_M takes about 6 GB; the Q8_0 about 10 GB, which spills past what Windows
/// gives a process on a 12 GB card) and the host RAM for the model's tables; run it under the GPU lock. Variables: <c>SENSENOVA_LOOP_GGUF</c>,
/// <c>SENSENOVA_LOOP_REFERENCE</c> (<c>reference_bf16.safetensors</c>), optional <c>SENSENOVA_LOOP_REFERENCE_F32</c> and <c>SENSENOVA_LOOP_RESULT</c> (a JSON file
/// to write).</remarks>
public sealed unsafe class SenseNovaLoopRealCheckpointTests(ITestOutputHelper output)
{
    private const string GgufVariable = "SENSENOVA_LOOP_GGUF";
    private const string ReferenceVariable = "SENSENOVA_LOOP_REFERENCE";
    private const string ReferenceF32Variable = "SENSENOVA_LOOP_REFERENCE_F32";
    private const string ResultVariable = "SENSENOVA_LOOP_RESULT";

    private sealed record Reference(int[] Ids, float[] Hidden, float[] Logits, int Vocab, Dictionary<int, float[]> Slots);

    private static Reference ReadReference(string path)
    {
        using SafeTensorsLoader loader = new();
        loader.Load(path);
        Tensor ids = loader.GetTensor("input_ids"), hidden = loader.GetTensor("final_hidden"), logits = loader.GetTensor("logits");
        int seq = (int)ids.ElementCount;
        // hidden_NN is the state after NN slots (hidden_00 is the embedding): slot i's output is hidden_(i+1); the last slot's is the normed hidden.
        Dictionary<int, float[]> slots = [];
        for (int i = 0; loader.Descriptors.ContainsKey($"hidden_{i + 1:00}"); i++)
        {
            Tensor state = loader.GetTensor($"hidden_{i + 1:00}");
            slots[i] = new ReadOnlySpan<float>((void*)state.DataPointer, (int)state.ElementCount).ToArray();
        }
        return new Reference(
            new ReadOnlySpan<int>((void*)ids.DataPointer, seq).ToArray(),
            new ReadOnlySpan<float>((void*)hidden.DataPointer, (int)hidden.ElementCount).ToArray(),
            new ReadOnlySpan<float>((void*)logits.DataPointer, (int)logits.ElementCount).ToArray(),
            (int)(logits.ElementCount / seq), slots);
    }

    private static double RelRms(float[] want, float[] got)
    {
        double num = 0, den = 0;
        for (int i = 0; i < want.Length; i++)
        {
            double d = want[i] - (double)got[i];
            num += d * d;
            den += (double)want[i] * want[i];
        }
        return Math.Sqrt(num / den);
    }

    private static void LogSoftmax(ReadOnlySpan<float> logits, Span<double> result)
    {
        double max = double.NegativeInfinity;
        foreach (float v in logits) max = Math.Max(max, v);
        double sum = 0;
        foreach (float v in logits) sum += Math.Exp(v - max);
        double log = max + Math.Log(sum);
        for (int i = 0; i < logits.Length; i++) result[i] = logits[i] - log;
    }

    private static int Argmax(ReadOnlySpan<float> row)
    {
        int best = 0;
        for (int i = 1; i < row.Length; i++) if (row[i] > row[best]) best = i;
        return best;
    }

    private static int[] TopK(float[] values, int offset, int count, int k) =>
        Enumerable.Range(0, count).OrderByDescending(i => values[offset + i]).Take(k).ToArray();

    /// <summary>Per-position agreement of <paramref name="got"/> with <paramref name="want"/> over a prompt of <paramref name="seq"/> positions.</summary>
    private static Dictionary<string, object> Compare(string name, float[] wantHidden, float[] wantLogits, float[] gotHidden, float[] gotLogits, int seq, int vocab, ITestOutputHelper output)
    {
        int top1 = 0, topKOverlapLast;
        double klSum = 0, klWorst = 0;
        double[] lw = new double[vocab], lg = new double[vocab];
        for (int p = 0; p < seq; p++)
        {
            ReadOnlySpan<float> w = wantLogits.AsSpan(p * vocab, vocab), g = gotLogits.AsSpan(p * vocab, vocab);
            if (Argmax(w) == Argmax(g)) top1++;
            LogSoftmax(w, lw);
            LogSoftmax(g, lg);
            double kl = 0;
            for (int i = 0; i < vocab; i++) kl += Math.Exp(lw[i]) * (lw[i] - lg[i]);
            klSum += kl;
            klWorst = Math.Max(klWorst, kl);
        }
        int[] a = TopK(wantLogits, (seq - 1) * vocab, vocab, 10), b = TopK(gotLogits, (seq - 1) * vocab, vocab, 10);
        topKOverlapLast = a.Intersect(b).Count();
        Dictionary<string, object> r = new()
        {
            ["against"] = name,
            ["hiddenRelRms"] = RelRms(wantHidden, gotHidden),
            ["logitsRelRms"] = RelRms(wantLogits, gotLogits),
            ["top1AgreementPositions"] = $"{top1}/{seq}",
            ["meanKl"] = klSum / seq,
            ["worstKl"] = klWorst,
            ["lastPositionTop10Overlap"] = topKOverlapLast,
            ["lastPositionWantTop1"] = a[0],
            ["lastPositionGotTop1"] = b[0],
        };
        output.WriteLine(JsonSerializer.Serialize(r));
        return r;
    }

    /// <summary>Skipped (never passed) when a variable is unset (a file, or for the Hugging Face route a directory) or no CUDA device opens.</summary>
    private sealed class RealWeightsCudaFactAttribute : FactAttribute
    {
        public RealWeightsCudaFactAttribute(params string[] variables) : this(true, variables) { }

        public RealWeightsCudaFactAttribute(bool requireCuda, params string[] variables)
        {
            foreach (string name in variables)
            {
                string? path = Environment.GetEnvironmentVariable(name);
                if (string.IsNullOrWhiteSpace(path) || !(File.Exists(path) || Directory.Exists(path))) { Skip = $"SKIPPED: {name} is unset or does not exist; real-weight check did not run."; return; }
            }
            if (requireCuda && !DeviceProbe.CudaReady) Skip = $"SKIPPED: no usable CUDA device ({DeviceProbe.CudaFailure}); real-weight check did not run.";
        }
    }

    private static (Reference Bf16, Reference? F32) ReadReferences()
    {
        Reference bf16 = ReadReference(Environment.GetEnvironmentVariable(ReferenceVariable)!);
        string? f32Path = Environment.GetEnvironmentVariable(ReferenceF32Variable);
        Reference? f32 = !string.IsNullOrWhiteSpace(f32Path) && File.Exists(f32Path) ? ReadReference(f32Path) : null;
        if (f32 is not null) Assert.Equal(bf16.Ids, f32.Ids);
        return (bf16, f32);
    }

    [Trait("Category", "GpuIntegration")]
    [Trait("Category", "Integration")]
    [RealWeightsCudaFact(GgufVariable, ReferenceVariable)]
    public void Gguf_OnCuda_AgreesWithTheLayerwiseTorchReference()
    {
        (Reference bf16, Reference? f32) = ReadReferences();
        using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
        using Qwen35Model model = Qwen35Model.Load(Environment.GetEnvironmentVariable(GgufVariable)!, maxSequenceLength: bf16.Ids.Length + 64);
        // Provisional bounds by quantization (see the remarks): the mean KL stays near what was measured.
        string file = Path.GetFileName(Environment.GetEnvironmentVariable(GgufVariable)!);
        double bound = file.Contains("Q8_0", StringComparison.OrdinalIgnoreCase) ? 3e-3 : file.Contains("Q4_K_M", StringComparison.OrdinalIgnoreCase) ? 0.15 : 0.5;
        RunAndCompare(model, cuda, bf16, f32, bound, file, stepDecode: true);
    }

    /// <summary>Graph decode of the real GGUF against its own eager decode, teacher-forced: both prefill the first part of the reference prompt, then take the reference tokens one at a time, and the
    /// greedy token each step predicts is compared (the graph step returns an argmax, so tokens are what can be compared). Also compared with the F32 reference's argmax at those positions.
    /// The bound is provisional (the graph step reads an F16 copy of the embedding table and runs its own kernels): measured on 2026-12-03, see the PR.</summary>
    [Trait("Category", "GpuIntegration")]
    [Trait("Category", "Integration")]
    [RealWeightsCudaFact(GgufVariable, ReferenceVariable)]
    public void Gguf_OnCuda_GraphDecodeAgreesWithEagerDecode()
    {
        (Reference bf16, Reference? f32) = ReadReferences();
        int[] ids = bf16.Ids;
        int seq = ids.Length, vocab = bf16.Vocab, split = seq - 24, steps = seq - split;
        using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
        using Qwen35Model model = Qwen35Model.Load(Environment.GetEnvironmentVariable(GgufVariable)!, maxSequenceLength: seq + 64);
        cuda.PreloadWeights(model.EnumerateWeights());

        void Prefill()
        {
            model.ResetState();
            model.ReserveContext(split, 0, cuda);
            using Tensor head = new(new TensorShape(1, split, model.DModel), DType.F32);
            model.EmbedLookup(head, ids[..split]);
            using Tensor discarded = model.ForwardEmbedsHidden(cuda, head, split);
        }

        // The tables go up before any prefill, as the pipeline does: after it the pool has grown and the engine's preload guard leaves the table on the host.
        ISsmGraphDecodable g = model;
        (Tensor cos, Tensor sin, Tensor embed) = g.EnsureGraphDecodeResident(cuda, seq + 16);
        Assert.True(cuda.IsWeightResident(embed), "the graph-decode embedding table is not resident on this card");

        int[] eager = new int[steps];
        Prefill();
        for (int i = 0; i < steps; i++) eager[i] = Argmax(model.ForwardLastLogits(cuda, [ids[split + i]]));

        Prefill();
        ulong devicePos = cuda.AllocDevicePos(), token = cuda.AllocDeviceTokenId();
        int[] graphTokens = new int[steps];
        object? graph = null;
        try
        {
            int pos = g.CurrentPosition;
            cuda.WriteDeviceTokenId(token, ids[split]);
            cuda.WriteDevicePos(devicePos, pos + 1, pos);
            g.ForwardGraphDecodeStep(cuda, embed, cos, sin, devicePos, token);   // the eager warm-up step, as the pipeline does
            graphTokens[0] = cuda.ReadDeviceTokenId(token);
            pos++;
            cuda.WriteDevicePos(devicePos, pos + 1, pos);
            graph = cuda.CaptureGraph(() => g.ForwardGraphDecodeStep(cuda, embed, cos, sin, devicePos, token));
            for (int i = 1; i < steps; i++)
            {
                cuda.WriteDeviceTokenId(token, ids[split + i]);
                cuda.LaunchGraph(graph!);
                graphTokens[i] = cuda.ReadDeviceTokenId(token);
                pos++;
                cuda.WriteDevicePos(devicePos, pos + 1, pos);
            }
            g.AdvancePosition(steps);
        }
        finally
        {
            if (graph is not null) cuda.DisposeGraph(graph);
            cuda.FreeDevicePos(devicePos);
            cuda.FreeDeviceTokenId(token);
        }
        int agreeEager = 0, agreeRef = 0, eagerRef = 0;
        Reference reference = f32 ?? bf16;
        for (int i = 0; i < steps; i++)
        {
            int want = Argmax(reference.Logits.AsSpan((split + i) * vocab, vocab));
            if (graphTokens[i] == eager[i]) agreeEager++;
            if (graphTokens[i] == want) agreeRef++;
            if (eager[i] == want) eagerRef++;
        }
        output.WriteLine($"graph decode vs eager decode: {agreeEager}/{steps} tokens equal; graph vs the {(f32 is null ? "bf16" : "f32")} reference {agreeRef}/{steps}; eager vs the reference {eagerRef}/{steps}");
        Assert.True(agreeEager >= steps - 1, $"graph decode agrees with eager decode on {agreeEager} of {steps} steps");
    }

    /// <summary>The release's own BF16 shards (<c>SENSENOVA_LOOP_HF_DIR</c>, a folder holding <c>config.json</c> and the safetensors) through
    /// <see cref="Qwen35Model.FromHuggingFace"/> on the CUDA backend: the HF route on the real checkpoint, which no tiny file can stand for. The BF16 weights stay
    /// BF16 (19.3 GB), so this needs a 24 GB card. The bound is provisional: the reference's own BF16 rounding measured KL 6.0e-4 from F32, and the device's TF32
    /// GEMMs add to it.</summary>
    [Trait("Category", "GpuIntegration")]
    [Trait("Category", "Integration")]
    [RealWeightsCudaFact("SENSENOVA_LOOP_HF_DIR", ReferenceVariable)]
    public void HuggingFaceBf16_OnCuda_AgreesWithTheLayerwiseTorchReference()
    {
        using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
        CompareHuggingFace(cuda, 5e-3, "HF BF16 shards on CUDA", stepDecode: true, gateAgainstF32: false);
    }

    /// <summary>The same Hugging Face route on the CPU backend, which needs no card: the BF16 weights are memory-mapped and read through, so it needs the
    /// page cache (up to 19.3 GB) rather than a device. Slow (every weight is widened per use). Bound provisional as above, without TF32.</summary>
    [Trait("Category", "Integration")]
    [RealWeightsCudaFact(false, "SENSENOVA_LOOP_HF_DIR", ReferenceVariable)]
    public void HuggingFaceBf16_OnCpu_AgreesWithTheLayerwiseTorchReference()
    {
        using HartsyInference.Core.Backends.Cpu.CpuBackend cpu = new();
        CompareHuggingFace(cpu, 3e-3, "HF BF16 shards on CPU", stepDecode: false, gateAgainstF32: true);
    }

    private void CompareHuggingFace(IBackend backend, double meanKlBound, string label, bool stepDecode, bool gateAgainstF32)
    {
        (Reference bf16, Reference? f32) = ReadReferences();
        string dir = Environment.GetEnvironmentVariable("SENSENOVA_LOOP_HF_DIR")!;
        string json = File.ReadAllText(Path.Combine(dir, "config.json"));
        List<SafeTensorsLoader> loaders = [];
        try
        {
            Dictionary<string, Tensor> weights = new(StringComparer.Ordinal);
            foreach (string shard in Directory.EnumerateFiles(dir, "model-*.safetensors").OrderBy(f => f, StringComparer.Ordinal))
            {
                SafeTensorsLoader loader = new();
                loaders.Add(loader);
                loader.Load(shard);
                foreach (string name in loader.Descriptors.Keys.Where(n => n.StartsWith("model.language_model.", StringComparison.Ordinal) || n == "lm_head.weight"))
                    weights[name] = loader.GetTensor(name);
            }
            using Qwen35Model model = Qwen35Model.FromHuggingFace(weights, Qwen35HfConfig.FromJson(json), bf16.Ids.Length + 64, loop: SenseNovaLoopConfig.FromJson(json));
            RunAndCompare(model, backend, bf16, f32, meanKlBound, label, stepDecode, gateAgainstF32 ? 1e-4 : null);
        }
        finally
        {
            foreach (SafeTensorsLoader loader in loaders) loader.Dispose();
        }
    }

    private void RunAndCompare(Qwen35Model model, IBackend cuda, Reference bf16, Reference? f32, double meanKlBound, string label, bool stepDecode = false, double? slotBoundAgainstF32 = null)
    {
        int seq = bf16.Ids.Length, vocab = bf16.Vocab;
        Assert.NotNull(model.LoopPlan);
        Assert.Equal(vocab, model.VocabSize);
        cuda.PreloadWeights(model.EnumerateWeights());

        Dictionary<int, float[]> taps = [];
        model.SlotTap = (slot, state) => taps[slot] = state.ToArray();
        model.ResetState();
        using Tensor embeds = new(new TensorShape(1, seq, model.DModel), DType.F32);
        model.EmbedLookup(embeds, bf16.Ids);
        using Tensor hidden = model.ForwardEmbedsHidden(cuda, embeds, seq);
        using Tensor logitsTensor = model.ProjectLogits(cuda, hidden, seq);
        cuda.Sync();
        float[] gotHidden = new ReadOnlySpan<float>((void*)hidden.DataPointer, seq * model.DModel).ToArray();
        float[] gotLogits = new ReadOnlySpan<float>((void*)logitsTensor.DataPointer, seq * vocab).ToArray();
        Assert.All(gotLogits.Take(vocab * 2), v => Assert.True(float.IsFinite(v)));

        List<Dictionary<string, object>> results = [Compare($"{label} against the bf16 reference", bf16.Hidden, bf16.Logits, gotHidden, gotLogits, seq, vocab, output)];
        if (f32 is not null)
        {
            results.Add(Compare($"{label} against the f32 reference", f32.Hidden, f32.Logits, gotHidden, gotLogits, seq, vocab, output));
            // The reference's own BF16 rounding, as the floor a quantized file is read against.
            results.Add(Compare("bf16 reference vs f32 reference", f32.Hidden, f32.Logits, bf16.Hidden, bf16.Logits, seq, vocab, output));
        }
        // Per-slot error against the F32 reference (or BF16 when there is none): smooth growth is rounding, a jump at one slot is a defect.
        Reference slotRef = f32 ?? bf16;
        List<string> profile = [];
        foreach ((int slot, float[] want) in slotRef.Slots.OrderBy(kv => kv.Key))
        {
            if (!taps.TryGetValue(slot, out float[]? got) || got.Length != want.Length) continue;
            profile.Add($"{slot}:{RelRms(want, got):G3}");
        }
        output.WriteLine("per-slot relRMS (slot:value) " + string.Join(" ", profile));
        results.Add(new Dictionary<string, object> { ["against"] = "per-slot relRMS", ["slots"] = profile });
        double worstSlot = 0;
        foreach ((int slot, float[] want) in slotRef.Slots)
            if (taps.TryGetValue(slot, out float[]? got) && got.Length == want.Length) worstSlot = Math.Max(worstSlot, RelRms(want, got));
        output.WriteLine($"worst per-slot relRMS {worstSlot:G3}");
        model.SlotTap = null;
        if (stepDecode)
        {
            // The decode path on the real weights: prefill the first part of the prompt, then feed the rest one token at a time (per-slot KV and recurrent state,
            // the one-token device steps), and compare each stepped row with the reference's logits for that position and with this model's own prefill row.
            int split = Math.Max(1, seq - 24);
            model.ResetState();
            using (Tensor head = new(new TensorShape(1, split, model.DModel), DType.F32))
            {
                model.EmbedLookup(head, bf16.Ids[..split]);
                using Tensor discarded = model.ForwardEmbedsHidden(cuda, head, split);
            }
            int rows = seq - split;
            float[] stepped = new float[rows * vocab];
            for (int i = split; i < seq; i++) model.ForwardLastLogits(cuda, [bf16.Ids[i]]).CopyTo(stepped, (i - split) * vocab);
            float[] prefillRows = gotLogits.AsSpan(split * vocab, rows * vocab).ToArray();
            Reference stepRef = f32 ?? bf16;
            Dictionary<string, object> stepResult = Compare($"{label}: {rows} decode steps against the {(f32 is null ? "bf16" : "f32")} reference", stepRef.Hidden.AsSpan(split * model.DModel, rows * model.DModel).ToArray(), stepRef.Logits.AsSpan(split * vocab, rows * vocab).ToArray(),
                new float[rows * model.DModel], stepped, rows, vocab, output);
            stepResult.Remove("hiddenRelRms");   // decode steps carry no hidden-state reference
            stepResult["steppedVsOwnPrefillLogitsRelRms"] = RelRms(prefillRows, stepped);
            output.WriteLine($"stepped rows against this model's own prefill rows: logits relRMS {stepResult["steppedVsOwnPrefillLogitsRelRms"]}");
            results.Add(stepResult);
            Assert.True((double)stepResult["meanKl"] < meanKlBound, $"decode steps: mean KL {stepResult["meanKl"]}, bound {meanKlBound}");
        }
        string? result = Environment.GetEnvironmentVariable(ResultVariable);
        if (!string.IsNullOrWhiteSpace(result)) File.WriteAllText(result, JsonSerializer.Serialize(results, new JsonSerializerOptions { WriteIndented = true }));

        if (slotBoundAgainstF32 is double slotBound && f32 is not null) Assert.True(worstSlot < slotBound, $"worst per-slot relRMS against the F32 reference {worstSlot}, bound {slotBound}");
        Assert.Equal(Argmax(bf16.Logits.AsSpan((seq - 1) * vocab, vocab)), Argmax(gotLogits.AsSpan((seq - 1) * vocab, vocab)));
        Assert.True((double)results[0]["meanKl"] < meanKlBound, $"mean KL against the BF16 reference {results[0]["meanKl"]}, bound {meanKlBound} for {label}");
    }
}
