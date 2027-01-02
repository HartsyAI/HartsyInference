using System.Globalization;
using System.Text.RegularExpressions;
using Hartsy.ModelSpec;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Models;
using HartsyInference.Core.Tensors;
using HartsyInference.Core.Tensors.Quant;
using HartsyInference.ModelAssets.BlockScale;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.Metadata;
using HartsyInference.ModelAssets.Nvfp4;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.ModelAssets.Quant;

/// <summary>Which container and precision a quantization job writes.</summary>
public enum QuantizationTargetKind
{
    /// <summary>A GGUF file, per-tensor precision chosen by a <see cref="GgufQuantPolicy"/>.</summary>
    Gguf,

    /// <summary>A safetensors file in ComfyUI's <c>fp8_scaled</c> shape: each eligible weight stored as F8E4M3
    /// beside a <c>.scale_weight</c> companion holding the scalar it was divided by.</summary>
    Fp8Scaled,

    /// <summary>A safetensors file in ComfyUI's <c>int8</c> shape with the convolution rotation applied: each
    /// eligible weight stored as I8 beside a <c>[rows,1]</c> <c>.weight_scale</c> and a <c>.comfy_quant</c>
    /// descriptor naming the format, which is what a reader trusts rather than the file-level mirror.</summary>
    Int8ConvRot,

    /// <summary>A safetensors file in ComfyUI's NVFP4 shape: each eligible weight stored as packed FP4 (<c>.weight</c>)
    /// beside its E4M3 block scales (<c>.weight_scale</c>) and an F32 tensor scale (<c>.weight_scale_2</c>), with the
    /// file's <c>_quantization_metadata</c> listing those layers. Every other tensor is stored BF16.</summary>
    Nvfp4,

    /// <summary>Pixal3D or TRELLIS.2 with BF16 transformer matrices and the remaining tensors unchanged.</summary>
    FlowBf16,

    /// <summary>Pixal3D or TRELLIS.2 with scaled E4M3 transformer matrices and Comfy per-layer descriptors.</summary>
    FlowFp8,
}

/// <summary>The output format for a <see cref="QuantizationJob"/>.</summary>
/// <param name="Kind">Container to write.</param>
/// <param name="Policy">Per-tensor precision rules; required for <see cref="QuantizationTargetKind.Gguf"/>.</param>
/// <param name="Preset">The preset's name, such as <c>Q4_K_M</c>, which labels the output. A policy is a set of rules and does not
/// carry its name, so a GGUF written without one is labelled by its backbone dtype.</param>
public sealed record QuantizationTarget(QuantizationTargetKind Kind, GgufQuantPolicy? Policy = null, string? Preset = null);

/// <summary>One offline quantization request. Precision is an argument here rather than a knob on purpose: knob
/// domains are Numerics/Vram/Diagnostics/Paths, and "what precision is this file" is none of those.</summary>
public sealed record QuantizationJob
{
    /// <summary>Checkpoint to read. Any container <see cref="CheckpointSource"/> opens, including a GGUF being
    /// re-quantized to a smaller one.</summary>
    public required string SourcePath { get; init; }

    /// <summary>File to write. Refused if it already exists unless <see cref="Overwrite"/> is set.</summary>
    public required string OutputPath { get; init; }

    /// <summary>Container and precision.</summary>
    public required QuantizationTarget Target { get; init; }

    /// <summary>Value for the output's <c>general.architecture</c>, which is how a reader picks a key mapper.
    /// Defaults to the source's own when it has one.</summary>
    public string? Architecture { get; init; }

    /// <summary>Whether an existing output may be replaced.</summary>
    public bool Overwrite { get; init; }
}

/// <summary>What a finished job produced.</summary>
public sealed record QuantizationReport
{
    /// <summary>Tensors written.</summary>
    public required int TensorCount { get; init; }

    /// <summary>Tensors that were quantized, as opposed to passed through wide.</summary>
    public required int QuantizedCount { get; init; }

    /// <summary>Input file size in bytes.</summary>
    public required long SourceBytes { get; init; }

    /// <summary>Output file size in bytes.</summary>
    public required long OutputBytes { get; init; }

    /// <summary>Output size as a fraction of input.</summary>
    public double Ratio => SourceBytes > 0 ? (double)OutputBytes / SourceBytes : 0;
}

/// <summary>Writes a quantized copy of a checkpoint, offline. This is deliberately NOT a load-time path: the engine
/// never quantizes on the way in, so what a generation runs is the file on disk and nothing else.</summary>
public static class CheckpointQuantizer
{
    /// <summary>Quantizes <paramref name="job"/>'s source into its output and reports what was written.</summary>
    public static QuantizationReport Quantize(QuantizationJob job, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(job);
        if (!File.Exists(job.SourcePath))
            throw new FileNotFoundException("Checkpoint to quantize not found.", job.SourcePath);
        if (File.Exists(job.OutputPath) && !job.Overwrite)
            throw new HartsyInferenceException(
                $"'{job.OutputPath}' already exists. Pass --overwrite to replace it.");
        if (Path.GetFullPath(job.SourcePath) == Path.GetFullPath(job.OutputPath))
            throw new HartsyInferenceException("Source and output are the same file.");
        if (job.Target.Kind == QuantizationTargetKind.Gguf && job.Target.Policy is null)
            throw new HartsyInferenceException("A GGUF target needs a quantization policy.");

        // Through the container, not SafeTensorsLoader: a fp8_scaled or int8 checkpoint carries its scales in
        // companion tensors, and quantizing the raw values without folding them first produces a file that is
        // wrong by whatever those scales were. Opening this way also lets a GGUF be re-quantized.
        // Pixal3D ships derived complex phases. Preserve those bytes without decoding or folding any scales.
        using CheckpointSource source = IsFlowTarget(job.Target.Kind)
            ? CheckpointSource.OpenSafeTensors(job.SourcePath, new() { FoldQuantCompanions = false }, opaqueComplexName: "rope_phases")
            : CheckpointSource.Open(job.SourcePath);
        if (IsFlowTarget(job.Target.Kind))
        {
            if (!source.Weights.ContainsKey("blocks.0.self_attn.to_qkv.weight")
                || !source.Weights.ContainsKey("blocks.0.mlp.mlp.0.weight")
                || source.Weights.Any(pair => pair.Key.EndsWith(".weight_scale", StringComparison.Ordinal)
                    || pair.Key.EndsWith(".scale_weight", StringComparison.Ordinal)
                    || pair.Key.EndsWith(ComfyQuantDescriptor.Suffix, StringComparison.Ordinal)
                    || (pair.Value.DType != DType.F32 && pair.Value.DType != DType.BF16
                        && pair.Value.DType != DType.F16 && pair.Value.DType != DType.C64)))
                throw new HartsyInferenceException("Flow conversion requires an unquantized TRELLIS.2 or Pixal3D safetensors flow.");
        }
        string architecture = job.Architecture ?? "unknown";
        if (architecture == "dreamlite2" && job.Target.Kind == QuantizationTargetKind.Gguf
            && job.Target.Policy is { } policy && policy.BackboneDType.IsQuantized)
        {
            // Keep spatial, time and caption projections dense. Only the attention/FFN matrices use GGUF quantization.
            Func<string, Tensor, bool>? keep = policy.ShouldKeepF16;
            policy = policy with
            {
                ShouldKeepF16 = (key, tensor) => tensor.Shape.Rank != 2 || !key.EndsWith(".weight", StringComparison.Ordinal)
                    || !(key.StartsWith("transformer_blocks.", StringComparison.Ordinal)
                        || key.StartsWith("full_attention_blocks_", StringComparison.Ordinal))
                    || keep?.Invoke(key, tensor) == true,
            };
            job = job with { Target = job.Target with { Policy = policy } };
        }
        string targetLabel = job.Target.Kind == QuantizationTargetKind.Gguf
            ? $"{job.Target.Policy!.BackboneDType.Name} GGUF (architecture '{architecture}')"
            : job.Target.Kind.ToString();
        Logs.Info($"[Quantize] {Path.GetFileName(job.SourcePath)} ({source.Format}, {source.Weights.Count} tensors) "
            + $"→ {targetLabel}.");

        // Both targets stream now: each tensor is widened, quantized and its wide copy freed before the next one
        // is touched, so the peak is one tensor plus the output rather than the whole checkpoint as F32.
        RefuseIfWorkingSetWontFit(source, job);

        List<Tensor> owned = new();
        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(job.OutputPath))!);
            int written, quantized;
            if (job.Target.Kind == QuantizationTargetKind.Gguf)
            {
                (written, quantized) = WriteGguf(job, source, architecture, cancel);
            }
            else
            {
                (written, quantized) = WriteSafetensors(job, source, owned, cancel);
            }
            return new QuantizationReport
            {
                TensorCount = written,
                QuantizedCount = quantized,
                SourceBytes = new FileInfo(job.SourcePath).Length,
                OutputBytes = new FileInfo(job.OutputPath).Length,
            };
        }
        finally
        {
            foreach (Tensor t in owned) t.Dispose();
        }
    }

    /// <summary>Quantizes straight into the writer, one tensor at a time.
    /// <para>Interleaving is what makes a large source possible at all. Widening every tensor first needs the
    /// WHOLE checkpoint as F32 at once — a 13 GB Q4_K build wants about 74 GiB and the process is OOM-killed
    /// rather than slow. Materializing per tensor and freeing each wide copy the moment its quantized form exists
    /// holds one instead of all of them; what remains is the output, which the writer keeps until <c>Flush</c>
    /// by design.</para></summary>
    private static (int Written, int Quantized) WriteGguf(
        QuantizationJob job, CheckpointSource source, string architecture, CancellationToken cancel)
    {
        GgufQuantPolicy policy = job.Target.Policy!;
        using GgufWriter writer = new(job.OutputPath);
        writer.SetMetadata("general.architecture", architecture);
        writer.SetMetadata("general.name", $"{architecture} (HartsyInference quantized)");
        foreach ((string key, string value) in CarriedIdentity(source, job, QuantLabel(job.Target)))
        {
            writer.SetMetadata(key, value);
        }
        List<Tensor> pending = new();
        int written = 0, quantized = 0;
        try
        {
            foreach (KeyValuePair<string, Tensor> kv in source.Weights)
            {
                cancel.ThrowIfCancellationRequested();
                List<Tensor> scratch = new(1);
                Tensor wide = MaterializeF32(kv.Value, kv.Key, scratch);
                DType target = policy.ResolveTargetDType(kv.Key, wide);
                Tensor toWrite = target == wide.DType ? wide
                    : target.IsQuantized ? GgufQuantizer.Quantize(wide, target)
                    : wide.CastTo(target);
                if (target.IsQuantized) quantized++;
                writer.AddTensor(kv.Key, toWrite);
                // `scratch` holds only what MaterializeF32 CREATED — empty when the tensor was already F32, in
                // which case `wide` is the container's mmap view and freeing it would pull the mapping out from
                // under the writer.
                foreach (Tensor created in scratch)
                {
                    if (ReferenceEquals(created, toWrite)) pending.Add(created);
                    else created.Dispose();
                }
                if (!ReferenceEquals(toWrite, wide)) pending.Add(toWrite);
                written++;
            }
            writer.Flush();
        }
        finally
        {
            foreach (Tensor t in pending) t.Dispose();
        }
        return (written, quantized);
    }

    /// <summary>Refuses a source whose working set will not fit, by name and with the numbers.
    /// <para>Both writers stream: one tensor is widened to F32 at a time and its wide copy is freed as soon as the
    /// quantized form exists. What still has to be held whole is the OUTPUT, because a safetensors header is
    /// written up front and <c>GgufWriter</c> keeps its tensors until <c>Flush</c>. So the peak is the largest
    /// single tensor as F32 plus the finished file, not the whole checkpoint as F32 — which is what this used to
    /// be, and what made a 13 GB Q4_K source ask for ~50 GB and get OOM-killed with no message and no partial
    /// file.</para>
    /// <para>Measured from real element counts rather than the file size, because a block-quantized tensor is
    /// several times its own stored size once widened. Passing is a necessary condition, not a guarantee: another
    /// process can take the memory between this check and the allocation.</para></summary>
    private static void RefuseIfWorkingSetWontFit(CheckpointSource source, QuantizationJob job)
    {
        string sourcePath = job.SourcePath;
        long widestTensorBytes = 0;
        foreach (KeyValuePair<string, Tensor> kv in source.Weights)
        {
            long bytes = kv.Value.ElementCount * sizeof(float);
            if (bytes > widestTensorBytes)
            {
                widestTensorBytes = bytes;
            }
        }
        // The output is what the writers hold, sized from the target's storage. The source is mapped, not held, so its file
        // size is not this run's memory: a 64 GB BF16 source makes an fp8 output of about 33 GB.
        long needed = widestTensorBytes + EstimateOutputBytes(source, job.Target);
        long available = AvailableMemoryBytes();
        // Zero is a known, exhausted budget (a full cgroup) and refuses; only a negative reading would mean unknown.
        if (available < 0 || needed <= available)
        {
            return;
        }
        throw new HartsyInferenceException(
            $"Quantizing '{Path.GetFileName(sourcePath)}' needs about {needed / (1024L * 1024 * 1024)} GiB of RAM — "
            + $"the finished file plus its widest tensor as F32 ({widestTensorBytes / (1024L * 1024)} MiB) — but "
            + $"only about {available / (1024L * 1024 * 1024)} GiB is free. Close what else is running, or "
            + "quantize from a smaller source.");
    }

    /// <summary>The bytes the output occupies in memory before it is written, from each tensor's element count and the storage
    /// the target gives it, under the same eligibility rules the writers apply. An upper bound: the writers hold the whole
    /// output until <c>Save</c> or <c>Flush</c>.</summary>
    internal static long EstimateOutputBytes(CheckpointSource source, QuantizationTarget target)
    {
        double total = 0;
        foreach (KeyValuePair<string, Tensor> kv in source.Weights)
        {
            string key = kv.Key;
            Tensor tensor = kv.Value;
            long elements = tensor.ElementCount;
            bool linear = key.EndsWith(".weight", StringComparison.Ordinal) && tensor.Shape.Rank == 2 && elements >= (1L << 20);
            total += target.Kind switch
            {
                QuantizationTargetKind.FlowBf16 or QuantizationTargetKind.FlowFp8 => !IsFlowLinear(key, tensor)
                    ? Tensor.ComputeByteSize(tensor.Shape, tensor.DType)
                    : target.Kind == QuantizationTargetKind.FlowBf16 ? elements * 2.0 : elements + 4.0 + FlowDescriptor.Length,
                // fp8: one byte per weight and a scalar scale; everything else is narrowed to BF16.
                QuantizationTargetKind.Fp8Scaled => linear ? elements + 4.0 : elements * 2.0,
                // int8: one byte per weight and one scale per row; everything else is held as F32.
                QuantizationTargetKind.Int8ConvRot => IsInt8Eligible(key, tensor) ? elements + 4.0 * tensor.Shape[0] : elements * 4.0,
                // NVFP4: half a byte per weight, one E4M3 scale per 16, and an F32 tensor scale; everything else is BF16.
                QuantizationTargetKind.Nvfp4 => IsNvfp4Eligible(key, tensor) ? elements / 2.0 + elements / 16.0 + 4.0 : elements * 2.0,
                // GGUF: each tensor takes the storage the writer's own routing gives it.
                _ => GgufBytes(target.Policy!, key, tensor),
            };
        }
        return (long)total;
    }

    /// <summary>The bytes one tensor takes in a GGUF preset, from the routing the writer uses: F16 for the tensors the policy keeps,
    /// 4 bytes for F32, and a block quant's size otherwise (at most 34 bytes per 32 values, Q8_0).</summary>
    private static double GgufBytes(GgufQuantPolicy policy, string key, Tensor tensor)
    {
        DType target = policy.ResolveTargetDType(key, tensor);
        if (target.IsQuantized)
        {
            return 1.0625 * tensor.ElementCount;
        }
        return (target == DType.F32 ? 4.0 : 2.0) * tensor.ElementCount;
    }

    /// <summary>Memory this process could actually get, not what the machine has.
    /// <para><c>GC.GetGCMemoryInfo().TotalAvailableMemoryBytes</c> is the wrong number here: with no cgroup limit
    /// it reports total physical RAM, so on a box with several GB already resident it promises a fit it cannot
    /// deliver and the caller is OOM-killed anyway — the failure this check exists to replace. <see cref="HostMemoryInfo"/>
    /// gives the free figure (on Linux also capped by the cgroup); the GC's number is the fallback where it has none, which
    /// is why passing this check is a necessary condition rather than a guarantee.</para></summary>
    private static long AvailableMemoryBytes() => HostMemoryInfo.AvailableBytes() ?? GC.GetGCMemoryInfo().TotalAvailableMemoryBytes;

    private static readonly byte[] FlowDescriptor = new ComfyQuantDescriptor { Format = "float8_e4m3fn" }.Serialize();

    private static bool IsFlowTarget(QuantizationTargetKind kind) =>
        kind is QuantizationTargetKind.FlowBf16 or QuantizationTargetKind.FlowFp8;

    private static bool IsFlowLinear(string key, Tensor tensor) =>
        tensor.Shape.Rank == 2 && key.StartsWith("blocks.", StringComparison.Ordinal) && key.EndsWith(".weight", StringComparison.Ordinal)
        && (key.Contains(".self_attn.", StringComparison.Ordinal) || key.Contains(".cross_attn.", StringComparison.Ordinal)
            || key.Contains(".mlp.", StringComparison.Ordinal));

    private static void WriteFlowMatrix(string key, Tensor input, QuantizationTargetKind kind,
        Dictionary<string, Tensor> output, List<Tensor> owned)
    {
        // The shared scaler mutates its accumulator. CastTo also copies a mapped F32 source.
        using Tensor scratch = input.CastTo(DType.F32);
        foreach (float value in scratch.AsReadOnlySpan<float>())
        {
            if (!float.IsFinite(value))
                throw new HartsyInferenceException($"Non-finite value in flow matrix '{key}'.");
        }
        if (kind == QuantizationTargetKind.FlowBf16)
        {
            Tensor bf16 = scratch.CastTo(DType.BF16);
            owned.Add(bf16);
            output.Add(key, bf16);
            return;
        }

        Tensor weight = CheckpointConverters.Utils.CheckpointConvertUtils.QuantizeF32ToFp8Scaled(scratch);
        owned.Add(weight);
        if (!float.IsFinite(weight.Fp8ScaleFactor) || weight.Fp8ScaleFactor <= 0)
            throw new HartsyInferenceException($"'{key}' does not have a finite positive FP8 scale.");
        Tensor scale = new(new TensorShape(1), DType.F32);
        owned.Add(scale);
        scale.AsSpan<float>()[0] = weight.Fp8ScaleFactor;
        Tensor descriptor = new(new TensorShape(FlowDescriptor.Length), DType.U8);
        owned.Add(descriptor);
        FlowDescriptor.CopyTo(descriptor.AsSpan<byte>());
        string layer = key[..^".weight".Length];
        output.Add(key, weight);
        output.Add(layer + ".weight_scale", scale);
        output.Add(layer + ComfyQuantDescriptor.Suffix, descriptor);
    }

    /// <summary>Writes the ComfyUI safetensors formats. Each quantizes only what it can: a weight that is not
    /// an eligible rank-2 <c>.weight</c>, or is too small to be worth it, is written wide rather than forced — the
    /// same rule the GGUF policy applies, and the reason a quantized file still carries F32 norms and biases.</summary>
    /// <remarks>Streams like <see cref="WriteGguf"/>: each tensor is widened, quantized, and its wide copy freed
    /// before the next is touched. Only what the file will actually contain survives the loop, so the peak is one
    /// tensor plus the output rather than the whole checkpoint as F32.</remarks>
    private static (int Written, int Quantized) WriteSafetensors(
        QuantizationJob job, CheckpointSource source, List<Tensor> owned, CancellationToken cancel)
    {
        Dictionary<string, Tensor> output = new(source.Weights.Count, StringComparer.Ordinal);
        int quantized = 0;
        List<string> nvfp4Layers = [];
        foreach (KeyValuePair<string, Tensor> sourceEntry in source.Weights)
        {
            cancel.ThrowIfCancellationRequested();
            if (IsFlowTarget(job.Target.Kind))
            {
                // Keep the complex RoPE table, conditioning, norms and heads byte-for-byte.
                if (IsFlowLinear(sourceEntry.Key, sourceEntry.Value))
                {
                    WriteFlowMatrix(sourceEntry.Key, sourceEntry.Value, job.Target.Kind, output, owned);
                    quantized++;
                }
                else
                {
                    output.Add(sourceEntry.Key, sourceEntry.Value);
                }
                continue;
            }
            // `scratch` holds only what MaterializeF32 CREATED — empty when the tensor was already F32, in which
            // case `wide` is the container's mmap view and freeing it would pull the mapping out from under us.
            List<Tensor> scratch = new(1);
            Tensor wide = MaterializeF32(sourceEntry.Value, sourceEntry.Key, scratch);
            KeyValuePair<string, Tensor> kv = new(sourceEntry.Key, wide);
            int outputCountBefore = output.Count;
            if (job.Target.Kind == QuantizationTargetKind.Fp8Scaled)
            {
                // The helper takes BF16/F16 because that is what a published fp8_scaled build is made from; our
                // dense copy is F32, so it is narrowed first and the narrowed copy is what gets stored if the
                // weight turns out ineligible.
                Tensor half = kv.Value.DType == DType.BF16 ? kv.Value : kv.Value.CastTo(DType.BF16);
                // Claim ownership of exactly what THIS call added, by diffing against the keys already present.
                // Rescanning the whole output instead both re-registered every earlier companion on each pass and
                // missed the fp8 weight itself — it reuses the source's key, so a "not already in dense" test
                // excludes it and nothing ever frees it.
                string[] before = [.. output.Keys];
                if (CheckpointConverters.Utils.CheckpointConvertUtils.TryQuantizeWeightToFp8(output, kv.Key, half))
                {
                    HashSet<string> existing = new(before, StringComparer.Ordinal);
                    foreach (KeyValuePair<string, Tensor> produced in output)
                    {
                        if (!existing.Contains(produced.Key) && !ReferenceEquals(produced.Value, half))
                        {
                            owned.Add(produced.Value);
                        }
                    }
                    quantized++;
                    // The fp8 weight and its scale are what the file carries now; the BF16 copy is dead the moment
                    // they exist. Parking it in `owned` until the end would hold a narrowed copy of every quantized
                    // weight — half the checkpoint, which is the cost this streaming exists to avoid.
                    if (!ReferenceEquals(half, kv.Value)) half.Dispose();
                    FreeWideCopy(scratch, output, outputCountBefore, owned);
                    continue;
                }
                // Ineligible: the narrowed copy IS the stored value, so it has to outlive the loop.
                if (!ReferenceEquals(half, kv.Value)) owned.Add(half);
                output[kv.Key] = half;
                FreeWideCopy(scratch, output, outputCountBefore, owned);
                continue;
            }
            if (job.Target.Kind == QuantizationTargetKind.Nvfp4)
            {
                if (IsNvfp4Eligible(kv.Key, kv.Value))
                {
                    // The codec names the packed weight and its two scales from the key; they are the file's tensors now.
                    foreach (KeyValuePair<string, Tensor> companion in Nvfp4Codec.QuantizeToComfyCompanions(
                        kv.Key, kv.Value.AsSpan<float>(), kv.Value.Shape[0], kv.Value.Shape[1]))
                    {
                        output[companion.Key] = companion.Value;
                        owned.Add(companion.Value);
                    }
                    nvfp4Layers.Add(kv.Key[..^".weight".Length]);
                    quantized++;
                    FreeWideCopy(scratch, output, outputCountBefore, owned);
                    continue;
                }
                // Ineligible: stored BF16, as the fp8 path stores them. The narrowed copy is the stored value, so it outlives the loop.
                Tensor narrowed = kv.Value.CastTo(DType.BF16);
                owned.Add(narrowed);
                output[kv.Key] = narrowed;
                FreeWideCopy(scratch, output, outputCountBefore, owned);
                continue;
            }
            if (IsInt8Eligible(kv.Key, kv.Value))
            {
                // QuantizeFromF32 rotates in place, so it gets a copy rather than the container's mapped tensor.
                Tensor rotable = kv.Value.CastTo(DType.F32);
                (Tensor weight, Tensor rowScale) = Core.Tensors.Int8ConvRotCodec.QuantizeFromF32(rotable, ConvRotGroup);
                rotable.Dispose();
                owned.Add(weight);
                owned.Add(rowScale);
                // [rows,1] rather than the codec's flat [rows]: that is the shape published ComfyUI int8 repacks
                // carry, and interoperating with those is the whole reason to write this format. Our own reader
                // goes by element count either way.
                Tensor shapedScale = rowScale.Reshape(new TensorShape(rowScale.ElementCount, 1));
                owned.Add(shapedScale);
                output[kv.Key] = weight;
                output[kv.Key[..^".weight".Length] + ".weight_scale"] = shapedScale;
                byte[] blob = new ComfyQuantDescriptor
                {
                    Format = "int8_tensorwise",
                    ConvRotGroupSize = ConvRotGroup,
                }.Serialize();
                Tensor descriptor = new Tensor(new TensorShape(blob.Length), DType.U8);
                blob.CopyTo(descriptor.AsSpan<byte>());
                owned.Add(descriptor);
                output[kv.Key[..^".weight".Length] + ComfyQuantDescriptor.Suffix] = descriptor;
                quantized++;
                FreeWideCopy(scratch, output, outputCountBefore, owned);
                continue;
            }
            output[kv.Key] = kv.Value;
            FreeWideCopy(scratch, output, outputCountBefore, owned);
        }
        Dictionary<string, string> metadata = CarriedIdentity(source, job, QuantLabel(job.Target));
        if (metadata.Count > 0)
        {
            // The digest describes the payload being written, not the source's, so it is recomputed over the same tensors.
            metadata[ArtifactMetadata.HashKey] = "0x" + SafeTensorsWriter.ComputeTensorDataSha256(output);
        }
        if (IsFlowTarget(job.Target.Kind))
        {
            if (quantized == 0)
                throw new HartsyInferenceException("The checkpoint has no eligible flow matrices.");
            metadata.Remove("hartsy.flow_linear_dtype");
            if (job.Target.Kind == QuantizationTargetKind.FlowBf16)
                metadata["hartsy.flow_linear_dtype"] = "BF16";
        }
        if (nvfp4Layers.Count > 0)
        {
            metadata["_quantization_metadata"] = Nvfp4Codec.QuantizationMetadata(nvfp4Layers);
        }
        SafeTensorsWriter.Save(job.OutputPath, output, metadata.Count > 0 ? metadata : null);
        return (output.Count, quantized);
    }

    /// <summary>Frees this tensor's wide copy unless the output kept it. Anything the iteration added to
    /// <paramref name="output"/> has to survive until <c>Save</c>; everything else was scratch and is dead the
    /// moment the quantized form exists — which is the whole point of streaming rather than widening up front.</summary>
    /// <param name="outputCountBefore">Output size before this tensor was handled, so the values it added can be
    /// identified without rescanning the whole dictionary each pass.</param>
    private static void FreeWideCopy(List<Tensor> scratch, Dictionary<string, Tensor> output,
        int outputCountBefore, List<Tensor> owned)
    {
        if (scratch.Count == 0)
        {
            return;
        }
        // Reference identity, not keys: an ineligible weight is stored AS its wide copy, and a copy that is also
        // in the output must not be freed underneath the writer.
        HashSet<Tensor> kept = [];
        if (output.Count != outputCountBefore)
        {
            foreach (Tensor value in output.Values)
            {
                kept.Add(value);
            }
        }
        foreach (Tensor created in scratch)
        {
            if (kept.Contains(created))
            {
                owned.Add(created);
            }
            else
            {
                created.Dispose();
            }
        }
    }

    /// <summary>ConvRot's group size. 256 is what the published ComfyUI int8 repacks use, and a reader takes it
    /// from the descriptor rather than assuming, so this only has to be self-consistent with what we write.</summary>
    private const int ConvRotGroup = 256;

    /// <summary>Whether a tensor is worth storing as int8: a rank-2 <c>.weight</c> whose row length divides the
    /// rotation group, since a partial group cannot be rotated.</summary>
    private static bool IsInt8Eligible(string key, Tensor tensor) =>
        key.EndsWith(".weight", StringComparison.Ordinal)
        && tensor.Shape.Rank == 2
        && tensor.ElementCount >= (1L << 20)
        && tensor.Shape[1] % ConvRotGroup == 0;

    /// <summary>Whether a tensor is stored as NVFP4: the fp8 gate (a rank-2 <c>.weight</c> with at least 2^20 elements)
    /// plus a row length the 16-element block scales divide.</summary>
    private static bool IsNvfp4Eligible(string key, Tensor tensor) =>
        key.EndsWith(".weight", StringComparison.Ordinal)
        && tensor.Shape.Rank == 2
        && tensor.ElementCount >= (1L << 20)
        && tensor.Shape[1] % Nvfp4Codec.GroupSize == 0;

    /// <summary>What a quantized copy is labelled as in its metadata: the GGUF preset, or the format name.</summary>
    private static string QuantLabel(QuantizationTarget target) => target.Kind switch
    {
        QuantizationTargetKind.Gguf => target.Preset ?? target.Policy!.BackboneDType.Name,
        QuantizationTargetKind.Fp8Scaled => "fp8-scaled",
        QuantizationTargetKind.Int8ConvRot => "int8-convrot",
        QuantizationTargetKind.FlowBf16 => "flow-bf16",
        QuantizationTargetKind.FlowFp8 => "flow-fp8",
        _ => "nvfp4",
    };

    /// <summary>A title without its trailing <c>(precision)</c> qualifier. Only a label the merge or a quantize writes is stripped,
    /// so a name that carries its own parenthetical, such as <c>Lance (Image)</c>, keeps it.</summary>
    private static string WithoutPrecision(string title)
    {
        int open = title.LastIndexOf(" (", StringComparison.Ordinal);
        if (open <= 0 || !title.EndsWith(')'))
        {
            return title;
        }
        return IsPrecisionLabel(title[(open + 2)..^1]) ? title[..open] : title;
    }

    private static readonly Regex GgufPresetLabel = new(@"^Q\d_(0|K)(_[MS])?$", RegexOptions.CultureInvariant);

    /// <summary>Whether a parenthetical in a title is a precision or quant label rather than part of the name.</summary>
    private static bool IsPrecisionLabel(string label) =>
        label is "bf16" or "fp16" or "fp32" or "mixed" or "fp8-scaled" or "int8-convrot" or "nvfp4" or "flow-bf16" or "flow-fp8" || GgufPresetLabel.IsMatch(label);

    /// <summary>The source's identity for a quantized copy, so SwarmUI still classifies it under the same class and keeps
    /// its license flag. Only a safetensors source carries one: a GGUF's own keys describe its container. The payload
    /// digest and any layout marker describe the source's bytes, so they are left out for the caller to set.</summary>
    private static Dictionary<string, string> CarriedIdentity(CheckpointSource source, QuantizationJob job, string label)
    {
        Dictionary<string, string> metadata = new(StringComparer.Ordinal);
        if (source.Format != ModelFormat.SafeTensors)
        {
            return metadata;
        }
        foreach ((string key, string value) in source.Header.Metadata)
        {
            if (key is "_quantization_metadata" or ArtifactMetadata.HashKey)
            {
                continue;
            }
            metadata[key] = value;
        }
        if (metadata.Count > 0)
        {
            if (metadata.TryGetValue(MetadataKeys.Title, out string? title))
            {
                metadata[MetadataKeys.Title] = $"{WithoutPrecision(title)} ({label})";
            }
            // The copy's own provenance: its label, the writer, the date, and the input it was made from. What the input
            // recorded about its own source moves to hartsy.parent_*, so the chain back to the checkpoint survives.
            foreach (string inherited in new[] { "hartsy.source_file", "hartsy.source_sha256" })
            {
                if (metadata.Remove(inherited, out string? inheritedValue))
                {
                    metadata[inherited.Replace("hartsy.source_", "hartsy.parent_source_", StringComparison.Ordinal)] = inheritedValue;
                }
            }
            metadata["hartsy.source_file"] = Path.GetFileName(job.SourcePath);
            metadata["hartsy.converter"] = "HartsyInference.CheckpointQuantizer";
            metadata["hartsy.precision"] = label;
            metadata["hartsy.quant"] = label;
            metadata[MetadataKeys.Date] = DateTime.UtcNow.ToString("yyyy-MM-dd", CultureInfo.InvariantCulture);
        }
        return metadata;
    }

    /// <summary>Gets a tensor to plain F32 whatever form it arrived in, so the quantizer only ever sees real values.
    /// <para>The three forms need three different routes and picking the wrong one is silent: <c>CastTo</c> folds an
    /// <see cref="Tensor.Fp8ScaleFactor"/> into the values, but REFUSES a block-quantized source by design, because
    /// decoding a block layout is the dequantizer's job rather than a dtype conversion's.</para></summary>
    private static Tensor MaterializeF32(Tensor weight, string key, List<Tensor> owned)
    {
        if (weight.DType == DType.F32 && weight.Fp8ScaleFactor == 1.0f && weight.QuantInfo is null)
        {
            return weight;
        }
        if (weight.QuantInfo?.Recipe is not null)
        {
            // Block-scaled (MXFP4 / FP8 block / NVFP4 recipe) weights decode through their recipe. Widening the stored
            // bytes as their raw dtype, or refusing them as int8, would be silently wrong or a false refusal.
            QuantRecipe recipe = weight.QuantInfo.Recipe;
            Tensor blockF32 = new(new TensorShape(recipe.LogicalRows, recipe.LogicalCols), DType.F32);
            owned.Add(blockF32);
            WeightDequantizer.ToF32(weight, weight.QuantInfo).AsSpan().CopyTo(blockF32.AsSpan<float>());
            return blockF32;
        }
        if (weight.QuantInfo is { RowScale: not null } info)
        {
            using Tensor bf16 = Core.Tensors.Int8ConvRotCodec.DequantToBf16(weight, info.RowScale!, info.ConvRotGroupSize);
            Tensor f32 = bf16.CastTo(DType.F32);
            owned.Add(f32);
            return f32;
        }
        if (weight.DType.IsQuantized)
        {
            Tensor f32 = GgufDequantizer.Dequantize(weight, DType.F32);
            owned.Add(f32);
            return f32;
        }
        if (weight.DType == DType.I8)
        {
            throw new HartsyInferenceException(
                $"'{key}' is int8 with no quantization descriptor, so its dequant scale is unknowable. "
                + "Quantize from a BF16/fp8_scaled build instead.");
        }
        Tensor cast = weight.CastTo(DType.F32);
        owned.Add(cast);
        return cast;
    }
}
