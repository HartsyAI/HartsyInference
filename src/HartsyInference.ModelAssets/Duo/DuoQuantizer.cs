using System.Globalization;
using System.Runtime.CompilerServices;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Quant;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.ModelAssets.Duo;

/// <summary>Quantizes a <c>DuoRepack merge --drop-adaln</c> output (the LoRA already merged into BF16, as upstream merges it) to the engine's
/// <c>int8_tensorwise</c> ConvRot form, the layout of the published MiniMax-H3 image int8 build: each of the four linears of the 50 blocks becomes an I8
/// <c>.weight</c> of ConvRot-rotated rows with a per-row F32 <c>.weight_scale</c> <c>[rows, 1]</c> and a <c>.comfy_quant</c> descriptor. Every other
/// tensor (norms, patch projections, <c>condition_proj</c>, the time embedder, the token refiner, the final layer) is copied as stored. Shards
/// keep their names, one tensor is held at a time, and a fresh index is written.</summary>
public static class DuoQuantizer
{
    /// <summary>The weight format the descriptors name.</summary>
    public const string QuantFormat = "int8_tensorwise";

    /// <summary>The block linears that are quantized, by their name under <c>blocks.N.</c>.</summary>
    public static readonly IReadOnlyList<string> BlockLinears = ["attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"];

    private const string ScaleSuffix = ".weight_scale";

    /// <summary>True for <c>blocks.N.{attn.qkv_proj, attn.out_proj, mlp.fc1, mlp.fc2}.weight</c>; <paramref name="layer"/> is the part after
    /// <c>blocks.N.</c> without <c>.weight</c>. The token refiner's blocks (<c>token_refiner.blocks.N</c>) are not matched.</summary>
    public static bool IsQuantizedLinear(string key, out string layer)
    {
        ArgumentNullException.ThrowIfNull(key);
        layer = "";
        if (!key.StartsWith("blocks.", StringComparison.Ordinal) || !key.EndsWith(".weight", StringComparison.Ordinal))
        {
            return false;
        }
        int dot = key.IndexOf('.', "blocks.".Length);
        if (dot < 0 || !int.TryParse(key.AsSpan("blocks.".Length, dot - "blocks.".Length), NumberStyles.None, CultureInfo.InvariantCulture, out _))
        {
            return false;
        }
        string name = key[(dot + 1)..^".weight".Length];
        if (!BlockLinears.Contains(name, StringComparer.Ordinal))
        {
            return false;
        }
        layer = name;
        return true;
    }

    /// <summary>Writes the quantized form of the merge in <paramref name="mergedDir"/> to <paramref name="outputDir"/> and returns the written file
    /// names relative to it. The merge must be a <c>--drop-adaln</c> <c>DuoRepack merge</c> whose files match its manifest; every check runs on the
    /// headers before a byte is written. The caller writes the manifest (<see cref="DuoRepackManifest.WriteQuantized"/>).</summary>
    /// <exception cref="InvalidDataException">The folder is not such a merge, or a quantized weight is not a BF16 or F32 matrix whose input width
    /// the group divides.</exception>
    /// <exception cref="ArgumentException">The output is the merge folder or holds files, or the options are invalid.</exception>
    public static IReadOnlyList<string> QuantizeMerged(string mergedDir, string outputDir, DuoQuantizeOptions options, Action<string>? log = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(mergedDir);
        ArgumentException.ThrowIfNullOrEmpty(outputDir);
        ArgumentNullException.ThrowIfNull(options);
        if (!Int8ConvRotCodec.IsValidGroupSize(options.GroupSize))
        {
            throw new ArgumentException($"The ConvRot group must be a power of four, at least 4; got {options.GroupSize}.", nameof(options));
        }
        string? unknown = options.FullPrecision.FirstOrDefault(l => !BlockLinears.Contains(l, StringComparer.Ordinal));
        if (unknown is not null)
        {
            throw new ArgumentException($"'{unknown}' is not a block linear; name any of {string.Join(", ", BlockLinears)}.", nameof(options));
        }
        string mergedFull = Path.GetFullPath(mergedDir).TrimEnd('\\', '/'), outputFull = Path.GetFullPath(outputDir).TrimEnd('\\', '/');
        if (string.Equals(mergedFull, outputFull, StringComparison.OrdinalIgnoreCase)
            || outputFull.StartsWith(mergedFull + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase)
            || outputFull.StartsWith(mergedFull + Path.AltDirectorySeparatorChar, StringComparison.OrdinalIgnoreCase))
        {
            throw new ArgumentException("The output folder must be outside the merge folder; sources are never overwritten.", nameof(outputDir));
        }
        if (Directory.Exists(outputDir) && Directory.EnumerateFileSystemEntries(outputDir).Any())
        {
            throw new ArgumentException(
                $"'{outputDir}' is not empty; write the quantized repack to a new folder (after a crash, delete the partial output first).", nameof(outputDir));
        }

        string[] shards = MergeShards(mergedDir);
        Dictionary<string, (string Shard, SafeTensorDescriptor Descriptor)> tensors = new(StringComparer.Ordinal);
        foreach (string shard in shards)
        {
            foreach ((string key, SafeTensorDescriptor descriptor) in SafeTensorHeaderReader.Read(shard).Tensors)
            {
                if (!tensors.TryAdd(key, (shard, descriptor)))
                {
                    throw new InvalidDataException($"Tensor '{key}' is in more than one shard of '{mergedDir}'. Nothing was written.");
                }
            }
        }
        CheckSources(mergedDir, tensors, options);

        Directory.CreateDirectory(outputDir);
        Dictionary<string, string> weightMap = new(StringComparer.Ordinal);
        List<string> written = [];
        long totalBytes = 0;
        int quantized = 0;
        foreach (string shard in shards)
        {
            using SafeTensorsLoader loader = new();
            loader.Load(shard);
            List<SafeTensorsStreamWriter.Entry> entries = [];
            List<StrongBox<Tensor?>> pending = [];
            foreach ((string name, SafeTensorDescriptor descriptor) in loader.Descriptors)
            {
                string file = Path.GetFileName(shard);
                if (!IsQuantizedLinear(name, out string layer))
                {
                    entries.Add(new SafeTensorsStreamWriter.Entry(name, descriptor.DType, descriptor.Shape, () => (loader.GetTensor(name), false)));
                    weightMap[name] = file;
                    totalBytes += descriptor.DType.ComputeByteCount(descriptor.Shape.ElementCount);
                    continue;
                }
                string baseKey = name[..^".weight".Length];
                long rows = descriptor.Shape[0];
                int group = GroupOf(layer, options);
                byte[] blob = new ComfyQuantDescriptor
                {
                    Format = QuantFormat, ConvRotGroupSize = group, FullPrecisionMatMul = group == 0,
                }.Serialize();
                // The weight's factory makes the scale too; the writer materializes entries in order, so the scale entry right after hands it on.
                StrongBox<Tensor?> pendingScale = new();
                pending.Add(pendingScale);
                entries.Add(new SafeTensorsStreamWriter.Entry(name, DType.I8, descriptor.Shape, () =>
                {
                    (Tensor weight, Tensor scale) = Quantize(loader.GetTensor(name), group);
                    pendingScale.Value = scale;
                    return (weight, true);
                }));
                entries.Add(new SafeTensorsStreamWriter.Entry(baseKey + ScaleSuffix, DType.F32, new TensorShape(rows, 1), () =>
                {
                    Tensor scale = pendingScale.Value ?? throw new InvalidOperationException($"The scale of '{name}' was asked for before its weight.");
                    pendingScale.Value = null;
                    return (scale, true);
                }));
                entries.Add(new SafeTensorsStreamWriter.Entry(baseKey + ComfyQuantDescriptor.Suffix, DType.U8, new TensorShape(blob.Length), () =>
                {
                    Tensor tensor = new(new TensorShape(blob.Length), DType.U8);
                    blob.CopyTo(tensor.AsSpan<byte>());
                    return (tensor, true);
                }));
                foreach (string key in new[] { name, baseKey + ScaleSuffix, baseKey + ComfyQuantDescriptor.Suffix })
                {
                    weightMap[key] = file;
                }
                totalBytes += descriptor.Shape.ElementCount + (4 * rows) + blob.Length;
                quantized++;
            }
            log?.Invoke($"quantizing {Path.GetFileName(shard)} ({entries.Count} tensors)");
            try
            {
                SafeTensorsStreamWriter.Write(Path.Combine(outputDir, Path.GetFileName(shard)), entries,
                    new Dictionary<string, string> { ["format"] = "pt" });
            }
            finally
            {
                // A write that failed between a weight and its scale leaves that scale with no owner.
                foreach (StrongBox<Tensor?> box in pending)
                {
                    box.Value?.Dispose();
                    box.Value = null;
                }
            }
            written.Add(Path.GetFileName(shard));
        }
        DuoRepacker.WriteIndex(Path.Combine(outputDir, DuoRepacker.IndexFileName), weightMap, totalBytes);
        written.Add(DuoRepacker.IndexFileName);
        log?.Invoke(string.Create(CultureInfo.InvariantCulture,
            $"quantized {quantized} block linears to {QuantFormat} (ConvRot group {options.GroupSize}, full precision unrotated: "
            + $"{(options.FullPrecision.Count == 0 ? "none" : string.Join(',', options.FullPrecision))}); {totalBytes / 1e9:F2} GB of tensors"));
        return written;
    }

    /// <summary>The ConvRot group a block linear is stored with: <see cref="DuoQuantizeOptions.GroupSize"/>, or 0 (unrotated) for a full-precision
    /// layer, since the device unpack that serves a full-precision int8 layer takes unrotated rows only.</summary>
    public static int GroupOf(string layer, DuoQuantizeOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        return options.FullPrecision.Contains(layer, StringComparer.Ordinal) ? 0 : options.GroupSize;
    }

    /// <summary>Row-quantizes <paramref name="source"/> (BF16 or F32 <c>[out, in]</c>, borrowed), with the ConvRot rotation of
    /// <paramref name="groupSize"/> or none for 0: the I8 weight and its F32 scale as <c>[out, 1]</c>, both the caller's.</summary>
    public static (Tensor Weight, Tensor Scale) Quantize(Tensor source, int groupSize)
    {
        using Tensor wide = source.CastTo(DType.F32);
        (Tensor weight, Tensor rowScale) = Int8ConvRotCodec.QuantizeFromF32(wide, groupSize);
        try
        {
            Tensor scale = new(new TensorShape(rowScale.ElementCount, 1), DType.F32);
            rowScale.AsReadOnlySpan<float>().CopyTo(scale.AsSpan<float>());
            return (weight, scale);
        }
        catch
        {
            weight.Dispose();
            throw;
        }
        finally
        {
            rowScale.Dispose();
        }
    }

    /// <summary>The weight shards of a merge folder, after its manifest is checked: a <c>--drop-adaln</c> <c>DuoRepack merge</c>, every listed file
    /// present at its recorded size.</summary>
    private static string[] MergeShards(string mergedDir)
    {
        if (!File.Exists(Path.Combine(mergedDir, DuoRepackManifest.FileName)))
        {
            throw new InvalidDataException($"'{mergedDir}' has no {DuoRepackManifest.FileName}; quantize the output of 'DuoRepack merge --drop-adaln'.");
        }
        DuoRepackManifest.Contents manifest = DuoRepackManifest.Read(mergedDir);
        string? tool = manifest.Notes.GetValueOrDefault(DuoRepackManifest.ToolNote);
        if (tool != DuoRepackManifest.MergeTool)
        {
            throw new InvalidDataException($"'{mergedDir}' was written by '{tool}', not '{DuoRepackManifest.MergeTool}'; only a BF16 merge is quantized.");
        }
        if (manifest.Notes.GetValueOrDefault(DuoRepackManifest.DropAdalnNote) != "true")
        {
            throw new InvalidDataException(
                $"'{mergedDir}' kept the block adaln_proj; the quantized repack is read with the AdaLN tables, so quantize a 'DuoRepack merge --drop-adaln' output.");
        }
        if (DuoRepackManifest.ChangedFile(mergedDir, manifest.Files) is { } changed)
        {
            throw new InvalidDataException($"'{Path.Combine(mergedDir, changed.RelativePath)}' is missing or not the {changed.Bytes} bytes the manifest "
                + "records; the merge was changed after it was written.");
        }
        List<string> shards = [];
        foreach (DuoRepackFile file in manifest.Files)
        {
            string path = Path.Combine(mergedDir, file.RelativePath);
            if (file.RelativePath.EndsWith(".safetensors", StringComparison.Ordinal))
            {
                shards.Add(path);
            }
        }
        if (shards.Count == 0)
        {
            throw new InvalidDataException($"The manifest of '{mergedDir}' lists no safetensors shard.");
        }
        shards.Sort(StringComparer.Ordinal);
        return [.. shards];
    }

    private static void CheckSources(string mergedDir, Dictionary<string, (string Shard, SafeTensorDescriptor Descriptor)> tensors, DuoQuantizeOptions options)
    {
        int count = 0;
        foreach ((string key, (_, SafeTensorDescriptor descriptor)) in tensors)
        {
            if (descriptor.DType == DType.I8 || key.EndsWith(ComfyQuantDescriptor.Suffix, StringComparison.Ordinal))
            {
                throw new InvalidDataException($"'{key}' in '{mergedDir}' is already quantized; quantize the BF16 merge. Nothing was written.");
            }
            if (!IsQuantizedLinear(key, out string layer))
            {
                continue;
            }
            if (descriptor.Shape.Rank != 2 || (descriptor.DType != DType.BF16 && descriptor.DType != DType.F32))
            {
                throw new InvalidDataException($"'{key}' is {descriptor.DType} {descriptor.Shape}, not a BF16 or F32 matrix. Nothing was written.");
            }
            int group = GroupOf(layer, options);
            if (group > 0 && descriptor.Shape[1] % group != 0)
            {
                throw new InvalidDataException(
                    $"'{key}' has {descriptor.Shape[1]} inputs, which the ConvRot group {group} does not divide. Nothing was written.");
            }
            count++;
        }
        if (count == 0)
        {
            throw new InvalidDataException($"'{mergedDir}' holds no blocks.N attention or MLP weights to quantize. Nothing was written.");
        }
    }
}
