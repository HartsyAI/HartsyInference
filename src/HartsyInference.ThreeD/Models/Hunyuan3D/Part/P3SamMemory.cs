using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ThreeD.Models.Utonia;

namespace HartsyInference.ThreeD.Models.Hunyuan3D.Part;

/// <summary>Private weight buffers and the checkpoint mapping on either backend, plus a lower
/// bound on native CPU head tensors. Excludes Sonata activations, managed arrays, mesh processing
/// and device allocations. A successful check cannot establish that the whole run fits.</summary>
internal readonly record struct P3SamMemory(long OwnedBytes, long MappedBytes, long CpuWorkspaceBytes)
{
    /// <summary>CPU head tensors that remain after a prompt, reused for the next prompt.</summary>
    internal long CpuPreparedBytes { get; init; }

    internal static P3SamMemory? Read(string file) => Read(file, new P3SamAutoMask.Options().PointCount);

    internal static P3SamMemory? Read(string file, int pointCount) =>
        FromHeader(SafeTensorHeaderReader.Read(file), pointCount);

    /// <summary>Unrelated checkpoints have no profile. Once a P3-SAM head is identified,
    /// reject missing or incompatible tensors before the loader starts making private copies.</summary>
    internal static P3SamMemory? FromHeader(SafeTensorHeader header, int pointCount)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(pointCount);
        if (!header.Tensors.Keys.Any(key => key.StartsWith("seg_mlp_", StringComparison.Ordinal)
            || key.StartsWith("seg_s2_mlp_", StringComparison.Ordinal))) return null;

        UtoniaConfig sonata = UtoniaConfig.Sonata;
        HashSet<string> used = new(StringComparer.Ordinal) { "sonata.embedding.mask_token" };
        long owned = 0;
        SafeTensorDescriptor Require(string key, TensorShape? expected = null)
        {
            if (!header.Tensors.TryGetValue(key, out SafeTensorDescriptor? tensor))
                throw new HartsyInferenceException($"P3-SAM checkpoint is missing '{key}'.");
            if (tensor.DType != DType.F32)
                throw new HartsyInferenceException($"P3-SAM weight '{key}' must be F32, got {tensor.DType.Name}.");
            if (expected is TensorShape shape && tensor.Shape != shape)
                throw new HartsyInferenceException($"P3-SAM weight '{key}' has shape {tensor.Shape}, expected {shape}.");
            if (expected is null && (tensor.Shape.Rank != 2 || tensor.Shape[0] <= 0 || tensor.Shape[1] <= 0))
                throw new HartsyInferenceException($"P3-SAM weight '{key}' must be a nonempty matrix.");
            if (tensor.Shape.ElementCount > int.MaxValue)
                throw new HartsyInferenceException($"P3-SAM weight '{key}' exceeds the supported span length.");
            return tensor;
        }

        // UtoniaBlock owns 27 slices per CPE convolution. They are a permutation of the
        // entire F32 weight. All other Sonata parameters borrow the checkpoint mapping.
        string convolution = "." + UtoniaCheckpointKeys.CpeConv + "." + UtoniaCheckpointKeys.Weight;
        foreach (UtoniaParameterSpec spec in UtoniaCheckpointKeys.Parameters(sonata))
        {
            string key = "sonata." + spec.TorchKey;
            SafeTensorDescriptor tensor = Require(key, new TensorShape(spec.Shape));
            used.Add(key);
            if (spec.CSharpName.EndsWith(convolution, StringComparison.Ordinal))
                owned = checked(owned + tensor.ByteLength);
        }
        foreach (string key in header.Tensors.Keys)
            if (key.StartsWith("sonata.", StringComparison.Ordinal) && !used.Contains(key))
                throw new HartsyInferenceException($"P3-SAM checkpoint has an unused Sonata tensor '{key}'.");

        // P3SamMlp owns a single F32 copy of all six tensors. Hidden widths may differ
        // between heads, even when their inputs and outputs have the same width.
        (long Hidden, long Output) Mlp(string prefix, long input, long? output = null)
        {
            SafeTensorDescriptor first = Require(prefix + ".0.weight");
            SafeTensorDescriptor last = Require(prefix + ".4.weight");
            long hidden = first.Shape[0];
            if (first.Shape[1] != input || last.Shape[1] != hidden || (output.HasValue && last.Shape[0] != output.Value))
                throw new HartsyInferenceException($"P3-SAM MLP '{prefix}' has inconsistent input or output dimensions.");
            long rows = last.Shape[0];
            owned = checked(owned + first.ByteLength + last.ByteLength
                + Require(prefix + ".0.bias", new TensorShape(hidden)).ByteLength
                + Require(prefix + ".2.weight", new TensorShape(hidden, hidden)).ByteLength
                + Require(prefix + ".2.bias", new TensorShape(hidden)).ByteLength
                + Require(prefix + ".4.bias", new TensorShape(rows)).ByteLength);
            return (hidden, rows);
        }

        const int coordinates = 3, masks = 3;
        long feature = Mlp("mlp", sonata.EncChannels.Sum()).Output;
        long columns = feature + coordinates;
        long stageOne = columns + coordinates;
        (long Hidden, long Output) global = Mlp("seg_s2_mlp_g", stageOne + masks);
        long stageTwo = global.Output + stageOne + masks;
        (long Hidden, long Output) iou = Mlp("iou_mlp", stageTwo);
        (long Hidden, long Output) score = Mlp("iou_mlp_out", iou.Output, masks);
        (long Hidden, long Output)[] heads =
        [
            Mlp("seg_mlp_1", stageOne, 1), Mlp("seg_mlp_2", stageOne, 1), Mlp("seg_mlp_3", stageOne, 1),
            global, Mlp("seg_s2_mlp_1", stageTwo, 1), Mlp("seg_s2_mlp_2", stageTwo, 1), Mlp("seg_s2_mlp_3", stageTwo, 1), iou,
        ];

        checked
        {
            // Prepare keeps the eight first-layer results, the column of ones and the
            // logit slices. Input columns and all first-layer slices die at the first sync.
            long terms = heads.Sum(h => h.Hidden);
            long common = pointCount * (terms + 1) + masks * heads.Skip(masks).Sum(h => h.Hidden);
            long prepare = common + columns * (pointCount + terms);
            // Prepared.Buffer keys by (slot, width). The three hidden slots and the output
            // slot grow only once per distinct width, regardless of the number of prompts.
            long hiddenSlots = 3 * heads.Select(h => h.Hidden).Distinct().Sum();
            long outputs = heads.Select(h => h.Output).Distinct().Sum();
            long prepared = common + pointCount * (hiddenSlots + outputs);
            // Segment retains both logit tensors and all eight prompt terms until it returns.
            // The IoU MLP evaluates one row, with one pair of input/output tensors at a time.
            long scorePair = score.Hidden + Math.Max(score.Hidden, Math.Max(iou.Output, score.Output));
            long prompt = prepared + 2L * masks * pointCount + terms + scorePair;
            return new P3SamMemory(owned, header.FileLength, sizeof(float) * Math.Max(prepare, prompt))
            {
                CpuPreparedBytes = sizeof(float) * prepared,
            };
        }
    }
}
