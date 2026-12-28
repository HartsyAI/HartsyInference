using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.CheckpointConverters.Utils;
using HartsyInference.ModelAssets.Mxfp8;
using HartsyInference.ModelAssets.PyTorch;
using HartsyInference.ModelAssets.SafeTensors;
using System.Globalization;
using System.Runtime.ExceptionServices;
using System.Threading;

namespace HartsyInference.ModelAssets.CheckpointConverters;

/// <summary>Normalizes a SeedVR2 NaDiT checkpoint for <see cref="HartsyInference.Diffusion.Models.Denoisers"/>' SeedVr2Dit, which consumes the ORIGINAL ByteDance key names verbatim (<c>blocks.{i}.attn.proj_qkv.{vid|txt|all}.weight</c>, …) — a deliberate near-identity mapping to keep the silent-wrongness surface at zero. What this converter actually does: strips bundling prefixes, drops per-block <c>attn.rope.rope.freqs</c> buffers (RoPE frequencies are recomputed exactly at runtime; keeping them would fail the consumed-inventory check), and STRICTLY validates the inventory — every remaining tensor must match the NaDiT structure including the separate-vs-shared (<c>.vid./.txt.</c> vs <c>.all.</c>) block boundary, and every structurally expected tensor must exist. Unknown keys throw; missing keys throw. Dims themselves are validated in SeedVr2Config.Detect (Diffusion side).</summary>
public static class SeedVr2CheckpointConverter
{
    private static readonly string[] BundlePrefixes = ["model.diffusion_model.", "model.", "module."];

    /// <summary>Head/tail tensors every SeedVR2 DiT checkpoint must carry (tail norm/ada are 3B-only and validated conditionally).</summary>
    private static readonly string[] FixedKeys =
    [
        "vid_in.proj.weight", "vid_in.proj.bias",
        "txt_in.weight", "txt_in.bias",
        "emb_in.proj_in.weight", "emb_in.proj_in.bias",
        "emb_in.proj_hid.weight", "emb_in.proj_hid.bias",
        "emb_in.proj_out.weight", "emb_in.proj_out.bias",
        "vid_out.proj.weight", "vid_out.proj.bias",
    ];

    private static readonly string[] TailKeys =
        ["vid_out_norm.weight", "vid_out_ada.out_shift", "vid_out_ada.out_scale"];

    private static readonly string[] BlockSuffixesCommon =
    [
        "ada.{b}.attn_shift", "ada.{b}.attn_scale", "ada.{b}.attn_gate",
        "ada.{b}.mlp_shift", "ada.{b}.mlp_scale", "ada.{b}.mlp_gate",
        "attn.proj_qkv.{b}.weight",
        "attn.proj_out.{b}.weight", "attn.proj_out.{b}.bias",
        "attn.norm_q.{b}.weight", "attn.norm_k.{b}.weight",
    ];

    // 3B: bias-free SwiGLU. 7B: plain biased MLP.
    private static readonly string[] BlockSuffixesSwiGlu =
        ["mlp.{b}.proj_in_gate.weight", "mlp.{b}.proj_in.weight", "mlp.{b}.proj_out.weight"];

    private static readonly string[] BlockSuffixesPlainMlp =
        ["mlp.{b}.proj_in.weight", "mlp.{b}.proj_in.bias", "mlp.{b}.proj_out.weight", "mlp.{b}.proj_out.bias"];

    /// <summary>Whether the normalized name is consumed by the DiT. It recomputes RoPE and reads its positive embedding from pos_emb.pt.</summary>
    internal static bool RetainsTensor(string name) =>
        !name.EndsWith(".rope.rope.freqs", StringComparison.Ordinal) && name is not ("positive_conditioning" or "negative_conditioning");

    /// <summary>Strips prefixes, drops recomputable RoPE buffers, and validates the full inventory. Returned tensors reference the source dictionary (keep its loader alive).</summary>
    public static Dictionary<string, Tensor> Convert(Dictionary<string, Tensor> allWeights) => SelectWeights(allWeights, out _);

    /// <summary>Validate the same inventory without opening payloads. Only ordinary floating point files
    /// pass through the converter unchanged. Quantized groups need their own fold before selection.</summary>
    public static IReadOnlyDictionary<string, SafeTensorDescriptor>? InspectPlain(SafeTensorHeader header)
    {
        foreach (SafeTensorDescriptor descriptor in header.Tensors.Values)
        {
            if (descriptor.DType != DType.F16 && descriptor.DType != DType.F32 && descriptor.DType != DType.BF16)
                return null;
            if (descriptor.Name.EndsWith(".scale_weight", StringComparison.Ordinal)
                || descriptor.Name.EndsWith(".weight_scale", StringComparison.Ordinal))
                return null;
        }
        return SelectWeights(header.Tensors, out _);
    }

    private static Dictionary<string, T> SelectWeights<T>(IReadOnlyDictionary<string, T> source, out string prefix)
    {
        prefix = BundlePrefixes.FirstOrDefault(candidate => source.Keys.All(key => key.StartsWith(candidate, StringComparison.Ordinal))) ?? "";
        Dictionary<string, T> selected = new(source.Count, StringComparer.Ordinal);
        foreach ((string key, T value) in source)
        {
            string name = key[prefix.Length..];
            if (RetainsTensor(name)) selected.Add(name, value);
        }
        ValidateInventory(selected);
        return selected;
    }

    /// <summary>Loads a safetensors checkpoint and converts it. Caller disposes the returned owner after weights are uploaded/copied.</summary>
    /// <remarks>ComfyUI's repacks are read here. MXFP8 linears widen to F16 through their E8M0 block scales, and NVFP4 groups
    /// unpack to F16 as the shared fold does for every other DiT. The fp16 and fp8 files pass through unchanged. Any other
    /// quantized weight throws rather than running at the wrong scale.</remarks>
    public static (Dictionary<string, Tensor> Weights, IDisposable Owner) LoadAndConvert(string checkpointPath)
    {
        SafeTensorsLoader loader = new();
        List<Tensor> made = [];
        try
        {
            loader.Load(checkpointPath);
            Dictionary<string, Tensor> raw = loader.GetAllTensors();
            HashSet<Tensor> mapped = new(raw.Values, ReferenceEqualityComparer.Instance);

            // The shared fold refuses block scales, so the MXFP8 pairs are attached first: their F8 values keep the scales on QuantInfo.
            Mxfp8Codec.AttachResidentInPlace(raw);
            Dictionary<string, Tensor> folded = CheckpointConvertUtils.ApplyFp8ScaledDequant(raw);
            foreach (Tensor tensor in folded.Values)
            {
                if (!mapped.Contains(tensor))
                    made.Add(tensor);
            }

            Dictionary<string, Tensor> dense = new(folded.Count);
            foreach ((string key, Tensor value) in folded)
            {
                if (value.QuantInfo is { Format: "mxfp8", BlockScale: { } scale })
                {
                    using Tensor bf16 = Mxfp8Codec.DequantLinear(value, scale);
                    Tensor f16 = bf16.CastTo(DType.F16);
                    made.Add(f16);
                    dense[key] = f16;
                    continue;
                }
                if (value.QuantInfo is not null || value.Fp8ScaleFactor != 1f)
                    throw new NotSupportedException(
                        $"SeedVR2 weight '{key}' is quantized in a format the converter does not read ({value.DType}).");
                dense[key] = value;
            }
            return (Convert(dense), new OwnedLoad(loader, made));
        }
        catch
        {
            foreach (Tensor tensor in made)
                tensor.Dispose();
            loader.Dispose();
            throw;
        }
    }

    /// <summary>Owns the loader and the tensors <see cref="LoadAndConvert"/> allocated, and frees them once, tensors first.</summary>
    private sealed class OwnedLoad(SafeTensorsLoader loader, List<Tensor> made) : IDisposable
    {
        private int _disposed;

        public void Dispose()
        {
            if (Interlocked.Exchange(ref _disposed, 1) != 0)
            {
                return;
            }
            foreach (Tensor tensor in made)
            {
                tensor.Dispose();
            }
            loader.Dispose();
        }
    }

    /// <summary>Inspect just the ZIP metadata for the tensors the official loader will cast, in load order.
    /// Names match the returned weights. Shapes, types, offsets and reorder requirements describe the source.
    /// Separate views of a shared storage each produce a separate F16 tensor.</summary>
    /// <exception cref="NotSupportedException">The checkpoint is a legacy, non-ZIP pickle. Inspection never reads its payload.</exception>
    public static IReadOnlyList<PytorchTensorDescriptor> InspectOfficialPth(string path)
    {
        using PytorchPickleLoader loader = new();
        loader.OpenLazy(path);
        return SelectOfficial(loader, out _);
    }

    private static IReadOnlyList<PytorchTensorDescriptor> SelectOfficial(PytorchPickleLoader loader, out string prefix)
    {
        Dictionary<string, PytorchTensorDescriptor> selected = SelectWeights(loader.Descriptors, out prefix);
        List<PytorchTensorDescriptor> ordered = new(selected.Count);
        foreach ((string name, PytorchTensorDescriptor descriptor) in selected
            .OrderBy(pair => long.TryParse(pair.Value.StorageKey, NumberStyles.None, CultureInfo.InvariantCulture, out long n) ? n : long.MaxValue)
            .ThenBy(pair => pair.Value.StorageKey, StringComparer.Ordinal)
            .ThenBy(pair => pair.Value.StorageByteOffset))
        {
            if (descriptor.DType != DType.F32)
                throw new InvalidDataException($"SeedVR2 official checkpoint tensor '{descriptor.Name}' is {descriptor.DType}; expected F32.");
            ordered.Add(new PytorchTensorDescriptor
            {
                Name = name,
                DType = descriptor.DType,
                Shape = descriptor.Shape,
                StorageKey = descriptor.StorageKey,
                StorageByteOffset = descriptor.StorageByteOffset,
                RequiresReorder = descriptor.RequiresReorder,
            });
        }
        return ordered.AsReadOnly();
    }

    /// <summary>Loads ByteDance's official <c>.pth</c> state dict (fp32, the original key names) and returns it in fp16.</summary>
    /// <remarks>The Comfy-Org repack is fp16 too, but its values are not ByteDance's: its tensors sit a median 3.5e-3 relL2
    /// from the official ones, and the restore gate scores it 0.746 against the reference. The fp16 cast of the official
    /// checkpoint scores 0.9995. ZIP archives release each fp32 tensor as soon as it is cast. Legacy pickles load whole.</remarks>
    public static (Dictionary<string, Tensor> Weights, IDisposable Owner) LoadOfficialPthAndConvert(string checkpointPath)
    {
        using PytorchPickleLoader loader = new();
        bool lazy = PytorchPickleLoader.IsZipCheckpoint(checkpointPath);
        if (lazy) loader.OpenLazy(checkpointPath);
        else loader.Load(checkpointPath);
        IReadOnlyList<PytorchTensorDescriptor> selected = SelectOfficial(loader, out string prefix);
        Dictionary<string, Tensor>? legacy = lazy ? null : loader.GetAllTensors();
        return ReadOfficialWeights(selected, name => legacy is null
            ? loader.ReadTensor(prefix + name, DType.F16) : legacy[prefix + name].CastTo(DType.F16));
    }

    /// <summary>Read only the validated, retained names. The owner remains independent of a caller replacing or removing dictionary entries.</summary>
    internal static (Dictionary<string, Tensor> Weights, IDisposable Owner) ReadOfficialWeights(
        IReadOnlyList<PytorchTensorDescriptor> selected, Func<string, Tensor> readHalf)
    {
        Dictionary<string, Tensor> weights = new(selected.Count, StringComparer.Ordinal);
        List<Tensor> made = new(selected.Count);
        OwnedTensors owner = new(made);
        try
        {
            foreach (PytorchTensorDescriptor descriptor in selected)
            {
                Tensor half = readHalf(descriptor.Name);
                made.Add(half);
                weights.Add(descriptor.Name, half);
            }
            return (weights, owner);
        }
        catch
        {
            owner.Dispose();
            throw;
        }
    }

    private sealed class OwnedTensors(List<Tensor> tensors) : IDisposable
    {
        private int _disposed;

        public void Dispose()
        {
            if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
            Exception? failure = null;
            foreach (Tensor tensor in tensors)
            {
                try { tensor.Dispose(); }
                catch (Exception error) { failure ??= error; }
            }
            tensors.Clear();
            if (failure is not null) ExceptionDispatchInfo.Capture(failure).Throw();
        }
    }

    private static void ValidateInventory<T>(Dictionary<string, T> weights)
    {
        int numLayers = 0, mmLayers = -1;
        foreach (string key in weights.Keys)
        {
            if (!key.StartsWith("blocks.", StringComparison.Ordinal))
                continue;
            int end = key.IndexOf('.', 7);
            if (end < 0 || !int.TryParse(key.AsSpan(7, end - 7), out int idx))
                throw new HartsyInferenceException($"Unrecognized SeedVR2 block key '{key}'.");
            numLayers = Math.Max(numLayers, idx + 1);
            if (key.Contains(".all.", StringComparison.Ordinal))
                mmLayers = mmLayers < 0 ? idx : Math.Min(mmLayers, idx);
        }
        // No `.all.` keys at all = full MM-DiT (the 7B: every block split) → boundary at numLayers.
        if (mmLayers < 0)
            mmLayers = numLayers;
        if (numLayers == 0 || mmLayers <= 0)
            throw new HartsyInferenceException(
                $"SeedVR2 block layout not recognized: layers={numLayers}, mm boundary={mmLayers}.");

        bool swiglu = weights.ContainsKey("blocks.0.mlp.vid.proj_in_gate.weight")
            || weights.ContainsKey("blocks.0.mlp.all.proj_in_gate.weight");
        string[] blockSuffixes =
            [.. BlockSuffixesCommon, .. swiglu ? BlockSuffixesSwiGlu : BlockSuffixesPlainMlp];

        HashSet<string> expected = new(FixedKeys, StringComparer.Ordinal);
        if (weights.ContainsKey("vid_out_norm.weight"))
            foreach (string key in TailKeys)
                expected.Add(key);
        for (int i = 0; i < numLayers; i++)
            foreach (string suffix in blockSuffixes)
            {
                if (i < mmLayers)
                {
                    expected.Add($"blocks.{i}.{suffix.Replace("{b}", "vid")}");
                    expected.Add($"blocks.{i}.{suffix.Replace("{b}", "txt")}");
                }
                else
                {
                    expected.Add($"blocks.{i}.{suffix.Replace("{b}", "all")}");
                }
            }

        List<string> unknown = weights.Keys.Where(k => !expected.Contains(k)).Take(8).ToList();
        if (unknown.Count > 0)
            throw new HartsyInferenceException(
                $"SeedVR2 checkpoint has {unknown.Count}+ unrecognized tensors, e.g. '{unknown[0]}'.");
        List<string> missing = expected.Where(k => !weights.ContainsKey(k)).Take(8).ToList();
        if (missing.Count > 0)
            throw new HartsyInferenceException(
                $"SeedVR2 checkpoint is missing {missing.Count}+ expected tensors, e.g. '{missing[0]}'.");
    }
}
