using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.LLM.Ssm;

public sealed unsafe partial class Qwen35Model
{
    /// <summary><c>general.architecture</c> of the official SenseNova-Loop GGUFs (OpenSenseNova/llama.cpp <c>sensenova-loop</c>).</summary>
    public const string SenseNovaLoopArchitecture = "sensenova_loop";

    /// <summary>The Loop plan a <c>sensenova_loop</c> GGUF declares. <c>block_count</c> counts execution slots (56) plus the MTP block; the
    /// physical layer count follows from the plan.</summary>
    internal static SenseNovaLoopConfig ReadSenseNovaLoop(GgufMetadata m, string arch, int slots)
    {
        int start = (int)m.GetUInt32($"{arch}.loop.start"), end = (int)m.GetUInt32($"{arch}.loop.end"), count = (int)m.GetUInt32($"{arch}.loop.count");
        if (start < 0 || count < 1 || end <= start || slots is <= 0 or > 65536)
        {
            throw new InvalidDataException($"The GGUF declares an invalid Loop interval [{start}, {end}) x {count}.");
        }
        long physical = slots - (long)(count - 1) * (end - start);
        if (physical < end)
            throw new InvalidDataException($"The Loop interval [{start}, {end}) x {count} cannot fit in {slots} slots.");
        if (m.GetBool($"{arch}.mhc.fixed_identity"))
        {
            throw new NotSupportedException("A SenseNova-Loop GGUF with a fixed-identity mHC mix is not supported.");
        }
        return new SenseNovaLoopConfig(start, end, count, (int)physical, (int)m.GetUInt32($"{arch}.mhc.start"), (int)m.GetUInt32($"{arch}.mhc.end"),
            (int)m.GetUInt32($"{arch}.mhc.streams"), (int)m.GetUInt32($"{arch}.mhc.iterations"), m.GetFloat32($"{arch}.mhc.pre_scale", 1f));
    }

    /// <summary>The GGUF mask indexes execution slots. The interval fallback indexes physical layers.
    /// A later visit must execute the same kind of layer as the first, since both alias one set of weights.</summary>
    internal static bool[] SenseNovaLinearLayers(SenseNovaLoopConfig loop, bool[]? mask, int interval)
    {
        if (interval <= 0 || mask is { Length: > 0 } && mask.Length < loop.Slots)
            throw new InvalidDataException("Invalid attention interval or recurrent mask for the Loop plan.");
        bool[] linear = new bool[loop.Slots];
        for (int slot = 0; slot < loop.Slots; slot++)
        {
            int physical = loop.Plan[slot];
            linear[slot] = mask is { Length: > 0 } ? mask[slot] : (physical + 1) % interval != 0;
            if (linear[slot] != linear[loop.FirstSlot(physical)])
                throw new InvalidDataException($"Conflicting recurrent mask for Loop layer {physical} at slot {slot}.");
        }
        return linear;
    }

    /// <summary>The RoPE scaling a GGUF declares: YaRN as <c>rope.scaling.*</c>, or none. HF's YaRN truncates the correction range unless a config
    /// says otherwise, and no GGUF key carries that, so it stays on.</summary>
    private static RopeScaling ReadGgufRopeScaling(GgufMetadata m, string arch)
    {
        string? type = m.GetString($"{arch}.rope.scaling.type");
        if (string.IsNullOrEmpty(type) || type == "none")
        {
            return RopeScaling.None;
        }
        if (type != "yarn")
        {
            throw new NotSupportedException($"RoPE scaling '{type}' is not supported for Qwen3.5 GGUFs (none and yarn are).");
        }
        double original = m.GetUInt32($"{arch}.rope.scaling.original_context_length");
        float factor = m.GetFloat32($"{arch}.rope.scaling.factor", 1f);
        if (original <= 0 || !(factor > 0))
            throw new InvalidDataException("A YaRN GGUF needs a positive scaling factor and original_context_length.");
        return new RopeScaling
        {
            Type = RopeScalingType.Yarn,
            Factor = factor,
            OriginalContextLength = original,
            TruncateYarnCorrectionRange = true,
        };
    }

    /// <summary>Turns the tensors of a <c>sensenova_loop</c> GGUF into the layout <see cref="Qwen35Model"/> reads, in place in <paramref name="w"/>.
    /// The file stores each physical layer once, at its first execution slot, with three differences from a plain Qwen3.5 file:
    /// (1) <c>attn_qkv_gate</c> holds the qkv rows then the z rows and <c>ssm_beta_alpha</c> the beta rows then the alpha rows, fused;
    /// (2) llama.cpp's converter stores the value heads of the linear-attention layers in <i>tiled</i> order when there are more value than
    /// key heads (value head <c>j</c> belongs to key group <c>j % keyHeads</c>), where this engine, like transformers, expects them <i>grouped</i>
    /// (group <c>j / repeat</c>): qkv V rows, z rows, a and b rows, <c>ssm_a</c>, <c>ssm_dt.bias</c>, the V channels of the conv kernel and the
    /// columns of <c>ssm_out</c> are all permuted; (3) the routers are <c>hc_{attn,ffn}_fn.{weight,bias}</c>.
    /// Row permutations copy whole rows, so they are exact for quantized tensors; the <c>ssm_out</c> column permutation widens that tensor to F16,
    /// or moves whole blocks when a caller asks for it and the block width divides the head width (<see cref="UntileColumns"/>). Later visits of a repeated layer
    /// then alias the first visit's tensors.</summary>
    /// <returns>The routers of each physical layer in the mHC range.</returns>
    private static Dictionary<int, MhcRouterWeights> PrepareSenseNovaWeights(Dictionary<string, Tensor> w, IReadOnlyDictionary<string, Tensor> source,
        SenseNovaLoopConfig loop, bool[] linear, int numKHeads, int numVHeads, int headKDim, int headVDim, int convKernel, List<Tensor> owned)
    {
        int repeat = numVHeads % numKHeads == 0 ? numVHeads / numKHeads : throw new InvalidDataException("Value heads must be a multiple of key heads.");
        int keyWidth = numKHeads * headKDim;   // rows of the q block, and of the k block, in the qkv projection and its conv channels
        Dictionary<int, MhcRouterWeights> routers = [];
        for (int slot = 0; slot < loop.Slots; slot++)
        {
            int physical = loop.Plan[slot];
            if (loop.FirstSlot(physical) != slot) continue;
            string p = $"blk.{slot}";
            if (linear[slot])
            {
                UntileLinearProjections(w, source, p, numKHeads, numVHeads, headVDim, keyWidth, owned);
                UntileLinearTail(w, source, p, numKHeads, repeat, headVDim, keyWidth, convKernel, owned);
            }
            if (physical >= loop.MhcStart && physical < loop.MhcEnd)
            {
                routers[physical] = new MhcRouterWeights(
                    TakeFloats(w, $"{p}.hc_attn_fn.weight"), TakeFloats(w, $"{p}.hc_attn_fn.bias"),
                    TakeFloats(w, $"{p}.hc_ffn_fn.weight"), TakeFloats(w, $"{p}.hc_ffn_fn.bias"));
            }
        }
        for (int slot = 0; slot < loop.Slots; slot++)
        {
            int first = loop.FirstSlot(loop.Plan[slot]);
            if (first == slot) continue;
            string firstPrefix = $"blk.{first}.", prefix = $"blk.{slot}.";
            foreach (string key in w.Keys.Where(k => k.StartsWith(firstPrefix, StringComparison.Ordinal)).ToList())
            {
                w[prefix + key[firstPrefix.Length..]] = w[key];
            }
        }
        // The MTP draft block (slots past the plan) is not run; leaving it in the dictionary would preload it.
        foreach (string key in w.Keys.Where(k => IsSlotBeyondPlan(k, loop.Slots)).ToList())
        {
            Drop(w, key, source);
        }
        return routers;
    }

    /// <summary>Prepares the linear-attention layers of a plain <c>qwen35</c> / <c>qwen35moe</c> file: splits the fused <c>attn_qkv_gate</c> and
    /// <c>ssm_beta_alpha</c> tensors that llama.cpp's converter has written since 2026-11-12 (older files have them separate), and moves the
    /// value heads from llama.cpp's tiled order to the grouped order this engine reads. The converter tiles them whenever a layer has more value
    /// than key heads (<c>_LinearAttentionVReorderBase</c>, which Qwen3.5 dense and MoE both use); with equal head counts nothing moves and no
    /// tensor is copied.</summary>
    internal static void PreparePlainLinearAttention(Dictionary<string, Tensor> w, IReadOnlyDictionary<string, Tensor> source, int layers,
        int numKHeads, int numVHeads, int headKDim, int headVDim, int convKernel, List<Tensor> owned)
    {
        if (numVHeads % numKHeads != 0) throw new InvalidDataException("Value heads must be a multiple of key heads.");
        int repeat = numVHeads / numKHeads;
        int keyWidth = numKHeads * headKDim;
        for (int layer = 0; layer < layers; layer++)
        {
            string p = $"blk.{layer}";
            if (!w.ContainsKey($"{p}.ssm_a")) continue;   // a full-attention layer
            UntileLinearProjections(w, source, p, numKHeads, numVHeads, headVDim, keyWidth, owned);
            UntileLinearTail(w, source, p, numKHeads, repeat, headVDim, keyWidth, convKernel, owned);
        }
    }

    /// <summary>The input projections of one linear-attention layer, as <c>attn_qkv</c>, <c>attn_gate</c>, <c>ssm_beta</c> and <c>ssm_alpha</c>
    /// with the value heads grouped: from the fused <c>attn_qkv_gate</c> (qkv rows then z rows) and <c>ssm_beta_alpha</c> (beta rows then alpha
    /// rows) when the file has them, otherwise from the four separate tensors. Row permutations copy whole rows, so they are exact for quantized
    /// tensors.</summary>
    private static void UntileLinearProjections(Dictionary<string, Tensor> w, IReadOnlyDictionary<string, Tensor> source, string p, int numKHeads,
        int numVHeads, int headVDim, int keyWidth, List<Tensor> owned)
    {
        int repeat = numVHeads / numKHeads;
        Tensor qkv, gate, beta, alpha;
        if (w.ContainsKey($"{p}.attn_qkv_gate.weight"))
        {
            Tensor fused = Take(w, $"{p}.attn_qkv_gate.weight");
            int qkvRows = (int)fused.Shape[0] - numVHeads * headVDim;
            // The fused tensors are file-owned; row views taken from them stay valid after Take.
            qkv = fused.SliceRows(0, qkvRows);
            gate = fused.SliceRows(qkvRows, numVHeads * headVDim);
        }
        else
        {
            qkv = Take(w, $"{p}.attn_qkv.weight");
            gate = Take(w, $"{p}.attn_gate.weight");
        }
        if (w.ContainsKey($"{p}.ssm_beta_alpha.weight"))
        {
            Tensor ba = Take(w, $"{p}.ssm_beta_alpha.weight");
            beta = ba.SliceRows(0, numVHeads);
            alpha = ba.SliceRows(numVHeads, numVHeads);
        }
        else
        {
            beta = Take(w, $"{p}.ssm_beta.weight");
            alpha = Take(w, $"{p}.ssm_alpha.weight");
        }
        Put(w, $"{p}.attn_qkv.weight", UntileRows(qkv, 2 * keyWidth, numKHeads, repeat, headVDim, owned), source);
        Put(w, $"{p}.attn_gate.weight", UntileRows(gate, 0, numKHeads, repeat, headVDim, owned), source);
        Put(w, $"{p}.ssm_beta.weight", UntileRows(beta, 0, numKHeads, repeat, 1, owned), source);
        Put(w, $"{p}.ssm_alpha.weight", UntileRows(alpha, 0, numKHeads, repeat, 1, owned), source);
    }

    /// <summary>The tensors of one linear-attention layer that no file fuses with another: the decay and time-step vectors,
    /// the conv kernel's value channels and the output projection's columns.</summary>
    private static void UntileLinearTail(Dictionary<string, Tensor> w, IReadOnlyDictionary<string, Tensor> source, string p, int numKHeads,
        int repeat, int headVDim, int keyWidth, int convKernel, List<Tensor> owned)
    {
        Put(w, $"{p}.ssm_a", UntileRows(w[$"{p}.ssm_a"], 0, numKHeads, repeat, 1, owned), source);
        Put(w, $"{p}.ssm_dt.bias", UntileRows(w[$"{p}.ssm_dt.bias"], 0, numKHeads, repeat, 1, owned), source);
        // The conv kernel is one row of ConvKernel taps per channel; the channels after q and k are the V heads.
        Put(w, $"{p}.ssm_conv1d.weight",
            UntileRows(w[$"{p}.ssm_conv1d.weight"], 2 * keyWidth, numKHeads, repeat, headVDim, owned, rowElements: convKernel), source);
        Put(w, $"{p}.ssm_out.weight", UntileColumns(w[$"{p}.ssm_out.weight"], numKHeads, repeat, headVDim, owned), source);
    }

    /// <summary>True for <c>blk.N.*</c> keys with N at or past <paramref name="slots"/>.</summary>
    internal static bool IsSlotBeyondPlan(string key, int slots)
    {
        const string prefix = "blk.";
        if (!key.StartsWith(prefix, StringComparison.Ordinal)) return false;
        int dot = key.IndexOf('.', prefix.Length);
        return dot > prefix.Length && int.TryParse(key.AsSpan(prefix.Length, dot - prefix.Length), out int index) && index >= slots;
    }

    /// <summary>Replaces <paramref name="key"/>'s tensor; a superseded tensor the file does not own is disposed.</summary>
    private static void Put(Dictionary<string, Tensor> w, string key, Tensor value, IReadOnlyDictionary<string, Tensor> source)
    {
        if (w.TryGetValue(key, out Tensor? old) && !ReferenceEquals(old, value) && !OwnedByFile(old, source))
            old.Dispose();
        w[key] = value;
    }

    /// <summary>Removes <paramref name="key"/>; a tensor the file does not own is disposed.</summary>
    private static void Drop(Dictionary<string, Tensor> w, string key, IReadOnlyDictionary<string, Tensor> source)
    {
        if (!w.Remove(key, out Tensor? old)) return;
        if (!OwnedByFile(old, source)) old.Dispose();
    }

    private static bool OwnedByFile(Tensor t, IReadOnlyDictionary<string, Tensor> source)
    {
        foreach (Tensor f in source.Values)
            if (ReferenceEquals(f, t)) return true;
        return false;
    }

    private static Tensor Take(Dictionary<string, Tensor> w, string key)
    {
        if (!w.Remove(key, out Tensor? t)) throw new KeyNotFoundException($"The SenseNova-Loop GGUF has no tensor '{key}'.");
        return t;
    }

    private static float[] TakeFloats(Dictionary<string, Tensor> w, string key)
    {
        Tensor t = Take(w, key);
        if (t.DType != DType.F32) throw new InvalidDataException($"'{key}' is {t.DType.Name}; mHC routers must be F32.");
        return t.AsReadOnlySpan<float>().ToArray();
    }

    /// <summary>Source head (in the tiled file layout) of head <paramref name="grouped"/> in transformers' grouped order.</summary>
    internal static int TiledIndex(int grouped, int keyHeads, int repeat) => grouped % repeat * keyHeads + grouped / repeat;

    /// <summary>A copy of <paramref name="src"/> (rows of any dtype, quantized included) whose rows from <paramref name="firstRow"/> on are
    /// value heads of <paramref name="rowsPerHead"/> rows each, moved from tiled to grouped order; the rows before are copied unchanged.
    /// <paramref name="rowElements"/> is the row length when the tensor's shape does not say (a 1-D vector has one element per row).</summary>
    internal static Tensor UntileRows(Tensor src, int firstRow, int keyHeads, int repeat, int rowsPerHead, List<Tensor> owned, int rowElements = 0)
    {
        if (repeat == 1) return src;   // equal head counts: the permutation is the identity, so no copy
        long cols = rowElements > 0 ? rowElements : src.Shape.Rank == 2 ? src.Shape[1] : 1;
        if (cols <= 0 || src.ElementCount % cols != 0 || firstRow < 0 || keyHeads <= 0 || repeat <= 0 || rowsPerHead <= 0)
            throw new InvalidDataException("Invalid row dimensions for the value-head permutation.");
        long rows = src.ElementCount / cols;
        int heads = checked(keyHeads * repeat);
        if (rows - firstRow != (long)heads * rowsPerHead)
            throw new InvalidDataException($"{rows - firstRow} value rows do not divide into {heads} heads of {rowsPerHead}.");
        long rowBytes = src.DType.ComputeByteCount(cols);
        Tensor dst = new(src.Shape, src.DType);
        owned.Add(dst);
        byte* from = (byte*)src.DataPointer, to = (byte*)dst.DataPointer;
        Buffer.MemoryCopy(from, to, rows * rowBytes, firstRow * rowBytes);
        for (int g = 0; g < heads; g++)
        {
            long srcRow = firstRow + (long)TiledIndex(g, keyHeads, repeat) * rowsPerHead, dstRow = firstRow + (long)g * rowsPerHead;
            Buffer.MemoryCopy(from + srcRow * rowBytes, to + dstRow * rowBytes, rowsPerHead * rowBytes, rowsPerHead * rowBytes);
        }
        return dst;
    }

    /// <summary>A copy of the <c>[out, in]</c> matrix <paramref name="src"/> whose input columns, grouped in heads of <paramref name="headCols"/>,
    /// are moved from tiled to grouped order. A quantized matrix is widened to F16 by default: F16 weights run on every backend. With
    /// <paramref name="keepWholeBlocks"/> a quantized matrix whose block width divides the head width (Q8_0, Q4_0, Q4_1, Q5_0, Q5_1 and NVFP4
    /// against 128-wide heads) keeps its type: a head is then a whole number of blocks and moves as bytes. One whose blocks are wider (the
    /// K-quants, 256 elements) is widened either way, since the permutation would cut through a block.</summary>
    internal static Tensor UntileColumns(Tensor src, int keyHeads, int repeat, int headCols, List<Tensor> owned, bool keepWholeBlocks = false)
    {
        if (repeat == 1) return src;   // identity: keep the file's quantization, no widening
        long rows = src.Shape[0], cols = src.Shape[1];
        int heads = keyHeads * repeat;
        if (cols != (long)heads * headCols)
        {
            throw new InvalidDataException($"{cols} columns do not divide into {heads} heads of {headCols}.");
        }
        bool wholeBlocks = keepWholeBlocks && src.DType.IsQuantized && headCols % src.DType.BlockElementCount == 0;
        using Tensor? widened = src.DType.IsQuantized && !wholeBlocks ? GgufDequantizer.Dequantize(src, DType.F32) : null;
        Tensor source = widened ?? src;
        // The unit a head is made of: one element of a plain tensor, one block of a block-quantized tensor whose width divides the head.
        long unitElements = wholeBlocks ? src.DType.BlockElementCount : 1;
        long unitBytes = wholeBlocks ? src.DType.BlockByteSize : source.DType.ComputeByteCount(1);
        long headUnits = headCols / unitElements, rowUnits = cols / unitElements;
        Tensor dst = new(source.Shape, source.DType);
        using Tensor? temporary = widened is null ? null : dst;
        if (widened is null) owned.Add(dst);
        byte* from = (byte*)source.DataPointer, to = (byte*)dst.DataPointer;
        for (long r = 0; r < rows; r++)
        {
            for (int g = 0; g < heads; g++)
            {
                long srcOffset = (r * rowUnits + (long)TiledIndex(g, keyHeads, repeat) * headUnits) * unitBytes;
                long dstOffset = (r * rowUnits + (long)g * headUnits) * unitBytes;
                Buffer.MemoryCopy(from + srcOffset, to + dstOffset, headUnits * unitBytes, headUnits * unitBytes);
            }
        }
        if (widened is null) return dst;
        Tensor narrow = dst.CastTo(DType.F16);
        owned.Add(narrow);
        return narrow;
    }
}
