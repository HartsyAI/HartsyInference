using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Rotary;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.LLM.Multimodal;

/// <summary>The Qwen3-VL/Qwen3.5-VL vision tower (<c>clip.projector_type = qwen3vl_merger</c>), structurally close to <see cref="Qwen25VlEncoder"/>'s Qwen2-VL path but with a fused QKV projection split at load and a learned absolute position embedding bilinearly interpolated onto the patch grid and added before the blocks (in addition to 2D-RoPE).</summary>
/// <remarks><b>DeepStack</b> (multi-decoder-layer visual injection) is NOT implemented here: the mmproj this was built against (<c>unsloth/Qwen3.5-0.8B-GGUF</c>) carries no <c>deepstack_{norm,fc1,fc2}</c> merger tensors, so llama.cpp runs it with <c>n_deepstack_layers = 0</c>. If a future mmproj carries those tensors, the encoder must emit the extra streams and the decoder must add them at layers 0..n-1 — see the phased plan.</remarks>
public sealed unsafe class Qwen3VlEncoder : IVlmImageEncoder
{
    private readonly IReadOnlyDictionary<string, Tensor> _w;
    private readonly Tensor _patchWSum;   // w0 + w1 (temporal frames summed) → [hidden, 3*patch*patch]
    private readonly Tensor? _patchBias;  // [hidden]
    private readonly Tensor? _posEmbd;    // [P, hidden] learned grid; null if absent
    private readonly int _posGrid;        // √P (e.g. 48)
    private int _disposed;

    public int Hidden { get; }
    public int NumLayers { get; }
    public int NumHeads { get; }
    public int HeadDim { get; }
    public int Intermediate { get; }
    public int PatchSize { get; }
    public int Merge { get; }
    public int ImageSizeVal { get; }
    public int ProjectionDim { get; }
    public float[] ImageMean { get; }
    public float[] ImageStd { get; }
    public float Eps { get; }

    public int TokensPerImage { get; private set; }
    public int ImageSize => ImageSizeVal;
    public string Family => "qwen3vl";

    private Qwen3VlEncoder(IReadOnlyDictionary<string, Tensor> w,
        Tensor patchWSum, Tensor? patchBias, Tensor? posEmbd, int posGrid, int hidden, int layers, int heads, int inter,
        int patch, int merge, int image, int projDim, float[] mean, float[] std, float eps)
    {
        _w = w; _patchWSum = patchWSum; _patchBias = patchBias; _posEmbd = posEmbd; _posGrid = posGrid;
        Hidden = hidden; NumLayers = layers; NumHeads = heads; HeadDim = hidden / heads; Intermediate = inter;
        PatchSize = patch; Merge = merge; ImageSizeVal = image; ProjectionDim = projDim;
        ImageMean = mean; ImageStd = std; Eps = eps <= 0f ? 1e-6f : eps;
        int g = image / patch; TokensPerImage = (g * g) / (merge * merge);
    }

    // GGUF stores the three projections as contiguous row-major blocks already.
    private static void SplitProjection(Dictionary<string, Tensor> weights, string prefix, string suffix, TensorShape shape)
    {
        string key = $"{prefix}.attn_qkv.{suffix}";
        if (!weights.TryGetValue(key, out Tensor? fused)) return;
        int count = checked((int)shape.ElementCount);
        if (fused.DType != DType.F32 || fused.ElementCount != checked(3 * count))
            throw new InvalidDataException($"{key} must contain three F32 projections of shape {shape}.");
        const string parts = "qkv";
        ReadOnlySpan<float> values = fused.AsReadOnlySpan<float>();
        for (int i = 0; i < parts.Length; i++)
        {
            string part = $"{prefix}.attn_{parts[i]}.{suffix}";
            if (weights.Remove(part, out Tensor? previous)) previous.Dispose();
            Tensor slice = new(shape, DType.F32);
            weights.Add(part, slice);
            values.Slice(i * count, count).CopyTo(slice.AsSpan<float>());
        }
        weights.Remove(key);
        fused.Dispose();
    }

    /// <summary>Loads an owned F32 vision tower and closes the source mapping before returning.</summary>
    public static Qwen3VlEncoder Load(string mmprojPath)
    {
        (Dictionary<string, Tensor> w, GgufModelLoader.LoadedGgufModel handle) = GgufModelLoader.LoadDequantized(mmprojPath, DType.F32);
        Tensor? wSum = null;
        try
        {
            GgufMetadata m = handle.Metadata;
            handle.Dispose();
            int hidden = (int)m.GetUInt32("clip.vision.embedding_length");
            int layers = (int)m.GetUInt32("clip.vision.block_count");
            int heads = (int)m.GetUInt32("clip.vision.attention.head_count");
            int inter = (int)m.GetUInt32("clip.vision.feed_forward_length");
            int patch = (int)m.GetUInt32("clip.vision.patch_size");
            int image = (int)m.GetUInt32("clip.vision.image_size");
            int projDim = (int)m.GetUInt32("clip.vision.projection_dim");
            int merge = (int)m.GetUInt32("clip.vision.spatial_merge_size", 2u);
            float eps = m.GetFloat32("clip.vision.attention.layer_norm_epsilon", 1e-6f);
            float[] mean = m.GetFloatArray("clip.vision.image_mean") ?? [0.48145467f, 0.45782750f, 0.40821072f];
            float[] std = m.GetFloatArray("clip.vision.image_std") ?? [0.26862955f, 0.26130259f, 0.27577710f];

            if (hidden <= 0 || patch <= 0 || heads <= 0 || merge <= 0 || layers < 0 || layers > w.Count)
                throw new InvalidDataException("Invalid Qwen3-VL projection dimensions.");
            w.EnsureCapacity(checked(w.Count + layers * 4 + 1));
            for (int i = 0; i < layers; i++)
            {
                string p = $"v.blk.{i}";
                if (!w.ContainsKey($"{p}.attn_qkv.weight")) continue;
                SplitProjection(w, p, "weight", new TensorShape(hidden, hidden));
                SplitProjection(w, p, "bias", new TensorShape(hidden));
            }

            // Relabel remaining nn.Linear weights (attn_out, ffn up/down, merger mm.0/mm.2) to [out, in].
            foreach (string key in w.Keys.ToList())
            {
                if (!key.EndsWith(".weight", StringComparison.Ordinal) || w[key].Shape.Rank != 2) continue;
                if (key.Contains("attn_out") || key.Contains("ffn_up") || key.Contains("ffn_down")
                    || key == "mm.0.weight" || key == "mm.2.weight")
                    w[key] = w[key].IntoShape(new TensorShape(w[key].Shape[1], w[key].Shape[0]));
            }

            // Patch embed: two temporal conv frames [hidden,3,patch,patch] → summed [hidden, 3*patch*patch]
            // (a single image duplicates the two temporal frames).
            if (inter <= 0) inter = (int)(w["v.blk.0.ffn_up.weight"].ElementCount / hidden);
            int pin = checked(3 * patch * patch);
            Tensor w0 = w["v.patch_embd.weight"];
            Tensor? w1 = w.TryGetValue("v.patch_embd.weight.1", out Tensor? tw1) ? tw1 : null;
            int frameElements = checked(hidden * pin);
            if (w0.DType != DType.F32 || w0.ElementCount != frameElements
                || w1 is not null && (w1.DType != DType.F32 || w1.ElementCount != frameElements))
                throw new InvalidDataException("Invalid Qwen3-VL patch embedding.");
            wSum = new(new TensorShape(hidden, pin), DType.F32);
            float* d = (float*)wSum.DataPointer; float* a = (float*)w0.DataPointer;
            if (w1 is not null) { float* b = (float*)w1.DataPointer; for (long i = 0; i < (long)hidden * pin; i++) d[i] = a[i] + b[i]; }
            else new ReadOnlySpan<float>(a, frameElements).CopyTo(new Span<float>(d, frameElements));
            Tensor? patchBias = w.TryGetValue("v.patch_embd.bias", out Tensor? pb) ? pb : null;

            // Learned absolute position embedding: [P, hidden] over a √P×√P grid, bilinearly interpolated per image.
            Tensor? posEmbd = w.TryGetValue("v.position_embd.weight", out Tensor? pe) ? pe : null;
            int posGrid = posEmbd is not null ? PositionGrid(posEmbd.ElementCount, hidden) : 0;

            return new Qwen3VlEncoder(w, wSum, patchBias, posEmbd, posGrid,
                hidden, layers, heads, inter, patch, merge, image, projDim, mean, std, eps);
        }
        catch
        {
            wSum?.Dispose();
            foreach (Tensor tensor in w.Values) tensor.Dispose();
            throw;
        }
    }

    /// <summary>The side of the learned square position grid: the table holds <c>side² · hidden</c> values. The GGUF keeps it in ggml order
    /// (<c>[hidden, side²]</c> as labelled), so its first dimension is the width, not the row count.</summary>
    /// <exception cref="InvalidDataException">The table is not a square grid of <paramref name="hidden"/>-wide rows.</exception>
    internal static int PositionGrid(long elements, int hidden)
    {
        long rows = hidden > 0 && elements % hidden == 0 ? elements / hidden : -1;
        int side = rows > 0 ? (int)Math.Round(Math.Sqrt(rows)) : 0;
        if (side <= 0 || (long)side * side != rows)
            throw new InvalidDataException($"v.position_embd.weight holds {elements} values, not a square grid of {hidden}-wide rows.");
        return side;
    }

    /// <summary>The tensors <see cref="Encode"/> reads on a backend, for a caller that places the tower on a device and frees it: the summed
    /// patch embedding and every block, norm and merger tensor. The two patch frames and the position table stay on the host.</summary>
    public IEnumerable<Tensor> DeviceWeights
    {
        get
        {
            yield return _patchWSum;
            foreach (KeyValuePair<string, Tensor> kv in _w)
            {
                if (kv.Key.Contains("attn_qkv", StringComparison.Ordinal) || kv.Key.StartsWith("v.patch_embd.weight", StringComparison.Ordinal)
                    || kv.Key == "v.position_embd.weight")
                    continue;
                yield return kv.Value;
            }
        }
    }

    private Tensor W(string key) => _w[key];
    private bool Has(string key) => _w.ContainsKey(key);

    /// <summary>The merged token grid of a preprocessed image <c>[1, 3, H, W]</c>, read from its real height and width (the same
    /// <c>H / (patch · merge)</c> by <c>W / (patch · merge)</c> that <see cref="Encode"/> emits), for the M-RoPE positions of its placeholder run.
    /// Refuses a size that is not a whole number of merged patches rather than rounding it.</summary>
    public static MRopeImageGrid MergedGrid(Tensor pixelValues, int patchSize, int merge)
    {
        int H = (int)pixelValues.Shape[2], Wd = (int)pixelValues.Shape[3];
        int block = patchSize * merge;
        if (block <= 0 || H <= 0 || Wd <= 0 || H % block != 0 || Wd % block != 0)
            throw new ArgumentException($"Image {H}x{Wd} is not a whole number of {block}-pixel merged patches.", nameof(pixelValues));
        return new MRopeImageGrid(1, H / block, Wd / block);
    }

    /// <summary>The checkpoint processor's lower pixel bound (<c>size.shortest_edge</c> in <c>preprocessor_config.json</c> of
    /// <c>sensenova/SenseNova-Loop-9B</c>). The mmproj GGUF carries no pixel bounds of its own, so these are not read from it.</summary>
    public const int MinPixels = 65536;

    /// <summary>The checkpoint processor's upper bound (<c>size.longest_edge</c>): 16 777 216 px. It matches the processor's preprocessing only. Running
    /// <c>Encode</c> at that size needs a full attention mask of 16 384 merged tokens squared (about 17 GB F32), so it does not fit a 12 GB card. Not the default; see <see cref="DefaultMaxPixels"/>.</summary>
    public const int CheckpointMaxPixels = 16777216;

    /// <summary>The engine's default upper bound: 768×768 px, the 576 merged tokens the square squash used. Full attention over a larger grid costs
    /// quadratic memory (the 768×768 image run peaked at 9.8 GB on a 12 GB card), so a large photo is scaled down to this budget, keeping its aspect ratio.</summary>
    public const int DefaultMaxPixels = 768 * 768;

    /// <summary>Preprocesses an RGB image for this tower the way the checkpoint's processor does: an aspect-preserving resize to whole
    /// <c>patch · merge</c> blocks inside <see cref="MinPixels"/>..<paramref name="maxPixels"/>, then normalization. The result's height and width set the
    /// merged grid (<see cref="MergedGrid"/>) and the number of image tokens. Pass <see cref="CheckpointMaxPixels"/> only to match the processor's output; the default keeps <c>Encode</c> in memory.</summary>
    public Tensor PreprocessImage(ReadOnlySpan<byte> rgb, int width, int height, int maxPixels = DefaultMaxPixels) =>
        VlmImagePreprocessor.PreprocessAspect(rgb, width, height, PatchSize * Merge, MinPixels, maxPixels, ImageMean, ImageStd);

    /// <summary>Device bytes the tower takes on a GPU backend to encode one image of up to <paramref name="maxPixels"/>, from the mmproj header
    /// alone: the tensors the device keeps as F32 (the load dequantizes them; see <see cref="DeviceWeights"/>), plus the attention scores and MLP
    /// activations of that many patches. A placement charges it to the stage the tower runs on.</summary>
    public static long EstimateDeviceBytes(string mmprojPath, int maxPixels = DefaultMaxPixels)
    {
        ArgumentException.ThrowIfNullOrEmpty(mmprojPath);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxPixels);
        using GgufLoader header = new();
        header.Load(mmprojPath);
        return Profile(header).DeviceBytes(maxPixels);
    }

    /// <summary>Owned F32 storage and extra split scratch above the retained size, excluding the source mapping.</summary>
    internal static (long Owned, long Temporary) HostProfile(GgufLoader header)
    {
        checked
        {
            long copied = 0, largestSplit = 0;
            long patch = header.Metadata.GetUInt32("clip.vision.patch_size");
            long sum = header.Metadata.GetUInt32("clip.vision.embedding_length") * 3L * patch * patch * sizeof(float);
            foreach (GgufTensorDescriptor d in header.Descriptors.Values)
            {
                // LoadDequantized also owns copies of tensors stored as F32.
                long bytes = d.Shape.ElementCount * sizeof(float);
                copied += bytes;
                if (d.Name.EndsWith(".attn_qkv.weight", StringComparison.Ordinal))
                    largestSplit = Math.Max(largestSplit, bytes);
            }
            // Each split replaces its fused source before the next split or patch sum is built.
            return (copied + sum, Math.Max(0, largestSplit - sum));
        }
    }

    /// <summary>Reads the persistent and pixel-dependent parts of the vision estimate from an open projector.</summary>
    public static Qwen3VlMemory Profile(GgufLoader header)
    {
        long weights = 0;
        GgufMetadata m = header.Metadata;
        // The tensors DeviceWeights yields: the two patch frames upload as one summed [hidden, 3 * patch * patch] matrix, and the position table stays on the host.
        // The fused QKV counts in full: its q, k and v slices are what upload.
        foreach (GgufTensorDescriptor d in header.Descriptors.Values)
        {
            if (d.Name.StartsWith("v.patch_embd.weight", StringComparison.Ordinal) || d.Name == "v.position_embd.weight") continue;
            weights += d.Shape.ElementCount * sizeof(float);
        }
        long patchSide = Math.Max(1u, m.GetUInt32("clip.vision.patch_size", 16u));
        weights += m.GetUInt32("clip.vision.embedding_length") * 3 * patchSide * patchSide * sizeof(float);
        return new Qwen3VlMemory(weights, checked((int)patchSide), checked((int)m.GetUInt32("clip.vision.spatial_merge_size", 2u)),
            m.GetUInt32("clip.vision.attention.head_count"), m.GetUInt32("clip.vision.embedding_length"), m.GetUInt32("clip.vision.feed_forward_length"));
    }

    /// <summary>Largest patch count <see cref="Encode"/> accepts. Full attention allocates an <c>[np, np]</c> F32 mask, so 8192 patches is a 256 MiB
    /// mask; the default 768×768 budget is 2304 patches.</summary>
    internal const int MaxFullAttentionPatches = 8192;

    /// <summary>Refuses a patch count whose full-attention mask would overflow <c>int</c> or exceed <see cref="MaxFullAttentionPatches"/>.</summary>
    internal static void CheckPatchBudget(int np)
    {
        if (np <= 0 || np > MaxFullAttentionPatches)
            throw new ArgumentException($"The image has {np} patches; full attention over that needs a {np}×{np} mask. The limit is {MaxFullAttentionPatches} patches (a smaller maxPixels).", "pixelValues");
    }

    /// <summary>Encodes a preprocessed image <c>[1, 3, H, W]</c> into <c>[1, tokens, textHidden]</c>.</summary>
    public Tensor Encode(IBackend backend, Tensor pixelValues)
    {
        int hidden = Hidden, patch = PatchSize, m = Merge, heads = NumHeads, hd = HeadDim;
        int H = (int)pixelValues.Shape[2], Wd = (int)pixelValues.Shape[3];
        int gh = H / patch, gw = Wd / patch, np = gh * gw;
        CheckPatchBudget(np);
        TokensPerImage = np / (m * m);

        Tensor patches = VisionPatchOps.Patchify(backend, pixelValues, gh, gw, m, patch);

        // 2. Patch embed (+ bias) → [np, hidden].
        Tensor embed = new(new TensorShape(np, hidden), DType.F32);
        backend.Linear(embed, patches, _patchWSum, _patchBias);
        patches.Dispose();

        // 3. Add the bilinearly-interpolated learned position embedding (merge-block order), if present.
        if (_posEmbd is not null)
        {
            backend.Sync();
            AddInterpolatedPosEmbed(embed, _posEmbd, _posGrid, Hidden, gh, gw, m);
        }

        // 4. 2D-RoPE cos/sin tables [np, headDim] in the same merge-block order.
        (float[] cos, float[] sin) = QwenVlOps.BuildRope(gh, gw, hd, m);
        using Tensor cosT = new(new TensorShape(1, np, hd), DType.F32);
        using Tensor sinT = new(new TensorShape(1, np, hd), DType.F32);
        new ReadOnlySpan<float>(cos).CopyTo(new Span<float>((float*)cosT.DataPointer, np * hd));
        new ReadOnlySpan<float>(sin).CopyTo(new Span<float>((float*)sinT.DataPointer, np * hd));

        // Full (non-windowed) attention: a single all-zeros additive mask.
        using Tensor fullMask = new(new TensorShape(1, 1, np, np), DType.F32);
        new Span<float>((float*)fullMask.DataPointer, np * np).Clear();

        Tensor h = embed;
        for (int i = 0; i < NumLayers; i++)
        {
            Tensor next = Block(backend, h, i, cosT, sinT, np, fullMask);
            h.Dispose(); h = next;
        }

        // post-LN.
        Tensor post = new(new TensorShape(1, np, hidden), DType.F32);
        backend.LayerNorm(post, h.Reshape(new TensorShape(1, np, hidden)), W("v.post_ln.weight"), W("v.post_ln.bias"), Eps);
        h.Dispose();

        // 5. Merger: group m*m consecutive patches → [nTok, hidden*m*m] → mm.0 → GELU → mm.2 → [nTok, projDim].
        int nTok = np / (m * m), mergeDim = hidden * m * m;
        Tensor grouped = post.Reshape(new TensorShape(1, nTok, mergeDim));
        Tensor mid = new(new TensorShape(1, nTok, mergeDim), DType.F32);
        backend.Linear(mid, grouped, W("mm.0.weight"), Has("mm.0.bias") ? W("mm.0.bias") : null);
        post.Dispose();
        Tensor act = new(new TensorShape(1, nTok, mergeDim), DType.F32);
        backend.Gelu(act, mid); mid.Dispose();
        Tensor merged = new(new TensorShape(1, nTok, ProjectionDim), DType.F32);
        backend.Linear(merged, act, W("mm.2.weight"), Has("mm.2.bias") ? W("mm.2.bias") : null);
        act.Dispose();
        // Merged tokens are already in row-major order over the (gh/m, gw/m) grid — no un-reorder needed.
        return merged;
    }

    private Tensor Block(IBackend backend, Tensor x, int i, Tensor cosT, Tensor sinT, int np, Tensor mask)
    {
        int hidden = Hidden, heads = NumHeads, hd = HeadDim;
        string p = $"v.blk.{i}";
        TensorShape flat3 = new(1, np, hidden);

        Tensor ln1 = new(flat3, DType.F32);
        backend.LayerNorm(ln1, x.Reshape(flat3), W($"{p}.ln1.weight"), W($"{p}.ln1.bias"), Eps);

        Tensor q = new(new TensorShape(1, np, heads, hd), DType.F32);
        Tensor k = new(new TensorShape(1, np, heads, hd), DType.F32);
        Tensor v = new(new TensorShape(1, np, heads, hd), DType.F32);
        backend.Linear(q, ln1, W($"{p}.attn_q.weight"), Has($"{p}.attn_q.bias") ? W($"{p}.attn_q.bias") : null);
        backend.Linear(k, ln1, W($"{p}.attn_k.weight"), Has($"{p}.attn_k.bias") ? W($"{p}.attn_k.bias") : null);
        backend.Linear(v, ln1, W($"{p}.attn_v.weight"), Has($"{p}.attn_v.bias") ? W($"{p}.attn_v.bias") : null);
        ln1.Dispose();
        backend.Rotary(RotaryCall.TokenMajor(q, cosT, sinT, RotaryPairing.RotateHalf, RopeTableLayout.RotateHalf));
        backend.Rotary(RotaryCall.TokenMajor(k, cosT, sinT, RotaryPairing.RotateHalf, RopeTableLayout.RotateHalf));

        Tensor qM = new(new TensorShape(1, heads, np, hd), DType.F32);
        Tensor kM = new(new TensorShape(1, heads, np, hd), DType.F32);
        Tensor vM = new(new TensorShape(1, heads, np, hd), DType.F32);
        backend.Permute0213(qM, q, np, heads, hd);
        backend.Permute0213(kM, k, np, heads, hd);
        backend.Permute0213(vM, v, np, heads, hd);
        q.Dispose(); k.Dispose(); v.Dispose();

        Tensor attn = new(new TensorShape(1, heads, np, hd), DType.F32);
        backend.ScaledDotProductAttention(attn, qM, kM, vM, mask, 1f / MathF.Sqrt(hd));
        qM.Dispose(); kM.Dispose(); vM.Dispose();

        Tensor attnFlat = new(flat3, DType.F32);
        backend.Permute0213(attnFlat, attn, heads, np, hd);
        attn.Dispose();
        Tensor attnOut = new(flat3, DType.F32);
        backend.Linear(attnOut, attnFlat, W($"{p}.attn_out.weight"), Has($"{p}.attn_out.bias") ? W($"{p}.attn_out.bias") : null);
        attnFlat.Dispose();
        Tensor afterAttn = new(flat3, DType.F32);
        backend.Add(afterAttn, x.Reshape(flat3), attnOut);
        attnOut.Dispose();

        // Non-gated GELU MLP.
        Tensor ln2 = new(flat3, DType.F32);
        backend.LayerNorm(ln2, afterAttn, W($"{p}.ln2.weight"), W($"{p}.ln2.bias"), Eps);
        Tensor up = new(new TensorShape(1, np, Intermediate), DType.F32);
        backend.Linear(up, ln2, W($"{p}.ffn_up.weight"), Has($"{p}.ffn_up.bias") ? W($"{p}.ffn_up.bias") : null);
        Tensor gu = new(new TensorShape(1, np, Intermediate), DType.F32);
        backend.Gelu(gu, up);
        ln2.Dispose(); up.Dispose();
        Tensor down = new(flat3, DType.F32);
        backend.Linear(down, gu, W($"{p}.ffn_down.weight"), Has($"{p}.ffn_down.bias") ? W($"{p}.ffn_down.bias") : null);
        gu.Dispose();
        Tensor result = new(flat3, DType.F32);
        backend.Add(result, afterAttn, down);
        afterAttn.Dispose(); down.Dispose();
        backend.Sync();
        return result;
    }

    /// <summary>Adds the learned position embedding to <paramref name="embed"/> (host [np, hidden] in merge-block order); the stored √P×√P grid is bilinearly interpolated align-corners (HF and llama.cpp) to the (gh, gw) patch grid.</summary>
    internal static void AddInterpolatedPosEmbed(Tensor embed, Tensor posEmbd, int bg, int hidden, int gh, int gw, int m)
    {
        float* e = (float*)embed.DataPointer;
        float* pe = (float*)posEmbd.DataPointer;   // [bg*bg, hidden]
        float sh = gh == 1 ? 0f : (bg - 1) / (float)(gh - 1), sw = gw == 1 ? 0f : (bg - 1) / (float)(gw - 1);
        int idx = 0;
        for (int bh = 0; bh < gh / m; bh++)
            for (int bw = 0; bw < gw / m; bw++)
                for (int mh = 0; mh < m; mh++)
                    for (int mw = 0; mw < m; mw++)
                    {
                        int th = bh * m + mh, tw = bw * m + mw;
                        float fy = th * sh, fx = tw * sw;
                        int y0 = (int)MathF.Floor(fy), x0 = (int)MathF.Floor(fx);
                        float dy = fy - y0, dx = fx - x0;
                        int y0c = Math.Clamp(y0, 0, bg - 1), y1c = Math.Clamp(y0 + 1, 0, bg - 1);
                        int x0c = Math.Clamp(x0, 0, bg - 1), x1c = Math.Clamp(x0 + 1, 0, bg - 1);
                        float w00 = (1 - dy) * (1 - dx), w01 = (1 - dy) * dx, w10 = dy * (1 - dx), w11 = dy * dx;
                        float* r00 = pe + (long)(y0c * bg + x0c) * hidden;
                        float* r01 = pe + (long)(y0c * bg + x1c) * hidden;
                        float* r10 = pe + (long)(y1c * bg + x0c) * hidden;
                        float* r11 = pe + (long)(y1c * bg + x1c) * hidden;
                        float* dstr = e + (long)idx * hidden;
                        for (int c = 0; c < hidden; c++)
                            dstr[c] += w00 * r00[c] + w01 * r01[c] + w10 * r10[c] + w11 * r11[c];
                        idx++;
                    }
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _patchWSum.Dispose();
        foreach (Tensor tensor in _w.Values) tensor.Dispose();
    }
}
