using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Rotary;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Diffusion.Models.TextEncoders;

/// <summary>MiniMax-H3's conditioning tower: Qwen3-VL-32B truncated to its first 50 layers, producing the
/// <b>unnormalized</b> last hidden state <c>[textLen, 5120]</c> that <c>MiniMaxH3Pipeline.Generate</c> consumes,
/// together with the per-token modality tag runs from <see cref="MiniMaxH3TextEncoding"/>.
///
/// <para>The checkpoint (<c>qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors</c>) ships no <c>model.norm</c> and no
/// <c>lm_head</c> — the truncation IS the tap, so the last block's output is returned as-is. The prompt is not
/// chat-templated; <see cref="MiniMaxH3TextEncoding.Build(Qwen2Tokenizer, string, IReadOnlyList{MiniMaxH3TextEncoding.Condition})"/>
/// owns the presentation and tagging.</para>
///
/// <para>Every dimension is derived from the checkpoint header rather than a preset, because the 32B tower differs
/// from the 8B presets already in the repo (LM hidden 5120 vs 4096, 64/8 GQA heads, MLP 25600). Quantized linears
/// are bound as <see cref="Nvfp4Linear"/> and dequantized one BF16 slice at a time inside the forward: eager F32 for
/// the whole tower is ~100 GB and even 16-bit it is ~49 GB, so no dequantized weight can stay resident. Every layer
/// borrows the same <see cref="Nvfp4Linear.CreateDequantScratch">scratch buffer</see> (sized by the widest linear,
/// ~262 MB), held only for the duration of an encode. Plain BF16 releases of the same checkpoint load through the
/// identical path with the dense branch.</para>
///
/// <para>Positions use Qwen3-VL's interleaved <b>M-RoPE</b>; for a text-only prompt the three axes collapse to
/// <c>(s, s, s)</c> and it is ordinary 1D RoPE. Reference images are encoded by <see cref="Qwen3VlVisionEncoder"/>
/// and spliced at the <c>&lt;|image_pad|&gt;</c> positions with deepstack injection, matching
/// <see cref="Qwen3VlMultimodalEncoder"/>.</para></summary>
public sealed unsafe class MiniMaxH3TextEncoder : IDisposable
{
    /// <summary>Reference pixel budget from <c>comfy/text_encoders/minimax.py</c>.</summary>
    private const int MinPixels = 3136;

    private const int MaxPixels = 12845056;

    /// <summary>Qwen3-VL image normalization used by H3 — plain <c>[0.5, 0.5, 0.5]</c>, not CLIP's statistics.</summary>
    private static readonly float[] NormalizationMean = [0.5f, 0.5f, 0.5f];

    private static readonly float[] NormalizationStd = [0.5f, 0.5f, 0.5f];

    private readonly float _ropeTheta;
    private readonly int[] _mropeSection;
    private readonly float _rmsNormEps;
    private readonly int _imageTokenId;

    private readonly List<LanguageBlock> _blocks = [];
    private Tensor? _embedWeight;
    private Tensor? _embedScale;
    private Qwen3VlVisionEncoder? _vision;
    private Qwen3VlVisionConfig? _visionConfig;

    private int _hiddenSize;
    private int _vocabSize;
    private int _headDim;
    private int _queryHeads;
    private int _kvHeads;
    private int _intermediateSize;
    private long _dequantScratchElements;
    private int _disposed;

    /// <summary>Creates the encoder. The defaults are Qwen3-VL-32B-Instruct's <c>config.json</c> values, which are
    /// not recoverable from the weight header.</summary>
    /// <param name="mropeSection">Per-axis M-RoPE sections (T, H, W); Qwen3-VL uses <c>[24, 20, 20]</c>.</param>
    public MiniMaxH3TextEncoder(float ropeTheta = 5_000_000f, int[]? mropeSection = null, float rmsNormEps = 1e-6f,
        int imageTokenId = Qwen2Tokenizer.ImagePadId)
    {
        _ropeTheta = ropeTheta;
        _mropeSection = mropeSection ?? [24, 20, 20];
        _rmsNormEps = rmsNormEps;
        _imageTokenId = imageTokenId;
    }

    /// <summary>The encoded prompt: conditioning states plus the tag runs the DiT modulates by.</summary>
    public sealed record Result
    {
        /// <summary>Unnormalized last hidden state, <c>[textLen, hiddenSize]</c>, F32. Caller disposes.</summary>
        public required Tensor HiddenStates { get; init; }

        /// <summary>Contiguous per-token modality runs, in the tuple shape <c>MiniMaxH3Pipeline.Generate</c> takes.</summary>
        public required IReadOnlyList<(int Start, int Stop, int Tag)> TagRuns { get; init; }
    }

    /// <summary>Language hidden size (5120 for the 32B tower).</summary>
    public int HiddenSize => _hiddenSize;

    /// <summary>Number of loaded transformer layers (50 — the checkpoint is truncated there).</summary>
    public int NumLayers => _blocks.Count;

    /// <summary>Vision-tower configuration derived from the header, or null when the checkpoint has no <c>visual.*</c>.</summary>
    public Qwen3VlVisionConfig? VisionConfig => _visionConfig;

    /// <summary>Binds the checkpoint under its HuggingFace keys (<c>model.embed_tokens.*</c>,
    /// <c>model.layers.{i}.*</c>, optional <c>visual.*</c>). Nothing is materialized beyond the norms, the embedding
    /// table, and the vision tower; quantized linears stay packed.</summary>
    public void LoadWeights(IReadOnlyDictionary<string, Tensor> weights)
    {
        ArgumentNullException.ThrowIfNull(weights);
        ThrowIfDisposed();

        _embedWeight = weights["model.embed_tokens.weight"];
        // The row scale arrives one of two ways. A checkpoint opened through CheckpointSource has had it folded onto
        // QuantInfo and the companion KEY REMOVED, which is the whole point of folding before conversion; a raw
        // loader dictionary still carries the key. Reading only the key made the folded path look like a checkpoint
        // with a missing scale, and the refusal below then rejected the published int8 build.
        _embedScale = _embedWeight.QuantInfo?.RowScale;
        if (_embedScale is null)
        {
            weights.TryGetValue("model.embed_tokens.weight_scale", out _embedScale);
        }
        if (_embedWeight.Shape.Rank != 2)
            throw new InvalidOperationException($"model.embed_tokens.weight must be rank-2; got {_embedWeight.Shape}.");
        _vocabSize = (int)_embedWeight.Shape[0];
        _hiddenSize = (int)_embedWeight.Shape[1];
        if (_embedWeight.DType == DType.I8 && _embedScale is null)
            throw new InvalidOperationException("int8 model.embed_tokens.weight is missing its 'weight_scale' companion.");
        if (_embedScale is not null && _embedScale.ElementCount != _vocabSize)
            throw new InvalidOperationException(
                $"model.embed_tokens.weight_scale must have one scale per row ({_vocabSize}); got {_embedScale.Shape}.");
        if (_embedWeight.DType != DType.I8)
            _embedWeight = _embedWeight.DType == DType.F32 ? _embedWeight : _embedWeight.CastTo(DType.F32);

        while (weights.ContainsKey($"model.layers.{_blocks.Count}.input_layernorm.weight"))
        {
            LanguageBlock block = new LanguageBlock();
            block.LoadWeights(weights, $"model.layers.{_blocks.Count}");
            _blocks.Add(block);
        }
        if (_blocks.Count == 0)
            throw new InvalidOperationException("No 'model.layers.*' found in the MiniMax-H3 text-encoder checkpoint.");

        long scratchElements = 0;
        foreach (LanguageBlock b in _blocks)
        {
            scratchElements = Math.Max(scratchElements, b.DequantScratchElements);
            TextEncoderTensorHelpers.KeepOffNativeFp8Gemm(b.EnumerateWeights());
        }
        _dequantScratchElements = scratchElements;

        LanguageBlock first = _blocks[0];
        _headDim = (int)first.QueryNorm.ElementCount;
        _queryHeads = first.Query.OutFeatures / _headDim;
        _kvHeads = first.Key.OutFeatures / _headDim;
        _intermediateSize = first.Gate.OutFeatures;
        if (_queryHeads * _headDim != first.Query.OutFeatures || _kvHeads * _headDim != first.Key.OutFeatures)
            throw new InvalidOperationException(
                $"Attention projections are not a multiple of head_dim {_headDim} (q={first.Query.OutFeatures}, k={first.Key.OutFeatures}).");
        if (_queryHeads % _kvHeads != 0)
        {
            throw new InvalidOperationException(
                $"Query heads ({_queryHeads}) must be a multiple of KV heads ({_kvHeads}) for grouped-query attention.");
        }

        LoadVisionTower(weights);
        Logs.Verbose($"MiniMaxH3TextEncoder loaded: {_blocks.Count} layers, hidden={_hiddenSize}, " +
            $"heads={_queryHeads}/{_kvHeads}x{_headDim}, mlp={_intermediateSize}, vision={(_vision is not null ? "yes" : "no")}");
    }

    /// <summary>Merged vision tokens an image of this size expands to. Callers must reserve exactly this many in the
    /// presentation before the tower runs, so the block size has to be predictable from the dimensions alone.</summary>
    public int VisionTokenCount(int height, int width)
    {
        if (_visionConfig is null)
        {
            throw new InvalidOperationException("The checkpoint has no 'visual.*' tower, so it encodes no images.");
        }
        return VisionTokenCount(_visionConfig, height, width);
    }

    /// <summary>The same count for a given tower configuration, with no weights loaded — what a pre-flight that sizes
    /// the presentation ahead of the encoder needs.</summary>
    public static int VisionTokenCount(Qwen3VlVisionConfig visionConfig, int height, int width)
    {
        ArgumentNullException.ThrowIfNull(visionConfig);
        Qwen3VlImageProcessor processor = new Qwen3VlImageProcessor(visionConfig, MinPixels, MaxPixels,
            imageMean: NormalizationMean, imageStd: NormalizationStd);
        (int dstH, int dstW) = processor.SmartResize(height, width);
        return MiniMaxH3TextEncoding.MergedTokenCount(dstH / visionConfig.PatchSize, dstW / visionConfig.PatchSize,
            visionConfig.SpatialMergeSize);
    }

    /// <summary>Tokenizes <paramref name="prompt"/> with H3's presentation rules and encodes it.</summary>
    public Result Encode(IBackend backend, Qwen2Tokenizer tokenizer, string prompt,
        IReadOnlyList<MiniMaxH3TextEncoding.Condition>? conditions = null, IReadOnlyList<Tensor>? referenceImages = null)
    {
        ArgumentNullException.ThrowIfNull(tokenizer);
        return Encode(backend, MiniMaxH3TextEncoding.Build(tokenizer, prompt, conditions), referenceImages);
    }

    /// <summary>Encodes an already-built presentation. <paramref name="referenceImages"/> carries one entry per spliced
    /// vision block in sequence order: an RGB <c>[3, H, W]</c> still, or a <c>[T, 3, H, W]</c> frame stack filling the
    /// temporal patch. Both are in <c>[0, 1]</c> and expand to the same token count at equal resolution.</summary>
    /// <param name="cancel">Checked before the vision tower and before each language layer.</param>
    public Result Encode(IBackend backend, MiniMaxH3TextEncoding.Encoded presentation,
        IReadOnlyList<Tensor>? referenceImages = null, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(presentation);
        IReadOnlyList<(int Start, int Stop, int Tag)> runs = ToTupleRuns(presentation.TagRuns);
        Tensor states = EncodeCore(backend, presentation.TokenIds, null, presentation, referenceImages, cancel);
        return new Result { HiddenStates = states, TagRuns = runs };
    }

    /// <summary>Encode independent, unweighted text labels in one pass over the Qwen weights. Each
    /// sequence starts at position zero. Causal attention keeps the right padding invisible. Returns
    /// the real rows concatenated in label order, with shape [sum of token counts, hidden size].</summary>
    internal Tensor EncodeLabels(IBackend backend, IReadOnlyList<int[]> labels, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(labels);
        cancel.ThrowIfCancellationRequested();
        if (labels.Count is < 1 or > 16)
            throw new ArgumentException("An H3 label batch holds one to sixteen sequences.", nameof(labels));
        int[][] items = labels.ToArray();
        int[] lengths = new int[items.Length];
        for (int i = 0; i < items.Length; i++)
        {
            if (items[i] is not { Length: > 0 } || items[i].Contains(_imageTokenId))
                throw new ArgumentException("Each label needs at least one text token and no image placeholders.", nameof(labels));
            lengths[i] = items[i].Length;
        }
        int width = lengths.Max();
        int[] ids = new int[checked(width * lengths.Length)];
        for (int i = 0; i < items.Length; i++)
        {
            items[i].CopyTo(ids, i * width);
            ids.AsSpan(i * width + lengths[i], width - lengths[i]).Fill(items[i][^1]);
        }
        return EncodeCore(backend, ids, lengths, null, null, cancel);
    }

    private Tensor EncodeCore(IBackend backend, int[] tokenIds, int[]? lengths, MiniMaxH3TextEncoding.Encoded? presentation,
        IReadOnlyList<Tensor>? referenceImages, CancellationToken cancel)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ThrowIfDisposed();
        cancel.ThrowIfCancellationRequested();
        if (_embedWeight is null)
            throw new InvalidOperationException("MiniMaxH3TextEncoder.LoadWeights must run before Encode.");

        int batch = lengths?.Length ?? 1;
        int seqLen = tokenIds.Length / batch;
        Tensor hidden = LookupEmbeddings(tokenIds);
        VisionResult[] visionOut;
        try
        {
            visionOut = presentation is null ? [] : RunVisionTower(backend, presentation, referenceImages);
        }
        catch
        {
            hidden.Dispose();
            throw;
        }
        Tensor? dequantScratch = null;
        Tensor? ropeCos = null;
        Tensor? ropeSin = null;
        try
        {
            // One buffer for every quantized linear in the tower, instead of a host allocation per projection per layer.
            dequantScratch = _dequantScratchElements > 0 ? Nvfp4Linear.CreateDequantScratch(_dequantScratchElements)
                : null;
            bool[] visualMask = new bool[seqLen];
            for (int s = 0; s < seqLen; s++) visualMask[s] = tokenIds[s] == _imageTokenId;
            if (visionOut.Length > 0) SpliceVisionTokens(hidden, visionOut, visualMask, seqLen);

            // One full-width table pair per encode, copied to the backend once and shared by every layer.
            (Tensor hostCos, Tensor hostSin) = BuildRopeTables(batch == 1 ? tokenIds : tokenIds[..seqLen], _imageTokenId, ImageGrids(visionOut),
                _headDim, _ropeTheta, _mropeSection);
            try
            {
                ropeCos = TextEncoderTensorHelpers.MakeResidentCopy(backend, hostCos);
            }
            catch
            {
                hostSin.Dispose();
                throw;
            }
            ropeSin = TextEncoderTensorHelpers.MakeResidentCopy(backend, hostSin);
            if (batch > 1)
            {
                // Rank-two tables broadcast the same zero-based positions across the batch.
                TensorShape shared = new TensorShape(seqLen, _headDim);
                ropeCos = ropeCos.IntoShape(shared);
                ropeSin = ropeSin.IntoShape(shared);
            }

            for (int i = 0; i < _blocks.Count; i++)
            {
                cancel.ThrowIfCancellationRequested();
                Tensor next = _blocks[i].Forward(backend, hidden, ropeCos, ropeSin, seqLen, this, dequantScratch);
                hidden.Dispose();
                hidden = next;
                if (visionOut.Length > 0 && i < visionOut[0].Output.DeepstackFeatures.Length)
                    InjectDeepstack(hidden, visionOut, visualMask, seqLen, i);
            }

            Tensor states = new Tensor(new TensorShape(lengths?.Sum() ?? seqLen, _hiddenSize), DType.F32);
            try
            {
                long stride = (long)seqLen * _hiddenSize;
                long offset = 0;
                for (int i = 0; i < batch; i++)
                {
                    long count = (long)(lengths?[i] ?? seqLen) * _hiddenSize;
                    long bytes = count * sizeof(float);
                    Buffer.MemoryCopy((float*)hidden.DataPointer + i * stride, (float*)states.DataPointer + offset, bytes, bytes);
                    offset += count;
                }
                // SwarmUI's CondScale: encode at weight 1, then scale each token's row, right-aligned
                // (SwarmText.py:256-271). Right-alignment is exactly right here because MiniMaxH3TextEncoding appends
                // the user prompt LAST — every condition label and vision block precedes it — so the weights land on
                // the prompt's own rows and the conditioning ahead of them is left at 1.
                if (presentation?.PromptWeights is float[] promptWeights
                    && Prompting.CondTokenWeights.ScaleRightAligned(backend, states, promptWeights) is Tensor scaled)
                {
                    states.Dispose();
                    states = scaled;
                }
                return states;
            }
            catch
            {
                // A fault while the copy materializes or the CondScale runs must not leave the copy (or its scaled
                // replacement, should anything after the swap throw) behind.
                states.Dispose();
                throw;
            }
        }
        finally
        {
            dequantScratch?.Dispose();
            ropeCos?.Dispose();
            ropeSin?.Dispose();
            hidden.Dispose();
            foreach (VisionResult vr in visionOut)
            {
                vr.Output.MergedTokens.Dispose();
                foreach (Tensor d in vr.Output.DeepstackFeatures) d.Dispose();
            }
        }
    }

    /// <summary>Enumerates the resident weight tensors for GPU preloading.</summary>
    public IEnumerable<Tensor> EnumerateWeights()
    {
        if (_embedWeight is not null) yield return _embedWeight;
        foreach (LanguageBlock block in _blocks)
            foreach (Tensor w in block.EnumerateWeights())
                yield return w;
        if (_vision is not null)
            foreach (Tensor w in _vision.EnumerateWeights())
                yield return w;
    }

    /// <summary>The weights an encode reads on the device, for a preload: the language blocks, and the vision tower when
    /// <paramref name="vision"/> is set. The embedding table is left out: <see cref="LookupEmbeddings"/> gathers its rows on
    /// the host and no device op reads it, so making it resident only moved the whole table (3.1 GB at F32) across the bus
    /// and held that much device memory through the encode. A text-only encode never runs the vision tower.</summary>
    public IEnumerable<Tensor> EnumerateDeviceWeights(bool vision)
    {
        foreach (LanguageBlock block in _blocks)
            foreach (Tensor w in block.EnumerateWeights())
                yield return w;
        if (vision && _vision is not null)
            foreach (Tensor w in _vision.EnumerateWeights())
                yield return w;
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        foreach (LanguageBlock block in _blocks) block.Dispose();
        _blocks.Clear();
        _vision?.Dispose();
        _vision = null;
        _embedWeight = null;
        _embedScale = null;
    }

    private void LoadVisionTower(IReadOnlyDictionary<string, Tensor> weights)
    {
        if (!weights.TryGetValue("visual.merger.linear_fc2.weight", out Tensor? mergerOut)) return;

        int depth = 0;
        while (weights.ContainsKey($"visual.blocks.{depth}.norm1.weight")) depth++;
        int deepstack = 0;
        while (weights.ContainsKey($"visual.deepstack_merger_list.{deepstack}.norm.weight")) deepstack++;
        Tensor patchProj = weights["visual.patch_embed.proj.weight"];
        Qwen3VlVisionConfig baseConfig = Qwen3VlVisionConfig.Qwen3Vl8B;
        if (deepstack != baseConfig.DeepstackVisualIndexes.Length)
            throw new InvalidOperationException(
                $"Vision tower has {deepstack} deepstack mergers; the known Qwen3-VL tap layout has " +
                $"{baseConfig.DeepstackVisualIndexes.Length}.");

        int hiddenSize = (int)weights["visual.patch_embed.proj.bias"].ElementCount;
        _visionConfig = baseConfig with
        {
            Depth = depth,
            HiddenSize = hiddenSize,
            IntermediateSize = (int)weights["visual.blocks.0.mlp.linear_fc1.bias"].ElementCount,
            InChannels = PatchEmbedInChannels(patchProj, hiddenSize),
            TemporalPatchSize = (int)patchProj.Shape[patchProj.Shape.Rank - 3],
            PatchSize = (int)patchProj.Shape[patchProj.Shape.Rank - 1],
            NumPositionEmbeddings = (int)weights["visual.pos_embed.weight"].Shape[0],
            OutHiddenSize = (int)mergerOut.Shape[0],
        };

        Dictionary<string, Tensor> visual = new Dictionary<string, Tensor>();
        foreach (KeyValuePair<string, Tensor> kvp in weights)
            if (kvp.Key.StartsWith("visual.", StringComparison.Ordinal))
                visual[kvp.Key["visual.".Length..]] = kvp.Value;

        _vision = new Qwen3VlVisionEncoder(_visionConfig);
        _vision.LoadWeights(visual);
    }

    /// <summary>The patch embedding's input channel count, read from the weight's size rather than its rank. The
    /// tensor is logically <c>[hidden, inChannels, t, h, w]</c>, but GGUF cannot express rank 5 — ggml caps a tensor
    /// at <c>GGML_MAX_DIMS = 4</c> — so a GGUF build delivers the same bytes labelled <c>[hidden·inChannels, t, h, w]</c>.
    /// Dividing the element count by everything that is unambiguous gets the same answer from either label, where
    /// reading <c>Shape[1]</c> would silently return the temporal patch size for one of them.</summary>
    internal static int PatchEmbedInChannels(Tensor patchProj, int hiddenSize)
    {
        TensorShape shape = patchProj.Shape;
        if (shape.Rank is not (4 or 5))
            throw new InvalidOperationException(
                $"Vision patch embedding has rank {shape.Rank}; expected [hidden, inChannels, t, h, w] or the "
                + "rank-4 form a GGUF build folds it into.");
        long tail = shape[shape.Rank - 3] * shape[shape.Rank - 2] * shape[shape.Rank - 1];
        long divisor = checked(hiddenSize * tail);
        if (divisor <= 0 || patchProj.ElementCount % divisor != 0)
            throw new InvalidOperationException(
                $"Vision patch embedding {shape} does not divide into {hiddenSize} output channels; the weight and "
                + "its bias disagree about the tower's hidden size.");
        return (int)(patchProj.ElementCount / divisor);
    }

    private VisionResult[] RunVisionTower(IBackend backend,
        MiniMaxH3TextEncoding.Encoded presentation, IReadOnlyList<Tensor>? referenceImages)
    {
        int blockCount = presentation.VisionBlockTokenCounts.Count;
        int imageCount = referenceImages?.Count ?? 0;
        if (imageCount == 0 && blockCount == 0) return [];
        if (imageCount != blockCount)
            throw new ArgumentException(
                $"Presentation splices {blockCount} vision blocks but {imageCount} images were supplied.",
                nameof(referenceImages));
        if (_vision is null)
            throw new InvalidOperationException("The checkpoint has no 'visual.*' tower, so vision conditions cannot be encoded.");

        Qwen3VlImageProcessor processor = new Qwen3VlImageProcessor(_visionConfig!, MinPixels, MaxPixels,
            imageMean: NormalizationMean, imageStd: NormalizationStd);
        VisionResult[] outputs = new VisionResult[imageCount];
        int done = 0;
        try
        {
            for (int i = 0; i < imageCount; i++)
            {
                Tensor input = referenceImages![i];
                (Tensor pix, int gt, int gh, int gw) = input.Shape.Rank == 4 ? processor.Preprocess(FrameViews(input))
                    : processor.Preprocess(input);
                // ImageGrids gives every block a temporal extent of 1; the processor's frame-count check guarantees it.
                System.Diagnostics.Debug.Assert(gt == 1, $"Vision block {i} preprocessed to {gt} temporal patches; M-RoPE assumes 1.");
                try
                {
                    outputs[i] = new VisionResult(_vision.Forward(backend, pix, gt, gh, gw), gh, gw);
                    done = i + 1;
                }
                finally
                {
                    pix.Dispose();
                }
                if (outputs[i].Output.NumMergedTokens != presentation.VisionBlockTokenCounts[i])
                    throw new InvalidOperationException(
                        $"Vision block {i} expands to {outputs[i].Output.NumMergedTokens} tokens but the presentation " +
                        $"reserved {presentation.VisionBlockTokenCounts[i]}.");
            }
            return outputs;
        }
        catch
        {
            // A fault or cancel in a later block leaves the earlier blocks' outputs to release here.
            for (int i = 0; i < done; i++)
            {
                DisposeVision(outputs[i]);
            }
            throw;
        }
    }

    private static void DisposeVision(VisionResult result)
    {
        result.Output.MergedTokens.Dispose();
        foreach (Tensor d in result.Output.DeepstackFeatures) d?.Dispose();
    }

    /// <summary>Borrowed per-frame <c>[3, H, W]</c> views into a <c>[T, 3, H, W]</c> stack. The views own no memory and
    /// never outlive the caller's loop iteration, which is what keeps the stack itself rooted.</summary>
    private static Tensor[] FrameViews(Tensor frames)
    {
        if (frames.Shape[1] != 3)
            throw new ArgumentException($"Expected a frame stack [T, 3, H, W], got {frames.Shape}.", nameof(frames));
        if (frames.DType != DType.F32)
            throw new ArgumentException($"Frame stacks must be F32, got {frames.DType}.", nameof(frames));
        int count = (int)frames.Shape[0];
        TensorShape frameShape = new TensorShape(3, frames.Shape[2], frames.Shape[3]);
        long stride = frameShape.ElementCount;
        float* start = (float*)frames.DataPointer;
        Tensor[] views = new Tensor[count];
        for (int i = 0; i < count; i++)
            views[i] = new Tensor(start + i * stride, frameShape, frames.DType, frames.Device);
        return views;
    }

    /// <summary>Looks up <c>[1, seqLen, hidden]</c> F32 embeddings, dequantizing only the rows actually referenced
    /// when the table is int8 (the full table is 3.1 GB at F32).</summary>
    private Tensor LookupEmbeddings(int[] tokenIds)
    {
        int seqLen = tokenIds.Length;
        Tensor output = new Tensor(new TensorShape(1, seqLen, _hiddenSize), DType.F32);
        try
        {
            float* dst = (float*)output.DataPointer;
            int hidden = _hiddenSize;

            for (int s = 0; s < seqLen; s++)
            {
                int id = tokenIds[s];
                if ((uint)id >= (uint)_vocabSize)
                    throw new ArgumentOutOfRangeException(nameof(tokenIds), $"Token id {id} out of vocab ({_vocabSize}).");
                float* row = dst + (long)s * hidden;
                if (_embedWeight!.DType == DType.I8)
                {
                    sbyte* src = (sbyte*)_embedWeight.DataPointer + (long)id * hidden;
                    float scale = ((float*)_embedScale!.DataPointer)[id];
                    for (int h = 0; h < hidden; h++) row[h] = src[h] * scale;
                }
                else
                {
                    float* src = (float*)_embedWeight.DataPointer + (long)id * hidden;
                    Buffer.MemoryCopy(src, row, hidden * sizeof(float), hidden * sizeof(float));
                }
            }
            return output;
        }
        catch
        {
            // A fault while the output materializes or fills, or an id out of vocab, must not leave it behind.
            output.Dispose();
            throw;
        }
    }

    private static void SpliceVisionTokens(Tensor embeds, VisionResult[] visionOut, bool[] visualMask, int seqLen)
    {
        int hidden = (int)embeds.Shape[2];
        float* ep = (float*)embeds.DataPointer;
        int img = 0, within = 0;
        for (int s = 0; s < seqLen; s++)
        {
            if (!visualMask[s]) continue;
            while (img < visionOut.Length && within >= visionOut[img].Output.NumMergedTokens) { img++; within = 0; }
            if (img >= visionOut.Length)
                throw new InvalidOperationException("More image placeholders than merged vision tokens.");
            float* src = (float*)visionOut[img].Output.MergedTokens.DataPointer + (long)within * hidden;
            Buffer.MemoryCopy(src, ep + (long)s * hidden, (long)hidden * sizeof(float), (long)hidden * sizeof(float));
            within++;
        }
    }

    private void InjectDeepstack(Tensor hidden, VisionResult[] visionOut, bool[] visualMask, int seqLen, int layer)
    {
        float* hp = (float*)hidden.DataPointer;
        int img = 0, within = 0;
        for (int s = 0; s < seqLen; s++)
        {
            if (!visualMask[s]) continue;
            while (img < visionOut.Length && within >= visionOut[img].Output.NumMergedTokens) { img++; within = 0; }
            float* src = (float*)visionOut[img].Output.DeepstackFeatures[layer].DataPointer + (long)within * _hiddenSize;
            float* dst = hp + (long)s * _hiddenSize;
            for (int d = 0; d < _hiddenSize; d++) dst[d] += src[d];
            within++;
        }
    }

    /// <summary>The merged grid of each vision block, in sequence order. Its temporal extent is 1: a still preprocesses
    /// to <c>gt = 1</c>, and <see cref="Qwen3VlImageProcessor"/> refuses a frame stack that is not exactly one temporal
    /// patch, so a stack is <c>gt = 1</c> too (asserted in <see cref="RunVisionTower"/>).</summary>
    private MRopeImageGrid[] ImageGrids(VisionResult[] visionOut)
    {
        int merge = _visionConfig?.SpatialMergeSize ?? 2;
        MRopeImageGrid[] grids = new MRopeImageGrid[visionOut.Length];
        for (int i = 0; i < visionOut.Length; i++)
            grids[i] = new MRopeImageGrid(1, visionOut[i].GridH / merge, visionOut[i].GridW / merge);
        return grids;
    }

    /// <summary>Qwen3-VL's interleaved M-RoPE as host F32 rotate-half tables <c>[1, seqLen, headDim]</c> (caller owns):
    /// HF <c>get_rope_index</c> positions (<see cref="MRopePositions"/>; text advances all three axes together, an image
    /// run takes <c>(base, base + row, base + col)</c> and the base then advances by <c>max(rows, cols)</c>), and
    /// frequency pair <c>j</c> reads axis <c>j % 3</c> inside the interleaved region and the temporal axis beyond it
    /// (<see cref="MRopePairAxes"/>).</summary>
    internal static (Tensor Cos, Tensor Sin) BuildRopeTables(int[] tokenIds, int imageTokenId,
        ReadOnlySpan<MRopeImageGrid> grids, int headDim, float ropeTheta, int[] mropeSection)
    {
        int seqLen = tokenIds.Length;
        int half = headDim / 2;
        int[] positions = MRopePositions.Build(tokenIds, imageTokenId, grids, out _);
        byte[] pairAxes = MRopePairAxes.Build(mropeSection, half, MRopeLayout.Interleaved);
        double[] invFreq = new double[half];
        for (int j = 0; j < half; j++)
            invFreq[j] = 1.0 / Math.Pow(ropeTheta, (double)(2 * j) / headDim);
        return MRopeTable.BuildTensors(positions, seqLen, 0, seqLen, invFreq, 1.0, pairAxes, headDim, headDim);
    }

    private static IReadOnlyList<(int Start, int Stop, int Tag)> ToTupleRuns(
        IReadOnlyList<MiniMaxH3TextEncoding.TagRun> runs)
    {
        (int, int, int)[] result = new (int, int, int)[runs.Count];
        for (int i = 0; i < runs.Count; i++) result[i] = (runs[i].Start, runs[i].Stop, runs[i].Tag);
        return result;
    }

    private void ThrowIfDisposed() => ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);

    /// <summary>One vision block's tower output plus the patch grid its M-RoPE positions need.</summary>
    private readonly record struct VisionResult(Qwen3VlVisionEncoder.VisionOutput Output, int GridH, int GridW);

    /// <summary>One decoder layer: RMSNorm → GQA attention with per-head Q/K RMSNorm and M-RoPE → residual →
    /// RMSNorm → SwiGLU → residual. Mirrors the Llama/Qwen block in <see cref="LlamaStyleEncoder"/>; it is a
    /// separate implementation only because every projection here may be nvfp4-packed and is therefore
    /// dequantized inside the forward rather than held dense.</summary>
    private sealed class LanguageBlock : IDisposable
    {
        private Tensor? _inputNorm;
        private Tensor? _postAttnNorm;
        private Tensor? _queryNorm;
        private Tensor? _keyNorm;
        private Nvfp4Linear? _query;
        private Nvfp4Linear? _key;
        private Nvfp4Linear? _value;
        private Nvfp4Linear? _out;
        private Nvfp4Linear? _gate;
        private Nvfp4Linear? _up;
        private Nvfp4Linear? _down;

        public Nvfp4Linear Query => _query!;

        public Nvfp4Linear Key => _key!;

        public Nvfp4Linear Gate => _gate!;

        public Tensor QueryNorm => _queryNorm!;

        /// <summary>Widest dequant slice any of this block's linears needs.</summary>
        public long DequantScratchElements
        {
            get
            {
                long max = 0;
                foreach (Nvfp4Linear linear in Linears())
                    max = Math.Max(max, linear.DequantScratchElements);
                return max;
            }
        }

        public void LoadWeights(IReadOnlyDictionary<string, Tensor> weights, string prefix)
        {
            _inputNorm = TensorCasts.EnsureF32(weights[$"{prefix}.input_layernorm.weight"]);
            _postAttnNorm = TensorCasts.EnsureF32(weights[$"{prefix}.post_attention_layernorm.weight"]);
            _queryNorm = TensorCasts.EnsureF32(weights[$"{prefix}.self_attn.q_norm.weight"]);
            _keyNorm = TensorCasts.EnsureF32(weights[$"{prefix}.self_attn.k_norm.weight"]);
            _query = Nvfp4Linear.Load(weights, $"{prefix}.self_attn.q_proj");
            _key = Nvfp4Linear.Load(weights, $"{prefix}.self_attn.k_proj");
            _value = Nvfp4Linear.Load(weights, $"{prefix}.self_attn.v_proj");
            _out = Nvfp4Linear.Load(weights, $"{prefix}.self_attn.o_proj");
            _gate = Nvfp4Linear.Load(weights, $"{prefix}.mlp.gate_proj");
            _up = Nvfp4Linear.Load(weights, $"{prefix}.mlp.up_proj");
            _down = Nvfp4Linear.Load(weights, $"{prefix}.mlp.down_proj");
        }

        public IEnumerable<Tensor> EnumerateWeights()
        {
            if (_inputNorm is not null) yield return _inputNorm;
            if (_postAttnNorm is not null) yield return _postAttnNorm;
            if (_queryNorm is not null) yield return _queryNorm;
            if (_keyNorm is not null) yield return _keyNorm;
            foreach (Nvfp4Linear linear in Linears())
                foreach (Tensor t in linear.EnumerateWeights())
                    yield return t;
        }

        public Tensor Forward(IBackend backend, Tensor hidden, Tensor ropeCos, Tensor ropeSin,
            int seqLen, MiniMaxH3TextEncoder owner, Tensor? dequantScratch)
        {
            // Rounding compounds across the language blocks before the conditioning reaches the denoiser.
            using F32ProjectionScope projections = new(backend);
            int hiddenSize = owner._hiddenSize;
            int queryHeads = owner._queryHeads;
            int kvHeads = owner._kvHeads;
            int headDim = owner._headDim;
            // The projection kernels take one flattened row stream. Restore separate batch
            // lanes for RoPE and causal attention so labels never share a prefix.
            int rows = (int)hidden.Shape[1];
            int batch = rows / seqLen;
            TensorShape hiddenShape = new TensorShape(1, rows, hiddenSize);
            TensorShape queryShape = new TensorShape(1, rows, queryHeads * headDim);
            TensorShape kvShape = new TensorShape(1, rows, kvHeads * headDim);
            TensorShape queryHeadShape = new TensorShape(batch, queryHeads, seqLen, headDim);
            TensorShape kvHeadShape = new TensorShape(batch, kvHeads, seqLen, headDim);

            // Each temporary is released where it always was; a slot is cleared at that point, so a fault anywhere in the layer
            // releases exactly the temporaries still held (the catch below) and none twice. The success path is unchanged.
            Tensor? preAttn = null, qFlat = null, kFlat = null, vFlat = null, qMh = null, kMh = null, vMh = null;
            Tensor? qNormed = null, kNormed = null, attnOut = null, attnFlat = null, attnProj = null, afterAttn = null;
            Tensor? preMlp = null, gate = null, up = null, activated = null, gated = null, mlpOut = null, result = null;
            try
            {
                preAttn = new Tensor(hiddenShape, DType.F32);
                backend.RmsNorm(preAttn, hidden, _inputNorm!, owner._rmsNormEps);

                qFlat = new Tensor(queryShape, DType.F32);
                kFlat = new Tensor(kvShape, DType.F32);
                vFlat = new Tensor(kvShape, DType.F32);
                _query!.Forward(backend, qFlat, preAttn, dequantScratch);
                _key!.Forward(backend, kFlat, preAttn, dequantScratch);
                _value!.Forward(backend, vFlat, preAttn, dequantScratch);
                preAttn.Dispose();
                preAttn = null;

                qMh = new Tensor(queryHeadShape, DType.F32);
                kMh = new Tensor(kvHeadShape, DType.F32);
                vMh = new Tensor(kvHeadShape, DType.F32);
                backend.Permute0213(qMh, qFlat, seqLen, queryHeads, headDim);
                backend.Permute0213(kMh, kFlat, seqLen, kvHeads, headDim);
                backend.Permute0213(vMh, vFlat, seqLen, kvHeads, headDim);
                qFlat.Dispose();
                qFlat = null;
                kFlat.Dispose();
                kFlat = null;
                vFlat.Dispose();
                vFlat = null;

                qNormed = new Tensor(queryHeadShape, DType.F32);
                kNormed = new Tensor(kvHeadShape, DType.F32);
                backend.RmsNorm(qNormed, qMh, _queryNorm!, owner._rmsNormEps);
                backend.RmsNorm(kNormed, kMh, _keyNorm!, owner._rmsNormEps);
                qMh.Dispose();
                kMh.Dispose();
                qMh = qNormed;
                kMh = kNormed;
                qNormed = null;
                kNormed = null;

                backend.Rotary(RotaryCall.HeadMajor(qMh, ropeCos, ropeSin, RotaryPairing.RotateHalf, RopeTableLayout.RotateHalf, headDim));
                backend.Rotary(RotaryCall.HeadMajor(kMh, ropeCos, ropeSin, RotaryPairing.RotateHalf, RopeTableLayout.RotateHalf, headDim));

                attnOut = new Tensor(queryHeadShape, DType.F32);
                // Causal grouped-query attention: K and V keep their kvHeads, no score mask is built.
                backend.FlashAttention(attnOut, qMh, kMh, vMh, seqLen, queryHeads / kvHeads, causal: true,
                    qOffset: 0, scale: 1.0f / MathF.Sqrt(headDim));
                qMh.Dispose();
                qMh = null;
                kMh.Dispose();
                kMh = null;
                vMh.Dispose();
                vMh = null;

                attnFlat = new Tensor(queryShape, DType.F32);
                // permute(0,2,1,3) is its own inverse with the sequence and head arguments swapped.
                backend.Permute0213(attnFlat, attnOut, queryHeads, seqLen, headDim);
                attnOut.Dispose();
                attnOut = null;

                attnProj = new Tensor(hiddenShape, DType.F32);
                _out!.Forward(backend, attnProj, attnFlat, dequantScratch);
                attnFlat.Dispose();
                attnFlat = null;

                afterAttn = new Tensor(hiddenShape, DType.F32);
                backend.Add(afterAttn, hidden, attnProj);
                attnProj.Dispose();
                attnProj = null;

                preMlp = new Tensor(hiddenShape, DType.F32);
                backend.RmsNorm(preMlp, afterAttn, _postAttnNorm!, owner._rmsNormEps);

                TensorShape mlpShape = new TensorShape(1, rows, owner._intermediateSize);
                gate = new Tensor(mlpShape, DType.F32);
                up = new Tensor(mlpShape, DType.F32);
                _gate!.Forward(backend, gate, preMlp, dequantScratch);
                _up!.Forward(backend, up, preMlp, dequantScratch);
                preMlp.Dispose();
                preMlp = null;

                activated = new Tensor(mlpShape, DType.F32);
                backend.Silu(activated, gate);
                gate.Dispose();
                gate = null;
                gated = new Tensor(mlpShape, DType.F32);
                backend.Mul(gated, activated, up);
                activated.Dispose();
                activated = null;
                up.Dispose();
                up = null;

                mlpOut = new Tensor(hiddenShape, DType.F32);
                _down!.Forward(backend, mlpOut, gated, dequantScratch);
                gated.Dispose();
                gated = null;

                result = new Tensor(hiddenShape, DType.F32);
                backend.Add(result, afterAttn, mlpOut);
                afterAttn.Dispose();
                afterAttn = null;
                mlpOut.Dispose();
                mlpOut = null;
                return result;
            }
            catch
            {
                preAttn?.Dispose();
                qFlat?.Dispose();
                kFlat?.Dispose();
                vFlat?.Dispose();
                qMh?.Dispose();
                kMh?.Dispose();
                vMh?.Dispose();
                qNormed?.Dispose();
                kNormed?.Dispose();
                attnOut?.Dispose();
                attnFlat?.Dispose();
                attnProj?.Dispose();
                afterAttn?.Dispose();
                preMlp?.Dispose();
                gate?.Dispose();
                up?.Dispose();
                activated?.Dispose();
                gated?.Dispose();
                mlpOut?.Dispose();
                result?.Dispose();
                throw;
            }
        }

        public void Dispose()
        {
            foreach (Nvfp4Linear linear in Linears()) linear.Dispose();
            _query = _key = _value = _out = _gate = _up = _down = null;
        }

        private IEnumerable<Nvfp4Linear> Linears()
        {
            if (_query is not null) yield return _query;
            if (_key is not null) yield return _key;
            if (_value is not null) yield return _value;
            if (_out is not null) yield return _out;
            if (_gate is not null) yield return _gate;
            if (_up is not null) yield return _up;
            if (_down is not null) yield return _down;
        }
    }
}
