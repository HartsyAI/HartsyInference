using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Memory.Vram.Streaming;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;
using HartsyInference.Diffusion.Utilities;
using HartsyInference.ModelAssets.CheckpointConverters;

namespace HartsyInference.Diffusion.Models.Denoisers;

/// <summary>Flux.2 Diffusion Transformer (Klein 4B / Klein 9B / Dev). Distinct from <see cref="FluxTransformer"/>: LayerNorm for stream norms, top-level shared modulation projections (one Linear per stream type, output reused across all blocks), 4-axis RoPE with theta=2000, parallel single-stream block (fused QKV+MLP), SwiGLU MLP in both block types. Reference: <c>diffusers.transformer_flux2.Flux2Transformer2DModel</c>.</summary>
public sealed unsafe class Flux2Transformer : IDisposable, IStreamableDenoiser
{
    private readonly Flux2Config _config;
    private readonly Flux2DoubleBlock[] _doubleBlocks;
    private readonly Flux2SingleBlock[] _singleBlocks;
    private readonly FluxRope _rope;

    // Shared modulation projections (top-level — one set per stream type, reused across all blocks)
    private readonly AdaLNModulation _doubleModImg;   // 6 params: shift/scale/gate × {msa, mlp}
    private readonly AdaLNModulation _doubleModTxt;   // 6 params
    private readonly AdaLNModulation _singleMod;      // 3 params: shift, scale, gate

    // Input projections (no bias for Flux.2)
    private Tensor? _xEmbedWeight;
    private Tensor? _contextEmbedWeight;

    // Time-only MLP (Klein) or time + guidance MLPs (Dev)
    private Tensor? _timestepLinear1Weight;
    private Tensor? _timestepLinear2Weight;
    private Tensor? _guidanceLinear1Weight;
    private Tensor? _guidanceLinear2Weight;

    // Final layer: AdaLN-Continuous (shift, scale only — no gate) + proj_out
    private Tensor? _normOutLinearWeight;
    private Tensor? _projOutWeight;

    // Iris-Z modality embedding as an owned F32 Linear weight [hidden, modalities], read through one-hot selectors so the
    // backend scales it exactly as it scales the input embedders; the zero row leaves the stream's own scale at 1.
    private Tensor? _modalityWeight;
    private Tensor[]? _modalitySelectors;
    private Tensor? _zeroRow;

    // The multi-grid layout the segment layouts and rope tables were last built for. EnsureRope's own signatures are
    // never this value: its text length would have to reach 2^31.
    private const long GridRopeSignature = long.MinValue + 1;
    private TokenSegmentLayout? _gridImageLayout;
    private TokenSegmentLayout? _gridJointLayout;
    private int _gridTextLength;
    private int _gridHeight;
    private int _gridWidth;
    private float[] _gridTimes = [];

    /// <summary>True when this instance runs the audited F16 block loop (numerics.ditF16) with the exact
    /// <see cref="ChromaF16.ResidualDamp"/> residual damp — every branch input passes a no-affine LayerNorm
    /// and the final AdaLN-continuous norm cancels the factor before proj_out (the Chroma/Flux.1 recipe).</summary>
    private bool _f16Mode;

    /// <summary>Whether the block loop runs in F16, fixed when the weights were loaded; false before that.</summary>
    public bool F16BlockLoop => _f16Mode;

    // True when any loaded weight is block-quantized (GGUF Q4_K/... or nvfp4) — the transient-dequant regime
    // that decides the step-graph default (see StepGraphEnabled).
    private bool _hasQuantizedWeights;

    // Rope-table signature: Precompute rebuilds host trig tables AND re-uploads the GPU cos/sin tables —
    // positions only change with resolution / text length.
    private long _ropeSig = long.MinValue;

    // The exact key of the reference-edit rope tables (see EnsureReferenceRope), valid only while _ropeSig is ReferenceRopeSignature.
    private const long ReferenceRopeSignature = long.MinValue + 2;
    private int _refTextLength;
    private int _refHeight;
    private int _refWidth;
    private float[] _refTimes = [];

    private int _disposed;

    public Flux2Transformer(Flux2Config config)
    {
        _config = config;

        int mlpInner = (int)(config.HiddenSize * config.MlpRatio);

        _doubleBlocks = new Flux2DoubleBlock[config.Depth];
        for (int i = 0; i < config.Depth; i++)
        {
            _doubleBlocks[i] = new Flux2DoubleBlock(
                config.HiddenSize, config.NumHeads, mlpInner,
                config.QkvBias, config.QkNormEps, config.LayerNormEps);
        }

        _singleBlocks = new Flux2SingleBlock[config.DepthSingleBlocks];
        for (int i = 0; i < config.DepthSingleBlocks; i++)
        {
            _singleBlocks[i] = new Flux2SingleBlock(
                config.HiddenSize, config.NumHeads, mlpInner,
                config.QkvBias, config.QkNormEps, config.LayerNormEps);
        }

        _rope = new FluxRope(config.AxesDim, config.Theta);

        _doubleModImg = new AdaLNModulation(config.HiddenSize, 6);
        _doubleModTxt = new AdaLNModulation(config.HiddenSize, 6);
        _singleMod = new AdaLNModulation(config.HiddenSize, 3);
    }

    /// <summary>Loads weights using the canonical naming emitted by <c>Flux2CheckpointConverter</c>. Follows the diffusers Flux2 module hierarchy except where the converter has split fused weights (see <see cref="Flux2DoubleBlock"/> and <see cref="Flux2SingleBlock"/>).</summary>
    public void LoadWeights(IReadOnlyDictionary<string, Tensor> weights)
    {
        _f16Mode = DitDtype.Act == DType.F16;
        float branchDamp = _f16Mode ? ChromaF16.ResidualDamp : 1.0f;

        _xEmbedWeight = weights["x_embedder.weight"];
        _contextEmbedWeight = weights["context_embedder.weight"];
        if (_f16Mode)
        {
            // Enter the damped-residual regime at the (bias-less) embedders; block-output damping keeps the
            // stream there; the final no-affine LayerNorm cancels the factor exactly.
            _xEmbedWeight.Fp8ScaleFactor *= ChromaF16.ResidualDamp;
            _contextEmbedWeight.Fp8ScaleFactor *= ChromaF16.ResidualDamp;
            Logs.Info($"[Flux2] F16 block loop active (residual damp 1/{1.0f / ChromaF16.ResidualDamp:F0})");
        }

        _timestepLinear1Weight = weights["time_guidance_embed.timestep_embedder.linear_1.weight"];
        _timestepLinear2Weight = weights["time_guidance_embed.timestep_embedder.linear_2.weight"];

        if (_config.GuidanceEmbed)
        {
            _guidanceLinear1Weight = weights["time_guidance_embed.guidance_embedder.linear_1.weight"];
            _guidanceLinear2Weight = weights["time_guidance_embed.guidance_embedder.linear_2.weight"];
        }

        // Shared modulation projections — produce output reused across all blocks of the same type
        _doubleModImg.LoadWeights(weights["double_stream_modulation_img.linear.weight"], null);
        _doubleModTxt.LoadWeights(weights["double_stream_modulation_txt.linear.weight"], null);
        _singleMod.LoadWeights(weights["single_stream_modulation.linear.weight"], null);

        for (int i = 0; i < _config.Depth; i++)
            _doubleBlocks[i].LoadWeights(weights, $"transformer_blocks.{i}", branchDamp);

        for (int i = 0; i < _config.DepthSingleBlocks; i++)
            _singleBlocks[i].LoadWeights(weights, $"single_transformer_blocks.{i}", branchDamp);

        _normOutLinearWeight = weights["norm_out.linear.weight"];
        _projOutWeight = weights["proj_out.weight"];
        LoadModalityRows(weights);

        _hasQuantizedWeights = false;
        foreach (Tensor w in EnumerateWeights())
        {
            if (w.DType.IsQuantized)
            {
                _hasQuantizedWeights = true;
                break;
            }
        }
        if (_hasQuantizedWeights && !DitStepGraph.Enabled)
            Logs.Info("[Flux2] quantized DiT (transient per-GEMM dequant) — persistent step graph is opt-in (numerics.ditGraph=true); eager loop by default.");
    }

    public IEnumerable<Tensor> EnumerateWeights()
    {
        foreach (Tensor w in EnumerateSharedWeights()) yield return w;
        for (int i = 0; i < _doubleBlocks.Length; i++)
            foreach (Tensor w in _doubleBlocks[i].EnumerateWeights()) yield return w;
        for (int i = 0; i < _singleBlocks.Length; i++)
            foreach (Tensor w in _singleBlocks[i].EnumerateWeights()) yield return w;
    }

    /// <summary>Every weight outside the transformer blocks: the embedders, the output projections and the three shared
    /// modulation projections. They stay resident for the whole denoise loop, so a block stream never evicts them.</summary>
    public IEnumerable<Tensor> EnumerateSharedWeights()
    {
        if (_xEmbedWeight is not null) yield return _xEmbedWeight;
        if (_contextEmbedWeight is not null) yield return _contextEmbedWeight;
        if (_timestepLinear1Weight is not null) yield return _timestepLinear1Weight;
        if (_timestepLinear2Weight is not null) yield return _timestepLinear2Weight;
        if (_guidanceLinear1Weight is not null) yield return _guidanceLinear1Weight;
        if (_guidanceLinear2Weight is not null) yield return _guidanceLinear2Weight;
        if (_normOutLinearWeight is not null) yield return _normOutLinearWeight;
        if (_projOutWeight is not null) yield return _projOutWeight;
        if (_modalityWeight is not null) yield return _modalityWeight;
        foreach (Tensor w in _doubleModImg.EnumerateWeights()) yield return w;
        foreach (Tensor w in _doubleModTxt.EnumerateWeights()) yield return w;
        foreach (Tensor w in _singleMod.EnumerateWeights()) yield return w;
    }

    /// <summary>Hook invoked immediately before each block's forward pass, with the global index <see cref="GetBlock"/> uses
    /// (double blocks first, then single). A <see cref="BlockStreamingController"/> sets it to bring each block in; null = all resident.</summary>
    public Action<int>? BeforeBlockForward { get; set; }

    /// <summary>Sees the streams after the embedders (<c>embed.img</c>, <c>embed.txt</c>) and after each block (<c>double.i.img</c>,
    /// <c>double.i.txt</c>, <c>single.i</c>), for a real-weight layer diff. The tensors are borrowed and, in the F16 loop, damped by
    /// <see cref="StageScale"/>. Null outside parity tests.</summary>
    internal Action<string, Tensor>? StageTap { get; set; }

    /// <summary>The factor the block loop's streams carry: divide a <see cref="StageTap"/> tensor by it to compare with the reference.</summary>
    internal float StageScale => _f16Mode ? ChromaF16.ResidualDamp : 1.0f;

    /// <summary>Streamable blocks: <see cref="GetBlock"/> indexes <c>[0, BlockCount)</c>, double blocks then single.</summary>
    public int BlockCount => _doubleBlocks.Length + _singleBlocks.Length;

    /// <summary>The streamable block at <paramref name="idx"/>, double blocks first. Its tensors are the block's own references, so a
    /// controller tracks residency by reference.</summary>
    public IStreamingBlock GetBlock(int idx)
    {
        if (idx < 0 || idx >= BlockCount) throw new ArgumentOutOfRangeException(nameof(idx));
        return idx < _doubleBlocks.Length
            ? new BlockHandle(_doubleBlocks[idx].EnumerateWeights())
            : new BlockHandle(_singleBlocks[idx - _doubleBlocks.Length].EnumerateWeights());
    }

    /// <summary>A transformer block seen as a streamable unit: its weights, and their on-device footprint measured once.</summary>
    private sealed class BlockHandle : IStreamingBlock
    {
        private readonly Tensor[] _weights;

        public BlockHandle(IEnumerable<Tensor> weights)
        {
            _weights = weights.ToArray();
            EstimatedWeightBytes = WeightBytes.Sum(_weights);
        }

        public long EstimatedWeightBytes { get; }

        public IEnumerable<Tensor> EnumerateWeights() => _weights;
    }

    /// <summary>Forward pass: predicts velocity for one denoising step.</summary>
    /// <param name="backend">Compute backend.</param>
    /// <param name="packedLatent">Packed latent tokens <c>[B, imgSeqLen, in_channels=128]</c>.</param>
    /// <param name="textEmbeddings">Text embeddings <c>[B, txtSeqLen, joint_attention_dim=7680]</c> (Qwen3 multi-layer concat for Klein).</param>
    /// <param name="sigma">Current sigma (noise level, 0-1 range). Pipeline passes <c>timestep / 1000</c> here so we re-scale by 1000 internally to match diffusers.</param>
    /// <param name="guidanceScale">Guidance scale (Dev only, embedded via MLP). Ignored when <see cref="Flux2Config.GuidanceEmbed"/> is false.</param>
    /// <param name="hPacked">Patchified latent height (= image_height / 16).</param>
    /// <param name="wPacked">Patchified latent width (= image_width / 16).</param>
    /// <returns>Predicted velocity <c>[B, imgSeqLen, out_channels=128]</c>.</returns>
    public Tensor Forward(IBackend backend, Tensor packedLatent, Tensor textEmbeddings,
        float sigma, float guidanceScale, int hPacked, int wPacked,
        Utilities.DeviceFeatureCache? stepCache = null, Tensor? attnBias = null)
    {
        Tensor tembOuter = ComputeTimestepEmbedding(backend, sigma, guidanceScale, (int)packedLatent.Shape[0]);
        Tensor velocity = ForwardWithTemb(backend, packedLatent, textEmbeddings, tembOuter, hPacked, wPacked, stepCache, attnBias);
        tembOuter.Dispose();
        return velocity;
    }

    /// <summary>Velocity of <c>[target grid, reference grid 0, ...]</c> under one shared noise level: the FLUX.2 Klein
    /// reference-edit layout, where the reference latents are appended to the image tokens, share the timestep embedding,
    /// and sit at their own RoPE T coordinate (<paramref name="gridTimes"/>, the target first at 0, then 10, 20, ... in
    /// diffusers). Every grid covers the same <paramref name="hPacked"/> × <paramref name="wPacked"/> patches. Returns
    /// the velocity of every token; the caller keeps the first grid. Batch 1; no modality embedding is involved.</summary>
    /// <param name="packedTokens"><c>[1, grids·H·W, in_channels]</c>, the target grid first.</param>
    public Tensor ForwardWithReferences(IBackend backend, Tensor packedTokens, Tensor textEmbeddings, float sigma,
        int hPacked, int wPacked, ReadOnlySpan<float> gridTimes) =>
        ForwardReferenceLayout(backend, packedTokens, textEmbeddings, sigma, null, hPacked, wPacked, gridTimes);

    /// <summary><see cref="ForwardWithReferences(IBackend, Tensor, Tensor, float, int, int, ReadOnlySpan{float})"/> from a
    /// supplied timestep sinusoid, so a parity test can pass the reference's own table (it is not bit-reproducible, see
    /// <see cref="DiTUtils.SinusoidalTimestepEmbedding"/>) and compare everything after it.</summary>
    /// <param name="timestepSinusoid"><c>[1, timestep channels]</c> F32, laid out <c>[cos, sin]</c>; it stays the caller's.</param>
    internal Tensor ForwardWithReferences(IBackend backend, Tensor packedTokens, Tensor textEmbeddings, Tensor timestepSinusoid,
        int hPacked, int wPacked, ReadOnlySpan<float> gridTimes)
    {
        ArgumentNullException.ThrowIfNull(timestepSinusoid);
        if (timestepSinusoid.DType != DType.F32 || timestepSinusoid.Shape.Rank != 2 || timestepSinusoid.Shape[0] != 1
            || timestepSinusoid.Shape[1] != _config.TimestepChannels)
        {
            throw new ArgumentException(
                $"The timestep sinusoid must be F32 [1, {_config.TimestepChannels}], got {timestepSinusoid.DType} {timestepSinusoid.Shape}.",
                nameof(timestepSinusoid));
        }
        return ForwardReferenceLayout(backend, packedTokens, textEmbeddings, 0f, timestepSinusoid, hPacked, wPacked, gridTimes);
    }

    private Tensor ForwardReferenceLayout(IBackend backend, Tensor packedTokens, Tensor textEmbeddings, float sigma,
        Tensor? timestepSinusoid, int hPacked, int wPacked, ReadOnlySpan<float> gridTimes)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(packedTokens);
        ArgumentNullException.ThrowIfNull(textEmbeddings);
        if (gridTimes.Length < 1)
            throw new ArgumentException("At least the target grid is required.", nameof(gridTimes));
        if (textEmbeddings.Shape.Rank != 3 || textEmbeddings.Shape[0] != 1)
            throw new ArgumentException($"Text embeddings must be [1, L, D], got {textEmbeddings.Shape}.", nameof(textEmbeddings));
        long expected = (long)gridTimes.Length * hPacked * wPacked;
        if (packedTokens.Shape.Rank != 3 || packedTokens.Shape[0] != 1 || packedTokens.Shape[1] != expected
            || packedTokens.Shape[2] != _config.InChannels)
        {
            throw new ArgumentException(
                $"{gridTimes.Length} grids of {hPacked}x{wPacked} need packed tokens [1, {expected}, {_config.InChannels}], got {packedTokens.Shape}.",
                nameof(packedTokens));
        }
        Tensor temb = ComputeTimestepEmbedding(backend, sigma, 0f, 1, timestepSinusoid);
        try
        {
            return ForwardWithTemb(backend, packedTokens, textEmbeddings, temb, hPacked, wPacked, null, null, gridTimes.ToArray());
        }
        finally
        {
            temb.Dispose();
        }
    }

    /// <summary>Rope tables for <c>[text, grids...]</c> at the given T coordinates, rebuilt only when the key changes. The key is
    /// compared exactly, never hashed (a collision would reuse another layout's positions and still produce an image), and the
    /// tables carry the reserved <see cref="ReferenceRopeSignature"/>, so a plain or multi-grid forward in between leaves its own
    /// signature and the tables are never mistaken for these.</summary>
    private void EnsureReferenceRope(int txtSeqLen, int hPacked, int wPacked, float[] gridTimes)
    {
        if (_ropeSig == ReferenceRopeSignature && _refTextLength == txtSeqLen && _refHeight == hPacked && _refWidth == wPacked
            && gridTimes.AsSpan().SequenceEqual(_refTimes))
        {
            return;
        }
        // Disowned while the tables are rewritten, so a Precompute that throws part-way is redone on the next call.
        _ropeSig = long.MinValue;
        using Tensor posIds = Flux2PosEmbed.BuildGridPositionIds(txtSeqLen, hPacked, wPacked, gridTimes);
        _rope.Precompute(posIds);
        _refTextLength = txtSeqLen;
        _refHeight = hPacked;
        _refWidth = wPacked;
        _refTimes = gridTimes.ToArray();
        _ropeSig = ReferenceRopeSignature;
    }

    /// <summary>Forward body with a caller-owned temb (shared by the eager and step-graph paths — the graph
    /// path computes temb inside the capture from a fixed device sin buffer). Does NOT dispose temb.
    /// <para><paramref name="stepCache"/> = the original FBCache target shape: double block 0 always runs and
    /// its IMG stream gates; on a hit the remaining doubles + concat + all single blocks are replaced by
    /// block0Img + the previous step's img-portion residual (stored against the pre-final-layer img hidden,
    /// which has block0Img's exact shape/dtype). Null = byte-identical uncached forward.</para></summary>
    private Tensor ForwardWithTemb(IBackend backend, Tensor packedLatent, Tensor textEmbeddings, Tensor temb,
        int hPacked, int wPacked, Utilities.DeviceFeatureCache? stepCache = null, Tensor? attnBias = null,
        float[]? gridTimes = null)
    {
        int batch = (int)packedLatent.Shape[0];
        int imgSeqLen = (int)packedLatent.Shape[1];
        int txtSeqLen = (int)textEmbeddings.Shape[1];
        int totalSeqLen = imgSeqLen + txtSeqLen;
        int hidden = _config.HiddenSize;

        // ── 1. Project image and text tokens into hidden dim ──
        TensorShape imgTokShape = new TensorShape(batch, imgSeqLen, hidden);
        Tensor imgTokens = new Tensor(imgTokShape, DType.F32);
        backend.Linear(imgTokens, packedLatent, _xEmbedWeight!, null);

        TensorShape txtTokShape = new TensorShape(batch, txtSeqLen, hidden);
        Tensor txtTokens = new Tensor(txtTokShape, DType.F32);
        backend.Linear(txtTokens, textEmbeddings, _contextEmbedWeight!, null);

        // ── 2. F16 block loop (numerics.ditF16, B=1): one cast per stream before the loop; every block
        //       activation follows; streams already ride at ResidualDamp scale from the damped embedders.
        //       Cast back to F32 after the loop for the final norm (which cancels the damp). ──
        bool f16Loop = _f16Mode && batch == 1;
        if (f16Loop)
        {
            Tensor imgF16 = new Tensor(imgTokShape, DType.F16);
            backend.CastToF16(imgF16, imgTokens);
            imgTokens.Dispose();
            imgTokens = imgF16;
            Tensor txtF16 = new Tensor(txtTokShape, DType.F16);
            backend.CastToF16(txtF16, txtTokens);
            txtTokens.Dispose();
            txtTokens = txtF16;
        }
        DType act = imgTokens.DType;
        StageTap?.Invoke("embed.img", imgTokens);
        StageTap?.Invoke("embed.txt", txtTokens);

        // ── 3. Shared modulation projections — computed once, reused across all blocks ──
        Tensor[] imgMod = _doubleModImg.Forward(backend, temb);   // 6 tensors [B, hidden]
        Tensor[] txtMod = _doubleModTxt.Forward(backend, temb);   // 6 tensors
        Tensor[] sgMod = _singleMod.Forward(backend, temb);       // 3 tensors

        // ── 4. Precompute 4-axis RoPE — sig-cached (Precompute rebuilds host tables + re-uploads the GPU
        //       cos/sin tables; it ran EVERY forward before) ──
        // A lone target at T = 0 is the plain layout: share its tables rather than rewrite them for the same positions.
        if (gridTimes is null || (gridTimes.Length == 1 && gridTimes[0] == 0f))
            EnsureRope(txtSeqLen, hPacked, wPacked);
        else
            EnsureReferenceRope(txtSeqLen, hPacked, wPacked, gridTimes);

        // ── 5. Double-stream blocks (text + image as two parallel streams sharing joint attn) ──
        // Across-step First-Block cache: double block 0 always runs; its img stream is the gate indicator.
        // On a hit the rest of the stack (doubles 1..N + concat + singles + strip) is replaced by
        // block0Img + the cached img-portion residual. On a miss the anchor survives to StoreResidual below.
        Tensor currentImg = imgTokens;
        Tensor currentTxt = txtTokens;
        Tensor? cacheAnchor = null;
        bool cacheHit = false;
        int startDouble = 0;
        TensorShape imgOutShape = new TensorShape(batch, imgSeqLen, hidden);
        Tensor imgOut;
        // attnBias (regional prompting) is per-step-variable — same exclusion FluxTransformer applies to its
        // own cacheActive gate, so a cache hit never reconstructs a residual computed under a different bias.
        if (stepCache is not null && attnBias is null && _config.Depth > 0)
        {
            BeforeBlockForward?.Invoke(0);
            (Tensor img0, Tensor txt0) = _doubleBlocks[0].Forward(
                backend, currentImg, currentTxt, imgMod, txtMod, _rope, attnBias);
            if (!ReferenceEquals(currentImg, imgTokens)) currentImg.Dispose();
            if (!ReferenceEquals(currentTxt, txtTokens)) currentTxt.Dispose();
            currentImg = img0;
            currentTxt = txt0;
            startDouble = 1;
            cacheHit = !stepCache.ShouldCompute(backend, currentImg);
            if (!cacheHit) cacheAnchor = currentImg;
        }

        if (cacheHit)
        {
            imgOut = stepCache!.ApplyResidual(backend, currentImg);
            currentImg.Dispose();
            currentTxt.Dispose();
            imgTokens.Dispose();
            txtTokens.Dispose();
        }
        else
        {
            for (int i = startDouble; i < _config.Depth; i++)
            {
                BeforeBlockForward?.Invoke(i);
                (Tensor newImg, Tensor newTxt) = _doubleBlocks[i].Forward(
                    backend, currentImg, currentTxt, imgMod, txtMod, _rope, attnBias);
                if (!ReferenceEquals(currentImg, imgTokens) && !ReferenceEquals(currentImg, cacheAnchor)) currentImg.Dispose();
                if (!ReferenceEquals(currentTxt, txtTokens)) currentTxt.Dispose();
                currentImg = newImg;
                currentTxt = newTxt;
                StageTap?.Invoke($"double.{i}.img", currentImg);
                StageTap?.Invoke($"double.{i}.txt", currentTxt);
            }

            // ── 6. Concatenate [text, image] for single-stream processing (device op — the old host copy was a
            // full D2H sync of both block-loop outputs every forward) ──
            TensorShape concatShape = new TensorShape(batch, totalSeqLen, hidden);
            Tensor x = new Tensor(concatShape, act);
            backend.Concat(x, new Tensor[] { currentTxt, currentImg }, 1);
            if (!ReferenceEquals(currentImg, imgTokens) && !ReferenceEquals(currentImg, cacheAnchor)) currentImg.Dispose();
            if (!ReferenceEquals(currentTxt, txtTokens)) currentTxt.Dispose();
            imgTokens.Dispose();
            txtTokens.Dispose();

            // ── 7. Single-stream blocks (parallel attn+MLP on full concat sequence) ──
            for (int i = 0; i < _config.DepthSingleBlocks; i++)
            {
                BeforeBlockForward?.Invoke(_config.Depth + i);
                Tensor newX = _singleBlocks[i].Forward(backend, x, sgMod, _rope, attnBias);
                x.Dispose();
                x = newX;
                StageTap?.Invoke($"single.{i}", x);
            }

            // ── 8. Strip text prefix → image-only tokens (B=1: contiguous row-block → device SliceRows;
            // batched keeps the host copy) ──
            imgOut = new Tensor(imgOutShape, act);
            if (batch == 1)
                backend.SliceRows(imgOut, x, txtSeqLen);
            else
                ExtractImageTokens(imgOut, x, batch, txtSeqLen, imgSeqLen, hidden);
            x.Dispose();

            if (cacheAnchor is not null)
            {
                stepCache!.StoreResidual(backend, cacheAnchor, imgOut);
                cacheAnchor.Dispose();
            }
        }

        if (imgOut.DType == DType.F16)
        {
            // Back to F32 for the final norm + proj_out (velocity precision across Euler steps).
            Tensor imgOutF32 = new Tensor(imgOutShape, DType.F32);
            backend.CastToF32(imgOutF32, imgOut);
            imgOut.Dispose();
            imgOut = imgOutF32;
        }

        // ── 9. Final layer: AdaLN-Continuous (shift/scale only) + proj_out ──
        Tensor output = ApplyFinalLayer(backend, imgOut, temb, batch, imgSeqLen);
        imgOut.Dispose();
        for (int i = 0; i < imgMod.Length; i++) imgMod[i].Dispose();
        for (int i = 0; i < txtMod.Length; i++) txtMod[i].Dispose();
        for (int i = 0; i < sgMod.Length; i++) sgMod[i].Dispose();

        return output;
    }

    /// <summary>Predicts the velocity of every token of <c>[grid 0, grid 1, ...]</c>, each grid a
    /// <paramref name="hPacked"/> × <paramref name="wPacked"/> patch layout with its own noise level, modality row and RoPE
    /// T coordinate (Iris-Z: an RGB grid and a depth grid on the same positions). Text tokens are modulated at
    /// <paramref name="textSigma"/>, each grid's tokens at their own sigma, and each grid's rows go through the final
    /// layer under that grid's time vector. Needs a checkpoint with a modality embedding; batch 1, F32 stream.</summary>
    /// <param name="packedTokens"><c>[1, grids·H·W, in_channels]</c>, the grids in order.</param>
    /// <returns><c>[1, grids·H·W, out_channels]</c>.</returns>
    public Tensor ForwardGrids(IBackend backend, Tensor packedTokens, Tensor textEmbeddings, float textSigma,
        ReadOnlySpan<Flux2Grid> grids, int hPacked, int wPacked)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(packedTokens);
        ArgumentNullException.ThrowIfNull(textEmbeddings);
        if (_modalitySelectors is null)
            throw new InvalidOperationException("This Flux.2 checkpoint has no modality embedding; a multi-grid forward needs one.");
        if (grids.IsEmpty)
            throw new ArgumentException("At least one image grid is required.", nameof(grids));
        int gridCount = grids.Length;
        int gridTokens = hPacked * wPacked;
        int imgSeqLen = gridCount * gridTokens;
        if (packedTokens.Shape.Rank != 3 || packedTokens.Shape[0] != 1 || packedTokens.Shape[1] != imgSeqLen
            || packedTokens.Shape[2] != _config.InChannels)
        {
            throw new ArgumentException(
                $"{gridCount} grids of {hPacked}x{wPacked} need packed tokens [1, {imgSeqLen}, {_config.InChannels}], got {packedTokens.Shape}.",
                nameof(packedTokens));
        }
        if (textEmbeddings.Shape.Rank != 3 || textEmbeddings.Shape[0] != 1)
            throw new ArgumentException($"Text embeddings must be [1, L, D], got {textEmbeddings.Shape}.", nameof(textEmbeddings));
        int txtSeqLen = (int)textEmbeddings.Shape[1];
        int hidden = _config.HiddenSize;
        Span<float> gridTimes = stackalloc float[gridCount];
        for (int g = 0; g < gridCount; g++)
        {
            if ((uint)grids[g].Modality >= (uint)_modalitySelectors.Length)
                throw new ArgumentOutOfRangeException(nameof(grids), $"Grid {g} names modality {grids[g].Modality} of {_modalitySelectors.Length}.");
            gridTimes[g] = grids[g].TimeCoordinate;
        }
        EnsureGridLayout(txtSeqLen, hPacked, wPacked, gridTimes);
        TokenSegmentLayout imageLayout = _gridImageLayout!;
        TokenSegmentLayout jointLayout = _gridJointLayout!;

        // Everything below is owned here; the finally frees whatever a failing stage left alive.
        List<IDisposable> owned = new List<IDisposable>(16);
        Tensor? img = null;
        Tensor? txt = null;
        Tensor? joint = null;
        try
        {
            Tensor textVec = Track(owned, ComputeTimestepEmbedding(backend, textSigma, 0f, 1));
            Tensor[] gridVecs = new Tensor[gridCount];
            for (int g = 0; g < gridCount; g++)
                gridVecs[g] = Track(owned, ComputeTimestepEmbedding(backend, grids[g].Sigma, 0f, 1));

            // The modality embedding joins after the input projection, as x + modality[g]: a zero scale leaves x itself.
            Tensor embedded = new Tensor(new TensorShape(1, imgSeqLen, hidden), DType.F32);
            using (embedded)
            {
                backend.Linear(embedded, packedTokens, _xEmbedWeight!, null);
                List<(Tensor, Tensor, Tensor)> modalityRows = new List<(Tensor, Tensor, Tensor)>(gridCount);
                for (int g = 0; g < gridCount; g++)
                {
                    Tensor row = Track(owned, new Tensor(new TensorShape(1, hidden), DType.F32));
                    backend.Linear(row, _modalitySelectors[grids[g].Modality], _modalityWeight!, null);
                    modalityRows.Add((row, _zeroRow!, _zeroRow!));
                }
                using SegmentModulation modality = SegmentModulation.Build(backend, modalityRows, imageLayout);
                img = modality.Affine(backend, embedded);
            }
            txt = new Tensor(new TensorShape(1, txtSeqLen, hidden), DType.F32);
            backend.Linear(txt, textEmbeddings, _contextEmbedWeight!, null);

            Tensor[] txtMod = TrackAll(owned, _doubleModTxt.Forward(backend, textVec));
            Tensor[] textSingleMod = TrackAll(owned, _singleMod.Forward(backend, textVec));
            Tensor[][] gridDoubleMods = new Tensor[gridCount][];
            Tensor[][] gridSingleMods = new Tensor[gridCount][];
            for (int g = 0; g < gridCount; g++)
            {
                gridDoubleMods[g] = TrackAll(owned, _doubleModImg.Forward(backend, gridVecs[g]));
                gridSingleMods[g] = TrackAll(owned, _singleMod.Forward(backend, gridVecs[g]));
            }
            SegmentModulation imgAttn = Track(owned, StackSegments(backend, gridDoubleMods, null, imageLayout, 0));
            SegmentModulation imgMlp = Track(owned, StackSegments(backend, gridDoubleMods, null, imageLayout, 3));
            SegmentModulation single = Track(owned, StackSegments(backend, gridSingleMods, textSingleMod, jointLayout, 0));

            for (int i = 0; i < _config.Depth; i++)
            {
                BeforeBlockForward?.Invoke(i);
                (Tensor newImg, Tensor newTxt) = _doubleBlocks[i].Forward(backend, img, txt, [], txtMod, _rope, null, imgAttn, imgMlp);
                img.Dispose();
                txt.Dispose();
                img = newImg;
                txt = newTxt;
            }

            joint = new Tensor(new TensorShape(1, txtSeqLen + imgSeqLen, hidden), DType.F32);
            backend.Concat(joint, new Tensor[] { txt, img }, 1);
            img.Dispose();
            img = null;
            txt.Dispose();
            txt = null;
            for (int i = 0; i < _config.DepthSingleBlocks; i++)
            {
                BeforeBlockForward?.Invoke(_config.Depth + i);
                Tensor next = _singleBlocks[i].Forward(backend, joint, [], _rope, null, single);
                joint.Dispose();
                joint = next;
            }

            Tensor[] velocities = new Tensor[gridCount];
            for (int g = 0; g < gridCount; g++)
            {
                using Tensor gridRows = new Tensor(new TensorShape(1, gridTokens, hidden), DType.F32);
                backend.SliceRows(gridRows, joint, txtSeqLen + g * gridTokens);
                velocities[g] = Track(owned, ApplyFinalLayer(backend, gridRows, gridVecs[g], 1, gridTokens));
            }
            Tensor velocity = new Tensor(new TensorShape(1, imgSeqLen, _config.OutChannels), DType.F32);
            backend.Concat(velocity, velocities, 1);
            return velocity;
        }
        finally
        {
            img?.Dispose();
            txt?.Dispose();
            joint?.Dispose();
            for (int i = owned.Count - 1; i >= 0; i--) owned[i].Dispose();
        }
    }

    /// <summary>Stacks one <c>(shift, scale, gate)</c> triple per layout group, taken at <paramref name="offset"/> of each
    /// projected modulation: group 0 from <paramref name="lead"/> when given, then one per grid. The rows stay the caller's.</summary>
    private static SegmentModulation StackSegments(IBackend backend, Tensor[][] gridMods, Tensor[]? lead, TokenSegmentLayout layout,
        int offset)
    {
        List<(Tensor, Tensor, Tensor)> rows = new List<(Tensor, Tensor, Tensor)>(gridMods.Length + 1);
        if (lead is not null)
            rows.Add((lead[offset], lead[offset + 1], lead[offset + 2]));
        foreach (Tensor[] grid in gridMods)
            rows.Add((grid[offset], grid[offset + 1], grid[offset + 2]));
        return SegmentModulation.Build(backend, rows, layout);
    }

    private static T Track<T>(List<IDisposable> owned, T item) where T : IDisposable
    {
        owned.Add(item);
        return item;
    }

    private static Tensor[] TrackAll(List<IDisposable> owned, Tensor[] items)
    {
        owned.AddRange(items);
        return items;
    }

    /// <summary>Builds the segment layouts and rope tables for <c>[text, grids...]</c> when that layout changes. The key is
    /// compared exactly, never hashed: a collision would reuse another layout's positions and still produce an image.</summary>
    private void EnsureGridLayout(int txtSeqLen, int hPacked, int wPacked, ReadOnlySpan<float> gridTimes)
    {
        bool sameKey = _gridImageLayout is not null && txtSeqLen == _gridTextLength && hPacked == _gridHeight
            && wPacked == _gridWidth && gridTimes.SequenceEqual(_gridTimes);
        if (!sameKey)
        {
            // Every grid layout shares one rope signature, so the tables are disowned before anything is rebuilt: a
            // failure below must not leave the new key paired with the old layout's tables.
            _ropeSig = long.MinValue;
            int gridCount = gridTimes.Length;
            Span<int> lengths = stackalloc int[gridCount + 1];
            Span<int> groups = stackalloc int[gridCount + 1];
            lengths[0] = txtSeqLen;
            groups[0] = 0;
            for (int g = 0; g < gridCount; g++)
            {
                lengths[g + 1] = hPacked * wPacked;
                groups[g + 1] = g + 1;
            }
            TokenSegmentLayout imageLayout = new TokenSegmentLayout(lengths[1..], groups[..gridCount]);
            TokenSegmentLayout jointLayout;
            try
            {
                jointLayout = new TokenSegmentLayout(lengths, groups);
            }
            catch
            {
                imageLayout.Dispose();
                throw;
            }
            // Both layouts exist: they and the key change together.
            ReleaseGridLayouts();
            _gridImageLayout = imageLayout;
            _gridJointLayout = jointLayout;
            _gridTextLength = txtSeqLen;
            _gridHeight = hPacked;
            _gridWidth = wPacked;
            _gridTimes = gridTimes.ToArray();
        }
        // A single-image forward in between leaves its own signature, which also means the tables are no longer these.
        if (sameKey && _ropeSig == GridRopeSignature)
            return;
        // Disowned while the tables are rewritten, so a Precompute that throws part-way is redone on the next call.
        _ropeSig = long.MinValue;
        using Tensor posIds = Flux2PosEmbed.BuildGridPositionIds(txtSeqLen, hPacked, wPacked, gridTimes);
        _rope.Precompute(posIds);
        _ropeSig = GridRopeSignature;
    }

    private void ReleaseGridLayouts()
    {
        _gridImageLayout?.Dispose();
        _gridImageLayout = null;
        _gridJointLayout?.Dispose();
        _gridJointLayout = null;
    }

    /// <summary>Precomputes the rope tables only when the (text len, grid) signature changes.</summary>
    private void EnsureRope(int txtSeqLen, int hPacked, int wPacked)
    {
        long sig = ((long)txtSeqLen << 32) ^ ((long)hPacked << 16) ^ (long)wPacked ^ 0x2F2F2F2F;
        if (sig == _ropeSig)
            return;
        Tensor posIds = Flux2PosEmbed.BuildPositionIds(txtSeqLen, hPacked, wPacked);
        _rope.Precompute(posIds);
        posIds.Dispose();
        _ropeSig = sig;
    }

    // ── Persistent step-graph state (the Chroma round-3 recipe, single-forward variant — Klein is
    // distilled/no-CFG, Dev is guidance-embedded). Same contract as FluxTransformer: the pipeline routes the
    // latent through PrepareGraphLatent, never sweeps activations on the graph route, and invalidates before
    // any FreeWeights. ──
    private const int GraphCaptureCall = 3;

    /// <summary>Per-instance step-graph gate. Non-quant weights (Klein BF16 → cached F16 casts) keep the validated
    /// default-ON graph. GGUF/nvfp4-quantized weights (Dev Q4_K, the 24 GB recipe — a cached F16 cast of the 32B DiT
    /// cannot fit) dequantize TRANSIENTLY per GEMM, so during capture every per-Linear dequant alloc/free becomes a
    /// graph-memory node and instantiate must physically reserve that high-water beside the ~18 GB resident quant
    /// weights — measured capture OOM on 24 GB (worklog 2026-07-10), eager fallback every session. Quantized
    /// checkpoints therefore require the explicit <c>numerics.ditGraph=true</c> opt-in; the opt-in capture path
    /// pre-trims the eager pool (see <see cref="ForwardGraphable"/>) to give instantiate the best headroom.</summary>
    public bool StepGraphEnabled => _hasQuantizedWeights ? DitStepGraph.Enabled : DitStepGraph.EnabledDefaultOn;

    private Tensor? _latentFixed;
    private Tensor? _sinFixed;
    private Tensor? _guidanceSinFixed;
    private Tensor? _graphVelocity;
    private long _graphSig = long.MinValue;
    private int _graphSigCalls;
    private int _graphSigFlips;
    private bool _graphDead;
    private readonly StepGraphFailureBudget _captureFailures = new();

    /// <summary>Copies a fresh packed latent into the transformer-owned FIXED buffer the captured graph
    /// reads, and returns that buffer. A shape change resets the graph.</summary>
    public Tensor PrepareGraphLatent(IBackend backend, Tensor freshPackedLatent)
    {
        if (_latentFixed is not null && _latentFixed.Shape != freshPackedLatent.Shape)
        {
            InvalidateStepGraph(backend);
            _latentFixed.Dispose();
            _latentFixed = null;
            _graphVelocity?.Dispose();
            _graphVelocity = null;
        }
        _latentFixed ??= new Tensor(freshPackedLatent.Shape, DType.F32);
        backend.CopyInto(_latentFixed, freshPackedLatent);
        return _latentFixed;
    }

    /// <summary>Device copy of the fixed graph latent (for the pipeline's final read-back).</summary>
    public Tensor SnapshotGraphLatent(IBackend backend)
    {
        Tensor snap = new Tensor(_latentFixed!.Shape, DType.F32);
        backend.CopyInto(snap, _latentFixed);
        return snap;
    }

    /// <summary>Resets the backend graph slot and this transformer's signature. Call before
    /// FreeActivations / FreeWeights.</summary>
    public void InvalidateStepGraph(IBackend backend)
    {
        backend.StepGraphReset();
        if (ReferenceEquals(backend.StepGraphOwner, this))
            backend.StepGraphOwner = null;
        _graphSig = long.MinValue;
        _graphSigCalls = 0;
    }

    /// <summary>Step-graph-aware forward (see <c>FluxTransformer.ForwardGraphable</c> — identical state
    /// machine). <c>callerOwns</c> false = transformer-owned fixed velocity buffer, rewritten next step.</summary>
    public (Tensor velocity, bool callerOwns) ForwardGraphable(IBackend backend, Tensor packedLatent,
        Tensor textEmbeddings, float sigma, float guidanceScale, int hPacked, int wPacked)
    {
        int batch = (int)packedLatent.Shape[0];
        bool graphMode = StepGraphEnabled && backend.StepGraphSupported && !_graphDead
            && batch == 1 && ReferenceEquals(packedLatent, _latentFixed) && BeforeBlockForward is null;
        if (!graphMode)
            return (Forward(backend, packedLatent, textEmbeddings, sigma, guidanceScale, hPacked, wPacked), true);

        int inCh = _config.TimestepChannels;
        Tensor sinHost = new Tensor(new TensorShape(1, inCh), DType.F32);
        DiTUtils.SinusoidalTimestepEmbedding(sinHost, sigma * 1000.0f, 1, inCh);
        _sinFixed ??= new Tensor(sinHost.Shape, DType.F32);
        backend.CopyInto(_sinFixed, sinHost);
        sinHost.Dispose();

        long sig = ((long)hPacked * 19349663L) ^ ((long)wPacked * 83492791L)
            ^ ((long)textEmbeddings.Shape[1] * 2654435761L)
            ^ ((long)BitConverter.SingleToInt32Bits(guidanceScale) << 13)
            ^ ((long)System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(textEmbeddings) << 17);
        bool ownerLost = !ReferenceEquals(backend.StepGraphOwner, this);
        if (sig != _graphSig || ownerLost)
        {
            backend.StepGraphReset();
            if (!ownerLost && _graphSig != long.MinValue && ++_graphSigFlips > 8)
            {
                _graphDead = true;
                Logs.Warning("[Flux2 graph] signature flip storm — step-graph disabled for this session.");
            }
            _graphSig = sig;
            _graphSigCalls = 0;
            backend.StepGraphOwner = this;
        }
        else if (_graphSigCalls > GraphCaptureCall && !backend.StepGraphReady)
        {
            _graphSigCalls = 0;
        }
        _graphSigCalls++;
        if (_graphSigCalls == 1)
        {
            if (_config.GuidanceEmbed && _guidanceLinear1Weight != null)
            {
                Tensor gHost = new Tensor(new TensorShape(1, inCh), DType.F32);
                DiTUtils.SinusoidalTimestepEmbedding(gHost, guidanceScale * 1000.0f, 1, inCh);
                _guidanceSinFixed ??= new Tensor(gHost.Shape, DType.F32);
                backend.CopyInto(_guidanceSinFixed, gHost);
                gHost.Dispose();
            }
            // Pin step-invariant conditioning device-resident (pageable re-upload breaks capture).
            backend.PreloadWeights(new List<Tensor> { textEmbeddings });
            EnsureRope((int)textEmbeddings.Shape[1], hPacked, wPacked);
        }
        _graphVelocity ??= new Tensor(new TensorShape(1, (long)packedLatent.Shape[1], _config.OutChannels), DType.F32);

        if (backend.StepGraphReady && _graphSigCalls > GraphCaptureCall)
        {
            backend.StepGraphLaunch();
            return (_graphVelocity!, false);
        }

        bool capture = _graphSigCalls == GraphCaptureCall;
        if (capture)
        {
            // Quantized opt-in route: hand the eager warm-up passes' unused pool reservation back to the
            // driver before capture — instantiate reserves the graph pool's transient-dequant high-water ON
            // TOP of the async pool, and beside the resident Q4 weights that margin decides capture vs OOM.
            // Live allocations (fixed buffers, rope tables, preloaded weights) are untouched by the trim.
            if (_hasQuantizedWeights)
                backend.TrimMemoryPool();
            backend.StepGraphBegin();
        }
        try
        {
            RunStepIntoFixed(backend, packedLatent, textEmbeddings, hPacked, wPacked);
        }
        catch (Exception ex) when (capture)
        {
            backend.StepGraphReset();
            _graphDead = _captureFailures.RecordFailure();
            Logs.Warning($"[Flux2 graph] capture invalidated — falling back to eager: {ex}");
            RunStepIntoFixed(backend, packedLatent, textEmbeddings, hPacked, wPacked);
            return (_graphVelocity!, false);
        }
        if (capture)
        {
            try
            {
                backend.StepGraphEndAndLaunch();
                Logs.Info("[Flux2 graph] denoise step captured; replaying via cuGraphLaunch.");
            }
            catch (Exception ex)
            {
                backend.StepGraphReset();
                _graphDead = _captureFailures.RecordFailure();
                Logs.Warning($"[Flux2 graph] capture failed — falling back to eager: {ex.Message}");
                RunStepIntoFixed(backend, packedLatent, textEmbeddings, hPacked, wPacked);
            }
        }
        return (_graphVelocity!, false);
    }

    /// <summary>The captured (or capture-warming) step body: temb from the fixed device sin buffer(s), full
    /// forward, velocity lands in the fixed buffer via <c>CopyInto</c>.</summary>
    private void RunStepIntoFixed(IBackend backend, Tensor packedLatent, Tensor textEmbeddings, int hPacked, int wPacked)
    {
        Tensor temb = ComputeTembFromSin(backend, _sinFixed!, _guidanceSinFixed, 1);
        Tensor v = ForwardWithTemb(backend, packedLatent, textEmbeddings, temb, hPacked, wPacked);
        backend.CopyInto(_graphVelocity!, v);
        v.Dispose();
        temb.Dispose();
    }

    /// <summary>The timestep embedding of <paramref name="sigma"/>, or of a caller-owned <paramref name="timestepSinusoid"/>.</summary>
    private Tensor ComputeTimestepEmbedding(IBackend backend, float sigma, float guidanceScale, int batch,
        Tensor? timestepSinusoid = null)
    {
        int inCh = _config.TimestepChannels;

        // Pipeline passes timestep/1000 as `sigma`, so scale back up to match the Flux.2
        // reference `timestep = timestep * 1000` before sinusoidal embedding.
        TensorShape sinShape = new TensorShape(batch, inCh);
        Tensor? ownSin = null;
        Tensor? guidanceSin = null;
        try
        {
            if (timestepSinusoid is null)
            {
                ownSin = new Tensor(sinShape, DType.F32);
                DiTUtils.SinusoidalTimestepEmbedding(ownSin, sigma * 1000.0f, batch, inCh);
            }
            if (_config.GuidanceEmbed && _guidanceLinear1Weight != null)
            {
                guidanceSin = new Tensor(sinShape, DType.F32);
                DiTUtils.SinusoidalTimestepEmbedding(guidanceSin, guidanceScale * 1000.0f, batch, inCh);
            }
            return ComputeTembFromSin(backend, timestepSinusoid ?? ownSin!, guidanceSin, batch);
        }
        finally
        {
            ownSin?.Dispose();
            guidanceSin?.Dispose();
        }
    }

    /// <summary>temb MLP core from (already-built) sinusoidal embeddings — all device ops, so the step-graph
    /// path can feed FIXED device sin buffers and capture the whole temb compute.</summary>
    private Tensor ComputeTembFromSin(IBackend backend, Tensor sinEmbed, Tensor? guidanceSin, int batch)
    {
        int hidden = _config.HiddenSize;

        // Timestep MLP: Linear(inCh, hidden) → SiLU → Linear(hidden, hidden)
        TensorShape hidShape = new TensorShape(batch, hidden);
        Tensor t1 = new Tensor(hidShape, DType.F32);
        backend.Linear(t1, sinEmbed, _timestepLinear1Weight!, null);
        Tensor t1Act = new Tensor(hidShape, DType.F32);
        backend.Silu(t1Act, t1);
        t1.Dispose();
        Tensor temb = new Tensor(hidShape, DType.F32);
        backend.Linear(temb, t1Act, _timestepLinear2Weight!, null);
        t1Act.Dispose();

        if (guidanceSin is not null && _guidanceLinear1Weight != null)
        {
            // guidance_embed adds to temb (Dev only), same units as timestep (× 1000 by the caller).
            Tensor g1 = new Tensor(hidShape, DType.F32);
            backend.Linear(g1, guidanceSin, _guidanceLinear1Weight!, null);
            Tensor g1Act = new Tensor(hidShape, DType.F32);
            backend.Silu(g1Act, g1);
            g1.Dispose();
            Tensor gEmb = new Tensor(hidShape, DType.F32);
            backend.Linear(gEmb, g1Act, _guidanceLinear2Weight!, null);
            g1Act.Dispose();

            Tensor tembNew = new Tensor(hidShape, DType.F32);
            backend.Add(tembNew, temb, gEmb);
            temb.Dispose();
            gEmb.Dispose();
            temb = tembNew;
        }

        return temb;
    }

    /// <summary>Final layer: AdaLayerNormContinuous (SiLU(temb) → Linear → split [shift, scale]) → LayerNorm(no affine) → modulate <c>(1+scale)*x + shift</c> → proj_out. The converter applies BFL→diffusers half-swap on <c>norm_out.linear</c> so the layout here is <c>[scale, shift]</c>.</summary>
    private Tensor ApplyFinalLayer(IBackend backend, Tensor hidden, Tensor temb, int batch, int seqLen)
    {
        int dim = _config.HiddenSize;
        int outDim = _config.OutChannels;

        TensorShape tembShape = new TensorShape(batch, dim);
        Tensor activated = new Tensor(tembShape, DType.F32);
        backend.Silu(activated, temb);

        TensorShape modShape = new TensorShape(batch, dim * 2);
        Tensor modParams = new Tensor(modShape, DType.F32);
        backend.Linear(modParams, activated, _normOutLinearWeight!, null);
        activated.Dispose();

        TensorShape seqShape = new TensorShape(batch, seqLen, dim);
        Tensor normed = new Tensor(seqShape, DType.F32);
        Tensor modulated;
        if (batch == 1)
        {
            // Device AdaLN-Continuous (the Chroma ApplyContinuousNormDevice idiom): the old host loop read the
            // device-produced modParams via DataPointer — a full-pipeline drain every forward. Flux.2 layout is
            // [scale, shift] (converter half-swap), each a contiguous dim-length row of the flat projection.
            backend.LayerNormNoAffine(normed, hidden, _config.LayerNormEps);
            Tensor scaleRow = new Tensor(new TensorShape(1, dim), DType.F32);
            backend.SliceRows(scaleRow, modParams, 0);
            Tensor shiftRow = new Tensor(new TensorShape(1, dim), DType.F32);
            backend.SliceRows(shiftRow, modParams, 1);
            Tensor scalePlus1 = new Tensor(new TensorShape(1, dim), DType.F32);
            backend.AddScalar(scalePlus1, scaleRow, 1.0f);
            scaleRow.Dispose();
            modulated = new Tensor(seqShape, DType.F32);
            backend.AffineBroadcastLastDim(modulated, normed, scalePlus1, shiftRow);
            scalePlus1.Dispose();
            shiftRow.Dispose();
        }
        else
        {
            DiTUtils.LayerNormNoAffine(normed, hidden, batch, seqLen, dim, _config.LayerNormEps);
            modulated = new Tensor(seqShape, DType.F32);
            float* normPtr = (float*)normed.DataPointer;
            float* modPtr = (float*)modParams.DataPointer;
            float* outModPtr = (float*)modulated.DataPointer;
            for (int b = 0; b < batch; b++)
            {
                int modBase = b * dim * 2;
                for (int s = 0; s < seqLen; s++)
                {
                    int vecOffset = (b * seqLen + s) * dim;
                    for (int d = 0; d < dim; d++)
                    {
                        float scale = modPtr[modBase + d];
                        float shift = modPtr[modBase + dim + d];
                        outModPtr[vecOffset + d] = normPtr[vecOffset + d] * (1.0f + scale) + shift;
                    }
                }
            }
        }
        normed.Dispose();
        modParams.Dispose();

        TensorShape projShape = new TensorShape(batch, seqLen, outDim);
        Tensor projected = new Tensor(projShape, DType.F32);
        backend.Linear(projected, modulated, _projOutWeight!, null);
        modulated.Dispose();
        return projected;
    }

    /// <summary>Copies the modality embedding into an owned F32 Linear weight (the table transposed) that carries the
    /// embedders' residual damp, with a one-hot selector per modality.</summary>
    private void LoadModalityRows(IReadOnlyDictionary<string, Tensor> weights)
    {
        ReleaseModalityRows();
        if (_config.ModalityCount == 0)
            return;
        int hidden = _config.HiddenSize;
        int count = _config.ModalityCount;
        if (!weights.TryGetValue(Flux2CheckpointConverter.ModalityEmbeddingKey, out Tensor? table))
            throw new KeyNotFoundException($"The checkpoint has no '{Flux2CheckpointConverter.ModalityEmbeddingKey}', which this Flux.2 variant needs.");
        if (table.Shape.Rank != 2 || table.Shape[0] != count || table.Shape[1] != hidden)
        {
            throw new InvalidOperationException(
                $"'{Flux2CheckpointConverter.ModalityEmbeddingKey}' is {table.Shape}; expected [{count}, {hidden}].");
        }
        Tensor f32 = TensorCasts.EnsureF32(table);
        try
        {
            float* source = (float*)f32.DataPointer;
            Tensor weight = new Tensor(new TensorShape(hidden, count), DType.F32);
            float* dest = (float*)weight.DataPointer;
            for (int m = 0; m < count; m++)
            {
                for (int d = 0; d < hidden; d++) dest[(long)d * count + m] = source[(long)m * hidden + d];
            }
            if (_f16Mode) weight.Fp8ScaleFactor *= ChromaF16.ResidualDamp;
            _modalityWeight = weight;
            Tensor[] selectors = new Tensor[count];
            for (int m = 0; m < count; m++)
            {
                selectors[m] = new Tensor(new TensorShape(1, count), DType.F32);
                Span<float> oneHot = new Span<float>((void*)selectors[m].DataPointer, count);
                oneHot.Clear();
                oneHot[m] = 1f;
            }
            _modalitySelectors = selectors;
            _zeroRow = new Tensor(new TensorShape(1, hidden), DType.F32);
            new Span<float>((void*)_zeroRow.DataPointer, hidden).Clear();
        }
        finally
        {
            if (!ReferenceEquals(f32, table)) f32.Dispose();
        }
    }

    private void ReleaseModalityRows()
    {
        if (_modalitySelectors is not null)
        {
            foreach (Tensor selector in _modalitySelectors) selector.Dispose();
            _modalitySelectors = null;
        }
        _modalityWeight?.Dispose();
        _modalityWeight = null;
        _zeroRow?.Dispose();
        _zeroRow = null;
    }

    private static void ExtractImageTokens(Tensor output, Tensor input, int batch, int txtSeqLen, int imgSeqLen, int dim)
    {
        float* inPtr = (float*)input.DataPointer;
        float* outPtr = (float*)output.DataPointer;
        int totalSeqLen = txtSeqLen + imgSeqLen;
        for (int b = 0; b < batch; b++)
        {
            long imgBytes = (long)imgSeqLen * dim * sizeof(float);
            Buffer.MemoryCopy(inPtr + b * totalSeqLen * dim + txtSeqLen * dim, outPtr + b * imgSeqLen * dim, imgBytes, imgBytes);
        }
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 0)
        {
            _xEmbedWeight = null;
            _contextEmbedWeight = null;
            _timestepLinear1Weight = null;
            _timestepLinear2Weight = null;
            _guidanceLinear1Weight = null;
            _guidanceLinear2Weight = null;
            _normOutLinearWeight = null;
            _projOutWeight = null;
        }
        if (_disposed == 1)
        {
            _latentFixed?.Dispose();
            _latentFixed = null;
            _sinFixed?.Dispose();
            _sinFixed = null;
            _guidanceSinFixed?.Dispose();
            _guidanceSinFixed = null;
            _graphVelocity?.Dispose();
            _graphVelocity = null;
            ReleaseModalityRows();
            ReleaseGridLayouts();
        }
        GC.SuppressFinalize(this);
    }
}
