using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Norm;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;

namespace HartsyInference.ThreeD.Models.Hunyuan3D;

/// <summary>Hunyuan3D-2 shape DiT: a <b>Flux</b> transformer over a VecSet latent, image-conditioned via joint attention to DINOv2-giant tokens, with <b>no RoPE</b> since a VecSet is permutation-invariant.</summary>
public sealed unsafe class Hunyuan3DDit : IHunyuan3DDenoiser
{
    // ── CUDA-graph step capture. The 48-block DiT forward is per-op-host-overhead-bound (GEMM_F16 = 0%);
    //    capturing the device-resident block loop once and replaying it with a single cuGraphLaunch per step
    //    collapses ~720 host launches/forward → ~0. The timestep-varying modulation vector is computed OUTSIDE
    //    capture and CopyInto'd into _vecFixed (stable address), so the graph captures ONCE and replays all steps
    //    (latent/cond geometry is fixed across the loop). Clean eager fallback on any capture failure. ──
    private const int GraphCaptureCall = 3;
    private Tensor? _imgFixed, _txtFixed, _vecFixed, _velFixed;
    private int _graphSigCalls;
    private bool _graphDead;
    private readonly StepGraphFailureBudget _captureFailures = new();

    private readonly Hunyuan3DConfig _cfg;
    private readonly Hunyuan3DDoubleBlock[] _double;
    private readonly Hunyuan3DSingleBlock[] _single;

    private Tensor? _latentInW, _latentInB;   // in_channels → Width
    private Tensor? _condInW, _condInB;        // CondDim → Width
    private Tensor? _timeIn1W, _timeIn1B;      // 256 → Width  (MLPEmbedder in_layer)
    private Tensor? _timeIn2W, _timeIn2B;      // Width → Width (MLPEmbedder out_layer)
    private Tensor? _guidIn1W, _guidIn1B;      // guidance_in.in_layer (guidance-distilled checkpoints only)
    private Tensor? _guidIn2W, _guidIn2B;      // guidance_in.out_layer
    private Tensor? _finalNormW;               // final_layer.adaLN_modulation.1 (Width → 2*Width)
    private Tensor? _finalNormB;
    private Tensor? _finalLinW, _finalLinB;    // final_layer.linear (Width → C)

    public Hunyuan3DConfig Config => _cfg;

    public Hunyuan3DDit(Hunyuan3DConfig cfg)
    {
        _cfg = cfg;
        _double = new Hunyuan3DDoubleBlock[cfg.DepthDouble];
        for (int i = 0; i < cfg.DepthDouble; i++) _double[i] = new Hunyuan3DDoubleBlock(cfg.Width, cfg.NumHeads, cfg.MlpDim);
        _single = new Hunyuan3DSingleBlock[cfg.DepthSingle];
        for (int i = 0; i < cfg.DepthSingle; i++) _single[i] = new Hunyuan3DSingleBlock(cfg.Width, cfg.NumHeads, cfg.MlpDim);
    }

    public void LoadWeights(IReadOnlyDictionary<string, Tensor> w, string prefix = "")
    {
        string p = prefix.Length == 0 ? "" : prefix + ".";
        _latentInW = F32(w[$"{p}latent_in.weight"]); _latentInB = F32(w[$"{p}latent_in.bias"]);
        _condInW = F32(w[$"{p}cond_in.weight"]); _condInB = F32(w[$"{p}cond_in.bias"]);
        _timeIn1W = F32(w[$"{p}time_in.in_layer.weight"]); _timeIn1B = F32(w[$"{p}time_in.in_layer.bias"]);
        _timeIn2W = F32(w[$"{p}time_in.out_layer.weight"]); _timeIn2B = F32(w[$"{p}time_in.out_layer.bias"]);
        if (_cfg.GuidanceEmbed)
        {
            _guidIn1W = F32(w[$"{p}guidance_in.in_layer.weight"]); _guidIn1B = F32(w[$"{p}guidance_in.in_layer.bias"]);
            _guidIn2W = F32(w[$"{p}guidance_in.out_layer.weight"]); _guidIn2B = F32(w[$"{p}guidance_in.out_layer.bias"]);
        }
        for (int i = 0; i < _double.Length; i++) _double[i].LoadWeights(w, $"{p}double_blocks.{i}");
        for (int i = 0; i < _single.Length; i++) _single[i].LoadWeights(w, $"{p}single_blocks.{i}");
        _finalNormW = F32(w[$"{p}final_layer.adaLN_modulation.1.weight"]); _finalNormB = F32(w[$"{p}final_layer.adaLN_modulation.1.bias"]);
        _finalLinW = F32(w[$"{p}final_layer.linear.weight"]); _finalLinB = F32(w[$"{p}final_layer.linear.bias"]);
    }

    public IEnumerable<Tensor> EnumerateWeights()
    {
        Tensor?[] head = [_latentInW, _latentInB, _condInW, _condInB, _timeIn1W, _timeIn1B, _timeIn2W, _timeIn2B,
            _finalNormW, _finalNormB, _finalLinW, _finalLinB, _guidIn1W, _guidIn1B, _guidIn2W, _guidIn2B];
        foreach (Tensor? t in head) if (t is not null) yield return t;
        foreach (Hunyuan3DDoubleBlock b in _double) foreach (Tensor t in b.EnumerateWeights()) yield return t;
        foreach (Hunyuan3DSingleBlock b in _single) foreach (Tensor t in b.EnumerateWeights()) yield return t;
    }

    /// <summary>Predicts the flow velocity for <paramref name="latent"/> <c>[B,N,C]</c> at <paramref name="timestep"/> ∈ [0,1], conditioned on DINOv2-giant tokens <paramref name="cond"/>.</summary>
    /// <param name="guidance">The guidance scale a guidance-distilled checkpoint embeds into the timestep vector; required for those checkpoints and refused for the others.</param>
    public Tensor Forward(IBackend backend, Tensor latent, Tensor cond, float timestep, float? guidance = null)
    {
        if (_cfg.GuidanceEmbed != guidance.HasValue)
        {
            throw new ArgumentException(_cfg.GuidanceEmbed
                ? "This checkpoint embeds the guidance scale; pass a guidance value."
                : "This checkpoint has no guidance embedding; run classifier-free guidance instead.", nameof(guidance));
        }
        int b = (int)latent.Shape[0], n = (int)latent.Shape[1], width = _cfg.Width;

        // latent_in: C → Width.
        Tensor img = new(new TensorShape(b, n, width), DType.F32);
        backend.Linear(img, latent, _latentInW!, _latentInB!);

        // cond_in: CondDim → Width.
        int scond = (int)cond.Shape[1];
        Tensor txt = new(new TensorShape(b, scond, width), DType.F32);
        backend.Linear(txt, cond, _condInW!, _condInB!);

        // time_in: MLPEmbedder(sinusoid(t*time_factor, 256)) → SiLU → Linear → [B, Width].
        Tensor tSin = new(new TensorShape(b, _cfg.TimestepEmbedDim), DType.F32);
        FluxTimestepEmbedding(tSin, timestep, b, _cfg.TimestepEmbedDim, _cfg.TimeFactor);
        Tensor t1 = new(new TensorShape(b, width), DType.F32); backend.Linear(t1, tSin, _timeIn1W!, _timeIn1B!); tSin.Dispose();
        Tensor t1a = new(t1.Shape, DType.F32); backend.Silu(t1a, t1); t1.Dispose();
        Tensor vec = new(new TensorShape(b, width), DType.F32); backend.Linear(vec, t1a, _timeIn2W!, _timeIn2B!); t1a.Dispose();
        if (guidance.HasValue)
        {
            // guidance_in(timestep_embedding(guidance)) is added to the timestep vector with the same sinusoid as the time.
            Tensor gSin = new(new TensorShape(b, _cfg.TimestepEmbedDim), DType.F32);
            FluxTimestepEmbedding(gSin, guidance.Value, b, _cfg.TimestepEmbedDim, _cfg.TimeFactor);
            Tensor g1 = new(new TensorShape(b, width), DType.F32); backend.Linear(g1, gSin, _guidIn1W!, _guidIn1B!); gSin.Dispose();
            Tensor g1a = new(g1.Shape, DType.F32); backend.Silu(g1a, g1); g1.Dispose();
            Tensor g2 = new(new TensorShape(b, width), DType.F32); backend.Linear(g2, g1a, _guidIn2W!, _guidIn2B!); g1a.Dispose();
            Tensor summed = new(vec.Shape, DType.F32); backend.Add(summed, vec, g2); vec.Dispose(); g2.Dispose();
            vec = summed;
        }

        // ── Step-graph path: capture the 48-block loop + final layer once, replay per step. img/txt/vec (the only
        //    per-step-varying inputs, incl. the timestep) are refreshed into fixed buffers via CopyInto BEFORE each
        //    launch, so the captured region reads stable device addresses. Geometry (n, scond) is fixed across the
        //    denoise loop → captured once. Falls back to eager cleanly on any capture failure. ──
        bool graphMode = DitStepGraph.EnabledDefaultOn && backend.StepGraphSupported && !_graphDead;
        if (graphMode)
        {
            using (img)
            using (txt)
            using (vec)
                RefreshGraphInputs(backend, img, txt, vec);
            _graphSigCalls++;

            if (backend.StepGraphReady && _graphSigCalls > GraphCaptureCall)
            {
                backend.StepGraphLaunch();
                return CopyOut(backend);
            }

            bool capture = _graphSigCalls == GraphCaptureCall;
            if (capture) backend.StepGraphBegin();
            try
            {
                RunBlocksIntoFixed(backend, n, scond);
            }
            catch (Exception ex) when (capture)
            {
                backend.StepGraphReset(); _graphDead = _captureFailures.RecordFailure();
                HartsyInference.Core.Logging.Logs.Warning($"[Hunyuan3D graph] capture invalidated — eager fallback: {ex.Message}");
                RunBlocksIntoFixed(backend, n, scond);
                return CopyOut(backend);
            }
            if (capture)
            {
                try { backend.StepGraphEndAndLaunch(); HartsyInference.Core.Logging.Logs.Info("[Hunyuan3D graph] DiT forward (48 blocks + final) captured; replaying via cuGraphLaunch."); }
                catch (Exception ex)
                {
                    backend.StepGraphReset(); _graphDead = _captureFailures.RecordFailure();
                    HartsyInference.Core.Logging.Logs.Warning($"[Hunyuan3D graph] capture failed — eager fallback: {ex.Message}");
                    RunBlocksIntoFixed(backend, n, scond);
                }
            }
            return CopyOut(backend);
        }

        Tensor velocity = RunBlocks(backend, img, txt, vec, n, scond, ownInputs: true);
        vec.Dispose();
        return velocity;
    }

    /// <summary>The device-resident block loop + final layer, shared by the eager and graph-capture paths; when <paramref name="ownInputs"/> is false the initial img/txt are fixed buffers not disposed on first use.</summary>
    private Tensor RunBlocks(IBackend backend, Tensor img, Tensor txt, Tensor vec, int n, int scond, bool ownInputs)
    {
        int b = (int)img.Shape[0], width = _cfg.Width;

        // F16 hot path (numerics.ditF16): one cast into F16 at the block-loop boundary — the double/single blocks
        // dtype-follow their input, so the whole loop runs in F16 (half the HBM traffic + F16 tensor-core GEMMs).
        // The timestep-modulation vec stays F32; the final layer casts back to F32 below. Matches Python fp16.
        // The CPU linear kernels require F32 inputs and outputs even when the GPU fast path is enabled.
        if (backend.SupportsF16Activations && DitDtype.Act == DType.F16)
        {
            Tensor imgF = new(img.Shape, DType.F16); backend.CastToF16(imgF, img);
            Tensor txtF = new(txt.Shape, DType.F16); backend.CastToF16(txtF, txt);
            if (ownInputs) { img.Dispose(); txt.Dispose(); }
            img = imgF; txt = txtF; ownInputs = true;
        }

        bool ownImg = ownInputs, ownTxt = ownInputs;
        foreach (Hunyuan3DDoubleBlock block in _double)
        {
            (Tensor ni, Tensor nt) = block.Forward(backend, img, txt, vec);
            if (ownImg) img.Dispose();
            if (ownTxt) txt.Dispose();
            img = ni; txt = nt; ownImg = ownTxt = true;
        }

        // Single stream over concat[txt, img] (txt FIRST); then drop the txt prefix (B=1 → contiguous rows).
        Tensor joint = new(new TensorShape(b, scond + n, width), img.DType); backend.Concat(joint, [txt, img], 1);
        if (ownImg) img.Dispose();
        if (ownTxt) txt.Dispose();
        foreach (Hunyuan3DSingleBlock block in _single)
        {
            Tensor nj = block.Forward(backend, joint, vec);
            joint.Dispose(); joint = nj;
        }
        Tensor latentOut = new(new TensorShape(b, n, width), joint.DType); backend.SliceRows(latentOut, joint, scond);
        joint.Dispose();
        if (latentOut.DType != DType.F32)
        {
            Tensor lo32 = new(latentOut.Shape, DType.F32); backend.CastToF32(lo32, latentOut); latentOut.Dispose(); latentOut = lo32;
        }

        // final_layer (LastLayer): shift,scale = chunk(adaLN(vec)) — SHIFT FIRST; x=(1+scale)·norm(x)+shift; linear→C.
        Tensor[] fm = Hunyuan3DGpuOps.ModParams(backend, vec, _finalNormW!, _finalNormB!, 2, width);   // fm[0]=shift, fm[1]=scale
        Tensor modOut = new(latentOut.Shape, DType.F32); backend.NormModulate(NormModulateCall.Rows(modOut, latentOut, NormKind.LayerNorm, 1e-6f).WithModulation(ModulationSpec.Broadcast(latentOut, fm[1], fm[0], ScaleMode.OnePlus)));
        latentOut.Dispose(); fm[0].Dispose(); fm[1].Dispose();
        Tensor velocity = new(new TensorShape(b, n, _cfg.LatentChannels), DType.F32);
        backend.Linear(velocity, modOut, _finalLinW!, _finalLinB!);
        modOut.Dispose();
        return velocity;
    }

    /// <summary>Refreshes the graph's fixed inputs. A different view count changes the conditioning length.</summary>
    internal void RefreshGraphInputs(IBackend backend, Tensor img, Tensor txt, Tensor vec)
    {
        // CopyInto copies the destination's full byte count. Reset before replacing any captured address.
        if (_imgFixed is null || _imgFixed.Shape != img.Shape || _txtFixed is null || _txtFixed.Shape != txt.Shape
            || _vecFixed is null || _vecFixed.Shape != vec.Shape || _velFixed is null || !ReferenceEquals(backend.StepGraphOwner, this))
        {
            backend.StepGraphReset();
            ReleaseGraphBuffers();
            _imgFixed = new Tensor(img.Shape, DType.F32);
            _txtFixed = new Tensor(txt.Shape, DType.F32);
            _vecFixed = new Tensor(vec.Shape, DType.F32);
            _velFixed = new Tensor(new TensorShape(img.Shape[0], img.Shape[1], _cfg.LatentChannels), DType.F32);
            backend.StepGraphOwner = this;
        }
        backend.CopyInto(_imgFixed, img);
        backend.CopyInto(_txtFixed, txt);
        backend.CopyInto(_vecFixed, vec);
    }

    /// <summary>Drops the captured graph before releasing the fixed buffers and the block weights it references.</summary>
    public void InvalidateStepGraph(IBackend backend)
    {
        ArgumentNullException.ThrowIfNull(backend);
        try
        {
            if (ReferenceEquals(backend.StepGraphOwner, this))
            {
                backend.StepGraphOwner = null;
                backend.StepGraphReset();
            }
        }
        finally
        {
            ReleaseGraphBuffers();
        }
    }

    private void ReleaseGraphBuffers()
    {
        _graphSigCalls = 0;
        if (_imgFixed is null) return;
        Tensor?[] buffers = [_imgFixed, _txtFixed, _vecFixed, _velFixed];
        _imgFixed = _txtFixed = _vecFixed = _velFixed = null;
        Exception? first = null;
        foreach (Tensor? buffer in buffers)
        {
            try { buffer?.Dispose(); }
            catch (Exception failure) { first ??= failure; }
        }
        if (first is not null) System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(first).Throw();
    }

    /// <summary>Runs the block loop over the fixed input buffers and lands the velocity in a stable, non-graph-owned buffer so replay's output survives the graph-memory auto-free.</summary>
    private void RunBlocksIntoFixed(IBackend backend, int n, int scond)
    {
        using Tensor v = RunBlocks(backend, _imgFixed!, _txtFixed!, _vecFixed!, n, scond, ownInputs: false);
        backend.CopyInto(_velFixed!, v);
    }

    /// <summary>Returns a fresh copy of the captured-graph velocity buffer so the caller may dispose it freely while the fixed buffer persists across steps.</summary>
    private Tensor CopyOut(IBackend backend)
    {
        Tensor o = new(_velFixed!.Shape, DType.F32);
        try
        {
            backend.CopyInto(o, _velFixed!);
            return o;
        }
        catch
        {
            o.Dispose();
            throw;
        }
    }

    // hy3dgen passes time_factor as the max_period positional arg, so BOTH the t-scale and frequency base
    // are TimeFactor (1000) — NOT the usual 10000 default.
    private static void FluxTimestepEmbedding(Tensor outp, float timestep, int batch, int dim, float timeFactor)
    {
        float* p = (float*)outp.DataPointer;
        int half = dim / 2;
        float tt = timestep * timeFactor;
        float logMax = MathF.Log(timeFactor);   // max_period == time_factor (== 1000) in the hy3dgen call
        for (int bb = 0; bb < batch; bb++)
        {
            float* row = p + (long)bb * dim;
            for (int i = 0; i < half; i++)
            {
                float freq = MathF.Exp(-logMax * i / half);
                float a = tt * freq;
                row[i] = MathF.Cos(a);
                row[half + i] = MathF.Sin(a);
            }
        }
    }

    internal static Tensor F32(Tensor t) => TensorCasts.EnsureF32(t);
}
