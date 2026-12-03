namespace HartsyInference.Core.Configuration;

/// <summary>Tracing, dumps, probes and profiling. None of these change generated output.</summary>
/// <remarks>Generated from the pre-migration call sites; defaults and grammars are those the code already had.</remarks>
public static partial class EngineKnobs
{
    /// <summary>Prints per-stage wall-clock timings (with a device sync) for the Hunyuan3D and TripoSR mesh pipelines.</summary>
    public static readonly Knob<bool> ThreeDPhase =
        Bool("diagnostics.threeDPhase", false, KnobScope.Runtime, KnobDomain.Diagnostics, "Prints per-stage wall-clock timings (with a device sync) for the Hunyuan3D and TripoSR mesh pipelines.");

    /// <summary>Directory where Wan-Animate's first forward writes per-stage tensor dumps; unset disables dumping.</summary>
    public static readonly Knob<string?> AnimateDump =
        Str("diagnostics.animateDump", null, KnobScope.Runtime, KnobDomain.Diagnostics, "Directory where Wan-Animate's first forward writes per-stage tensor dumps; unset disables dumping.");

    /// <summary>File where a MovieRoll run writes its text features, for a reference run that cannot run the text encoders itself.</summary>
    public static readonly Knob<string?> MovieRollDumpText =
        Str("diagnostics.movieRollDumpText", null, KnobScope.Runtime, KnobDomain.Diagnostics, "File where a MovieRoll run writes its text features as safetensors (qwen [1, tokens, 3584], and byt5 [1, tokens, 1472] when the prompt has quoted glyph text), so a reference run can use them; unset writes nothing.");

    /// <summary>File where a MovieRoll run writes the clean latents it sampled, so the decode can be rerun on its own.</summary>
    public static readonly Knob<string?> MovieRollDumpLatents =
        Str("diagnostics.movieRollDumpLatents", null, KnobScope.Runtime, KnobDomain.Diagnostics, "File where a MovieRoll run writes its sampled latents ([1, 32, T, H, W], before the VAE's unscale) as safetensors under the key latents, so the decode can be rerun alone (MovieRollDecodeLatentsTests); unset writes nothing.");

    /// <summary>Directory to write the Wan-Animate rendered pose-skeleton frames as PPMs before they are VAE-encoded.</summary>
    public static readonly Knob<string?> AnimatePoseDump =
        Str("diagnostics.animatePoseDump", null, KnobScope.Runtime, KnobDomain.Diagnostics, "Directory to write the Wan-Animate rendered pose-skeleton frames as PPMs before they are VAE-encoded.");

    /// <summary>Directory where CUDA attention calls of at least 1024 query rows and keys are listed per shape, and the calls
    /// <see cref="AttentionCaptureCalls"/> names have four heads of Q (512 rows), K and V written; unset captures nothing.</summary>
    public static readonly Knob<string?> AttentionCaptureDir =
        Str("diagnostics.attentionCaptureDir", null, KnobScope.Runtime, KnobDomain.Diagnostics, "Directory where CUDA attention calls of at least 1024 query rows and keys are listed per shape (calls.tsv), and the calls diagnostics.attentionCaptureCalls names have four heads of Q, K and V written; unset captures nothing.");

    /// <summary>Ordinals, per call shape, of the attention calls <see cref="AttentionCaptureDir"/> writes, comma-separated; an entry
    /// <c>text@n</c> applies only to the shapes whose calls.tsv name contains <c>text</c>. Ordinals count eager calls in one process,
    /// and a call a row re-issues through another entry (the token-major permute row) is counted under both shapes. A bias is
    /// recorded in meta.json, not written.</summary>
    public static readonly Knob<string?> AttentionCaptureCalls =
        Str("diagnostics.attentionCaptureCalls", null, KnobScope.Runtime, KnobDomain.Diagnostics, "Ordinals, per call shape, of the attention calls diagnostics.attentionCaptureDir writes, comma-separated; text@n limits an entry to the shapes containing text; unset only lists them.");

    /// <summary>Throws instead of falling back when a CUDA helper resolves state ambient-lessly with 2+ backends live.</summary>
    public static readonly Knob<bool> AssertAmbient =
        Bool("diagnostics.assertAmbient", false, KnobScope.Runtime, KnobDomain.Diagnostics, "Throws instead of falling back when a CUDA helper resolves state ambient-lessly with 2+ backends live.");

    /// <summary>Logs min/max/NaN/Inf of Chroma F16 block intermediates (D2H-draining) to locate F16 overflow sites.</summary>
    public static readonly Knob<bool> ChromaF16trace =
        Bool("diagnostics.chromaF16trace", false, KnobScope.Runtime, KnobDomain.Diagnostics, "Logs min/max/NaN/Inf of Chroma F16 block intermediates (D2H-draining) to locate F16 overflow sites.");

    /// <summary>The teacher-forced denoiser probe: <c>record</c> writes the denoiser's conditioning, and its inputs and outputs at
    /// the probed steps; <c>replay</c> takes the recorded conditioning, runs one more forward at each probed step on the recorded
    /// inputs and reports its distance from the recorded outputs. One generation per process (the CLI): replay overwrites the
    /// conditioning tensors in place, so a long-lived host's conditioning cache would keep the record's values.</summary>
    public static readonly Knob<string?> DenoiserProbe =
        Str("diagnostics.denoiserProbe", null, KnobScope.Runtime, KnobDomain.Diagnostics, "Teacher-forced denoiser probe: record writes the conditioning and the denoiser's inputs and outputs at the probed steps; replay takes that conditioning and runs one more forward per probed step on the recorded inputs, reporting the distance. One generation per process (the CLI): replay overwrites conditioning in place. Unset disables it.");

    /// <summary>Directory of the denoiser probe's record: written by <c>record</c>, read by <c>replay</c>.</summary>
    public static readonly Knob<string?> DenoiserProbeDir =
        Str("diagnostics.denoiserProbeDir", null, KnobScope.Runtime, KnobDomain.Diagnostics, "Directory of the denoiser probe's record: written by record, read by replay.");

    /// <summary>Directory the denoiser probe's replay writes its outputs and probe.tsv to; unset means <c>replay</c> under the record.</summary>
    public static readonly Knob<string?> DenoiserProbeOut =
        Str("diagnostics.denoiserProbeOut", null, KnobScope.Runtime, KnobDomain.Diagnostics, "Directory the denoiser probe's replay writes its outputs and probe.tsv to; unset means replay/ under the record.");

    /// <summary>Steps the denoiser probe takes: comma-separated indices or first, mid, last, or all; unset means first,mid,last.</summary>
    public static readonly Knob<string?> DenoiserProbeSteps =
        Str("diagnostics.denoiserProbeSteps", null, KnobScope.Runtime, KnobDomain.Diagnostics, "Steps the denoiser probe takes: comma-separated indices or first, mid, last, or all; unset means first,mid,last.");

    /// <summary>Adds per-block device syncs around the Ideogram 4 attention/MLP sublayers and accumulates their timings.</summary>
    public static readonly Knob<bool> DitProfile =
        Bool("diagnostics.ditProfile", false, KnobScope.Runtime, KnobDomain.Diagnostics, "Adds per-block device syncs around the Ideogram 4 attention/MLP sublayers and accumulates their timings.");

    /// <summary>Enables sync-bracketed attn/qkv/ffn timers in F5-TTS DiT blocks plus a per-generation sample-loop timing line.</summary>
    public static readonly Knob<bool> F5Profile =
        Bool("diagnostics.f5Profile", false, KnobScope.Runtime, KnobDomain.Diagnostics, "Enables sync-bracketed attn/qkv/ffn timers in F5-TTS DiT blocks plus a per-generation sample-loop timing line.");

    /// <summary>Directory for raw F32 per-stage .bin dumps of the FLite transformer's first forward, for the Python oracle.</summary>
    public static readonly Knob<string?> FliteDump =
        Str("diagnostics.fliteDump", null, KnobScope.Runtime, KnobDomain.Diagnostics, "Directory for raw F32 per-stage .bin dumps of the FLite transformer's first forward, for the Python oracle.");

    /// <summary>Logs per-stage absmax of the F-Lite transformer on the first forward, host-syncing at each probe.</summary>
    public static readonly Knob<bool> FliteProbe =
        Bool("diagnostics.fliteProbe", false, KnobScope.Runtime, KnobDomain.Diagnostics, "Logs per-stage absmax of the F-Lite transformer on the first forward, host-syncing at each probe.");

    /// <summary>Re-enables Flux's per-tensor min/max/mean/NaN host scans, each a forced D2H sync in the denoise loop.</summary>
    public static readonly Knob<bool> FluxStats =
        Bool("diagnostics.fluxStats", false, KnobScope.Runtime, KnobDomain.Diagnostics, "Re-enables Flux's per-tensor min/max/mean/NaN host scans, each a forced D2H sync in the denoise loop.");

    /// <summary>File path for a cuGraphDebugDotPrint dump of each captured CUDA graph; unset skips the dump.</summary>
    public static readonly Knob<string?> GraphDot =
        Str("diagnostics.graphDot", null, KnobScope.Runtime, KnobDomain.Diagnostics, "File path for a cuGraphDebugDotPrint dump of each captured CUDA graph; unset skips the dump.");

    /// <summary>Logs the captured CUDA graph's node-type histogram and any H2D cache miss that happens inside capture.</summary>
    public static readonly Knob<bool> GraphDump =
        Bool("diagnostics.graphDump", false, KnobScope.Runtime, KnobDomain.Diagnostics, "Logs the captured CUDA graph's node-type histogram and any H2D cache miss that happens inside capture.");

    /// <summary>Logs which architecture predicate disqualified a model from CUDA-graph decode capture.</summary>
    public static readonly Knob<bool> GraphGateLog =
        Bool("diagnostics.graphGateLog", false, KnobScope.Runtime, KnobDomain.Diagnostics, "Logs which architecture predicate disqualified a model from CUDA-graph decode capture.");

    /// <summary>Logs the first host-to-device weight-cache misses with shape, dtype and byte count.</summary>
    public static readonly Knob<bool> H2dTrace =
        Bool("diagnostics.h2dTrace", false, KnobScope.Runtime, KnobDomain.Diagnostics, "Logs the first host-to-device weight-cache misses with shape, dtype and byte count.");

    /// <summary>Directory for raw per-stage tensor dumps from the MiniMax-H3 video denoise loop.</summary>
    public static readonly Knob<string?> H3Dump =
        Str("diagnostics.h3Dump", null, KnobScope.Runtime, KnobDomain.Diagnostics, "Directory for raw per-stage tensor dumps from the MiniMax-H3 video denoise loop.");

    /// <summary>Logs min/max/mean/rms of MiniMax-H3 tensors at each conditioning and denoise stage.</summary>
    public static readonly Knob<bool> H3Probe =
        Bool("diagnostics.h3Probe", false, KnobScope.Runtime, KnobDomain.Diagnostics, "Logs min/max/mean/rms of MiniMax-H3 tensors at each conditioning and denoise stage.");

    /// <summary>Reports max|V| per MiniMax-H3 block against F16's 65504 ceiling via a host-side synchronizing scan.</summary>
    public static readonly Knob<bool> H3Vprobe =
        Bool("diagnostics.h3Vprobe", false, KnobScope.Runtime, KnobDomain.Diagnostics, "Reports max|V| per MiniMax-H3 block against F16's 65504 ceiling via a host-side synchronizing scan.");

    /// <summary>Logs first-forward absmax/rms of HiDream residual streams (host sync) to judge F16-activation viability.</summary>
    public static readonly Knob<bool> HidreamProbe =
        Bool("diagnostics.hidreamProbe", false, KnobScope.Runtime, KnobDomain.Diagnostics, "Logs first-forward absmax/rms of HiDream residual streams (host sync) to judge F16-activation viability.");

    /// <summary>Directory for raw F32 dumps of LTX-2 audio-stage tensors plus shape sidecars, for reference decoding.</summary>
    public static readonly Knob<string?> Ltx2AudioDump =
        Str("diagnostics.ltx2AudioDump", null, KnobScope.Runtime, KnobDomain.Diagnostics, "Directory for raw F32 dumps of LTX-2 audio-stage tensors plus shape sidecars, for reference decoding.");

    /// <summary>Logs absmax/rms/NaN stats for LTX-2 transformer blocks, VAE decode stages and pipeline stage outputs.</summary>
    public static readonly Knob<bool> Ltx2Probe =
        Bool("diagnostics.ltx2Probe", false, KnobScope.Runtime, KnobDomain.Diagnostics, "Logs absmax/rms/NaN stats for LTX-2 transformer blocks, VAE decode stages and pipeline stage outputs.");

    /// <summary>Directory for raw f32 dumps of Mllama vision-encoder stage tensors; unset skips them.</summary>
    public static readonly Knob<string?> MllamaDump =
        Str("diagnostics.mllamaDump", null, KnobScope.Runtime, KnobDomain.Diagnostics, "Directory for raw f32 dumps of Mllama vision-encoder stage tensors; unset skips them.");

    /// <summary>Suppresses the CLI's inline half-block terminal image preview.</summary>
    public static readonly Knob<bool> NoImage =
        Bool("diagnostics.noImage", false, KnobScope.Runtime, KnobDomain.Diagnostics, "Suppresses the CLI's inline half-block terminal image preview.");

    /// <summary>Sync-bracketed per-phase GPU timers (SDPA, attention rest, MLP, mod/norm) for the Oasis DiT eager path.</summary>
    public static readonly Knob<bool> OasisPhase =
        Bool("diagnostics.oasisPhase", false, KnobScope.Runtime, KnobDomain.Diagnostics, "Sync-bracketed per-phase GPU timers (SDPA, attention rest, MLP, mod/norm) for the Oasis DiT eager path.");

    /// <summary>Times the Orpheus TTS decode loop's logits/sample/forward phases with per-step device syncs.</summary>
    public static readonly Knob<bool> OrpheusProf =
        Bool("diagnostics.orpheusProf", false, KnobScope.Runtime, KnobDomain.Diagnostics, "Times the Orpheus TTS decode loop's logits/sample/forward phases with per-step device syncs.");

    /// <summary>Enables the per-label CPU wall-time accumulator over every NvtxRange-wrapped op.</summary>
    public static readonly Knob<bool> Profile =
        Bool("diagnostics.profile", false, KnobScope.Runtime, KnobDomain.Diagnostics, "Enables the per-label CPU wall-time accumulator over every NvtxRange-wrapped op.");

    /// <summary>Enables the model stage timer (<see cref="Backends.StageProfiler"/>), which syncs the device around each stage. Independent of
    /// <see cref="Profile"/>, so turning the per-op table on does not add those syncs.</summary>
    public static readonly Knob<bool> StageProfile =
        Bool("diagnostics.stageProfile", false, KnobScope.Runtime, KnobDomain.Diagnostics, "Enables the device-synced model stage timer (StageProfiler), which syncs the device around each model stage.");

    /// <summary>Dumps the accumulated per-op profile table at every backend Sync (per generation) to diagnostics.profileOut.</summary>
    public static readonly Knob<bool> ProfileEach =
        Bool("diagnostics.profileEach", false, KnobScope.Runtime, KnobDomain.Diagnostics, "Dumps the accumulated per-op profile table at every backend Sync (per generation) to diagnostics.profileOut.");

    /// <summary>Enables the sub-op NVTX/wall-time ranges (PushFine) nested inside already-profiled ops.</summary>
    public static readonly Knob<bool> ProfileFine =
        Bool("diagnostics.profileFine", false, KnobScope.Runtime, KnobDomain.Diagnostics, "Enables the sub-op NVTX/wall-time ranges (PushFine) nested inside already-profiled ops.");

    /// <summary>Base file path for NVTX profile dumps, replacing the default /tmp/hartsy_profile.txt.</summary>
    public static readonly Knob<string?> ProfileOut =
        Str("diagnostics.profileOut", null, KnobScope.Runtime, KnobDomain.Diagnostics, "Base file path for NVTX profile dumps, replacing the default /tmp/hartsy_profile.txt.");

    /// <summary>Splits selected NVTX/profiler op labels by tensor shape so one label's total breaks down by call regime.</summary>
    public static readonly Knob<bool> ProfileShapes =
        Bool("diagnostics.profileShapes", false, KnobScope.Runtime, KnobDomain.Diagnostics, "Splits selected NVTX/profiler op labels by tensor shape so one label's total breaks down by call regime.");

    /// <summary>Syncs the compute stream at each NVTX range Dispose so per-op timing is GPU time; serializes the pipeline.</summary>
    public static readonly Knob<bool> ProfileSync =
        Bool("diagnostics.profileSync", false, KnobScope.Runtime, KnobDomain.Diagnostics, "Syncs the compute stream at each NVTX range Dispose so per-op timing is GPU time; serializes the pipeline.");

    /// <summary>Logs inpaint mask-blend agreement stats per step in the SDXL pipeline (host scan of the latent).</summary>
    public static readonly Knob<bool> SdxlDebug =
        Bool("diagnostics.sdxlDebug", false, KnobScope.Runtime, KnobDomain.Diagnostics, "Logs inpaint mask-blend agreement stats per step in the SDXL pipeline (host scan of the latent).");

    /// <summary>Logs per-layer absmax of the Llama-style text encoder's hidden stream, forcing a host sync per layer.</summary>
    public static readonly Knob<bool> TeProbe =
        Bool("diagnostics.teProbe", false, KnobScope.Runtime, KnobDomain.Diagnostics, "Logs per-layer absmax of the Llama-style text encoder's hidden stream, forcing a host sync per layer.");

    /// <summary>Forces the CLI's assumed terminal background (light/dark) instead of sniffing COLORFGBG.</summary>
    public static readonly Knob<string?> Theme =
        Str("diagnostics.theme", null, KnobScope.Runtime, KnobDomain.Diagnostics, "Forces the CLI's assumed terminal background (light/dark) instead of sniffing COLORFGBG.");

    /// <summary>Enables per-tile/per-image min/max/mean host scans in the VAE decoder (black-tile bring-up instrumentation).</summary>
    public static readonly Knob<bool> VaeStats =
        Bool("diagnostics.vaeStats", false, KnobScope.Runtime, KnobDomain.Diagnostics, "Enables per-tile/per-image min/max/mean host scans in the VAE decoder (black-tile bring-up instrumentation).");

    /// <summary>Logs per-stage min/max/mean/NaN stats through the NormalBAE and UperNet segmentation forwards.</summary>
    public static readonly Knob<bool> VisionProbe =
        Bool("diagnostics.visionProbe", false, KnobScope.Runtime, KnobDomain.Diagnostics, "Logs per-stage min/max/mean/NaN stats through the NormalBAE and UperNet segmentation forwards.");

    /// <summary>Prints mean/maxabs stats for VLM vision-encoder stages and the spliced image embeddings to stderr.</summary>
    public static readonly Knob<bool> VlmDebug =
        Bool("diagnostics.vlmDebug", false, KnobScope.Runtime, KnobDomain.Diagnostics, "Prints mean/maxabs stats for VLM vision-encoder stages and the spliced image embeddings to stderr.");

    /// <summary>Directory for raw f32 per-stage dumps of the Qwen2.5-VL and LLaVA-NeXT vision encoders.</summary>
    public static readonly Knob<string?> VlmDump =
        Str("diagnostics.vlmDump", null, KnobScope.Runtime, KnobDomain.Diagnostics, "Directory for raw f32 per-stage dumps of the Qwen2.5-VL and LLaVA-NeXT vision encoders.");

    /// <summary>Logs per-step velocity/latent stats and free-VRAM for the Wan video and Wan-S2V pipelines.</summary>
    public static readonly Knob<bool> WanDebug =
        Bool("diagnostics.wanDebug", false, KnobScope.Runtime, KnobDomain.Diagnostics, "Logs per-step velocity/latent stats and free-VRAM for the Wan video and Wan-S2V pipelines.");

    /// <summary>File path to append per-block device-memory readings to during the Wan video transformer forward;
    /// <see cref="VramTrace"/> covers the same points.</summary>
    public static readonly Knob<string?> WanVram =
        Str("diagnostics.wanVram", null, KnobScope.Runtime, KnobDomain.Diagnostics, "File path to append per-block device-memory readings to during the Wan video transformer forward; diagnostics.vramTrace covers the same points.");

    /// <summary>File path to append labelled device-memory readings to: driver free and used bytes, the allocator pool's reserved
    /// and used bytes, and the resident weight and activation bytes, each after a device sync. Unset disables the trace.</summary>
    public static readonly Knob<string?> VramTrace =
        Str("diagnostics.vramTrace", null, KnobScope.Runtime, KnobDomain.Diagnostics, "File path to append labelled device-memory readings to (driver free/used, allocator pool reserved/used, resident weights and activations), each after a device sync, at the phase, step and block points a model records (SANA-WM, Wan); unset disables it.");

    /// <summary>A float32 C-order <c>.npy</c> that replaces the seeded starting noise of a Fibo 2.0 generation, for the diffusers parity check.
    /// Diagnostic only: the file's shape, dtype and order are checked, a mismatch fails the run, and each use logs a warning.</summary>
    public static readonly Knob<string?> Fibo2NoiseNpy =
        Str("diagnostics.fibo2NoiseNpy", null, KnobScope.Runtime, KnobDomain.Diagnostics,
            "Path to a float32 C-order .npy that replaces the seeded starting noise of Fibo 2.0 generations (diffusers parity). Unset draws the seeded noise.");

    /// <summary>Directory where a Fibo 2.0 edit (RMBG 3.0 included) writes its stages as float32 <c>.npy</c> for the diffusers comparison:
    /// <c>text_bundles</c> (<c>[1, tokens, 6 · 3 · 2560]</c>, bundle-major), <c>reference_latent_{i}</c>, <c>sigmas</c>, <c>step{i}_velocity</c>,
    /// <c>step{i}_latent</c> and <c>decoded</c> (<c>[1, 3, H, W]</c>). Each write reads a tensor back to the host. Unset writes nothing.</summary>
    public static readonly Knob<string?> Fibo2StageDump =
        Str("diagnostics.fibo2StageDump", null, KnobScope.Runtime, KnobDomain.Diagnostics,
            "Directory for a Fibo 2.0 edit's stages as float32 .npy (text_bundles, reference_latent_N, sigmas, stepN_velocity, stepN_latent, decoded), for the diffusers comparison; unset writes nothing.");

    /// <summary>A float32 C-order <c>.npy</c> that replaces the initial noise of a LongCat video or avatar generation, for reference comparisons.
    /// A path containing <c>{segment}</c> names one file per segment of an avatar chain, 0 the first, and every one is required. A later segment's
    /// file holds its whole run, <c>[1, C, 1 + context + new latents, H, W]</c>; the reference and context frames at its front are overwritten by
    /// the conditioning.</summary>
    public static readonly Knob<string?> LongCatNoiseNpy =
        Str("diagnostics.longcatNoiseNpy", null, KnobScope.Runtime, KnobDomain.Diagnostics,
            "Path to a float32 C-order .npy [1, C, T, H, W] that replaces the initial noise of LongCat generations (the first segment of a chain); with {segment} in the path, one file per segment, later ones holding the whole run (reference and context frames included). Unset draws the seeded noise.");

    /// <summary>Directory where a LongCat avatar generation writes its step-0 conditioning as float32 .npy under the reference's names (text_embeddings_step00,
    /// text_mask_step00, audio_embedding_step00, input_latent_step00, speech_16k_mono_step00). The last generation's files overwrite the earlier ones.
    /// Unset writes nothing.</summary>
    public static readonly Knob<string?> LongCatConditioningDump =
        Str("diagnostics.longcatConditioningDump", null, KnobScope.Runtime, KnobDomain.Diagnostics,
            "Directory for the LongCat avatar's step-0 conditioning as float32 .npy (text_embeddings_step00, text_mask_step00, audio_embedding_step00, "
            + "input_latent_step00, speech_16k_mono_step00); unset writes nothing.");

    /// <summary>Directory whose reference-named .npy files replace the matching step-0 conditioning of a LongCat avatar generation; a file that is absent
    /// keeps the engine's tensor. The element count of each file must match the engine's tensor; its shape may differ.</summary>
    public static readonly Knob<string?> LongCatConditioningSubstitute =
        Str("diagnostics.longcatConditioningSubstitute", null, KnobScope.Runtime, KnobDomain.Diagnostics,
            "Directory of float32 .npy files (text_embeddings_step00, text_mask_step00, audio_embedding_step00, input_latent_step00, "
            + "speech_16k_mono_step00) that replace the matching step-0 conditioning of LongCat avatar generations; absent files keep the engine's tensor.");

    /// <summary>Directory for the LongCat avatar DiT's probe tensors of the first denoise step of the first call; unset writes nothing.</summary>
    public static readonly Knob<string?> LongCatProbeDump =
        Str("diagnostics.longcatProbeDump", null, KnobScope.Runtime, KnobDomain.Diagnostics,
            "Directory for the LongCat avatar DiT's probe tensors at the first denoise step of the first call: call00_probe_<name>.npy for the embedders, "
            + "the RoPE tables, every block's output (block{i}.out) and, for the blocks named by diagnostics.longcatProbeBlocks, each stage. Unset writes nothing.");

    /// <summary>Block indices (comma-separated, e.g. <c>0,1,47</c>) whose every stage is dumped by <c>diagnostics.longcatProbeDump</c>; the block
    /// outputs are always dumped. Unset dumps no stage inside a block.</summary>
    public static readonly Knob<string?> LongCatProbeBlocks =
        Str("diagnostics.longcatProbeBlocks", null, KnobScope.Runtime, KnobDomain.Diagnostics,
            "Comma-separated block indices whose every probe stage is dumped by diagnostics.longcatProbeDump; unset dumps only the block outputs.");

    /// <summary>Pins the resident prefix (blocks kept on the device) of a streaming scope to this count instead of the free-memory sizing; a
    /// diagnostic for comparing a resident run with a streamed one. Unset keeps the planner's sizing.</summary>
    public static readonly Knob<int?> StreamResidentPrefix =
        IntOverride("diagnostics.streamResidentPrefix", KnobScope.Runtime, KnobDomain.Diagnostics,
            "Pins the streaming scope's resident prefix to this block count (clamped to the block count) instead of the free-memory sizing; unset keeps the sizing.");

    /// <summary>Directory for the per-step dump of the LongCat avatar denoise loop; unset writes nothing and reads nothing back.</summary>
    public static readonly Knob<string?> LongCatStepDump =
        Str("diagnostics.longcatStepDump", null, KnobScope.Runtime, KnobDomain.Diagnostics,
            "Directory for the LongCat avatar denoise loop's per-step .npy dump (call{n}_step{i}_t, _noise, _latent); unset writes nothing.");

    /// <summary>Directory for a safetensors dump of every YuE decode-stage intermediate, for Python reference parity.</summary>
    public static readonly Knob<string?> YueDump =
        Str("diagnostics.yueDump", null, KnobScope.Runtime, KnobDomain.Diagnostics, "Directory for a safetensors dump of every YuE decode-stage intermediate, for Python reference parity.");

    /// <summary>Accumulates proj+D2H / host-argmax / feed-queue timings across YuE stage-2 residual decode frames.</summary>
    public static readonly Knob<bool> YueProfile =
        Bool("diagnostics.yueProfile", false, KnobScope.Runtime, KnobDomain.Diagnostics, "Accumulates proj+D2H / host-argmax / feed-queue timings across YuE stage-2 residual decode frames.");

    /// <summary>Directory for raw F32 per-stage dumps of ZetaChroma's first (step-0 cond) forward, for the torch oracle.</summary>
    public static readonly Knob<string?> ZetaDump =
        Str("diagnostics.zetaDump", null, KnobScope.Runtime, KnobDomain.Diagnostics, "Directory for raw F32 per-stage dumps of ZetaChroma's first (step-0 cond) forward, for the torch oracle.");

    /// <summary>Logs min/max/NaN of every Z-Image block intermediate (first ~300 forwards) to locate F16 overflow.</summary>
    public static readonly Knob<bool> ZimageF16trace =
        Bool("diagnostics.zimageF16trace", false, KnobScope.Runtime, KnobDomain.Diagnostics, "Logs min/max/NaN of every Z-Image block intermediate (first ~300 forwards) to locate F16 overflow.");

    /// <summary>Enables Z-Image's host-side prediction scans before the CFG combine to localize non-finite Base outputs.</summary>
    public static readonly Knob<bool> ZimagePredStats =
        Bool("diagnostics.zimagePredStats", false, KnobScope.Runtime, KnobDomain.Diagnostics, "Enables Z-Image's host-side prediction scans before the CFG combine to localize non-finite Base outputs.");

    /// <summary>Enables per-channel latent/VAE min/max/mean host scans in the Z-Image pipeline.</summary>
    public static readonly Knob<bool> ZimageStats =
        Bool("diagnostics.zimageStats", false, KnobScope.Runtime, KnobDomain.Diagnostics, "Enables per-channel latent/VAE min/max/mean host scans in the Z-Image pipeline.");

    /// <summary>Logs ZipVoice frame/token alignment counts and the phonemized reference text before decoding.</summary>
    public static readonly Knob<bool> ZipvoiceDebug =
        Bool("diagnostics.zipvoiceDebug", false, KnobScope.Runtime, KnobDomain.Diagnostics, "Logs ZipVoice frame/token alignment counts and the phonemized reference text before decoding.");

}
