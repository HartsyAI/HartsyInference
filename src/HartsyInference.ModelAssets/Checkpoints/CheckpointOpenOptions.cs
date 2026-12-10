using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.ModelAssets.Checkpoints;

/// <summary>How a <see cref="CheckpointSource"/> presents a checkpoint's weights to the converter that consumes them.</summary>
/// <remarks>The defaults are what an architecture converter wants: keys and shapes normalized so a GGUF file is
/// indistinguishable from the safetensors build of the same model, and quantization companions already folded onto the
/// weights they belong to. Only a caller that needs the file exactly as written — a quantizer reading a source, a
/// diagnostic — turns them off.</remarks>
public sealed record CheckpointOpenOptions
{
    /// <summary>Move <c>.weight_scale</c> / <c>.scale_weight</c> / <c>.comfy_quant</c> and the bitsandbytes NF4 companions onto the weights they describe, and drop the companion keys.</summary>
    /// <remarks>This runs <b>before</b> the architecture converter, which is the point: a converter renames
    /// <c>.weight</c> without renaming <c>.weight_scale</c>, so folding afterwards loses the pairing silently and the
    /// model runs at 1/scale. Idempotent, so a converter that still folds internally is harmless.</remarks>
    public bool FoldQuantCompanions { get; init; } = true;

    /// <summary>Dequantize NVFP4 weights to fp8 (1 byte/param) rather than F16 (2), halving an all-nvfp4 DiT's resident size.</summary>
    public bool Nvfp4ToFp8 { get; init; }

    /// <summary>Keep NVFP4 weights packed with their scales on <see cref="Core.Tensors.Tensor.QuantInfo"/> instead of unpacking them, for a caller that knows a CUDA backend will consume them.</summary>
    public bool ResidentNvfp4 { get; init; }

    /// <summary>With <see cref="ResidentNvfp4"/>, the dense dtype each resident weight stands in for (<see cref="Core.Tensors.QuantWeightInfo.DenseDType"/>).</summary>
    public DType? ResidentNvfp4DenseDType { get; init; }

    /// <summary>Keep NVFP4 weights packed with their scales as COMPANION KEYS, for a caller whose own layer reads that
    /// form — the opposite trade to <see cref="ResidentNvfp4"/>, which moves the scales onto the tensor.</summary>
    /// <remarks>Set this only for a dictionary that reaches such a consumer directly, never one an architecture
    /// converter renames: surviving companions are exactly what folding exists to prevent a converter from splitting
    /// from their weight. It covers AWQ layers, which <see cref="ResidentNvfp4"/> cannot — <c>QuantInfo</c> has no
    /// <c>pre_quant_scale</c> field, so those layers take the eager path there and widen. Ignored unless
    /// <see cref="FoldQuantCompanions"/> is on, which is the pass it modifies.</remarks>
    public bool KeepNvfp4Companions { get; init; }

    /// <summary>Whether a layer's <c>full_precision_matrix_mult</c> mark (its <c>.comfy_quant</c> blob, else the file-level
    /// config) sends it to the dense GEMM instead of the native block-scaled one. On by default, as ComfyUI does; a
    /// recipe may turn it off for a model whose marked layers should run native regardless.</summary>
    /// <remarks>Only affects <see cref="ResidentNvfp4"/> weights. Off, every resident group is eligible for the native GEMM.
    /// Per-tensor fp8 layers follow <see cref="HonourFp8FullPrecision"/> instead.</remarks>
    public bool HonourFullPrecisionPolicy { get; init; } = true;

    /// <summary>Whether a per-tensor fp8 layer whose <c>full_precision_matrix_mult</c> mark (the same policy as
    /// <see cref="HonourFullPrecisionPolicy"/>) is set is kept off the native fp8 GEMM, which would quantize its input to
    /// e4m3: the weight is marked <see cref="Tensor.SkipNativeFp8Gemm"/>. Off by default, so a model runs its fp8 layers as it
    /// always has until its recipe opts in (MiniMax-H3 does; Qwen-Image does under <c>numerics.qwenImageFullPrecision</c>).</summary>
    /// <remarks>Only cards with a native fp8 GEMM (SM 8.9+, fp8 Vulkan cooperative matrices) route differently; elsewhere every fp8
    /// layer already takes the 16-bit cast route.</remarks>
    public bool HonourFp8FullPrecision { get; init; }

    /// <summary>The options for a checkpoint whose nvfp4 groups <paramref name="backend"/> will consume: kept packed where it multiplies them natively, folded to fp8 (half the F16 footprint, the same fp8 GEMM path) everywhere else. One decision, so the native path is reachable on exactly the hardware it targets and nothing else changes.</summary>
    public static CheckpointOpenOptions ForNvfp4Consumer(IBackend backend)
        => backend.Capabilities.NativeBlockScaledGemm ? new() { ResidentNvfp4 = true } : new() { Nvfp4ToFp8 = true };

    /// <summary>The options for a diffusion transformer whose nvfp4 groups stay packed wherever every backend that runs
    /// it can hold them: the native GEMM takes them on Blackwell, and elsewhere each unpacks per GEMM to exactly the
    /// dense weight the eager path would have made. A backend set that cannot hold them gets the defaults.</summary>
    /// <remarks>Every backend, not the primary alone: the weights are one set of bytes shared by every device that
    /// executes a block, so one shard without the packed path widens all of them.</remarks>
    /// <param name="denseDType">What the recipe holds its dense DiT weights in after the eager F16 unpack: F16, or F32
    /// for a recipe that widens them.</param>
    public static CheckpointOpenOptions ForResidentNvfp4(IEnumerable<IBackend> backends, DType? denseDType = null,
        bool honourFullPrecisionPolicy = true)
    {
        ArgumentNullException.ThrowIfNull(backends);
        DType dense = denseDType ?? DType.F16;
        if (dense != DType.F16 && dense != DType.F32)
            throw new ArgumentException($"A resident nvfp4 weight stands in for an F16 or F32 weight, not {dense}.", nameof(denseDType));
        bool any = false;
        foreach (IBackend backend in backends)
        {
            if (!backend.SupportsResidentQuant(DType.F4E2M1)) return new();
            any = true;
        }
        return any ? new() { ResidentNvfp4 = true, ResidentNvfp4DenseDType = dense, HonourFullPrecisionPolicy = honourFullPrecisionPolicy } : new();
    }

    /// <summary>Relabel rank-2 GGUF tensors from ggml's <c>[in, out]</c> order to the <c>[out, in]</c> order the engine assumes for a matrix weight.</summary>
    /// <remarks>Only a caller that wants GGUF's own layout — a re-quantizer rewriting a GGUF — sets this false. With it
    /// off, every Linear is transposed and the first matmul derives a degenerate <c>M=0</c>.</remarks>
    public bool RelabelGgufRank2 { get; init; } = true;
}
