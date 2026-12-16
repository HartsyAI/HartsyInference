// The tower follows baidu/Unlimited-SVG deepencoder.py and modeling_unlimitedsvg.py @ cc45db73 (MIT), the DeepSeek-OCR vision path: SAM ViT-B
// (Meta segment-anything, Apache-2.0) and CLIP-L (OpenAI CLIP, MIT) joined by a linear projector.
using HartsyInference.Core.Backends;
using HartsyInference.Core.Imaging;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.Vision.Vit;

namespace HartsyInference.Vision.DeepseekOcr;

/// <summary>The DeepSeek-OCR vision tower: a SAM ViT-B (<see cref="SamVitImageEncoder"/>) whose 16x-downsampled output feeds a CLIP-L trunk as its
/// patch embeddings (<see cref="VitPatchInputTrunk"/>), the two are concatenated per token, a linear projector brings them to the decoder's width,
/// and the grid is laid out as rows each closed by a learned row-end token, followed by one learned view-separator token.</summary>
/// <remarks>For a square input of <c>S</c> pixels the grid is <c>g = S / 64</c> and the result holds <c>g·(g + 1) + 1</c> rows (1057 at 2048),
/// the count of image placeholders the prompt carries (<see cref="PlaceholderCount"/>). Weights are read under <c>model.sam_model.</c>,
/// <c>model.vision_model.</c>, <c>model.projector.layers.</c>, <c>model.image_newline</c> and <c>model.view_seperator</c> (the checkpoint's
/// spelling).</remarks>
public sealed class DeepEncoder : IDisposable
{
    private const string Family = "DeepEncoder";

    /// <summary>SAM ViT-B as this tower uses it: 12 blocks of width 768, window 14, global blocks 2/5/8/11, a 256-wide neck, then stride-2 convs to 512 and 1024.</summary>
    public static SamVitConfig SamViTB { get; } = new(16, 768, 12, 12, 4, 14, [2, 5, 8, 11], 256, [512, 1024]);

    /// <summary>The stride-2 convs after SAM's neck are <c>net_2</c> and <c>net_3</c> in the checkpoint.</summary>
    private static SamVitKeys SamKeys { get; } = new("net_{0}", 2);

    /// <summary>CLIP ViT-L as this tower embeds it: 24 blocks, width 1024, 16 heads, MLP 4096, quick GELU, epsilon 1e-5.</summary>
    public static VitPatchInputConfig ClipL { get; } = new(1024, 24, 16, 4096, 1e-5f, VitActivation.QuickGelu);

    private readonly SamVitImageEncoder _sam;
    private readonly VitPatchInputTrunk _clip;
    private readonly List<Tensor> _owned = [];
    private readonly VitPatchInputConfig _clipConfig;
    private readonly Tensor _projectorWeight, _projectorBias, _rowEnd, _separator;
    private readonly int _outputDim;

    /// <summary>Reads the tower's tensors from <paramref name="weights"/>, checking every shape.</summary>
    /// <param name="weights">Checkpoint tensors.</param>
    /// <param name="sam">The SAM encoder's shape; null is ViT-B, the released one.</param>
    /// <param name="clip">The CLIP trunk's shape; null is CLIP-L, the released one.</param>
    /// <exception cref="InvalidDataException">A tensor is missing or has the wrong shape.</exception>
    public DeepEncoder(IReadOnlyDictionary<string, Tensor> weights, SamVitConfig? sam = null, VitPatchInputConfig? clip = null)
    {
        ArgumentNullException.ThrowIfNull(weights);
        _clipConfig = clip ?? ClipL;
        _sam = new SamVitImageEncoder(sam ?? SamViTB, weights, "model.sam_model.", Family, SamKeys);
        try
        {
            _clip = new VitPatchInputTrunk(_clipConfig, weights, "model.vision_model.", Family);
            if (_clipConfig.Dim != _sam.OutputChannels)
                throw new InvalidDataException($"{Family}: the CLIP trunk is {_clipConfig.Dim} wide but SAM gives {_sam.OutputChannels} channels, which it takes as its patch embeddings.");
            int projectorInputDim = _sam.OutputChannels + _clipConfig.Dim;
            _projectorWeight = CheckpointTensors.RequireF32(weights, Family, "model.projector.layers.weight", _owned);
            if (_projectorWeight.Shape.Rank != 2 || _projectorWeight.Shape[1] != projectorInputDim)
                throw new InvalidDataException($"{Family} tensor 'model.projector.layers.weight' has shape {_projectorWeight.Shape}, expected [out, {projectorInputDim}].");
            _outputDim = (int)_projectorWeight.Shape[0];
            _projectorBias = CheckpointTensors.RequireF32(weights, Family, "model.projector.layers.bias", _owned, _outputDim);
            _rowEnd = CheckpointTensors.RequireF32(weights, Family, "model.image_newline", _owned, _outputDim);
            _separator = CheckpointTensors.RequireF32(weights, Family, "model.view_seperator", _owned, _outputDim);
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>Every weight a forward reads on the device, for a caller that preloads them or frees the tower's device copies once the image is
    /// encoded (the blocks' relative-position tables exist after the first encode). The row-end and separator rows are added on the host and are not
    /// listed.</summary>
    public IEnumerable<Tensor> EnumerateWeights() =>
        [.. _sam.EnumerateWeights(), .. _clip.EnumerateWeights(), _projectorWeight, _projectorBias];

    /// <summary>Width of the output rows, the decoder's hidden size.</summary>
    public int OutputDim => _outputDim;

    /// <summary>Image placeholders the prompt needs for a square input of <paramref name="imageSize"/> pixels: the grid's rows with their row-end
    /// tokens plus the view separator.</summary>
    public int PlaceholderCount(int imageSize)
    {
        int g = _sam.OutputGrid(imageSize);
        return g * (g + 1) + 1;
    }

    /// <summary>Encodes one image.</summary>
    /// <param name="backend">Backend that runs the ops.</param>
    /// <param name="image">F32 normalised <c>[1, 3, S, S]</c> (<see cref="DeepseekOcrImagePreprocessor"/>).</param>
    /// <param name="cancel">Checked before every transformer block of both trunks.</param>
    /// <returns>A new owned host F32 <c>[PlaceholderCount(S), OutputDim]</c> tensor, ready for <c>VisionTokenSplice</c>.</returns>
    public unsafe Tensor Encode(IBackend backend, Tensor image, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(image);
        using Tensor samTokens = _sam.Encode(backend, image, cancel);
        int n = (int)samTokens.Shape[1];
        int g = (int)Math.Round(Math.Sqrt(n));
        int samDim = _sam.OutputChannels, clipDim = _clipConfig.Dim;
        using Tensor clipTokens = _clip.Encode(backend, samTokens, cancel);

        // Per token: the CLIP patch row (the class token dropped) then the SAM row, as the tower concatenates them.
        using Tensor joined = new(new TensorShape(1, n, samDim + clipDim), DType.F32);
        float* j = (float*)joined.DataPointer;
        float* c = (float*)clipTokens.DataPointer + clipDim;
        float* s = (float*)samTokens.DataPointer;
        for (int t = 0; t < n; t++)
        {
            Buffer.MemoryCopy(c + (long)t * clipDim, j + (long)t * (clipDim + samDim), clipDim * sizeof(float), clipDim * sizeof(float));
            Buffer.MemoryCopy(s + (long)t * samDim, j + (long)t * (clipDim + samDim) + clipDim, samDim * sizeof(float), samDim * sizeof(float));
        }

        using Tensor projected = new(new TensorShape(1, n, _outputDim), DType.F32);
        backend.Linear(projected, joined, _projectorWeight, _projectorBias);

        Tensor result = new(new TensorShape(g * (g + 1) + 1, _outputDim), DType.F32);
        float* dst = (float*)result.DataPointer;
        float* p = (float*)projected.DataPointer;
        long rowBytes = (long)_outputDim * sizeof(float);
        for (int row = 0; row < g; row++)
        {
            Buffer.MemoryCopy(p + (long)row * g * _outputDim, dst + (long)row * (g + 1) * _outputDim, (long)g * rowBytes, (long)g * rowBytes);
            Buffer.MemoryCopy((void*)_rowEnd.DataPointer, dst + ((long)row * (g + 1) + g) * _outputDim, rowBytes, rowBytes);
        }
        Buffer.MemoryCopy((void*)_separator.DataPointer, dst + (long)g * (g + 1) * _outputDim, rowBytes, rowBytes);
        return result;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        _sam?.Dispose();
        _clip?.Dispose();
        foreach (Tensor t in _owned) t.Dispose();
        _owned.Clear();
    }
}
