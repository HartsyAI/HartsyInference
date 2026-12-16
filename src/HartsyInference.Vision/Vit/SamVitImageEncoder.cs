// SAM's image encoder (ImageEncoderViT) as in Meta's segment-anything (Apache-2.0), with the DeepEncoder additions of baidu/Unlimited-SVG
// deepencoder.py @ cc45db73 (MIT): input sizes other than the pretraining one and the stride-2 convs after the neck.
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Vision.Vit;

/// <summary>Shape of a SAM-style (ViTDet) image encoder: patch embedding, learned absolute positions, windowed blocks with global blocks at
/// fixed depths, a conv neck, and optional stride-2 convs after it.</summary>
/// <param name="PatchSize">Patch edge in pixels.</param>
/// <param name="EmbedDim">Trunk width.</param>
/// <param name="Depth">Number of blocks.</param>
/// <param name="Heads">Attention heads.</param>
/// <param name="MlpRatio">MLP width as a multiple of <paramref name="EmbedDim"/>.</param>
/// <param name="Window">Window edge of the windowed blocks.</param>
/// <param name="GlobalBlocks">Indices of the blocks that attend over the whole grid.</param>
/// <param name="NeckChannels">Width after the neck.</param>
/// <param name="DownsampleChannels">Output width of each stride-2 3×3 conv after the neck (SAM-for-OCR uses 512 then 1024); empty for none.</param>
public sealed record SamVitConfig(int PatchSize, int EmbedDim, int Depth, int Heads, int MlpRatio, int Window,
    IReadOnlyList<int> GlobalBlocks, int NeckChannels, IReadOnlyList<int> DownsampleChannels)
{
}

/// <summary>Checkpoint key names of a <see cref="SamVitImageEncoder"/>, relative to the encoder prefix.</summary>
/// <param name="DownsampleTemplate">Key of the stride-2 convs without <c>.weight</c>; <c>{0}</c> is replaced by <c>DownsampleFirst + i</c>.</param>
/// <param name="DownsampleFirst">Number in the key of the first stride-2 conv.</param>
public sealed record SamVitKeys(string DownsampleTemplate = "net_{0}", int DownsampleFirst = 2)
{
    /// <summary>Segment-anything names for the trunk and neck (<c>patch_embed.proj</c>, <c>pos_embed</c>, <c>blocks.N</c>, <c>neck.N</c>) and
    /// <c>net_2</c>, <c>net_3</c> for the convs after the neck.</summary>
    public static SamVitKeys Default { get; } = new();
}

/// <summary>SAM's ViT image encoder (<c>ImageEncoderViT</c>) with any input size that is a whole number of patches: the position grid is
/// resampled to the input's patch grid, relative-position tables are resampled per block, and the result is the final conv output as
/// token-major rows.</summary>
/// <remarks>Weights are read under a prefix from a checkpoint dictionary (<c>patch_embed.proj</c>, <c>pos_embed</c>, <c>blocks.N</c>, <c>neck.N</c>,
/// <c>net_2</c>, <c>net_3</c>). Runs in F32. The input grid must be square, as the position resize in the reference assumes.</remarks>
public sealed class SamVitImageEncoder : IDisposable
{
    private const float NeckEps = 1e-6f;
    private readonly SamVitConfig _config;
    private readonly List<Tensor> _owned = [];
    private readonly VitBlock[] _blocks;
    private readonly Tensor _patchWeight, _patchBias, _posEmbed;
    private readonly Tensor _neckConv1, _neckNorm1Weight, _neckNorm1Bias, _neckConv2, _neckNorm2Weight, _neckNorm2Bias;
    private readonly Tensor[] _downsample;
    private readonly int _posGrid;

    /// <summary>Reads the encoder's tensors, checking every shape.</summary>
    /// <param name="config">Encoder shape.</param>
    /// <param name="weights">Checkpoint tensors.</param>
    /// <param name="prefix">Key prefix of the encoder, for example <c>model.sam_model.</c>.</param>
    /// <param name="family">Name used in error messages.</param>
    /// <param name="keys">Names of the stride-2 convs; default <see cref="SamVitKeys.Default"/>.</param>
    public SamVitImageEncoder(SamVitConfig config, IReadOnlyDictionary<string, Tensor> weights, string prefix, string family, SamVitKeys? keys = null)
    {
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(weights);
        _config = config;
        keys ??= SamVitKeys.Default;
        int d = config.EmbedDim, p = config.PatchSize, neck = config.NeckChannels;
        Tensor F(string name, params long[] shape) => CheckpointTensors.RequireF32(weights, family, prefix + name, _owned, shape);
        try
        {
            _patchWeight = F("patch_embed.proj.weight", d, 3, p, p);
            _patchBias = F("patch_embed.proj.bias", d);
            Tensor pos = F("pos_embed");
            if (pos.Shape.Rank != 4 || pos.Shape[0] != 1 || pos.Shape[1] != pos.Shape[2] || pos.Shape[3] != d)
                throw new InvalidDataException($"{family} tensor '{prefix}pos_embed' has shape {pos.Shape}, expected [1, g, g, {d}].");
            _posGrid = (int)pos.Shape[1];
            _posEmbed = pos.Reshape(new TensorShape((long)_posGrid * _posGrid, d));

            VitBlockConfig block(bool global) => new(d, config.Heads, d * config.MlpRatio, 1e-6f, VitActivation.GeluErf,
                global ? 0 : config.Window, global ? _posGrid : config.Window);
            _blocks = new VitBlock[config.Depth];
            for (int i = 0; i < _blocks.Length; i++)
                _blocks[i] = new VitBlock(block(config.GlobalBlocks.Contains(i)), weights, $"{prefix}blocks.{i}.", VitBlockKeys.Sam, family);

            _neckConv1 = F("neck.0.weight", neck, d, 1, 1).Reshape(new TensorShape(neck, d));
            _neckNorm1Weight = F("neck.1.weight", neck);
            _neckNorm1Bias = F("neck.1.bias", neck);
            _neckConv2 = F("neck.2.weight", neck, neck, 3, 3);
            _neckNorm2Weight = F("neck.3.weight", neck);
            _neckNorm2Bias = F("neck.3.bias", neck);
            _downsample = new Tensor[config.DownsampleChannels.Count];
            int previous = neck;
            for (int i = 0; i < _downsample.Length; i++)
            {
                _downsample[i] = F(string.Format(keys.DownsampleTemplate, keys.DownsampleFirst + i) + ".weight", config.DownsampleChannels[i], previous, 3, 3);
                previous = config.DownsampleChannels[i];
            }
    
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>Every weight a forward reads, for a caller that preloads them or frees their device copies (the blocks' per-grid tables exist after
    /// the first encode at that grid).</summary>
    public IEnumerable<Tensor> EnumerateWeights()
    {
        Tensor[] own = [_patchWeight, _patchBias, _posEmbed, _neckConv1, _neckNorm1Weight, _neckNorm1Bias, _neckConv2, _neckNorm2Weight, _neckNorm2Bias, .. _downsample];
        return [.. own, .. _blocks.SelectMany(static b => b.EnumerateWeights())];
    }

    /// <summary>Width of the output rows.</summary>
    public int OutputChannels => _config.DownsampleChannels.Count > 0 ? _config.DownsampleChannels[^1] : _config.NeckChannels;

    /// <summary>Edge of the output grid for an input of <paramref name="imageSize"/> pixels.</summary>
    public int OutputGrid(int imageSize)
    {
        int grid = imageSize / _config.PatchSize;
        for (int i = 0; i < _downsample.Length; i++) grid = (grid + 1) / 2;
        return grid;
    }

    /// <summary>Encodes one image.</summary>
    /// <param name="backend">Backend that runs the ops.</param>
    /// <param name="image">F32 normalised <c>[1, 3, S, S]</c>; <c>S</c> a multiple of the patch size.</param>
    /// <returns>A new owned F32 <c>[1, g·g, channels]</c> tensor, <c>g = <see cref="OutputGrid"/></c>.</returns>
    public Tensor Encode(IBackend backend, Tensor image)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(image);
        if (image.DType != DType.F32 || image.Shape.Rank != 4 || image.Shape[0] != 1 || image.Shape[1] != 3
            || image.Shape[2] != image.Shape[3] || image.Shape[2] % _config.PatchSize != 0)
            throw new ArgumentException($"SAM encoder expects F32 [1, 3, S, S] with S a multiple of {_config.PatchSize}; got {image.DType} {image.Shape}.", nameof(image));
        int d = _config.EmbedDim;
        int grid = (int)image.Shape[2] / _config.PatchSize;
        int n = grid * grid;

        using Tensor patches = new(new TensorShape(1, d, grid, grid), DType.F32);
        backend.Conv2D(patches, image, _patchWeight, _patchBias, _config.PatchSize, _config.PatchSize, 0, 0);
        Tensor tokens = new(new TensorShape(1, n, d), DType.F32);
        backend.Transpose2D(tokens, patches.Reshape(new TensorShape(1, d, n)), d, n);

        Tensor position = VitPositionEmbedding.Resize(_posEmbed, _posGrid, grid, d, out bool ownsPosition);
        try
        {
            Tensor withPosition = new(tokens.Shape, DType.F32);
            backend.Add(withPosition, tokens, position.Reshape(new TensorShape(1, n, d)));
            tokens.Dispose();
            tokens = withPosition;
        }
        finally
        {
            if (ownsPosition) position.Dispose();
        }

        try
        {
            foreach (VitBlock block in _blocks)
            {
                Tensor next = block.Forward(backend, tokens, grid, grid);
                tokens.Dispose();
                tokens = next;
            }

            return Neck(backend, tokens, grid);
        }
        finally
        {
            tokens.Dispose();
        }
    }

    private Tensor Neck(IBackend backend, Tensor tokens, int grid)
    {
        int d = _config.EmbedDim, c = _config.NeckChannels, n = grid * grid;
        using Tensor projected = new(new TensorShape(1, n, c), DType.F32);
        backend.Linear(projected, tokens, _neckConv1, null);
        using Tensor normed = new(projected.Shape, DType.F32);
        backend.LayerNorm(normed, projected, _neckNorm1Weight, _neckNorm1Bias, NeckEps);
        using Tensor planes = new(new TensorShape(1, c, grid, grid), DType.F32);
        backend.Transpose2D(planes, normed.Reshape(new TensorShape(1, n, c)), n, c);
        using Tensor convolved = new(planes.Shape, DType.F32);
        backend.Conv2D(convolved, planes, _neckConv2, null, 1, 1, 1, 1);
        using Tensor convolvedTokens = new(new TensorShape(1, n, c), DType.F32);
        backend.Transpose2D(convolvedTokens, convolved.Reshape(new TensorShape(1, c, n)), c, n);
        Tensor current = new(convolvedTokens.Shape, DType.F32);
        backend.LayerNorm(current, convolvedTokens, _neckNorm2Weight, _neckNorm2Bias, NeckEps);

        int channels = c, edge = grid;
        Tensor? plane = null;
        for (int i = 0; i < _downsample.Length; i++)
        {
            plane ??= new Tensor(new TensorShape(1, channels, edge, edge), DType.F32);
            if (i == 0) backend.Transpose2D(plane, current.Reshape(new TensorShape(1, edge * edge, channels)), edge * edge, channels);
            int next = _config.DownsampleChannels[i];
            int nextEdge = (edge + 1) / 2;
            Tensor stepped = new(new TensorShape(1, next, nextEdge, nextEdge), DType.F32);
            backend.Conv2D(stepped, plane, _downsample[i], null, 2, 2, 1, 1);
            plane.Dispose();
            plane = stepped;
            channels = next;
            edge = nextEdge;
        }

        if (plane is null) return current;
        current.Dispose();
        try
        {
            Tensor output = new(new TensorShape(1, edge * edge, channels), DType.F32);
            backend.Transpose2D(output, plane.Reshape(new TensorShape(1, channels, edge * edge)), channels, edge * edge);
            return output;
        }
        finally
        {
            plane.Dispose();
        }
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        foreach (VitBlock? b in _blocks ?? []) b?.Dispose();
        foreach (Tensor t in _owned) t.Dispose();
        _owned.Clear();
    }
}
