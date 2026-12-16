// A CLIP vision transformer fed external patch embeddings, as in baidu/Unlimited-SVG deepencoder.py @ cc45db73 (MIT; `VitModel`, from OpenAI CLIP, MIT).
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Vision.Vit;

/// <summary>Shape of a CLIP-style vision transformer that is fed patch embeddings instead of pixels.</summary>
/// <param name="Dim">Width.</param>
/// <param name="Layers">Number of blocks.</param>
/// <param name="Heads">Attention heads.</param>
/// <param name="MlpHidden">MLP inner width.</param>
/// <param name="NormEps">LayerNorm epsilon of the blocks and the pre-norm.</param>
/// <param name="Activation">MLP activation (CLIP uses <see cref="VitActivation.QuickGelu"/>).</param>
public sealed record VitPatchInputConfig(int Dim, int Layers, int Heads, int MlpHidden, float NormEps, VitActivation Activation);

/// <summary>Checkpoint key names of a <see cref="VitPatchInputTrunk"/>, relative to the trunk prefix.</summary>
/// <param name="ClassEmbedding">Class token.</param>
/// <param name="PositionEmbedding">Position table, one row for the class token and one per patch.</param>
/// <param name="PreNorm">LayerNorm before the blocks, without the <c>.weight</c>/<c>.bias</c> suffix.</param>
/// <param name="Layers">Prefix of the blocks (<c>{Layers}.N.</c>).</param>
/// <param name="Block">Names inside a block.</param>
public sealed record VitPatchInputKeys(string ClassEmbedding, string PositionEmbedding, string PreNorm, string Layers, VitBlockKeys Block)
{
    /// <summary>OpenAI CLIP / Hugging Face naming with a fused qkv: <c>embeddings.class_embedding</c>, <c>embeddings.position_embedding.weight</c>,
    /// <c>pre_layrnorm</c> (the spelling the checkpoints use), <c>transformer.layers</c>.</summary>
    public static VitPatchInputKeys Clip { get; } = new("embeddings.class_embedding", "embeddings.position_embedding.weight", "pre_layrnorm",
        "transformer.layers", VitBlockKeys.ClipFused);
}

/// <summary>A CLIP-style vision transformer whose patch embeddings come from outside (DeepEncoder feeds it SAM features): a class token is
/// prepended, learned positions are added (the patch part resampled to the input grid), a pre-LayerNorm runs, then the blocks. There is no
/// post-norm and no projection; the result is every token's final hidden state.</summary>
/// <remarks>Weights are read under a prefix with the names of a <see cref="VitPatchInputKeys"/>. The patch grid must be square.</remarks>
public sealed class VitPatchInputTrunk : IDisposable
{
    private readonly VitPatchInputConfig _config;
    private readonly List<Tensor> _owned = [];
    private readonly VitBlock[] _blocks;
    private readonly Tensor _classEmbedding, _classPosition, _patchPositions, _preNormWeight, _preNormBias;
    private readonly int _positionGrid;

    /// <summary>Reads the trunk's tensors, checking every shape.</summary>
    /// <param name="config">Trunk shape.</param>
    /// <param name="weights">Checkpoint tensors.</param>
    /// <param name="prefix">Key prefix, for example <c>model.vision_model.</c>.</param>
    /// <param name="family">Name used in error messages.</param>
    /// <param name="keys">Tensor names; default <see cref="VitPatchInputKeys.Clip"/>.</param>
    public VitPatchInputTrunk(VitPatchInputConfig config, IReadOnlyDictionary<string, Tensor> weights, string prefix, string family, VitPatchInputKeys? keys = null)
    {
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(weights);
        _config = config;
        keys ??= VitPatchInputKeys.Clip;
        int d = config.Dim;
        Tensor F(string name, params long[] shape) => CheckpointTensors.RequireF32(weights, family, prefix + name, _owned, shape);
        try
        {
            _classEmbedding = F(keys.ClassEmbedding, d);
            Tensor positions = F(keys.PositionEmbedding);
            long rows = positions.Shape.Rank == 2 ? positions.Shape[0] - 1 : -1;
            int grid = (int)Math.Round(Math.Sqrt(Math.Max(rows, 0)));
            if (positions.Shape.Rank != 2 || positions.Shape[1] != d || (long)grid * grid != rows)
                throw new InvalidDataException($"{family} tensor '{prefix}{keys.PositionEmbedding}' has shape {positions.Shape}, expected [1 + g·g, {d}].");
            _positionGrid = grid;
            _classPosition = positions.SliceRows(0, 1);
            _patchPositions = positions.SliceRows(1, rows);
            _preNormWeight = F(keys.PreNorm + ".weight", d);
            _preNormBias = F(keys.PreNorm + ".bias", d);
            VitBlockConfig block = new(d, config.Heads, config.MlpHidden, config.NormEps, config.Activation);
            _blocks = new VitBlock[config.Layers];
            for (int i = 0; i < _blocks.Length; i++)
                _blocks[i] = new VitBlock(block, weights, $"{prefix}{keys.Layers}.{i}.", keys.Block, family);
    
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>Every weight a forward reads, for a caller that preloads them or frees their device copies. The position tables are listed as the
    /// slices the ops read; a position grid resized for another input is made per call and is not a weight.</summary>
    public IEnumerable<Tensor> EnumerateWeights() =>
        [_classEmbedding, _classPosition, _patchPositions, _preNormWeight, _preNormBias, .. _blocks.SelectMany(static b => b.EnumerateWeights())];

    /// <summary>Runs the trunk.</summary>
    /// <param name="backend">Backend that runs the ops.</param>
    /// <param name="patches">F32 patch embeddings <c>[1, g·g, dim]</c>, row-major over a square grid.</param>
    /// <returns>A new owned F32 <c>[1, 1 + g·g, dim]</c> tensor; token 0 is the class token.</returns>
    public Tensor Encode(IBackend backend, Tensor patches)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(patches);
        int d = _config.Dim;
        long n = patches.Shape.Rank == 3 ? patches.Shape[1] : -1;
        int grid = (int)Math.Round(Math.Sqrt(Math.Max(n, 0)));
        if (patches.DType != DType.F32 || patches.Shape.Rank != 3 || patches.Shape[0] != 1 || patches.Shape[2] != d || (long)grid * grid != n)
            throw new ArgumentException($"Patch input must be F32 [1, g·g, {d}]; got {patches.DType} {patches.Shape}.", nameof(patches));

        Tensor positions = VitPositionEmbedding.Resize(_patchPositions, _positionGrid, grid, d, out bool ownsPositions);
        Tensor sequence = new(new TensorShape(1, n + 1, d), DType.F32);
        try
        {
            using Tensor classToken = new(new TensorShape(1, 1, d), DType.F32);
            backend.Add(classToken, _classEmbedding.Reshape(new TensorShape(1, 1, d)), _classPosition.Reshape(new TensorShape(1, 1, d)));
            using Tensor patchTokens = new(patches.Shape, DType.F32);
            backend.Add(patchTokens, patches, positions.Reshape(patches.Shape));
            backend.Concat(sequence, [classToken, patchTokens], 1);
        }
        finally
        {
            if (ownsPositions) positions.Dispose();
        }

        Tensor current = new(sequence.Shape, DType.F32);
        try
        {
            backend.LayerNorm(current, sequence, _preNormWeight, _preNormBias, _config.NormEps);
            sequence.Dispose();
            foreach (VitBlock block in _blocks)
            {
                Tensor next = block.Forward(backend, current, 1, (int)n + 1);
                current.Dispose();
                current = next;
            }

            return current;
        }
        catch
        {
            current.Dispose();
            throw;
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
