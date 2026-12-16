using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Vision.Swin;

namespace HartsyInference.Vision.Matting.BiRefNet;

/// <summary>The BiRefNet encoder: a Swin transformer returning the four stage maps (1/4…1/32; widths doubling from the patch embedding's), each passed
/// through its own output LayerNorm. Its size is the checkpoint's: Swin-L (embed 192, depths [2,2,18,2], heads [6,12,24,48], window 12) or Swin-T
/// (96, [2,2,6,2], [3,6,12,24], 7). Weights use the upstream <c>bb.*</c> names with fused qkv already split by the converter.</summary>
internal sealed class BiRefNetSwinBackbone
{
    private const int Stages = 4;
    private const float LayerNormEps = 1e-5f;

    private int _embed, _window;
    private readonly int[] _heads = new int[Stages];
    private Tensor? _patchW, _patchB, _patchNormW, _patchNormB;
    private readonly SwinOps.BlockWeights[][] _blocks = new SwinOps.BlockWeights[Stages][];
    private readonly Tensor?[] _downW = new Tensor?[Stages - 1], _downNormW = new Tensor?[Stages - 1], _downNormB = new Tensor?[Stages - 1];
    private readonly Tensor?[] _outNormW = new Tensor?[Stages], _outNormB = new Tensor?[Stages];

    /// <summary>Loads every <c>bb.*</c> tensor; <paramref name="weights"/> keeps what the model frees and preloads.</summary>
    public void LoadWeights(IReadOnlyDictionary<string, Tensor> w, BiRefNetWeights weights)
    {
        _patchW = weights.Take(w["bb.patch_embed.proj.weight"]);
        _patchB = weights.Take(w["bb.patch_embed.proj.bias"]);
        _patchNormW = weights.Take(w["bb.patch_embed.norm.weight"]);
        _patchNormB = weights.Take(w["bb.patch_embed.norm.bias"]);
        _embed = (int)_patchW.Shape[0];
        for (int s = 0; s < Stages; s++)
        {
            int depth = 0;
            while (w.ContainsKey($"bb.layers.{s}.blocks.{depth}.norm1.weight")) depth++;
            // The bias table is [(2 · window − 1)², heads].
            TensorShape table = w[$"bb.layers.{s}.blocks.0.attn.relative_position_bias_table"].Shape;
            _window = ((int)Math.Round(Math.Sqrt(table[0])) + 1) / 2;
            _heads[s] = (int)table[1];
            _blocks[s] = new SwinOps.BlockWeights[depth];
            for (int b = 0; b < depth; b++)
                _blocks[s][b] = LoadBlock(w, $"bb.layers.{s}.blocks.{b}", weights);
            if (s < Stages - 1)
            {
                _downW[s] = weights.Take(w[$"bb.layers.{s}.downsample.reduction.weight"]);
                _downNormW[s] = weights.Take(w[$"bb.layers.{s}.downsample.norm.weight"]);
                _downNormB[s] = weights.Take(w[$"bb.layers.{s}.downsample.norm.bias"]);
            }
            _outNormW[s] = weights.Take(w[$"bb.norm{s}.weight"]);
            _outNormB[s] = weights.Take(w[$"bb.norm{s}.bias"]);
        }
    }

    /// <summary>Runs the encoder on <c>[1,3,H,W]</c> (H, W multiples of 32). Returns the stage maps <c>[1,C,H/2^(s+2),W/2^(s+2)]</c>.</summary>
    public Tensor[] Forward(IBackend backend, Tensor image)
    {
        Tensor padded = SwinOps.PadToMultiple(backend, image, 4, out int pH, out int pW);
        int gh = pH / 4, gw = pW / 4;
        Tensor conv = new(new TensorShape(1, _embed, gh, gw), DType.F32);
        backend.Conv2D(conv, padded, _patchW!, _patchB, 4, 4, 0, 0);
        if (!ReferenceEquals(padded, image)) padded.Dispose();

        Tensor tokens = SwinOps.ChannelsToTokens(backend, conv, _embed, gh * gw);
        conv.Dispose();
        Tensor x = new(tokens.Shape, DType.F32);
        backend.LayerNorm(x, tokens, _patchNormW!, _patchNormB!, LayerNormEps);
        tokens.Dispose();

        Tensor[] outputs = new Tensor[Stages];
        int curH = gh, curW = gw, dim = _embed;
        for (int s = 0; s < Stages; s++)
        {
            using SwinWindowLayout regular = new(curH, curW, _window, shift: 0), shifted = new(curH, curW, _window, _window / 2);
            for (int b = 0; b < _blocks[s].Length; b++)
            {
                Tensor next = SwinOps.Block(backend, x, dim, _heads[s], _window, b % 2 == 0 ? regular : shifted, LayerNormEps, _blocks[s][b]);
                x.Dispose();
                x = next;
            }
            outputs[s] = SwinOps.LayerNormToNchw(backend, x, curH, curW, dim, _outNormW[s]!, _outNormB[s]!, LayerNormEps);
            if (s < Stages - 1)
            {
                Tensor merged = SwinOps.PatchMerging(backend, x, curH, curW, dim, _downNormW[s]!, _downNormB[s]!, _downW[s]!, LayerNormEps);
                x.Dispose();
                x = merged;
                curH = (curH + 1) / 2;
                curW = (curW + 1) / 2;
                dim *= 2;
            }
        }
        x.Dispose();
        return outputs;
    }

    private static SwinOps.BlockWeights LoadBlock(IReadOnlyDictionary<string, Tensor> w, string bp, BiRefNetWeights weights) => new()
    {
        LnBeforeW = weights.Take(w[$"{bp}.norm1.weight"]), LnBeforeB = weights.Take(w[$"{bp}.norm1.bias"]),
        QW = weights.Take(w[$"{bp}.attn.q.weight"]), QB = weights.Take(w[$"{bp}.attn.q.bias"]),
        KW = weights.Take(w[$"{bp}.attn.k.weight"]), KB = weights.Take(w[$"{bp}.attn.k.bias"]),
        VW = weights.Take(w[$"{bp}.attn.v.weight"]), VB = weights.Take(w[$"{bp}.attn.v.bias"]),
        RelBiasTable = weights.Take(w[$"{bp}.attn.relative_position_bias_table"]),
        OW = weights.Take(w[$"{bp}.attn.proj.weight"]), OB = weights.Take(w[$"{bp}.attn.proj.bias"]),
        LnAfterW = weights.Take(w[$"{bp}.norm2.weight"]), LnAfterB = weights.Take(w[$"{bp}.norm2.bias"]),
        Fc1W = weights.Take(w[$"{bp}.mlp.fc1.weight"]), Fc1B = weights.Take(w[$"{bp}.mlp.fc1.bias"]),
        Fc2W = weights.Take(w[$"{bp}.mlp.fc2.weight"]), Fc2B = weights.Take(w[$"{bp}.mlp.fc2.bias"]),
    };
}
