"""Reference activations of the Universal Brain EEG encoder, for the C# parity tests.

Runs the upstream modules themselves (verbatim files, only their imports stubbed) on CPU in
float32, with the released checkpoint, and dumps each stage:

    python -I universal_brain_encoder_reference.py <upstream-dir> <model.safetensors> <out.safetensors>
    python -I universal_brain_encoder_reference.py <upstream-dir> tiny <out.safetensors> [seed]

The second form is the fixture the weight-free parity test reads: the same upstream modules at a small width (dim 48, 3 heads, 2 blocks, random weights, 3 channels of
250 samples), with the weights saved under "w." next to the inputs and the stages, so no release checkpoint is needed.

<upstream-dir> holds these files, fetched unmodified and renamed as listed (pins below):
    named.py          neuraltrain/pretrain/named.py
    pos_embedding.py  neuraltrain/pretrain/pos_embedding.py
    patching.py       neuraltrain/pretrain/patching.py
    projections.py    neuraltrain/pretrain/projections.py   (ConvStackPatchCnn)
    transformer.py    neuraltrain/models/transformer.py     (TitanTransformer config)
    _titan.py         neuraltrain/models/_titan.py          (Transformer + Attention)
    tt_model.py       torchtitan v0.2.2 torchtitan/models/llama3/model/model.py
    tt_args.py        torchtitan v0.2.2 torchtitan/models/llama3/model/args.py
Pins: facebookresearch/universal-brain 8bb91c7d; neuroai monorepo 48fad9f85bcaa8b83b753b1a9a8be2677099e33f
(neuraltrain-repo/neuraltrain/...), torchtitan v0.2.2.

Not upstream code, written here ("transcribed glue"): the stubs for exca, neuralset, torchtitan
and torch.nn.attention.varlen; the patchify -> project -> add embeddings -> pack -> register-token
steps of PretrainedModule (n_model.py / n_tokenizer.py), which need the whole experiment config
stack to run as is; the test inputs. CPU takes upstream's SDPA branch of the attention (the CUDA
branch casts q, k, v to bfloat16 for flash varlen), so these are float32 numbers.
"""

import importlib.util
import sys
import types
import typing as tp
from pathlib import Path

import pydantic
import torch
from safetensors.torch import load_file, save_file
from torch import nn

INVALID_VALUE = -0.1  # neuralset ChannelPositions.INVALID_VALUE


def _module(name: str, **attrs: tp.Any) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    module.__path__ = []  # type: ignore[attr-defined]
    sys.modules[name] = module
    return module


def _install_stubs() -> None:
    class DiscriminatedModel(pydantic.BaseModel):
        def __init_subclass__(cls, discriminator_key: str | None = None, **kw: tp.Any) -> None:
            super().__init_subclass__(**kw)

    class BaseExtractor(pydantic.BaseModel):
        pass

    class ChannelPositions(BaseExtractor):
        INVALID_VALUE: tp.ClassVar[float] = INVALID_VALUE

    class SampleTimes(BaseExtractor):
        pass

    exca = _module("exca", helpers=_module("exca.helpers", DiscriminatedModel=DiscriminatedModel))
    del exca
    extractors = _module(
        "neuralset.extractors",
        BaseExtractor=BaseExtractor,
        ChannelPositions=ChannelPositions,
        SampleTimes=SampleTimes,
    )
    _module("neuralset", extractors=extractors, BaseExtractor=BaseExtractor)
    _module("neuraltrain")
    _module("neuraltrain.models")
    _module("neuraltrain.models.base", BaseModelConfig=pydantic.BaseModel)

    class VarlenMetadata(tp.NamedTuple):
        cu_seq_q: torch.Tensor
        cu_seq_k: torch.Tensor
        max_q: int
        max_k: int

    class _Wrapper(nn.Module):
        pass

    _module("torch.nn.attention.varlen", varlen_attn=lambda q, k, v, cu_q, cu_k, max_q, max_k, is_causal=False: None)
    _module("torchtitan")
    _module("torchtitan.config", JobConfig=object)
    _module("torchtitan.components")
    _module("torchtitan.components.tokenizer", BaseTokenizer=object)
    _module(
        "torchtitan.models.attention",
        VarlenMetadata=VarlenMetadata,
        FlexAttentionWrapper=_Wrapper,
        VarlenAttentionWrapper=_Wrapper,
        ScaledDotProductAttentionWrapper=_Wrapper,
        create_attention_mask=None,
        create_varlen_metadata_for_document=None,
        get_causal_mask_mod=None,
        get_document_mask_mod=None,
    )
    _module(
        "torchtitan.models.utils",
        trunc_normal_=nn.init.trunc_normal_,
        get_dense_model_nparams_and_flops=None,
    )
    _module("torchtitan.protocols")
    _module("torchtitan.protocols.model", AttentionMasksType=object, BaseModelArgs=object)
    _module("torchtitan.protocols.train_spec", ModelProtocol=object)
    _module("torchtitan.tools")
    _module("torchtitan.tools.logging", logger=None)
    _module("torch.nn.attention.flex_attention", and_masks=None, BlockMask=object)


def _load(package: str, name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(f"{package}.{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[f"{package}.{name}"] = module
    spec.loader.exec_module(module)
    setattr(sys.modules[package], name, module)
    return module


class Upstream(tp.NamedTuple):
    named: types.ModuleType
    pos_embedding: types.ModuleType
    patching: types.ModuleType
    projections: types.ModuleType
    titan: types.ModuleType
    transformer: types.ModuleType


def load_upstream(upstream: Path) -> Upstream:
    _install_stubs()
    _module("ubref")
    named = _load("ubref", "named", upstream / "named.py")
    pos_embedding = _load("ubref", "pos_embedding", upstream / "pos_embedding.py")
    # the upstream files import siblings as "from . import x" / "from .x import y"
    patching = _load("ubref", "patching", upstream / "patching.py")
    projections = _load("ubref", "projections", upstream / "projections.py")
    _module("ubref.base", BaseModelConfig=pydantic.BaseModel)
    _load("ubref", "transformer", upstream / "transformer.py")
    _module("torchtitan.models")
    _module("torchtitan.models.llama3")
    _module("torchtitan.models.llama3.model")
    llama_args = _load("torchtitan.models.llama3.model", "args", upstream / "tt_args.py")
    llama_model = _load("torchtitan.models.llama3.model", "model", upstream / "tt_model.py")
    del llama_args, llama_model
    titan = _load("ubref", "_titan", upstream / "_titan.py")
    transformer = sys.modules["ubref.transformer"]

    return Upstream(named, pos_embedding, patching, projections, titan, transformer)


def encode(up: Upstream, weights: dict, x: torch.Tensor, positions: torch.Tensor, dim: int = 768, heads: int = 12, depth: int = 12) -> tuple:
    """One window: x (1, channels, samples) and positions (1, channels, 3) through the upstream modules. Returns the stage dict, the output tokens, the encoder output, the valid mask and the patch count."""
    named, pos_embedding, patching, projections = up.named, up.pos_embedding, up.patching, up.projections
    titan, transformer = up.titan, up.transformer
    channels, samples = x.shape[1], x.shape[2]
    # --- patchify (upstream NonOverlapping, applied as TokenizerModule.patchify does) ---
    pad = (-samples) % 100
    x_padded = torch.nn.functional.pad(x, (0, pad))
    space = patching.NonOverlapping(dim=1, num_patches="all", pos_embed=None)
    time = patching.NonOverlapping(dim=-1, patch_size=100, pos_embed=None)
    data = named.NamedTensor(
        x_padded.reshape(1, 1, channels, -1),
        (named.BATCH, named.HIDDEN, "space", "time"),
        dim_positions={"space": positions},
    )
    patches = space.select_patches(data, "space")
    patches = time.select_patches(patches, "time")
    flat = patches.align_to(named.BATCH, named.HIDDEN, "space", "time").tensor  # (1,100,C,nT)
    n_time = flat.shape[-1]

    # validity: the sample is non-empty and the channel position is not INVALID (token_validity)
    valid = torch.ones(1, channels, n_time, dtype=torch.bool)
    valid &= flat.ne(0).reshape(1, -1).any(dim=1).reshape(1, 1, 1)
    valid &= ~(positions == INVALID_VALUE).all(dim=-1)[:, :, None]

    # --- input projection: ConvStackPatchCnn, patch members read as a 1D signal ---
    cnn = projections.ConvStackPatchCnn().build(input_size=100, output_size=dim)
    prefix = "tokenizers.eeg.input_proj.module."
    cnn.load_state_dict({k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)})
    cnn.eval()
    with torch.no_grad():
        tokens = cnn(flat.movedim(1, -1)).movedim(-1, 1)  # (1,768,C,nT)
    tokens = named.NamedTensor(
        tokens, (named.BATCH, named.HIDDEN, "space", "time"), dim_positions={"space": positions}
    )
    cnn_out = tokens.align_to(named.BATCH, "space", "time", named.HIDDEN).tensor.clone()

    # --- encoder embeddings: channel position, time in seconds, modality ---
    space_embed = pos_embedding.ChannelPositionEmbeddings(
        coordinate_scale=5.0, min_frequency=1.0, max_frequency=32.0, unknown_position=True
    ).build(dim)
    time_embed = pos_embedding.TimeInSeconds(
        base=640.0, max_frequency=10.0, token_time="center", max_seq_len=4096
    ).build(dim, token_frequency=2.0, source_frequency=200.0)
    ours = {"frequencies": space_embed.frequencies.clone(), "omega": time_embed.omega.clone()}
    e = "tokenizers.eeg.encoder_pos_embeds."
    theirs = {
        "frequencies": weights[e + "space.frequencies"],
        "omega": weights[e + "time.omega"],
    }
    drift = {k: float((ours[k] - theirs[k]).abs().max()) for k in ours}
    print("rebuilt vs checkpoint buffers, max abs diff:", drift)
    space_embed.load_state_dict(
        {"frequencies": theirs["frequencies"], "unknown": weights[e + "space.unknown"]}
    )
    time_embed.load_state_dict({"omega": theirs["omega"]})

    stages: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        tokens = tokens.align_to(named.BATCH, "space", "time", named.HIDDEN)
        tokens = space_embed.add(tokens, "space")
        stages["after_space_embed"] = tokens.tensor.clone()
        tokens = time_embed.add(tokens, "time")
        stages["after_time_embed"] = tokens.tensor.clone()
        modality = weights["tokenizers.eeg.encoder_modality_embed"]
        sequence = tokens.tensor + modality.view(1, 1, 1, -1)
        sequence = sequence.reshape(1, channels * n_time, dim)

        # --- registers + the encoder (upstream Transformer, valid-token mask) ---
        registers = weights["register_tokens"]
        sequence_r = torch.cat([sequence, registers.unsqueeze(0)], dim=1)
        valid_flat = valid.reshape(1, -1)
        valid_r = torch.cat([valid_flat, torch.ones(1, 4, dtype=torch.bool)], dim=1)
        config = transformer.TitanTransformer(heads=heads, depth=depth, causal=False, pos_embed="none")
        encoder = titan.Transformer(config, dim)
        state = {
            k[len("encoder."):]: v for k, v in weights.items() if k.startswith("encoder.")
        }
        missing = encoder.load_state_dict(state, strict=False)
        print("encoder load:", missing)
        encoder.eval()

        index = valid_r.flatten().nonzero().squeeze(1)
        first_in = sequence_r.flatten(0, 1).index_select(0, index)[None]
        cu = torch.nn.functional.pad(valid_r.sum(dim=1).cumsum(0), (1, 0)).to(torch.int32)
        meta = sys.modules["torchtitan.models.attention"].VarlenMetadata(
            cu, cu, sequence_r.shape[1], sequence_r.shape[1]
        )
        first = encoder.layers["0"](first_in, None, meta, (index % sequence_r.shape[1])[None])
        encoded = encoder(sequence_r, mask=valid_r)

    n_tokens = channels * n_time
    out_tokens = encoded[:, :n_tokens].masked_fill(~valid_flat.unsqueeze(-1), 0.0)
    result = {
        "x": x,
        "positions": positions,
        "valid": valid.reshape(1, -1).to(torch.float32),
        "patches": flat.permute(0, 2, 3, 1).contiguous(),  # (1,C,nT,100)
        "cnn_out": cnn_out,
        "after_space_embed": stages["after_space_embed"],
        "after_time_embed": stages["after_time_embed"],
        "sequence": sequence,
        "block0": first,
        "tokens": out_tokens,
        "registers": encoded[:, -4:],
        "omega": theirs["omega"].clone(),
    }
    return result, out_tokens, encoded, valid_flat, n_time


def tiny_weights(up: Upstream, dim: int, heads: int, depth: int, seed: int) -> dict[str, torch.Tensor]:
    """Random weights for the encoder at a small width, under the release checkpoint's key names, built by the upstream modules."""
    torch.manual_seed(seed)
    weights: dict[str, torch.Tensor] = {}
    cnn = up.projections.ConvStackPatchCnn().build(input_size=100, output_size=dim)
    encoder = up.titan.Transformer(up.transformer.TitanTransformer(heads=heads, depth=depth, causal=False, pos_embed="none"), dim)
    for prefix, module in (("tokenizers.eeg.input_proj.module.", cnn), ("encoder.", encoder)):
        for name, tensor in module.state_dict().items():
            if tensor.dtype.is_floating_point:
                # 0.1 around the default for the gains and biases, a width-scaled normal for the matrices
                noise = torch.randn(tensor.shape) / (tensor.shape[-1] ** 0.5 if tensor.dim() >= 2 else 10.0)
                tensor = noise if tensor.dim() >= 2 else tensor + 0.1 * noise
            weights[prefix + name] = tensor.clone()
    space = up.pos_embedding.ChannelPositionEmbeddings(coordinate_scale=5.0, min_frequency=1.0, max_frequency=32.0, unknown_position=True).build(dim)
    time = up.pos_embedding.TimeInSeconds(base=640.0, max_frequency=10.0, token_time="center", max_seq_len=4096).build(dim, token_frequency=2.0, source_frequency=200.0)
    e = "tokenizers.eeg.encoder_pos_embeds."
    weights[e + "space.frequencies"] = space.frequencies.clone()
    weights[e + "space.unknown"] = torch.randn(dim)
    weights[e + "time.omega"] = time.omega.clone()
    weights["tokenizers.eeg.encoder_modality_embed"] = torch.randn(dim)
    weights["register_tokens"] = torch.randn(4, dim)
    return weights


def main() -> None:
    upstream, out = Path(sys.argv[1]), Path(sys.argv[3])
    is_tiny = sys.argv[2] == "tiny"
    dim, heads, depth = (48, 3, 2) if is_tiny else (768, 12, 12)
    up = load_upstream(upstream)
    if is_tiny:
        weights = tiny_weights(up, dim, heads, depth, int(sys.argv[4]) if len(sys.argv) > 4 else 3)
    else:
        weights = load_file(str(sys.argv[2]))
    torch.manual_seed(0)

    # --- inputs: 6 channels (one without a known position, one padding), 1650 samples; tiny: 3 channels, 250 samples ---
    channels, samples = (3, 250) if is_tiny else (6, 1650)
    x = (torch.randn(1, channels, samples) * 2.0).clamp(-20, 20)
    x[0, 2, 300:400] = 0.0  # a zero patch inside a live channel stays a valid token
    positions = (torch.rand(1, channels, 3) - 0.5) * 0.18
    if is_tiny:
        x[0, 1, 100:200] = 0.0
        x[0, 2] = 0.0  # padding channel
        positions[0, 1] = 0.0  # unknown position -> learned embedding
        positions[0, 2] = INVALID_VALUE
    else:
        x[0, 5] = 0.0  # padding channel
        positions[0, 3] = 0.0  # unknown position -> learned embedding
        positions[0, 5] = INVALID_VALUE  # padding channel

    result, out_tokens, encoded, valid_flat, n_time = encode(up, weights, x, positions, dim, heads, depth)
    if is_tiny:
        result.update({"w." + k: v.clone() for k, v in weights.items()})
    save_file({k: v.detach().contiguous().float() for k, v in result.items()}, str(out))
    print("tokens", tuple(out_tokens.shape), "registers", tuple(encoded[:, -4:].shape))
    print("n_time", n_time, "valid tokens", int(valid_flat.sum()))


if __name__ == "__main__":
    main()
