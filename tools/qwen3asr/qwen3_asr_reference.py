"""Tiny-config reference fixtures for the Qwen3-ASR / Qwen3-ForcedAligner port.

Runs the upstream source of QwenLM/Qwen3-ASR at 7c6daf77a2421100f5fb066495372c00129d39ff on CPU in F32:
`qwen_asr/core/transformers_backend/modeling_qwen3_asr.py` is executed with only its transformers import block
replaced by small shims (the installed transformers predates the modules it imports), and the pure helpers of
`qwen_asr/inference/utils.py` and `qwen_asr/inference/qwen3_forced_aligner.py` are executed from their source text.
Every model body, the audio chunking, RoPE and the aligner's timestamp repair are upstream code, not re-derivations.

The shims: an additive causal mask in place of `create_causal_mask` (batch of one, no padding), eager attention, the
erf GELU / SiLU activations, the default RoPE inverse frequencies, and identity decorators.

The "windowed" encoder outputs use upstream's own `_prepare_attention_mask` (a block-diagonal additive mask over
`cu_seqlens`), which approximates the flash-attention varlen path; flash attention itself is not run.

Dependencies: torch and safetensors for the model fixtures, numpy, and transformers for the log-mel case
(`WhisperFeatureExtractor`) and the tokenizer ids (`Qwen2TokenizerFast`). The committed fixtures were made with torch 2.6.0
and transformers 4.41.0; Duo's speech environment pins transformers 4.57.6 (through qwen-asr 0.0.6).

Usage (from the repo root, with a torch install; no other dependency):
    python -I tools/qwen3asr/qwen3_asr_reference.py --upstream <checkout of QwenLM/Qwen3-ASR at the SHA above> \
        --tokenizer <folder with vocab.json, merges.txt, tokenizer_config.json, chat_template.json of
                     Qwen/Qwen3-ForcedAligner-0.6B at c7cbfc2048c462b0d63a45797104fc9db3ad62b7> \
        --out tests/HartsyInference.Audio.Tests/Fixtures/Qwen3Asr
The tokenizer section needs transformers (any version with Qwen2TokenizerFast and apply_chat_template).
"""

import argparse
import ast
import json
import math
import os
import sys
import types
import typing
import unicodedata
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.torch import save_file
from torch import nn

UPSTREAM_SHA = "7c6daf77a2421100f5fb066495372c00129d39ff"

IMPORT_BLOCK_START = "from transformers.activations import ACT2FN\n"
IMPORT_BLOCK_END = "    Qwen3ASRThinkerConfig,\n)\n"


# ---- shims for the transformers modules the upstream file imports ----------------------------------------------------

class _Subscriptable:
    def __class_getitem__(cls, item):
        return cls


def _identity_decorator(*args, **kwargs):
    if len(args) == 1 and callable(args[0]) and not kwargs:
        return args[0]
    return lambda f: f


def _create_causal_mask(config, input_embeds, attention_mask, cache_position, past_key_values, position_ids):
    if attention_mask is not None and not bool(torch.all(attention_mask == 1)):
        raise ValueError("the shim handles unpadded batches only")
    t = input_embeds.shape[1]
    mask = torch.full((t, t), float("-inf"), dtype=input_embeds.dtype).triu(1)
    return mask[None, None]


def _default_rope(config, device):
    dim = config.head_dim
    inv_freq = 1.0 / (config.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.int64).float() / dim))
    return inv_freq, 1.0


class _PreTrainedModel(nn.Module):
    def __init__(self, config, *args, **kwargs):
        super().__init__()
        self.config = config

    def post_init(self):
        pass

    @classmethod
    def _from_config(cls, config, **kwargs):
        return cls(config)

    def get_input_embeddings(self):
        return self.embed_tokens

    @property
    def dtype(self):
        return next(self.parameters()).dtype


class _Output(SimpleNamespace):
    hidden_states = None
    attentions = None

    def __getitem__(self, i):
        return [self.last_hidden_state][i]


@dataclass
class _MoeCausalLMOutputWithPast:
    loss: typing.Any = None
    logits: typing.Any = None
    past_key_values: typing.Any = None
    hidden_states: typing.Any = None
    attentions: typing.Any = None


SHIMS = {
    "ACT2FN": {"gelu": nn.GELU(), "silu": nn.SiLU()},
    "Cache": object,
    "DynamicCache": object,
    "GenerationMixin": object,
    "use_kernel_forward_from_hub": lambda name: (lambda cls: cls),
    "create_causal_mask": _create_causal_mask,
    "FlashAttentionKwargs": _Subscriptable,
    "GradientCheckpointingLayer": nn.Module,
    "BaseModelOutput": _Output,
    "BaseModelOutputWithPast": _Output,
    "MoeCausalLMOutputWithPast": _MoeCausalLMOutputWithPast,
    "ROPE_INIT_FUNCTIONS": {"default": _default_rope},
    "dynamic_rope_update": lambda f: f,
    "ALL_ATTENTION_FUNCTIONS": {},
    "PreTrainedModel": _PreTrainedModel,
    "Unpack": _Subscriptable,
    "auto_docstring": _identity_decorator,
    "can_return_tuple": lambda f: f,
    "deprecate_kwarg": lambda *a, **k: (lambda f: f),
    "TransformersKwargs": _Subscriptable,
    "check_model_inputs": lambda *a, **k: (lambda f: f),
    "Qwen3ASRAudioEncoderConfig": SimpleNamespace,
    "Qwen3ASRConfig": SimpleNamespace,
    "Qwen3ASRThinkerConfig": SimpleNamespace,
}


def load_modeling(upstream):
    path = os.path.join(upstream, "qwen_asr", "core", "transformers_backend", "modeling_qwen3_asr.py")
    source = open(path, encoding="utf-8").read()
    start = source.index(IMPORT_BLOCK_START)
    end = source.index(IMPORT_BLOCK_END) + len(IMPORT_BLOCK_END)
    module = types.ModuleType("modeling_qwen3_asr")
    module.__dict__.update(SHIMS)
    exec(compile(source[:start] + source[end:], path, "exec"), module.__dict__)
    return module


def load_functions(path, names, extra_globals):
    """Executes the named top-level functions/classes of an upstream file from its source text."""
    source = open(path, encoding="utf-8").read()
    tree = ast.parse(source)
    namespace = {"typing": typing, "List": typing.List, "Tuple": typing.Tuple, "Optional": typing.Optional,
                 "Any": typing.Any, "Dict": typing.Dict, "Union": typing.Union, "np": np, "unicodedata": unicodedata}
    namespace.update(extra_globals)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.Assign)) and (
                getattr(node, "name", None) in names
                or (isinstance(node, ast.Assign) and any(getattr(t, "id", None) in names for t in node.targets))):
            exec(compile(ast.Module(body=[node], type_ignores=[]), path, "exec"), namespace)
    missing = [n for n in names if n not in namespace]
    if missing:
        raise RuntimeError(f"not found in {path}: {missing}")
    return namespace


# ---- tiny configurations ---------------------------------------------------------------------------------------------

def audio_config(output_dim):
    return dict(model_type="qwen3_asr_audio_encoder", num_mel_bins=32, downsample_hidden_size=8, d_model=32,
                encoder_attention_heads=4, encoder_ffn_dim=64, encoder_layers=2, n_window=50, n_window_infer=200,
                conv_chunksize=500, max_source_positions=1500, output_dim=output_dim, activation_function="gelu",
                scale_embedding=False, dropout=0, attention_dropout=0, activation_dropout=0)


def text_config(hidden, vocab):
    return dict(model_type="qwen3", hidden_size=hidden, intermediate_size=hidden * 2, num_hidden_layers=2,
                num_attention_heads=4, num_key_value_heads=2, head_dim=16, hidden_act="silu", rms_norm_eps=1e-6,
                rope_theta=1000000, max_position_embeddings=4096, attention_bias=False, attention_dropout=0.0,
                vocab_size=vocab, tie_word_embeddings=False,
                rope_scaling=dict(interleaved=True, mrope_interleaved=True, mrope_section=[4, 2, 2],
                                  rope_type="default", type="default"))


AUDIO_START, AUDIO_END, AUDIO_PAD, TIMESTAMP = 58, 59, 60, 61
ASR_CONFIG = dict(architectures=["Qwen3ASRForConditionalGeneration"], model_type="qwen3_asr",
                  thinker_config=dict(model_type="qwen3_asr", audio_config=audio_config(48), text_config=text_config(48, 64),
                                      audio_start_token_id=AUDIO_START, audio_end_token_id=AUDIO_END,
                                      audio_token_id=AUDIO_PAD))
ALIGNER_CONFIG = dict(architectures=["Qwen3ASRForConditionalGeneration"], model_type="qwen3_asr",
                      timestamp_token_id=TIMESTAMP, timestamp_segment_time=80,
                      thinker_config=dict(model_type="qwen3_forced_aligner", classify_num=30,
                                          audio_config=audio_config(40), text_config=text_config(40, 64),
                                          audio_start_token_id=AUDIO_START, audio_end_token_id=AUDIO_END,
                                          audio_token_id=AUDIO_PAD))


def namespace_config(cfg):
    thinker = dict(cfg["thinker_config"])
    audio = SimpleNamespace(**thinker.pop("audio_config"), _attn_implementation="eager")
    text = SimpleNamespace(**thinker.pop("text_config"), _attn_implementation="eager", pad_token_id=None)
    return SimpleNamespace(**thinker, audio_config=audio, text_config=text, pad_token_id=None)


def randomize(model, seed):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("norm.weight") or "layer_norm.weight" in name or name.endswith("ln_post.weight"):
                p.copy_(1.0 + 0.1 * torch.randn(p.shape, generator=g))
            elif name.endswith("embed_tokens.weight"):
                p.copy_(torch.randn(p.shape, generator=g))
            else:
                fan_in = p.shape[1] if p.dim() >= 2 else 4
                if p.dim() == 4:
                    fan_in = p.shape[1] * p.shape[2] * p.shape[3]
                p.copy_(torch.randn(p.shape, generator=g) / math.sqrt(fan_in))
            # BF16-representable values, as the released checkpoints are.
            p.copy_(p.to(torch.bfloat16).to(torch.float32))


def state(model):
    return {f"thinker.{k}": v.detach().contiguous() for k, v in model.state_dict().items()}


# ---- reference runs --------------------------------------------------------------------------------------------------

def encoder_cases(modeling, thinker, windowed_mask, g):
    """Encoder outputs for several mel lengths, full attention (the default sdpa/eager path) and windowed (FA2 varlen)."""
    tower = thinker.audio_tower
    out = {}
    for frames in (37, 100, 250, 300, 437, 1737):
        mel = torch.randn((tower.num_mel_bins, frames), generator=g)
        out[f"mel_{frames}"] = mel
        with torch.no_grad():
            windowed_mask["on"] = False
            out[f"enc_full_{frames}"] = tower(mel, feature_lens=torch.tensor([frames])).last_hidden_state
            windowed_mask["on"] = True
            out[f"enc_windowed_{frames}"] = tower(mel, feature_lens=torch.tensor([frames])).last_hidden_state
            windowed_mask["on"] = False
        tokens = int(modeling._get_feat_extract_output_lengths(torch.tensor(frames)))
        if out[f"enc_full_{frames}"].shape[0] != tokens:
            raise RuntimeError("encoder row count disagrees with _get_feat_extract_output_lengths")
    return out


def thinker_logits(thinker, ids, mel):
    frames = mel.shape[1]
    with torch.no_grad():
        return thinker(input_ids=torch.tensor([ids]), input_features=mel[None],
                       attention_mask=torch.ones((1, len(ids)), dtype=torch.long),
                       feature_attention_mask=torch.ones((1, frames), dtype=torch.long)).logits[0]


def asr_cases(modeling, cfg, g):
    thinker = modeling.Qwen3ASRThinkerForConditionalGeneration(namespace_config(cfg))
    randomize(thinker, 1234)
    thinker.eval()
    windowed = install_window_switch(modeling)
    out = encoder_cases(modeling, thinker, windowed, g)
    frames = 250
    mel = out[f"mel_{frames}"]
    n_audio = int(modeling._get_feat_extract_output_lengths(torch.tensor(frames)))
    prompt = [1, 2, 3, AUDIO_START] + [AUDIO_PAD] * n_audio + [AUDIO_END, 4, 5]
    out["asr_prompt"] = torch.tensor(prompt, dtype=torch.int32)
    out["asr_prompt_logits"] = thinker_logits(thinker, prompt, mel)
    ids = list(prompt)
    for _ in range(8):
        ids.append(int(thinker_logits(thinker, ids, mel)[-1].argmax()))
    out["asr_greedy"] = torch.tensor(ids[len(prompt):], dtype=torch.int32)
    out["asr_full_logits"] = thinker_logits(thinker, ids, mel)
    return state(thinker), out


def aligner_cases(modeling, cfg, g):
    thinker = modeling.Qwen3ASRThinkerForConditionalGeneration(namespace_config(cfg))
    randomize(thinker, 4321)
    thinker.eval()
    frames = 437
    mel = torch.randn((thinker.audio_tower.num_mel_bins, frames), generator=g)
    n_audio = int(modeling._get_feat_extract_output_lengths(torch.tensor(frames)))
    words = [[10], [11, 12], [13]]
    ids = [AUDIO_START] + [AUDIO_PAD] * n_audio + [AUDIO_END]
    for w in words:
        ids += w + [TIMESTAMP, TIMESTAMP]
    logits = thinker_logits(thinker, ids, mel)
    idt = torch.tensor(ids)
    classes = logits.argmax(-1)[idt == TIMESTAMP]
    out = {"aligner_mel": mel, "aligner_ids": idt.to(torch.int32), "aligner_logits": logits,
           "aligner_classes": classes.to(torch.int32)}
    return state(thinker), out


def install_window_switch(modeling):
    """Makes the audio attention use upstream's own block-diagonal mask (`_prepare_attention_mask`), which models the
    FA2 varlen path, when switched on; off is the mask-less default (eager/sdpa) path."""
    switch = {"on": False}
    original = modeling.Qwen3ASRAudioAttention.forward

    def forward(self, hidden_states, cu_seqlens=None, attention_mask=None, **kwargs):
        if switch["on"]:
            dummy = SimpleNamespace(config=SimpleNamespace(_attn_implementation="eager"))
            attention_mask = modeling.Qwen3ASRAudioEncoder._prepare_attention_mask(dummy, hidden_states, cu_seqlens)
        return original(self, hidden_states, cu_seqlens=cu_seqlens, attention_mask=attention_mask, **kwargs)

    modeling.Qwen3ASRAudioAttention.forward = forward
    return switch


def logic_cases(upstream):
    utils = load_functions(os.path.join(upstream, "qwen_asr", "inference", "utils.py"),
                           ["detect_and_fix_repetitions", "parse_asr_output", "normalize_language_name",
                            "split_audio_into_chunks", "float_range_normalize", "_ASR_TEXT_TAG", "_LANG_PREFIX",
                            "MIN_ASR_INPUT_SECONDS"], {})
    aligner_ns = load_functions(os.path.join(upstream, "qwen_asr", "inference", "qwen3_forced_aligner.py"),
                                ["Qwen3ForceAlignProcessor"], {})
    processor = object.__new__(aligner_ns["Qwen3ForceAlignProcessor"])

    repetition_inputs = ["a" * 25 + "bc", "ab" * 30 + "x", "hello world", "x" * 20, "abc" * 21 + "d" + "e" * 40,
                         "language English<asr_text>" + "no " * 25]
    parse_inputs = ["language English<asr_text>Hello there.", "language None<asr_text>", "language Chinese\n<asr_text>你好",
                    "plain text without tag", "", "  language english<asr_text>  Mixed case  "]
    tokenize_inputs = ["Hello there. Please turn the lights on in the kitchen.", "It's 3:45, isn't it?",
                       "你好world，测试abc中文", "naïve café — déjà vu!", "  multiple   spaces\tand\nlines  ",
                       "C++ / C# & F#", "ＦＵＬＬ　ｗｉｄｔｈ"]
    timestamp_inputs = [[0, 80, 80, 160, 240, 320], [0, 400, 80, 160, 240, 320], [800, 0, 80, 160, 960, 240, 320, 400],
                        [0, 0, 0, 0], [320, 240, 160, 80, 0], [0, 80, 1600, 1680, 240, 320, 400, 480, 560, 640],
                        [100, 50, 60, 200, 30, 40, 300], [5, 1, 2, 3, 9, 4]]
    cases = {
        "repetitions": [[s, utils["detect_and_fix_repetitions"](s)] for s in repetition_inputs],
        "parse": [[s, list(utils["parse_asr_output"](s, user_language=None))] for s in parse_inputs],
        "tokenize": [[s, processor.tokenize_space_lang(s)] for s in tokenize_inputs],
        "fix_timestamp": [[ts, processor.fix_timestamp(np.array(ts))] for ts in timestamp_inputs],
    }
    sr = 16000
    # 0.1 sin(0.37 i) + 0.05 sin(0.011 i) with two runs of digital silence, so the low-energy cut is exact.
    i = np.arange(sr * 23, dtype=np.float64)
    wav = (0.1 * np.sin(0.37 * i) + 0.05 * np.sin(0.011 * i)).astype(np.float32)
    wav[sr * 9 + 4000: sr * 9 + 6000] = 0
    wav[sr * 19 + 100: sr * 19 + 3000] = 0
    chunks = utils["split_audio_into_chunks"](wav, sr, max_chunk_sec=10.0, search_expand_sec=2.0)
    short = utils["split_audio_into_chunks"](wav[: sr * 10 + 3000], sr, max_chunk_sec=10.0, search_expand_sec=2.0)
    cases["split"] = {"silences": [[sr * 9 + 4000, sr * 9 + 6000], [sr * 19 + 100, sr * 19 + 3000]],
                      "max_chunk_sec": 10.0, "search_expand_sec": 2.0,
                      "long": [sr * 23, [[int(c.shape[0]), float(off)] for c, off in chunks]],
                      "short": [sr * 10 + 3000, [[int(c.shape[0]), float(off)] for c, off in short]]}
    return cases


def tokenizer_cases(tokenizer_dir):
    """Prompt and decode ids from the released tokenizer files (vocab.json, merges.txt, tokenizer_config.json,
    chat_template.json of Qwen/Qwen3-ForcedAligner-0.6B, a superset of the recognizer's added tokens)."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer_dir)
    template = json.load(open(os.path.join(tokenizer_dir, "chat_template.json"), encoding="utf-8"))["chat_template"]
    messages = [{"role": "system", "content": ""}, {"role": "user", "content": [{"type": "audio", "audio": ""}]}]
    prompt = tok.apply_chat_template(messages, chat_template=template, add_generation_prompt=True, tokenize=False)
    prompt = prompt.replace("<|audio_pad|>", "<|audio_pad|>" * 5, 1)
    sentence = "Hello there. Please turn the lights on in the kitchen."
    aligner_text = "<|audio_start|><|audio_pad|><|audio_pad|><|audio_end|>" + "".join(
        w + "<timestamp><timestamp>" for w in ["Hello", "there", "Please", "naïve", "isn't", "你", "好"])
    answer = "language English<asr_text>" + sentence
    answer_ids = tok(answer, add_special_tokens=False)["input_ids"] + [151645]
    mixed = [151644, 9707, 151704, 151705, 151669, 151643, 99245]
    return {
        "asr_prompt_text": prompt,
        "asr_prompt_ids": tok(prompt, add_special_tokens=False)["input_ids"],
        "aligner_text": aligner_text,
        "aligner_ids": tok(aligner_text, add_special_tokens=False)["input_ids"],
        "answer_ids": answer_ids,
        "answer_decoded": tok.decode(answer_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False),
        "mixed_ids": mixed,
        "mixed_decoded": tok.decode(mixed, skip_special_tokens=True, clean_up_tokenization_spaces=False),
    }


def mel_cases():
    """Hugging Face `WhisperFeatureExtractor(feature_size=128)` as the processor calls it (`padding=True`, no truncation):
    the log-mel of one chunk-length clip (11,333 samples, not a multiple of the hop) at its own length."""
    from transformers import WhisperFeatureExtractor
    fe = WhisperFeatureExtractor(feature_size=128, sampling_rate=16000, hop_length=160, chunk_length=30, n_fft=400)
    t = np.arange(11333, dtype=np.float64) / 16000
    audio = (0.3 * np.sin(2 * np.pi * 220 * t) + 0.1 * np.sin(2 * np.pi * 1234.5 * t) * np.exp(-3 * t)).astype(np.float32)
    audio[9000:] *= 0.01
    features = fe(audio, sampling_rate=16000, padding=True, truncation=False, return_tensors="np")["input_features"][0]
    if features.shape != (128, 11333 // 160):
        raise RuntimeError(f"unexpected mel shape {features.shape}")
    return {"mel_audio": torch.from_numpy(audio), "mel_expected": torch.from_numpy(np.ascontiguousarray(features, dtype=np.float32))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    torch.manual_seed(0)
    os.makedirs(args.out, exist_ok=True)
    modeling = load_modeling(args.upstream)
    g = torch.Generator().manual_seed(99)

    asr_weights, asr_out = asr_cases(modeling, ASR_CONFIG, g)
    aligner_weights, aligner_out = aligner_cases(modeling, ALIGNER_CONFIG, g)
    save_file(asr_weights, os.path.join(args.out, "asr_tiny.safetensors"))
    save_file(aligner_weights, os.path.join(args.out, "aligner_tiny.safetensors"))
    expected = {k: v.contiguous() for k, v in {**asr_out, **aligner_out, **mel_cases()}.items()}
    save_file(expected, os.path.join(args.out, "tiny_expected.safetensors"))
    for name, cfg in (("asr_config.json", ASR_CONFIG), ("aligner_config.json", ALIGNER_CONFIG)):
        with open(os.path.join(args.out, name), "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=1)

    cases = logic_cases(args.upstream)
    cases["upstream_sha"] = UPSTREAM_SHA
    cases["tokenizer"] = tokenizer_cases(args.tokenizer)
    with open(os.path.join(args.out, "logic_expected.json"), "w", encoding="utf-8") as f:
        json.dump(cases, f, ensure_ascii=False, indent=1)
    print("greedy", asr_out["asr_greedy"].tolist(), "aligner classes", aligner_out["aligner_classes"].tolist())
    for frames in (37, 100, 250, 300, 437, 1737):
        full, win = asr_out[f"enc_full_{frames}"], asr_out[f"enc_windowed_{frames}"]
        print(frames, tuple(full.shape), "full vs windowed max diff", float((full - win).abs().max()))


if __name__ == "__main__":
    sys.exit(main())
