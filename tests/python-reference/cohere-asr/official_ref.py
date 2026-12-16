"""Reference run of the OFFICIAL Cohere Transcribe 2 code: the modeling, configuration, feature extraction and processing files of
transformers @ 1d95f4f02a6d2dbfbbe5373b8af2325449259d3a (models/cohere_asr_v2/), unchanged, inside the `hartsy-ref:cpu` image
(transformers 5.25.1, torch 2.7.1 CPU), which is older than that commit and needs no change to the model files.

Run (no network, files read-only, only the output folder writable), from a folder holding the four upstream files and setup_v2.sh:

  docker run --rm --network none -v <v2 files>:/v2:ro -v <model>:/model:ro -v <audio+samples>:/data:ro -v <out>:/out \
      -v <this folder>:/ref:ro hartsy-ref:cpu sh -c "sh /v2/setup_v2.sh && python /ref/official_ref.py --model /model ..."

What is written by hand (everything else is upstream code):
  * `torchaudio.functional.forced_align` and `merge_tokens`: the image has no torchaudio. They are re-implemented below from
    torchaudio's CPU kernel (v2.x, BSD-2-Clause): the same recursion, the same tie rule (a tie keeps the "stay" move, and when the
    skip and advance moves tie above it the stay move is taken too), the same end state (the blank state after the last label wins
    only if strictly better than the last label state).
  * the forward hooks that copy intermediate tensors out; they change no value.
The feature extractor's dither is switched off (`--dither 0`, the default here) so the run is deterministic; upstream's own default is on.
"""
import argparse
import json
import importlib.machinery
import os
import sys
import time
import types

import numpy as np
import torch


def forced_align(log_probs, targets, blank=0):
    """torchaudio.functional.forced_align for one sequence: log_probs [1, T, C], targets [1, L] -> (labels [1, T], scores [1, T])."""
    lp = log_probs[0].float().numpy()
    tg = targets[0].numpy()
    T, L = lp.shape[0], len(tg)
    S = 2 * L + 1
    ninf = np.float32(-np.inf)
    state_label = np.full(S, blank, dtype=np.int64)
    state_label[1::2] = tg
    alphas = np.full((T, S), ninf, dtype=np.float32)
    back = np.zeros((T, S), dtype=np.int64)
    alphas[0, 0] = lp[0, blank]
    if L > 0:
        alphas[0, 1] = lp[0, tg[0]]
    can_skip = np.zeros(S, dtype=bool)
    for i in range(3, S, 2):
        can_skip[i] = tg[i // 2] != tg[i // 2 - 1]
    for t in range(1, T):
        prev = alphas[t - 1]
        x0 = prev
        x1 = np.concatenate([[ninf], prev[:-1]]).astype(np.float32)
        x2 = np.concatenate([[ninf, ninf], prev[:-2]]).astype(np.float32)
        x2 = np.where(can_skip, x2, ninf)
        take2 = (x2 > x1) & (x2 > x0)
        take1 = (x1 > x0) & (x1 > x2) & ~take2
        result = np.where(take2, x2, np.where(take1, x1, x0))
        back[t] = np.where(take2, 2, np.where(take1, 1, 0))
        alphas[t] = (result + lp[t, state_label]).astype(np.float32)
    if L == 0:
        idx = 0
    else:
        idx = S - 1 if alphas[T - 1, S - 1] > alphas[T - 1, S - 2] else S - 2
    labels = np.zeros(T, dtype=np.int64)
    for t in range(T - 1, -1, -1):
        labels[t] = state_label[idx]
        if t > 0:
            idx -= back[t, idx]
    scores = lp[np.arange(T), labels].astype(np.float32)
    return torch.from_numpy(labels)[None], torch.from_numpy(scores)[None]


class TokenSpan:
    def __init__(self, token, start, end, score):
        self.token, self.start, self.end, self.score = token, start, end, score


def merge_tokens(tokens, scores, blank=0):
    """torchaudio.functional.merge_tokens: runs of one non-blank token become a span with the mean score; end is exclusive."""
    spans = []
    tokens = tokens.tolist()
    scores = scores.tolist()
    i = 0
    while i < len(tokens):
        if tokens[i] == blank:
            i += 1
            continue
        j = i
        while j < len(tokens) and tokens[j] == tokens[i]:
            j += 1
        spans.append(TokenSpan(tokens[i], i, j, float(np.mean(scores[i:j]))))
        i = j
    return spans


def install_torchaudio_shim():
    pkg = types.ModuleType("torchaudio")
    functional = types.ModuleType("torchaudio.functional")
    functional.forced_align = forced_align
    functional.merge_tokens = merge_tokens
    pkg.functional = functional
    pkg.__spec__ = importlib.machinery.ModuleSpec("torchaudio", None)
    functional.__spec__ = importlib.machinery.ModuleSpec("torchaudio.functional", None)
    pkg.__version__ = "2.7.1"
    sys.modules["torchaudio"] = pkg
    sys.modules["torchaudio.functional"] = functional
    import transformers.utils as tu
    import transformers.utils.import_utils as iu
    tu.is_torchaudio_available = lambda: True
    iu.is_torchaudio_available = lambda: True


# Hand-written glue, copied from `_build_checkpoint_conversion_mapping()["cohere_asr_v2"]` of transformers @ 1d95f4f0 (src/transformers/conversion_mapping.py): the
# installed 5.25.1 has no such entry, so its from_pretrained would leave every weight newly initialised. The renames are applied in this order to the
# checkpoint's own keys; the model-level prefix is then added to the encoder, decoder and projector (base_model_prefix = "model").
V2_RENAMES = [
    (r"encoder\.pre_encode\.conv\.", "encoder.subsampler.layers."),
    (r"encoder\.pre_encode\.out\.", "encoder.subsampler.linear."),
    (r"encoder\.final_norm\.", "encoder.out_norm."),
    (r"encoder\.(.+)\.self_attn\.linear_q", r"encoder.\1.self_attn.q_proj"),
    (r"encoder\.(.+)\.self_attn\.linear_k", r"encoder.\1.self_attn.k_proj"),
    (r"encoder\.(.+)\.self_attn\.linear_v", r"encoder.\1.self_attn.v_proj"),
    (r"encoder\.(.+)\.self_attn\.linear_out", r"encoder.\1.self_attn.o_proj"),
    (r"\.conv\.batch_norm", ".conv.norm"),
    (r"transf_decoder\._decoder\.embedding\.token_embedding", "decoder.embed_tokens"),
    (r"transf_decoder\._decoder\.encoder_bridge", "multi_modal_projector.linear"),
    (r"transf_decoder\._decoder\.final_norm", "decoder.norm"),
    (r"transf_decoder\._decoder\.layers", "decoder.layers"),
    (r"decoder\.layers\.(\d+)\.self_norm", r"decoder.layers.\1.input_layernorm"),
    (r"decoder\.layers\.(\d+)\.self_attention", r"decoder.layers.\1.self_attn"),
    (r"decoder\.layers\.(\d+)\.cross_norm", r"decoder.layers.\1.post_attention_layernorm"),
    (r"decoder\.layers\.(\d+)\.cross_attention", r"decoder.layers.\1.encoder_attn"),
    (r"decoder\.layers\.(\d+)\.ffn_norm", r"decoder.layers.\1.final_layernorm"),
    (r"decoder\.layers\.(\d+)\.ffn\.", r"decoder.layers.\1.mlp."),
    (r"aux_ctc\.heads\.(\d+)\.net\.1\.", r"alignment_head.word_timestamp_head.\1."),
    (r"aux_ctc\.boundary_head\.enc_proj\.", "alignment_head.projector.encoder_projection."),
    (r"aux_ctc\.boundary_head\.sub", "alignment_head.projector.subframe_embeddings"),
    (r"aux_ctc\.boundary_head\.mel_proj\.", "alignment_head.projector.mel_projection."),
    (r"aux_ctc\.boundary_head\.blocks\.(\d+)\.norm\.", r"alignment_head.word_boundary_head.blocks.\1.norm."),
    (r"aux_ctc\.boundary_head\.blocks\.(\d+)\.conv\.", r"alignment_head.word_boundary_head.blocks.\1.conv."),
    (r"aux_ctc\.boundary_head\.blocks\.(\d+)\.pw\.", r"alignment_head.word_boundary_head.blocks.\1.pointwise_conv."),
    (r"aux_ctc\.boundary_head\.out\.", "alignment_head.word_boundary_head.classifier."),
]


def load_official_model(modeling, config, folder):
    """The official model class, built from its config and loaded strictly from the checkpoint with the renames above (float32)."""
    import re
    from safetensors.torch import load_file
    raw = load_file(os.path.join(folder, "model.safetensors"))
    state = {}
    for key, value in raw.items():
        new = key
        for pattern, replacement in V2_RENAMES:
            new = re.sub(pattern, replacement, new)
        if new.startswith(("encoder.", "decoder.", "multi_modal_projector.")):
            new = "model." + new
        state[new] = value.float() if value.is_floating_point() else value
    model = modeling.CohereAsrV2ForConditionalGeneration(config).float().eval()
    result = model.load_state_dict(state, strict=False)
    missing = [k for k in result.missing_keys if k != "proj_out.weight" and not k.endswith("num_batches_tracked")]
    print("load: missing", missing[:6], len(missing), "unexpected", result.unexpected_keys[:6], len(result.unexpected_keys), flush=True)
    # The two mel front-end buffers of the NeMo checkpoint (filterbank and window) have no parameter in the official model, whose processor computes both.
    unexpected = [k for k in result.unexpected_keys if k not in ("preprocessor.featurizer.fb", "preprocessor.featurizer.window")]
    assert not missing and not unexpected, f"the checkpoint does not match the official model: missing {missing[:10]}, unexpected {unexpected[:10]}"
    model.tie_weights()
    # from_pretrained would read the checkpoint's generation_config.json (max_length 512, eos 3, start 13764); a model built from its config would use
    # the library default of 26 tokens and cut every transcript short.
    from transformers import GenerationConfig
    model.generation_config = GenerationConfig.from_pretrained(folder)
    return model


def read_wav(path):
    import soundfile as sf
    data, rate = sf.read(path, dtype="float32")
    assert rate == 16000, rate
    return data if data.ndim == 1 else data.mean(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True, help="folder with samples.json and audio/")
    parser.add_argument("--out", required=True)
    parser.add_argument("--dump", default="", help="comma separated sample names (audio file stems) whose tensors are written")
    parser.add_argument("--taps", default="0,8,24,47", help="encoder layers whose outputs are written")
    parser.add_argument("--modes", default="verbatim,clean")
    parser.add_argument("--dither", type=float, default=0.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--only-dump", action="store_true", help="run only the samples named by --dump (their tensors are what a stage comparison needs)")
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    install_torchaudio_shim()
    from safetensors.numpy import load_file, save_file
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    from transformers.models.cohere_asr_v2 import modeling_cohere_asr_v2 as modeling
    from transformers.models.cohere_asr_v2 import processing_cohere_asr_v2 as processing
    from transformers.models.cohere_asr_v2.configuration_cohere_asr_v2 import CohereAsrV2Config

    # Glue: the installed transformers does not list cohere_asr_v2 in its auto mappings, so the encoder's config class is mapped to the
    # official encoder class by hand (the upstream auto-registration does exactly this).
    from transformers import AutoModel
    from transformers.models.cohere_asr_v2.configuration_cohere_asr_v2 import CohereAsrV2EncoderConfig
    AutoModel.register(CohereAsrV2EncoderConfig, modeling.CohereAsrV2Encoder, exist_ok=True)
    config = CohereAsrV2Config.from_pretrained(args.model)
    model = load_official_model(modeling, config, args.model)
    processor = processing.CohereAsrV2Processor.from_pretrained(args.model)
    processor.feature_extractor.dither = args.dither
    taps = [int(v) for v in args.taps.split(",") if v]
    dump = {v for v in args.dump.split(",") if v}
    captured = {}
    encoder = model.model.encoder
    handles = []
    for layer in taps:
        def hook(_, __, output, layer=layer):
            captured[f"layer{layer}"] = (output[0] if isinstance(output, tuple) else output).detach().float()[0].clone()
        handles.append(encoder.layers[layer].register_forward_hook(hook))
    handles.append(encoder.subsampler.register_forward_hook(lambda _, __, output: captured.__setitem__("subsample", output.detach().float()[0].clone())))
    handles.append(encoder.out_norm.register_forward_hook(lambda _, __, output: captured.__setitem__("encoder_out", output.detach().float()[0].clone())))

    samples = json.load(open(os.path.join(args.data, "samples.json"), encoding="utf8"))["samples"]
    if args.only_dump:
        samples = [x for x in samples if os.path.splitext(os.path.basename(x["audio"]))[0] in dump]
    if args.limit:
        samples = samples[: args.limit]
    os.makedirs(args.out, exist_ok=True)
    results = []
    for sample in samples:
        name = os.path.splitext(os.path.basename(sample["audio"]))[0]
        language = sample["language"]
        audio = read_wav(os.path.join(args.data, sample["audio"]))
        row = {"name": name, "language": language, "seconds": len(audio) / 16000.0}
        for mode in args.modes.split(","):
            captured.clear()
            inputs = processor.apply_transcription_request(audio, language=language, transcript_mode=mode)
            start = time.perf_counter()
            with torch.inference_mode():
                outputs = model.generate(**inputs, return_alignment_logits=True)
            generate_seconds = time.perf_counter() - start
            transcripts = processor.decode(outputs.sequences, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"])
            chunk_texts = processor.decode(outputs.sequences, skip_special_tokens=True)
            timestamps = processor.align_word_timestamps(
                chunk_texts, outputs.alignment_logits, inputs["attention_mask"], language=language, audio_chunk_index=inputs["audio_chunk_index"])
            # the same logits without the boundary head: the word timestamp head's own times
            ctc_only = processor.align_word_timestamps(
                chunk_texts, type(outputs.alignment_logits)(word_timestamp_logits=outputs.alignment_logits.word_timestamp_logits),
                inputs["attention_mask"], language=language, audio_chunk_index=inputs["audio_chunk_index"])
            row[mode] = {
                "transcript": transcripts[0],
                "chunk_texts": chunk_texts,
                "prompt_ids": inputs["decoder_input_ids"][0].tolist(),
                "ids": outputs.sequences[0].tolist(),
                "generate_seconds": generate_seconds,
                "valid_mel_frames": int(inputs["attention_mask"][0].sum()),
                "mel_frames": int(inputs["input_features"].shape[1]),
                "words": [[w["text"], float(w["timestamp"][0]), float(w["timestamp"][1])] for t in timestamps for w in t["chunks"]],
                "ctc_words": [[w["text"], float(w["timestamp"][0]), float(w["timestamp"][1])] for t in ctc_only for w in t["chunks"]],
                "unaligned": [t["unaligned_words"] for t in timestamps],
                "alignment_error": [t["alignment_error"] for t in timestamps],
            }
            if name in dump and mode == "verbatim":
                tensors = {k: v.numpy() for k, v in captured.items()}
                tensors["mel"] = inputs["input_features"][0].numpy()
                tensors["attention_mask"] = inputs["attention_mask"][0].numpy().astype(np.float32)
                tensors["ctc_logits"] = outputs.alignment_logits.word_timestamp_logits[0].float().numpy()
                tensors["boundary_logits"] = outputs.alignment_logits.word_boundary_logits[0].float().numpy()
                ids = outputs.sequences[0]
                decoder_ids = inputs["decoder_input_ids"][0]
                # teacher-forced decoder logits on the prompt and the generated tokens (the generate output starts with the prompt)
                full = ids if ids.shape[0] >= decoder_ids.shape[0] and torch.equal(ids[: decoder_ids.shape[0]], decoder_ids) else torch.cat([decoder_ids, ids])
                with torch.inference_mode():
                    logits = model(input_features=inputs["input_features"], attention_mask=inputs["attention_mask"], decoder_input_ids=full[None, :-1]).logits
                tensors["logits"] = logits[0].float().numpy()
                tensors["ids"] = full.numpy().astype(np.int64)
                tensors["prompt_len"] = np.array([decoder_ids.shape[0]], dtype=np.int64)
                # safetensors.numpy writes the raw buffer: a transposed view (the processor's [128, frames] features seen as [frames, 128]) would be stored in
                # the wrong order, so every tensor is made contiguous first.
                for key, value in tensors.items():
                    if not value.flags["C_CONTIGUOUS"]:
                        print(f"[dump] {name}: '{key}' {value.shape} is not C-contiguous (strides {value.strides}); written as a copy", flush=True)
                path = os.path.join(args.out, f"{name}.safetensors")
                save_file({k: np.ascontiguousarray(v) for k, v in tensors.items()}, path)
                # Every tensor must read back equal to its source, element by element and in shape.
                written = load_file(path)
                assert written.keys() == tensors.keys(), (name, sorted(written.keys()), sorted(tensors.keys()))
                for key, value in tensors.items():
                    assert written[key].shape == value.shape and np.array_equal(written[key], value), f"{name}: '{key}' does not read back equal to its source"
        results.append(row)
        print(json.dumps({k: (v if k in ("name", "language", "seconds") else {"transcript": v["transcript"], "s": round(v["generate_seconds"], 1)}) for k, v in row.items()}, ensure_ascii=False), flush=True)
        json.dump(results, open(os.path.join(args.out, "official.json"), "w", encoding="utf8"), ensure_ascii=False)


if __name__ == "__main__":
    main()
