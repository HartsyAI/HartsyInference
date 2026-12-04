"""Duo Intent protocol oracle: runs upstream's own StreamingIntent code (inclusionAI/Duo main @ 068e357) with a scripted
stand-in model, and writes the token flow the engine's DuoIntentStream must reproduce.

Upstream code is imported unmodified from --duo-src (a checkout of github.com/inclusionAI/Duo at
068e357ede2bdea233b408645301e522f560da73). Only the model is stubbed: a forward returns, for each input row, a hidden
state whose first two values are the token id and the cache position, and logits that pick the next scripted token.
So the fixture checks the protocol (prompt text, ids, KV reuse and rebuild, the greedy loop, commit, rewind and
fallback, the speech gate, the reply boundary, the selected rows), not model numerics.

Two outputs:
  duo_intent_protocol_trace.json  a char-level tokenizer (the rules are below and in DuoIntentTestTokenizer.cs), so the
                                  engine test runs with no model file.
  duo_intent_real_tokenizer.json  with --adapter (Duo-1.0-causal-base/intent_adapter @ 345945e), goldens from the real
                                  tokenizer: protocol checks, the system prefix and its selected rows, a user turn,
                                  the user-speech alignment and the gate.

Run with the host Python that has torch and transformers (4.41 is enough: only the tokenizer is used), UTF-8 mode:
    python -X utf8 -I tests/python-reference/duo_intent_protocol_oracle.py --duo-src <Duo checkout> \
        --adapter <Duo-1.0-causal-base/intent_adapter> --out-dir tests/HartsyInference.Engine.Tests/Fixtures/Duo
transformers 4.41 does not read chat_template.jinja, so the oracle sets the tokenizer's chat_template from that file,
which is what transformers 4.57 (upstream's pin) does on load.
"""
import argparse
import copy
import json
import os
import sys
import tempfile
import types
from pathlib import Path

VOCAB = 151681
WIDTH = 5120
SPECIALS = {
    "<|endoftext|>": 151643, "<|im_start|>": 151644, "<|im_end|>": 151645, "<|vision_start|>": 151652,
    "<|vision_end|>": 151653, "<|video_pad|>": 151656, "<wait>": 151676, "<blank>": 151677, "<chunk_708>": 151679,
    "<speak>": 151680,
}
# One ordinary multi-character token, so decoding generated characters and encoding them again can differ (rebuild).
WORDS = {"hello": 151000}
SPEAK_MANIFEST = dict(training_options=dict(explicit_speak_token=True, speak_token=dict(id=151680, text="<speak>")),
                      special_tokens=dict(speak=dict(id=151680, text="<speak>")))


class CharTokenizer:
    """Specials and WORDS by longest match, every other character as its code point."""

    reciprocal_chunk_token = "<chunk_708>"
    reciprocal_protocol_manifest = SPEAK_MANIFEST

    def __init__(self):
        self.pieces = sorted({**SPECIALS, **WORDS}.items(), key=lambda kv: -len(kv[0]))
        self.reverse = {v: k for k, v in {**SPECIALS, **WORDS}.items()}

    def _encode(self, text):
        ids, offsets, i = [], [], 0
        while i < len(text):
            for literal, value in self.pieces:
                if text.startswith(literal, i):
                    ids.append(value)
                    offsets.append((i, i + len(literal)))
                    i += len(literal)
                    break
            else:
                ids.append(ord(text[i]))
                offsets.append((i, i + 1))
                i += 1
        return ids, offsets

    def __call__(self, text, *, add_special_tokens=False, return_offsets_mapping=False):
        ids, offsets = self._encode(text)
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out

    def encode(self, text, add_special_tokens=False):
        return self._encode(text)[0]

    def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        return "".join(self.reverse.get(i, chr(i) if i < 0x110000 else "") for i in ids)

    def convert_tokens_to_ids(self, token):
        return {**SPECIALS, **WORDS}[token]

    def apply_chat_template(self, messages, *, tokenize=True, add_generation_prompt=False, return_dict=True):
        rendered = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        if add_generation_prompt:
            rendered += "<|im_start|>assistant\n"
        if not tokenize:
            return rendered
        encoded = self(rendered)
        return encoded if return_dict else encoded["input_ids"]


class FakeCache:
    def __init__(self):
        self.length = 0

    def get_seq_length(self):
        return self.length

    def crop(self, length):
        self.length = length


def build_model(torch):
    """A stand-in for the PEFT Intent: layer index 49 is an identity module the forward calls, so upstream's hook fires on it.
    Its logits pick script[min(step, len - 1)], step counting the forwards since the harness last reset it."""

    class Layer(torch.nn.Module):
        def forward(self, hidden):
            return (hidden,)

    class Model:
        def __init__(self):
            self.layer = Layer()
            self.step = 0
            self.script = [0]
            self.calls = []

        def get_base_model(self):
            core = types.SimpleNamespace(get_rope_index=self.rope, rope_deltas=None, language_model=types.SimpleNamespace(layers=[None] * 49 + [self.layer]))
            return types.SimpleNamespace(model=core)

        @staticmethod
        def rope(input_ids, attention_mask, video_grid_thw=None):
            # Text positions only: the fixture records token flow, not rotary positions (the engine's M-RoPE has its own parity).
            n = input_ids.shape[1]
            return torch.arange(n).view(1, 1, n).expand(3, 1, n).clone(), None

        def __call__(self, input_ids, cache_position, past_key_values=None, **kwargs):
            ids = input_ids[0].tolist()
            cache = past_key_values if past_key_values is not None else FakeCache()
            hidden = torch.zeros((1, len(ids), WIDTH))
            hidden[0, :, 0] = torch.tensor(ids, dtype=torch.float32)
            hidden[0, :, 1] = cache_position.float()
            self.layer(hidden)
            cache.length = int(cache_position[-1].item()) + 1
            token = self.script[min(self.step, len(self.script) - 1)]
            self.step += 1
            logits = torch.zeros((1, 1, VOCAB))
            logits[0, 0, token] = 1.0
            self.calls.append(dict(ids=ids, start=int(cache_position[0].item()),
                                   visuals=len(kwargs.get("video_grid_thw")) if kwargs.get("video_grid_thw") is not None else 0))
            return types.SimpleNamespace(past_key_values=cache, logits=logits)

    return Model()


def make_stream(StreamingIntent, qc, intent_module, torch, tokenizer, description, max_new_tokens, root):
    stream = StreamingIntent.__new__(StreamingIntent)
    stream.torch, stream.qc, stream.tokenizer = torch, qc, tokenizer
    stream.intent = types.SimpleNamespace(language_layers=lambda model: model.get_base_model().model.language_model.layers,
                                          encode_protocol=intent_module.encode_protocol)
    stream.case_settings = {"description": description}
    stream.args = types.SimpleNamespace(max_new_tokens=max_new_tokens, max_intent_tokens=262144)
    stream.emit = lambda event: None
    stream.request_root = Path(root)
    stream.mm_rope = False
    stream.wait_id = tokenizer.convert_tokens_to_ids("<wait>")
    stream.speak_id = tokenizer.convert_tokens_to_ids("<speak>")
    stream.eos_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    stream.wait_silence = False
    stream.condition_version = 1
    return stream


def prepare_user(alignment, tokenizer, transcript, crop_start, chunks):
    """duo/preprocessing/video.py's token and text steps, on a transcript instead of a recording."""
    tokens = alignment.aligned_tokens(transcript["text"], transcript["aligned_items"], tokenizer, crop_start)
    blocks = alignment.token_chunks(tokens, chunks)
    texts = [tokenizer.decode(ids, skip_special_tokens=False) if ids else "<blank>" for ids in blocks]
    return tokens, blocks, texts


def run_scenario(modules, tokenizer, scenario, root):
    StreamingIntent, qc, intent_module, alignment, torch = modules
    model = build_model(torch)
    stream = make_stream(StreamingIntent, qc, intent_module, torch, tokenizer, scenario["description"], scenario["max_new_tokens"], root)
    stream.model = model
    stream.core = model.get_base_model().model
    stream.system = None
    prefix, context = stream.system_prefix()
    # configure_case's prefix forward (its Cases/media-reading lines are not protocol): reset, forward with the kept rows selected.
    stream.prefix_text = prefix
    stream.prefix_length = len(prefix["input_ids"])
    stream.shared_groups = [dict(g) for g in prefix["text_groups"]]
    stream.args.intent_identity = dict(stand_in=True)
    stream.reset_conversation()
    selected = [i for i, keep in enumerate(prefix["keep"]) if keep]
    hidden, _ = stream.forward(prefix["input_ids"], selected=selected, role="system")
    stream.prefix_intent_states, stream.shared_rows = hidden, len(hidden)
    stream.boundaries[0] = stream.checkpoint()
    out = dict(name=scenario["name"], description=scenario["description"], max_new_tokens=scenario["max_new_tokens"],
               prefix=dict(input_ids=prefix["input_ids"], keep=prefix["keep"], groups=prefix["text_groups"], context=context,
                           shared_rows=rows(hidden)),
               requests=[])
    for request in scenario["requests"]:
        tokens, blocks, texts = prepare_user(alignment, tokenizer, request["transcript"], request["crop_start"], request["chunks"])
        grid = request["grid"]
        patches = Path(root) / f"patches_{len(out['requests'])}.pt"
        torch.save([dict(grid=grid, merge=2, patches=torch.zeros((grid[0] * grid[1] * grid[2], 4)))] * request["chunks"], patches)
        prepared = dict(body_ids=blocks, body_texts=texts, tokens=tokens, patches=str(patches),
                        crop=dict(start=request["crop_start"], end=request["crop_start"] + request["chunks"] * 17 / 24, frame_start=0,
                                  frame_stop=request["chunks"] * 17),
                        recording_id="r", url="u")
        start_global = stream.next_global
        stream.begin(dict(id=f"q{len(out['requests'])}", prepared=prepared), start_global)
        record = dict(start_global=start_global, grid=grid, transcript=request["transcript"], crop_start=request["crop_start"],
                      input_chunks=request["chunks"], tokens=tokens, body_ids=blocks, body_texts=texts, gate=copy.deepcopy(stream.gate),
                      chunks=[])
        for script in request["scripts"]:
            model.step = 0
            model.script = script
            model_calls = len(model.calls)
            segments_before = len(stream.history)
            item = stream.next_intent_states()
            if item["type"] != "intent_states":
                record["chunks"].append(dict(type=item["type"], reason=item.get("reason")))
                continue
            chunk = item["chunk"]
            record["chunks"].append(dict(
                type="intent_states", index=item["index"], script=script,
                calls=model.calls[model_calls:],
                segments=[dict(role=s["role"], ids=s["ids"], start=s["start"], stop=s["stop"], selected=s["selected"],
                               visual=s["visual"]) for s in stream.history[segments_before:]],
                cached_tokens=len(stream.cached_ids),
                token_ids=chunk["token_ids"], raw_token_ids=chunk["raw_token_ids"], text=chunk["text"], action=chunk["action"],
                action_valid=chunk["action_valid"], gate_applied=chunk["user_speech_gate"]["applied"],
                decision_source=chunk["user_speech_gate"]["decision_source"], reply_complete=chunk["reply_complete"],
                reply_wait_chunks=chunk["reply_wait_chunks"], input_rows=chunk["input_rows"],
                intent_state_rows=chunk["intent_state_rows"], ntp_ended=chunk["ntp_ended"], truncated=chunk["truncated"],
                user_text=chunk["user"]["text"], user_kind=chunk["user"]["kind"], rows=rows(item["intent_states"])))
        stream.finish_request()
        out["requests"].append(record)
    return out


def rows(hidden):
    import numpy as np
    values = np.asarray(hidden, dtype=np.float32) if not hasattr(hidden, "float") else hidden.float().numpy()
    return [[int(r[0]), int(r[1])] for r in values]


def scenarios():
    # The first utterance (hi there friend) ends at 1.1 s, 0.9 s before "how": the gate holds chunks 0 and 1 and releases chunk 2.
    english = dict(text="hi there friend how are you", aligned_items=[
        dict(text="hi", start_ms=100, end_ms=300), dict(text="there", start_ms=320, end_ms=650),
        dict(text="friend", start_ms=700, end_ms=1100), dict(text="how", start_ms=2000, end_ms=2150),
        dict(text="are", start_ms=2160, end_ms=2300), dict(text="you", start_ms=2310, end_ms=2500)])
    second = dict(text="ok", aligned_items=[dict(text="ok", start_ms=50, end_ms=400)])
    wait, speak, eos = SPECIALS["<wait>"], SPECIALS["<speak>"], SPECIALS["<|im_end|>"]
    h, e, l, o = (ord(c) for c in "helo")
    return [
        dict(name="gate_speak_wait_rules", description="一位穿灰色卫衣的学生。", max_new_tokens=6, requests=[
            dict(transcript=english, crop_start=0.0, chunks=4, grid=[9, 4, 6], scripts=[
                [speak, ord("x"), eos],                     # gated: forced wait
                [speak, ord("x"), eos],                     # gated
                [speak, ord("H"), ord("i"), eos],           # released: speak
                [wait, ord("a"), ord("b"), eos],            # wait then text: kept to the wait, the rest rewound
                [eos],                                      # past the input, empty reply: wait fallback (wait 1)
                [ord("Q"), eos],                            # invalid first token: wait fallback (wait 2)
                [speak] + [ord("z")] * 10,                  # past max_new_tokens: truncated speak (resets the count)
                [wait, eos], [wait, eos], [wait, eos], [wait, eos],   # four waits end the reply
                [wait, eos],                                # nothing more: ntp_done
            ]),
        ]),
        dict(name="rebuild_and_second_request", description="A cheerful presenter in a blue jacket.", max_new_tokens=8, requests=[
            dict(transcript=english, crop_start=0.0, chunks=4, grid=[9, 2, 2], scripts=[
                [wait, eos], [wait, eos],
                [speak, h, e, l, l, o, eos],                # re-encodes as one token: the next chunk rebuilds the cache
                [wait, eos], [wait, eos], [wait, eos], [wait, eos], [wait, eos], [wait, eos],
            ]),
            dict(transcript=second, crop_start=0.0, chunks=1, grid=[9, 2, 2], scripts=[
                [speak, ord("k"), eos], [wait, eos], [wait, eos], [wait, eos], [wait, eos], [wait, eos],
            ]),
        ]),
    ]


def timestamps(clock_block):
    """The user-turn timestamp text for every temporal patch of the first 200 chunks (streaming.py's expression)."""
    out = []
    for index in range(200):
        unit = clock_block(index)
        for j in range(9):
            out.append(f"<{round(min(unit['frame_start'] + 2 * j + 1, unit['frame_stop'] - 1) * 1000 / 24) / 1000:.1f} seconds>")
    return out


def legacy_tokenizer_loader(adapter):
    """tokenizers 0.19 reads BPE merges only as "a b" strings; the adapter's tokenizer.json stores them as pairs. Load the
    tokenizer from a converted copy (byte-level tokens hold no spaces, so the conversion is exact) while upstream's checksum
    checks still read the original folder."""
    from transformers import AutoTokenizer
    converted = Path(tempfile.mkdtemp())
    for item in adapter.iterdir():
        if item.is_file() and item.name != "tokenizer.json":
            (converted / item.name).write_bytes(item.read_bytes())
    data = json.loads((adapter / "tokenizer.json").read_text(encoding="utf-8"))
    merges = data["model"]["merges"]
    if merges and isinstance(merges[0], list):
        if any(" " in a or " " in b for a, b in merges):
            raise ValueError("A merge holds a space; the string form would be ambiguous")
        data["model"]["merges"] = [f"{a} {b}" for a, b in merges]
    (converted / "tokenizer.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    original = AutoTokenizer.from_pretrained
    AutoTokenizer.from_pretrained = lambda path, *a, **k: original(converted if Path(path) == adapter else path, *a, **k)


def real_goldens(modules, adapter, common):
    StreamingIntent, qc, intent_module, alignment, torch = modules
    args = types.SimpleNamespace(intent_adapter=str(adapter), intent_protocol_manifest="", intent_chunk_token="", encode="duo_5_17",
                                 origin_intent=False, intent=str(Path(adapter).parent / "intent"))
    legacy_tokenizer_loader(Path(adapter))
    tokenizer, special_ids = intent_module.prepare_tokenizer(args)
    tokenizer.chat_template = (Path(adapter) / "chat_template.jinja").read_text(encoding="utf-8")
    out = dict(identity=args.intent_identity, special_ids=special_ids, explicit_speak=intent_module.explicit_speak_token(tokenizer),
               tokenizer_length=len(tokenizer), prefixes=[], turns=[], alignments=[])
    for description in ("一位穿灰色卫衣的学生。", "A young woman with short black hair, sitting at a wooden desk; she smiles."):
        stream = make_stream(StreamingIntent, qc, intent_module, torch, tokenizer, description, 128, tempfile.gettempdir())
        prefix, context = stream.system_prefix()
        out["prefixes"].append(dict(description=description, rendered=stream.tokenizer.apply_chat_template(
            [dict(role="system", content=stream.system)], tokenize=False, add_generation_prompt=False),
            input_ids=prefix["input_ids"], keep=prefix["keep"], groups=prefix["text_groups"], context=context))
    # A conversation the way next_intent_states renders it: the virtual first wait, a user turn with video, an assistant reply, another turn.
    video = lambda index, count: "".join(
        f"<{round(min(common.clock_block(index)['frame_start'] + 2 * j + 1, common.clock_block(index)['frame_stop'] - 1) * 1000 / 24) / 1000:.1f} seconds>"
        + "<|vision_start|>" + "<|video_pad|>" * count + "<|vision_end|>" for j in range(9))
    system = out["prefixes"][1]["rendered"]
    messages = [dict(role="system", content=system.split("<|im_start|>system\n", 1)[1].rsplit("<|im_end|>", 1)[0]),
                dict(role="assistant", content="<wait>"), dict(role="user", content=video(0, 6) + " Hello, how are you?"),
                dict(role="assistant", content="<speak>I'm fine, thanks! 你好。"), dict(role="user", content=video(1, 6) + "<blank>")]
    for upto in (3, 5):
        ids = tokenizer.apply_chat_template(messages[:upto], tokenize=True, add_generation_prompt=True, return_dict=False)
        out["turns"].append(dict(messages=messages[:upto], input_ids=ids, decoded=tokenizer.decode(ids, skip_special_tokens=False,
                                                                                               clean_up_tokenization_spaces=False)))
    # The tokenizer's NFC normalizer: decomposed text must give the composed text's ids.
    out["decomposed"] = [dict(text=t, input_ids=tokenizer(t, add_special_tokens=False)["input_ids"])
                         for t in ("Café crème <wait>", "Häuser und 가 <speak>")]
    from duo.preprocessing.pipeline import speech_crop
    for transcript, duration in (
            (dict(text="Hello, how are you doing today? I'm fine.", aligned_items=[
                dict(text="Hello", start_ms=1120, end_ms=1480), dict(text="how", start_ms=1600, end_ms=1760),
                dict(text="are", start_ms=1770, end_ms=1900), dict(text="you", start_ms=1910, end_ms=2080),
                dict(text="doing", start_ms=2090, end_ms=2400), dict(text="today", start_ms=2420, end_ms=2900),
                dict(text="I'm", start_ms=3900, end_ms=4100), dict(text="fine", start_ms=4120, end_ms=4500)]), 6.0),
            (dict(text="你好，今天天气怎么样？", aligned_items=[
                dict(text="你好", start_ms=200, end_ms=700), dict(text="今天", start_ms=900, end_ms=1300),
                dict(text="天气", start_ms=1310, end_ms=1700), dict(text="怎么样", start_ms=1710, end_ms=2400)]), 3.0)):
        crop = speech_crop(transcript, duration)
        tokens, blocks, texts = prepare_user(alignment, tokenizer, transcript, crop["start"], crop["chunks"])
        out["alignments"].append(dict(transcript=transcript, duration=duration, crop=crop, tokens=tokens, body_ids=blocks,
                                      body_texts=texts, gate=alignment.speech_gate(tokens, crop["chunks"], 0),
                                      gate_from_7=alignment.speech_gate(tokens, crop["chunks"], 7)))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--duo-src", required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(args.duo_src).resolve()))
    os.environ.setdefault("DUO_RUNTIME_DIR", tempfile.mkdtemp())
    import torch
    from duo.models.intent.streaming import StreamingIntent
    from duo.models.realization.modules import intent as intent_module, intent_conditioning as qc
    from duo.preprocessing import alignment
    from duo.serving import common
    modules = (StreamingIntent, qc, intent_module, alignment, torch)
    out_dir = Path(args.out_dir)
    trace = dict(source="inclusionAI/Duo@068e357ede2bdea233b408645301e522f560da73 duo/models/intent/streaming.py StreamingIntent",
                 tokenizer="char-level stand-in (specials and 'hello' by longest match, else code point)",
                 specials=SPECIALS, words=WORDS, intro=qc.INTRO, instruction=qc.EXPLICIT_SPEAK_INSTRUCTION, cue=qc.SPEECH_CUE,
                 timestamps=timestamps(common.clock_block), scenarios=[])
    for scenario in scenarios():
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:
            trace["scenarios"].append(run_scenario(modules, CharTokenizer(), scenario, root))
    (out_dir / "duo_intent_protocol_trace.json").write_text(json.dumps(trace, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if args.adapter:
        golden = real_goldens(modules, Path(args.adapter), common)
        golden["source"] = trace["source"] + "; tokenizer Duo-1.0-causal-base/intent_adapter@345945e90f7a4645b0b8234f38d786ff7a7ca8f6"
        (out_dir / "duo_intent_real_tokenizer.json").write_text(json.dumps(golden, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", out_dir)


if __name__ == "__main__":
    main()
