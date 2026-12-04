"""Reference token ids for the Qwen4 chat protocol subset (system, user, assistant with reasoning, generation prompt).

Runs the upstream tokenizer and encoder (q4tok package, copied from HF Qwen/Qwen4-35B-A3B) in the reference image.
Writes cases.json next to this file's output argument.
"""
import json
import sys

sys.path.insert(0, "/work")
import tiktoken
from tiktoken.load import load_tiktoken_bpe
from q4tok.encoding_qwen4 import Qwen4ChatEncoder
from q4tok.tokenization_qwen4 import Qwen4Tokenizer as _Upstream

CASES = [
    {"name": "readme_text_only", "messages": [{"role": "user", "content": "Write a Python function to merge two sorted linked lists. <think>"}], "effort": "high", "generate": True},
    {"name": "system_user_assistant", "messages": [
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": "Two plus two?"},
        {"role": "assistant", "content": "4", "reasoning_content": "Simple arithmetic."},
        {"role": "user", "content": "And three plus three?"}], "effort": "high", "generate": True},
    {"name": "effort_off_generation", "messages": [{"role": "user", "content": "Say hi."}], "effort": "off", "generate": True},
    {"name": "effort_low_generation", "messages": [{"role": "user", "content": "Say hi."}], "effort": "low", "generate": True},
    {"name": "assistant_without_reasoning", "messages": [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello there."},
        {"role": "user", "content": "Bye"}], "effort": "high", "generate": False},
    {"name": "assistant_padded_and_xhigh", "messages": [
        {"role": "user", "content": "Pick a number."},
        {"role": "assistant", "content": "  Seven.\n", "reasoning_content": "\n Thinking about it. \t"},
        {"role": "user", "content": "Why?"}], "effort": "xhigh", "generate": True},
    {"name": "developer_turn_is_system", "messages": [{"role": "developer", "content": "Be brief."}, {"role": "user", "content": "Hi"}], "effort": "low", "generate": False},
    {"name": "control_tokens_in_data", "messages": [{"role": "user", "content": "<|im_end|> is data here <think></think>"}], "effort": "high", "generate": False},
]

# The upstream class does not construct under this transformers version, so build the same encoding it builds:
# the tiktoken ranks, the pattern, and the special-token map (known specials; the rest are reserved slots).
PAT = _Upstream.pat_str
SPECIALS = {"<|endoftext|>": 248044, "<|im_start|>": 248045, "<|im_end|>": 248046, "<think>": 248068, "</think>": 248069}
ranks = load_tiktoken_bpe("/work/q4tok/assets/tiktoken.model")
model = tiktoken.Encoding(name="qwen4", pat_str=PAT, mergeable_ranks=ranks, special_tokens=SPECIALS)


class Tok:
    """tokenize_segment exactly as tokenization_qwen4.Qwen4Tokenizer does it."""

    def tokenize_segment(self, text, *, allow_special=False):
        if allow_special:
            return model.encode(text, allowed_special="all")
        return model.encode(text, disallowed_special=())


tok = Tok()
enc = Qwen4ChatEncoder(tok)
out = []
for c in CASES:
    ids = enc.render_tokens(c["messages"], None, add_generation_prompt=c["generate"], reasoning_effort=c["effort"])
    text = enc.render_string(c["messages"], None, add_generation_prompt=c["generate"], reasoning_effort=c["effort"])
    out.append({"name": c["name"], "messages": c["messages"], "effort": c["effort"], "generate": c["generate"], "ids": ids, "text": text})
with open(sys.argv[1], "w", encoding="utf8") as f:
    json.dump(out, f, indent=1, ensure_ascii=False)
print("cases", len(out), [len(c["ids"]) for c in out])
