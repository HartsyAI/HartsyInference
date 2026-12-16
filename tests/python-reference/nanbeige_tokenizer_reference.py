"""Token ids of Nanbeige4.3-3B's own tokenizer through transformers (AutoTokenizer; the custom modeling code is not run), for the prompts of NanbeigeTokenizerParityTests.

Run in the hartsy-ref:cpu container (transformers 5.25.1, tokenizers 0.23.3, no network):
  docker run --rm --network none -v <model dir>:/model:ro -v <folder with ids.json>:/work:ro hartsy-ref:cpu python -I /work/nanbeige_tokenizer_reference.py
ids.json is the fixture Fixtures/Nanbeige/nanbeige_reference.json ({"prompts": {name: {"ids": [...]}}}). Prints one line per prompt and the number of mismatches.
"""
import json
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("/model")
expected = json.load(open("/work/ids.json"))["prompts"]
plain = [
    "The capital of France is",
    "Write a haiku about autumn rain.",
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)\n",
    "南北阁是由BOSS直聘自主研发的大语言模型，请用中文介绍一下你自己。",
    "  leading spaces,  double  spaces and a tab\there; numbers 12345 and 3.14159",
]
bad = 0
for i, text in enumerate(plain):
    got = tok(text)["input_ids"]
    same = got == expected[f"plain{i}"]["ids"]
    bad += not same
    print(f"plain{i}: {len(got)} ids, equal {same}")
chat = tok.apply_chat_template([{"role": "user", "content": "What is 17 times 23? Answer briefly."}], tokenize=True, add_generation_prompt=True)
if not isinstance(chat, list):
    chat = chat["input_ids"]
same = list(chat) == expected["chat0"]["ids"]
bad += not same
print(f"chat: {len(chat)} ids, equal {same}")
print("mismatches", bad)
