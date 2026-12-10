"""Token ids of Ideogram 4.6 prompts from the released tokenizer, built as the reference pipeline's `_tokenize` builds them: the user turn, then the
assistant turn unless the request has reference images. Needs the `tokenizers` package and the release's tokenizer.json.

    python -I dump_ideogram46_tokens.py --tokenizer <magic_prompt_lora/tokenizer.json> --out <Fixtures/Ideogram46>/tokens.json
"""
import argparse
import json

from tokenizers import Tokenizer

PROMPTS = [
    ("Change the horse from brown to white. Keep everything else the same.", True),
    ("A hand-painted shop sign that reads FRESH BREAD above a small bakery window, morning light, photograph.", False),
    ('{"instruction_caption":{"high_level_instruction":"The same poster from image 1 with the title \\"LAKE BOREAL\\"","content_change_instructions":'
     '[{"type":"object_modify","desc":"Change the canoe from red to yellow."}],"content_that_stay_the_same":[],"style_change_instructions":[],'
     '"style_that_stay_the_same":[]}}', True),
    ("caf\u00e9 \u7d05\u3044\u72d0 \U0001f98a  two  spaces\nand a line", False),
]

parser = argparse.ArgumentParser()
parser.add_argument("--tokenizer", required=True)
parser.add_argument("--out", required=True)
args = parser.parse_args()
with open(args.tokenizer, encoding="utf-8") as file:
    definition = json.load(file)
# Releases before 0.20 of `tokenizers` want each merge as one string; the file stores pairs.
definition["model"]["merges"] = [m if isinstance(m, str) else " ".join(m) for m in definition["model"]["merges"]]
tokenizer = Tokenizer.from_str(json.dumps(definition))
cases = []
for prompt, edit in PROMPTS:
    text = f"<|im_start|>user\n{prompt}<|im_end|>\n" + ("" if edit else "<|im_start|>assistant\n")
    cases.append({"prompt": prompt, "edit": edit, "ids": tokenizer.encode(text, add_special_tokens=False).ids})
with open(args.out, "w", encoding="utf-8", newline="\n") as file:
    json.dump(cases, file)
    file.write("\n")
for case in cases:
    print(case["edit"], len(case["ids"]), case["ids"][:12], case["ids"][-5:])
