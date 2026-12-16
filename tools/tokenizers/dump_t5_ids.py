"""Reference ids for the base T5 tokenizer: every model's own tokenizer folder, three ways, on the same prompts.

    python dump_t5_ids.py OUT.json SENTENCEPIECE_FIXTURE.json NAME=FOLDER:CLASS [NAME=FOLDER:CLASS ...]

FOLDER holds the model's tokenizer files as upstream ships them; CLASS is T5Tokenizer or T5TokenizerFast, the
class upstream loads (from the repo's model_index.json or tokenizer_config.json). Each model is run up to three ways:
  spm         sentencepiece EncodeAsIds on FOLDER/spiece.model, when the folder has one;
  transformers CLASS.from_pretrained(FOLDER)(text, add_special_tokens=False).input_ids;
  tokenizers  tokenizers.Tokenizer.from_file(FOLDER/tokenizer.json).encode(text, add_special_tokens=False), with
              padding and truncation off, when the folder has one.
Every column of every model must give the same ids for a prompt, or the script fails; the file keeps those ids once
per prompt and, per model, the hashes of its files and the columns that gave them.
SENTENCEPIECE_FIXTURE is umt5_ids.json from dump_sentencepiece_ids.py; its prompts come first. Runs in the
hartsy-ref:cpu image (transformers, tokenizers and sentencepiece, no network).
"""
import hashlib
import json
import os
import re
import sys

# kind 'latin' = text the base T5 vocabulary covers, whose ids the change must keep; 'unknown' = runs of characters
# it does not have.
EXTRA = [
    ('latin', 'A majestic lion resting on a rock at golden hour, ultra detailed, 8k, cinematic composition'),
    ('latin', 'portrait photo of an elderly woman, soft window light, 85mm, f/1.8, film grain'),
    ('latin', 'Le chat dort sur le canapé, à côté de la fenêtre.'),
    ('latin', 'Der Hund läuft über die Straße; es regnet.'),
    ('latin', 'a (red:1.2) cat, (blue eyes), [background], <lora:x:0.8>'),
    ('latin', 'multiple   spaces\tand\nnew lines  '),
    ('unknown', '一位身穿红色连衣裙的女孩在雨后奔跑'),
    ('unknown', '고양이가 창가에 앉아 있다'),
    ('unknown', 'قطة تجلس على النافذة'),
    ('unknown', 'बिल्ली खिड़की पर'),
    ('unknown', 'Η γάτα κοιμάται'),
    ('unknown', '猫が窓辺に座っている'),
    ('unknown', 'a cat \U0001f431\U0001f431 and a dog \U0001f436'),
    ('unknown', 'mixed: café 猫犬 and 고양이, then Latin again'),
    ('unknown', 'neon sign reading “東京” over a rainy street'),
]


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    out, fixture = sys.argv[1], sys.argv[2]
    with open(fixture, encoding='utf-8') as f:
        first = next(iter(json.load(f)['models'].values()))
    cases = [{'kind': 'sentencepiece', 'prompt': c['prompt']} for c in first['cases']]
    cases += [{'kind': k, 'prompt': p} for k, p in EXTRA]
    prompts = [c['prompt'] for c in cases]

    import sentencepiece
    import tokenizers
    import transformers

    ids = [None] * len(prompts)
    models = {}
    for arg in sys.argv[3:]:
        name, rest = arg.split('=', 1)
        folder, cls = rest.rsplit(':', 1)
        entry = {'class': cls, 'files': {}, 'columns': []}
        for file in ('spiece.model', 'tokenizer.json', 'tokenizer_config.json'):
            path = os.path.join(folder, file)
            if os.path.exists(path):
                entry['files'][file] = sha(path)
        columns = {}
        spm_path = os.path.join(folder, 'spiece.model')
        if os.path.exists(spm_path):
            sp = sentencepiece.SentencePieceProcessor(model_file=spm_path)
            columns['spm'] = [sp.EncodeAsIds(p) for p in prompts]
        tok = getattr(transformers, cls).from_pretrained(folder)
        entry['transformers_class'] = type(tok).__name__
        columns['transformers'] = [tok(p, add_special_tokens=False).input_ids for p in prompts]
        json_path = os.path.join(folder, 'tokenizer.json')
        if os.path.exists(json_path):
            fast = tokenizers.Tokenizer.from_file(json_path)
            # Some files carry pad-to-max-length settings; the ids of the text are what is compared.
            fast.no_padding()
            fast.no_truncation()
            columns['tokenizers'] = [fast.encode(p, add_special_tokens=False).ids for p in prompts]
        for column, rows in columns.items():
            for i, row in enumerate(rows):
                if ids[i] is None:
                    ids[i] = row
                elif ids[i] != row:
                    sys.exit(f'{name} {column} differs on prompt {i} {prompts[i]!r}: {row} vs {ids[i]}')
            entry['columns'].append(column)
        models[name] = entry
        print(name, entry['transformers_class'], entry['columns'], entry['files'])
    for case, row in zip(cases, ids):
        case['ids'] = row
    result = {
        'versions': {'sentencepiece': sentencepiece.__version__, 'tokenizers': tokenizers.__version__,
                     'transformers': transformers.__version__},
        'cases': cases,
        'models': models,
    }
    with open(out, 'w', encoding='utf-8') as f:
        text = json.dumps(result, ensure_ascii=False, indent=1)
        # One line per id list.
        f.write(re.sub(r'\[[\d,\s]*\]', lambda m: json.dumps(json.loads(m.group())), text) + '\n')


if __name__ == '__main__':
    main()
