"""Reference ids of a Hugging Face tokenizer folder as a diffusers pipeline calls it,
tokenizer(text, truncation=True, max_length=N, padding="max_length"), next to sentencepiece EncodeAsIds on the
folder's SentencePiece model (what ComfyUI's SPieceTokenizer runs).

    python dump_padded_tokenizer_ids.py OUT.json SENTENCEPIECE_FIXTURE.json MAX_LENGTH FOLDER SPM_FILE

SENTENCEPIECE_FIXTURE is umt5_ids.json from dump_sentencepiece_ids.py; its prompts come first. The script checks
that every row is the text ids, then the end id, then the padding id up to MAX_LENGTH, with the mask 1 exactly over
the text and end id, and fails otherwise; so the file keeps only the ids under the mask. Runs in the hartsy-ref:cpu
image (transformers and sentencepiece, no network).
"""
import hashlib
import json
import os
import re
import sys

EXTRA = [
    'A majestic lion resting on a rock at golden hour, ultra detailed, 8k, cinematic composition',
    'a (red:1.2) cat, (blue eyes), [background]',
    '  leading and trailing spaces  ',
    'tabs\tand\nnew lines',
    '一只猫 and γάτα',
    'literal special text </s> <s> <unk> <extra_id_0> stays text?',
    ' '.join(['word%d' % i for i in range(300)]),
]


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    out, fixture, max_length, folder, spm_file = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
    with open(fixture, encoding='utf-8') as f:
        first = next(iter(json.load(f)['models'].values()))
    prompts = [c['prompt'] for c in first['cases']] + EXTRA

    import sentencepiece
    import transformers

    tok = transformers.AutoTokenizer.from_pretrained(folder)
    sp = sentencepiece.SentencePieceProcessor(model_file=os.path.join(folder, spm_file))
    end, pad = tok.eos_token_id, tok.pad_token_id
    cases = []
    for p in prompts:
        enc = tok(p, truncation=True, max_length=max_length, padding='max_length')
        ids, mask = enc['input_ids'], enc['attention_mask']
        n = sum(mask)
        if (len(ids) != max_length or mask != [1] * n + [0] * (max_length - n) or ids[n - 1] != end
                or ids[n:] != [pad] * (max_length - n)):
            sys.exit(f'unexpected layout for {p!r}: {ids} {mask}')
        cases.append({'prompt': p, 'ids': ids[:n], 'sentencepiece': sp.EncodeAsIds(p)})
    files = {name: sha(os.path.join(folder, name))
             for name in (spm_file, 'tokenizer.json', 'tokenizer_config.json')
             if os.path.exists(os.path.join(folder, name))}
    result = {
        'versions': {'transformers': transformers.__version__, 'sentencepiece': sentencepiece.__version__},
        'class': type(tok).__name__,
        'files': files,
        'max_length': max_length,
        'end_id': end,
        'padding_id': pad,
        'cases': cases,
    }
    text = json.dumps(result, ensure_ascii=False, indent=1)
    with open(out, 'w', encoding='utf-8') as f:
        # One line per id list.
        f.write(re.sub(r'\[[\d,\s]*\]', lambda m: json.dumps(json.loads(m.group())), text) + '\n')
    print(result['class'], 'end', end, 'pad', pad, files)


if __name__ == '__main__':
    main()
