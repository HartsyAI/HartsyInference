"""Reference ids for the SentencePiece byte-fallback tests: upstream sentencepiece EncodeAsIds over a fixed prompt list.

Usage (any image with sentencepiece; the tests' fixture was made with sentencepiece 0.2.x, offline):
    python dump_sentencepiece_ids.py OUT.json NAME=PATH.model [NAME=PATH.model ...]

For each model it records the sha256, the id of the <0x00> piece (null when the model has no byte pieces) and, per
prompt, the ids and whether any id is a byte piece. `ordinary` marks the prompts meant as everyday input; the rest
are chosen to reach byte fallback in a large multilingual vocabulary.
"""
import hashlib
import json
import sys

import sentencepiece

ORDINARY = [
    'a cat sitting on a windowsill at sunset, cinematic lighting',
    'A red sports car drives along a coastal road, 4K, highly detailed.',
    'Portrait of an old fisherman, oil painting, dramatic shadows',
    'naïve café, crème brûlée',
    'Straße über München',
    '¿Dónde está la biblioteca?',
    'Кошка спит на диване',
    'Η γάτα κοιμάται',
    '一只猫坐在窗台上',
    '猫が窓辺に座っている',
    '고양이가 창가에 앉아 있다',
    'قطة تجلس على النافذة',
    'बिल्ली खिड़की पर बैठी है',
    'Hello, world! (test) [x] {y} "quoted" \'single\' - dash; colon: 50% & more? #tag @name',
    '1234567890 3.14159 1,000,000 2026-12-16 10:30',
    'multiple   spaces   between words',
    '',
    '   ',
    ' \t\n ',
]

RARE = [
    '\U0001d11e musical symbol',
    'ᚠᛇᚻ runes',
    '\U00010348 gothic letter',
    'ꙮ',
    'a flamingo \U0001f9a9 at dawn',
    '\U00013000',
    'mixed: café \U0001d11e 猫',
]


def first_byte_piece(sp):
    for i in range(sp.get_piece_size()):
        if sp.is_byte(i):
            return i
    return None


def main():
    out = sys.argv[1]
    models = {}
    for arg in sys.argv[2:]:
        name, path = arg.split('=', 1)
        with open(path, 'rb') as f:
            data = f.read()
        sp = sentencepiece.SentencePieceProcessor(model_proto=data)
        cases = []
        for kind, prompts in (('ordinary', ORDINARY), ('rare', RARE)):
            for prompt in prompts:
                ids = sp.encode_as_ids(prompt)
                cases.append({'prompt': prompt, 'kind': kind, 'ids': ids,
                              'byte_fallback': any(sp.is_byte(i) for i in ids)})
        models[name] = {'sha256': hashlib.sha256(data).hexdigest(), 'first_byte_piece': first_byte_piece(sp),
                        'cases': cases}
        print(name, len(cases), 'prompts;', sum(c['byte_fallback'] for c in cases), 'reach byte fallback')
    result = {'sentencepiece': sentencepiece.__version__, 'models': models}
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
        f.write('\n')


if __name__ == '__main__':
    main()
