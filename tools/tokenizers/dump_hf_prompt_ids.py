"""Reference for the umT5 prompt tests: upstream prompt cleaning and Hugging Face tokenizer.json ids.

Two steps, because no single environment here has both ftfy and the tokenizers package:
  1. python dump_hf_prompt_ids.py clean CASES.json [SENTENCEPIECE_FIXTURE.json]
     Wan / LongCat / FastFrames / diffusers prompt_clean on every case: ftfy.fix_text, html.unescape twice, strip,
     then regex \\s+ -> ' ', strip (wan/modules/tokenizers.py basic_clean + whitespace_clean). Needs ftfy and regex.
     The optional fixture (umt5_ids.json from dump_sentencepiece_ids.py) adds its prompts as kind 'sentencepiece'.
  2. python dump_hf_prompt_ids.py ids CASES.json OUT.json NAME=tokenizer.json [NAME=tokenizer.json ...]
     tokenizers.Tokenizer.from_file(...).encode(text, add_special_tokens=False).ids for every raw and cleaned case.
The fixture made from these is tests/HartsyInference.ModelAssets.Tests/Fixtures/SentencePiece/umt5_hf_ids.json.
"""
import hashlib
import html
import json
import sys

ENGLISH_LONG = (
    'A cinematic tracking shot of a lone hiker crossing a windswept ridge at golden hour, '
    'long shadows stretching across the snow, distant peaks fading into haze, '
    'the camera slowly orbits as clouds race overhead, 35mm film grain, shallow depth of field, '
    'soft rim light on the jacket, breath visible in the cold air, highly detailed, photorealistic.'
)
CHINESE_LONG = (
    '\u4e00\u4f4d\u8eab\u7a7f\u7ea2\u8272\u8fde\u8863\u88d9\u7684\u5973\u5b69\u5728\u96e8\u540e\u7684'
    '\u8001\u8857\u4e0a\u5954\u8dd1\uff0c\u5730\u9762\u4e0a\u7684\u6c34\u6d3c\u5012\u6620\u7740\u9713'
    '\u8679\u706f\u5149\uff0c\u955c\u5934\u7f13\u7f13\u8ddf\u968f\uff0c\u7535\u5f71\u611f\u6784\u56fe'
    '\uff0c\u9ad8\u6e05\u7ec6\u8282\uff0c\u67d4\u548c\u7684\u5149\u7ebf\u3002'
)
WAN_DEFAULT_NEGATIVE = (
    '\u8272\u8c03\u8273\u4e3d\uff0c\u8fc7\u66dd\uff0c\u9759\u6001\uff0c\u7ec6\u8282\u6a21\u7cca\u4e0d\u6e05'
    '\uff0c\u5b57\u5e55\uff0c\u98ce\u683c\uff0c\u4f5c\u54c1\uff0c\u753b\u4f5c\uff0c\u753b\u9762\uff0c\u9759'
    '\u6b62\uff0c\u6574\u4f53\u53d1\u7070\uff0c\u6700\u5dee\u8d28\u91cf\uff0c\u4f4e\u8d28\u91cf\uff0cJPEG'
    '\u538b\u7f29\u6b8b\u7559\uff0c\u4e11\u964b\u7684\uff0c\u6b8b\u7f3a\u7684\uff0c\u591a\u4f59\u7684\u624b'
    '\u6307\uff0c\u753b\u5f97\u4e0d\u597d\u7684\u624b\u90e8\uff0c\u753b\u5f97\u4e0d\u597d\u7684\u8138\u90e8'
    '\uff0c\u7578\u5f62\u7684\uff0c\u6bc1\u5bb9\u7684\uff0c\u5f62\u6001\u7578\u5f62\u7684\u80a2\u4f53\uff0c'
    '\u624b\u6307\u878d\u5408\uff0c\u9759\u6b62\u4e0d\u52a8\u7684\u753b\u9762\uff0c\u6742\u4e71\u7684\u80cc'
    '\u666f\uff0c\u4e09\u6761\u817f\uff0c\u80cc\u666f\u4eba\u5f88\u591a\uff0c\u5012\u7740\u8d70'
)

# kind 'ordinary' = everyday text whose ids the change must keep; the rest exercise one rule each.
CASES = [
    ('ordinary', 'a cat sitting on a windowsill at sunset, cinematic lighting'),
    ('ordinary', 'A red sports car drives along a coastal road, 4K, highly detailed.'),
    ('ordinary', 'na\u00efve caf\u00e9, cr\u00e8me br\u00fbl\u00e9e'),
    ('ordinary', '\u041a\u043e\u0448\u043a\u0430 \u0441\u043f\u0438\u0442 \u043d\u0430 \u0434\u0438\u0432\u0430\u043d\u0435'),
    ('ordinary', '\u4e00\u53ea\u732b\u5750\u5728\u7a97\u53f0\u4e0a'),
    ('ordinary', '\uace0\uc591\uc774\uac00 \ucc3d\uac00\uc5d0 \uc549\uc544 \uc788\ub2e4'),
    ('ordinary', '\u0642\u0637\u0629 \u062a\u062c\u0644\u0633 \u0639\u0644\u0649 \u0627\u0644\u0646\u0627\u0641\u0630\u0629'),
    ('ordinary', 'Hello, world! (test) [x] {y} "quoted" \'single\' - dash; colon: 50% & more? #tag @name'),
    ('ordinary', '1234567890 3.14159 1,000,000 2026-12-16 10:30'),
    ('ordinary', ''),
    ('ordinary', ENGLISH_LONG),
    ('ordinary', 'a (red:1.2) cat, (blue eyes), [background]'),
    ('long_chinese', CHINESE_LONG),
    ('wan_negative', WAN_DEFAULT_NEGATIVE),
    ('double_spaces', 'multiple   spaces   between words'),
    ('double_spaces', '  leading and trailing  '),
    ('whitespace', '   '),
    ('whitespace', ' '),
    ('whitespace', ' \t\n '),
    ('multi_line', 'first line\nsecond line\n\nthird line after a blank'),
    ('multi_line', 'tabs\tbetween\twords\r\nand a windows break'),
    ('emoji', 'synthwave \U0001f3b9\U0001f306 neon city'),
    ('emoji', 'a flamingo \U0001f9a9 at dawn'),
    ('html', 'salt &amp; pepper, &quot;quoted&quot;, 5 &lt; 6, caf&eacute;, &#39;tick&#39;'),
    ('curly_quotes', '\u201cHello,\u201d she said, \u2018it\u2019s fine\u2019'),
    ('full_width', '\uff21\uff22\uff23 \uff11\uff12\uff13\uff0c\uff08\u732b\uff09\uff01'),
    ('ligature', 'the \ufb01rst \ufb02ower'),
    ('nbsp', 'non\u00a0breaking\u00a0space and zero\u200bwidth'),
    ('rare', '\U0001d11e musical symbol'),
    ('rare', '\u16a0\u16c7\u16bb runes'),
    ('rare', 'mixed: caf\u00e9 \U0001d11e \u732b'),
    # ftfy fixes the engine's cleaner does not reproduce; the test checks they still differ, so its list stays true.
    ('full_width', 'half-width \uff76\uff80\uff76\uff85 and \uffe0'),
    ('terminal_escape', '\x1b[31mred\x1b[0m text'),
    ('primes', '6\u2032 2\u2033 tall, \u0149 \u01c4'),
    ('brackets', '\u4e00\u53ea\uff08\u7ea2\u8272\uff09\u7684\u732b'),
    ('brackets', '\u4e00\u53ea\uff08\u7ea2\u8272\uff1a1.5\uff09\u7684\u732b'),
    ('brackets', '&#40;red&#41; cat &#92;(x&#58;2)'),
    ('brackets', 'a \uff3c\uff08quiet\uff09 room'),
    ('not_covered', 'mojibake caf\u00c3\u00a9'),
    ('not_covered', 'say &quothi&quot'),
]


def prompt_clean(text):
    import ftfy
    import regex as re
    text = ftfy.fix_text(text)
    text = html.unescape(html.unescape(text))
    text = text.strip()
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def main():
    if sys.argv[1] == 'clean':
        import ftfy
        pairs = list(CASES)
        if len(sys.argv) > 3:
            with open(sys.argv[3], encoding='utf-8') as f:
                fixture = json.load(f)
            model = next(iter(fixture['models'].values()))
            pairs += [('sentencepiece', c['prompt']) for c in model['cases']]
        cases = [{'kind': k, 'prompt': p, 'clean': prompt_clean(p)} for k, p in pairs]
        with open(sys.argv[2], 'w', encoding='utf-8') as f:
            json.dump({'ftfy': ftfy.__version__, 'cases': cases}, f, ensure_ascii=False, indent=1)
            f.write('\n')
        return
    import tokenizers
    with open(sys.argv[2], encoding='utf-8') as f:
        data = json.load(f)
    models = {}
    for arg in sys.argv[4:]:
        name, path = arg.split('=', 1)
        with open(path, 'rb') as f:
            sha = hashlib.sha256(f.read()).hexdigest()
        tok = tokenizers.Tokenizer.from_file(path)
        models[name] = {
            'tokenizer_json_sha256': sha,
            'prompt_ids': [tok.encode(c['prompt'], add_special_tokens=False).ids for c in data['cases']],
            'clean_ids': [tok.encode(c['clean'], add_special_tokens=False).ids for c in data['cases']],
        }
        print(name, sha)
    data['tokenizers'] = tokenizers.__version__
    data['models'] = models
    with open(sys.argv[3], 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
        f.write('\n')


if __name__ == '__main__':
    main()
