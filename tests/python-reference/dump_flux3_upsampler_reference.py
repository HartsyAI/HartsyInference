"""
Dumps the rules around FLUX.3's prompt upsampler from BFL's own code, for Flux3PromptUpsamplerTests.

From black-forest-labs/flux-3-image-klein at bfc8889 (Apache-2.0), src/flux3/bbox.py and pup.py:
  inputs        bbox.upsampling_input for a prompt and its locked rows
  reconciled    bbox.reconcile: an upsampler answer with the caller's boxes put back
  finished      bbox.is_finished per prompt
  sizes         pup.reference_size for 1, 2 and 3 references
With a third argument, the upsampler folder (black-forest-labs/flux-3-image-klein-pup), also writes
  prompts       the token ids of its chat template for each mode, image placeholders included

pup.py imports vLLM only inside its class, so nothing here needs it. The ids come from the folder's own
chat_template.jinja and tokenizer.json, rendered as transformers does (trim_blocks, lstrip_blocks).

Usage: python -I dump_flux3_upsampler_reference.py <flux-3-image-klein checkout> <output .json> [<upsampler folder> <ids .json>]
Requires: pillow; with the folder, also jinja2 and tokenizers.
"""
import json
import sys

LOCKED = [
    {"id": "obj_1", "bbox": [80, 100, 450, 420], "desc": "a red hot-air balloon"},
    {"id": "obj_2", "bbox": [300, 600, 950, 900], "desc": "a \"tall\" lighthouse"},
]
LOCKED_EDIT = [
    {"id": "dog", "from": "ref_image_0", "src_bbox": [100, 200, 500, 600], "tgt_bbox": None, "desc": "the dog"},
    {"id": "lamp", "from": "target", "src_bbox": None, "tgt_bbox": [10, 20, 300, 400], "desc": ""},
]
ANSWERS = [
    # The answer renames obj_1, moves obj_2 under its own id, adds one good row and several bad ones.
    (LOCKED, 'A valley [wide] with <balloon_1> and <obj_2> by <hill>. [{"id": "balloon_1", "bbox": [81, 100, 450, 421], "desc": " a crimson balloon "}, '
             '{"id": "obj_2", "bbox": [0, 0, 100, 100], "desc": "a white lighthouse [old]"}, {"id": "hill", "bbox": [500, 0, 1000, 1000], "desc": "a green hill"}, '
             '{"id": "uncited", "bbox": [1, 2, 30, 40], "desc": "x"}, {"id": "hill", "bbox": [1, 2, 30, 40], "desc": "again"}, '
             '{"id": "valley", "bbox": [5, 5, 5, 5], "desc": "flat"}, 7]'),
    (LOCKED, "No table at all."),
    (LOCKED_EDIT, 'Remove <dog>, add <lamp> and <cat>. [{"id": "dog", "from": "ref_image_0", "src_bbox": [1, 2, 3, 4], "tgt_bbox": null, "desc": ""}, '
                  '{"id": "cat", "from": "target", "src_bbox": null, "tgt_bbox": [10.5, 20, 30, 40], "desc": "a café cat"}, '
                  '{"id": "lamp", "from": "target", "src_bbox": null, "tgt_bbox": [10, 20, 300, 400], "desc": "a brass lamp"}]'),
    (LOCKED_EDIT, '<a> <b> [{"id": "a", "from": "ref_image_x", "src_bbox": [10, 20, 30, 40], "tgt_bbox": null, "desc": "bad origin"}, '
                  '{"id": "b", "from": "target", "src_bbox": [10, 20, 30, 40], "tgt_bbox": null, "desc": "target with a source"}]'),
]
FINISHED = [
    'A dog <dog_1>. [{"id": "dog_1", "bbox": [10, 20, 500, 600], "desc": "a dog"}]',
    'A dog. [{"id": "dog_1", "bbox": [10, 20, 500, 600], "desc": "a dog"}]',
    "A dog.",
]
SIZES = [(1024, 1024), (1000, 700), (4000, 3000), (50, 40), (16, 900), (3000, 20), (1448, 724), (33, 5000)]
REQUEST = "put a red bandana around the dog's neck"


def prompt_ids(folder, pup):
    import jinja2
    from tokenizers import Tokenizer

    environment = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
    environment.filters["tojson"] = lambda value: json.dumps(value, ensure_ascii=False)

    def fail(message):
        raise ValueError(message)

    environment.globals["raise_exception"] = fail
    with open(f"{folder}/chat_template.jinja", encoding="utf-8") as f:
        template = environment.from_string(f.read())
    with open(f"{folder}/system_prompts.json", encoding="utf-8") as f:
        systems = json.load(f)
    with open(f"{folder}/tokenizer.json", encoding="utf-8") as f:
        spec = json.load(f)
    # Merges are stored as pairs; tokenizers before 0.20 reads them only as "left right".
    spec["model"]["merges"] = [m if isinstance(m, str) else " ".join(m) for m in spec["model"]["merges"]]
    tokenizer = Tokenizer.from_str(json.dumps(spec))
    result = []
    for mode, tokens, boxes in [("t2i", [], None), ("i2i", [4, 6], None), ("t2i_bbox", [], LOCKED), ("i2i_bbox", [2], LOCKED_EDIT)]:
        text = pup.bbox.upsampling_input(REQUEST, boxes) if boxes else REQUEST
        content = text
        if tokens:
            content = [{"type": "image"} for _ in tokens] + [{"type": "text", "text": pup.I2I_SCAFFOLD[boxes is not None].format(instruction=text)}]
        rendered = template.render(messages=[{"role": "system", "content": systems[mode]}, {"role": "user", "content": content}],
                                   add_generation_prompt=True, enable_thinking=False)
        # The processor repeats each image's placeholder once per merged vision token.
        parts = rendered.split("<|image_pad|>")
        expanded = parts[0] + "".join("<|image_pad|>" * count + part for count, part in zip(tokens, parts[1:]))
        table = json.dumps(boxes, ensure_ascii=False) if boxes else None
        result.append({"mode": mode, "request": REQUEST, "boxes": table, "image_tokens": tokens,
                       "ids": tokenizer.encode(expanded, add_special_tokens=False).ids})
    return result


def main():
    root, output = sys.argv[1:3]
    sys.path.insert(0, f"{root}/src")
    from flux3 import pup
    from flux3.pup import bbox

    result = {
        "inputs": [{"prompt": " a wide valley \n", "table": json.dumps(rows, ensure_ascii=False), "text": bbox.upsampling_input(" a wide valley \n", rows)}
                   for rows in (LOCKED, LOCKED_EDIT)],
        "reconciled": [{"table": json.dumps(rows, ensure_ascii=False), "answer": answer, "result": bbox.reconcile(answer, rows)} for rows, answer in ANSWERS],
        "finished": [{"prompt": prompt, "finished": bbox.is_finished(prompt)} for prompt in FINISHED],
        "sizes": [{"size": size, "references": n, "read": pup.reference_size(*size, n)} for size in SIZES for n in (1, 2, 3)],
    }
    with open(output, "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
        f.write("\n")
    if len(sys.argv) > 4:
        with open(sys.argv[4], "w", encoding="utf-8", newline="\n") as f:
            json.dump(prompt_ids(sys.argv[3], pup), f)
            f.write("\n")


if __name__ == "__main__":
    main()
