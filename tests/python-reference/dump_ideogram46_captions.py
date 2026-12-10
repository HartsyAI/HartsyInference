"""Ideogram 4.6 caption fixture for the C# tests (Ideogram46CaptionTests): what the UNMODIFIED reference package
(github.com/ideogram-oss/ideogram4.6 @ 8d4685d, Apache-2.0) says about a list of captions, and what its magic prompt sends to and
makes of a language model's answer. No model runs. Needs torch, Pillow, requests and safetensors; `bitsandbytes`, `peft`,
`accelerate` and `transformers` are imported but unused here, so empty stand-ins take their place.

    python -I tests/python-reference/dump_ideogram46_captions.py --source <clone of ideogram4.6> --out tests/HartsyInference.Diffusion.Tests/Fixtures/Ideogram46/captions.json
"""
from __future__ import annotations

import argparse
import copy
import importlib
import json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

GOOD = {
    "high_level_description": "A café sign – “OPEN LATE” 🦊",
    "style_description": {"aesthetics": "warm", "lighting": "neon", "photo": "35mm", "medium": "photograph", "color_palette": ["#FF8800", "#101010"]},
    "compositional_deconstruction": {
        "background": "a wet street",
        "elements": [
            {"type": "text", "bbox": [100, 200, 300, 800], "text": "OPEN LATE", "desc": "red neon", "color_palette": ["#FF0000"]},
            {"type": "obj", "desc": "a fox"},
        ],
    },
}
EDIT = {
    "instruction_caption": {
        "high_level_instruction": "Make the hat red",
        "content_change_instructions": [{"type": "color", "desc": "hat becomes red"}],
        "content_that_stay_the_same": [{"type": "person", "desc": "the face"}],
        "style_change_instructions": [],
        "style_that_stay_the_same": [{"type": "lighting", "desc": "soft light"}],
    }
}


def edited(base: dict, change) -> dict:
    caption = copy.deepcopy(base)
    result = change(caption)
    return caption if result is None else result


def composition(c: dict) -> dict:
    return c["compositional_deconstruction"]


def reordered(source: dict, *first: str) -> dict:
    return {k: source[k] for k in [*first, *(k for k in source if k not in first)]}


def captions() -> dict[str, str]:
    def dump(value) -> str:
        return json.dumps(value, ensure_ascii=False)

    element = lambda c, i=0: composition(c)["elements"][i]  # noqa: E731
    cases = {
        "good": GOOD,
        "art": edited(GOOD, lambda c: c.update(style_description={"aesthetics": "a", "lighting": "b", "medium": "c", "art_style": "d"})),
        "edit": EDIT,
        "only composition": {"compositional_deconstruction": {"background": "", "elements": []}},
        "no composition": {"high_level_description": "x"},
        "unknown top key": edited(GOOD, lambda c: c.update(aspect_ratio="1:1")),
        "description not a string": edited(GOOD, lambda c: c.update(high_level_description=3)),
        "style both": edited(GOOD, lambda c: c["style_description"].update(art_style="oil")),
        "style neither": edited(GOOD, lambda c: c["style_description"].pop("photo") and None),
        "style order": edited(GOOD, lambda c: c.update(style_description=reordered(c["style_description"], "medium"))),
        "style missing medium": edited(GOOD, lambda c: c["style_description"].pop("medium") and None),
        "style unknown": edited(GOOD, lambda c: c["style_description"].update(mood="calm")),
        "style not a dict": edited(GOOD, lambda c: c.update(style_description=[])),
        "palette lower case": edited(GOOD, lambda c: c["style_description"].update(color_palette=["#ff8800", "red", 5])),
        "palette too long": edited(GOOD, lambda c: c["style_description"].update(color_palette=["#000000"] * 17)),
        "element palette too long": edited(GOOD, lambda c: element(c).update(color_palette=["#000000"] * 6)),
        "no background": edited(GOOD, lambda c: composition(c).pop("background") and None),
        "background not a string": edited(GOOD, lambda c: composition(c).update(background=None)),
        "no elements": edited(GOOD, lambda c: composition(c).pop("elements") and None),
        "elements first": edited(GOOD, lambda c: c.update(compositional_deconstruction=reordered(composition(c), "elements"))),
        "elements not a list": edited(GOOD, lambda c: composition(c).update(elements={})),
        "element not a dict": edited(GOOD, lambda c: composition(c)["elements"].append("fox")),
        "element without type": edited(GOOD, lambda c: element(c).pop("type") and None),
        "element of unknown type": edited(GOOD, lambda c: element(c).update(type="shape")),
        "text on an object": edited(GOOD, lambda c: element(c, 1).update(text="hi")),
        "text element without text": edited(GOOD, lambda c: element(c).pop("text") and None),
        "desc before text": edited(GOOD, lambda c: composition(c)["elements"].insert(0, {"type": "text", "desc": "d", "text": "t"})),
        "box short": edited(GOOD, lambda c: element(c).update(bbox=[1, 2, 3])),
        "box float": edited(GOOD, lambda c: element(c).update(bbox=[1.0, 2, 3, 4])),
        "box outside and inverted": edited(GOOD, lambda c: element(c).update(bbox=[900, 1200, 100, 10])),
        "edit missing keys": edited(EDIT, lambda c: c["instruction_caption"].pop("style_change_instructions") and None or c),
        "edit order": {"instruction_caption": reordered(EDIT["instruction_caption"], "style_that_stay_the_same")},
        "edit entries": edited(EDIT, lambda c: c["instruction_caption"].update(content_change_instructions=["x", {"type": "a"}, {"desc": "b", "type": "a"}, {"type": 1, "desc": "b"}])),
        "edit list not a list": edited(EDIT, lambda c: c["instruction_caption"].update(content_that_stay_the_same="all")),
        "edit with a caption": {**EDIT, "high_level_description": "x"},
        "edit not a dict": {"instruction_caption": "make it red"},
        "a list": [1],
    }
    raw = {name: dump(value) for name, value in cases.items()}
    raw["escaped"] = json.dumps(GOOD, ensure_ascii=True)
    raw["truncated"] = raw["good"][:60]
    return raw


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    for name in ("bitsandbytes", "peft", "peft.tuners", "peft.tuners.tuners_utils", "accelerate", "transformers"):
        module = types.ModuleType(name)
        module.__getattr__ = lambda attribute: MagicMock(name=attribute)  # type: ignore[method-assign]
        module.__path__ = []  # type: ignore[attr-defined]
        sys.modules[name] = module
    package = types.ModuleType("ideogram4")
    package.__path__ = [str(args.source / "src" / "ideogram4")]  # type: ignore[attr-defined]
    sys.modules["ideogram4"] = package
    verifier = importlib.import_module("ideogram4.caption_verifier").CaptionVerifier()
    magic = importlib.import_module("ideogram4.lora_magic_prompt")

    def attempt(function, response: str) -> str | None:
        try:
            return function(response)
        except (RuntimeError, json.JSONDecodeError):
            return None

    shuffled = {"aspect_ratio": "1:1", **reordered(GOOD, "compositional_deconstruction"), "note": 1.50}
    shuffled["compositional_deconstruction"] = {
        **composition(GOOD), "elements": [{"desc": "red", "text": "A \"B\" \\ / <c> & 'd'\n", "extra": [1, 2.0], "bbox": [0, 0, 9, 9], "type": "text"}, "odd"],
    }
    answer = {"target_canvas": {"aspect_ratio": "1:1"}, "instruction_caption": {
        **reordered(EDIT["instruction_caption"], "style_that_stay_the_same"), "extra": 1,
        "content_change_instructions": [{"desc": "é 🦊", "why": "x", "type": "color"}, "odd"]}}
    responses = {
        "caption": json.dumps(shuffled, ensure_ascii=False), "fenced": "```json\n" + json.dumps(GOOD, ensure_ascii=False, indent=2) + "\n```\n",
        "instruction": json.dumps(answer, ensure_ascii=False), "brief": json.dumps({"aspect_ratio": "1:1", "prompt": "subject: a fox\nmood: calm"}),
        "blank brief": '{"prompt": "  "}', "prose": "Sure! Here is your caption.", "list": "[1]",
    }
    fixture = {
        "verify": {name: {"caption": raw, "issues": verifier.verify_raw(raw)} for name, raw in captions().items()},
        "responses": {name: {
            "text": text,
            "caption": attempt(magic.parse_text_to_image_caption, text),
            "brief": attempt(magic.parse_brief, text),
            "instruction": attempt(lambda t: magic.extract_instruction_caption(magic._strip_code_fences(t)), text),
        } for name, text in responses.items()},
        "aspect": {f"{w}x{h}": magic.lowest_terms_aspect(w, h) for w, h in ((1024, 1024), (1920, 1088), (4096, 256), (256, 4096), (1000, 750), (1536, 256))},
        "text_turn": magic.text_to_image_user_turn("16:9", "a fox"),
        "edit_turn": magic.image_to_image_user_text("make it red", [(1000, 750), (1024, 1536)]),
    }
    args.out.write_text(json.dumps(fixture, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for name, entry in fixture["verify"].items():
        print(len(entry["issues"]), name)


if __name__ == "__main__":
    main()
