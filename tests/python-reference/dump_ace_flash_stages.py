"""What upstream's ACE Music V1 Flash code answers for prompts, plans, sampling cuts and stage control, for AceFlashSongWriterTests.

Usage: python -I dump_ace_flash_stages.py <ACE-Music-V1-Flash checkout> <folder holding loguru.py, or - when loguru is installed> <output file>
Reference: github.com/ACE-Music/ACE-Music-V1-Flash @ 009c3c6b22ec88ce1309a5f461a0ed292bb120a1. CPU only, no weights: the stage runs use a tokenizer of one id
per character and a model that replays a script. The sampling cuts are the MLX backend's ``truncate``, run on NumPy: it is the rule of vLLM, which the official
app uses on CUDA. The PyTorch fallback's function of the same name measures top-p on the whole distribution instead. Output goes to
tests/HartsyInference.Audio.Tests/Fixtures/AceFlash/stages.json (committed).
"""
import ast
import json
import sys
import types
from pathlib import Path

sys.path.insert(0, sys.argv[1])
if sys.argv[2] != "-":
    sys.path.insert(0, sys.argv[2])
import numpy as np
import torch
import yaml

from acemusic.backend.pytorch import lm_transformers as rules
from acemusic.lm import contract, stages

# One id per character below 0x3000, then the control tokens, then the music tokens.
TEXT_END, TURN_END, THINK_END, FIRST = 0x3000, 0x3002, 0x3005, 0x3010
SPECIAL = {"<|endoftext|>": TEXT_END, "<|im_start|>": TEXT_END + 1, "<|im_end|>": TURN_END, "<think>": THINK_END - 1, "</think>": THINK_END,
           ">\n": THINK_END + 2}   # one token that ends the score's marker and goes on, as the real tokenizer has

lyrics = [
    "", "   \n\t\n", "[Verse 1]\n  Hello there \r\nworld\rnow", "[Instrumental]", "[ * ]\n[Intro] [Solo]\n", "[00:12] [Chorus]", "[00:12] words",
    "\ufeff\u200b[Outro]\u200f", "a\u2028b\x0bc\x85d", "[Verse\nbroken", "na " * 1500, "\U0001f3b5" * 4100, "[]", "line\n\n\nend\n\n",
]
prompts = []
for caption in ("A warm jazz ballad", "\ufeff  two\nlines  "):
    for text in lyrics:
        user = contract.prepare_user_prompt(caption, text)
        prompts.append(dict(caption=caption, lyrics=text, instrumental=contract.is_instrumental_lyric(text),
                            chat=contract.build_chat_prompt(user + "\n\n# Reference\nnone\nuse_abc: false"),
                            chat_score=contract.build_chat_prompt(user + "\n\n# Reference\nnone\nuse_abc: true")))

long = "A nostalgic indie folk ballad with fingerpicked acoustic guitar, soft brushed drums and a breathy female voice that rises into a wide, hopeful chorus."
captions = [
    long, "Short", "with: a colon", "it's quoted", 'say "hi": now', "yes", "123", "# hash", "- dash", "tabs\there", "two\n\nparagraphs: here", "trailing space ",
    "unicode \u00e9\u4e2d\u6587 " * 12, "bell \x07 and \u2028 sep " + long, "N/A", "none", "'", "a" * 120, "\U0001f3b5 " * 30, "back\\slash: \\n", "%percent", "@at", "ends with:",
]
plans = []
def reading(text):
    meta = contract.parse_cot_metadata(text)
    out = {k: (None if meta.get(k) is None else str(meta[k])) for k in ("bpm", "keyscale", "timesignature", "language")}
    out["caption"] = meta.get("caption")
    out["duration"] = contract.inferred_duration_seconds(meta, units_per_second=1)
    return out
for i, caption in enumerate(captions):
    fields = {"bpm": 90 + i, "caption": caption, "duration": 100 + i, "keyscale": "F# minor" if i % 2 else "B\u266d major", "language": ["en", "no", "zh"][i % 3],
              "timesignature": "4" if i % 2 else "N/A"}
    body = yaml.safe_dump(fields, allow_unicode=True, sort_keys=False)
    text = f"<think>\n{body}</think>"
    plans.append(dict(text=text, read=reading(text), shortened=contract.replace_cot_duration(text, 77.5, units_per_second=1)))
for text in ("<think>\nbpm: 100\ncaption: one\n  two\n\n  three\nduration: 60\n</think>", "<think>\ncaption: x\nkeyscale:\nlanguage: ~\nduration: 12.50\n</think>",
             "<think>bpm: 80\nduration: 45</think>", "<think>\nbpm: 80\ncaption: x\n</think>"):
    entry = dict(text=text)
    try:
        entry["read"] = reading(text)
    except ValueError:
        entry["read"] = None
    entry["shortened"] = contract.replace_cot_duration(text, 77.5, units_per_second=1)
    plans.append(entry)
malformed = ["<think>\njust text\n</think>", "<think>\ncaption: a: b\nduration: 5\n</think>", "<think>\ncaption: 'open\nduration: 5\n</think>",
             "<think>\ncaption: \"bad \\q\"\nduration: 5\n</think>", "<think>\ncaption: @x\n</think>", "<think></think>", "<think>\ncaption: 'a' b\n</think>"]
for text in malformed:
    try:
        contract.parse_cot_metadata(text)
    except (ValueError, TypeError):
        continue
    raise SystemExit(f"PyYAML reads {text!r}")

given_cases = []
base = "<think>\nbpm: 90\ncaption: A song\n  in two lines\nduration: 120\nkeyscale: C major\nlanguage: en\ntimesignature: '4'\n</think>"
for text in (base, "<think>\ncaption: A song\n</think>", "<think>\nbpm: 90\nlanguage: en\n</think>"):
    for given in ({}, {"bpm": "90"}, {"bpm": "91"}, {"duration": "60"}, {"keyscale": "C major", "language": "'no'"}, {"timesignature": "4"}, {"duration": "120", "timesignature": "'4'"}):
        given_cases.append(dict(text=text, given=given, forced=stages.given_plan_prefix(text, given)))

head = "X:1\nT:A | song\nM:4/4\nK:C\n"
scores = [dict(text=text, bars=stages.completed_abc_prefix(text)) for text in (
    head + "CDEF|GABc|de", head + "CDEF|GABc||", head + "CDEF|GABc|]\n", head + "|:CDEF:|G", head + "z4|", head + "|", head + "CDEF", "CDEF|GABc|", "K:C",
    head + '"A|B"CDEF', head + 'CD|"C|"E', head + "CD|\n% a comment | here\nEF", head + "CD|\nw: la | la\n", head + "CD|\n  V:2 | x\nEF|G", head + "xy|", "")]


def mlx_truncate():
    """``truncate`` of acemusic/backend/mlx/sampled_round.py with NumPy in the place of mlx.core."""
    tree = ast.parse((Path(sys.argv[1]) / "acemusic/backend/mlx/sampled_round.py").read_text(encoding="utf-8"))
    body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "truncate"]
    library = types.ModuleType("mlx_dspark.sampling")
    library._topk_values = lambda probs, k: None  # asks for the full sort
    sys.modules.update({"mlx_dspark": types.ModuleType("mlx_dspark"), "mlx_dspark.sampling": library})
    scope = {"mx": np}
    exec(compile(ast.Module(body, []), "sampled_round.py", "exec"), scope)
    return lambda probs, **cut: torch.from_numpy(np.asarray(scope["truncate"](probs.double().numpy(), **cut)))


truncate = mlx_truncate()
cuts = []


def cut(logits, history, top_k, top_p, penalty, window, temperature):
    shaped = rules.penalize(logits, history, penalty, window) / temperature
    probs = truncate(torch.softmax(shaped, dim=-1), top_p=top_p, top_k=top_k)
    cuts.append(dict(top_k=top_k, top_p=top_p, penalty=penalty, window=window, temperature=temperature, logits=logits.tolist(), history=history, probs=probs.tolist()))


generator = torch.Generator().manual_seed(3)
for top_k, top_p, penalty, window, temperature in ((30, 0.9, 1.0, 0, 1.0), (100, 0.95, 1.2, 50, 1.0), (5, 0.5, 1.2, 3, 0.7), (4, 0.05, 1.0, 0, 1.0)):
    cut(torch.randn(160, generator=generator) * 2.5, torch.randint(0, 160, (70,), generator=generator).tolist(), top_k, top_p, penalty, window, temperature)
# Flat: the kept top-k holds far less than top_p of the whole distribution. Then ties at the edge of the nucleus and of the top-k.
cut(torch.randn(160, generator=generator) * 0.3, [], 20, 0.8, 1.0, 0, 1.0)
tied = torch.tensor([2.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, -5.0])
cut(tied, [], 6, 0.8, 1.0, 0, 1.0)
cut(tied, [], 6, 0.999, 1.0, 0, 1.0)


class Characters:
    eos_token_id = TEXT_END

    def encode(self, text, add_special_tokens=False):
        ids = []
        while text:
            literal = next((s for s in SPECIAL if text.startswith(s)), None)
            ids.append(SPECIAL[literal] if literal else ord(text[0]))
            text = text[len(literal or " "):]
        return ids

    def decode(self, ids, skip_special_tokens=False):
        names = {v: k for k, v in SPECIAL.items()}
        return "".join(names.get(i) or (f"<|{i - FIRST:05d}|>" if i >= FIRST else chr(i)) for i in ids)


class Script(stages.LMStages):
    """Replays one scripted continuation for every time the driver samples, and notes what it was asked."""

    def __init__(self, replies):
        self.tokenizer = Characters()
        self.first, self.last, self.think_id = FIRST, FIRST + contract.MUSIC_TOKEN_VOCAB - 1, THINK_END
        self.replies, self.calls, self.recipes = list(replies), [], {}

    def sample(self, state, *, seed, limit, cancel, emit):
        stage = state["stage"]
        self.calls.append(dict(stage=stage, prefix=self.decode(state["prefix"] + state["ids"]), seed=seed, limit=limit))
        self.recipes[stage] = self.sampling[stage]
        ends = {TEXT_END, TURN_END} | ({THINK_END} if stage == "plan" else set())
        reply = self.replies.pop(0)
        for token in (self.encode(reply) if isinstance(reply, str) else reply):
            if cancel.exists():
                raise stages.Paused
            if len(state["ids"]) >= limit:
                return "length", None
            state["ids"].append(token)
            codes = [token - FIRST] if token >= FIRST else []
            if stage == "music":
                state["music_tokens"].extend(codes)
            emit("delta", stage=stage, ids=[token], music_tokens=codes, text="")
            if stage == "abc" and "</abc>" in self.decode(state["ids"][-6:]):
                return "stop", "</abc>"
            if token in ends:
                return "stop", token
        if cancel.exists():
            raise stages.Paused
        return "length", None


music = [FIRST + c for c in (5, 9, 9, 2)] + [TURN_END]
good = "<think>\nbpm: 90\ncaption: A song\nduration: 120\nkeyscale: C major\nlanguage: en\ntimesignature: '4'\n</think>"
stuck = [FIRST + 1, FIRST + 2] + [FIRST + 7] * 16
runs = []
for name, options, replies in (
    ("plain", {}, [good, music]),
    ("short plan is lengthened", {}, [good.replace("120", "12"), music]),
    ("long plan is cut", {}, [good.replace("120", "900"), music]),
    ("duration given", {"duration": 12.5}, [good, "keyscale: C major\nlanguage: en\n</think>", music]),
    ("all given", {"duration": 60.0, "bpm": 100, "keyscale": "D minor", "timesignature": "3", "language": "no"},
     ["caption: A song\nduration: 61\n</think>", "keyscale: C major\n</think>", "language: en\n</think>", "</think>", "</think>", music]),
    ("a sharp key", {"keyscale": "F# minor"}, [good, "language: en\n</think>", music]),
    ("a plan without an end", {}, ["x" * 1500, good, music]),
    ("broken plans", {}, ["no plan<|im_end|>", "<think>\ncaption: a: b\n</think>", good, music]),
    ("budget", {"duration": 0.2}, [good, "</think>", [FIRST + i for i in range(40)]]),
    ("stuck once", {}, [good, stuck, music]),
    ("stuck at once", {}, [good, [FIRST + 7] * 20, music]),
    ("a score", {"abc": True}, [good, head + "CDEF|GABc|]\n</abc>", music]),
    ("a score whose last token goes on", {"abc": True, "duration": 12.5},
     [good, "keyscale: C major\nlanguage: en\n</think>", head + "CDEF|</abc>\n", music]),
    ("a score that ends too soon", {"abc": True}, [good, head + "CDEF|GA<|im_end|>", music]),
    ("a score without an end", {"abc": True}, [good, head + "C|" * 5000, music]),
    ("a score without a bar", {"abc": True}, [good, "no score<|im_end|>", music]),
    ("a score and stuck music", {"abc": True}, [good, head + "CDEF|</abc>", stuck, music]),
):
    model = Script(replies)
    job = {"options": dict(seed=77, caption="A style", lyrics="[Verse]\nla", **{"abc": False, "music": True, **options})}
    state = {}
    def emit(event, **fields):
        if event == "checkpoint":
            state.update(json.loads(json.dumps(fields["state"])))
    result = model.run(dict(job, cancel="cancel"), emit)
    assert result["status"] == "complete" and not model.replies, (name, result, model.replies)
    runs.append(dict(name=name, options=options, replies=[r if isinstance(r, str) else [int(t) for t in r] for r in replies], calls=model.calls,
                     plan=state["plan"], score=state.get("abc"), duration=state["condition"]["duration_seconds"], codes=state["music_tokens"]))

with open(sys.argv[3], "w", encoding="utf-8", newline="\n") as out:
    json.dump(dict(ids=dict(text_end=TEXT_END, turn_end=TURN_END, plan_end=THINK_END, first_music=FIRST), special=SPECIAL, prompts=prompts, plans=plans,
                   malformed=malformed, scores=scores, sampling=stages.SAMPLING_DEFAULTS, given=given_cases, cuts=cuts, runs=runs), out, indent=0)
print(len(prompts), "prompts", len(plans), "plans", len(given_cases), "given", len(cuts), "cuts", len(runs), "runs")
