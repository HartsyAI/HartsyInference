"""What the YuE2 reference ABC tools answer for a corpus of scores, for the ABC score tests (Notation).

Usage: py -3.12 -I dump_abc_score.py <YuE checkout> <folder holding the yue2 run folders> <output .json.gz>
Reference: the YuE repository (Apache-2.0), skills/yue2-music scripts abc_tools.py, instrumental/scripts compile_score.py and
instrumentalize.py. Standard library only. Output goes to tests/HartsyInference.Audio.Tests/Fixtures/AbcScore/cases.json.gz.
Times are written as integer ticks of 1/256 quarter note; the script asserts that every time is such a multiple.
"""
import gzip
import hashlib
import json
import random
import re
import sys
from fractions import Fraction
from pathlib import Path

root = Path(sys.argv[1])
runs = Path(sys.argv[2])
out = Path(sys.argv[3])
sys.path.insert(0, str(root / "skills/yue2-music/scripts"))
sys.path.insert(0, str(root / "skills/yue2-music/instrumental/scripts"))
import abc_tools as a
import compile_score as cs
import instrumentalize as ins

VOICES = a.VOICES


def tk(value):
    value = Fraction(value) * 256
    assert value.denominator == 1, value
    return int(value)


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def describe(score):
    voices = {}
    for name, v in score.voices.items():
        voices[name] = {
            "notes": [[tk(t), p, tk(d)] for t, p, d in v.notes],
            "bars": [[tk(s), tk(length), m[0], m[1]] for s, length, m in v.bars],
            "chords": [[tk(t), c] for t, c in v.chords],
            "keys": [[tk(t), k] for t, k in v.keys],
        }
    return {"bpm": score.bpm, "unit": score.unit.denominator, "ticks": tk(score.voices["Vocal"].time), "voices": voices}


def output_record(text, keep):
    record = {"sha": sha(text), "len": len(text)}
    if keep:
        record["text"] = text
    return record


def run_strip(text, voice, keep):
    try:
        return {"ok": True, **output_record(a.strip_chords(text, voice), keep)}
    except a.AbcError as error:
        return {"ok": False, "message": str(error)}


def run_convert(text, overlap, keep_chords, keep):
    labels = {line[2:] for line in text.splitlines() if line.startswith("% ")}
    added = labels - cs.SECTIONS
    cs.SECTIONS.update(added)
    try:
        converted, check = ins.convert_score(text, overlap=overlap, keep_chords=keep_chords)
    except Exception as error:
        return {"ok": False, "type": type(error).__name__, "message": str(error)}
    finally:
        cs.SECTIONS.difference_update(added)
    affected = [[x["ins_note"], tk(Fraction(x["onset"])), x["pitch"], tk(Fraction(x["duration"])),
                 [[tk(Fraction(s)), tk(Fraction(d))] for s, d in x["retained_segments"]]] for x in check["affected_ins_notes"]]
    return {"ok": True, **output_record(converted, keep), "unknownSection": bool(added and any(("% " + l) in text for l in added)),
            "unchanged": check["unaltered_ins_notes"], "outputIns": check["output_ins_notes"], "affected": affected,
            "seconds": check["nominal_seconds"]}


def run_case(case_id, kind, text, keep):
    case = {"id": case_id, "kind": kind, "text": text}
    try:
        score = a.parse(text)
    except a.AbcError as error:
        case.update(accepted=False, message=str(error))
        case["convert"] = {"vocal_keep": run_convert(text, "vocal", True, False)}
        return case
    case.update(accepted=True, **describe(score))
    case["seconds"] = float(score.voices["Vocal"].time * 60 / score.bpm)
    case["strip"] = {v: run_strip(text, v, keep) for v in ("both", "Vocal", "Ins")}
    case["convert"] = {"vocal_keep": run_convert(text, "vocal", True, keep), "vocal_drop": run_convert(text, "vocal", False, keep),
                       "error_keep": run_convert(text, "error", True, keep)}
    return case


# ---- hand written corpus -------------------------------------------------------------------------------------------

def score(vocal, ins="Z|", meter="4/4", key="C", extra=""):
    return ("X:1\nT:\nM:" + meter + "\nL:1/32\nQ:1/4=88\n"
            'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"\n'
            'V: Ins clef=treble name="Ins Melody" snm="Inst."\n'
            "K:" + key + "\n% verse\nV: Vocal\n" + vocal + "\nV: Ins\n" + ins + "\n" + extra)


def native(vocal, ins, meter="4/4", key="C", extra=""):
    return score(vocal, ins, meter, key, extra).replace("Q:1/4=88", "Q:1/4=96")


def hand_cases():
    good = [
        score("F8C8=F8F8|", key="D"), score("^F8f8=F8f8|"), score("^F32|F32|", "Z2|"), score("^F32-|F8F24|", "Z2|"),
        score('"C"C16-"Am7"C16|'), score("^^F16__B16|"), score("F32|", key="F#m"), score("F16[K:D]F16|", "z16[K:D]z16|"),
        score("C8D8E8|", meter="6/8"), score("C32|", extra="V: Vocal\nM:3/4\nD24|\nV: Ins\nM:3/4\nZ|\n"), score("Z4|", "Z4|"),
        score('"Cmaj7/G"C16"Dbaug"C16|', "E32|"), score('"C"C32|', "E32|"), score("C32|"), score("C16-C16|"), score("C16C16|"),
        score("C16z16|"), score("z16C16|"), score("C32|").replace("=88", "=80"),
        native('"C"C8D8E16|', "Z|"), native('"C"z32|C16z16|', "E32|z16G16|"), native("z8C16z8|", "G32|"), native("C32|", "E32|"),
        native('"C"z24^F8-|', "Z|", extra='V: Vocal\nM:5/8\nK:F#\n"F#"F16-F4|\nV: Ins\nM:5/8\nK:F#\nZ|\n'),
        native('"C"C8"G7"D8"Am"E16|', "Z|"), native("Z|", "Z|"), native("C32|", "Z|", extra="% outro\nV: Vocal\nM:3/4\nD24|\nV: Ins\nM:3/4\nZ|\n"),
        native("C8[K:G]F24|", "z8[K:G]z24|"), native("C32|", "Z|").replace("% verse", "% Verse"),
        native("C32|", "Z|").replace("% verse", "% verse\n% chorus"),
        native("C32|", "Z|", extra="% verse\nV: Vocal\nC32|\nV: Ins\nZ|\n"),
        native("C32|", "Z|", extra="% chorus \nV: Vocal\nC32|\nV: Ins\nZ|\n"),
        native("C32|", "Z|", extra="V: Vocal\nK:D\nC32|\nV: Ins\nK:D\nZ|\n"),
        native("C32|", "Z|", extra="V: Vocal\nK:D\nC32|\nV: Ins\nZ|\n"),
        native("C32|", "Z|").replace("\n", "\r\n"), native("C32|", "Z|").replace("\n", "\r"),
        native('"C"C32|', "Z|").replace("\n", "\r\n"), native("C32|", "Z|") + "\n", native("C032|", "Z|"),
        native("C32 |", "Z|"), native("C16　C16|", "Z|"), native("C16\x1fC16|", "Z|"), native("C16\x0bC16|", "Z|"),
        "﻿" + native("C32|", "Z|"), native("C32|", "Z|", meter="3/512").replace("L:1/32", "L:1/1024"),
        native("C32|", "Z|", meter="1/512").replace("L:1/32", "L:1/512"),
        native("z1|", "Z|", meter="1/1024").replace("L:1/32", "L:1/1024"),
        native("Z|", "C32|"), native("Z|", "z32|"),
    ]
    bad = [
        score("C16|"), score("C48|"), score("C32-|"), score("C32-|D32|", "Z2|"), score("C32-|z32|", "Z2|"),
        score("C32-|=C32|", "Z2|", key="D").replace("C32-|", "^C32-|"), score("z32-|"), score("^z32|"), score("C10C22|"),
        score("C/2C31|"), score("(3C8D8E8|"), score("[CEG]32|"), score("C16>C16|"), score("{C}D32|"), score("C32||"),
        score("C32:|"), score("Z1|"), score("Z5|"), score('"C13"C32|'), score('"A7alt"C32|'), score('C32"C"|'),
        score("C32|", '"C"Z|'), score("C16[K:D]C16|"), score("C32|").replace("L:1/32", "L:1/3"),
        score("C32|").replace("K:C", "K:Cmix"), score("C32|").replace("% verse", "%%MIDI program 1"),
        score("C32|").replace("C32|", "C32|C32|C32|C32|C32|"), score("C32|", "Z2|"),
    ]
    assert len(bad) == 28
    big = ["X:1\nT:\nM:" + "9" * 20 + "/4\nL:1/32\nQ:1/4=88\n" + score("Z|").split("Q:1/4=88\n")[1],
           score("Z|").replace("Q:1/4=88", "Q:1/4=" + "9" * 30),
           score("Z|", "Z|", meter="1/4").replace("M:1/4", "M:4294967296/4"),
           score("Z4|", "Z4|", extra="V: Vocal\nM:9223372036854775807/1\nZ|\nV: Ins\nM:9223372036854775807/1\nZ|\n")]
    return good, bad, big


def log_scores():
    found = {}
    for path in sorted(runs.glob("*/*/run.log")):
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        i = 0
        while i < len(lines):
            clean = re.sub(r"\x1b\[[0-9;]*m", "", re.sub(r"^\d+ ", "", lines[i]))
            if clean.endswith("abc X:1"):
                block = ["X:1"]
                i += 1
                while i < len(lines):
                    clean = re.sub(r"\x1b\[[0-9;]*m", "", re.sub(r"^\d+ ", "", lines[i]))
                    if not re.match(r'^(%|[XTMLQVK]:|"|[A-Gz\[]|Z)', clean):
                        break
                    block.append(clean)
                    i += 1
                found["\n".join(block) + "\n"] = path
            i += 1
    return list(found)


# ---- random corpus -------------------------------------------------------------------------------------------------

KEYLIST = list(a.KEYS)
METERS = [(4, 4), (3, 4), (6, 8), (5, 8), (7, 8), (2, 4), (3, 8), (12, 8), (2, 2), (5, 16), (1, 1), (9, 8)]
DUR = sorted(a.DURATIONS)
SECTIONS = ["intro", "verse", "pre-chorus", "chorus", "bridge", "interlude", "outro", "instrumental"]
ROOTS = ["C", "D", "E", "F", "G", "A", "B", "Bb", "F#", "Db", "Ab", "C#", "Ebb"]
SLASH = ["", "", "", "/G", "/Bb", "/C#"]


def fill(rng, units):
    result = []
    while units:
        part = rng.choice([d for d in DUR if d <= units])
        result.append(part)
        units -= part
    return result


class Voice:
    def __init__(self, name):
        self.name = name
        self.forced = None


def note_text(rng):
    acc = rng.choice(["", "", "", "", "", "^", "_", "=", "^^", "__"])
    letter = rng.choice("CDEFGAB")
    if rng.random() < 0.5:
        return acc + letter + "," * rng.choice([0, 0, 1, 2])
    return acc + letter.lower() + "'" * rng.choice([0, 0, 1])


def bar_tokens(rng, voice, units, chords, last, allow_tie_end):
    tokens = []
    for index, part in enumerate(fill(rng, units)):
        text = ""
        if chords and rng.random() < 0.45:
            text += '"' + rng.choice(ROOTS) + rng.choice(a.QUALITIES) + rng.choice(SLASH) + '"'
        suffix = "" if part == 1 else str(part)
        if voice.forced is not None:
            body = voice.forced
            voice.forced = None
        elif rng.random() < 0.25:
            tokens.append(text + "z" + suffix)
            continue
        else:
            body = note_text(rng)
        tie = rng.random() < 0.12
        tokens.append((text, body, suffix, tie))
    # a tie may not leave the voice, and may not be followed by a rest, so resolve it here
    result = []
    for position, token in enumerate(tokens):
        if isinstance(token, str):
            result.append(token)
            continue
        text, body, suffix, tie = token
        nxt = tokens[position + 1] if position + 1 < len(tokens) else None
        if tie:
            if nxt is not None and isinstance(nxt, str):
                tie = False
            elif nxt is None and last:
                tie = False
            elif nxt is not None:
                tokens[position + 1] = (nxt[0], body, nxt[2], nxt[3])
            else:
                voice.forced = body
        result.append(text + body + suffix + ("-" if tie else ""))
    return result


def random_score(rng):
    key = rng.choice(KEYLIST)
    meter = rng.choice(METERS)
    den = rng.choice([16, 32, 32, 64])
    if den * meter[0] % meter[1]:
        den = 64 if meter[1] != 16 else 64
        if den * meter[0] % meter[1]:
            meter = (4, 4)
    lines = ["X:1", "T:", f"M:{meter[0]}/{meter[1]}", f"L:1/{den}", f"Q:1/4={rng.choice([60, 88, 96, 120, 133])}",
             'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"', 'V: Ins clef=treble name="Ins Melody" snm="Inst."', "K:" + key]
    voices = [Voice("Vocal"), Voice("Ins")]
    groups = rng.randint(1, 4)
    cur_meter = meter
    last_section = None
    for g in range(groups):
        change = ""
        fields = []
        if g and rng.random() < 0.2:
            cand = rng.choice(METERS)
            if den * cand[0] % cand[1] == 0:
                cur_meter = cand
                fields.append("M:%d/%d" % cand)
        if g and rng.random() < 0.2:
            fields.append("K:" + rng.choice(KEYLIST))
        if rng.random() < 0.5:
            label = rng.choice(SECTIONS + (["refrain"] if rng.random() < 0.05 else []))
            lines.append("% " + label)
        units = cur_meter[0] * den // cur_meter[1]
        count = rng.randint(1, 4)
        inline = rng.random() < 0.08 and units >= 2
        offset = (0 if rng.random() < 0.5 else rng.randint(1, units - 1)) if inline else 0
        inline_key = rng.choice(KEYLIST)
        inline_bar = rng.randrange(count)
        for voice in voices:
            lines.append("V: " + voice.name)
            lines.extend(fields)
            bars = []
            for b in range(count):
                last = g == groups - 1 and b == count - 1
                if b == inline_bar and inline:
                    tokens = (bar_tokens(rng, voice, offset, voice.name == "Vocal", False, True)
                              + ["[K:" + inline_key + "]"]
                              + bar_tokens(rng, voice, units - offset, voice.name == "Vocal", last, False))
                    bars.append("".join(tokens))
                elif voice.forced is None and rng.random() < 0.3 and not (b == inline_bar and inline):
                    bars.append("Z")
                else:
                    bars.append("".join(bar_tokens(rng, voice, units, voice.name == "Vocal", last, False)))
            merged, i = [], 0
            while i < len(bars):
                if bars[i] == "Z":
                    j = i
                    while j < len(bars) and bars[j] == "Z" and j - i < 4:
                        j += 1
                    merged.append("Z" + (str(j - i) if j - i > 1 else ""))
                    i = j
                else:
                    merged.append(bars[i])
                    i += 1
            lines.append("|".join(merged) + "|")
    return "\n".join(lines) + "\n"


ALPHABET = ['"', "|", "-", "[", "]", "K:D", "^", "_", "=", ",", "'", " ", "\t", "\r", "\n", "\x0b", "\x1f", " ", "　", " ",
            "z", "Z", "C", "e", "0", "1", "8", "16", "48", "49", "/", ":", "%", "(", "{", ">", "~", "é", "😀"]


def pick(rng, text):
    body = text.find("K:") + 3
    if 3 < body < len(text) and rng.random() < 0.8:
        return rng.randrange(body, len(text))
    return rng.randrange(len(text)) if text else 0


def mutate(rng, text):
    ops = rng.randint(1, 3)
    for _ in range(ops):
        kind = rng.randrange(9)
        lines = text.split("\n")
        if kind == 0 and text:
            i = pick(rng, text)
            text = text[:i] + text[i + 1:]
        elif kind == 1:
            i = pick(rng, text)
            text = text[:i] + rng.choice(ALPHABET) + text[i:]
        elif kind == 2 and text:
            i = pick(rng, text)
            text = text[:i] + rng.choice(ALPHABET) + text[i + 1:]
        elif kind == 3 and len(lines) > 1:
            del lines[rng.randrange(len(lines))]
            text = "\n".join(lines)
        elif kind == 4 and len(lines) > 1:
            i = rng.randrange(len(lines))
            lines.insert(i, lines[rng.randrange(len(lines))])
            text = "\n".join(lines)
        elif kind == 5:
            i = rng.randrange(min(len(lines), 8) if rng.random() < 0.2 else len(lines))
            digits = [m for m in re.finditer(r"[0-9]+", lines[i])]
            if digits:
                m = rng.choice(digits)
                lines[i] = lines[i][:m.start()] + str(rng.choice([1, 2, 3, 4, 8, 16, 32, 64, 0, 99])) + lines[i][m.end():]
                text = "\n".join(lines)
        elif kind == 6:
            text = text.replace("\n", rng.choice(["\r\n", "\r", "\n\n"]), rng.choice([1, 2, 99]))
        elif kind == 7 and len(lines) > 2:
            i, j = rng.sample(range(len(lines)), 2)
            lines[i], lines[j] = lines[j], lines[i]
            text = "\n".join(lines)
        elif kind == 8:
            lines = [l.replace("-", "", 1) if rng.random() < 0.3 else l for l in lines]
            text = "\n".join(lines)
    return text


def main():
    rng = random.Random(20261216)
    cases = []
    pairs = []
    good, bad, big = hand_cases()
    counter = 0

    def add(kind, text, keep=False):
        nonlocal counter
        case = run_case(counter, kind, text, keep)
        counter += 1
        cases.append(case)
        return case

    for p in sorted(root.glob("examples/*.abc")) + sorted(root.glob("skills/yue2-music/instrumental/assets/*.abc")):
        add("example:" + p.name, p.read_bytes().decode("utf-8"), keep=True)
    for t in good:
        add("hand", t, keep=True)
    for t in bad:
        add("hand-bad", t, keep=True)
    for t in big:
        case = add("by-design", t, keep=True)
        case["byDesign"] = True
    logs = log_scores()
    for t in logs:
        add("run-log", t, keep=True)
    randoms = []
    for _ in range(300):
        case = add("random", random_score(rng))
        randoms.append(case)
    valid = [c for c in randoms if c["accepted"]]
    for _ in range(420):
        base = rng.choice(valid)
        case = add("mutation", mutate(rng, base["text"]))
        case["base"] = base["id"]
    # compare pairs: a base against its strip output and against its mutants
    for c in cases:
        if c["kind"] == "mutation" and c["accepted"]:
            base = cases[c["base"]]
            for voices, allow in ((("Vocal", "Ins"), False), (("Vocal",), False), (("Ins",), True)):
                r = a.compare(a.parse(base["text"]), a.parse(c["text"]), voices, allow)
                pairs.append({"before": base["id"], "after": c["id"], "voices": list(voices), "allowTempo": allow,
                              "match": r["match"], "differences": r["differences"]})
    for c in cases:
        if c["accepted"] and c["kind"] in ("hand", "example:score.abc") and c["strip"]["both"]["ok"] and "text" in c["strip"]["both"]:
            r = a.compare(a.parse(c["text"]), a.parse(c["strip"]["both"]["text"]))
            pairs.append({"before": c["id"], "afterText": c["strip"]["both"]["text"], "voices": ["Vocal", "Ins"], "allowTempo": False,
                          "match": r["match"], "differences": r["differences"]})
    data = {"reference": "YuE 1116bea76032bee5668e5f097294d082fa0b84f0",
            "runLogScores": len(logs), "cases": cases, "compare": pairs}
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(filename="", mode="wb", fileobj=out.open("wb"), mtime=0) as handle:
        handle.write(json.dumps(data, separators=(",", ":")).encode("utf-8"))
    accepted = sum(1 for c in cases if c["accepted"])
    print(len(cases), "cases,", accepted, "accepted,", len(pairs), "compare pairs,", len(logs), "log scores,", out.stat().st_size, "bytes")


main()
