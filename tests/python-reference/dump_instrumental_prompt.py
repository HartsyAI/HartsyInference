"""What the YuE2 reference answers for the words of an instrumental song, for the AbcInstrumentalPrompt tests (Notation).

Usage: py -3.12 -I dump_instrumental_prompt.py <YuE checkout> <output .json>
Reference: the YuE repository (Apache-2.0), skills/yue2-music/instrumental/scripts/instrumental.py: prepare (the style words), lyric_tags,
validate_score (the section-label rule) and plan_with_model (the planner's default style and lyrics). Standard library only.
Output goes to tests/HartsyInference.Audio.Tests/Fixtures/AbcScore/instrumental-prompt.json. The style words come out of the reference's own
prepare() run on a small valid score, not out of a copy of its code; the planner defaults are read from the reference source.
"""
import json
import re
import sys
import tempfile
from argparse import Namespace
from pathlib import Path

root = Path(sys.argv[1])
out = Path(sys.argv[2])
scripts = root / "skills/yue2-music/instrumental/scripts"
sys.path.insert(0, str(scripts))
import instrumental as inst

BASE = ("X:1\nT:\nM:4/4\nL:1/32\nQ:1/4=96\n"
        'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"\n'
        'V: Ins clef=treble name="Ins Melody" snm="Inst."\n'
        "K:C\n% verse\nV: Vocal\nZ|\nV: Ins\nC32|\n")

STYLES = [
    None, "", "Pop", "pop, upbeat.", "Instrumental", "instrumental jazz", "INSTRUMENTAL, lush strings,", "Instrumentally rich",
    "instrumental-ish piano", "Jazz, no vocals", "Jazz, NO SINGING, No Choir", "ambient. no spoken words", "  lofi hip hop  ",
    "rock...", "rock,.,.", "Instrumental, no vocals, no singing, no choir, no spoken words.", "piano, no vocals, no singing, no choir, no spoken words",
    "Instrumental.", ",", ".", "Éclectic piano", "ünderscore", "instrumental\tpiano", "instrumental_piano", "Instrumental; strings",
]


def prepare_style(style):
    """The style the reference's prepare() writes for this --style value."""
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        abc = folder / "in.abc"
        abc.write_text(BASE, encoding="utf-8")
        args = Namespace(repairs=None, events=None, abc=abc, style_file=None, style=style, id="x", empty_lyrics=False, seed=1,
                         output=folder / "out", source=None)
        inst.prepare(args)
        return (folder / "out" / "style.txt").read_text(encoding="utf-8").rstrip("\n")


def sections(*labels):
    return BASE.replace("% verse\n", "".join("% " + x + "\n" for x in labels))


def lyric_cases():
    texts = [
        BASE, sections("intro", "verse", "chorus", "outro"), sections("pre-chorus"), sections("verse", "pre-chorus", "chorus", "bridge", "interlude", "instrumental"),
        BASE.replace("% verse\n", ""), sections("verse", "verse"), sections("zzz"), sections("éclair"), sections("hello world"), sections("a1b2c"),
        sections("it's"), sections("ǆ"), sections("ß"), sections("VERSE"), sections("ver-se"), sections("x_y"), sections("ΑΣ"),
        BASE.replace("% verse\n", "%verse\n"), BASE.replace("% verse\n", "% verse \n"), BASE.replace("% verse\n", "% \n"),
        BASE.replace("\n", "\r\n"), BASE.replace("% verse\n", "% verse "), BASE.replace("% verse\n", "% verse\x0b"),
    ]
    return [{"abc": t, "tags": inst.lyric_tags(t)} for t in texts]


def section_cases():
    texts = [
        BASE, sections("intro", "verse", "chorus", "outro"), sections("pre-chorus", "chorus"), sections("verse", "verse"), sections("zzz"),
        sections("Verse"), sections("verse", "chorus", "verse"), sections("chorus", "chorus", "verse"), BASE.replace("% verse\n", ""),
        sections("verse ", "chorus"), sections("instrumental", "instrumental"), sections("intro", "intro", "intro"),
    ]
    cases = []
    for text in texts:
        try:
            inst.validate_score(text)
            refused = False
        except ValueError as error:
            refused = str(error) == "Use native section labels, without consecutive duplicate section comments"
            if not refused:
                raise
        cases.append({"abc": text, "refused": refused})
    return cases


source = (scripts / "instrumental.py").read_text(encoding="utf-8")
plan_style = re.search(r"style = style or '([^']+)'", source).group(1)
plan_lyrics = re.search(r"else '(\[Intro\][^']*)'\)", source).group(1).encode().decode("unicode_escape")
assert plan_style == "Instrumental, warm lyrical acoustic piano, no vocals, no singing, no choir", plan_style
assert plan_lyrics == "[Intro]\n\n[Verse]\n\n[Chorus]\n\n[Outro]\n", repr(plan_lyrics)

data = {
    "styles": [{"input": s, "output": prepare_style(s)} for s in STYLES],
    "defaultStyle": prepare_style(None),
    "planningStyle": plan_style,
    "planningLyrics": plan_lyrics,
    "lyricTags": lyric_cases(),
    "sections": section_cases(),
}
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(len(data["styles"]), "styles,", len(data["lyricTags"]), "lyric cases,", len(data["sections"]), "section cases")
