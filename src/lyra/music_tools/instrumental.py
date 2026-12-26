"""Create a native instrumental generation request from a two-voice ABC score."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

from .abc_tools import TOKEN, parse_abc
from .instrumentalize import convert_score

SECTIONS = {
    "intro", "verse", "pre-chorus", "chorus",
    "bridge", "interlude", "outro", "instrumental",
}


def validate_score(text: str):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("ABC must be nonempty text; let the agent write or repair the score first")
    score = parse_abc(text)
    if score.voices["Vocal"].notes:
        raise ValueError("Vocal contains sounding notes; move the intended lead to Ins and replace Vocal notes with rests")
    if not score.voices["Ins"].notes:
        raise ValueError("Ins has no sounding notes")
    for _, _, (_, d) in score.voices["Ins"].bars:
        if score.unit.denominator % (4 * d):
            raise ValueError("L is too coarse for the four-subbeat grid; scale ALL durations with a finer L")
    previous = None
    lines = text.splitlines()
    for line in lines:
        if line.startswith("% "):
            label = line[2:]
            if label not in SECTIONS or label == previous:
                raise ValueError("Use native section labels, without consecutive duplicate section comments")
            previous = label
    for index in score.music_lines:
        line = lines[index]
        if re.search(r"Z[234]?\|Z[234]?(?:\||$)", line):
            raise ValueError("Compress adjacent full-bar rests to Z2/Z3/Z4 inside each group")
        for bar in line[:-1].split("|"):
            if re.fullmatch(r"(?:z\d*)+", bar):
                raise ValueError("Use Z for an unannotated full-bar rest")
            for match in TOKEN.finditer(bar):
                if match.group("duration") == "1":
                    raise ValueError("Omit explicit duration 1 in the native notation")
    return score


def lyric_tags(abc: str) -> str:
    sections = re.findall(r"^% ([\w][\w -]*)$", abc, flags=re.MULTILINE)
    return "\n".join(f"[{name.strip().title()}]" for name in sections) or "[Instrumental]"


def validate_request(request: dict):
    fields = {"id", "style", "lyrics", "abc", "cot", "seed"}
    if not isinstance(request, dict) or set(request) != fields:
        raise ValueError("Request must contain exactly id, style, lyrics, abc, cot and seed")
    if not isinstance(request["id"], str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,100}", request["id"]):
        raise ValueError("id must be a safe filename")
    if type(request["seed"]) is not int or not 0 <= request["seed"] < 2**63:
        raise ValueError("seed must be an integer from 0 to 2**63-1")
    if not isinstance(request["style"], str) or not request["style"].strip():
        raise ValueError("Style must be nonempty")
    score = validate_score(request["abc"])
    if request["lyrics"] not in ("", lyric_tags(request["abc"])):
        raise ValueError("Instrumental lyrics must be empty or exactly the score section tags; no sung words")
    expected = "full" if score.voices["Vocal"].chords else "melody"
    if request["cot"] != expected:
        raise ValueError(f"Use cot={expected} for this score")
    return score


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("score", type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New request JSON file")
    parser.add_argument("--style", default="Instrumental music")
    parser.add_argument("--mode", choices=("full", "melody"), default="full")
    args = parser.parse_args(argv)
    abc, _ = convert_score(args.score.read_text(encoding="utf-8"), keep_chords=args.mode == "full")
    request = {"style": args.style, "lyrics": lyric_tags(abc), "cot": args.mode,
               "abc": abc, "instrumental": True}
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(request, output, ensure_ascii=False, indent=2)
        output.write("\n")
    return 0
