"""Create a native instrumental generation request from a two-voice ABC score."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

from .instrumentalize import convert_score


def lyric_tags(abc: str) -> str:
    sections = re.findall(r"^% ([\w][\w -]*)$", abc, flags=re.MULTILINE)
    return "\n".join(f"[{name.strip().title()}]" for name in sections) or "[Instrumental]"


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
