"""Transfer a native two-voice ABC melody to the instrumental voice."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path
import re

from .abc_tools import DURATIONS, parse_abc


PITCHES = ("=C", "^C", "=D", "^D", "=E", "=F", "^F", "=G", "^G", "=A", "^A", "=B")
LENGTHS = sorted(DURATIONS, reverse=True)


def _pitch_token(pitch: int) -> str:
    octave, chromatic = divmod(pitch - 60, 12)
    accidental, letter = PITCHES[chromatic]
    if octave > 0:
        return accidental + letter.lower() + "'" * (octave - 1)
    return accidental + letter + "," * -octave


def _duration_tokens(units: int, note: str | None, continues: bool) -> str:
    tokens = []
    for length in LENGTHS:
        while units >= length:
            units -= length
            suffix = str(length) if length != 1 else ""
            tie = "-" if note and (units or continues) else ""
            tokens.append((note or "z") + suffix + tie)
    return "".join(tokens)


def _note_at(notes, starts, time):
    index = bisect_right(starts, time) - 1
    if index >= 0:
        start, pitch, duration = notes[index]
        if time < start + duration:
            return index, pitch
    return None


def _bars(score, keep_chords):
    vocal, instrumental = (score.voices[name] for name in ("Vocal", "Ins"))
    notes = (vocal.notes, instrumental.notes)
    starts = [[note[0] for note in voice] for voice in notes]
    markers = defaultdict(list)
    for time, key in vocal.keys[1:]:
        for voice in ("Vocal", "Ins"):
            markers[voice, time].append(f"[K:{key}]")
    if keep_chords:
        for time, chord in vocal.chords:
            markers["Vocal", time].append(f'"{chord}"')

    bar_ends = {start + length for start, length, _ in vocal.bars}
    times = {Fraction(0), *bar_ends, *(time for _, time in markers)}
    for voice in notes:
        for start, _, duration in voice:
            times.update((start, start + duration))
    times = sorted(times)
    selected = {}
    for time in times:
        lead = _note_at(notes[0], starts[0], time)
        backing = _note_at(notes[1], starts[1], time)
        if lead is not None:
            selected[time] = (0, *lead)
        elif backing is not None:
            selected[time] = (1, *backing)
        else:
            selected[time] = None

    rendered = {"Vocal": [], "Ins": []}
    for name in rendered:
        boundaries = {Fraction(0), *bar_ends, *(time for voice, time in markers if voice == name)}
        if name == "Ins":
            boundaries.update(time for previous, time in zip(times, times[1:])
                              if selected[previous] != selected[time])
        boundaries = sorted(boundaries)
        bar = []
        for start, end in zip(boundaries, boundaries[1:]):
            units = (end - start) / (4 * score.unit)
            if units.denominator != 1:
                raise ValueError("Score events do not fall on its ABC unit grid")
            note = selected[start] if name == "Ins" else None
            bar.extend(markers[name, start])
            pitch = _pitch_token(note[2]) if note is not None else None
            bar.append(_duration_tokens(int(units), pitch, note == selected[end]))
            if end in bar_ends:
                rendered[name].append("".join(bar))
                bar.clear()
    return rendered


def convert_score(text: str, *, overlap: str = "vocal", keep_chords: bool = True) -> tuple[str, dict]:
    """Move the vocal lead to Ins, giving it priority only during overlaps."""
    if overlap != "vocal":
        raise ValueError("Only overlap='vocal' is supported")
    score = parse_abc(text)
    bars = _bars(score, keep_chords)
    offsets = dict.fromkeys(bars, 0)
    lines = []
    for index, line in enumerate(text.splitlines()):
        voice = score.music_lines.get(index)
        if voice is not None:
            measures = line.rstrip("|").split("|")
            count = sum(int(match[1] or "1") if (match := re.fullmatch(r"Z([2-4])?", bar.strip())) else 1
                        for bar in measures)
            start = offsets[voice]
            line = "|".join(bars[voice][start:start + count]) + "|"
            offsets[voice] += count
        elif index >= 8 and line.startswith("K:"):
            # All key changes are rendered at their original time as inline fields.
            continue
        lines.append(line)
    converted = "\n".join(lines) + "\n"
    after = parse_abc(converted)
    report = {
        "vocal_notes_transferred": len(score.voices["Vocal"].notes),
        "vocal_notes_after": len(after.voices["Vocal"].notes),
        "instrumental_notes_before": len(score.voices["Ins"].notes),
        "instrumental_notes_after": len(after.voices["Ins"].notes),
        "chords_preserved": keep_chords,
        "vocal_pitch_onset_duration_preserved": all(
            note in after.voices["Ins"].notes for note in score.voices["Vocal"].notes
        ),
        "meter_and_tempo_preserved": (
            score.bpm == after.bpm
            and score.voices["Vocal"].bars == after.voices["Vocal"].bars
        ),
    }
    return converted, report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("score", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="New ABC file")
    parser.add_argument("--strip-chords", action="store_true")
    args = parser.parse_args(argv)
    converted, report = convert_score(args.score.read_text(encoding="utf-8"), keep_chords=not args.strip_chords)
    with args.output.open("x", encoding="utf-8") as output:
        output.write(converted)
    print(json.dumps(report))
    return 0
