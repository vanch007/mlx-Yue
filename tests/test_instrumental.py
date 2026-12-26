"""Tests for instrumental generation and covers."""
from argparse import Namespace
from pathlib import Path
import pytest

from lyra.music_tools.abc_tools import parse_abc
from lyra.music_tools.instrumentalize import convert_score
from lyra.music_tools.instrumental import validate_score, validate_request
from lyra.cli import _request


FIXTURES = Path(__file__).parent / "fixtures" / "instrumental"


def test_convert_score_moves_vocal_melody_to_ins_and_clears_vocal():
    source = (FIXTURES / "example-ins.abc").read_text(encoding="utf-8")
    # Construct a score with vocal melody notes and empty Ins
    vocal_score = source.replace(
        '"G"z32|"D7"z32|"G"z32|"D7"z32|',
        '"G"d8e6d2B8z8|"D7"F8F8=F8z8|"G"d8e6d2B8z8|"D7"F8F8=F8z8|'
    ).replace(
        'd8e6d2B8z8|F8F8=F8z8|d8e6d2B8z8|F8F8=F8z8|',
        'z32|z32|z32|z32|'
    )
    converted, check = convert_score(vocal_score, overlap="vocal", keep_chords=True)
    assert check["vocal_notes_after"] == 0
    assert check["vocal_pitch_onset_duration_preserved"] is True
    assert check["meter_and_tempo_preserved"] is True

    parsed = parse_abc(converted)
    assert len(parsed.voices["Vocal"].notes) == 0
    assert len(parsed.voices["Ins"].notes) > 0
    # Chords must be preserved in Vocal
    assert len(parsed.voices["Vocal"].chords) > 0


def test_validate_score_enforces_instrumental_constraints():
    source = (FIXTURES / "example-ins.abc").read_text(encoding="utf-8")
    score = validate_score(source)
    assert score is not None

    # Adding a sounding note to Vocal should raise ValueError
    invalid = source.replace('"G"z32|', '"G"C32|')
    with pytest.raises(ValueError, match="Vocal contains sounding notes"):
        validate_score(invalid)


def test_validate_request_enforces_safe_lyrics():
    source = (FIXTURES / "example-ins.abc").read_text(encoding="utf-8")
    valid_req = {
        "id": "test_inst", "style": "Instrumental piano solo, no vocals",
        "lyrics": "", "abc": source, "cot": "full", "seed": 42
    }
    validate_request(valid_req)

    # Lyrics with sung words should fail
    invalid_req = dict(valid_req, lyrics="Hello world singing words")
    with pytest.raises(ValueError, match="Instrumental lyrics must be empty"):
        validate_request(invalid_req)


def test_cli_request_instrumental_defaults():
    args = Namespace(
        request=None, request_file=None, instrumental=True,
        style="Acoustic jazz", lyrics=None, lyrics_file=None,
        abc=None, mode="full", seed=123, cfg_scale=None, id="test"
    )
    req = _request(args)
    assert req["instrumental"] is True
    assert req["lyrics"] == ""
    assert "Instrumental" in req["style"]
    assert "no vocals" in req["style"]


def test_compile_events_roundtrips_minimal_instrumental_score():
    from lyra.music_tools.compile_score import compile_events

    data = {
        "bpm": 120,
        "key": "Am",
        "bars": [{"meter": "4/4", "section": "intro"}],
        "notes": [[0, 1, 69], [1, 1, 72], [2, 2, 76]],
        "chords": [[0, "Am"]],
    }
    text, check = compile_events(data)
    assert check["event_roundtrip"] is True
    parsed = parse_abc(text)
    assert parsed.voices["Vocal"].notes == []
    assert len(parsed.voices["Ins"].notes) == 3

