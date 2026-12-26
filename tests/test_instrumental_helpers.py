import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from lyra.cli import _request, parser
from lyra.music_tools.abc_tools import parse_abc
from lyra.music_tools.instrumentalize import convert_score


SCRIPTS = Path(__file__).resolve().parents[1] / "skills/yue2-music/scripts"
ABC = """X:1
T:
M:4/4
L:1/32
Q:1/4=88
V: Vocal clef=treble name="Vocal Melody" snm="Vocal"
V: Ins clef=treble name="Ins Melody" snm="Inst."
K:C
% verse
V: Vocal
"C"z8E16"F"z8|
V: Ins
G32|
"""


class InstrumentalHelpers(unittest.TestCase):
    def test_vocal_priority_preserves_nonoverlapping_instrumental_and_chord_positions(self):
        converted, report = convert_score(ABC)
        after = parse_abc(converted)
        self.assertEqual(after.voices["Vocal"].notes, [])
        self.assertEqual(after.voices["Vocal"].chords, [(0, "C"), (3, "F")])
        self.assertEqual(after.voices["Ins"].notes, [[0, 67, 1], [1, 64, 2], [3, 67, 1]])
        self.assertEqual(report["vocal_notes_transferred"], 1)

    def test_preserves_tied_pitch_across_bar_and_key_change(self):
        score = ABC.replace('"C"z8E16"F"z8|', '^F32-|[K:D]F8F24|').replace(
            "G32|", "Z|[K:D]z32|"
        )
        converted, _ = convert_score(score)
        original, result = parse_abc(score), parse_abc(converted)
        self.assertEqual(result.voices["Ins"].notes, original.voices["Vocal"].notes)
        self.assertEqual(result.voices["Vocal"].keys, original.voices["Vocal"].keys)

    def test_documented_wrappers_produce_usable_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "score.abc"
            source.write_text(ABC, encoding="utf-8")
            for script in ("instrumental.py", "instrumentalize.py", "compile_score.py"):
                subprocess.run([sys.executable, str(SCRIPTS / script), "--help"], check=True, capture_output=True)
            output = root / "instrumental.abc"
            subprocess.run([sys.executable, str(SCRIPTS / "instrumentalize.py"), str(source),
                            "--output", str(output)], check=True, capture_output=True)
            self.assertEqual(parse_abc(output.read_text()).voices["Vocal"].notes, [])
            request_path = root / "request.json"
            subprocess.run([sys.executable, str(SCRIPTS / "instrumental.py"), str(source),
                            "--output", str(request_path), "--mode", "melody"], check=True, capture_output=True)
            request = json.loads(request_path.read_text())
            self.assertEqual(request["lyrics"], "[Verse]")
            self.assertEqual(parse_abc(request["abc"]).voices["Vocal"].chords, [])
            args = parser().parse_args(["generate", str(request_path), "--output", directory])
            self.assertIn("no vocals", _request(args)["style"])
