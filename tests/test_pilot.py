import io
import json
from pathlib import Path
import tempfile
import unittest

from build_pilot import export, sessions, spoken
from prepare_dialogue import prepare


class PilotTests(unittest.TestCase):
    def test_persona_fields_excluded(self):
        src = io.BytesIO(b"1 your persona: private text\n2 hello !\thi .\t\twrong|hi\n"
                         b"1 partner's persona: biography\n2 new\tanswer\t\tfalse\n")
        self.assertEqual(list(sessions(src)), [["hello!", "hi."], ["new", "answer"]])
        with self.assertRaises(ValueError):
            list(sessions([b"1 missing fields\n"]))

    def test_priority_overlap_and_contacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seen = set()
            turns = ["What did you do?", "I went walking.", "How was the weather?", "It was sunny."]
            val, train = root / "val", root / "train"
            export([turns], "personachat", val, seen)
            candidates = [turns[:-1]+["Something different here."],
                          ["My number is 123456789"]+turns[1:],
                          ["This is a chatbot"]+turns[1:],
                          ["How did it go?", "I read a book.", "Was it good?", "It was great."]]
            counts = export(candidates, "personachat", train, seen)
            for key in ("accepted", "contact_like", "artifact", "shared_three_turns"):
                self.assertEqual(counts[key], 1)
            prepare([val, train], root/"out", input_splits={train: "train", val: "val"})
            self.assertIn(b"went walking", (root/"out/val-4.bin").read_bytes())
            self.assertNotIn(b"went walking", (root/"out/train-4.bin").read_bytes())

    def test_incomplete_calls_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"sample"
            path.write_text(json.dumps(dict(partial=True, rows=[])))
            with self.assertRaises(ValueError):
                list(spoken(path))
