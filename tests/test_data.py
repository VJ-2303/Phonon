import io
import json
import tempfile
import unittest
from pathlib import Path
from prepare_dialogue import clean, prepare, serialize, read_sessions
from phonon.data import Dialogue


def fixture(i=0):
    return dict(source="candor", turns=[f"I was walking home at {i} today.",
        "Was it raining again?", "Yeah it was pouring outside.", "Oh that sounds awful."] * 6)


class TestData(unittest.TestCase):
    def test_filter(self):
        for source in ["ultrachat", "sporc", "seamless", "open_subtitles", "unknown"]:
            self.assertIsNone(clean(dict(fixture(), source=source)))
        for text in ["https://spam.com", "As an AI", "hello\x02", "promo code", "[music]"]:
            row = fixture()
            row["turns"][1] = text
            self.assertIsNone(clean(row))

    def test_serialization(self):
        buf, replies = serialize(["Hey", "Okay", "Yeah", "Sure"])
        self.assertEqual(buf, b"\x02A: Hey\nB: Okay\nA: Yeah\nB: Sure\x03")
        self.assertEqual([buf[a:b] for a, b, _ in replies], [b"Okay\n", b"Sure\x03"])

    def test_binary_import(self):
        row = fixture()
        data, _ = serialize(row["turns"])
        self.assertEqual(list(read_sessions(io.BytesIO(data * 2), "candor")), [row, row])
        with self.assertRaises(ValueError):
            list(read_sessions(io.BytesIO(data[:-1]), "candor"))

    def test_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            file = root / "input"
            file.write_text("".join(json.dumps(fixture(i)) + "\n" for i in [*range(100), 0]))
            counts = prepare([file], root / "out", 0.5)
            self.assertEqual(counts["duplicate"], 1)
            for split in ("train", "val"):
                ds = Dialogue(root / "out", 1024, 128, split, True)
                for i in range(20):
                    row = ds.sample(i)
                    self.assertEqual(row, ds.sample(i))
                    self.assertEqual(len(row), 1152)
                    self.assertEqual(row.count(b"\x02"), 1)
                    self.assertTrue(row[1024:].startswith((b"Was", b"Oh")))
                    self.assertGreaterEqual(row.count(b"\n"), 19)
                for shard in ds.shards:
                    shard.file.close()
                    shard.entries.close()
                    shard.data.close()
