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

    def test_speakers_and_variants(self):
        turns = [dict(speaker=i, text=t) for i, t in zip("ABAB", fixture()["turns"])]
        row = dict(source="candor", turns=turns)
        self.assertIsNotNone(clean(row))
        self.assertIsNone(clean(dict(row, unique_speaker_count=3)))
        for bad in ["plain", {}, dict(speaker="C", text="Another person speaks here.")]:
            self.assertIsNone(clean(dict(row, turns=turns + [bad])))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "in"
            variant = dict(fixture(), turns=[t.upper() + "!" for t in fixture()["turns"]])
            path.write_text(json.dumps(fixture()) + "\n" + json.dumps(variant))
            self.assertEqual(prepare([path], Path(tmp)/"out")["duplicate"], 1)

    def test_invalid_offsets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"train-1.bin").write_bytes(b"invalid")
            (root/"train-1.idx").write_bytes(bytes(24))
            ds = Dialogue(root, 32, 16)
            with self.assertRaisesRegex(ValueError, "Invalid reply"):
                ds.sample(1)
            ds.shards[0].file.close()
            ds.shards[0].data.close()
            ds.shards[0].entries.close()

    def test_bad_metadata(self):
        for row in [None, {}, dict(source=None),
                    dict(fixture(), source="sporc", speakers_recomputed=True, unique_speaker_count="2"),
                    dict(fixture(), source="npr", category=12)]:
            self.assertIsNone(clean(row))

    def test_verify_shards(self):
        from phonon.data import verify_shards
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "source"
            src.write_text(json.dumps(fixture()))
            out = root / "out"
            prepare([src], out, 0)
            self.assertEqual(verify_shards(out), {"train-1.bin": 12})
            for suffix in ("idx", "long", "bin"):
                path = out / ("train-1." + suffix)
                raw = path.read_bytes()
                for damaged in (raw[:-1], raw + raw[:1], b"\x00" * len(raw)):
                    path.write_bytes(damaged)
                    with self.assertRaises(ValueError):
                        verify_shards(out)
                path.write_bytes(raw)
