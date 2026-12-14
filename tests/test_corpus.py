import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from build_corpus import (
    DIRECT_URLS,
    chunk_turns,
    clean_swda,
    extract_reddit_chains,
    fetch_sources,
    iter_cornell,
    iter_samsum,
    merge_turns,
)


class CorpusTests(unittest.TestCase):
    def test_clean_swda_and_merge(self):
        utts = [
            ("A", "Okay <beep>. /<<long pause>> {D Well, }"),
            ("B", ". /"),
            ("B", "[ [ I guess, +"),
            ("B", "I think, ] + {F uh, } I wonder ] if ((that)) worked. -/"),
            ("A", "Yes, /{C and } [ I don't, + I don't ] mind."),
        ]
        merged = merge_turns(utts)
        cleaned = merge_turns((t["speaker"], clean_swda(t["text"])) for t in merged)
        self.assertEqual(len(cleaned), 3)
        self.assertEqual(cleaned[0]["text"], "Okay. Well")
        self.assertEqual(cleaned[1]["text"], "uh, I wonder if that worked.")
        self.assertEqual(cleaned[2]["text"], "Yes, and I don't mind.")
        self.assertEqual(clean_swda("... -/"), "")

    def test_chunk_turns_preserves_long_windows_under_limit(self):
        turns = [{"speaker": i % 2, "text": f"turn {i}"} for i in range(130)]
        chunks = chunk_turns(turns, max_turns=60, limit=76)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertEqual(sum(len(c) for c in chunks), 130)
        for c in chunks:
            self.assertGreaterEqual(len(c), 20)
            self.assertLessEqual(len(c), 76)
            self.assertEqual(c[0]["speaker"], 0)

    def test_reddit_two_speaker_chain_extraction(self):
        utts = [
            {"id": "c1", "user": "alice", "reply_to": "sub", "text": "&gt; quote\nHey how are you?"},
            {"id": "c2", "user": "bob", "reply_to": "c1", "text": "Doing great, just got home!"},
            {"id": "c3", "user": "alice", "reply_to": "c2", "text": "Nice, cook anything good?"},
            {"id": "c4", "user": "bob", "reply_to": "c3", "text": "Made pasta and garlic bread."},
            {"id": "c5", "user": "carol", "reply_to": "c2", "text": "Third party hijack"},
        ]
        chains = list(extract_reddit_chains(utts))
        self.assertEqual(len(chains), 1)
        self.assertEqual([t["text"] for t in chains[0]], [
            "Hey how are you?",
            "Doing great, just got home!",
            "Nice, cook anything good?",
            "Made pasta and garlic bread.",
        ])

    def test_cornell_orders_utterances_by_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with zipfile.ZipFile(root / "movie_corpus.zip", "w") as zf:
                lines = [
                    json.dumps({"id": "L11", "conversation_id": "L10", "speaker": "u1", "text": "Reply 1"}),
                    json.dumps({"id": "L10", "conversation_id": "L10", "speaker": "u0", "text": "First line"}),
                    json.dumps({"id": "L13", "conversation_id": "L10", "speaker": "u1", "text": "Reply 2"}),
                    json.dumps({"id": "L12", "conversation_id": "L10", "speaker": "u0", "text": "Second line"}),
                ]
                zf.writestr("movie-corpus/utterances.jsonl", "\n".join(lines) + "\n")
            rows = list(iter_cornell(root))
            self.assertEqual(len(rows), 1)
            self.assertEqual([t["text"] for t in rows[0]["turns"]], [
                "First line", "Reply 1", "Second line", "Reply 2"
            ])

    def test_samsum_rejects_media_placeholders(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / "samsum_train.csv"
            csv_path.write_text(
                'id,dialogue,summary\n'
                '1,"Ann: Look!\nBob: <file_photo>\nAnn: Haha\nBob: Wild",s\n'
                '2,"Ann: Hey there\nBob: Hi! How is work?\nAnn: Busy today\nBob: Same here",s\n',
                encoding="utf8",
            )
            rows = list(iter_samsum(root))
            self.assertEqual(len(rows), 1)
            self.assertEqual(len(rows[0]["turns"]), 4)

    def test_fetch_sources_validates_names(self):
        self.assertIn("swda_convokit.zip", DIRECT_URLS)
        self.assertNotIn("swda_potts.zip", DIRECT_URLS)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                fetch_sources(Path(tmp), names=["nonexistent.zip"])


if __name__ == "__main__":
    unittest.main()
