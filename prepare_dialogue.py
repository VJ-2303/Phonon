"""Build session shards and compact reply indexes from normalized JSONL."""
import argparse
import hashlib
import json
import re
import sqlite3
import tempfile
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from phonon.data import ENTRY

TIERS = {
    1: "candor bnc2014 seamless swda sbcsae datahive_us",
    2: "sporc npr",
    3: "casualconversation askmen askwomen relationships offmychest",
    4: "empathetic_dialogues samsum personachat msc esconv dailytalk",
    5: "open_subtitles cornell meld friends",
}
SOURCES = {name: tier for tier, names in TIERS.items() for name in names.split()}
BANNED = re.compile(
    r"```|def\s+\w+\(|import\s+\w+|SELECT\s+|\\frac|\$\$|as an ai|it's important to note|"
    r"delve into|according to wikipedia|fun fact:|promo code|squarespace|betterhelp|https?://|"
    r"automoderator|\[music\]|sponsored by|\|.*\|.*\||\b(?:python|javascript|calculus|physics)\b",
    re.I,
)


def clean(row):
    if not isinstance(row, dict) or not isinstance(row.get("source"), str):
        return None
    source = row["source"].lower()
    tier = SOURCES.get(source)
    if not tier or row.get("bot"):
        return None
    if source == "seamless" and row.get("subset") != "Naturalistic":
        return None
    if source == "sporc" and (row.get("speakers_recomputed") is not True or row.get("unique_speaker_count") != 2):
        return None
    category = row.get("category")
    if tier == 2 and (not isinstance(category, str) or not category.strip()
                      or re.search("tech|science|finance|news", category, re.I)):
        return None
    if source == "open_subtitles" and (not row.get("contemporary") or row.get("genre") not in ("drama", "comedy")):
        return None
    raw = row.get("turns")
    if not isinstance(raw, list) or not raw or row.get("unique_speaker_count", 2) != 2:
        return None
    labelled = isinstance(raw[0], dict)
    turns = []
    speakers = set()
    last = None
    for i, turn in enumerate(row["turns"]):
        if labelled and isinstance(turn, dict):
            speaker, text = turn.get("speaker"), turn.get("text")
            if type(speaker) not in (str, int) or not str(speaker).strip():
                return None
            speaker = str(speaker).strip()
        elif not labelled and isinstance(turn, str):
            speaker, text = i % 2, turn
        else:
            return None
        if not isinstance(text, str):
            return None
        speakers.add(speaker)
        if len(speakers) > 2:
            return None
        if str(speaker).lower() == "automoderator" or re.search(r"[\x00-\x03\ud800-\udfff]", text):
            return None
        if tier == 4 and re.match(r"(your persona|partner.s persona|persona|summary):", text, re.I):
            continue
        text = " ".join(re.sub(r"<[^>]+>", "", text.replace("_comma_", ",")).split())
        if not text:
            continue
        if turns and speaker == last:
            turns[-1] += " " + text
        else:
            turns.append(text)
        last = speaker
    if not 4 <= len(turns) <= 80 or (tier == 3 and max(map(len, turns)) > 1000):
        return None
    joined = "\n".join(turns)
    if BANNED.search(joined) or not 3 <= len(joined.split()) / len(turns) <= 65:
        return None
    unusual = sum(not (c.isalnum() or c.isspace() or c in ".,!?'’\"-") for c in joined)
    if unusual > 0.02 * len(joined):
        return None
    return tier, turns


def serialize(turns):
    buf = bytearray(b"\x02")
    replies = []
    for i, text in enumerate(turns):
        buf.extend(b"B: " if i % 2 else b"A: ")
        start = len(buf)
        buf.extend(text.encode())
        buf.extend(b"\x03" if i == len(turns) - 1 else b"\n")
        if i % 2:
            replies.append((start, len(buf), i + 1))
    return bytes(buf), replies


def read_sessions(stream, binary_source):
    if binary_source is None:
        for line in stream:
            yield json.loads(line)
        return
    # A prefiltered shard must belong to a single known tier. Recover
    # session boundaries incrementally, without loading a corpus into RAM.
    pending = b""
    while chunk := stream.read(1024 * 1024):
        *sessions, pending = (pending + chunk).split(b"\x03")
        for session in sessions:
            if not session.startswith(b"\x02"):
                raise ValueError("Missing start-of-session marker")
            turns = session[1:].decode("utf8").split("\n")
            if any(not t.startswith("B: " if i % 2 else "A: ") for i, t in enumerate(turns)):
                raise ValueError("Expected alternating A/B turns")
            yield {"source":binary_source, "turns":[t[3:] for t in turns]}
        if len(pending) > 16 * 1024 * 1024:
            raise ValueError("Oversized or unterminated session")
    if pending:
        raise ValueError("Truncated final session")


def prepare(paths, dest, val_fraction=0.02, binary_source=None, *, input_splits=None):
    if input_splits is not None and (set(input_splits) != set(paths) or
                                     not set(input_splits.values()) <= {"train", "val"}):
        raise ValueError("Provide a train or val split for every input")
    if not 0 <= val_fraction < 1:
        raise ValueError("Invalid validation fraction")
    dest.mkdir(parents=True, exist_ok=False)
    counts = Counter()
    with ExitStack() as stack:
        tmp = stack.enter_context(tempfile.TemporaryDirectory(dir=dest))
        db = sqlite3.connect(tmp + "/seen")
        stack.callback(db.close)
        db.execute("CREATE TABLE seen (digest BLOB PRIMARY KEY) WITHOUT ROWID")
        files = {}
        def writer(name):
            if name not in files:
                files[name] = stack.enter_context((dest / name).open("wb"))
            return files[name]

        for path in paths:
            with open(path, "rb") as stream:
                for row in read_sessions(stream, binary_source):
                    result = clean(row)
                    if not result:
                        counts["filtered"] += 1
                        continue
                    tier, turns = result
                    data, replies = serialize(turns)
                    digest = hashlib.blake2b(data, digest_size=16).digest()
                    # Collapse case and punctuation variants while preserving turn boundaries.
                    canonical = "\n".join(" ".join(re.findall(r"\w+", t.casefold())) for t in turns)
                    key = hashlib.blake2b(canonical.encode(), digest_size=16).digest()
                    if not db.execute("INSERT OR IGNORE INTO seen VALUES (?)", (key,)).rowcount:
                        counts["duplicate"] += 1
                        continue
                    if input_splits is not None:
                        split = input_splits[path]
                    else:
                        split = "val" if int.from_bytes(digest[:8], "big") < val_fraction * 2**64 else "train"
                    base = f"{split}-{tier}"
                    out = writer(base + ".bin")
                    offset = out.tell()
                    out.write(data)
                    counts[base + "_bytes"] += len(data)
                    for start, end, n in replies:
                        record = ENTRY.pack(offset, offset + start, offset + end)
                        writer(base + ".idx").write(record)
                        if 20 <= n <= 50 and tier in (1, 4):
                            writer(base + ".long").write(record)
                            counts[base + "_long"] += 1
    (dest / "manifest.json").write_text(json.dumps(counts, indent=2))
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--val-fraction", type=float, default=0.02)
    parser.add_argument("--binary-source", choices=sorted(SOURCES.keys() - {"seamless", "sporc", "npr", "open_subtitles"}),
                        help="Read a prefiltered A/B .bin with this source instead of JSONL")
    args = parser.parse_args()
    print(prepare(args.inputs, args.out, args.val_fraction, args.binary_source))
