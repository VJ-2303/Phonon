"""Build separate PersonaChat training and DataHive evaluation shards offline."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import tarfile

from phonon.data import Dialogue, verify_shards
from prepare_dialogue import clean, prepare

ARCHIVE_SHA = "507cf8641d333240654798870ea584d854ab5261071c5e3521c20d8fa41d5622"
CONTACT = re.compile(r"@|www\.|https?://|(?:\d[ .()+-]*){7}|\b\S+\.(?:com|org|net)\b", re.I)


ARTIFACT = re.compile(
    r"_|\b(?:persona|chatbot|click here|mturk|hit id|crowdworker|my number|"
    r"address is|call me at|email me|phone number)\b|\b(\w+)(?:\s+\1){3,}\b", re.I)


def sessions(lines):
    """Read only the paired utterances, ignoring biographies and retrieval choices."""
    turns = []
    previous = 0
    for line in lines:
        number, content = line.decode("utf8").rstrip("\r\n").split(" ", 1)
        index = int(number)
        if index == 1 and turns:
            yield turns
            turns = []
        if index != 1 and index != previous + 1:
            raise ValueError("Broken PersonaChat turn sequence")
        previous = index
        fields = content.split("\t")
        if len(fields) == 1 and content.startswith(("your persona:", "partner's persona:")):
            continue
        if len(fields) != 4 or not all(fields[:2]):
            raise ValueError("Malformed PersonaChat pair")
        turns.extend(re.sub(r" +([,.?!:;])", r"\1", text).strip() for text in fields[:2])
    if turns:
        yield turns


def spoken(path):
    sample = json.loads(path.read_text())
    if sample["partial"] or len(sample["rows"]) != sample["num_rows_total"]:
        raise ValueError("Incomplete DataHive download")
    for item in sample["rows"]:
        row = item["row"]
        if item["truncated_cells"] or row["language"] != "en" or row["pii_words"]:
            raise ValueError("Incomplete or unexpected DataHive row")
        yield [{"speaker": t["channel"], "text": t["text"]} for t in row["transcript"]]


def export(rows, source, path, seen):
    counts = Counter()
    with path.open("x", encoding="utf8") as out:
        for turns in rows:
            counts["sessions"] += 1
            result = clean(dict(source=source, turns=turns))
            if not result:
                counts["filter"] += 1
                continue
            _, texts = result
            if CONTACT.search("\n".join(texts)):
                counts["contact_like"] += 1
                continue
            if any(ARTIFACT.search(t) for t in texts):
                counts["artifact"] += 1
                continue
            keys = [" ".join(re.findall(r"\w+", t.casefold())) for t in texts]
            if not all(keys) or max(Counter(keys).values()) >= 3 or len(set(keys)) < len(keys)*0.85:
                counts["low_diversity"] += 1
                continue
            windows = set(zip(keys, keys[1:], keys[2:]))
            if windows & seen:
                counts["shared_three_turns"] += 1
                continue
            seen.update(windows)
            counts["accepted"] += 1
            counts["turns"] += len(texts)
            counts["sessions_20plus"] += int(len(texts) >= 20)
            print(json.dumps(dict(source=source, turns=texts), ensure_ascii=False), file=out)
    return dict(counts)


def audit(root, splits):
    result = {"replies": verify_shards(root)}
    for split in splits:
        for long in (False, True):
            ctx = 8064 if long else 1920
            ds = Dialogue(root, ctx, 128, split, long)
            try:
                samples = [ds.sample(i) for i in range(256)]
                if any(len(s) != ctx+128 or not s[ctx:].strip(b"\0") for s in samples):
                    raise ValueError("Invalid sample")
                result[f"{split}_{'long' if long else 'core'}_padding_fraction"] = round(
                    sum(s[:ctx].count(1) for s in samples)/(ctx*len(samples)), 4)
            finally:
                for shard in ds.shards:
                    if shard.data is not None:
                        shard.entries.close()
                        shard.data.close()
                        shard.file.close()
    return result


def build(src, dest):
    archive = src / "personachat.tgz"
    with archive.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != ARCHIVE_SHA:
        raise ValueError("PersonaChat archive checksum mismatch")
    dest.mkdir(parents=True, exist_ok=False)
    report = {"archive_sha256": digest, "attribution": {
        "personachat": "Zhang et al. (2018), https://arxiv.org/abs/1801.07243",
        "license": "https://creativecommons.org/licenses/by/4.0/",
        "changes": "Removed persona and candidate fields, normalized punctuation, filtered and indexed turns."
    }}
    seen = set()
    paths = {}
    # Give the official validation split priority over any overlapping training record.
    with tarfile.open(archive, "r:gz") as tar:
        for original, split in (("valid", "val"), ("train", "train")):
            path = dest / f"personachat-{split}.jsonl"
            with tar.extractfile(f"personachat/{original}_both_original.txt") as lines:
                report[split] = export(sessions(lines), "personachat", path, seen)
            paths[path] = split
    root = dest / "dialogue"
    report["manifest"] = prepare(list(paths), root, input_splits=paths)
    report["audit"] = audit(root, ("train", "val"))
    calls = src / "datahive.json"
    if calls.exists():
        report["attribution"]["datahive_us"] = (
            "DataHive AI, https://huggingface.co/datasets/datahiveai/en-us-conversations-sample "
            "(transcript only, merged turns, filtered, indexed for evaluation)")
        report["datahive_sha256"] = hashlib.sha256(calls.read_bytes()).hexdigest()
        path = dest / "datahive-val.jsonl"
        report["calls"] = export(spoken(calls), "datahive_us", path, seen)
        report["calls_manifest"] = prepare([path], dest / "spoken", input_splits={path: "val"})
        report["calls_audit"] = audit(dest / "spoken", ("val",))
    report["shards_sha256"] = {str(p.relative_to(dest)): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in sorted(dest.glob("*/*")) if p.is_file()}
    (dest / "report.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=Path("data/sources"))
    parser.add_argument("--out", type=Path, default=Path("data/pilot"))
    args = parser.parse_args()
    print(json.dumps(build(args.sources, args.out), indent=2))
