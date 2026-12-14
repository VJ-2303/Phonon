"""Build a clean multi-tier human dialogue corpus from downloaded sources."""
import argparse
import csv
import hashlib
import html
import json
import re
import tarfile
import time
import urllib.parse
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

from build_pilot import ARTIFACT, CONTACT, audit
from prepare_dialogue import clean, prepare

DIRECT_URLS = {
    "swda_convokit.zip": "http://zissou.infosci.cornell.edu/convokit/datasets/switchboard-corpus/switchboard-corpus.zip",
    "npr_2p.zip": "http://zissou.infosci.cornell.edu/convokit/datasets/npr-2p-corpus/npr-2p-corpus.zip",
    "esconv.json": "https://raw.githubusercontent.com/thu-coai/Emotional-Support-Conversation/main/ESConv.json",
    "empatheticdialogues.tar.gz": "https://dl.fbaipublicfiles.com/parlai/empatheticdialogues/empatheticdialogues.tar.gz",
    "msc_v0.1.tar.gz": "https://dl.fbaipublicfiles.com/parlai/msc/msc_v0.1.tar.gz",
    "samsum_train.csv": "https://huggingface.co/datasets/knkarthick/samsum/resolve/main/train.csv",
    "samsum_val.csv": "https://huggingface.co/datasets/knkarthick/samsum/resolve/main/validation.csv",
    "samsum_test.csv": "https://huggingface.co/datasets/knkarthick/samsum/resolve/main/test.csv",
    "friends.zip": "http://zissou.infosci.cornell.edu/convokit/datasets/friends-corpus/friends-corpus.zip",
    "movie_corpus.zip": "http://zissou.infosci.cornell.edu/convokit/datasets/movie-corpus/movie-corpus.zip",
    "meld_train.csv": "https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD/train_sent_emo.csv",
    "meld_dev.csv": "https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD/dev_sent_emo.csv",
    "meld_test.csv": "https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD/test_sent_emo.csv",
    "reddit_small.corpus.zip": "https://zissou.infosci.cornell.edu/convokit/datasets/subreddit-corpus/reddit-corpus-small.corpus.zip",
}

SUBREDDIT_BASE = "https://zissou.infosci.cornell.edu/convokit/datasets/subreddit-corpus/corpus-zipped/"
TARGET_SUBREDDITS = [
    "CasualConversation",
    "AskMen",
    "AskWomen",
    "relationships",
    "offmychest",
]

HARD_NEWS = re.compile(
    r"\b(?:politic|trump|biden|obama|clinton|bush|sanders|warren|congress|senate|senator|"
    r"representative|governor|mayor|president|white house|election|campaign|vote|voter|ballot|"
    r"impeach|ukraine|russia|china|iran|iraq|syria|israel|gaza|palestin|afghanistan|korea|"
    r"tariff|econom|wall street|stock|market|fed\b|inflation|recession|budget|tax|supreme court|"
    r"lawsuit|indict|prosecut|trial|verdict|judge|justice|police|shooting|gun|murder|crime|"
    r"prison|border|migrant|immigra|military|pentagon|nato|missile|drone|terror|isis|cia|fbi|"
    r"covid|pandemic|vaccine|climate|emission|oil|pipeline|tech|silicon valley|apple|google|"
    r"facebook|amazon|cyber|hack|artificial intelligence|nasa|space|planet|mars|physics|biology|"
    r"quantum|genome|epstein|weinstein|scandal|protest|riot|hurricane|wildfire|earthquake|"
    r"extinct|species|rape|assault|minister)\b",
    re.I,
)
NPR_REPORTER = re.compile(
    r"\bNPR(?:'s| )|\bcorrespondent\b|\bWhite House\b|\bCapitol Hill\b|\bjoins us now\b",
    re.I,
)
NPR_SIGN_OFF = re.compile(
    r"(?:Copyright ©.*|Transcript provided by NPR.*|This text may not be in its final form.*)$",
    re.I,
)
STAGE_DIR = re.compile(r"\([^()]{1,140}\)|\[[^\[\]]{1,140}\]")
BOT_AUTHOR = re.compile(r"^(?:automoderator|\[deleted\]|\[removed\])$|bot$", re.I)


def clean_swda(text: str) -> str:
    """Strip Switchboard disfluency, repair, and non-verbal markup."""
    text = re.sub(r"<<[^>]*>>|<[^>]*>", " ", text)
    text = re.sub(r"\{[A-Za-z]+\s*", "", text).replace("}", "")
    text = text.replace("((", "").replace("))", "")
    for _ in range(6):
        updated = re.sub(r"\[\s*[^\[\]]*?\+\s*([^\[\]]*?)\]", r"\1", text)
        if updated == text:
            break
        text = updated
    text = re.sub(r"[\[\]+]", " ", text)
    text = re.sub(r"-/", "", text)
    text = re.sub(r"/{1,2}", " ", text)
    text = re.sub(r"(?:^|\s)--(?:\s|$)", " ", text)
    text = re.sub(r"[*#^]", "", text)
    text = re.sub(r"\b[A-Za-z]+-(?=[,.?!\s]|$)", "", text)
    text = re.sub(r"\s+([,.?!:;])", r"\1", text)
    text = re.sub(r"([,.?!:;]){2,}", r"\1", text)
    cleaned = " ".join(text.split()).strip(" ,")
    cleaned = re.sub(r"^[.,;:!?\s]+", "", cleaned)
    return cleaned if re.search(r"[A-Za-z0-9]", cleaned) else ""


def merge_turns(pairs):
    """Merge consecutive utterances by the same speaker."""
    merged = []
    for speaker, text in pairs:
        text = " ".join(text.split())
        if not text:
            continue
        if merged and merged[-1]["speaker"] == speaker:
            merged[-1]["text"] += " " + text
        else:
            merged.append({"speaker": speaker, "text": text})
    return merged


def chunk_turns(turns, max_turns=60, limit=76):
    """Split oversized sessions on A-turn boundaries so <=80 turn limit keeps long history."""
    if len(turns) <= limit:
        return [turns]
    chunks = []
    pos = 0
    while pos < len(turns):
        remaining = len(turns) - pos
        if remaining <= limit:
            chunks.append(turns[pos:])
            break
        step = max_turns if remaining - max_turns >= 20 else (remaining // 2) & ~1
        step = max(20, min(step, limit))
        chunks.append(turns[pos:pos + step])
        pos += step
    return chunks


def convokit_utterances(zip_path: Path, prefix: str = ""):
    """Stream ConvoKit utterances.jsonl grouped by conversation_id."""
    convs = {}
    with zipfile.ZipFile(zip_path) as zf:
        target = next(
            n for n in zf.namelist()
            if n.endswith("utterances.jsonl") and not n.startswith("__MACOSX")
            and (not prefix or n.startswith(prefix))
        )
        with zf.open(target) as stream:
            for line in stream:
                u = json.loads(line)
                convs.setdefault(u["conversation_id"], []).append(u)
    return convs


def iter_swda(src: Path):
    path = src / "swda_convokit.zip"
    if not path.exists():
        return
    for utts in convokit_utterances(path).values():
        merged = merge_turns((str(u["speaker"]), u["text"]) for u in utts)
        cleaned = merge_turns((t["speaker"], clean_swda(t["text"])) for t in merged)
        for chunk in chunk_turns(cleaned):
            yield {"source": "swda", "turns": chunk}


def iter_npr(src: Path):
    path = src / "npr_2p.zip"
    if not path.exists():
        return
    with zipfile.ZipFile(path) as zf:
        with zf.open("conversations.json") as f:
            convs = json.load(f)
    for cid, utts in convokit_utterances(path).items():
        meta = convs.get(cid, {}).get("meta", {})
        prog = meta.get("program", "")
        title = html.unescape(re.sub(r"<[^>]+>", " ", meta.get("title", "")))
        if "news" in prog.lower() or HARD_NEWS.search(title):
            continue
        ordered = sorted(utts, key=lambda u: u.get("meta", {}).get("order", 0))
        pairs = []
        for u in ordered:
            txt = html.unescape(re.sub(r"<[^>]+>", " ", u["text"]))
            txt = NPR_SIGN_OFF.sub("", txt).strip()
            if txt:
                pairs.append((str(u["speaker"]), txt))
        merged = merge_turns(pairs)
        if len(merged) < 6 or len({t["speaker"] for t in merged}) != 2:
            continue
        opening = " ".join(t["text"] for t in merged[:2])[:800]
        if NPR_REPORTER.search(opening) or HARD_NEWS.search(opening):
            continue
        for chunk in chunk_turns(merged):
            yield {"source": "npr", "category": "interview", "turns": chunk}


def clean_reddit_text(text: str) -> str:
    text = html.unescape(text)
    lines = [
        line for line in text.splitlines()
        if not line.lstrip().startswith((">", "|"))
    ]
    joined = " ".join(lines)
    joined = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", joined)
    joined = re.sub(r"[*_~`]+", "", joined)
    return " ".join(joined.split())


def extract_reddit_chains(utts):
    """Extract disjoint strictly-alternating two-author chains of length >= 4."""
    children = {}
    for u in utts:
        parent = u.get("reply-to") if "reply-to" in u else u.get("reply_to")
        children.setdefault(parent, []).append(u)
    used = set()
    for root in utts:
        uid = root["id"]
        if uid in used:
            continue
        a = str(root.get("speaker") or root.get("user") or "")
        if not a or BOT_AUTHOR.search(a):
            continue
        kids = [c for c in children.get(uid, []) if c["id"] not in used]
        if not kids:
            continue
        b = str(kids[0].get("speaker") or kids[0].get("user") or "")
        if not b or b == a or BOT_AUTHOR.search(b):
            continue
        chain = [root]
        cur = kids[0]
        expected = b
        while cur and cur["id"] not in used:
            sp = str(cur.get("speaker") or cur.get("user") or "")
            if sp != expected:
                break
            chain.append(cur)
            next_expected = a if expected == b else b
            nxt = [
                c for c in children.get(cur["id"], [])
                if c["id"] not in used
                and str(c.get("speaker") or c.get("user") or "") == next_expected
            ]
            if not nxt:
                break
            cur = nxt[0]
            expected = next_expected
        if len(chain) < 4:
            continue
        turns = []
        ok = True
        for u in chain:
            txt = clean_reddit_text(u.get("text", ""))
            if not txt or len(txt) > 1000 or txt.lower() in ("[deleted]", "[removed]"):
                ok = False
                break
            turns.append({"speaker": str(u.get("speaker") or u.get("user")), "text": txt})
        if ok:
            used.update(u["id"] for u in chain)
            yield turns[:80]


def iter_reddit(src: Path):
    mapping = {
        "casualconversation": "reddit_casualconversation.corpus.zip",
        "askmen": "reddit_askmen.corpus.zip",
        "askwomen": "reddit_askwomen.corpus.zip",
        "relationships": "reddit_relationships.corpus.zip",
        "offmychest": "reddit_offmychest.corpus.zip",
    }
    allowed = set(mapping)
    small = src / "reddit_small.corpus.zip"
    if small.exists():
        convs = {}
        with zipfile.ZipFile(small) as zf:
            target = next(
                n for n in zf.namelist()
                if n.endswith(("utterances.jsonl", "utterances.json")) and not n.startswith("__MACOSX")
            )
            with zf.open(target) as stream:
                rows = json.load(stream) if target.endswith(".json") else (json.loads(line) for line in stream)
                for u in rows:
                    sub = str(u.get("meta", {}).get("subreddit", "")).lower()
                    if sub in allowed:
                        cid = u.get("conversation_id") or u.get("root")
                        convs.setdefault((sub, cid), []).append(u)
        for (sub, _), utts in convs.items():
            for turns in extract_reddit_chains(utts):
                yield {"source": sub, "turns": turns}
    for source, fname in mapping.items():
        path = src / fname
        if not path.exists():
            continue
        for utts in convokit_utterances(path).values():
            for turns in extract_reddit_chains(utts):
                yield {"source": source, "turns": turns}


def iter_msc(src: Path):
    path = src / "msc_v0.1.tar.gz"
    if not path.exists():
        return
    with tarfile.open(path, "r:gz") as tf:
        for s in (5, 4, 3, 2):
            for split in ("valid", "test", "train"):
                name = f"msc/msc_dialogue/session_{s}/{split}.txt"
                try:
                    member = tf.getmember(name)
                except KeyError:
                    continue
                with tf.extractfile(member) as f:
                    for line in f:
                        row = json.loads(line)
                        pairs = []
                        for pd in row.get("previous_dialogs", []):
                            for idx, d in enumerate(pd.get("dialog", [])):
                                pairs.append((idx % 2, d.get("text", "")))
                        for idx, d in enumerate(row.get("dialog", [])):
                            did = d.get("id")
                            sp = 0 if did == "Speaker 1" else (1 if did == "Speaker 2" else idx % 2)
                            pairs.append((sp, d.get("text", "")))
                        merged = merge_turns(pairs)
                        for chunk in chunk_turns(merged):
                            yield {"source": "msc", "turns": chunk}


def iter_esconv(src: Path):
    path = src / "esconv.json"
    if not path.exists():
        return
    for row in json.loads(path.read_text(encoding="utf8")):
        merged = merge_turns((d["speaker"], d["content"]) for d in row["dialog"])
        for chunk in chunk_turns(merged):
            yield {"source": "esconv", "turns": chunk}


def iter_empathetic(src: Path):
    path = src / "empatheticdialogues.tar.gz"
    if not path.exists():
        return
    with tarfile.open(path, "r:gz") as tf:
        for split in ("valid", "test", "train"):
            raw = tf.extractfile(f"empatheticdialogues/{split}.csv").read().decode("utf8")
            convs = {}
            for line in raw.splitlines()[1:]:
                parts = line.split(",", 7)
                if len(parts) != 8:
                    continue
                cid, uidx, _, _, sp, utt, _, _ = parts
                convs.setdefault(cid, []).append((int(uidx), sp, utt.replace("_comma_", ",")))
            for items in convs.values():
                items.sort(key=lambda x: x[0])
                merged = merge_turns((sp, utt) for _, sp, utt in items)
                yield {"source": "empathetic_dialogues", "turns": merged}


def iter_samsum(src: Path):
    for fname in ("samsum_val.csv", "samsum_test.csv", "samsum_train.csv"):
        path = src / fname
        if not path.exists():
            continue
        with path.open(encoding="utf8") as f:
            for row in csv.DictReader(f):
                dlg = row["dialogue"]
                if re.search(r"<[^>\n]{1,30}>", dlg):
                    continue
                pairs = []
                ok = True
                for line in dlg.splitlines():
                    if not line.strip():
                        continue
                    if ":" not in line:
                        ok = False
                        break
                    sp, txt = line.split(":", 1)
                    sp = sp.strip()
                    if not sp or len(sp) > 30:
                        ok = False
                        break
                    pairs.append((sp, txt))
                if not ok:
                    continue
                merged = merge_turns(pairs)
                if len({t["speaker"] for t in merged}) == 2:
                    yield {"source": "samsum", "turns": merged}


def iter_friends(src: Path):
    path = src / "friends.zip"
    if not path.exists():
        return
    for utts in convokit_utterances(path).values():
        pairs = []
        for u in utts:
            if u["speaker"] == "TRANSCRIPT_NOTE":
                continue
            txt = STAGE_DIR.sub(" ", u["text"])
            if "(" in txt or "[" in txt:
                continue
            pairs.append((str(u["speaker"]), txt))
        merged = merge_turns(pairs)
        if len({t["speaker"] for t in merged}) == 2:
            yield {"source": "friends", "turns": merged}


def iter_cornell(src: Path):
    path = src / "movie_corpus.zip"
    if not path.exists():
        return
    for utts in convokit_utterances(path).values():
        ordered = sorted(utts, key=lambda u: int(u["id"][1:]))
        merged = merge_turns((str(u["speaker"]), u["text"]) for u in ordered)
        if len({t["speaker"] for t in merged}) == 2:
            yield {"source": "cornell", "turns": merged}


def iter_meld(src: Path):
    for fname in ("meld_dev.csv", "meld_test.csv", "meld_train.csv"):
        path = src / fname
        if not path.exists():
            continue
        convs = {}
        with path.open(encoding="utf8") as f:
            for row in csv.DictReader(f):
                convs.setdefault(row["Dialogue_ID"], []).append(
                    (int(row["Utterance_ID"]), row["Speaker"], row["Utterance"])
                )
        for items in convs.values():
            items.sort(key=lambda x: x[0])
            merged = merge_turns((sp, utt) for _, sp, utt in items)
            if len({t["speaker"] for t in merged}) == 2:
                yield {"source": "meld", "turns": merged}


def export_records(records, path: Path, seen: set):
    """Apply strict quality filters and 3-turn overlap deduplication."""
    counts = Counter()
    with path.open("x", encoding="utf8") as out:
        for rec in records:
            counts["sessions"] += 1
            result = clean(rec)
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
            substantive = [k for k in keys if len(k.split()) >= 3]
            min_unique = 0.85 if len(keys) <= 16 else 0.50
            if (not all(keys)
                    or (substantive and max(Counter(substantive).values()) >= 3)
                    or len(set(keys)) < len(keys) * min_unique):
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
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return dict(counts)


def seed_spoken_holdout(seen: set, spoken_jsonl: Path):
    """Ensure no 3-turn overlap with held-out DataHive spoken evaluation."""
    if not spoken_jsonl.exists():
        return 0
    added = 0
    for line in spoken_jsonl.read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        keys = [" ".join(re.findall(r"\w+", (t["text"] if isinstance(t, dict) else t).casefold())) for t in row["turns"]]
        seen.update(zip(keys, keys[1:], keys[2:]))
        added += 1
    return added


def build(src: Path, dest: Path, val_fraction=0.02, spoken_jsonl=Path("data/pilot/datahive-val.jsonl")):
    dest.mkdir(parents=True, exist_ok=False)
    seen = set()
    report = {
        "holdout_seeded": seed_spoken_holdout(seen, spoken_jsonl),
        "sources": {},
    }
    tier_builders = [
        (1, "tier1_swda", lambda: iter_swda(src)),
        (2, "tier2_npr", lambda: iter_npr(src)),
        (3, "tier3_reddit", lambda: iter_reddit(src)),
        (4, "tier4_msc", lambda: iter_msc(src)),
        (4, "tier4_esconv", lambda: iter_esconv(src)),
        (4, "tier4_empathetic", lambda: iter_empathetic(src)),
        (4, "tier4_samsum", lambda: iter_samsum(src)),
    ]
    tier5_builders = [
        (5, "tier5_friends", lambda: iter_friends(src)),
        (5, "tier5_cornell", lambda: iter_cornell(src)),
        (5, "tier5_meld", lambda: iter_meld(src)),
    ]

    jsonl_paths = []
    tiers_present = set()
    for tier, name, fn in tier_builders:
        p = dest / f"{name}.jsonl"
        stats = export_records(fn(), p, seen)
        if stats.get("accepted", 0) > 0:
            report["sources"][name] = stats
            jsonl_paths.append(p)
            tiers_present.add(tier)
        else:
            p.unlink(missing_ok=True)

    if {1, 2, 3, 4} <= tiers_present:
        for _, name, fn in tier5_builders:
            p = dest / f"{name}.jsonl"
            stats = export_records(fn(), p, seen)
            if stats.get("accepted", 0) > 0:
                report["sources"][name] = stats
                jsonl_paths.append(p)
                tiers_present.add(5)
            else:
                p.unlink(missing_ok=True)
    else:
        report["tier5_skipped"] = "Requires Tiers 1-4 all populated to keep 10% sampling cap"

    dialogue_dir = dest / "dialogue"
    report["tiers_present"] = sorted(tiers_present)
    report["manifest"] = prepare(jsonl_paths, dialogue_dir, val_fraction=val_fraction)
    report["audit"] = audit(dialogue_dir, ("train", "val"))
    report["shards_sha256"] = {
        str(p.relative_to(dest)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(dialogue_dir.iterdir()) if p.is_file()
    }
    (dest / "report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    return report


def _fetch_text(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="replace")


def _head_size(url):
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        cl = r.headers.get("Content-Length")
        return int(cl) if cl and cl.isdigit() else None


def find_subreddit_urls(targets=TARGET_SUBREDDITS):
    """Return {subreddit: (url, byte_size)} for open Tier 3 ConvoKit archives."""
    page = _fetch_text(SUBREDDIT_BASE, timeout=45)
    folders = [l for l in re.findall(r'href="([^"]+/)"', page) if "~-~" in l]
    found = {}
    for target in targets:
        t_cf = target.casefold()
        for folder in folders:
            raw = urllib.parse.unquote(folder.rstrip("/"))
            lo, hi = raw.split("~-~", 1)
            if lo.casefold() <= t_cf <= hi.casefold():
                sub_html = _fetch_text(SUBREDDIT_BASE + folder, timeout=30)
                for link in re.findall(r'href="([^"]+\.corpus\.zip)"', sub_html):
                    stem = urllib.parse.unquote(link).removesuffix(".corpus.zip")
                    if stem.casefold() == t_cf:
                        url = SUBREDDIT_BASE + folder + link
                        found[target] = (url, _head_size(url))
                        break
            if target in found:
                break
    return found


def download_file(url, dest: Path, max_mb=None):
    """Download one archive into dest atomically, skipping non-empty existing files."""
    if dest.exists() and dest.stat().st_size > 0:
        print(f"SKIP existing {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)", flush=True)
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, 4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                cl = r.headers.get("Content-Length")
                if max_mb and cl and cl.isdigit() and int(cl) > max_mb * 1e6:
                    print(f"SKIP {dest.name}: {int(cl) / 1e6:.1f} MB > limit {max_mb} MB", flush=True)
                    return False
                with tmp.open("wb") as f:
                    total = 0
                    while chunk := r.read(1024 * 1024):
                        f.write(chunk)
                        total += len(chunk)
            tmp.replace(dest)
            print(f"OK   {dest.name} ({total / 1e6:.2f} MB)", flush=True)
            return True
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            print(f"RETRY {attempt}/3 {dest.name}: {exc}", flush=True)
            time.sleep(2)
    return False


def fetch_sources(sources: Path, fetch_core=False, names=(), probe_subreddits=False, download_subreddits=False, max_sub_mb=600.0):
    """Download open archives or probe optional Tier 3 ConvoKit subreddit sizes."""
    sources.mkdir(parents=True, exist_ok=True)
    selected = list(DIRECT_URLS) if fetch_core else list(names)
    for name in selected:
        if name not in DIRECT_URLS:
            raise ValueError(f"unknown source archive {name!r}; expected one of {sorted(DIRECT_URLS)}")
        download_file(DIRECT_URLS[name], sources / name)
    if probe_subreddits or download_subreddits:
        subs = find_subreddit_urls()
        for name in TARGET_SUBREDDITS:
            info = subs.get(name)
            if not info:
                print(f"SUB  {name}: NOT FOUND", flush=True)
                continue
            url, size = info
            mb = f"{size / 1e6:.2f} MB" if size else "unknown"
            print(f"SUB  {name:20s} | {mb:12s} | {url}", flush=True)
            if download_subreddits:
                download_file(url, sources / f"reddit_{name.lower()}.corpus.zip", max_mb=max_sub_mb)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", type=Path, default=Path("data/sources/extra"))
    p.add_argument("--out", type=Path, default=Path("data/corpus"))
    p.add_argument("--val-fraction", type=float, default=0.02)
    p.add_argument("--fetch", action="store_true", help="Download all core tier archives into --sources")
    p.add_argument("--fetch-names", nargs="*", default=[], help="Download specific archives from DIRECT_URLS")
    p.add_argument("--probe-subreddits", action="store_true", help="Print sizes of optional Tier 3 subreddit archives")
    p.add_argument("--fetch-subreddits", action="store_true", help="Download optional Tier 3 subreddit archives up to --max-sub-mb")
    p.add_argument("--max-sub-mb", type=float, default=600.0)
    p.add_argument("--skip-build", action="store_true", help="Fetch or probe sources without rebuilding shards")
    a = p.parse_args()
    if a.fetch or a.fetch_names or a.probe_subreddits or a.fetch_subreddits:
        fetch_sources(a.sources, a.fetch, a.fetch_names, a.probe_subreddits, a.fetch_subreddits, a.max_sub_mb)
    if not a.skip_build:
        print(json.dumps(build(a.sources, a.out, a.val_fraction), indent=2))
