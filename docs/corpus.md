# Multi-tier corpus preparation (Step 6B)

`build_corpus.py` constructs a 5-tier clean English two-party dialogue corpus in
`data/corpus/dialogue` from open sources downloaded to `data/sources/extra/`,
keeping `data/pilot/spoken` (DataHive US) seeded in the 3-turn overlap filter so
held-out spoken evaluation remains isolated.

## Sources and quality filters

| Tier | Sources | Accepted sessions | Train bytes | Train replies | Train `.long` |
|---:|---|---:|---:|---:|---:|
| 1 | Switchboard (`swda`) | 2,018 | 6,755,861 | 51,732 | 26,676 |
| 2 | NPR 2P Interviews (`npr`) | 2,928 | 12,474,490 | 27,112 | 0 |
| 3 | ConvoKit Reddit small (`askmen`, `askwomen`, `relationships`) | 206 | 212,336 | 541 | 0 |
| 4 | `msc`, `esconv`, `empathetic_dialogues`, `samsum` | 37,676 | 36,479,056 | 204,855 | 63,062 |
| 5 | `friends`, `cornell`, `meld` | 26,958 | 10,750,050 | 82,151 | 0 |
| **Total** | **10 sources across all 5 tiers** | **69,786** | **66,671,793** | **366,391** | **89,738** |

Validation split (`--val-fraction 0.02` deterministic hash split) adds
`1,315,062` bytes, `7,378` replies and `1,801` `.long` entries (`val-1` 557,
`val-4` 1,244), verified with `python3 verify_dialogue.py data/corpus/dialogue`.
Padding fractions across 256 samples (`1,920` core / `8,064` long) dropped to
`0.4094` / `0.7204` (train) and `0.3544` / `0.7056` (val).

Key source-specific cleaning rules in `build_corpus.py`:

- **Switchboard (`swda`):** Merges consecutive same-speaker turns before
  resolving `[ reparandum + repair ]` brackets, stripping `{F|D|C|E|A}`,
  `<<...>>`, `<...>`, `/`, `-/` and `(( ))`, dropping punctuation-only lines,
  and splitting `>76`-turn calls into `<=76`-turn A-aligned chunks (`>=20` turns)
  so `prepare_dialogue.py`'s 80-turn cap retains `.long` telephone history.
  Long spoken sessions (>16 turns) enforce sentence-level uniqueness on
  `>=3`-word turns and `>=50%` unique turns overall so natural backchannels
  (`"uh huh"`, `"yeah"`) are kept while repetitive bot loops are rejected.
- **NPR 2P (`npr`):** Excludes `"news"` programs, internal NPR reporter
  briefings, `<6`-turn snippets, HTML tags, NPR copyright trailers, and
  news/politics/law/finance/science/tech topics; retains strictly 2-speaker
  cultural/human-interest interviews.
- **Tier 3 Reddit:** Extracts disjoint strictly alternating 2-author chains
  (`>=4` turns, max 1,000 chars/turn) from the whitelisted subreddits in
  `reddit-corpus-small.corpus.zip`, stripping quotes, markdown and bot accounts.
- **Tier 4:** Reads `msc_v0.1.tar.gz` longest-session-first (`session_5` down
  to `session_2`) ignoring persona headers and deduplicating overlapping
  prefixes; splits `empatheticdialogues` CSV lines directly to avoid quote
  swallowing; drops `samsum` sessions containing `<file_*>` media placeholders.
- **Tier 5:** Strictly 2-speaker scenes from `friends`, `movie_corpus` (sorted
  chronologically by utterance ID) and `meld` (3-turn deduplicated against
  `friends`).

## Still gated for larger Tier 1–3 scale

- `betterup/candor-tabular` (~11 GB, Tier 1) and `blitt/SPoRC` (Tier 2) require
  manual Hugging Face access requests / terms acceptance.
- `Spoken BNC2014` requires Lancaster/CASS academic EULA registration.
- Full Tier 3 ConvoKit archives (`CasualConversation` 735 MB, `offmychest`
  620 MB, `AskMen` 1.39 GB, `AskWomen` 1.32 GB) can be probed or fetched with
  `python3 build_corpus.py --probe-subreddits` / `--fetch-subreddits`
  (`--fetch` downloads the core tier archives into `data/sources/extra/`).
