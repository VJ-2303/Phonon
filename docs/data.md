# Dialogue data

See the [verified pilot and provenance](pilot.md) for the prepared local datasets.

Supply authorized two-party English dialogue as UTF-8 JSONL, one session per
line. Use alternating strings or speaker/text objects. Consecutive turns from
the same speaker merge.

```jsonl
{"source":"candor","turns":["How was the walk?","We got caught in the rain.","Did you make it home?","Yeah, just a little wet."]}
{"source":"sporc","category":"comedy","speakers_recomputed":true,"unique_speaker_count":2,"turns":[{"speaker":"Kim","text":"Did you find the keys?"},{"speaker":"Lee","text":"They were in my coat."},{"speaker":"Kim","text":"That old green one?"},{"speaker":"Lee","text":"Yeah, remember that thing?"}]}
```

| Tier | Source identifiers | Target probability |
|---|---|---|
| 1 | candor, bnc2014, seamless, swda, sbcsae, datahive_us | 25% |
| 2 | sporc, npr | 38% |
| 3 | casualconversation, askmen, askwomen, relationships, offmychest | 20% |
| 4 | empathetic_dialogues, samsum, personachat, msc, esconv, dailytalk | 7% |
| 5 | open_subtitles, cornell, meld, friends | 10% |

Seamless requires `"subset":"Naturalistic"`. Both podcast sources require a
category. SPoRC also requires the speaker fields above. OpenSubtitles needs
`"contemporary":true` and genre comedy or drama. Set `"bot":true` to exclude a
record. Unknown sources are rejected. Filtering uses heuristics. Audit the
cleaned data for topic, provenance and near duplicates before scaling.

```bash
python prepare_dialogue.py exports/*.jsonl --out data/dialogue --val-fraction 0.02
cat data/dialogue/manifest.json
```

For existing prefiltered A/B shards from a single source, use
`python prepare_dialogue.py old.bin --binary-source candor --out data/imported`.
Use JSONL for sources requiring additional metadata. Binary input must start
with byte 2, end each session with byte 3 and alternate A/B lines.

Use a fresh output directory. The builder deduplicates sessions and splits by
hash. Missing tiers are reweighted. Tier 5 requires all tiers. For automatic
training, check the manifest for tier 1 or 4 replies at turns 20–50 in both
training and validation.

## Shard layout

Keep each `.bin` with its `.idx` and any `.long` index. Each index entry stores
session start, reply start and reply end as three little-endian uint64 byte
offsets. Sessions use byte 2 to start, newlines between turns and byte 3 to
end. The loader reserves byte 1 for whole left-padding patches and byte 0
for masked bytes and target padding.

### Session integrity

Use a single turn format throughout each session. For labelled turns the
builder accepts nonempty string or integer speaker IDs, merges consecutive
turns and rejects more than two distinct speakers. If supplied,
`unique_speaker_count` must be 2. For plain strings the builder assumes
alternation. It cannot detect unlabelled speaker changes.

Within one build the first session wins when case-folded word sequences
match turn by turn, ignoring punctuation. This heuristic can merge meaningful
punctuation changes and misses paraphrases. The retained session's original
bytes still determine the split. The reader checks sampled reply offsets
against the session marker, B prefix and terminator. These spot checks do
not validate every byte in the corpus.

After preparation run `python verify_dialogue.py data/dialogue`. This optional
CPU scan reconstructs expected reply and long indexes from every session,
checks UTF-8, roles, delimiters and offsets, and prints the number of replies
per shard. It cannot detect content changes that preserve the format and
offsets. Keep the original exports for provenance checks.
