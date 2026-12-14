# Step 6 dialogue pilot

Use `data/pilot/dialogue` for a short core experiment. Keep
`data/pilot/spoken` for independent evaluation only. The pilot is a
small subset of the blueprint's proposed corpus. Do not treat the
result as a five-tier mixture or as sufficient for a 120-hour run.

## Attribution and changes

- [PersonaChat](https://arxiv.org/abs/1801.07243), Saizheng Zhang,
  Emily Dinan, Jack Urbanek, Arthur Szlam, Douwe Kiela and Jason Weston
  (2018). [ParlAI license](https://github.com/facebookresearch/ParlAI/blob/main/parlai/tasks/personachat/LICENSE_DOCUMENTATION)
  and [archive checksum](https://github.com/facebookresearch/ParlAI/blob/main/parlai/tasks/personachat/build.py).
  Only paired utterances from the original training and validation files
  were used. Biographies, candidate answers, revised copies and test data
  were excluded. Spacing before punctuation was normalized.
- [DataHive AI US conversation sample](https://huggingface.co/datasets/datahiveai/en-us-conversations-sample).
  The dataset server returned 36 English calls. Only the transcript and
  speaker channels were used for export. Speaker metadata and audio links
  were excluded from the prepared files. Consecutive turns were merged.
  The provider's sample is used solely as an external evaluation set.
- Both sources list [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  Retain source attribution and change notices. All outputs are local.
  The raw DataHive response can contain temporary media links and should
  remain private.

## Recreate

From the project root, use fresh paths for a new download. The DataHive
fetch is optional. Its live response can change including signed URLs.
The report records SHA-256 values for inputs and prepared shards.

```bash
mkdir -p data/sources
curl -fL -C - -o data/sources/personachat.tgz https://dl.fbaipublicfiles.com/parlai/personachat/personachat.tgz
curl -fL -o data/sources/datahive.json 'https://datasets-server.huggingface.co/rows?dataset=datahiveai%2Fen-us-conversations-sample&config=default&split=train&offset=0&length=36'
python3 build_pilot.py --out data/pilot
python3 verify_dialogue.py data/pilot/dialogue
python3 verify_dialogue.py data/pilot/spoken
```

The importer verifies PersonaChat against the ParlAI checksum, applies
the standard filters, excludes contact-like text and obvious artifacts,
and removes low-diversity sessions. It drops later sessions sharing a
normalized three-turn sequence, giving validation priority. This heuristic
can reject ordinary exchanges and miss paraphrases. Automated filters
cannot guarantee privacy or quality. PersonaChat is role-play with
lowercase text, repeated introductions and limited topic diversity.
No speech transcripts enter training. The original test split is untouched.

| Split | Sessions | Turns | Reply index entries | Long entries | Bytes |
|---|---:|---:|---:|---:|---:|
| PersonaChat train | 8,814 | 129,638 | 64,819 | 168 | 6,772,301 |
| PersonaChat validation | 994 | 15,506 | 7,753 | 11 | 825,841 |
| Spoken evaluation | 25 | 1,020 | 505 | 243 | 136,479 |

Only 56 training sessions and six validation sessions reach 20 turns.
The long indexes are structurally valid but too sparse to support a
credible long-context experiment. Use `--phase core --ctx-bytes 768
--tgt-bytes 128` for the pilot. In 4,096 samples at seed 42, 768 context
bytes included the session start in 92.9% of cases and averaged 49.9%
padding. The default 1,920 context bytes averaged 79.5% padding.
Acquire more varied authorized two-person conversation before scaling.
