# Model choices

The [blueprint](../phonon_omega_master_blueprint.md) contains historical
examples. The current rotary core uses rank four, unit steps, equal trapezoid
weights and grouped phases. The delta rule uses triangular solves for earlier
writes within a chunk. Only fast-weight matrices persist across chat calls.

## Optional warm start

The neural cellular automata experiment transfers oscillator, coupling and
MIMO weights. Compare it with a scratch run after six dialogue hours each.

```bash
python generate_nca.py --out data/nca
python train_phonon_linux.py --phase nca --data data/nca --hours 3 --out-dir runs/nca
python train_phonon_linux.py --data data/dialogue --hours 117 --pause-hours 6 \
  --nca-init runs/nca/phonon_final.pt --out-dir runs/warm
python train_phonon_linux.py --data data/dialogue --hours 117 --pause-hours 6 --out-dir runs/scratch
python compare_warmstart.py --data data/dialogue --warm runs/warm/latest.pt --scratch runs/scratch/latest.pt
```

Resume the selected checkpoint with `python train_phonon_linux.py --resume PATH`.
The control run adds six GPU-hours.

## Tiny memorization baseline

With the project environment active, run `python overfit_tiny.py` from the
project root. Use `--out runs/tiny-repeat` for a fresh run. The script trains
on all eight synthetic question and answer pairs in each CPU update with
seed 42, random patch masking, 50 warmup updates and a 128-byte reply window.
It constructs examples directly in memory and uses the project's loss,
optimizer, learning rate schedule and decoder. It saves metrics and final
inference weights. The optimizer uses only AdamW at this size.

| Update | Fully masked bits per byte | Correct bytes of 135 | Exact greedy replies of 8 |
|---:|---:|---:|---:|
| 0 | 8.234 | 0 | 0 |
| 250 | 0.512 | 127 | 5 |
| 500 | 0.083 | 133 | 7 |
| 750 | 0.228 | 128 | 7 |
| 1000 | 0.265 | 132 | 7 |
| 1250 | 0.000049 | 135 | 8 |
| 1500 | 0.00000029 | 135 | 8 |

Byte accuracy includes the session terminator and excludes padding. Exact
replies use iterative decoding with an empty memory for each prompt.
After reloading the final weights, the chat CLI reproduced all eight answers
both with resets and in one session in dataset order. Try it with
`python chat_phonon_cli.py runs/tiny-overfit/phonon_final.pt --device cpu --temperature 0`
and enter `Where is the key?`. All prompts were seen during training.
This measures memorization only. No answer depends on earlier turns.
See [Step 5C](step5c.md) for the subsequent controlled experiments.
