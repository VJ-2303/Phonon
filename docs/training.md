# Linux training and recovery

## Profile and train

After [setup](../README.md#setup) and [data preparation](data.md), allow at
least 5 GiB for run outputs plus space for data and compiler caches.

```bash
source env_setup_linux.sh
make bench
make profile DATA=data/dialogue
python train_phonon_linux.py --data data/dialogue --phase long --profile-steps 6 --out-dir runs/profile
```

On the RTX 2000 Ada, check throughput, peak VRAM and temperature in
`runs/profile/train.log` for both phases. Profiling skips weight saves and
excludes two warmup updates from the final throughput measurement.

| Core memory use | Arguments for 131,072 input bytes per update |
|---|---|
| Default | `--batch-size 4 --grad-accum 16` |
| Lower | `--batch-size 2 --grad-accum 32 --ckpt-mode full` |
| Higher | `--batch-size 8 --grad-accum 8` |

BF16 is the default. Optional `--enable-fp8` requires compatible torchao.
Use `--eager` to disable compilation or `--workers 0` to debug data loading.

```bash
python train_phonon_linux.py --data data/dialogue --hours 120 --out-dir runs/main
```

Without `--hours`, the default is 220,000 updates. At 90% of the budget,
automatic training switches to 8,192-byte windows and full activation
checkpointing. Use `--phase core` or `--phase long` to run one stage.

## Monitor, stop and resume

Follow the rotating log with `tail -F runs/main/train.log`. The current log
and two backups occupy about 24 MiB at most.

Every **30 active minutes**, the trainer finishes the update, saves and
rests for **60 seconds**. Breaks and downtime are excluded from the budget.
A 120-hour run takes roughly 122 hours plus setup and finalization.
Resuming a pre-break checkpoint repeats the rest.

Press **Ctrl+C** and wait for save confirmation. SIGTERM and SIGHUP also
request a graceful stop. For a planned pause, use `--pause-step N` or
`--pause-hours H`. A hard stop loses progress since the last save.

```bash
python train_phonon_linux.py --resume runs/main/latest.pt
```

Resume restores model, optimizer, sampler position, random generators,
settings and timers. Keep the original shards and working directory.
For a fresh optimizer, use `--init FILE` with a new output directory.

## Storage

| File | Estimated size |
|---|---:|
| `latest.pt` and `previous.pt` | 1.2 GiB each |
| `phonon_final.pt` for inference | 0.73 GiB |
| Temporary file during a save | 1.2 GiB |

The trainer saves after the first update, every 2,000 updates or 30 active
minutes, before validation and breaks, on graceful stop and at completion.
Adjust periodic saves with `--save-every` and `--save-minutes`.

Resume checks archive integrity and tries `previous.pt` if `latest.pt` is
missing or corrupt. Use `--keep-checkpoints 1` to remove the fallback after
the next save. The free-space reserve defaults to 1 GiB. Use a local Linux
filesystem with hard links, atomic rename, fsync and flock.

## Evaluate and chat

```bash
python evaluate.py runs/main/phonon_final.pt --data data/dialogue --recall 50 --latency
python chat_phonon_cli.py runs/main/phonon_final.pt
```

Evaluation reports masked bits per byte and an estimated conditional ELBO.
Compare runs using the same validation split and settings. In chat, type
`reset` to clear session memory or `quit` to exit.
