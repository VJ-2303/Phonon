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

The unrestricted `make bench` stops at 82°C. To separately exercise thermal
pauses for 300 active seconds, run
`python bench_silicon_gate.py --managed --seconds 300`. A managed test can
take longer and does not establish continuous-load cooling capacity.

On the RTX 2000 Ada, check throughput, peak VRAM and temperature in
`runs/profile/train.log` for both phases. Profiling skips weight saves and
excludes two warmup updates from the final throughput measurement.

| Core memory use | Arguments for 131,072 input bytes per update |
|---|---|
| Default | `--batch-size 4 --grad-accum 16` |
| Lower | `--batch-size 2 --grad-accum 32 --ckpt-mode full` |
| Higher | `--batch-size 8 --grad-accum 8` |

BF16 is the default. Optional `--enable-fp8` requires compatible torchao.
Training defaults to eager execution. Use `--workers 0` to debug data loading.

The optimizer (`HybridTurboMuonAdamW` in `phonon/optimizer.py`) uses calibrated
Muon on internal matrix weights (`lr_muon=6e-4`, `wd_muon=0.1`), routes
`patch_in`, `patch_out`, `mimo_out` and vector/scalar parameters to AdamW
(`lr_adam=6e-4`, `wd=0.01`, with `mimo_out` LR scaled by
`1 / (rank * sqrt(2 * n_layers))` when `len(blocks) > 2`), and clips Muon and
AdamW groups independently (`clip_gradients`).

```bash
python train_phonon_linux.py --data data/dialogue --hours 120 --out-dir runs/main
```

Without `--hours`, the default is 220,000 updates. At 90% of the budget,
automatic training switches to 8,192-byte windows and full activation
checkpointing. Use `--phase core` or `--phase long` to run one stage.

## Monitor, stop and resume

Follow the rotating log with `tail -F runs/main/train.log`. The current log
and two backups occupy about 24 MiB at most.

On CUDA, the trainer also polls temperature between microbatches and
validation batches, at most once every two seconds. At 85°C it drains
queued work and pauses until a reading of 75°C or lower. These pauses
are excluded from active time and throughput. Polling cannot interrupt
a kernel or compilation. If the sensor is unavailable before a pause,
the trainer warns and retains scheduled breaks. A lost reading during a
pause or a 180-second cooldown timeout aborts the run. Recover from the
last saved update. The log field `sampled_peak_c` covers guard samples
in this process only.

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

### Masking and diagnostics

During training an empty mask is redirected to one uniformly selected real
patch. For mask probability p and n non-padding patches, the probability of
each singleton changes from p(1−p)^(n−1) to (p+(1−p)/n)(1−p)^(n−1).
All singleton loss terms are multiplied by p/(p+(1−p)/n). Larger masks are
unchanged. This preserves the expected original objective. Validation uses
the original independent masks, including empty draws. Training masked BPB
reports observed bytes and is sensitive to the sampling change. Use held-out
metrics for comparisons. Earlier checkpoints remain loadable, but the new
mask sampler consumes additional randomness compared with earlier versions.

The trainer logs `layer_grad` for each block in order before global clipping
on regular logging steps. `clip_fraction` counts optimizer updates exceeding
the global threshold of 1 since the last log or process start.

For interactive decoding try `--early-exit --utf8`. Early exit stops when
the entire prefix through a terminator is locked. The UTF-8 option repairs
bytes before committing memory, replacing invalid leads with question marks
and invalid continuations with a legal byte. An invalid sequence can change
meaning or consume a terminator. Neither option is enabled by default.

### Execution modes after Step 5C

Training and resume use eager execution, including older checkpoints
whose saved eager flag was false. The old flag is retained for settings
compatibility. Compiled backward produced non-finite gradients in long
training and intermittently in core mode. Compilation is available only
for experimental CUDA core profiles with `--compile-core --profile-steps 6`
and at most 2,048 bytes. These profiles cannot save model weights.
`--profile-steps` converts auto to core, so profile long separately with
`--phase long`. See [verification results](step5c.md).
