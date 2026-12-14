# PHONON-Ω progress · 14 December 2026

**Step 6 is complete for the pilot. Step 7 has not started.** The full
195,861,040-parameter model has completed short GPU runs on synthetic
inputs. We have verified that the real dialogue shards load correctly.
We have yet to train on them or measure how well PHONON answers unseen
questions.

## Completed work

| Stage | Verified result |
|---|---|
| 1–2 · Environment and recovery | Python 3.12, PyTorch 2.11 and CUDA 12.8 work on the RTX 2000 Ada under WSL2. All 44 tests passed. The CPU smoke test reproduced uninterrupted training exactly after resume. |
| 3 · [Architecture audit](architecture-audit.md) | Rotary and memory calculations matched sequential references. Checkpointing preserved the tested gradients. |
| 4 · [Tiny model](experiments.md) | The model reproduced all eight synthetic training replies after reload. This established memorization only. |
| 5–5B · [GPU profiling](gpu-baseline.md) | The full model fits in 16 GiB. Smaller initial rotary output weights reduced gradient amplification. Automatic cooldowns worked under sustained load. |
| 5C · [Refinement](step5c.md) | Fixed empty training masks and padding-induced memory decay. Added gradient diagnostics, optional UTF-8 handling and early exit. Verified the eager transition from core to long training. |
| 6 · [Pilot preparation](pilot.md) | Rebuilt the dataset with identical shard hashes. Verified UTF-8, reply offsets and both sampling modes. |

## Pilot data

| Local directory | Split | Conversations | Replies |
|---|---|---:|---:|
| `data/pilot/dialogue` | PersonaChat training | 8,814 | 64,819 |
| `data/pilot/dialogue` | PersonaChat validation | 994 | 7,753 |
| `data/pilot/spoken` | DataHive evaluation only | 25 | 505 |

The training split contains 6.77 MB of role-play dialogue. Only 56 training
sessions and six validation sessions reach 20 turns. The pilot cannot
support a reliable long-context evaluation. Keep the spoken calls held
out to measure how well the model transfers to a different conversation
style. Local data and run logs are excluded from version control.

## Open issues

- **Compilation and gradients.** Compiled backward produced non-finite
  gradients in both phases. Training and resume now default to eager BF16
  on CUDA. Compilation is restricted to diagnostic core profiles. The
  eager core profile reached 17,668 input bytes/s at 7.00 GB peak allocation
  with batch 8 and eight accumulation steps. Gradients still exceeded the
  clipping threshold on every measured update in the transition test.
- **Cooling.** Unrestricted stress tests reached the 82°C cutoff. The
  managed test peaked at 79°C and needed 140 seconds of cooling for 300
  active seconds. Continuous full-load operation remains unverified.
- **Memory and oscillator experiments.** Streaming training improved exact
  recall from 29/96 to 64/96 on a synthetic four-name task, but scored
  only 7/24 at 50 turns. The amplitude variant showed mixed results.
  Both remain experimental.

## Next milestones

1. **Step 7** — Run a short, monitored core-only pilot with 768 context
   bytes and 128 reply bytes. Compare held-out masked bits per byte and
   generated replies against the initial checkpoint. Record clipping,
   temperature, cooldown time and throughput.
2. **Step 6B** — Expand the authorized corpus with more varied natural
   dialogue and longer two-person sessions before scaling.
3. **Step 8** — Reassess full-scale training after reviewing pilot quality,
   gradient stability, cooling and long-context coverage.
