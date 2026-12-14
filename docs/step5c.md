# Step 5C evidence

The experiments used synthetic data. No conversational corpus was downloaded
or training checkpoint overwritten. See [data](data.md) for integrity checks
and [training](training.md) for the masking correction and gradient logs.

## Oscillator experiment

The optional radius update solves the scalar saturation equation for a
fixed step while retaining the existing normalized direction update.
The tiny CPU runs below used eight prompt pairs, 500 updates and matching
random seeds with the revised mask sampling. Each cell gives exact greedy
replies out of eight and fully masked bits per byte, lower being better.

| Seed | Baseline | Amplitude |
|---|---|---|
| 42 | 6 / 0.401 | 7 / 0.180 |
| 43 | 6 / 0.222 | 7 / 0.114 |
| 44 | 7 / 0.302 | 7 / 0.430 |

All six saved models reproduced their logged replies after reload.
The effect is mixed. Keep the original architecture as the trainer default.
Repeat with `python overfit_tiny.py --steps 500 --seed 42 --out runs/base42`
and a fresh output directory with `--amplitude`.

## Streaming memory

Run `python memory_experiment.py --seed 42 --out runs/memory42` with
seeds 42, 43 and 44 in separate directories. Both tiny models see the
same four names, distractors and masked queries over 600 updates.
The window model receives concatenated turns. The streaming model receives
only the current query and the differentiable memory from earlier calls.
No memory crosses independent examples. Training uses 2–5 turns. Evaluation
uses the streaming path in both arms, different walk durations, and a held-out
mapping from the initial name to the corrected name. The correction occurs
halfway through. Only the four names in training are tested. This is a
controlled retrieval task, not a general chat evaluation.

| Turns before query | Window | Stream | Window corrected | Stream corrected |
|---|---:|---:|---:|---:|
| 5 | 5/12 | 11/12 | 3/12 | 12/12 |
| 10 | 4/12 | 8/12 | 3/12 | 12/12 |
| 20 | 4/12 | 6/12 | 4/12 | 8/12 |
| 50 | 3/12 | 3/12 | 3/12 | 4/12 |

All six checkpoint reloads matched the recorded answers. Streaming scored
64/96 against 29/96, with limited evidence of retention by turn 50.
The experimental training path remains separate from the main trainer.
The recall CLI now scores exact case-insensitive answers instead of accepting
a name anywhere in a response. Scores from previous CLI versions differ.

## Generation

On the original tiny checkpoint, eight training prompts decoded exactly
with both greedy modes. Median CPU time per reply across five timed batches
after one warmup was 25.1 ms with defaults and 5.3 ms with `--early-exit`
and `--utf8`. Short familiar replies favor early exit. GPU decoding speed is
unverified. A 500-case randomized test checked strict UTF-8 decoding plus
boundary tests for invalid and split sequences.

## GPU block comparison

On the RTX 2000 Ada, splitting tensors once before each loop reduced copy
calls in one eager BF16 block from 577 to 505 for core (batch 8) and
2,041 to 1,753 for long (batch 1). Median forward and backward time across
eight interleaved pairs changed from 62.0 to 61.5 ms and 208.0 to 194.4 ms
respectively. The tested CUDA outputs and parameter gradients matched
exactly. On CPU, outputs matched exactly and maximum absolute parameter
gradient difference was 3.73e-9 over five lengths and two checkpoint modes.

The seed-42 repeat at 1,500 updates produced all eight exact replies and
135/135 correct target bytes for both variants. Fully masked bits per byte
were 0.000219 for baseline and 0.000375 for amplitude. The older Step 4
result used a different mask sampler.

### Padding estimate

The first 1,024 deterministic samples per phase from the synthetic fixture
contained 7.55% core and 13.05% long context padding. Removing only leading
256-byte chunks shared by an entire batch would have saved 0% of core
context at batch 8 and 12.21% of long context at batch 1. Variable sizes
may trigger additional compilation. Keep fixed windows until representative
dialogue is available. No savings on real data were measured.

## Full model profiles

NVIDIA RTX 2000 Ada, 16 GiB, 66.5 W reported limit, WSL2, PyTorch
2.11.0+cu128. Same synthetic fixture as [Step 5B](gpu-baseline.md).
Throughput is active input bytes per second excluding two warmup updates
and thermal rests. Memory is peak allocated decimal GB. Temperatures
come from a separate polling loop. Logs live under `runs/step5c/`.

| Phase | Updates | Batch × accumulation | Bytes/s | Peak GB | Peak °C |
|---|---:|---:|---:|---:|---:|
| Core eager | 6 | 8 × 8 | 17,668 | 7.00 | 70 |
| Core compiled | 6 | 8 × 8 | 35,598 | 6.06 | 73 |
| Core compiled after dispatch change | 11 | 8 × 8 | 35,967 | 6.06 | 78 |
| Long eager | 6 | 1 × 4 | 3,428 | 3.01 | 68 |
| Long default after dispatch change | 6 | 1 × 4 | 3,427 | 3.01 | 60 |

The compiled long profile failed after the first logged update. Its
initial gradient norm was 863.8 against 278.4 eager. The first update
took 1,186 active seconds including compilation. A later non-finite
gradient correctly aborted training before an invalid optimizer update.
The root cause inside the compiled path is unresolved. The trainer now
uses eager blocks and optimizer for long mode and windows above 2,048
bytes. The default long retry exactly reproduced the explicit eager
final loss, gradient norm and per-layer gradients.

Clipping remained active on every logged update interval. Both the
masking code and chunk layout changed since Step 5B. Core compilation
remains faster than eager execution, with no clear improvement over the
previous compiled baseline. Retain monitoring and the original thermal
limits. These profiles do not establish multi-day stability.

### Final execution policy

A subsequent automatic-phase experiment failed in compiled core mode
before the switch to long mode. The prior successful core profiles are
performance observations only. The underlying compiler or numerical issue
has not been isolated. All normal training and resumes now use eager
execution. The compiled path is confined to explicit core profiling with
no checkpoint writes. The non-finite guard remains active.

The no-save automatic transition harness used 11 updates on the 196M
model, with ten core updates at batch 8 × 8 and one long update at
batch 1 × 16. The eager retry completed at 11,636 input bytes/s averaged
over updates 3–11, with 7.00 GB peak allocation, 77°C peak sampled
temperature and a finite final gradient norm of 146.5 before clipping.
The harness restored auto mode after parsing profile settings because
the CLI otherwise forces core mode.
