# RTX 2000 Ada baseline

**The sustained thermal check failed.** On 2026-12-14, the 300-second
`make bench` workload stopped early at 83°C (cutoff 82°C). Keep sustained
training on hold until the thermal check passes. Short profiles below used
a separate monitor, starting at 55°C or below and stopping at 78°C or 115 s.

WSL2, RTX 2000 Ada 16 GiB, 70 W limit, PyTorch 2.11.0+cu128, CUDA 12.8.
4096-square matrix multiplies measured 39.19 BF16, 37.11 FP16 and 77.50
FP8 TFLOPS. Device copy bandwidth measured 214.4 GB/s. FP8 was tested
only for matrix multiplication.

## Eager BF16 profiles

The full 195,861,040-parameter model trained from scratch on a synthetic
fixture of 100 sessions with 48 random-word turns each. Each completed run
used six optimizer updates, excluding the first two from throughput. Input
bytes include padding. Peak allocation is PyTorch's maximum across the run.
Reserved memory is the final allocator reading. GB are decimal.

| Phase | Window bytes | Batch × accumulation | Checkpointing | Input bytes/s | Peak GB | Reserved GB | Highest sampled °C |
|---|---:|---:|---|---:|---:|---:|---:|
| Core | 2,048 | 4 × 16 | Half | 10,978 | 4.73 | 6.06 | 74 |
| Long | 8,192 | 1 × 4 | Full | 3,413 | 3.01 | 4.12 | 64 |

The first long run with accumulation 16 hit the time limit at 64°C
(peak 66°C). Reducing accumulation to four reduced bytes per optimizer
update from 131,072 to 32,768. The core run used 131,072 bytes per update.
The trainer derives long batch and accumulation from the core settings.

The final pre-clipping gradient norms were 11,380 and 42,275 respectively
with a clipping threshold of 1. Inspect layer gradients on representative
data before scaling. Mixed RMSNorm dtypes prevented fused execution.
These short runs do not measure compiled throughput, convergence or
sustained temperatures. No weights were saved.

Local artifacts under `runs/step5/` include the fixture generator,
profile wrappers, temperature CSVs, hardware log and trainer logs under
`core/`, `long/` and `long-short/`. The thermal failure was printed on
stderr and is recorded above.

## Step 5B retest

On the same RTX 2000 Ada, the driver now reported a 66.5 W limit.
The unrestricted gate failed again at 82°C. The retest measured 38.92,
38.50 and 78.11 TFLOPS respectively for BF16, FP16 and FP8, and 219.2 GB/s
copy bandwidth. No power or fan settings were changed by the benchmark.

A fixed first core microbatch with seed 42 for weights and 123 for masking
had a pre-clip norm of 76,635. Scaling the rotary residual to 0.25 and
0.10 in the forward pass reduced that to 2,563 and 157. Zeroing it gave
51. The implemented change instead scales the initial output weights,
preserving the existing forward equation. After all changes the same probe
gave 386. Scaling weights and scaling branch outputs have different weight
derivatives. The previous first-to-last block gradient norm ratio for
`mimo_in` fell from approximately 1,653 to 2.2.

The following profiles used the same synthetic shards and six-update
protocol. Each line reports the final pre-clip norm. Temperatures are
maxima from an external polling loop, sampled roughly every 0.8 s.
Throughput excludes two warmup updates and rests.

| Phase and mode | Batch × accumulation | Input bytes/s | Peak GB | Reserved GB | °C | Gradient norm |
|---|---:|---:|---:|---:|---:|---:|
| Core BF16 eager | 4 × 16 | 13,226 | 4.69 | 6.02 | 76 | 98.9 |
| Core BF16 eager | 8 × 8 | 16,480 | 7.00 | 8.18 | 76 | 113.3 |
| Core FP8 linears eager | 8 × 8 | 11,829 | 6.87 | 7.95 | 78 | 112.2 |
| Core BF16 compiled | 8 × 8 | 36,126 | 6.07 | 7.37 | 73 | 113.2 |
| Long BF16 eager | 1 × 4 | 3,259 | 3.01 | 4.11 | 66 | 453.0 |

The original final norms for core 4 × 16 and long 1 × 4 were 11,380 and
42,275. Clipping at 1 remains active. Long throughput fell about 4.5%
in this single comparison. The cold compiled first update took 525 seconds.
Inductor reported insufficient SMs for GEMM max-autotuning. The FP8 run
used an isolated torchao 0.17.0 install. The SM90a CUTLASS and MXFP8
libraries failed to load, but dynamic float8 training completed. No
compiled FP8 comparison was made.

The compiled configuration subsequently failed the [Step 5C](step5c.md)
stability check. For a diagnostic repeat only, use the following
after sourcing the environment and preparing data. Use a fresh output path.

```bash
python train_phonon_linux.py --data data/dialogue --phase core --compile-core --profile-steps 6 \
  --batch-size 8 --grad-accum 8 --out-dir runs/profile-compiled
```

Local logs, temperature traces and the isolated torchao installation live
under `runs/step5b/`. All runs started from scratch. The 196M parameter
count and checkpoint keys are unchanged.

### Managed thermal check

`python bench_silicon_gate.py --seconds 300 --managed` completed 300 active
seconds with 29 pauses totaling 139.9 seconds. Peak sampled temperature
was 79°C. About 32% of elapsed stress-test time was spent cooling. This
was a matrix multiplication workload. Do not apply that fraction to
training estimates. The same guard is active in the trainer between
microbatches, with the limitations described in [training](training.md).
The unrestricted test still fails. Verify physical cooling before
attempting continuous full-load operation.

### Longer compiled check

With the same core BF16 8 × 8 profile, `--profile-steps 24 --warmup 8`
exercised the full learning rate. The first update took 103 active seconds
with the cache populated. The final post-warmup average was 35,063 input
bytes per active second. Updates 2 through 24 took roughly 115 wall seconds
including four cooling pauses, about 26,215 input bytes/s. Peak allocation
was 6.07 GB, final reservation 7.34 GB and peak sampled temperature 78°C.
Training masked bits per byte fell from 8.079 to 4.851 and the pre-clip
gradient norm from 108.8 to 69.6. These are different synthetic minibatches.
The run checked finite gradients on every update. It cannot establish
held-out quality or long-term stability.
