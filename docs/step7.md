# Step 7 core pilot

A monitored 500-update eager BF16 run on `data/pilot/dialogue` with the full
195,861,040-parameter model (`--phase core --ctx-bytes 768 --tgt-bytes 128
--batch-size 16 --grad-accum 4 --warmup 50 --ckpt-mode half`) on NVIDIA RTX
2000 Ada (16 GiB, 66.50 W board limit, PyTorch 2.11.0+cu128, WSL2).

## Baseline vs. Step 500 evaluation

Evaluated on 2,048 PersonaChat validation samples (`data/pilot/dialogue`,
`--ctx 768 --batch 16 --batches 128`) and 512 DataHive spoken samples
(`data/pilot/spoken`, `--ctx 768 --batch 16 --batches 32`), plus synthetic
recall and decoding latency.

| Metric | Step 0 (`init_step0.pt`) | Step 500 (`phonon_final.pt`) |
|---|---:|---:|
| Dialogue val `masked_bpb` | 8.1418 | 4.3401 |
| Dialogue val `elbo_bpb_mc` | 8.1763 | 4.3612 |
| Spoken val `masked_bpb` | 8.0958 | 5.1305 |
| Spoken val `elbo_bpb_mc` | 8.7289 | 5.7123 |
| Recall (10 turns / 20 turns) | 0/4 / 0/4 | 0/4 / 0/4 |
| Latency (64 / 128 / 256 B) | 373.0 / 584.4 / 1198.8 ms | 330.8 / 350.7 / 674.1 ms |

## Training dynamics and collapse diagnosis

| Step | `lr_scale` | Train `masked_bpb` | Val `masked_bpb` | `order` | `memory` | Pre-clip `grad` |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.001 | 8.148 | — | 0.1743 | 12.25 | 113.8 |
| 100 | 1.000 | 4.393 | 4.4707 | 0.5841 | 21.60 | 72.2 |
| 200 | 1.000 | 4.498 | 4.4563 | 0.6416 | 33.64 | 46.7 |
| 300 | 1.000 | 4.880 | 4.8185 | 0.6763 | 34.00 | 523.8 |
| 320 | 1.000 | 4.661 | — | 0.6871 | 35.15 | 29,763.5 |
| 400 | 1.000 | 4.434 | 4.4067 | 0.8242 | 28.72 | 3.57 |
| 500 | 0.050 | 4.333 | 4.3443 | 0.8857 | 34.04 | 2.90 |

Although validation BPB fell by 3.80 bits/byte on PersonaChat and 2.97
bits/byte zero-shot on DataHive spoken calls, **free generation collapsed**:

- Across all four diagnostic prompts (`"Hi, how are you doing today?"`,
  `"What do you like to do on weekends?"`, `"I just adopted a small dog
  yesterday."`, `"Do you like cooking or ordering takeout?"`), greedy decoding
  produced `''` and `temperature=0.85` produced `'t  ot  an'` identically.
- At inference on step 500, `order` reached `0.9122–0.9201` (global Kuramoto
  synchronization collapse above the `[0.30, 0.65]` chimera basin), `memory`
  norm grew to `34.04` (triggering the `w > 25` warning from step 140 onward),
  and pre-clip `layer_grad` vanished to `1e-7..1e-5` in blocks 0–9 after the
  step 320 early-layer spike (`grad = 29,763.5`), leaving only unigram/padding
  statistics (`pos0_top5_bytes = [32, 105, 101, 111, 97]`).
- `clip_fraction` remained `1.0` on all 27 logged intervals.

## Throughput, memory and thermal behavior

- **Throughput and VRAM:** `18,363` bytes/s in the 6-step `16x4` profile
  (vs. `14,016` bytes/s at `8x8`), and `17,825` mean input bytes/s across
  steps 20–500 (`18,062–18,373` bytes/s uninterrupted). Peak VRAM was
  `6.45 GB` allocated / `7.77 GB` reserved. Total active training time was
  `1,605.3 s` (`0.4459` hours).
- **Thermal guard update:** Under the original `78°C / 65°C` guard (steps
  1–127), the fan was already at 100% and 66.2–66.5 W pushed the GPU back to
  78°C every ~20–25 s, causing **18 pauses totaling 119.0 s** (`5–10 s` each).
  Raising `ThermalGuard` defaults in `phonon/run_safety.py` to **`85°C` pause
  / `75°C` resume** and resuming from step 100 (matching step 120 metrics
  bit-for-bit on CUDA) produced **0 thermal pauses** over steps 100–500;
  temperature equilibrated at **80–81°C** (max sampled **82°C**). The
  30-active-minute scheduled rest was not reached in this 26.8-active-minute
  pilot.

Local outputs live under `runs/step7/`.
