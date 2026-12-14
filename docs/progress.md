# PHONON-Ω progress · 14 December 2026

**Step 7 (core pilot) and Step 6B (open 5-tier corpus) are complete. Step 8
must resolve synchrony collapse and memory-norm growth before scaling.**

## Completed work

| Stage | Verified result |
|---|---|
| 1–2 · Environment and recovery | Python 3.12, PyTorch 2.11 and CUDA 12.8 work on the RTX 2000 Ada under WSL2. All 50 tests pass (`make check`). The CPU smoke test reproduced uninterrupted training exactly after resume. |
| 3 · [Architecture audit](architecture-audit.md) | Rotary and memory calculations matched sequential references. Checkpointing preserved the tested gradients. |
| 4 · [Tiny model](experiments.md) | The model reproduced all eight synthetic training replies after reload. This established memorization only. |
| 5–5B · [GPU profiling](gpu-baseline.md) | The full model fits in 16 GiB. Smaller initial rotary output weights reduced gradient amplification. Automatic cooldowns worked under sustained load. |
| 5C · [Refinement](step5c.md) | Fixed empty training masks and padding-induced memory decay. Added gradient diagnostics, optional UTF-8 handling and early exit. Verified the eager transition from core to long training. |
| 6 · [Pilot preparation](pilot.md) | Built `data/pilot/dialogue` (PersonaChat, 6.77 MB) and held-out `data/pilot/spoken` (DataHive US, 25 calls). |
| 6B · [Open 5-tier corpus](corpus.md) | Built and verified `data/corpus/dialogue` (**66.67 MB train / 1.32 MB val**, **366,391 train / 7,378 val replies**, **89,738 train / 1,801 val `.long` entries**) across 10 open sources (`swda`, `npr`, whitelisted Reddit, `msc`, `esconv`, `empathetic_dialogues`, `samsum`, `friends`, `cornell`, `meld`). |
| 7 · [Core pilot](step7.md) | Ran 500 eager BF16 updates (`ctx=768, tgt=128, batch=16x4`, `17,825` mean B/s, `6.45` GB peak). PersonaChat val `masked_bpb` dropped `8.1418 → 4.3401` (`elbo_bpb_mc` `8.1763 → 4.3612`) and DataHive spoken val `8.0958 → 5.1305`. Raised `ThermalGuard` to `85°C / 75°C`, eliminating cooldown stalls (`0` pauses over steps 100–500 at steady `80–81°C`). **Identified collapse:** after step 320 (`grad=29,763.5`), `order` rose to `0.89–0.92`, `memory` hit `34.0`, block 0–9 gradients vanished (`1e-7..1e-5`), and decoded replies collapsed (`''` / `'t  ot  an'`). |

## Open issues

- **Synchrony collapse and clipping (blocking full training).** At default
  learning rates (`lr_muon=3e-3`, `lr_adam=6e-4`), `clip_fraction` was `1.0` on
  every update, `memory` norm exceeded `25` from step 140 onward (`34.04` at
  step 500), and `order` drifted to `0.89–0.92` (causing vanishing gradients in
  blocks 0–9 and prompt-invariant blank/unigram decoding).
- **Compilation.** Compiled backward produced non-finite gradients in both
  phases; normal training and resume remain eager BF16 on CUDA.
- **Gated high-volume spoken/podcast data.** `betterup/candor-tabular`,
  `blitt/SPoRC` and `Spoken BNC2014` still require manual access approval if
  scaling toward the full 6 GB blueprint target.

## Next milestones

1. **Step 8 (Stabilization experiment on `data/corpus/dialogue`)** — Before a
   long run, diagnose and fix the Step 7 synchrony/memory collapse on short
   500-step core runs over the richer 5-tier corpus (`data/corpus/dialogue`):
   test lower learning rates / longer warmup, `inhib_gamma` / anti-collapse
   strength (keeping `order` inside `[0.30, 0.65]`), write-gate / `W_mem` norm
   regulation, and verify coherent prompt-conditioned decoded replies before
   scaling up.
2. **Optional corpus expansion** — Request HF access for `candor` / `sporc` or
   fetch full Tier 3 ConvoKit subreddits (`CasualConversation`, `offmychest`).
3. **Full-scale training** — Launch multi-day training + `.long` phase only
   after 500–2,000 step runs maintain `order ∈ [0.30, 0.65]`, finite non-vanishing
   per-layer gradients, bounded `memory` norm, and sensible generated replies.
