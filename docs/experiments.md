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
