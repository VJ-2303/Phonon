#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python - "$work" <<'PY'
import json,sys
from pathlib import Path
root = Path(sys.argv[1])
with (root/"sample.jsonl").open("w") as f:
    for i in range(100):
        turns = [f"How did day {i} go?", "I had a nice walk.", "Was it sunny out?", "Yeah it was lovely."]*6
        print(json.dumps(dict(source="candor",turns=turns)),file=f)
PY
python prepare_dialogue.py "$work/sample.jsonl" --out "$work/data" --val-fraction 0.2
opts=(--data "$work/data" --size tiny --device cpu --workers 0
      --batch-size 2 --grad-accum 1 --ctx-bytes 64 --tgt-bytes 16 --long-bytes 128
      --total-steps 11 --warmup 1 --log-every 1 --eval-every 5 --eval-batches 2)
python train_phonon_linux.py "${opts[@]}" --out-dir "$work/control"
python train_phonon_linux.py "${opts[@]}" --out-dir "$work/run" --pause-step 4
python train_phonon_linux.py --resume "$work/run/latest.pt"
python - "$work" <<'PYTHON'
import sys
from pathlib import Path
import torch
from phonon.runtime import load
root = Path(sys.argv[1])
control, resumed = [load(root / d / "latest.pt") for d in ("control", "run")]
for key in ("model", "optimizer", "rng", "step", "samples"):
    torch.testing.assert_close(control[key], resumed[key], rtol=0, atol=0)
assert "Resumed" in (root / "run/train.log").read_text()
print("Resumed state matches uninterrupted CPU training")
PYTHON
python evaluate.py "$work/run/phonon_final.pt" --device cpu --data "$work/data" --ctx 64 --batches 2
printf 'Hello\nreset\nquit\n' | python chat_phonon_cli.py "$work/run/phonon_final.pt" --device cpu --waves 1
