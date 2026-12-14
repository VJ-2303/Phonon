"""Optional synthetic warm-start data. Generate quantized random neural CA."""
import argparse
import gzip
import json
from pathlib import Path
import torch
from phonon.data import ENTRY


@torch.inference_mode()
def generate(root, device, budget, seed):
    root.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    written = attempted = 0
    with (root / "train-1.bin").open("wb") as out, (root / "train-1.idx").open("wb") as idx:
        while written < budget:
            # Periodic 32x32 grid. Each channel sees a shared learned-style
            # random local rule followed by a nonlinear residual update.
            rule = torch.nn.Conv2d(4, 4, 3, padding=1, padding_mode="circular", bias=False).to(device)
            x = torch.randn(32, 4, 32, 32, device=device)
            frames = []
            for i in range(16):
                x = (x + rule(x)).tanh()
                if i >= 8:
                    frames.append(((x[:, 0] + 1) * 126 + 1).to(torch.uint8))
            for sample in torch.stack(frames, 1).cpu().flatten(1).tolist():
                data = bytes(sample)
                attempted += 1
                if len(gzip.compress(data, compresslevel=1)) <= len(data) * 0.5:
                    if attempted > 4096 and written == 0:
                        raise RuntimeError("No rollouts passed the entropy filter")
                    continue
                out.write(data)
                idx.write(ENTRY.pack(written, written + 1920, written + len(data)))
                written += len(data)
                if written >= budget:
                    break
    (root / "manifest.json").write_text(json.dumps(dict(nca_bytes=written, attempted=attempted, seed=seed)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--bytes", type=int, default=160_000_000)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    generate(a.out, a.device, a.bytes, a.seed)
