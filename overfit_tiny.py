"""Controlled memorization experiment on eight synthetic, independent turns."""
import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from phonon.config import CONFIGS
from phonon.decoding import prompt, settle_reply_wave
from phonon.model import PHONONOmega196M, denoise
from phonon.optimizer import HybridTurboMuonAdamW
from train_phonon_linux import wsd

PAIRS = [
    ("Where is the key?", "Under the blue cup."),
    ("Where is the map?", "Inside my red bag."),
    ("When is the train?", "At six tonight."),
    ("When is the bus?", "At noon tomorrow."),
    ("Who made the cake?", "Mira baked it."),
    ("Who made the soup?", "Leo cooked it."),
    ("What did you buy?", "A green scarf."),
    ("What did you lose?", "My silver watch."),
]
WAVE = 128


@torch.no_grad()
def measure(model, prompts, ctx, tgt):
    model.eval()
    logits = model(torch.cat((ctx, torch.zeros_like(tgt)), 1), read_bytes=WAVE)[0]
    nll = F.cross_entropy(logits.transpose(1, 2), tgt, ignore_index=0)
    correct = (logits.argmax(-1) == tgt) & tgt.ne(0)
    replies = [settle_reply_wave(model, p, None, temperature=0, wave_bytes=WAVE)[0]
               for p in prompts]
    model.train()
    return dict(full_mask_bpb=nll.item() / math.log(2), correct_bytes=correct.sum().item(),
                total_bytes=tgt.ne(0).sum().item(), replies=replies,
                exact=sum(r == a for r, (_, a) in zip(replies, PAIRS)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/tiny-overfit"))
    parser.add_argument("--amplitude", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=1500)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    config = dict(CONFIGS["tiny"], amplitude=args.amplitude)
    model = PHONONOmega196M(**config)
    opt = HybridTurboMuonAdamW(model)
    prompts = [prompt(f"\x02A: {q}\nB: ", "cpu") for q, _ in PAIRS]
    width = max(p.size(1) for p in prompts)
    ctx = torch.cat([F.pad(p, (width - p.size(1), 0), value=1) for p in prompts])
    tgt = torch.tensor([list((a.encode() + b"\x03").ljust(WAVE, b"\0")) for _, a in PAIRS])
    steps = args.steps
    with (args.out / "metrics.jsonl").open("w") as log:
        for step in range(steps + 1):
            if step % 250 == 0 or step == steps:
                result = dict(step=step, **measure(model, prompts, ctx, tgt))
                print(json.dumps(result), file=log, flush=True)
                print(result, flush=True)
            if step == steps:
                break
            opt.zero_grad()
            opt.set_lr_scale(wsd(step, step / steps, 50))
            loss = denoise(model, ctx, tgt, "none")[0]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
    torch.save(dict(model=model.state_dict(), config=config), args.out / "phonon_final.pt")


if __name__ == "__main__":
    main()
