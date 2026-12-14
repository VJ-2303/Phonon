"""Tiny CPU comparison of window and streaming training on synthetic recall."""
import argparse
import json
import random
from pathlib import Path

import torch

from phonon.config import CONFIGS
from phonon.decoding import prompt, settle_reply_wave
from phonon.model import PHONONOmega196M, denoise
from phonon.optimizer import HybridTurboMuonAdamW

NAMES = ("Lily", "Jack", "Noah", "Maya")
QUERY = "A: What is my cat's name?\nB: "


def batch(lines):
    return torch.cat([prompt(line, "cpu") for line in lines])


def conversation(turns, correction, offset, shift=1):
    yield batch([f"\x02A: My cat is called {name}.\nB: Okay.\n" for name in NAMES])
    for i in range(1, turns):
        if correction and i == turns // 2:
            yield batch([f"A: Correction, my cat is {name}.\nB: Okay.\n"
                         for name in NAMES[shift:] + NAMES[:shift]])
        else:
            yield batch([f"A: I walked for {offset+i} minutes.\nB: Okay.\n"] * len(NAMES))


def carry(model, rows):
    states = None
    for row in rows:
        _, states, _ = model(row, W_states=states, ckpt_mode="none", read_bytes=4)
    return states


def train(streaming, seed, steps):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = PHONONOmega196M(**CONFIGS["tiny"])
    opt = HybridTurboMuonAdamW(model)
    query = batch([QUERY] * len(NAMES))
    target = torch.tensor([list(name.encode() + b"\n") for name in NAMES])
    for step in range(steps):
        opt.zero_grad()
        correction = step % 3 == 2
        shift = rng.choice((1, 2))
        rows = list(conversation(rng.randint(2, 5), correction, rng.randrange(10, 80), shift))
        states = carry(model, rows) if streaming else None
        ctx = query if streaming else torch.cat(rows + [query], 1)
        answer = target.roll(-shift, 0) if correction else target
        loss = denoise(model, ctx, torch.nn.functional.pad(answer, (0, 3)),
                       "none", states_in=states)[0]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    return model.eval()


@torch.inference_mode()
def evaluate(model):
    query = prompt(QUERY, "cpu")
    result = {}
    for turns in (5, 10, 20, 50):
        for correction in (False, True):
            states = carry(model, conversation(turns, correction, 100, 3))
            answers = [settle_reply_wave(model, query, [w[i:i+1] for w in states],
                                         wave_bytes=8, temperature=0)[0] for i in range(len(NAMES))]
            expected = NAMES[3:] + NAMES[:3] if correction else NAMES
            result[f"{turns}-{'corrected' if correction else 'ordinary'}"] = dict(
                exact=sum(a == b for a, b in zip(answers, expected)), answers=answers)
    result["reset"] = settle_reply_wave(model, query, None, wave_bytes=8, temperature=0)[0]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=600)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    for mode in ("window", "stream"):
        net = train(mode == "stream", args.seed, args.steps)
        metrics = evaluate(net)
        torch.save(dict(config=CONFIGS["tiny"], model=net.state_dict()), args.out / (mode + ".pt"))
        (args.out / (mode + ".json")).write_text(json.dumps(metrics, indent=2))
        print(mode, {k: v["exact"] for k, v in metrics.items() if k != "reset"}, flush=True)
