"""Held-out conditional denoising, recall and latency diagnostics."""
import argparse
import math
import time
import torch

from phonon.decoding import prompt, settle_reply_wave
from phonon.runtime import amp, inference
from phonon.validation import validate


@torch.inference_mode()
def recall(model, device, turns):
    correct = 0
    for name in ("Lily", "Jack", "Noah", "Maya"):
        state = None
        for i in range(turns):
            msg = f"My cat is called {name}." if not i else f"I walked for {i} minutes today."
            row = prompt(f"{chr(2) if not i else ''}A: {msg}\nB: Okay.\n", device)
            with amp(device):
                _, state, _ = model(row, W_states=state, read_bytes=4)
        row = prompt("A: What is my cat's name?\nB: ", device)
        answer, _ = settle_reply_wave(model, row, state, temperature=0)
        print(name, repr(answer))
        correct += name.casefold() == answer.strip().casefold()
    print(f"Recall at {turns} turns {correct}/4")


def latency(model, device):
    row = prompt("A: How was your morning?\nB: ", device)
    for n in (64, 128, 256):
        def run():
            state = None
            for _ in range(math.ceil(n / 128)):
                _, state = settle_reply_wave(model, row, state, wave_bytes=min(n, 128))
        run()
        start = time.perf_counter()
        for _ in range(10):
            run()
        print(f"{n} bytes, fixed wave workload {(time.perf_counter() - start) * 100:.2f} ms")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("--data")
    p.add_argument("--device", default="cuda")
    p.add_argument("--ctx", type=int, default=1920)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--batches", type=int, default=100)
    p.add_argument("--recall", type=int)
    p.add_argument("--latency", action="store_true")
    a = p.parse_args()
    dev = torch.device(a.device)
    net = inference(a.checkpoint, dev)
    if a.data:
        print(validate(net, a.data, a.ctx, 128, a.batch, a.batches, dev))
    if a.recall:
        recall(net, dev, a.recall)
    if a.latency:
        latency(net, dev)
