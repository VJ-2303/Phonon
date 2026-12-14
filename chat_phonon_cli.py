"""Parallel patch decoding with one state commit per completed wave."""
import argparse
import torch

from phonon.decoding import prompt, settle_reply_wave
from phonon.runtime import inference


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("--device", default="cuda")
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--waves", type=int, default=4)
    p.add_argument("--temperature", type=float, default=0.85)
    a = p.parse_args()
    device = torch.device(a.device)
    model = inference(a.checkpoint, device)
    state = None
    print("PHONON • reset clears session memory • quit exits")
    while True:
        try:
            msg = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if msg.lower() == "quit":
            break
        if msg.lower() == "reset":
            state = None
            continue
        if not msg:
            continue
        row = prompt(("\x02" if state is None else "") + f"A: {msg}\nB: ", device)
        reply, state = settle_reply_wave(model, row, state, n_steps=a.steps,
                                       temperature=a.temperature, max_waves=a.waves)
        print("PHONON:", reply)


if __name__ == "__main__":
    main()
