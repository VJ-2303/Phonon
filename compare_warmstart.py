"""Evaluate two six-hour checkpoints against the same validation samples."""
import argparse
import torch
from phonon.runtime import inference
from phonon.validation import validate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--scratch", required=True)
    p.add_argument("--warm", required=True)
    p.add_argument("--batches", type=int, default=128)
    args = p.parse_args()
    device = torch.device("cuda")

    def score(path):
        model = inference(path, device)
        results = validate(model, args.data, 1920, 128, 8, args.batches, device)
        print(path, results)
        return results["elbo_bpb_mc"]

    scratch, warm = score(args.scratch), score(args.warm)
    print("Resume", args.warm if warm < scratch else args.scratch)


if __name__ == "__main__":
    main()
