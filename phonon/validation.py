"""Held-out denoising metrics shared by training and evaluation."""
import math

import torch

from phonon.data import Dialogue, loader
from phonon.model import denoise
from phonon.runtime import amp


@torch.no_grad()
def validate(model, data, ctx, target, batch, batches, device, long=False, cancelled=None):
    ds = Dialogue(data, ctx, target, "val", long, seed=997)
    stream = loader(ds, batch, 0, batches, 0, device.type == "cuda")
    training = model.training
    model.eval()
    sums = torch.zeros(4, device=device)
    # One uniform draw in each stratum of (0,1]. No training weight cap.
    with torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else []):
        torch.random.default_generator.manual_seed(919)
        if device.type == "cuda":
            torch.cuda.manual_seed(919)
        for i, row in enumerate(stream):
            if cancelled and cancelled():
                model.train(training)
                return None
            row = row.to(device, dtype=torch.long, non_blocking=True)
            noise = (torch.arange(batch, device=device) + i * batch + 1 - torch.rand(batch, device=device)) / (batch * batches)
            with amp(device):
                _, _, _, nll, count, term = denoise(model, row[:, :ctx], row[:, ctx:], noise=noise)
            sums += torch.stack((nll, count, term, noise.new_tensor(1.)))
    model.train(training)
    nll, count, term, n = sums.tolist()
    return {"masked_bpb": nll / max(count, 1) / math.log(2),
            "elbo_bpb_mc": term / n / math.log(2)}
