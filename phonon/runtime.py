"""Shared precision and checkpoint conventions."""
import torch

from phonon.model import PHONONOmega196M


def amp(device):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def inference(path, device):
    ckpt = load(path)
    model = PHONONOmega196M(**ckpt["config"])
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


def transfer(model, path):
    state = load(path)["model"]
    names = ("rot_damp_proj", "mimo_", "mod_frust_conv", "cross_", "omega_raw",
             "cgl_", "inhib_gamma", "step_size")
    selected = {k:v for k, v in state.items() if k.startswith("blocks.") and k.split(".")[2].startswith(names)}
    if not selected or model.load_state_dict(selected, strict=False).unexpected_keys:
        raise ValueError("Incompatible NCA weights")
