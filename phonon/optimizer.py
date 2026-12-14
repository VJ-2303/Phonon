from collections import defaultdict
import torch


@torch.no_grad()
def turbo_newton_schulz4(G: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """4-step AOL-preconditioned Newton-Schulz (Turbo-Muon, Boissin & Massena 2025).
    Accepts batched 3D tensors (N_layers, m, n) to saturate all 22 AD107 SMs."""
    coeffs = (
        (4.0848, -6.8946, 2.9270),
        (3.9505, -6.3029, 2.6377),
        (3.7418, -5.5913, 2.3037),
        (2.8769, -3.1427, 1.2046),
    )
    X = G.bfloat16()
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.mT

    # Step 1 fused with AOL row-rescaling preconditioning
    A = X @ X.mT
    row_scale = torch.rsqrt(A.abs().sum(dim=-1, keepdim=True) + eps)
    X = X * row_scale
    A = row_scale * A * row_scale.mT
    a, b, c = coeffs[0]
    B = b * A + c * (A @ A)
    X = a * X + B @ X

    for a, b, c in coeffs[1:]:
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X

    if transposed:
        X = X.mT
    return X.to(G.dtype)


class HybridTurboMuonAdamW:
    """Groups identical-shape 2D mixing matrices across layers for batched 4-step
    Turbo-Muon spectral descent, paired with single-kernel CUDA AdamW(fused=True)."""
    def __init__(self, model, lr_muon=3e-3, lr_adam=6e-4, wd=0.01, compile_step=False):
        self.set_compilation(compile_step)
        self.shape_buckets = defaultdict(list)
        adam_params = []
        exclude = ("byte_emb", "rot_damp", "gate_proj", "omega", "cgl_", "inhib_", "step_size", "norm")
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim == 2 and not any(k in name for k in exclude) and min(p.shape) >= 128:
                self.shape_buckets[tuple(p.shape)].append(p)
            else:
                adam_params.append(p)

        self.muon_bufs = {
            shape: torch.zeros((len(ps), *shape), device=ps[0].device, dtype=torch.bfloat16)
            for shape, ps in self.shape_buckets.items()
        }
        self.base_lr_muon = lr_muon
        self.base_lr_adam = lr_adam
        self.lr_scale = 1.0
        self.wd = wd
        self.beta = 0.95
        self.adam = torch.optim.AdamW(
            adam_params, lr=lr_adam, betas=(0.9, 0.95), weight_decay=wd, fused=adam_params[0].is_cuda
        )

    def set_compilation(self, enabled):
        self.transform = torch.compile(turbo_newton_schulz4) if enabled else turbo_newton_schulz4

    def set_lr_scale(self, scale: float):
        self.lr_scale = scale
        for pg in self.adam.param_groups:
            pg["lr"] = self.base_lr_adam * scale

    @torch.no_grad()
    def step(self):
        lr_m = self.base_lr_muon * self.lr_scale
        for shape, ps in self.shape_buckets.items():
            grads = torch.stack([p.grad for p in ps]).bfloat16()
            buf = self.muon_bufs[shape]
            buf.mul_(self.beta).add_(grads, alpha=1.0 - self.beta)
            orth = self.transform(buf)
            rms_scale = 0.2 * (max(shape) ** 0.5)
            torch._foreach_mul_(ps, 1.0 - lr_m * self.wd)
            torch._foreach_add_(ps, orth.float().unbind(), alpha=-lr_m * rms_scale)
        self.adam.step()

    def state_dict(self):
        return {"adam": self.adam.state_dict(), "momentum": self.muon_bufs}

    def load_state_dict(self, state):
        self.adam.load_state_dict(state["adam"])
        for shape, buf in self.muon_bufs.items():
            buf.copy_(state["momentum"][shape])

    def zero_grad(self):
        for ps in self.shape_buckets.values():
            for p in ps:
                p.grad = None
        self.adam.zero_grad(set_to_none=True)


def maybe_enable_fp8_linear(model: torch.nn.Module):
    """Gate-triggered torchao dynamic FP8 for heavy 2D mixing linears on sm_89."""
    from torchao.float8 import convert_to_float8_training
    skip = ("byte_emb", "patch_in", "patch_out", "rot_damp_proj", "gate_proj")
    convert_to_float8_training(
        model,
        module_filter_fn=lambda mod, fqn: isinstance(mod, torch.nn.Linear)
        and not any(s in fqn for s in skip)
        and min(mod.weight.shape) >= 256,
    )
    return model


@torch.no_grad()
def layer_gradient_norms(model):
    """FP32 L2 norms before global clipping, collected only at log intervals."""
    return torch.stack([
        torch.linalg.vector_norm(torch.stack([
            torch.linalg.vector_norm(p.grad) for p in block.parameters() if p.grad is not None
        ])) for block in model.blocks
    ])
