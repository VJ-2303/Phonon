import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class AlignedRMSNorm(nn.RMSNorm):
    """Keep FP32 master weights and match the input dtype for fused RMSNorm."""
    def forward(self, x):
        return F.rms_norm(x, self.normalized_shape, self.weight.to(x.dtype), self.eps)


class DoubleGatedWaveFrontend(nn.Module):
    """Bias-free LFM2 Linear Input-Varying (LIV) short causal conv (O(1) state)."""
    def __init__(self, d_model: int, kernel_size: int = 4):
        super().__init__()
        self.in_proj = nn.Linear(d_model, d_model * 3, bias=False)
        self.conv = nn.Conv1d(
            d_model, d_model, kernel_size=kernel_size,
            padding=kernel_size - 1, groups=d_model, bias=False,
        )
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        T = h.size(1)
        g_in, g_out, h_tilde = self.in_proj(h).chunk(3, dim=-1)
        y = torch.sigmoid(g_in) * h_tilde
        z = self.conv(y.transpose(1, 2))[..., :T].transpose(1, 2)
        return self.out_proj(torch.sigmoid(g_out) * z)


class MorphodynamicChimeraBlock(nn.Module):
    """Fused Linux-Optimized Morphodynamic Block:
    1. LFM2 Double-Gated Wave Frontend
    2. Fused Mamba-3 Complex-Rotary MIMO (R=4) Core
    3. Fused Apical-Basal Gated Delta-Rule Fast-Weight Plasticity (FP32 state)
    4. Fused CGL + Un-0 Modular-Sparse Chimera Field (3-tap grouped Conv1d)
    5. Fused SwiGLU Channel Mixer + Sandwich RMSNorms
    """
    def __init__(self, d_model=1024, osc_dim=8, n_modules=8, d_mem=256, mimo_rank=4, chunk_size=64, amplitude=False):
        super().__init__()
        assert mimo_rank == 4
        assert d_model % osc_dim == 0 and d_model % n_modules == 0
        self.d_model = d_model
        self.amplitude = amplitude
        self.osc_dim = osc_dim
        self.n_osc = d_model // osc_dim
        self.n_modules = n_modules
        self.d_mem = d_mem
        self.chunk_size = chunk_size
        self.rank = mimo_rank
        self.width = min(64, d_model // mimo_rank)
        assert d_model % (self.width * mimo_rank) == 0 and self.width % 2 == 0

        self.norm1 = AlignedRMSNorm(d_model)
        self.norm2 = AlignedRMSNorm(d_model)
        self.norm3 = AlignedRMSNorm(d_model)
        self.norm4 = AlignedRMSNorm(d_model)

        # 1. Local wave frontend
        self.wave_front = DoubleGatedWaveFrontend(d_model, kernel_size=4)

        # 2. Fused Mamba-3 Complex-Rotary MIMO (R=4)
        self.rot_damp_proj = nn.Linear(d_model, d_model, bias=False)
        self.mimo_in = nn.Linear(d_model, d_model * mimo_rank // 2, bias=False)
        self.mimo_out = nn.Linear(d_model * mimo_rank // 2, d_model, bias=False)

        # 3. Fused CGL + Un-0 Modular-Sparse Chimera (Conv1d(k=3, groups=8) == W_prev + W_mod + W_next)
        self.mod_frust_conv = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=n_modules, bias=False)
        self.cross_down = nn.Linear(d_model, d_mem, bias=False)
        self.cross_up = nn.Linear(d_mem, d_model, bias=False)
        self.omega_raw = nn.Parameter(torch.randn(self.n_osc, osc_dim, osc_dim) * 0.20)
        self.cgl_gamma = nn.Parameter(torch.full((1, 1, self.n_osc, 1), 0.15))
        self.cgl_diff = nn.Parameter(torch.full((1, 1, d_model), 0.10))
        self.inhib_gamma = nn.Parameter(torch.tensor(0.25))
        self.step_size = nn.Parameter(torch.tensor(0.30))

        # 4. Fused Apical-Basal Fast-Weight Plasticity (FP32 persistent state)
        self.kvq_proj = nn.Linear(d_model, d_mem * 3, bias=False)
        self.mem_out = nn.Linear(d_mem, d_model, bias=False)
        self.gate_proj = nn.Linear(d_model, 2)
        nn.init.constant_(self.gate_proj.bias[0], -3.5)  # critical slow forgetting alpha ~ 0.002..0.03
        nn.init.constant_(self.gate_proj.bias[1], -1.0)


        # 5. Fused SwiGLU channel mixer
        self.w_gate_val = nn.Linear(d_model, 3 * d_model, bias=False)
        self.w_down = nn.Linear(3 * d_model // 2, d_model, bias=False)

    def complex_rotary_mimo(self, h):
        """Unit time steps, trapezoid endpoints weighted equally. Work in
        the co-rotating frame. S_t = H_t + U_t/2, U_t = B_t X_t^T.
        Chunk GEMMs avoid materializing a state matrix per position.
        """
        b, t, d = h.shape
        r, n = self.rank, self.width
        g = d // (r * n)
        rot, damp = self.rot_damp_proj(h).chunk(2, -1)
        phase = rot.float().reshape(b, t, g, r, n // 2).mean(3).cumsum(1) * 0.5
        cos, sin = phase.cos().unsqueeze(3), phase.sin().unsqueeze(3)
        log_a = -F.softplus(damp.float().reshape(b, t, g, -1).mean(-1) - 3)
        log_a = log_a.transpose(1, 2)

        def rotate(z):
            x, y = z.reshape(b, t, g, r, n // 2, 2).unbind(-1)
            return torch.stack((x * cos + y * sin, y * cos - x * sin), -1).flatten(-2).to(h.dtype)

        key, query = self.mimo_in(h).chunk(2, -1)
        key = rotate(key) * (n ** -0.5)
        query = rotate(query)
        value = h.reshape(b, t, g, r, n)
        state = h.new_zeros((b, g, n, n), dtype=torch.float32)
        outputs = []
        # Split once so backward concatenates chunks instead of expanding
        # every slice gradient back to the full sequence length.
        chunks = zip(log_a.split(self.chunk_size, 2), key.split(self.chunk_size, 1),
                     query.split(self.chunk_size, 1), value.split(self.chunk_size, 1))
        for index, (log_chunk, k, q, v) in enumerate(chunks):
            p = log_chunk.cumsum(-1)
            length = p.size(-1)
            decay = (p.unsqueeze(-1) - p.unsqueeze(-2)).tril().exp().tril()
            # Read H_t, so only half the current injection contributes.
            decay = decay - 0.5 * torch.eye(length, device=h.device)
            k, q, v = [z.transpose(1, 2).flatten(2, 3) for z in (k, q, v)]
            scores = (q @ k.mT).reshape(b, g, length, r, length, r)
            scores = (scores * decay.to(q.dtype)[:, :, :, None, :, None]).reshape(b, g, length * r, length * r)
            prev = (q @ state.to(q.dtype)).reshape(b, g, length, r, n)
            out = prev * p.exp().to(q.dtype)[..., None, None] + (scores @ v).reshape_as(prev)
            outputs.append(out.transpose(1, 2).reshape(b, length, d))
            if (index + 1) * self.chunk_size < t:
                last = p[:, :, -1:]
                weights = (last - p).exp().to(v.dtype).repeat_interleave(r, -1)
                state = last.exp().unsqueeze(-1) * state + (k.mT @ (weights.unsqueeze(-1) * v)).float()
        y = torch.cat(outputs, 1)
        return self.mimo_out(torch.cat((F.silu(y), y), -1))

    def apical_basal_memory(self, h, W_mem=None, valid=None):
        """Solve the strictly causal system of delta errors within each chunk.
        Each row of updates is eta_i times its pre-write prediction error.
        """
        b, t, _ = h.shape
        k, v, q = self.kvq_proj(h).chunk(3, -1)
        k, q = F.normalize(k, dim=-1, eps=1e-6), F.normalize(q, dim=-1, eps=1e-6)
        gates = self.gate_proj(h).float().sigmoid()
        alpha = (0.05 * gates[..., :1]).clamp_min(0.002)
        eta = 0.30 * gates[..., 1:]
        if valid is not None:
            alpha = alpha * valid
            eta = eta * valid
        if W_mem is None:
            W_mem = h.new_zeros((b, self.d_mem, self.d_mem), dtype=torch.float32)
        W_mem = W_mem.float()
        outputs = []
        chunks = (z.split(self.chunk_size, 1) for z in (k, v, q, eta, alpha))
        for kc, vc, qc, e, a in zip(*chunks):
            log_decay = torch.log1p(-a)
            p = log_decay.cumsum(1)
            before = p - log_decay
            w = W_mem.to(k.dtype)
            gram = (kc @ kc.mT).float()
            lower = (e * (before - p.mT).exp() * gram).tril(-1)
            rhs = e * (vc.float() - before.exp() * (kc @ w.mT).float())
            with torch.autocast(h.device.type, enabled=False):
                updates = torch.linalg.solve_triangular(lower, rhs, upper=False, unitriangular=True)
                last = p[:, -1:]
                W_mem = last.exp() * W_mem + ((last - p).exp() * updates).mT @ kc.float()
            scores = ((p - p.mT).exp().tril() * (qc @ kc.mT).float()).to(k.dtype)
            outputs.append(p.exp().to(k.dtype) * (qc @ w.mT) + scores @ updates.to(k.dtype))
        return self.mem_out(torch.cat(outputs, 1)), W_mem

    def chimera_step(self, x: torch.Tensor, c_field: torch.Tensor, valid=None, radius=None):
        B, T, M, N = x.shape
        xf = x.reshape(B, T, M * N)
        mod_c = self.mod_frust_conv(xf.transpose(1, 2)).transpose(1, 2)

        lap = -2.0 * xf
        lap[:, 1:] = lap[:, 1:] + xf[:, :-1]
        lap[:, :-1] = lap[:, :-1] + xf[:, 1:]

        count = valid.sum(1, keepdim=True).clamp_min(1) if valid is not None else T
        coupling = (
            mod_c
            + self.cross_up(self.cross_down(xf))
            + self.cgl_diff.to(x.dtype) * lap
            - F.softplus(self.inhib_gamma) * (xf.sum(dim=1, keepdim=True) / count)
            + c_field
        )
        y = coupling.reshape(B, T, M, N)

        omega = self.omega_raw - self.omega_raw.transpose(-1, -2)
        rot = torch.einsum("mij,btmj->btmi", omega, x)
        sq_norm = (x * x).sum(dim=-1, keepdim=True)
        cubic_sat = -F.softplus(self.cgl_gamma).to(x.dtype) * (sq_norm - 1.0) * x
        if radius is not None:
            cubic_sat = 0.
        tang = y - (y * x).sum(dim=-1, keepdim=True) * x

        dt = torch.clamp(self.step_size, 0.05, 0.65)
        x_next = F.normalize(x + dt * (rot + cubic_sat + tang), dim=-1, eps=1e-6)

        if radius is not None:
            # Exact radial solution of dr/dt = gamma*r*(1-r^2).
            decay = torch.exp(-2 * dt * F.softplus(self.cgl_gamma))
            r2 = radius.float().square()
            gain = torch.rsqrt(decay + (1 - decay) * r2)
            x_next = x_next * (radius * gain).to(x.dtype)
        if valid is not None:
            x_next = x_next.masked_fill(~valid.unsqueeze(-1), 0)
        order_r = (x_next.sum(1) / count).norm(dim=-1).mean()
        return x_next, order_r

    def forward(self, h: torch.Tensor, W_mem=None, valid=None):
        h = h + self.wave_front(self.norm1(h))
        h = h + self.complex_rotary_mimo(self.norm2(h))
        mem_bias, W_mem = self.apical_basal_memory(self.norm3(h), W_mem=W_mem, valid=valid)

        B, T, D = h.shape
        grouped = h.view(B, T, self.n_osc, self.osc_dim)
        radius = grouped.float().norm(dim=-1, keepdim=True) if self.amplitude else None
        x = F.normalize(grouped, dim=-1, eps=1e-6)
        x, order_r = self.chimera_step(x, mem_bias, valid=valid, radius=radius)
        h = x.reshape(B, T, D)

        gate, val = self.w_gate_val(self.norm4(h)).chunk(2, dim=-1)
        h = h + self.w_down(F.silu(gate) * val)
        return h, W_mem, order_r


class PHONONOmega196M(nn.Module):
    """Exact 195,861,040-parameter Linux-optimized PHONON-Omega substrate."""
    def __init__(self, d_model=1024, n_layers=12, patch_size=4, d_mem=256, chunk_size=64, amplitude=False):
        super().__init__()
        self.d_model = d_model
        self.patch_size = patch_size
        self.byte_emb = nn.Embedding(256, d_model // patch_size)
        self.patch_in = nn.Linear(d_model, d_model, bias=False)
        self.blocks = nn.ModuleList([MorphodynamicChimeraBlock(d_model=d_model, d_mem=d_mem, chunk_size=chunk_size, amplitude=amplitude) for _ in range(n_layers)])
        # The rank-four rotary residual amplifies gradients through deep stacks.
        # Scale only initial weights. Loading a checkpoint overwrites them.
        if n_layers > 2:
            with torch.no_grad():
                for block in self.blocks:
                    block.mimo_out.weight.div_(block.rank * (2 * n_layers) ** 0.5)
        self.norm_f = AlignedRMSNorm(d_model)
        self.patch_out = nn.Linear(d_model, patch_size * 256, bias=False)

        self._compiled_blocks = None

    def set_compilation(self, enabled):
        # Store callables separately to preserve module registration and keys.
        self._compiled_blocks = tuple(
            torch.compile(block, mode="max-autotune-no-cudagraphs")
            for block in self.blocks
        ) if enabled else None

    def encode_bytes(self, byte_ids: torch.Tensor) -> torch.Tensor:
        B, L = byte_ids.shape
        assert L % self.patch_size == 0 and L > 0
        T = L // self.patch_size
        b = byte_ids[:, : T * self.patch_size].reshape(B, T, self.patch_size)
        return self.patch_in(self.byte_emb(b).reshape(B, T, self.d_model))

    def forward(self, byte_ids: torch.Tensor, W_states=None, ckpt_mode: str = "half", read_bytes=None):
        h = self.encode_bytes(byte_ids)
        if torch.is_autocast_enabled(h.device.type):
            h = h.to(torch.get_autocast_dtype(h.device.type))
        # Byte 1 is reserved for complete left-padding patches in the loader.
        valid = byte_ids.view(byte_ids.size(0), -1, self.patch_size).ne(1).any(-1, keepdim=True)
        h = h.masked_fill(~valid, 0)
        new_W, order_rs = [], []
        for idx, blk in enumerate(self._compiled_blocks or self.blocks):
            w_in = None if W_states is None else W_states[idx]
            do_ckpt = self.training and (
                ckpt_mode == "full" or (ckpt_mode == "half" and idx % 2 == 1)
            )
            if do_ckpt:
                h, w_out, r = checkpoint(blk, h, w_in, valid, use_reentrant=False)
            else:
                h, w_out, r = blk(h, w_in, valid)
            new_W.append(w_out)
            order_rs.append(r)
        if read_bytes is not None:
            assert read_bytes % self.patch_size == 0
            h = h[:, -(read_bytes // self.patch_size):]
        logits = self.patch_out(self.norm_f(h)).reshape(byte_ids.size(0), -1, 256)
        return logits, new_W, torch.stack(order_rs).mean()


def training_mask(valid, noise):
    """Redirect empty draws to a uniform singleton with importance correction."""
    p = noise[:, None]
    chosen = (torch.rand_like(valid, dtype=noise.dtype) < p) & valid
    n = valid.sum(1).clamp_min(1)
    rank = (torch.rand_like(noise) * n).long() + 1
    fallback = valid & (valid.cumsum(1) == rank[:, None])
    chosen = chosen | (~chosen.any(1, keepdim=True) & fallback)
    # Singleton probability changes from p*(1-p)^(n-1) to
    # (p + (1-p)/n)*(1-p)^(n-1). Larger masks are unchanged.
    correction = torch.where(chosen.sum(1) == 1, noise / (noise + (1-noise)/n), 1.)
    return chosen, correction


def denoise(model, ctx, tgt, ckpt_mode="half", noise=None, states_in=None):
    """Return weighted loss, telemetry, masked NLL and sampled ELBO term."""
    b, length = tgt.shape
    patch = model.patch_size
    if noise is None:
        u = (torch.arange(b, device=tgt.device) + torch.rand((), device=tgt.device)) / b
        noise = 0.1 + 0.9 * u
    if model.training:
        mask, correction = training_mask(tgt.view(b, -1, patch).ne(0).any(-1), noise)
    else:
        mask = torch.rand(b, length // patch, device=tgt.device) < noise[:, None]
        correction = 1.
    mask = mask.repeat_interleave(patch, 1) & tgt.ne(0)
    seq = torch.cat((ctx, tgt.masked_fill(mask, 0)), 1)
    logits, states, order = model(seq, W_states=states_in, ckpt_mode=ckpt_mode, read_bytes=length)
    ce = F.cross_entropy(logits.transpose(1, 2), tgt, reduction="none")
    nll = (ce * mask).sum(1)
    counts = mask.sum(1)
    loss = (correction * noise.reciprocal().clamp_max(5) * nll / counts.clamp_min(1)).mean()
    with torch.no_grad():
        norm = torch.stack([w.norm(dim=(-2, -1)).mean() for w in states]).mean()
        elbo = (correction * nll / noise / tgt.ne(0).sum(1).clamp_min(1)).mean()
    return loss, order.detach(), norm, nll.detach().sum(), counts.sum(), elbo
