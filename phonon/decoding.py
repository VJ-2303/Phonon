"""Parallel patch decoding with one state commit per completed wave."""
import math
import torch

from phonon.runtime import amp


def prompt(text, device):
    raw = text.encode()
    return torch.tensor([list(raw.rjust((len(raw) + 3) // 4 * 4, b" "))], dtype=torch.long, device=device)


@torch.inference_mode()
def settle_reply_wave(model, prompt_bytes, W_states, wave_bytes=128, n_steps=10,
                      temperature=0.85, max_waves=1):
    device = prompt_bytes.device
    patch = model.patch_size
    if wave_bytes % patch or min(n_steps, wave_bytes, max_waves) < 1:
        raise ValueError("Invalid wave geometry")
    size = wave_bytes // patch
    answer = bytearray()
    with amp(device):
        for _ in range(max_waves):
            canvas = prompt_bytes.new_zeros((1, size, patch))
            locked = torch.zeros((1, size), device=device, dtype=torch.bool)
            previous = 0
            for s in range(1, n_steps + 1):
                total = math.ceil(size * math.sin(math.pi * 0.5 * s / n_steps))
                if total == previous:
                    continue
                seq = torch.cat((prompt_bytes, canvas.flatten(1)), 1)
                logits, _, _ = model(seq, W_states=W_states, read_bytes=wave_bytes)
                logits = logits.float()
                logits[:, :, [0, 1, 2]] = -torch.inf
                probs = (logits / (temperature if temperature > 0 else 1.)).softmax(-1)
                if temperature > 0:
                    sampled = torch.multinomial(probs[0], 1).view(1, -1)
                else:
                    sampled = probs.argmax(-1)
                conf = probs.gather(-1, sampled.unsqueeze(-1)).view(1, size, patch).mean(-1)
                idx = conf.masked_fill(locked, -1).topk(total - previous).indices
                new = torch.zeros_like(locked).scatter_(1, idx, True)
                canvas = torch.where(new.unsqueeze(-1), sampled.view_as(canvas), canvas)
                locked |= new
                previous = total
            raw = bytes(canvas.flatten().tolist())
            end = next((i for i, c in enumerate(raw) if c in (3, 10)), wave_bytes)
            answer.extend(raw[:end])
            used = min(end + 1, wave_bytes)
            committed = canvas.flatten(1)[:, :used]
            committed = torch.nn.functional.pad(committed, (0, (-used) % patch), value=32)
            _, W_states, _ = model(torch.cat((prompt_bytes, committed), 1), W_states=W_states, read_bytes=patch)
            if end < wave_bytes:
                break
            prompt_bytes = prompt_bytes[:, :0]
    return answer.decode(errors="replace").strip(), W_states
