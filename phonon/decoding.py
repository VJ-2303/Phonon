"""Parallel patch decoding with one state commit per completed wave."""
import math
import torch

from phonon.runtime import amp


def prompt(text, device):
    raw = text.encode()
    return torch.tensor([list(raw.rjust((len(raw) + 3) // 4 * 4, b" "))], dtype=torch.long, device=device)


def constrain_utf8(raw, remaining, pending=()):
    """Keep valid bytes, carrying continuation constraints across wave boundaries.

    Invalid leads become ASCII '?'. A missing continuation is replaced by
    the lowest legal continuation. Never start a code point past the budget.
    """
    output = bytearray()
    for i, byte in enumerate(raw):
        if pending:
            (lo, hi), *pending = pending
            output.append(byte if lo <= byte <= hi else lo)
            continue
        if byte in (3, 10):
            output.append(byte)
            break
        if byte < 128:
            output.append(byte if 32 <= byte <= 126 or byte == 9 else 63)
            continue
        if not 194 <= byte <= 244:
            output.append(63)
            continue
        count = 1 if byte < 224 else 2 if byte < 240 else 3
        if i + count >= remaining:
            output.append(63)
            continue
        # Exclude overlong encodings, surrogates and values above U+10FFFF.
        first = {224: (160, 191), 237: (128, 159),
                 240: (144, 191), 244: (128, 143)}.get(byte, (128, 191))
        pending = [first] + [(128, 191)] * (count - 1)
        output.append(byte)
    return bytes(output), tuple(pending)


@torch.inference_mode()
def settle_reply_wave(model, prompt_bytes, W_states, wave_bytes=128, n_steps=10,
                      temperature=0.85, max_waves=1, *, utf8=False, early_exit=False):
    device = prompt_bytes.device
    patch = model.patch_size
    if wave_bytes % patch or min(n_steps, wave_bytes, max_waves) < 1:
        raise ValueError("Invalid wave geometry")
    size = wave_bytes // patch
    answer = bytearray()
    pending = ()
    with amp(device):
        for wave in range(max_waves):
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
                if early_exit and total < size:
                    # A locked prefix cannot change in subsequent refinements.
                    prefix = locked.long().cumprod(1).bool()
                    stop = ((canvas == 3) | (canvas == 10)).any(-1)
                    if (prefix & stop).any().item():
                        if not utf8:
                            break
                        # A malformed code point may consume a stop byte.
                        count = int(prefix.sum()) * patch
                        candidate, _ = constrain_utf8(
                            bytes(canvas.flatten()[:count].tolist()), (max_waves - wave) * wave_bytes, pending)
                        if candidate[-1] in (3, 10):
                            break
            raw = bytes(canvas.flatten().tolist())
            if utf8:
                raw, pending = constrain_utf8(raw, (max_waves-wave)*wave_bytes, pending)
            end = next((i for i, c in enumerate(raw) if c in (3, 10)), wave_bytes)
            answer.extend(raw[:end])
            used = min(end + 1, wave_bytes)
            committed = (canvas.new_tensor([list(raw[:used])]) if utf8
                         else canvas.flatten(1)[:, :used])
            committed = torch.nn.functional.pad(committed, (0, (-used) % patch), value=32)
            _, W_states, _ = model(torch.cat((prompt_bytes, committed), 1), W_states=W_states, read_bytes=patch)
            if end < wave_bytes:
                break
            prompt_bytes = prompt_bytes[:, :0]
    return answer.decode(errors="strict" if utf8 else "replace").strip(), W_states
