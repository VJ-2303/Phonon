"""Stateless random access, constant sampler memory and lazy per-worker mmap."""
import mmap
import os
import random
import signal
import struct
from pathlib import Path

# Session start, reply start and reply end as absolute byte offsets.
ENTRY = struct.Struct("<QQQ")
MIX = {1: 25, 2: 38, 3: 20, 4: 7, 5: 10}


class Shard:
    def __init__(self, path, suffix):
        self.path = path
        self.index = path.with_suffix(suffix)
        size = self.index.stat().st_size
        if not size or size % ENTRY.size or not path.stat().st_size:
            raise ValueError(f"Empty or incomplete shard {self.index}")
        self.count = size // ENTRY.size
        self.data = None
        self.reads = 0

    def sample(self, rng, ctx, target):
        if self.data is None:
            self.file = self.path.open("rb")
            self.data = mmap.mmap(self.file.fileno(), 0, access=mmap.ACCESS_READ)
            with self.index.open("rb") as f:
                self.entries = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            self.data.madvise(mmap.MADV_RANDOM)
        start, pos, end = ENTRY.unpack_from(self.entries, rng.randrange(self.count) * ENTRY.size)
        if not (start + 3 < pos < end <= len(self.data)
                and self.data[start] == 2 and self.data[pos-3:pos] == b"B: "
                and self.data[end-1] in (3, 10)):
            raise ValueError(f"Invalid reply offsets in {self.index}")
        pos += target * rng.randrange(1 + (end - pos - 1) // target)
        context = self.data[max(start, pos - ctx):pos]
        # Align the real bytes as in chat, then exclude whole padding patches.
        context = (b" " * ((-len(context)) % 4) + context).rjust(ctx, b"\x01")
        reply = self.data[pos:min(end, pos + target)].ljust(target, b"\0")
        self.reads += 1
        if self.reads % 4096 == 0:
            self.data.madvise(mmap.MADV_DONTNEED)
            os.posix_fadvise(self.file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        return context + reply


class Dialogue:
    def __init__(self, root, ctx, target, split="train", long=False, seed=42):
        self.ctx, self.target, self.seed = ctx, target, seed
        self.shards, self.weights = [], []
        suffix = ".long" if long else ".idx"
        for tier, weight in MIX.items():
            path = Path(root) / f"{split}-{tier}.bin"
            if path.with_suffix(suffix).exists():
                self.shards.append(Shard(path, suffix))
                self.weights.append(weight)
        if not self.shards:
            raise ValueError(f"No {split} {suffix} samples in {root}")
        if 10 in self.weights and sum(self.weights) < 100:
            raise ValueError("Tier 5 requires all tiers to keep its 10% sampling cap")

    def sample(self, idx):
        rng = random.Random(self.seed + idx)
        shard = rng.choices(self.shards, self.weights)[0]
        return shard.sample(rng, self.ctx, self.target)

    def __getitem__(self, idx):
        import torch
        return torch.frombuffer(bytearray(self.sample(idx)), dtype=torch.uint8)


def _worker_signals(_):
    # The parent finishes its update before shutting down the worker pool.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)


def loader(dataset, batch, start, steps, workers, cuda):
    import torch
    from torch.utils.data import DataLoader
    options = dict(prefetch_factor=4, persistent_workers=True, timeout=120,
                   worker_init_fn=_worker_signals,
                   multiprocessing_context="forkserver" if cuda else "fork") if workers else {}
    return DataLoader(dataset, batch_size=batch, sampler=range(start, start + steps * batch),
                      num_workers=workers, pin_memory=cuda, generator=torch.Generator(), **options)


def verify_shards(root):
    """Reconstruct both indexes in order from the data, using constant index space."""
    from contextlib import ExitStack

    root = Path(root)
    paths = sorted(root.glob("*.bin"))
    if not paths:
        raise ValueError(f"No shards in {root}")
    for suffix in ("*.idx", "*.long"):
        for index in root.glob(suffix):
            if not index.with_suffix(".bin").exists():
                raise ValueError(f"Orphan index {index}")
    counts = {}
    for path in paths:
        split, tier = path.stem.split("-")
        if split not in ("train", "val") or int(tier) not in MIX:
            raise ValueError(f"Unknown shard {path}")
        with ExitStack() as stack:
            src = stack.enter_context(path.open("rb"))
            data = stack.enter_context(mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_READ))
            idx = stack.enter_context(path.with_suffix(".idx").open("rb"))
            long_path = path.with_suffix(".long")
            long = stack.enter_context(long_path.open("rb")) if long_path.exists() else None
            pos = replies = 0
            while pos < len(data):
                start = pos
                if data[pos] != 2:
                    raise ValueError(f"Missing session marker at {path}:{pos}")
                pos += 1
                end = data.find(b"\x03", pos)
                if end < 0:
                    raise ValueError(f"Unterminated session at {path}:{start}")
                turn = 0
                while pos <= end:
                    turn += 1
                    stop = data.find(b"\n", pos, end)
                    if stop < 0:
                        stop = end
                    prefix = b"A: " if turn % 2 else b"B: "
                    text = data[pos+3:stop]
                    if data[pos:pos+3] != prefix or not text or any(c in text for c in (0, 1, 2)):
                        raise ValueError(f"Invalid turn at {path}:{pos}")
                    text.decode("utf8")
                    if turn % 2 == 0:
                        entry = ENTRY.pack(start, pos + 3, stop + 1)
                        if idx.read(ENTRY.size) != entry:
                            raise ValueError(f"Wrong reply index at {path}:{pos}")
                        if tier in ("1", "4") and 20 <= turn <= 50:
                            if long is None or long.read(ENTRY.size) != entry:
                                raise ValueError(f"Wrong long index at {path}:{pos}")
                        replies += 1
                    pos = stop + 1
            if not replies or idx.read(1) or (long and (not long.tell() or long.read(1))):
                raise ValueError(f"Empty or extra index records for {path}")
            counts[path.name] = replies
    return counts
