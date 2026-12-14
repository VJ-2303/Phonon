"""Linux single-GPU training. Use --help for individual stages and defaults."""
import argparse
import json
import math
import signal
import sys
import time
from pathlib import Path

from phonon.config import CONFIGS
from phonon.data import Dialogue, loader
from phonon.run_safety import (
    ActiveClock, Checkpoints, ThermalGuard, MIB, check_space, run_directory, temperature, training_log,
)


def options(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--data", help="Prepared dataset directory. Inherited on resume.")
    p.add_argument("--out-dir", type=Path, default=Path("checkpoints_phonon"))
    p.add_argument("--size", choices=CONFIGS, default="196m")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--phase", choices=["auto", "core", "long", "nca"], default="auto")
    p.add_argument("--ckpt-mode", choices=["half", "full", "none"], default="half")
    p.add_argument("--enable-fp8", action="store_true")
    execution = p.add_mutually_exclusive_group()
    execution.add_argument("--eager", action="store_true", help="Use eager execution (default)")
    execution.add_argument("--compile-core", action="store_true",
                           help="Experimental compiled core for profiles only. May produce non-finite gradients.")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--resume", nargs="?", const="auto", metavar="auto|PATH",
                       help="Verify latest.pt and fall back to previous.pt, or specify a path")
    p.add_argument("--keep-checkpoints", type=int, choices=(1, 2), default=2)
    p.add_argument("--reserve-mib", type=int, default=1024)
    p.add_argument("--save-minutes", type=float, default=30)
    p.add_argument("--break-minutes", type=float, default=30)
    p.add_argument("--rest-seconds", type=float, default=60)
    p.add_argument("--profile-steps", type=int, default=0,
                   help="Measure real updates without saving weights. Use at least three steps.")
    p.add_argument("--pause-step", type=int, help="Save and exit at this completed update")
    group.add_argument("--nca-init")
    group.add_argument("--init", help="Start a new optimizer from model weights")
    for name, default in dict(total_steps=220000, batch_size=4, grad_accum=16,
                             ctx_bytes=1920, tgt_bytes=128, long_bytes=8192,
                             workers=2, seed=42, log_every=50, save_every=2000,
                             eval_every=2000, eval_batches=16, warmup=2000).items():
        p.add_argument("--" + name.replace("_", "-"), type=int, default=default)
    p.add_argument("--hours", type=float, help="Use elapsed time instead of a step budget")
    p.add_argument("--pause-hours", type=float, help="Save latest.pt and exit at this elapsed hour")
    a = p.parse_args(argv)
    if a.compile_core and (not a.profile_steps or a.phase == "long" or a.device != "cuda"
                           or a.ctx_bytes + a.tgt_bytes > 2048):
        p.error("--compile-core requires a CUDA core profile with at most 2048 input bytes")
    if a.profile_steps:
        if a.resume or a.hours or a.pause_step or a.profile_steps < 3:
            p.error("Use at least three profile steps without resume, hours or pause-step")
        if a.phase == "auto":
            a.phase = "core"
        a.total_steps = a.profile_steps
        a.eval_every = 0
        a.log_every = a.total_steps
    if not a.data and not a.resume:
        p.error("--data is required for a fresh run")
    if a.resume and a.resume != "auto" and not any(
            arg.split("=")[0] == "--out-dir" for arg in argv):
        a.out_dir = Path(a.resume).parent
    if a.reserve_mib < 0 or any(not math.isfinite(x) or x <= 0 for x in
                                (a.save_minutes, a.break_minutes, a.rest_seconds)):
        p.error("Intervals must be positive and disk reserve nonnegative")
    if a.pause_step is not None and a.pause_step < 1:
        p.error("--pause-step must be positive")
    if a.phase == "nca":
        a.eval_every = 0
    if a.pause_hours is not None and (not a.hours or not 0 < a.pause_hours < a.hours):
        p.error("--pause-hours needs a larger --hours budget")
    if min(a.batch_size, a.grad_accum, a.ctx_bytes, a.tgt_bytes, a.total_steps, a.log_every,
           a.save_every, a.eval_batches, a.warmup) <= 0 or a.workers < 0 or a.eval_every < 0:
        p.error("Invalid batch, length or interval")
    if a.hours is not None and (not math.isfinite(a.hours) or a.hours <= 0):
        p.error("--hours must be positive")
    if a.ctx_bytes % 4 or a.tgt_bytes % 4 or a.long_bytes % 4 or a.long_bytes <= a.tgt_bytes:
        p.error("Use patch-aligned lengths (multiples of four)")
    if a.enable_fp8 and a.device != "cuda":
        p.error("FP8 requires CUDA")
    return a


def wsd(step, progress, warmup):
    if step < warmup:
        return max(0.001, step / warmup)
    decay = min(1., max(0., (progress - 0.8) / 0.2))
    return 0.05 + 0.475 * (1 + math.cos(math.pi * decay))


class StopRequest:
    def __init__(self):
        self.requested = False

    def handle(self, *_):
        self.requested = True

    def wait(self, seconds):
        deadline = time.monotonic() + seconds
        while not self.requested:
            left = deadline - time.monotonic()
            if left <= 0:
                break
            time.sleep(min(left, 0.25))
        return self.requested


OPERATIONS = {
    "workers", "save_every", "log_every", "eval_every", "eval_batches",
    "save_minutes", "break_minutes", "rest_seconds", "keep_checkpoints", "reserve_mib",
}


def training_settings(args):
    operational = OPERATIONS | {
        "pause_hours", "pause_step", "out_dir", "resume", "init", "nca_init", "profile_steps", "compile_core"
    }
    return {k: v for k, v in vars(args).items() if k not in operational}


def data_identity(root):
    # Cheap detection of changed shards without re-reading gigabytes on startup.
    return {p.name: (p.stat().st_size, p.stat().st_mtime_ns)
            for p in Path(root).iterdir() if p.suffix in {".bin", ".idx", ".long"}}


def restore_options(a, saved, argv):
    explicit = {arg.split("=")[0][2:].replace("-", "_") for arg in argv if arg.startswith("--")}
    for key in training_settings(a):
        if key not in explicit and key in saved["settings"]:
            setattr(a, key, saved["settings"][key])
    for key, value in saved.get("operations", {}).items():
        if key in OPERATIONS and key not in explicit:
            setattr(a, key, value)
    if a.phase == "nca":
        a.eval_every = 0
    signature = training_settings(a)
    if signature != saved["settings"]:
        changed = [k for k, v in signature.items() if saved["settings"].get(k) != v]
        raise ValueError(f"Resume options differ: {changed}. Use matching settings or --init in a new run.")


def train(a, log, stop):
    import torch
    from phonon.validation import validate
    from phonon.optimizer import HybridTurboMuonAdamW, maybe_enable_fp8_linear, layer_gradient_norms
    from phonon.model import PHONONOmega196M, denoise
    from phonon.runtime import amp, load, transfer

    store = Checkpoints(a.out_dir, a.keep_checkpoints, a.reserve_mib * MIB)
    source = store.recover(a.resume, log)
    if source:
        saved = load(source)
        restore_options(a, saved, sys.argv[1:])
        store.keep = a.keep_checkpoints
        store.reserve = a.reserve_mib * MIB
    device = torch.device(a.device)
    cuda = device.type == "cuda"
    if cuda:
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16-capable CUDA device required")
        props = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info()
        log.info("GPU %s sm_%d%d | %.2f / %.2f GiB free | torch %s CUDA %s",
                 props.name, props.major, props.minor, free / 2**30, total / 2**30,
                 torch.__version__, torch.version.cuda)
    signature = training_settings(a)
    identity = data_identity(a.data)
    if source and identity != saved.get("data_identity", identity):
        raise ValueError("Data files changed since checkpoint. Restore original shards before resuming.")
    for long in ([False, True] if a.phase == "auto" else [a.phase == "long"]):
        for split in (["train", "val"] if a.eval_every else ["train"]):
            Dialogue(a.data, a.ctx_bytes, a.tgt_bytes, split, long)

    torch.manual_seed(a.seed)
    config = CONFIGS[a.size]
    raw = PHONONOmega196M(**config)
    if a.nca_init:
        transfer(raw, a.nca_init)
    if a.init:
        raw.load_state_dict(load(a.init)["model"])
    raw.to(device)
    if a.enable_fp8:
        maybe_enable_fp8_linear(raw)
    opt = HybridTurboMuonAdamW(raw)
    params = sum(p.numel() for p in raw.parameters())
    # FP32 weights, BF16 Muon momentum, two FP32 Adam moments and archive overhead.
    adam_count = sum(p.numel() for pg in opt.adam.param_groups for p in pg["params"])
    model_bytes = 4 * params + 8 * MIB
    resume_bytes = model_bytes + 2 * (params - adam_count) + 8 * adam_count
    # At peak the previous generations coexist with a replacement temp file.
    existing = sum(p.stat().st_size for p in (store.latest, store.previous) if p.exists())
    needed = max(resume_bytes, (store.keep + 1) * resume_bytes - existing)
    check_space(a.out_dir, 0 if a.profile_steps else needed, store.reserve)
    log.info("%d parameters | estimated checkpoint %.0f MiB | retain %d | settings %s",
             params, resume_bytes / MIB, store.keep, json.dumps(signature))

    step = samples = alarm_steps = 0
    elapsed = cycle = 0.
    if source:
        raw.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        step, samples, elapsed = saved["step"], saved["samples"], saved["elapsed"]
        alarm_steps = saved.get("alarm_steps", 0)
        cycle = saved.get("cycle", elapsed % (60 * a.break_minutes))
        torch.set_rng_state(saved["rng"])
        if cuda:
            torch.cuda.set_rng_state(saved["cuda_rng"])
        del saved
        log.info("Resumed %s at step %d, sample %d, active hours %.4f", source, step, samples, elapsed / 3600)

    clock = ActiveClock(elapsed, cycle, 60 * a.break_minutes, a.rest_seconds)
    last_save = elapsed
    saved_step = step if source == store.latest else -1

    def save():
        nonlocal last_save, saved_step
        if a.profile_steps or saved_step == step:
            return
        operations = {key: getattr(a, key) for key in OPERATIONS}
        payload = dict(config=config, model=raw.state_dict(), settings=signature, operations=operations,
                       data_identity=identity, step=step, samples=samples,
                       elapsed=clock.elapsed, cycle=clock.cycle, alarm_steps=alarm_steps,
                       optimizer=opt.state_dict(), rng=torch.get_rng_state(),
                       cuda_rng=torch.cuda.get_rng_state() if cuda else None)
        path = store.write(lambda f: torch.save(payload, f), resume_bytes)
        last_save, saved_step = clock.elapsed, step
        log.info("Committed step %d to %s (%.1f MiB)", step, path, path.stat().st_size / MIB)

    def cooldown():
        if cuda:
            torch.cuda.synchronize()
        log.info("Thermal break at step %d for %.1f seconds", step, clock.duration)
        if not clock.rest(stop.wait):
            log.info("Thermal break complete")

    budget = a.hours * 3600 if a.hours else None
    last = clock.elapsed
    phase = stream = None
    processed = 0
    clipped = torch.zeros((), device=device)
    since_log = 0
    guard = ThermalGuard()

    def check_temperature():
        if cuda:
            guard.check(clock, log, torch.cuda.synchronize)
        return stop.requested or clock.due

    gate = elapsed >= 24 * 3600
    while (clock.elapsed < budget if budget else step < a.total_steps):
        if clock.due and not stop.requested:
            cooldown()
        if stop.requested:
            save()
            log.info("Stopped at step %d", step)
            return
        progress = clock.elapsed / budget if budget else step / a.total_steps
        long = a.phase == "long" or (a.phase == "auto" and progress >= 0.90)
        if phase != long:
            stream = None
            phase = long
            if cuda:
                # The full 8192-byte compiled backward produced non-finite
                # gradients. Keep both model and optimizer eager for long runs.
                compile_on = a.compile_core and not long
                raw.set_compilation(compile_on)
                opt.set_compilation(compile_on)
                log.info("Execution mode %s", "compiled" if compile_on else "eager")
            batch = 1 if long else a.batch_size
            ctx = a.long_bytes - a.tgt_bytes if long else a.ctx_bytes
            bytes_per_step = a.grad_accum * a.batch_size * (a.ctx_bytes + a.tgt_bytes)
            accum = max(1, round(bytes_per_step / a.long_bytes)) if long else a.grad_accum
            mode = "full" if long else a.ckpt_mode
            ds = Dialogue(a.data, ctx, a.tgt_bytes, long=long, seed=a.seed)
            stream = iter(loader(ds, batch, samples, 2**40, a.workers, cuda))
            log.info("long=%s ctx=%d batch=%d accumulation=%d checkpointing=%s", long, ctx, batch, accum, mode)

        opt.zero_grad()
        scale = wsd(step, progress, a.warmup)
        if a.phase == "long":
            scale = wsd(step + a.warmup, 0.8 + 0.2 * progress, a.warmup)
        opt.set_lr_scale(scale)
        totals = torch.zeros(5, device=device)
        for _ in range(accum):
            check_temperature()
            row = next(stream).to(device, dtype=torch.long, non_blocking=True)
            with amp(device):
                loss, r, w, nll, count, _ = denoise(raw, row[:, :ctx], row[:, ctx:], mode)
            (loss / accum).backward()
            totals += torch.stack((loss.detach(), r, w, nll, count))
            samples += batch
            processed += row.numel()
        log_step = step == 0 or (step + 1) % a.log_every == 0
        layer_norms = layer_gradient_norms(raw) if log_step else None
        grad = torch.nn.utils.clip_grad_norm_(raw.parameters(), 1., error_if_nonfinite=True)
        clipped += grad > 1.
        since_log += 1
        opt.step()
        step += 1
        elapsed = clock.elapsed
        at_gate = not gate and elapsed >= 24 * 3600
        gate |= at_gate
        if a.profile_steps and step == 2:
            # Exclude compilation and first optimizer allocations from throughput.
            if cuda:
                torch.cuda.synchronize()
            last, processed = clock.elapsed, 0
        if step % a.log_every == 0 or step == 1 or at_gate:
            if cuda:
                torch.cuda.synchronize()
            loss, r, w, nll, count = totals.tolist()
            now = clock.elapsed
            r, w = r / accum, w / accum
            temp = temperature() if cuda else None
            alarm_steps = alarm_steps + a.log_every if r > 0.85 else 0
            stats = dict(step=step, hours=elapsed / 3600, loss=loss / accum,
                         masked_bpb=nll / max(count, 1) / math.log(2),
                         order=r, memory=w, grad=float(grad), bytes_s=processed / max(now - last, 1e-6),
                         lr_scale=opt.lr_scale, peak_gb=torch.cuda.max_memory_allocated() / 1e9 if cuda else 0,
                         reserved_gb=torch.cuda.memory_reserved() / 1e9 if cuda else 0, temp=temp, sampled_peak_c=guard.peak)
            stats["clip_fraction"] = clipped.item() / since_log
            if layer_norms is not None:
                stats["layer_grad"] = layer_norms.tolist()
            clipped.zero_()
            since_log = 0
            last, processed = now, 0
            if alarm_steps >= 500:
                log.warning("High synchrony. Inspect inhibitory coupling.")
            if w > 25:
                log.warning("Large memory norm. Inspect write gate.")
            if at_gate:
                log.info("24-hour stability gate %s", 0.30 <= r <= 0.65 and w < 15)
            log.info(json.dumps(stats))

        if (a.pause_hours and elapsed >= a.pause_hours * 3600) or step == a.pause_step:
            stop.requested = True
        evaluate_now = a.eval_every and (step % a.eval_every == 0 or at_gate)
        if (step == 1 or step % a.save_every == 0 or clock.elapsed - last_save >= a.save_minutes * 60
                or clock.due or stop.requested or evaluate_now):
            save()
        if stop.requested:
            log.info("Stopped at step %d", step)
            return
        if clock.due:
            cooldown()
        if evaluate_now and not stop.requested:
            opt.zero_grad()
            results = validate(raw, a.data, ctx, a.tgt_bytes, batch, a.eval_batches, device, long,
                               cancelled=check_temperature)
            if results is not None:
                log.info(json.dumps(dict(step=step, **results)))
            else:
                log.info("Validation interrupted for cooldown or stop")
        if stop.requested:
            log.info("Stopped at step %d", step)
            return

    if a.profile_steps:
        log.info("Profile completed without writing weights")
        return
    save()
    final = dict(config=config, model=raw.state_dict(), step=step)
    store.write(lambda f: torch.save(final, f), model_bytes, final=True)
    log.info("Completed step %d. Inference weights saved to %s", step, store.final)


def main():
    args = options()
    stop = StopRequest()
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, stop.handle)
    with run_directory(args.out_dir), training_log(args.out_dir) as log:
        train(args, log, stop)


if __name__ == "__main__":
    main()
