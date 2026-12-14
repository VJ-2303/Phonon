"""Linux run ownership, bounded storage and interruptible active-time scheduling."""
import fcntl
import logging
import os
import shutil
import subprocess
import time
import zipfile
from contextlib import contextmanager
from logging.handlers import RotatingFileHandler
from pathlib import Path

MIB = 1024 ** 2


@contextmanager
def run_directory(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".training.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another trainer owns {root}") from exc
        # Only the trainer's own temporary files are disposable after a crash.
        for name in (".latest.pt.tmp", ".phonon_final.pt.tmp", ".previous.pt.tmp"):
            (root / name).unlink(missing_ok=True)
        yield


@contextmanager
def training_log(root, max_bytes=8 * MIB):
    log = logging.Logger("phonon", logging.INFO)
    fmt = logging.Formatter("%(asctime)sZ %(levelname)s %(message)s", "%Y-%m-%dT%H:%M:%S")
    fmt.converter = time.gmtime
    disk = RotatingFileHandler(root / "train.log", maxBytes=max_bytes,
                               backupCount=2, encoding="utf-8")
    for handler in (disk, logging.StreamHandler()):
        handler.setFormatter(fmt)
        log.addHandler(handler)
    try:
        yield log
    except Exception:
        log.exception("Training failed. Resume from the last completed checkpoint.")
        raise
    finally:
        for handler in list(log.handlers):
            log.removeHandler(handler)
            handler.close()


def sync_directory(root):
    fd = os.open(root, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def check_space(root, required, reserve):
    available = shutil.disk_usage(root).free
    if available < required + reserve:
        raise OSError(f"Insufficient space in {root}. Need {required / MIB:.0f} MiB "
                      f"plus {reserve / MIB:.0f} MiB reserve, have {available / MIB:.0f} MiB")


def verify_archive(path):
    # torch.save uses a ZIP archive. Check all tensor bytes before mmap loading.
    with zipfile.ZipFile(path) as archive:
        bad = archive.testzip()
        if bad or not any(name.endswith("/data.pkl") for name in archive.namelist()):
            raise zipfile.BadZipFile(f"Invalid checkpoint member {bad or 'data.pkl'}")


class Checkpoints:
    """One atomic latest file and optionally one previous generation."""
    def __init__(self, root, keep=2, reserve=1024 * MIB):
        self.root = Path(root)
        self.latest = self.root / "latest.pt"
        self.previous = self.root / "previous.pt"
        self.final = self.root / "phonon_final.pt"
        self.keep = keep
        self.reserve = reserve
        self.protect_previous = False

    def recover(self, source, log):
        if not source:
            if any(p.exists() for p in (self.latest, self.previous, self.final)):
                raise FileExistsError("Run exists. Pass --resume auto or select a fresh --out-dir.")
            return None
        path = self.latest if source == "auto" else Path(source)
        if path.resolve() != self.latest.resolve():
            verify_archive(path)
            self.protect_previous = path.resolve() == self.previous.resolve()
            return path
        try:
            verify_archive(self.latest)
            return self.latest
        except (FileNotFoundError, zipfile.BadZipFile, EOFError) as exc:
            log.warning("Latest checkpoint unavailable (%s). Checking previous.pt", exc)
            verify_archive(self.previous)
            self.protect_previous = True
            return self.previous

    def write(self, writer, estimated_bytes, *, final=False):
        dest = self.final if final else self.latest
        tmp = self.root / f".{dest.name}.tmp"
        link = self.root / ".previous.pt.tmp"
        check_space(self.root, estimated_bytes, self.reserve)
        try:
            with tmp.open("xb") as out:
                writer(out)
                out.flush()
                os.fsync(out.fileno())
            check_space(self.root, 0, self.reserve)
            if not final and self.keep == 2 and dest.exists() and not self.protect_previous:
                # A hard link preserves the old file without copying its contents.
                os.link(dest, link)
                os.replace(link, self.previous)
                sync_directory(self.root)
            os.replace(tmp, dest)
            sync_directory(self.root)
            if not final:
                self.protect_previous = False
                if self.keep == 1:
                    self.previous.unlink(missing_ok=True)
                    sync_directory(self.root)
            return dest
        finally:
            tmp.unlink(missing_ok=True)
            link.unlink(missing_ok=True)


def temperature():
    gpu = os.getenv("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    try:
        return int(subprocess.check_output(["nvidia-smi", "-i", gpu, "--query-gpu=temperature.gpu",
                                           "--format=csv,noheader,nounits"], timeout=2))
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


class ActiveClock:
    """Exclude thermal rests and process downtime from the training budget."""
    def __init__(self, elapsed=0., cycle=0., interval=1800., duration=60., now=time.monotonic):
        self.now = now
        self.start = now() - elapsed
        self.last_break = elapsed - cycle
        self.interval = interval
        self.duration = duration

    @property
    def elapsed(self):
        return self.now() - self.start

    @property
    def cycle(self):
        return self.elapsed - self.last_break

    @property
    def due(self):
        return self.cycle >= self.interval

    def rest(self, wait):
        """wait(seconds) returns True if a stop was requested."""
        before = self.now()
        stopped = wait(self.duration)
        self.start += self.now() - before
        if not stopped:
            self.last_break = self.elapsed
        return stopped


class ThermalGuard:
    """Sample between microbatches. A hot GPU must cool before work resumes."""
    def __init__(self, read=temperature, now=time.monotonic, sleep=time.sleep, high=85, low=75):
        if not 0 < low < high:
            raise ValueError("Invalid thermal guard thresholds")
        self.read, self.now, self.sleep = read, now, sleep
        self.high, self.low = high, low
        self.next_check = 0.
        self.peak = None
        self.warned = False

    def check(self, clock, log, synchronize):
        if self.now() < self.next_check:
            return
        self.next_check = self.now() + 2
        temp = self.read()
        if temp is None:
            if not self.warned:
                log.warning("GPU temperature unavailable. Only scheduled rests are active.")
                self.warned = True
            return
        self.peak = max(self.peak or 0, temp)
        if temp < self.high:
            return
        synchronize()
        log.warning("GPU at %d C, pausing until at most %d C", temp, self.low)
        start = self.now()
        while temp > self.low:
            self.sleep(2)
            temp = self.read()
            if temp is None or self.now() - start >= 180:
                raise RuntimeError("Could not verify GPU cooldown. Resume from last completed save.")
            self.peak = max(self.peak, temp)
        clock.start += self.now() - start
        log.info("GPU cooled to %d C", temp)
