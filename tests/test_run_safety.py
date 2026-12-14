import io
import logging
import signal
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import Mock

from phonon.run_safety import ActiveClock, Checkpoints, run_directory, training_log


def archive(value):
    def write(out):
        with zipfile.ZipFile(out, "w") as f:
            f.writestr("archive/data.pkl", value)
    return write


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.store = Checkpoints(self.root, reserve=0)

    def test_rotation_and_retention(self):
        s = self.store
        other = self.root / "user.pt"
        other.write_bytes(b"user")
        for i in range(10):
            s.write(archive(str(i)), 256)
        self.assertEqual(set(self.root.iterdir()), {other, s.latest, s.previous})
        with zipfile.ZipFile(s.previous) as f:
            self.assertEqual(f.read("archive/data.pkl"), b"8")
        self.assertEqual(s.recover("auto", Mock()), s.latest)
        with self.assertRaises(FileExistsError):
            s.recover(None, Mock())
        s.keep = 1
        s.write(archive("last"), 256)
        s.write(archive("final"), 256, final=True)
        self.assertEqual(set(self.root.iterdir()), {other, s.latest, s.final})

    def test_corruption_and_repeat_recovery(self):
        s = self.store
        s.write(archive("good"), 256)
        s.write(archive("new"), 256)
        good = s.previous.read_bytes()
        s.latest.write_bytes(s.latest.read_bytes().replace(b"new", b"bad"))
        self.assertEqual(s.recover("auto", Mock()), s.previous)
        s.write(archive("restart"), 256)
        self.assertEqual(good, s.previous.read_bytes())
        s.latest.write_bytes(b"truncated")
        self.assertEqual(s.recover(str(s.latest), Mock()), s.previous)
        s.previous.unlink()
        with self.assertRaises(FileNotFoundError):
            s.recover("auto", Mock())

    def test_interrupted_write_and_low_disk(self):
        s = self.store
        s.write(archive("old"), 256)
        s.write(archive("usable"), 256)
        before = {p: p.read_bytes() for p in self.root.iterdir()}

        def interrupted(out):
            out.write(b"partial")
            raise OSError("simulated IO failure")

        with self.assertRaises(OSError):
            s.write(interrupted, 256)
        with self.assertRaisesRegex(OSError, "Insufficient space"):
            s.write(archive("full"), 2**64)
        self.assertEqual(before, {p: p.read_bytes() for p in self.root.iterdir()})

    def test_sigkill_during_save(self):
        self.store.write(archive("committed"), 256)
        code = """
import os, signal, sys
from pathlib import Path
from phonon.run_safety import Checkpoints, run_directory
def die(out):
    out.write(b'unfinished')
    out.flush()
    os.kill(os.getpid(), signal.SIGKILL)
root = Path(sys.argv[1])
with run_directory(root):
    Checkpoints(root, reserve=0).write(die, 256)
"""
        result = subprocess.run([sys.executable, "-c", code, str(self.root)],
                                cwd=Path(__file__).resolve().parents[1], timeout=10)
        self.assertEqual(result.returncode, -signal.SIGKILL)
        self.assertTrue((self.root / ".latest.pt.tmp").exists())
        with run_directory(self.root):
            self.assertFalse((self.root / ".latest.pt.tmp").exists())
            self.assertEqual(self.store.recover("auto", Mock()), self.store.latest)

    def test_run_lock_and_stale_files(self):
        tmp = self.root / ".latest.pt.tmp"
        tmp.touch()
        user = self.root / "user.tmp"
        user.touch()
        with run_directory(self.root):
            self.assertFalse(tmp.exists())
            self.assertTrue(user.exists())
            with self.assertRaises(RuntimeError), run_directory(self.root):
                pass
        with run_directory(self.root):
            pass

    def test_bounded_log(self):
        with training_log(self.root, max_bytes=180) as log:
            for handler in log.handlers:
                if type(handler) is logging.StreamHandler:
                    handler.setStream(io.StringIO())
            for i in range(50):
                log.info("step %s", i)
        self.assertEqual(len(list(self.root.glob("train.log*"))), 3)
        self.assertIn("step 49", (self.root / "train.log").read_text())


class TimingTests(unittest.TestCase):
    def test_periodic_rest_and_resume(self):
        now = [0.]
        def wait(seconds):
            self.assertEqual(seconds, 60.)
            now[0] += seconds
            return False

        clock = ActiveClock(now=lambda: now[0])
        for i in range(3):
            now[0] += 1799
            self.assertFalse(clock.due)
            now[0] += 1
            self.assertTrue(clock.due)
            clock.rest(wait)
            self.assertEqual(clock.cycle, 0)
            self.assertEqual(clock.elapsed, (i + 1) * 1800)
        now[0] += 900
        elapsed, cycle = clock.elapsed, clock.cycle
        now[0] += 100000
        clock = ActiveClock(elapsed, cycle, now=lambda: now[0])
        self.assertFalse(clock.due)
        now[0] += 900
        self.assertTrue(clock.due)
        self.assertTrue(clock.rest(lambda seconds: True))
        self.assertTrue(clock.due)


class ResumeOptionsTests(unittest.TestCase):
    def test_inherit_run_and_override_storage(self):
        from train_phonon_linux import options, training_settings, restore_options
        original = options(["--hours", "120", "--data", "data/dialogue",
                            "--batch-size", "8", "--grad-accum", "8", "--pause-step", "5"])
        saved = {"settings": training_settings(original), "operations": {"keep_checkpoints": 2}}
        args = ["--resume", "runs/example/latest.pt", "--keep-checkpoints", "1"]
        resumed = options(args)
        restore_options(resumed, saved, args)
        self.assertEqual(resumed.out_dir, Path("runs/example"))
        self.assertEqual(training_settings(resumed), saved["settings"])
        self.assertEqual(resumed.keep_checkpoints, 1)
        self.assertIsNone(resumed.pause_step)
        args.extend(["--seed", "77"])
        with self.assertRaisesRegex(ValueError, "seed"):
            restore_options(options(args), saved, args)

    def test_default_profile_and_cooling(self):
        from train_phonon_linux import options
        a = options(["--data", "dataset", "--profile-steps", "12"])
        self.assertEqual((a.break_minutes, a.rest_seconds), (30, 60))
        self.assertEqual((a.phase, a.total_steps, a.eval_every), ("core", 12, 0))
        self.assertEqual(a.batch_size * a.grad_accum, 64)


class ThermalGuardTests(unittest.TestCase):
    def test_cooldown_excludes_only_rest_time(self):
        from phonon.run_safety import ThermalGuard
        ticks = [0.]
        now = lambda: ticks[0]
        clock = ActiveClock(now=now)
        read = Mock(side_effect=[84, 85, 86, 75])
        sync = Mock()
        guard = ThermalGuard(read, now, lambda seconds: ticks.__setitem__(0, now() + seconds))
        self.assertEqual((guard.high, guard.low), (85, 75))
        guard.check(clock, Mock(), sync)
        guard.check(clock, Mock(), sync)
        read.assert_called_once()
        ticks[0] += 3
        guard.check(clock, Mock(), sync)
        sync.assert_called_once()
        self.assertEqual(guard.peak, 86)
        self.assertEqual(clock.elapsed, 3)
        self.assertEqual(clock.cycle, 3)

    def test_missing_reading_during_cooldown_stops_run(self):
        from phonon.run_safety import ThermalGuard
        guard = ThermalGuard(Mock(side_effect=[86, None]), sleep=Mock())
        with self.assertRaises(RuntimeError):
            guard.check(ActiveClock(), Mock(), Mock())

    def test_custom_and_invalid_thresholds(self):
        from phonon.run_safety import ThermalGuard
        with self.assertRaises(ValueError):
            ThermalGuard(high=75, low=75)
        ticks = [0.]
        clock = ActiveClock(now=lambda: ticks[0])
        guard = ThermalGuard(Mock(side_effect=[78, 65]), lambda: ticks[0],
                             lambda seconds: ticks.__setitem__(0, ticks[0] + seconds), high=78, low=65)
        guard.check(clock, Mock(), Mock())
        self.assertEqual(guard.peak, 78)


class CompileSafetyTests(unittest.TestCase):
    def test_compile_is_profile_only(self):
        from train_phonon_linux import options, training_settings, restore_options
        args = ["--data", "dataset"]
        default = options(args)
        self.assertFalse(default.compile_core)
        old = training_settings(default)
        self.assertNotIn("compile_core", old)
        restored = options(["--resume", "old.pt"])
        restore_options(restored, {"settings": old}, ["--resume", "old.pt"])
        self.assertFalse(restored.compile_core)
        with unittest.mock.patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit):
                options(args + ["--compile-core"])
            with self.assertRaises(SystemExit):
                options(args + ["--compile-core", "--profile-steps", "3", "--phase", "long"])
        self.assertTrue(options(args + ["--compile-core", "--profile-steps", "3"]).compile_core)
