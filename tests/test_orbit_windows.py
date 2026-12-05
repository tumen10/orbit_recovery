"""Runs the 48 checks of orbit_windows (windows/tests/run_tests.py, ~20 s) and requires all of them to pass."""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_orbit_windows_checks():
    env = dict(os.environ, OMP_NUM_THREADS="1")
    out = subprocess.run([sys.executable, os.path.join(ROOT, "windows", "tests", "run_tests.py")],
                         capture_output=True, text=True, env=env, timeout=900)
    tail = out.stdout.strip().splitlines()[-1] if out.stdout.strip() else out.stderr[-2000:]
    assert out.returncode == 0, out.stderr[-2000:]
    n_pass, n_all = tail.split()[0].split("/")
    assert n_pass == n_all, tail
