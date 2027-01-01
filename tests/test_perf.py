"""Cache, buckets, fast compilation and several devices (PERF-04, 06, 07)."""

import os
import pathlib
import re
import subprocess
import sys

import jax
import numpy as np
import pytest

import tmmax
from tmmax import perf

ROOT = pathlib.Path(__file__).resolve().parents[1]
WL, TH = np.linspace(500e-9, 700e-9, 13), np.array([0.0, 0.4, 0.8])


def stack(n):
    return tmmax.make_stack(["Air", *[2.3, 1.45] * (n // 2), *[2.3] * (n % 2), 1.45, 1.52][: n + 1] + [1.52], np.linspace(50e-9, 120e-9, n))


def test_only_perf_changes_the_configuration():
    users = [
        p.relative_to(ROOT).as_posix()
        for p in (ROOT / "tmmax").rglob("*.py")
        if re.search(r"^\s*jax\.config\.update\(", p.read_text(encoding="utf-8"), re.M)
    ]
    assert sorted(users) == ["tmmax/cli/main.py", "tmmax/perf.py"]  # the program and the one opt-in helper


SCRIPT = """
import sys, pathlib
from tmmax import perf
folder = perf.enable_compilation_cache(sys.argv[1])
import tmmax
tmmax.spectrum(tmmax.make_stack([1.0, 2.0, 1.5], [1e-7]), [5e-7, 6e-7])
print(len([p for p in pathlib.Path(folder).rglob('*') if p.is_file() and not p.name.endswith('atime')]))
"""


def test_cache_between_processes(tmp_path):
    run = lambda: int(
        subprocess.run([sys.executable, "-c", SCRIPT, str(tmp_path / "cache")], capture_output=True, text=True, check=True, cwd=ROOT).stdout.split()[
            -1
        ]
    )
    first = run()
    assert first > 0 and run() == first


def test_cache_folder(tmp_path, monkeypatch):
    saved = {
        k: getattr(jax.config, k)
        for k in ("jax_compilation_cache_dir", "jax_persistent_cache_min_compile_time_secs", "jax_persistent_cache_min_entry_size_bytes")
    }
    try:
        monkeypatch.setenv("JAX_COMPILATION_CACHE_DIR", str(tmp_path / "env"))
        assert perf.enable_compilation_cache() == (tmp_path / "env").resolve()
        if os.name == "posix":
            (tmp_path / "open").mkdir()
            (tmp_path / "open").chmod(0o777)
            with pytest.warns(UserWarning, match="private"):
                perf.enable_compilation_cache(tmp_path / "open")
        monkeypatch.delenv("JAX_COMPILATION_CACHE_DIR")
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "home"))
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "home"))
        monkeypatch.setattr(pathlib.Path, "home", lambda: tmp_path / "home")
        assert "tmmax" in str(perf.enable_compilation_cache())
    finally:
        for k, v in saved.items():
            jax.config.update(k, v)


def test_bucket_size():
    sizes = [perf.bucket_size(n) for n in range(1, 400)]
    assert all(s >= n for n, s in enumerate(sizes, 1)) and sizes == sorted(sizes)
    assert sorted(set(sizes))[:12] == [8, 16, 24, 32, 40, 48, 56, 64, 80, 104, 136, 176]
    assert all(perf.bucket_size(s) == s for s in sizes)
    assert [perf.bucket_size(n, scheme="pow2") for n in (1, 2, 3, 64, 65)] == [1, 2, 4, 64, 128]
    with pytest.raises(ValueError, match="scheme"):
        perf.bucket_size(3, scheme="x")


@pytest.mark.parametrize("polarization", ["s", "both"])
def test_buckets_change_rounding_only(polarization):
    for n in (1, 3, 9):
        s = stack(n)
        for t in (s, tmmax.tabulate(s, WL)):
            a, b = tmmax.spectrum(t, WL, TH, polarization=polarization), perf.bucketed_spectrum(t, WL, TH, polarization=polarization)
            for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
                np.testing.assert_allclose(x, y, atol=1e-6)  # the compiler groups another number of points


def test_buckets_share_a_program():
    counter = []
    listener = lambda name, seconds, **kw: counter.append(name) if name.endswith("backend_compile_duration") else None
    s = [stack(n).with_materials(stack(4).materials) for n in (4, 6)]
    perf.bucketed_spectrum(s[0], WL)
    jax.monitoring.register_event_duration_secs_listener(listener)
    try:
        before = len(counter)
        spectrum_sizes = {perf.bucket_size(x.n_layers) for x in s}
        perf.bucketed_spectrum(s[0], WL * 1.01)
        assert len(counter) == before and spectrum_sizes == {8}
    finally:
        jax.monitoring.clear_event_listeners() if hasattr(jax.monitoring, "clear_event_listeners") else None


@pytest.mark.parametrize("mode", ["default", "fast"])
def test_compile_ahead(mode):
    s = stack(5)
    run = perf.compile_spectrum(s, WL, TH, compile_mode=mode)
    np.testing.assert_allclose(run(s).R, tmmax.spectrum(s, WL, TH).R, atol=1e-5)
    np.testing.assert_allclose(
        run(s.with_thickness(s.thickness * 1.1), WL, TH).R, tmmax.spectrum(s.with_thickness(s.thickness * 1.1), WL, TH).R, atol=1e-5
    )
    with pytest.raises(ValueError, match="compile_mode"):
        perf.compile_spectrum(s, WL, compile_mode="x")


SHARDED = """
import jax, numpy as np, tmmax
from tmmax import perf
assert len(jax.devices()) == 4
s = tmmax.make_stack(["Air", "TiO2", 1.45, 1.52], [60e-9, 90e-9])
wl, th = np.linspace(4.5e-7, 7e-7, 101), np.linspace(0, 1, 7)
ref = tmmax.spectrum(s, wl, th)
for axis in ("wavelength", "angle"):
    for stack in (s, tmmax.tabulate(s, wl)):
        out = perf.sharded_spectrum(stack, wl, th, axis=axis)
        assert out.R.shape == (7, 101)
        np.testing.assert_allclose(out.R, ref.R, atol=3e-7)
        np.testing.assert_allclose(out.t, ref.t, atol=1e-6)
full = jax.device_put(np.zeros(4))
print("ok", perf.device_mesh(2).devices.size)
"""


def test_several_devices():
    env = {**os.environ, "XLA_FLAGS": "--xla_force_host_platform_device_count=4", "JAX_PLATFORMS": "cpu"}
    out = subprocess.run([sys.executable, "-c", SHARDED], capture_output=True, text=True, env=env, cwd=ROOT)
    assert out.returncode == 0 and out.stdout.split() == ["ok", "2"], out.stderr[-2000:]
    with pytest.raises(ValueError, match="asked for"):
        perf.device_mesh(10**6)
    with pytest.raises(ValueError, match="axis"):
        perf.sharded_spectrum(stack(2), WL, axis="layer")
