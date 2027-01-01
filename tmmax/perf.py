"""Opt-in tools for speed: a compilation cache on disk, fewer shapes, faster compilation, many devices.

Import it yourself (``from tmmax import perf``). ``enable_compilation_cache`` is the only function of the library that changes the global configuration of JAX.
"""

from __future__ import annotations

import math
import os
import sys
import warnings
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from .api import Spectrum, Stack, spectrum
from .batch import pad_stack
from .materials.types import Gridded

__all__ = ["bucket_size", "bucketed_spectrum", "compile_spectrum", "device_mesh", "enable_compilation_cache", "sharded_spectrum"]


def _default_cache() -> Path:
    if os.name == "nt":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "tmmax" / "jax"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "tmmax" / "jax"
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "tmmax" / "jax"


def enable_compilation_cache(path: str | os.PathLike | None = None, *, min_compile_time_secs: float = 0.0) -> Path:
    """Keep compiled programs on disk, so that the next Python process starts faster. Changes the global configuration of JAX.

    ``path`` defaults to ``JAX_COMPILATION_CACHE_DIR`` or a folder of the user. The files are programs: use a folder that only you can write to. Returns it.
    """
    folder = Path(path or os.environ.get("JAX_COMPILATION_CACHE_DIR") or _default_cache()).expanduser().resolve()
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    if os.name == "posix" and folder.stat().st_mode & 0o022:
        warnings.warn(f"{folder} can be written by other users; choose a private folder", stacklevel=2)
    jax.config.update("jax_compilation_cache_dir", str(folder))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", float(min_compile_time_secs))
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    return folder


def bucket_size(n: int, *, scheme: str = "mult8") -> int:
    """The next size on a short ladder: multiples of 8 up to 64, then steps of a quarter (``"mult8"``), or powers of two (``"pow2"``)."""
    n = int(n)
    if scheme == "pow2":
        return 1 << max(0, n - 1).bit_length()
    if scheme != "mult8":
        raise ValueError(f"scheme must be 'mult8' or 'pow2', got {scheme!r}")
    if n <= 64:
        return max(8, 8 * math.ceil(n / 8))
    size = 64
    while size < n:
        size = 8 * math.ceil(1.25 * size / 8)
    return size


def _repeat_last(x, n: int):
    return jnp.concatenate([x, jnp.repeat(x[-1:], n - x.shape[0], axis=0)])


def _pad_material(m, n_wl: int):
    if isinstance(m, Gridded):
        return Gridded(*(_repeat_last(jnp.asarray(x), n_wl) for x in (m.wavelength, m.n, m.k, m.in_range)))
    return m


def _pad_wavelengths(stack: Stack, wavelengths, n_wl: int):
    return stack.with_materials(_pad_material(m, n_wl) for m in stack.materials), _repeat_last(wavelengths, n_wl)


def _cut(out, n_angles: int, n_wl: int):
    return jax.tree.map(lambda x: x[:n_angles, :n_wl], out)


def bucketed_spectrum(stack: Stack, wavelengths, angles=None, *, scheme: str = "mult8", polarization: str = "s", chunk_size=None):
    """Same result as :func:`tmmax.spectrum`, but layers, wavelengths and angles are padded to sizes of :func:`bucket_size`.

    Stacks of different length then share one compiled program. The last digit can differ, because the compiler groups the points in another way. Call it outside ``jit`` and use the same materials in the same order.
    """
    wl = jnp.atleast_1d(jnp.asarray(wavelengths, jnp.result_type(float)))
    th = jnp.zeros(1, wl.dtype) if angles is None else jnp.atleast_1d(jnp.asarray(angles, wl.dtype))
    n_wl, n_angles = wl.shape[0], th.shape[0]
    size = partial(bucket_size, scheme=scheme)
    padded, wl = _pad_wavelengths(pad_stack(stack, size(stack.n_layers)), wl, size(n_wl))
    return _cut(
        spectrum(padded, wl, _repeat_last(th, size(n_angles)) if n_angles > 1 else th, polarization=polarization, chunk_size=chunk_size),
        n_angles,
        n_wl,
    )


def compile_spectrum(stack: Stack, wavelengths, angles=None, *, polarization: str = "s", compile_mode: str = "default"):
    """Compile :func:`tmmax.spectrum` for these shapes now and return ``f(stack, wavelengths, angles)``.

    ``compile_mode="fast"`` asks XLA for less optimization: the compilation is shorter and every call slower. It pays for a program that runs once.
    """
    if compile_mode not in ("default", "fast"):
        raise ValueError(f"compile_mode must be 'default' or 'fast', got {compile_mode!r}")
    real = jnp.result_type(float)
    wl = jnp.atleast_1d(jnp.asarray(wavelengths, real))
    th = jnp.zeros(1, real) if angles is None else jnp.atleast_1d(jnp.asarray(angles, real))
    lowered = jax.jit(lambda s, w, t: spectrum(s, w, t, polarization=polarization)).lower(stack, wl, th)
    if compile_mode == "fast":
        try:
            program = lowered.compile(compiler_options={"xla_backend_optimization_level": 0})
        except Exception as error:  # the option belongs to XLA and can disappear
            warnings.warn(f"fast compilation is not available here ({error}); using the default", stacklevel=2)
            program = lowered.compile()
    else:
        program = lowered.compile()

    def run(stack, wavelengths=wl, angles=th):
        return program(stack, jnp.asarray(wavelengths, real), jnp.asarray(angles, real))

    return run


def device_mesh(n_devices: int | None = None, axis_name: str = "d") -> Mesh:
    """All devices, or the first ``n_devices``, in one row."""
    devices = jax.devices()
    if n_devices is not None and n_devices > len(devices):
        raise ValueError(f"asked for {n_devices} devices, found {len(devices)}")
    return Mesh(np.array(devices[:n_devices]), (axis_name,))


def sharded_spectrum(
    stack: Stack, wavelengths, angles=None, *, mesh: Mesh | None = None, axis: str = "wavelength", polarization: str = "s"
) -> Spectrum:
    """:func:`tmmax.spectrum` with the wavelengths (or ``axis="angle"``) spread over several devices. Same numbers, call it outside ``jit``.

    One computer pretends to have several CPU devices with ``XLA_FLAGS=--xla_force_host_platform_device_count=4`` in the environment.
    """
    if axis not in ("wavelength", "angle"):
        raise ValueError(f"axis must be 'wavelength' or 'angle', got {axis!r}")
    mesh = device_mesh() if mesh is None else mesh
    wl = jnp.atleast_1d(jnp.asarray(wavelengths, jnp.result_type(float)))
    th = jnp.zeros(1, wl.dtype) if angles is None else jnp.atleast_1d(jnp.asarray(angles, wl.dtype))
    n_wl, n_angles, k = wl.shape[0], th.shape[0], mesh.devices.size
    spread, same = NamedSharding(mesh, PartitionSpec(mesh.axis_names[0])), NamedSharding(mesh, PartitionSpec())
    up = lambda n: k * math.ceil(n / k)
    if axis == "wavelength":
        stack, wl = _pad_wavelengths(stack, wl, up(n_wl))
        wl, th = jax.device_put(wl, spread), jax.device_put(th, same)
    else:
        th = jax.device_put(_repeat_last(th, up(n_angles)), spread)
        wl = jax.device_put(wl, same)
    stack = jax.device_put(stack, same)
    return _cut(spectrum(stack, wl, th, polarization=polarization), n_angles, n_wl)
