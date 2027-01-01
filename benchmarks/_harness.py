"""Timing helpers: compile time and run time apart, memory from the compiler, the environment of every result."""

import os
import platform
import statistics
import time

import jax
import numpy as np


def usable_cores() -> int:
    """Processors that this process may use; a batch system gives fewer than the machine has."""
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()


def environment() -> dict:
    cpu = platform.processor()
    if os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            cpu = next((line.split(":", 1)[1].strip() for line in f if line.startswith("model name")), cpu)
    import jaxlib

    import tmmax

    return {
        "tmmax": tmmax.__version__, "jax": jax.__version__, "jaxlib": jaxlib.__version__, "numpy": np.__version__, "python": platform.python_version(),
        "system": platform.platform(), "cpu": cpu, "cores": os.cpu_count(), "cores_of_the_job": usable_cores(), "devices": [f"{d.platform}: {d.device_kind}" for d in jax.devices()],
        "x64": bool(jax.config.jax_enable_x64), "XLA_FLAGS": os.environ.get("XLA_FLAGS", ""), "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", ""),
    }


def steady_state(fn, *args, warmup=3, repeats=20, budget_s=20.0) -> dict:
    """Median and minimum of ``repeats`` runs after ``warmup`` runs; stops early after ``budget_s`` seconds."""
    for _ in range(warmup):
        jax.block_until_ready(fn(*args))
    times, start = [], time.perf_counter()
    while len(times) < repeats and (len(times) < 3 or time.perf_counter() - start < budget_s):
        t = time.perf_counter()
        jax.block_until_ready(fn(*args))
        times.append(time.perf_counter() - t)
    return {"median_s": statistics.median(times), "min_s": min(times), "runs": len(times)}


def compile_time(fn, *args) -> tuple[float, object]:
    """Seconds for tracing and compiling, and the compiled program."""
    t = time.perf_counter()
    compiled = jax.jit(fn).lower(*args).compile()
    return time.perf_counter() - t, compiled


def temp_bytes(compiled):
    """Peak temporary memory, or ``None`` where the backend does not tell."""
    stats = compiled.memory_analysis()
    return getattr(stats, "temp_size_in_bytes", None)


def measure(fn, *args, **kw) -> dict:
    seconds, compiled = compile_time(fn, *args)
    return {"compile_s": seconds, "temp_bytes": temp_bytes(compiled), **steady_state(compiled, *args, **kw)}
