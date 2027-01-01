"""Environment and version report for bug reports (INFRA-03).

This is an edge module: it reads the environment and prints.  The top level
imports only the standard library; JAX is imported inside :func:`_jax_info` and
nothing here is ever run inside ``jit``, ``vmap`` or ``grad``.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import subprocess
import sys

_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
_ENV_VARS = ("JAX_PLATFORMS", "JAX_ENABLE_X64", "XLA_FLAGS")
_DISTRIBUTIONS = ("numpy", "scipy", "pandas", "matplotlib")


def _dist_version(name):
    """Return a distribution version from metadata only, or ``"not installed"``."""
    try:
        return str(importlib.metadata.version(name))
    except Exception:
        return "not installed"


def _tmmax_version():
    """Return the running tmmax ``__version__`` without importing JAX."""
    try:
        import tmmax

        return str(tmmax.__version__)
    except Exception:
        return _dist_version("tmmax")


def _git_commit(path):
    """Return the current git commit for ``path``, or ``None``.  Never raises."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=path,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except Exception:
        return None
    if result.returncode != 0:
        return None
    commit = result.stdout.strip()
    return commit or None


def _install_kind(package_dir):
    """Classify the install as ``site-packages``, ``editable`` or ``vcs``."""
    direct_url = None
    try:
        direct_url = importlib.metadata.distribution("tmmax").read_text("direct_url.json")
    except Exception:
        direct_url = None

    if direct_url:
        try:
            data = json.loads(direct_url)
        except Exception:
            data = {}
        vcs_info = data.get("vcs_info")
        if isinstance(vcs_info, dict):
            commit = vcs_info.get("commit_id")
            return f"vcs {commit}" if commit else "vcs"
        dir_info = data.get("dir_info")
        if isinstance(dir_info, dict) and dir_info.get("editable"):
            repo_root = os.path.dirname(package_dir)
            if os.path.isdir(os.path.join(repo_root, ".git")):
                commit = _git_commit(repo_root)
                if commit:
                    return f"editable {commit}"
            return "editable"

    repo_root = os.path.dirname(package_dir)
    if os.path.isdir(os.path.join(repo_root, ".git")):
        commit = _git_commit(repo_root)
        if commit:
            return f"vcs {commit}"
    if os.path.isdir(os.path.join(package_dir, ".git")):
        commit = _git_commit(package_dir)
        if commit:
            return f"vcs {commit}"
    return "site-packages"


def _jax_info():
    """Return JAX details.  This is the only place that imports jax; never raises."""
    info = {"jax": _dist_version("jax"), "jaxlib": _dist_version("jaxlib")}
    try:
        import jax

        info["jax"] = str(getattr(jax, "__version__", info["jax"]))
        info["jax_enable_x64"] = str(jax.config.jax_enable_x64)
        info["default_float"] = str(jax.dtypes.canonicalize_dtype(float))
        info["backend"] = str(jax.default_backend())
        info["devices"] = ", ".join(map(str, jax.devices()))
    except Exception as exc:  # a broken CUDA setup is exactly what we want to see
        info["jax_error"] = f"{type(exc).__name__}: {exc}"
    return info


def collect() -> dict[str, str]:
    """Build the report as ``dict[str, str]``.  Never raises."""
    info = {}
    try:
        info["tmmax"] = _tmmax_version()
        info["tmmax_dist"] = _dist_version("tmmax")
        info["tmmax_path"] = str(_PACKAGE_DIR)
        info["tmmax_install"] = _install_kind(_PACKAGE_DIR)
        info["python"] = platform.python_version()
        info["platform"] = platform.platform()
        info["machine"] = platform.machine()
    except Exception as exc:
        info["environment_error"] = f"{type(exc).__name__}: {exc}"

    try:
        info.update(_jax_info())
    except Exception as exc:
        info["jax_error"] = f"{type(exc).__name__}: {exc}"

    for name in _DISTRIBUTIONS:
        info[name] = _dist_version(name)

    for name in _ENV_VARS:
        value = os.environ.get(name)
        if value is not None:
            info[name] = value

    return {str(key): str(value) for key, value in info.items()}


def show_versions(*, as_dict: bool = False) -> dict[str, str] | None:
    """Report the versions, install path and JAX environment.

    With ``as_dict=True`` return a ``dict[str, str]`` and print nothing.
    Otherwise print one aligned ``key : value`` line per entry and return ``None``.
    This function never raises.
    """
    info = collect()
    if as_dict:
        return info

    width = max((len(key) for key in info), default=0)
    for key, value in info.items():
        print(f"{key:<{width}} : {value}")
    sys.stdout.flush()
    return None
