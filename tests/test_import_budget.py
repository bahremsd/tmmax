"""``import tmmax`` must not load JAX or any heavy library (CORE-01)."""

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HEAVY = {"jax", "jaxlib", "numpy", "scipy", "matplotlib", "pandas"}


def test_import_tmmax_is_light():
    code = "import sys, tmmax; print(*sorted({m.split('.')[0] for m in sys.modules}))"
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, check=True)
    assert not HEAVY & set(out.stdout.split())
