"""Measured memory constants of the coherent kernel (bytes per point and medium).

Fitted on CPU with ``compile().memory_analysis()`` by ``benchmarks/fit_memory_model.py``. They
describe peak temporary memory of the compiled program, not the arrays the caller keeps.

The compiler decides how much it needs. Forward, bytes per point and medium: 30 to 39 with JAX 0.12.0, 74 to 85 with JAX 0.12.2. Forward and reverse
together: 70 to 94 and 120 to 148. The constants lie between the versions, within a factor of two of each.
"""

__all__ = ["FORWARD_BYTES", "GRAD_BYTES"]

FORWARD_BYTES = 55.0  # complex64, one polarization
GRAD_BYTES = 50.0  # extra for reverse mode, complex64
