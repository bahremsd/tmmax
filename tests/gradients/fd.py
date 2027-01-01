"""Central finite differences for gradient tests.

The helper in this module deliberately contains no ``jax.grad``, ``jax.jvp`` or
``jax.vjp``: it is the independent reference the autodiff gradient is checked
against. ``tests/jax`` must not gain an ``__init__.py`` (it would shadow the real
``jax`` package); this module is imported through the ``tests`` entry on
``pythonpath`` as ``gradients.fd``.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np


def central_fd(f, x, h):
    """Return the central-difference gradient of ``f`` at ``x``.

    ``f`` maps a one-dimensional array of ``P`` entries to a scalar; the result
    has shape ``(P,)``. No autodiff is used anywhere in this function.
    """
    x = jnp.asarray(x)
    e = jnp.eye(x.size, dtype=x.dtype).reshape((x.size,) + x.shape) * h
    return jnp.stack([(f(x + e[i]) - f(x - e[i])) / (2 * h) for i in range(x.size)])


def assert_grad_close(g, g_fd, rtol):
    """Compare an autodiff gradient with a finite-difference gradient per component.

    The absolute tolerance follows guide section 5.2: ``rtol`` scaled by the
    largest magnitude of the finite-difference gradient.
    """
    g = np.asarray(g, dtype=np.float64).reshape(-1)
    g_fd = np.asarray(g_fd, dtype=np.float64).reshape(-1)
    np.testing.assert_allclose(g, g_fd, rtol=rtol, atol=rtol * float(np.abs(g_fd).max()))
