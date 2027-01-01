"""Small pure-JAX models with known answers. No tmmax physics."""

import jax.numpy as jnp
import numpy as np

# NIST StRD nonlinear regression, https://www.itl.nist.gov/div898/strd/nls/nls_main.shtml
MISRA1A = {
    "y": np.array([10.07, 14.73, 17.94, 23.93, 29.61, 35.18, 40.02, 44.82, 50.76, 55.05, 61.01, 66.40, 75.47, 81.78]),
    "x": np.array([77.6, 114.9, 141.1, 190.8, 239.9, 289.0, 332.8, 378.4, 434.8, 477.3, 536.8, 593.1, 689.1, 760.0]),
    "certified": np.array([2.3894212918e02, 5.5015643181e-04]),
    "rss": 1.2455138894e-01,
    "starts": ([500.0, 1e-4], [250.0, 5e-4]),
}
THURBER = {
    "y": np.array(
        [
            80.574,
            84.248,
            87.264,
            87.195,
            89.076,
            89.608,
            89.868,
            90.101,
            92.405,
            95.854,
            100.696,
            101.060,
            401.672,
            390.724,
            567.534,
            635.316,
            733.054,
            759.087,
            894.206,
            990.785,
            1090.109,
            1080.914,
            1122.643,
            1178.351,
            1260.531,
            1273.514,
            1288.339,
            1327.543,
            1353.863,
            1414.509,
            1425.208,
            1421.384,
            1442.962,
            1464.350,
            1468.705,
            1447.894,
            1457.628,
        ]
    ),
    "x": np.array(
        [
            -3.067,
            -2.981,
            -2.921,
            -2.912,
            -2.840,
            -2.797,
            -2.702,
            -2.699,
            -2.633,
            -2.481,
            -2.363,
            -2.322,
            -1.501,
            -1.460,
            -1.274,
            -1.212,
            -1.100,
            -1.046,
            -0.915,
            -0.714,
            -0.566,
            -0.545,
            -0.400,
            -0.309,
            -0.109,
            -0.103,
            0.010,
            0.119,
            0.377,
            0.790,
            0.963,
            1.006,
            1.115,
            1.572,
            1.841,
            2.047,
            2.200,
        ]
    ),
    "certified": np.array([1.2881396800e03, 1.4910792535e03, 5.8323836877e02, 7.5416644291e01, 9.6629502864e-01, 3.9797285797e-01, 4.9727297349e-02]),
    "rss": 5.6427082397e03,
    "starts": ([1000.0, 1000, 400, 40, 0.7, 0.3, 0.03], [1300.0, 1500, 500, 75, 1, 0.4, 0.05]),
}


def misra1a(b, data):
    return b[0] * (1 - jnp.exp(-b[1] * data["x"])) - data["y"]


def thurber(b, data):
    x = data["x"]
    return (b[0] + x * (b[1] + x * (b[2] + x * b[3]))) / (1 + x * (b[4] + x * (b[5] + x * b[6]))) - data["y"]


def film_T(p, wl):
    """Transmittance of one film (Cauchy n, constant k) on glass by the Airy formula. ``p``: d in metres, a, b, k."""
    n = p["a"] + p["b"] / (wl * 1e6) ** 2 + 1j * p["k"]
    r1, r2, t1, t2 = (1 - n) / (1 + n), (n - 1.52) / (n + 1.52), 2 / (1 + n), 2 * n / (n + 1.52)
    e = jnp.exp(2j * jnp.pi / wl * n * p["d"])
    t = t1 * t2 * e / (1 + r1 * r2 * e * e)
    return 1.52 * (t.real**2 + t.imag**2)


def film_residual(p, data):
    return (film_T(p, data["wl"]) - data["T"]) / data["sigma"]


TRUE_FILM = {"d": 300e-9, "a": 2.0, "b": 0.03, "k": 0.005}


def film_data(noise=0.0, seed=0, true=None, n=121):
    wl = np.linspace(400e-9, 1000e-9, n)
    T = np.asarray(film_T({**TRUE_FILM, **(true or {})}, wl))
    T = T + noise * np.random.default_rng(seed).normal(size=n)
    return {"wl": jnp.asarray(wl), "T": jnp.asarray(T), "sigma": noise or 1.0}
