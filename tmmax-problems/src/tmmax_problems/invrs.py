"""Adapter with the shape of a challenge of invrs-gym (https://github.com/invrs-io/gym). Experimental; it does not import invrs-gym.

A challenge there has a ``component`` with ``init(key)`` and ``response(params)``, and ``loss(response)``, ``metrics(response, params, aux)``. Talk to the
maintainers before you rely on these names.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp

from .api import init_params, to_thickness
from .types import BenchmarkProblem

__all__ = ["Challenge", "Component", "challenge"]


@dataclass(frozen=True)
class Component:
    problem: BenchmarkProblem

    def init(self, key):
        return {"density": init_params(self.problem, key)}

    def response(self, params):
        p = self.problem
        return p.fn(p.template.with_thickness(to_thickness(p, params["density"])), p.data)


@dataclass(frozen=True)
class Challenge:
    component: Component

    def loss(self, response):
        return response[0]

    def distance_to_target(self, response):
        return jnp.maximum(response[0], 0)

    def metrics(self, response, params=None, aux=None):
        return dict(response[1])


def challenge(problem: BenchmarkProblem) -> Challenge:
    return Challenge(Component(problem))
