"""A problem is data: a stack, limits for its thicknesses, and a loss of the spectrum."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, NamedTuple

import jax
from jax import Array

from tmmax import Stack


class ReferenceSolution(NamedTuple):
    kind: str  # "analytic" or "best_known"
    thickness: Any  # (N,) metres
    loss: float
    source: str


@partial(jax.tree_util.register_dataclass, data_fields=["template", "data", "lower", "upper"], meta_fields=["name", "fn", "eval_budget", "text"])
@dataclass(frozen=True, eq=False)
class BenchmarkProblem:
    """``fn(stack, data) -> (loss, details)`` is pure. ``template`` fixes materials and order; ``lower`` and ``upper`` are in metres."""

    name: str
    template: Stack
    fn: Callable
    data: Any
    lower: Array
    upper: Array
    eval_budget: int = 1000
    text: str = ""

    @property
    def n_params(self) -> int:
        return self.template.n_layers
