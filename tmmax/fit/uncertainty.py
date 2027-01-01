"""How sure is the fit? Tables, warnings and a printed report (host side)."""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from ..optim import confidence_interval, covariance, ravel, status_name
from .model import residual
from .types import FitResult

__all__ = ["FitIssue", "ParamRow", "diagnose", "format_report", "parameter_table", "top_correlations"]


class ParamRow(NamedTuple):
    """One line of the parameter table, in physical units."""

    name: str
    value: float
    stderr: float
    ci_low: float
    ci_high: float
    rel_err: float
    fixed: bool


class FitIssue(NamedTuple):
    """One warning about a fit."""

    kind: str  # high_correlation, rank_deficient, ill_conditioned, at_bound, large_rel_error, not_converged
    names: tuple[str, ...]
    value: float
    message: str


def _residual_fn(result):
    from .problems import JointProblem, joint_residual

    return joint_residual if isinstance(result.problem, JointProblem) else residual


def _with_sigma(result, absolute_sigma):
    if absolute_sigma is None:
        return result.cov
    return covariance(_residual_fn(result), result.opt.params, result.problem, space=result.space, absolute_sigma=absolute_sigma)


def parameter_table(result: FitResult, *, level: float = 0.90, absolute_sigma: bool | None = None) -> tuple[ParamRow, ...]:
    """Value, standard error and confidence interval of every parameter element.

    ``absolute_sigma=None`` keeps the choice made in the fit.
    """
    cov = _with_sigma(result, absolute_sigma)
    x = ravel(result.space, result.opt.params)
    lo, hi = confidence_interval(x, cov, level)
    rows = zip(result.names, *(np.asarray(v, float) for v in (x, cov.se_x, lo, hi)), result.space.group)
    return tuple(
        ParamRow(name, float(v), float(se), float(a), float(b), float(se / abs(v)) if v else np.inf, group < 0) for name, v, se, a, b, group in rows
    )


def top_correlations(result: FitResult, *, n: int = 5) -> tuple[tuple[str, str, float], ...]:
    """The ``n`` strongest correlations between different parameters. Linked elements are skipped."""
    corr, group = np.asarray(result.cov.corr_x), result.space.group
    pairs = [
        (result.names[i], result.names[j], float(corr[i, j]))
        for i in range(len(group))
        for j in range(i)
        if group[i] != group[j] and min(group[i], group[j]) >= 0
    ]
    return tuple(sorted(pairs, key=lambda p: -abs(p[2]))[:n])


def diagnose(result: FitResult, *, corr_max: float = 0.95, cond_max: float | None = None, rel_err_max: float = 1.0) -> tuple[FitIssue, ...]:
    """Reasons not to trust a fit. An empty tuple is good news, not a proof."""
    issues, cov, space = [], result.cov, result.space
    if not bool(result.opt.converged):
        status = status_name(result.opt.status)
        issues.append(FitIssue("not_converged", (), float(result.opt.n_steps), f"the solver stopped with status {status}"))
    rank = int(cov.rank)
    if rank < space.n_free:
        issues.append(FitIssue("rank_deficient", (), rank, f"the data fix only {rank} of {space.n_free} parameters"))
    limit = 0.1 / float(jnp.finfo(cov.cov_u.dtype).eps) ** 0.5 if cond_max is None else cond_max
    if rank == space.n_free and float(cov.cond) > limit:
        issues.append(FitIssue("ill_conditioned", (), float(cov.cond), f"condition number {float(cov.cond):.1e}"))
    for a, b, rho in top_correlations(result, n=len(result.names) ** 2):
        if abs(rho) >= corr_max:
            issues.append(FitIssue("high_correlation", (a, b), rho, f"{a} and {b} do the same job (correlation {rho:+.3f})"))
    x = np.asarray(ravel(space, result.opt.params), float)
    lower, upper = np.asarray(space.lower, float), np.asarray(space.upper, float)
    for row, value, g in zip(parameter_table(result), x, space.group):
        if g < 0:
            continue
        near = 1e-6 * max(abs(value), float(space.scale[g]))
        kind = space.kind[g]  # 0 none, 1 sigmoid, 2 softplus above lower, 3 softplus below upper, 4 box
        if (kind in (1, 2, 4) and value - lower[g] <= near) or (kind in (1, 3, 4) and upper[g] - value <= near):
            issues.append(FitIssue("at_bound", (row.name,), value, f"{row.name} sits on its bound"))
        elif row.rel_err > rel_err_max:
            issues.append(FitIssue("large_rel_error", (row.name,), row.rel_err, f"{row.name} is uncertain by {row.rel_err:.0%}"))
    return tuple(issues)


def format_report(result: FitResult, *, level: float = 0.90) -> str:
    """A text report for ``print``."""
    rows = parameter_table(result, level=level)
    width = max(9, *(len(r.name) for r in rows))
    lines = [
        f"{status_name(result.opt.status)} after {int(result.opt.n_steps)} steps, chi2/dof = {float(result.cov.s2):.4g}, dof = {int(result.cov.dof)}",
        f"{'parameter':<{width}}  {'value':>13}  {'std. error':>11}  {f'{level:.0%} interval':>28}",
    ]
    for r in rows:
        interval = "fixed" if r.fixed else f"[{r.ci_low:.6g}, {r.ci_high:.6g}]"
        lines.append(f"{r.name:<{width}}  {r.value:>13.6g}  {r.stderr:>11.2g}  {interval:>28}")
    lines += [f"corr({a}, {b}) = {rho:+.3f}" for a, b, rho in top_correlations(result, n=3)]
    lines += [f"WARNING {issue.kind}: {issue.message}" for issue in diagnose(result)]
    return "\n".join(lines)
