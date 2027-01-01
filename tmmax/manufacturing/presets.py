"""Error models for two common ways to stop a layer without optical feedback. The numbers are yours to measure."""

from __future__ import annotations

from .errors import AbsoluteNormal, Compose, MaterialScale, RateDrift, RelativeNormal

__all__ = ["quartz_crystal_errors", "time_monitoring_errors"]


def quartz_crystal_errors(*, tooling_sigma_rel, noise_sigma_m) -> Compose:
    """A quartz balance: one tooling error per material and run, plus reading noise in metres per layer."""
    return Compose((MaterialScale(tooling_sigma_rel), AbsoluteNormal(noise_sigma_m)))


def time_monitoring_errors(*, rate_sigma_rel, rate_drift_rho=0.0, shutter_delay_sigma_s=0.0, rate_m_per_s=0.0) -> Compose:
    """A timer: the rate drifts slowly, and the shutter adds ``delay * rate`` to every layer."""
    drift = RateDrift(rate_sigma_rel, rate_drift_rho) if rate_drift_rho else RelativeNormal(rate_sigma_rel)
    return Compose((drift, AbsoluteNormal(shutter_delay_sigma_s * rate_m_per_s)))
