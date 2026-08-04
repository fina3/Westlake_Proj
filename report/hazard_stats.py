"""Estimators shared by the hazard figures.

Moved out of liu_figures.py so the pooled cross-seed figure uses the same
interval and the same fits as the per-seed panels, rather than a second
implementation that could drift from it. liu_figures.py re-exports these, so
its own callers are unaffected.

Pure numpy/scipy on purpose: liu_figures.py imports ray and rllib at module
level to restore a policy, and a script that only reads summary.json should not
have to pay for that.
"""

import numpy as np


def wilson_ci(k, n, z=1.96):
    """95% Wilson score interval for a binomial proportion.

    Wilson rather than the normal approximation used elsewhere in this file:
    the early bins carry very few at-risk steps - a 5d agent is in contact
    almost continuously right after reunion, so its *initiation* risk set is
    nearly empty there - and a normal interval on p ~ 0 runs outside [0, 1].
    """
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def fit_decay(t, h, n, min_risk):
    """Fit h(t) = C + A exp(-t / tau) by risk-weighted least squares.

    Weighted by sqrt(risk-set size): a bin estimated from 1500 at-risk steps
    should not be outvoted by one estimated from 20. Bins below min_risk are
    dropped outright rather than downweighted - at that count the estimate is
    noise, and it sits at the start of the episode where it would otherwise
    dominate the decay constant.
    """
    ok = (n >= min_risk) & np.isfinite(h)
    if ok.sum() < 4:
        return None
    t_ok, h_ok, w = t[ok], h[ok], np.sqrt(n[ok])

    def model(x, amp, tau, floor):
        return floor + amp * np.exp(-x / tau)

    span = float(t_ok.max() - t_ok.min()) or 1.0
    try:
        from scipy.optimize import curve_fit

        popt, _ = curve_fit(
            model,
            t_ok,
            h_ok,
            p0=[h_ok[0] - h_ok[-1], span / 3.0, h_ok[-1]],
            sigma=1.0 / w,
            bounds=([-1.0, 1.0, 0.0], [1.0, 10.0 * span, 1.0]),
            maxfev=20000,
        )
    except Exception:  # pragma: no cover - scipy-free or degenerate fit
        return None

    amp, tau, floor = (float(v) for v in popt)
    resid = h_ok - model(t_ok, amp, tau, floor)
    ss_res = float(np.sum(w * resid**2))
    ss_tot = float(np.sum(w * (h_ok - np.average(h_ok, weights=w)) ** 2))
    return {
        "amp": amp,
        "tau": tau,
        "floor": floor,
        "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan,
        "n_bins_used": int(ok.sum()),
        # Drawn range, so the curve is never extrapolated past the bins that
        # constrained it: tau here is ~10 steps, and back-extrapolating such a
        # fit to t=0 puts the curve near 1.0 on no evidence at all.
        "t_min": float(t_ok.min()),
        "t_max": float(t_ok.max()),
    }


def fit_line(t, h, n, min_risk):
    """Risk-weighted straight-line fit; slope reported per 100 steps."""
    ok = (n >= min_risk) & np.isfinite(h)
    if ok.sum() < 3:
        return None
    w = np.sqrt(n[ok])
    slope, intercept = np.polyfit(t[ok], h[ok], 1, w=w)
    return {
        "slope_per_100": float(slope) * 100.0,
        "intercept": float(intercept),
        "n_bins_used": int(ok.sum()),
        "t_min": float(t[ok].min()),
        "t_max": float(t[ok].max()),
    }
