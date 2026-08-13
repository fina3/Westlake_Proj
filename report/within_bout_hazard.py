"""Within-bout termination hazard: P(bout ends at l | it reached l).

liu_figures' h_c bins by time from reunion - "does the agent leave more readily
later in the episode". The slide-57 manipulation acts on time spent in the
*current bout*, so reading it off that panel answers a different question and
would have scored the sweep on an axis the change cannot move. This is the
hazard on the axis the change acts on.

Also prints the gap-length distribution, which is what the k_s decay sweep
actually turned up: because contact_duration resets to zero on any gap, a
single step off the partner cell restores the undecayed rate, and the policies
found it. Under decay 71-82% of gaps are exactly one step against 4% in the
flat control, so the arms are not withdrawing - they are flickering. Any future
version of this manipulation wants the clock to recover over time apart rather
than reset, or the budget argument it rests on has a two-step workaround.

Bouts still in contact at the episode end are right-censored: they contribute
at-risk steps up to their length and no event.

    conda activate marl && python report/within_bout_hazard.py
"""
import glob
import json
import os

import numpy as np

RUNS = [
    ("control (flat)", "report/liu_panels_setpoint_seed_101"),
    ("K=25", "report/liu_panels_K_25"),
    ("K=50", "report/liu_panels_K_50"),
    ("K=100", "report/liu_panels_K_100"),
    ("K=100 @820", "report/liu_panels_K_100_ckpt820"),
]
CONDS = ["0d", "1d", "3d", "5d"]
MIN_RISK = 30


def bouts_from(contact):
    """(length, censored) for every contact bout in an episode trace."""
    out = []
    n = len(contact)
    i = 0
    while i < n:
        if contact[i]:
            j = i
            while j < n and contact[j]:
                j += 1
            out.append((j - i, j >= n))
            i = j
        else:
            i += 1
    return out


def hazard_by_duration(bouts, width=5, nbins=12):
    """events / at-risk steps per bin of within-bout elapsed time."""
    events = np.zeros(nbins)
    at_risk = np.zeros(nbins)
    for length, censored in bouts:
        for step in range(length):
            b = step // width
            if b >= nbins:
                break
            at_risk[b] += 1
        if not censored:
            b = (length - 1) // width
            if b < nbins:
                events[b] += 1
    centers = (np.arange(nbins) + 0.5) * width
    with np.errstate(divide="ignore", invalid="ignore"):
        h = np.where(at_risk >= MIN_RISK, events / at_risk, np.nan)
    return centers, h, at_risk


def slope_per_100(centers, h, at_risk):
    ok = np.isfinite(h)
    if ok.sum() < 3:
        return None, int(ok.sum())
    # Weighted by at-risk steps: a bin backed by 30 steps should not swing the
    # fit as hard as one backed by 3000.
    w = at_risk[ok]
    x, y = centers[ok], h[ok]
    xm = np.average(x, weights=w)
    ym = np.average(y, weights=w)
    slope = np.sum(w * (x - xm) * (y - ym)) / np.sum(w * (x - xm) ** 2)
    return slope * 100, int(ok.sum())


def run_lengths(trace, value):
    out, i, n = [], 0, len(trace)
    while i < n:
        if trace[i] == value:
            j = i
            while j < n and trace[j] == value:
                j += 1
            out.append(j - i)
            i = j
        else:
            i += 1
    return out


def bout_table(panel_dir):
    """Per condition: centers, hazard, at-risk steps, slope, bout stats.

    The importable form of the report below - report/tb_publish.py calls
    this so one command publishes the panels and these curves together.
    """
    z = np.load(os.path.join(panel_dir, "rollouts.npz"))
    out = {}
    for cond in CONDS:
        traces = z[f"contact_{cond.rstrip('d')}"].astype(bool)
        bouts = [b for ep in traces for b in bouts_from(ep)]
        centers, h, at_risk = hazard_by_duration(bouts)
        slope, nbins = slope_per_100(centers, h, at_risk)
        gaps = np.array([x for ep in traces.astype(int)
                         for x in run_lengths(ep, 0)])
        out[cond] = dict(
            centers=centers, hazard=h, at_risk=at_risk, slope=slope,
            n_bins=nbins, n_bouts=len(bouts),
            median_bout=float(np.median([b[0] for b in bouts])) if bouts else float("nan"),
            one_step_gap_frac=float((gaps == 1).mean()) if len(gaps) else float("nan"),
            median_gap=float(np.median(gaps)) if len(gaps) else float("nan"),
        )
    return out


def main():
    rows = {}
    for name, d in RUNS:
        path = os.path.join(d, "rollouts.npz")
        if not os.path.exists(path):
            continue
        z = np.load(path)
        rows[name] = {}
        for cond in CONDS:
            key = f"contact_{cond.rstrip('d')}"
            if key not in z:
                key = [k for k in z.files if k.startswith("contact_") and k.endswith(cond.rstrip("d"))][0]
            traces = z[key].astype(bool)
            bouts = [b for ep in traces for b in bouts_from(ep)]
            centers, h, at_risk = hazard_by_duration(bouts)
            s, nb = slope_per_100(centers, h, at_risk)
            rows[name][cond] = dict(
                slope=s, nbins=nb, nbouts=len(bouts),
                median_len=float(np.median([b[0] for b in bouts])),
                h=h, centers=centers, at_risk=at_risk,
            )

    print("WITHIN-BOUT termination hazard, slope per 100 steps")
    print("(positive = the longer the agent has been in contact, the likelier it leaves)")
    print("%-15s %9s %9s %9s %9s" % ("arm", *CONDS))
    for name in rows:
        cells = []
        for c in CONDS:
            s = rows[name][c]["slope"]
            cells.append("%9.3f" % s if s is not None else "      n/a")
        print("%-15s %s" % (name, " ".join(cells)))

    print()
    print("hazard at the first three bins (l = 2.5 / 7.5 / 12.5 steps), 5d condition")
    print("%-15s %8s %8s %8s   median bout  bouts" % ("arm", "l=2.5", "l=7.5", "l=12.5"))
    for name in rows:
        r = rows[name]["5d"]
        vals = [("%8.3f" % v if np.isfinite(v) else "     n/a") for v in r["h"][:3]]
        print("%-15s %s   %10.1f  %5d" % (name, " ".join(vals), r["median_len"], r["nbouts"]))


    print()
    print("5d gaps between bouts - a one-step gap fully resets the satiation clock")
    print("%-15s %8s %8s %8s %8s %11s"
          % ("arm", "gap=1", "gap=2", "gap 3-5", "gap>5", "median gap"))
    for name, d in RUNS:
        path = os.path.join(d, "rollouts.npz")
        if not os.path.exists(path):
            continue
        traces = np.load(path)["contact_5"].astype(int)
        g = np.array([x for ep in traces for x in run_lengths(ep, 0)])
        print("%-15s %7.1f%% %7.1f%% %7.1f%% %7.1f%% %11.0f"
              % (name, 100 * (g == 1).mean(), 100 * (g == 2).mean(),
                 100 * ((g >= 3) & (g <= 5)).mean(), 100 * (g > 5).mean(),
                 np.median(g)))


if __name__ == "__main__":
    main()
