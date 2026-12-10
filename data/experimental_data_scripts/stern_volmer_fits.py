# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2"]
# ///
"""
Well intensities -> one Stern-Volmer fit per photocatalyst/quencher pair.

Reads   ../experimental_data_processed/stern_volmer_intensities.csv
Writes  ../experimental_data_processed/stern_volmer_fits.csv

    uv run data/experimental_data_scripts/stern_volmer_fits.py

I0/I against [Q] per pair, wells with every read at the detector rail left out.

Points: all if the all-points OLS fit has a negative slope or r2 > 0.995, or if there are
fewer than 3 points. Otherwise the range of the first n points (n >= 3) with the highest
score sqrt(n) / (1 + MAE)^4: n counts every point of the range, and the MAE is that of an
OLS fit to the range without its point furthest from the Theil-Sen line through I0/I = 1
at [Q] = 0 (ranges of 4 or more points). That point is also dropped from the chosen points
if removing it lowers the MAE of the Theil-Sen line by more than 20 %, unless it is the
[Q] = 0 point.

Final fit: OLS with a free intercept on the chosen points (`fit_method` "linear"). OLS is
the only and default estimator of the pipeline and gives all labels and numbers of the
paper.

`quenches` = 1 if the fit clears any rung: K_SV > 50 at r2 > 0.75, > 20 at 0.80, > 10 at
0.90, > 0 at 0.99. `rung` gives the rung.
"""

import csv
import itertools
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

IN = Path(__file__).resolve().parent.parent / "experimental_data_processed" / "stern_volmer_intensities.csv"
OUT = Path(__file__).resolve().parent.parent / "experimental_data_processed" / "stern_volmer_fits.csv"

MIN_POINTS_FOR_FIT = 3
R2_NO_QUENCHING = 0.50        # all-points r2 below this: no quenching trend
R2_GOOD_CORRELATION = 0.995   # all-points r2 above this: no range scan
OUTLIER_IMPROVEMENT = 0.20    # an outlier must cut the MAE by this fraction to qualify

# (K_SV above, r2 above); any one rung is enough. Checked from the highest K_SV down.
LABEL_RUNGS = [(50.0, 0.75), (20.0, 0.80), (10.0, 0.90), (0.0, 0.99)]

SIGFIGS = 6

EPS = np.finfo(np.double).eps

COLUMNS = [
    "pc_new_id", "quencher_id", "K_SV", "intercept", "r2", "num_points", "n_measured",
    "K_SV_all_points", "r2_all_points",
    "quenches", "rung", "fit_method", "confidence", "note",
]


def sig(x, n=SIGFIGS):
    if x is None or not np.isfinite(x):
        return ""
    return 0.0 if x == 0 else float(f"{float(x):.{n}g}")


def mae(residuals):
    return float(np.mean(np.abs(np.asarray(residuals))))


def score_fn(residuals, n_points):
    """Range score sqrt(n) / (1 + MAE)^4."""
    return n_points ** 0.5 / (1.0 + mae(residuals)) ** 4


# --- estimators -------------------------------------------------------------

def ols(x, y):
    """Ordinary least squares with a free intercept. Returns slope, intercept, pred, r2."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    dx, dy = x - x.mean(), y - y.mean()
    sxx = float(dx @ dx)
    slope = float(dx @ dy) / sxx
    intercept = float(y.mean() - slope * x.mean())
    pred = slope * x + intercept
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float((dy ** 2).sum())
    return slope, intercept, pred, (1 - ss_res / ss_tot if ss_tot else float("nan"))


def _weiszfeld_step(X, x_old):
    diff = X - x_old
    diff_norm = np.sqrt(np.sum(diff ** 2, axis=1))
    mask = diff_norm >= EPS
    x_old_is_a_point = int(mask.sum() < X.shape[0])
    diff = diff[mask]
    diff_norm = diff_norm[mask][:, np.newaxis]
    quotient_norm = float(np.linalg.norm(np.sum(diff / diff_norm, axis=0)))
    if quotient_norm > EPS:
        direction = np.sum(X[mask, :] / diff_norm, axis=0) / np.sum(1 / diff_norm, axis=0)
    else:
        direction = 1.0
        quotient_norm = 1.0
    return (max(0.0, 1.0 - x_old_is_a_point / quotient_norm) * direction
            + min(1.0, x_old_is_a_point / quotient_norm) * x_old)


def spatial_median(X, max_iter=300, tol=1.0e-3):
    """Geometric median by the modified Weiszfeld iteration."""
    if X.shape[1] == 1:
        return np.median(X.ravel(), keepdims=True)
    tol **= 2
    old = np.mean(X, axis=0)
    for _ in range(max_iter):
        new = _weiszfeld_step(X, old)
        if np.sum((old - new) ** 2) < tol:
            return new
        old = new
    return old


def theil_sen(x, y):
    """Robust line: spatial median of the exact lines through every pair of points."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    rows = []
    for i, j in itertools.combinations(range(x.size), 2):
        A = np.array([[1.0, x[i]], [1.0, x[j]]])
        rows.append(np.linalg.lstsq(A, np.array([y[i], y[j]]), rcond=None)[0])
    med = spatial_median(np.asarray(rows))
    return float(med[1]), float(med[0])          # slope, intercept


# --- the analysis -----------------------------------------------------------

def exclude_outlier_theil_sen(x, y, min_datapoints, improvement_threshold):
    """The points without the one furthest from the Theil-Sen line through y = 1 at x = 0,
    and its index if dropping it lowers that line's MAE by more than improvement_threshold
    (else None). Ranges of min_datapoints points or fewer are returned whole."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = x.size
    if n <= min_datapoints:
        return x, y, None

    slope, _ = theil_sen(x, y - 1.0)     # slope of the Theil-Sen fit to I0/I - 1
    residuals = y - (slope * x + 1.0)
    base = mae(residuals)
    worst = int(np.argmax(np.abs(residuals)))
    mask = np.ones(n, dtype=bool)
    mask[worst] = False
    qualified = worst if mae(residuals[mask]) < (1.0 - improvement_threshold) * base else None
    return x[mask], y[mask], qualified


def rung(k_sv, r2):
    """The first rung of LABEL_RUNGS this fit clears, or "" for none."""
    if not (np.isfinite(k_sv) and np.isfinite(r2)):
        return ""
    for k_min, r2_min in LABEL_RUNGS:
        if k_sv > k_min and r2 > r2_min:
            return f"K_SV > {k_min:g} and r2 > {r2_min:g}"
    return ""


def analyse(conc, intensity):
    """Returns the indices used, a note, and the concentration / I0-over-I arrays."""
    conc = np.asarray(conc, float)
    intensity = np.asarray(intensity, float)

    keep = ~np.isnan(intensity)          # wells where every read hit the detector rail
    conc, intensity = conc[keep], intensity[keep]
    ratio = intensity[0] / intensity
    indices = np.arange(conc.size)
    note = "range scanned"

    if conc.size >= MIN_POINTS_FOR_FIT:
        slope, _, _, r2 = ols(conc, ratio)
        r = np.sign(slope) * np.sqrt(max(r2, 0.0))
        if slope < 0:
            return indices, "negative initial slope", conc, ratio
        if round(r ** 2, 4) > R2_GOOD_CORRELATION:
            return indices, "perfect measurement, no range scan", conc, ratio
        if round(r, 4) ** 2 < R2_NO_QUENCHING:
            note = "scanned despite a low all-points r2"

    best_score = 0.0
    chosen = indices
    for end in range(MIN_POINTS_FOR_FIT, conc.size + 1):
        x, y = conc[:end], ratio[:end]
        x_used, y_used, outlier = exclude_outlier_theil_sen(
            x, y, MIN_POINTS_FOR_FIT, OUTLIER_IMPROVEMENT)
        _, _, pred, _ = ols(x_used, y_used)

        # n = full range length; MAE of the OLS fit without the Theil-Sen outlier candidate
        score = score_fn(y_used - pred, len(x))
        if score > best_score:
            best_score = score
            chosen = indices[:end]
            # index 0 is falsy, so the [Q] = 0 point is always kept
            if outlier:
                chosen = np.delete(chosen, outlier)

    return chosen, note, conc, ratio


def confidence(k_sv, r2, intercept, n_used, n_total, quenching):
    """Qualitative fit confidence from intercept, r2, and the fraction of points used."""
    if not all(np.isfinite(v) for v in (k_sv, r2, intercept)):
        return "unknown"
    if intercept < 0.5 or intercept > 1.5:
        return "low"
    n_good = 4 / 6 * n_total
    if quenching:
        if n_used >= n_good:
            if not (0.8 <= intercept <= 1.2):
                return "medium"
            return "very high" if r2 >= 0.99 else "high" if r2 >= 0.97 else "medium"
        if 0.8 <= intercept <= 1.2:
            return "high" if r2 >= 0.99 else "medium"
        return "low"
    if k_sv > 100:
        return "low"
    return "medium" if 25 < k_sv < 100 else "high"


def main():
    if not IN.exists():
        sys.exit(f"{IN.name} not found; run stern_volmer_intensities.py first")

    pairs = defaultdict(list)
    for row in csv.DictReader(IN.open(encoding="utf-8")):
        pairs[(int(row["pc_new_id"]), int(row["quencher_id"]))].append((
            float(row["quencher_conc_M"]),
            float(row["intensity_au"]) if row["intensity_au"] else float("nan"),
        ))

    rows = []
    for pc_id, q_id in sorted(pairs):
        points = sorted(pairs[(pc_id, q_id)])
        chosen, note, conc, ratio = analyse([c for c, _ in points], [i for _, i in points])
        slope, intercept, _, r2 = ols(conc[chosen], ratio[chosen])

        # all-points fit
        slope_all, _, _, r2_all = ols(conc, ratio)
        carried = rung(slope, r2)
        quenching = bool(carried)
        rows.append({
            "pc_new_id": pc_id,
            "quencher_id": q_id,
            "K_SV": sig(slope),
            "intercept": sig(intercept),
            "r2": sig(r2),
            "num_points": len(chosen),
            "n_measured": int(conc.size),
            "K_SV_all_points": sig(slope_all),
            "r2_all_points": sig(r2_all),
            "quenches": int(bool(carried)),
            "rung": carried,
            "fit_method": "linear",
            "confidence": confidence(slope, r2, intercept, len(chosen), int(conc.size), quenching),
            "note": note,
        })

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    label = sum(1 for r in rows if r["quenches"])
    print(f"{len(rows)} pairs -> {OUT.name}")
    print(f"  quenches: {label} yes, {len(rows) - label} no")
    rungs = defaultdict(int)
    for r in rows:
        if r["rung"]:
            rungs[r["rung"]] += 1
    for k_min, r2_min in LABEL_RUNGS:
        name = f"K_SV > {k_min:g} and r2 > {r2_min:g}"
        print(f"    {rungs[name]:5d}  {name}")
    counts = defaultdict(int)
    for r in rows:
        counts[r["note"]] += 1
    for note, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"    {n:5d}  {note}")


if __name__ == "__main__":
    main()
