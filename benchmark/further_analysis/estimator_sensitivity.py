# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.4.2", "pandas==2.3.3", "scipy==1.18.1", "openpyxl==3.1.5"]
# ///
"""
Stern-Volmer estimator sensitivity: the benchmark with the final fit of every pair by OLS
(default; main results), Theil-Sen, or the lower MAE of the two.

Reads   ../../data/experimental_data_processed/stern_volmer_intensities.csv
        ../../data/experimental_data_processed/stern_volmer_fits.csv   (OLS check)
        the inputs of ../../data/build_exp_dataset.py and build_exp_dataset_ent.py
        results/quencher_classes/quencher_classes.csv                    (quencher_classes.py)
Writes  results/estimator_sensitivity/pairs.csv     every measured pair: K_SV, intercept,
                                                    r2 and quenches by OLS and Theil-Sen,
                                                    the estimator of the lower MAE
        results/estimator_sensitivity/summary.csv   per estimator and quencher class:
                                                    scored pairs, label changes against OLS,
                                                    accuracy and MCC of the five shown criteria

    uv run benchmark/further_analysis/estimator_sensitivity.py

Points per pair from stern_volmer_fits.analyse (identical for all estimators). Estimators
on these points:
ols         OLS with a free intercept: the default, as in stern_volmer_fits.py
theil_sen   Theil-Sen line with its intercept; r2 = 1 - SS_res / SS_tot of that line
lower_mae   theil_sen where its MAE is lower than that of ols, else ols
Labels from stern_volmer_fits.rung; then build_exp_dataset.py, build_exp_dataset_ent.py
(redox filter), pairs.py (exclusions) and metrics_extended.py (criteria, classes).
theil_sen and lower_mae are sensitivity runs only.
"""

import contextlib
import csv
import io
import shutil
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent.parent / "data"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(DATA))
sys.path.insert(0, str(DATA / "experimental_data_scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import build_exp_dataset  # noqa: E402
import build_exp_dataset_ent  # noqa: E402
import metrics_extended as mx  # noqa: E402
import pairs  # noqa: E402
import scoring  # noqa: E402
import stern_volmer_fits as svf  # noqa: E402

RESULTS = HERE / "results" / "estimator_sensitivity"

DEFAULT = "ols"
ESTIMATORS = {
    "ols": "OLS (default; main results)",
    "theil_sen": "Theil-Sen (sensitivity)",
    "lower_mae": "lower MAE of OLS and Theil-Sen (sensitivity)",
}


def theil_sen_fit(x, y):
    """Slope, intercept, r2 and MAE of the Theil-Sen line."""
    slope, intercept = svf.theil_sen(x, y)
    residuals = y - (slope * x + intercept)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - float((residuals ** 2).sum()) / ss_tot if ss_tot else float("nan")
    return slope, intercept, r2, svf.mae(residuals)


def fit_pairs():
    """One row per measured pair with the OLS and Theil-Sen fits and their labels."""
    points = defaultdict(list)
    for row in csv.DictReader(svf.IN.open(encoding="utf-8")):
        points[(int(row["pc_new_id"]), int(row["quencher_id"]))].append((
            float(row["quencher_conc_M"]),
            float(row["intensity_au"]) if row["intensity_au"] else float("nan"),
        ))
    rows = []
    for pc_id, q_id in sorted(points):
        p = sorted(points[(pc_id, q_id)])
        chosen, _, conc, ratio = svf.analyse([c for c, _ in p], [i for _, i in p])
        x, y = conc[chosen], ratio[chosen]
        k_ols, b_ols, pred, r2_ols = svf.ols(x, y)
        k_ts, b_ts, r2_ts, mae_ts = theil_sen_fit(x, y)
        lower = "theil_sen" if mae_ts < svf.mae(y - pred) else "ols"
        q_ols, q_ts = int(bool(svf.rung(k_ols, r2_ols))), int(bool(svf.rung(k_ts, r2_ts)))
        rows.append({
            "pc_new_id": pc_id, "quencher_id": q_id,
            "K_SV_ols / M-1": svf.sig(k_ols), "intercept_ols": svf.sig(b_ols),
            "r2_ols": svf.sig(r2_ols), "quenches_ols": q_ols,
            "K_SV_theil_sen / M-1": svf.sig(k_ts), "intercept_theil_sen": svf.sig(b_ts),
            "r2_theil_sen": svf.sig(r2_ts), "quenches_theil_sen": q_ts,
            "lower_mae_estimator": lower,
            "quenches_lower_mae": q_ts if lower == "theil_sen" else q_ols,
        })
    return pd.DataFrame(rows)


def check_default(table):
    """The OLS column must equal stern_volmer_fits.csv."""
    fits = pd.read_csv(svf.OUT)
    merged = table.merge(fits, on=["pc_new_id", "quencher_id"], validate="one_to_one")
    if len(merged) != len(fits) or not (
            (merged["quenches_ols"] == merged["quenches"]).all()
            and (merged["K_SV_ols / M-1"] == merged["K_SV"]).all()):
        raise ValueError("OLS fits differ from stern_volmer_fits.csv")


def labelled_fits(table, estimator):
    """K_SV and quenches of one estimator, in the columns build_exp_dataset.py reads."""
    lower = table["lower_mae_estimator"]
    source = {"ols": np.full(len(table), "ols"), "theil_sen": np.full(len(table), "theil_sen"),
              "lower_mae": lower.to_numpy()}[estimator]
    k_sv = np.where(source == "theil_sen", table["K_SV_theil_sen / M-1"], table["K_SV_ols / M-1"])
    return pd.DataFrame({"pc_new_id": table["pc_new_id"], "quencher_id": table["quencher_id"],
                         "K_SV": k_sv, "quenches": table[f"quenches_{estimator}"]})


@contextlib.contextmanager
def pipeline_in(tmp):
    """build_exp_dataset, build_exp_dataset_ent and pairs.load redirected to tmp."""
    for name in ("photocatalyst_properties_exp.xlsx", "quencher_properties_exp.xlsx"):
        shutil.copy(build_exp_dataset.EXPERIMENTAL / name, tmp / name)
    saved = [(build_exp_dataset, "EXPERIMENTAL"), (build_exp_dataset, "OUT_CSV"),
             (build_exp_dataset, "OUT_XLSX"), (build_exp_dataset_ent, "EXP_DATASET"),
             (build_exp_dataset_ent, "OUT_CSV"), (build_exp_dataset_ent, "OUT_XLSX"),
             (pairs, "DATASET")]
    saved = [(module, name, getattr(module, name)) for module, name in saved]
    build_exp_dataset.EXPERIMENTAL = tmp
    build_exp_dataset.OUT_CSV = tmp / "exp_dataset.csv"
    build_exp_dataset.OUT_XLSX = tmp / "exp_dataset.xlsx"
    build_exp_dataset_ent.EXP_DATASET = build_exp_dataset.OUT_CSV
    build_exp_dataset_ent.OUT_CSV = tmp / "exp_dataset_ent.csv"
    build_exp_dataset_ent.OUT_XLSX = tmp / "exp_dataset_ent.xlsx"
    pairs.DATASET = build_exp_dataset_ent.OUT_CSV
    try:
        yield
    finally:
        for module, name, value in saved:
            setattr(module, name, value)


def scored_metrics(fits, tmp):
    """Accuracy and MCC of the shown criteria on the scored pairs of one set of labels."""
    fits.to_csv(tmp / "stern_volmer_fits.csv", index=False)
    with contextlib.redirect_stdout(io.StringIO()):
        build_exp_dataset.main()
        build_exp_dataset_ent.main()
    df, classes, crits = mx.load()
    crits = [c for c in crits if c.role == mx.ROLE_SHOWN]
    y = df[pairs.QUENCHES].to_numpy(bool)
    groups = {"all": np.ones(len(df), bool)}
    groups |= {g: np.isin(classes, members) for g, members in mx.CLASS_GROUPS.items()}
    rows = []
    for group, inside in groups.items():
        for c in crits:
            m = scoring.metrics(y[inside], c.prediction[inside])
            rows.append({"quencher_class": group, "n": m["n"], "n_quench": int(y[inside].sum()),
                         "n_no_quench": int((~y[inside]).sum()), "criterion": c.key,
                         "source": c.source, "accuracy": m["accuracy"], "MCC": m["MCC"]})
    return pd.DataFrame(rows)


def main():
    table = fit_pairs()
    check_default(table)
    summaries = []
    with tempfile.TemporaryDirectory() as tmp, pipeline_in(Path(tmp)):
        for estimator, label in ESTIMATORS.items():
            changes = int((table[f"quenches_{estimator}"] != table["quenches_ols"]).sum())
            s = scored_metrics(labelled_fits(table, estimator), Path(tmp))
            s.insert(0, "label_changes_vs_ols", changes)
            s.insert(0, "default", estimator == DEFAULT)
            s.insert(0, "estimator_label", label)
            s.insert(0, "estimator", estimator)
            summaries.append(s)
    summary = scoring.rounded(pd.concat(summaries, ignore_index=True))

    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / "pairs.csv", index=False, lineterminator="\n")
    summary.to_csv(RESULTS / "summary.csv", index=False, lineterminator="\n")

    shown = summary[summary.quencher_class == "all"]
    print(shown.pivot_table(index=["criterion", "source"], columns="estimator",
                            values=["accuracy", "MCC"]).to_string())
    print(shown.drop_duplicates("estimator")[["estimator", "n", "n_quench", "n_no_quench",
                                              "label_changes_vs_ols"]].to_string(index=False))
    print(f"\n{len(table)} pairs -> {RESULTS.relative_to(pairs.HERE.parent)}")


if __name__ == "__main__":
    main()
