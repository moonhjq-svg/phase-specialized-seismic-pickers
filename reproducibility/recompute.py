"""Recompute fixed operating-point estimates from Dev component counts."""
import argparse
import csv
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parent / "evidence"
METRICS = ("p_raw_20", "s_raw_20", "p_effective_20", "s_effective_20", "D_recall", "D_noise", "Q")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def interval(samples):
    lo, hi = np.quantile(samples[1:], (0.025, 0.975))
    return np.array([samples[0], lo, hi])


def recompute_dev():
    output = {}
    for domain in ("PNW", "CRLBD"):
        with np.load(HERE / "data" / f"{domain}_dev_component_counts.npz", allow_pickle=False) as archive:
            counts = archive["counts"]
            draws = archive["draws"]
            assert tuple(archive["metrics"]) == METRICS
        components = counts.shape[0]
        assert counts.shape == (components, 2, 6, 2, len(METRICS), 2)
        assert draws.shape == (2000, components)
        weights = np.vstack((np.ones(components, dtype=np.float64), draws))
        values = (weights @ counts.reshape(components, -1)).reshape((2001,)+counts.shape[1:])
        ratios = 100 * values[..., 0] / values[..., 1]
        diff = ratios[:, :, :, 1, :] - ratios[:, :, :, 0, :]
        for m, model in enumerate(("LDR", "LEQ")):
            for j, name in enumerate(METRICS):
                sample = diff[:, m, :, j]
                output[domain, model, name, 0, 0] = interval(sample.mean(axis=1))
                for idx in range(6):
                    output[domain, model, name, idx // 2 + 1, idx % 2 + 1] = interval(sample[:, idx])
    return output


def check_dev():
    estimates = recompute_dev()
    expected = {}
    for fname in ("summary.csv", "paired_runs.csv"):
        for r in rows(EVIDENCE / "source_tables/robustness" / fname):
            if r["level"] == "student" and r["metric"] in METRICS:
                key = (r["domain"], r["model"], r["metric"], int(r.get("subset", 0)), int(r.get("rng", 0)))
                expected[key] = [float(r[k]) for k in ("value", "lo95", "hi95")]
    assert estimates.keys() == expected.keys()
    for key in estimates:
        np.testing.assert_allclose(estimates[key], expected[key], atol=1e-10, rtol=0, err_msg=str(key))
    print(f"Dev: {len(estimates)} estimates and 95% component intervals match the archive.")
    return estimates


def check_regional():
    expected = {(r["domain"], r["model"], r["metric"]): float(r["value"])
                for r in rows(EVIDENCE / "repeat_frozen_recheck/summary.csv")
                if r["metric"] == r["target"].lower() + "_raw_20"}
    regional = {}
    for r in rows(EVIDENCE / "repeat_frozen_recheck/paired_runs.csv"):
        if r["metric"] == r["target"].lower() + "_raw_20":
            valid, repair, damage, hit, miss = map(
                lambda k: int(r[k]), ("reference_picks", "repairs", "damage", "both_hit", "both_miss"))
            assert valid == repair + damage + hit + miss
            np.testing.assert_allclose([100*(damage+hit)/valid, 100*(repair+hit)/valid],
                                      [float(r["joint"]), float(r["specialist"])], atol=1e-10, rtol=0)
            diff = 100 * (repair - damage) / valid
            np.testing.assert_allclose(diff, float(r["value"]), atol=1e-10, rtol=0)
            regional.setdefault((r["domain"], r["model"], r["metric"]), []).append(diff)
    assert regional.keys() == expected.keys() and all(len(x) == 6 for x in regional.values())
    for key, samples in regional.items():
        np.testing.assert_allclose(np.mean(samples), expected[key], atol=1e-10, rtol=0)
    print("Regional: 24 paired raw effects and four means recomputed from transition counts.")
    return regional


def check_regional_matched_noise():
    archive = EVIDENCE / "repeat_frozen_recheck"
    curves = {}
    for row in rows(archive / "matched_noise_curves.csv"):
        if row["in_common"] == "True":
            key = (row["domain"], row["model"], row["subset"], row["stream"], row["arm"])
            curves.setdefault(key, {})[float(row["noise_pct"])] = float(row["value"])

    contrasts = {}
    for row in rows(archive / "paired_runs.csv"):
        if row["metric"] != "matched_band":
            continue
        key = (row["domain"], row["model"], row["subset"], row["stream"])
        joint, specialist = (curves[(*key, arm)] for arm in ("joint", "specialist"))
        assert joint.keys() == specialist.keys()
        grid = np.array(sorted(joint))
        assert len(grid) >= 2 and np.allclose(np.diff(grid), 0.1, rtol=0, atol=1e-10)
        np.testing.assert_allclose(grid[[0, -1]], [float(row["band_lo"]), float(row["band_hi"])])
        means = [np.trapezoid([curve[x] for x in grid], grid) / (grid[-1] - grid[0])
                 for curve in (joint, specialist)]
        diff = means[1] - means[0]
        np.testing.assert_allclose([*means, diff],
                                   [float(row[x]) for x in ("joint", "specialist", "value")],
                                   atol=1e-10, rtol=0)
        contrasts.setdefault(key[:2], []).append(diff)

    expected = {(row["domain"], row["model"]): float(row["value"])
                for row in rows(archive / "summary.csv") if row["metric"] == "matched_band"}
    assert len(contrasts) == 4 and contrasts.keys() == expected.keys()
    for key, differences in contrasts.items():
        assert len(differences) == 6
        np.testing.assert_allclose(np.mean(differences), expected[key], atol=1e-10, rtol=0)
    print("Regional: 24 matched-noise point contrasts and four means recomputed from exported curves.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional path for the recomputed Dev estimates.")
    args = parser.parse_args()
    estimates = check_dev()
    check_regional()
    check_regional_matched_noise()
    if args.output:
        with args.output.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("domain", "model", "metric", "subset", "stream", "value", "lo95", "hi95"))
            writer.writerows((*key, *value) for key, value in estimates.items())


if __name__ == "__main__":
    main()
