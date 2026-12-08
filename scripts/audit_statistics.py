"""Subject bootstrap and paired colour comparisons using existing files only."""
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

OUT = ROOT / "results/audit_20261207"


def main():
    model_subjects = {}
    for cfg in ("unet_raw", "unet_prep", "attunet_raw", "attunet_prep", "resunet34_raw"):
        runs = [pd.read_csv(ROOT / f"runs/{cfg}/seed{s}/test_per_image.csv").set_index("stem").miou_fg for s in (0, 1)]
        per_image = pd.concat(runs, axis=1).mean(axis=1)
        model_subjects[cfg] = per_image.groupby(per_image.index.str.split("_").str[0]).mean()
    subjects = pd.DataFrame(model_subjects)
    rng = np.random.default_rng(37); draws = rng.integers(0, len(subjects), (2000, len(subjects)))
    boot = subjects.to_numpy()[draws].mean(1)
    result = {"protocol": "2000 subject bootstrap draws, fixed seeds 0/1 averaged per image, then equal subject weighting. Conditional on these trained models, not a seed-population confidence interval.",
              "subjects": len(subjects), "models": {}}
    for i, name in enumerate(subjects.columns):
        result["models"][name] = {"subject_macro_miou": float(subjects[name].mean()), "percentile_95_interval": np.quantile(boot[:, i], [.025, .975]).tolist()}
    delta = boot[:, -1] - boot[:, 0]
    result["paired_resnet_minus_unet"] = {"mean": float((subjects.iloc[:, -1] - subjects.iloc[:, 0]).mean()), "percentile_95_interval": np.quantile(delta, [.025, .975]).tolist()}
    (OUT / "subject_uncertainty.json").write_text(json.dumps(result, indent=2))
    current = pd.read_csv(OUT / "colour_measurements.csv").set_index("stem")
    baseline = pd.read_csv(ROOT / "results/redness_test.csv").set_index("stem")
    common = current.dropna(subset=["sri_pred", "sri_gt"]).index.intersection(baseline.dropna(subset=["sri_pred", "sri_gt"]).index)
    paired = {"common_images": len(common)}
    for name, df in (("baseline", baseline), ("corrected", current)):
        a = df.loc[common]; delta = a.sri_pred - a.sri_gt
        paired[name] = {"r": float(a.sri_pred.corr(a.sri_gt)), "mae": float(abs(delta).mean()), "bias": float(delta.mean())}
    (OUT / "colour_paired_comparison.json").write_text(json.dumps(paired, indent=2))
    # Remove meaningless iris columns for the binary-only external dataset from exploratory output.
    frames = pd.read_csv(OUT / "framing_per_image.csv")
    frames.loc[frames.dataset == "MASD exploratory", ["iou_iris", "dice_iris"]] = np.nan
    frames.to_csv(OUT / "framing_per_image.csv", index=False)
    print(json.dumps(result, indent=2)); print(json.dumps(paired, indent=2))


if __name__ == "__main__":
    main()
