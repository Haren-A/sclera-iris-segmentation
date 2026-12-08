"""Read-only dataset/cache/checkpoint audit; writes only results/audit_20261207."""
import hashlib
import json
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
import pandas as pd
import torch
from src.data import cache_paths
from src.preprocess import resize_image, resize_mask, preprocess, ubipr_mask_to_classes
from scripts.prepare_data import masd_pairs, load_masd

OUT = ROOT / "results/audit_20261207"


def main():
    cv2.setNumThreads(1)
    split = {s: part for part in ("train", "val", "test")
             for s in (ROOT / f"data/splits/{part}.txt").read_text().split()}
    folder = ROOT / "ubipr1/single_eye"
    files = sorted(folder.glob("*.jpg"))

    def inspect(path):
        row = {"stem": path.stem, "split": split.get(path.stem, "missing")}
        try:
            data = path.read_bytes()
            im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            mask = cv2.imread(str(path.with_suffix(".png")), cv2.IMREAD_GRAYSCALE)
            assert im is not None and mask is not None
            assert im.shape[:2] == mask.shape
            assert re.fullmatch(r"C\d+_S\d+_I\d+_[LR]", path.stem)
            mapped = ubipr_mask_to_classes(mask)
            tiny = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (9, 8))
            dhash = int.from_bytes(np.packbits(tiny[:, 1:] > tiny[:, :-1]).tobytes(), "big")
            row.update(height=im.shape[0], width=im.shape[1], sclera_fraction=float((mapped == 1).mean()),
                       iris_fraction=float((mapped == 2).mean()), sha256=hashlib.sha256(data).hexdigest(),
                       decoded_sha256=hashlib.sha256(im.tobytes()).hexdigest(), dhash=f"{dhash:016x}")
        except Exception as exc:
            row["error"] = str(exc)
        return row

    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(inspect, files))
    df = pd.DataFrame(rows); df.to_csv(OUT / "dataset_inventory.csv", index=False)
    bad = [r for r in rows if "error" in r]
    duplicates = {}
    for field in ("sha256", "decoded_sha256"):
        groups = defaultdict(list)
        for r in rows:
            if field in r:
                groups[r[field]].append(r)
        duplicates[field] = [[r["stem"] for r in group] for group in groups.values()
                             if len({r["split"] for r in group}) > 1]
    buckets, near = defaultdict(list), set()
    for r in rows:
        if "dhash" not in r:
            continue
        h = int(r["dhash"], 16)
        candidates = {}
        for k in range(4):
            for other in buckets[(k, (h >> (16 * k)) & 65535)]:
                candidates[other["stem"]] = other
        for other in candidates.values():
            distance = (h ^ int(other["dhash"], 16)).bit_count()
            if r["split"] != other["split"] and distance <= 2:
                near.add((other["stem"], r["stem"], distance))
        for k in range(4):
            buckets[(k, (h >> (16 * k)) & 65535)].append(r)
    pd.DataFrame(sorted(near), columns=["stem_a", "stem_b", "dhash_distance"]).to_csv(OUT / "near_duplicate_candidates.csv", index=False)
    print(f"UBIPr {len(rows)} inspected, {len(bad)} errors, {len(near)} cross-split dHash candidates", flush=True)

    cache_checks = {}
    masd = {stem: (stem, ip, mp) for stem, ip, mp in masd_pairs()}
    for name in ("ubipr", "masd"):
        paths = cache_paths(name); stems = paths["stems"].read_text().split()
        arrays = {k: np.load(paths[k], mmap_mode="r") for k in ("img", "mask", "prep", "glare")}
        errors = []
        for i in np.random.default_rng(37).choice(len(stems), 64, replace=False):
            stem = stems[i]
            if name == "ubipr":
                im = cv2.cvtColor(cv2.imread(str(folder / f"{stem}.jpg")), cv2.COLOR_BGR2RGB)
                mask = ubipr_mask_to_classes(cv2.imread(str(folder / f"{stem}.png"), 0))
                raw, mask = resize_image(im), resize_mask(mask)
            else:
                raw, mask = load_masd(masd[stem])
            enhanced, glare = preprocess(raw)
            for key, fresh in (("img", raw), ("mask", mask), ("prep", enhanced), ("glare", glare)):
                if not np.array_equal(fresh, arrays[key][i]):
                    errors.append({"stem": stem, "kind": key, "different_fraction": float(np.mean(fresh != arrays[key][i]))})
        fractions = np.array([float((m == 1).mean()) for m in arrays["mask"]])
        cache_checks[name] = {"count": len(stems), "unique_stems": len(set(stems)),
                             "shapes": {k: list(a.shape) for k, a in arrays.items()},
                             "sampled": 64, "differences": errors,
                             "sclera_area_quantiles": np.quantile(fractions, [0.05, .5, .95]).tolist()}
        print(name, cache_checks[name], flush=True)
    checkpoints = []
    for done in sorted((ROOT / "runs").glob("*/seed*/done.json")):
        ck = torch.load(done.parent / "best.pt", map_location="cpu", weights_only=False)
        log = pd.read_csv(done.parent / "log.csv")
        checkpoints.append({"run": str(done.parent.relative_to(ROOT)), "epoch": ck["epoch"], "seed": ck["seed"],
                            "config": ck["cfg"], "checkpoint_val": ck["val"]["miou_fg"],
                            "log_best": float(log.val_miou_fg.max()), "epochs": len(log),
                            "last_minus_first_val": float(log.val_miou_fg.iloc[-1] - log.val_miou_fg.iloc[0]),
                            "last5_gain": float(log.val_miou_fg.iloc[-1] - log.val_miou_fg.iloc[-5]),
                            "sha256": hashlib.sha256((done.parent / "best.pt").read_bytes()).hexdigest()})
        del ck
    result = {"ubipr_pairs": len(rows), "unpaired_masks": sorted({p.stem for p in folder.glob("*.png")} - {p.stem for p in files}),
              "errors": bad, "split_coverage": len(split), "cross_split_duplicates": duplicates,
              "near_duplicate_candidates": len(near), "near_duplicate_note": "dHash <= 2 is a screening heuristic, not proof of duplication; inspect candidates.",
              "cache_checks": cache_checks, "checkpoints": checkpoints}
    (OUT / "dataset_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    assert not bad and not any(duplicates.values())
    assert all(abs(c["checkpoint_val"] - c["log_best"]) < 1e-4 and c["epochs"] == 15 for c in checkpoints)


if __name__ == "__main__":
    main()
