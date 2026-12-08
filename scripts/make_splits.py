"""Phase 2: subject-wise 70/15/15 split (seed 42) + 5 subject-wise folds. Writes data/splits/*.txt."""
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from src.utils import DATA, ROOT

UBIPR = ROOT / "ubipr1" / "single_eye"
NAME_RE = re.compile(r"^(C\d+)_(S\d+)_(I\d+)_([LR])$")
SEED = 42


def subject_of(stem: str) -> str:
    return NAME_RE.match(stem).group(1)


def main():
    stems = sorted(p.stem for p in UBIPR.glob("*.jpg") if (UBIPR / (p.stem + ".png")).exists())
    by_subj = defaultdict(list)
    for s in stems:
        by_subj[subject_of(s)].append(s)
    subjects = sorted(by_subj, key=lambda x: int(x[1:]))
    rng = np.random.default_rng(SEED)
    perm = list(rng.permutation(subjects))
    n = len(perm)
    n_tr, n_va = round(0.70 * n), round(0.15 * n)
    parts = {"train": perm[:n_tr], "val": perm[n_tr:n_tr + n_va], "test": perm[n_tr + n_va:]}

    out = DATA / "splits"
    out.mkdir(parents=True, exist_ok=True)
    for name, subs in parts.items():
        files = sorted(s for sub in subs for s in by_subj[sub])
        (out / f"{name}.txt").write_text("\n".join(files) + "\n")
        print(f"{name:5s}: {len(subs):3d} subjects, {len(files):5d} images")
    a, b, c = (set(parts[k]) for k in ("train", "val", "test"))
    assert not (a & b) and not (a & c) and not (b & c), "subject leakage between splits"
    assert len(a | b | c) == n

    # 5 subject-wise folds over all subjects (optional use)
    folds = np.array_split(np.array(perm), 5)
    for i, f in enumerate(folds):
        files = sorted(s for sub in f for s in by_subj[sub])
        (out / f"fold{i}.txt").write_text("\n".join(files) + "\n")
    print("folds:", [len(f) for f in folds], "subjects each")
    print("no subject appears in two splits: OK")


if __name__ == "__main__":
    main()
