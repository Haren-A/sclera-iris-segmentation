"""Phase 1: data audit for UBIPr (single_eye) and MASD. Writes results/data_audit.md and figures/audit_overlays.png."""
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.utils import FIGURES, RESULTS, ROOT

UBIPR = ROOT / "ubipr1" / "single_eye"
MASD = ROOT / "MASD"
NAME_RE = re.compile(r"^(C\d+)_(S\d+)_(I\d+)_([LR])$")
out = []
P = lambda s="": (print(s), out.append(s))


def stat_pair(img_p: Path, mask_p: Path):
    im = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
    m = cv2.imread(str(mask_p), cv2.IMREAD_UNCHANGED)
    if im is None or m is None:
        return {"stem": img_p.stem, "bad": True}
    gray_rgb_mask = m.ndim == 3
    if gray_rgb_mask:
        same = np.array_equal(m[..., 0], m[..., 1]) and np.array_equal(m[..., 1], m[..., 2])
        m = m[..., 0]
    else:
        same = True
    vals, cnts = np.unique(m, return_counts=True)
    res = {"stem": img_p.stem, "bad": False, "img_hw": im.shape[:2], "mask_hw": m.shape[:2],
           "vals": dict(zip(vals.tolist(), cnts.tolist())), "mask_channels_equal": same,
           "mask_ndim3": gray_rgb_mask}
    for v in vals.tolist():
        if v == 0:
            continue
        n, _, st, _ = cv2.connectedComponentsWithStats((m == v).astype(np.uint8), 8)
        areas = sorted(st[1:, cv2.CC_STAT_AREA].tolist(), reverse=True)
        res[f"cc_{v}"] = areas[:3]
    return res


def audit_ubipr():
    P("## UBIPr (folder `ubipr1/single_eye`)")
    files = list(UBIPR.iterdir())
    imgs = {p.stem: p for p in files if p.suffix.lower() == ".jpg"}
    masks = {p.stem: p for p in files if p.suffix.lower() == ".png"}
    other = [p.name for p in files if p.suffix.lower() not in (".jpg", ".png")]
    P(f"- files: {len(files)} total, {len(imgs)} .jpg images, {len(masks)} .png masks, other: {other}")
    unp_i = sorted(set(imgs) - set(masks)); unp_m = sorted(set(masks) - set(imgs))
    P(f"- unpaired images: {len(unp_i)} {unp_i[:10]}; unpaired masks: {len(unp_m)} {unp_m[:10]}")
    stems = sorted(set(imgs) & set(masks))
    bad_names = [s for s in stems if not NAME_RE.match(s)]
    P(f"- names not matching `C<subject>_S<session>_I<index>_<L|R>`: {len(bad_names)} {bad_names[:10]}")

    with ThreadPoolExecutor(12) as ex:
        stats = list(ex.map(lambda s: stat_pair(imgs[s], masks[s]), stems))
    bad = [s["stem"] for s in stats if s["bad"]]
    stats = [s for s in stats if not s["bad"]]
    P(f"- unreadable: {len(bad)} {bad[:10]}")
    mism = [s["stem"] for s in stats if s["img_hw"] != s["mask_hw"]]
    P(f"- image/mask size mismatches: {len(mism)} {mism[:10]}")
    P(f"- masks stored as 3-channel: {sum(s['mask_ndim3'] for s in stats)}; with unequal channels: "
      f"{sum(not s['mask_channels_equal'] for s in stats)}")

    H = np.array([s["img_hw"][0] for s in stats]); W = np.array([s["img_hw"][1] for s in stats])
    AR = W / H
    P(f"- height min/median/max: {H.min()}/{int(np.median(H))}/{H.max()}; width: {W.min()}/{int(np.median(W))}/{W.max()}")
    P(f"- aspect ratio W/H min/median/max: {AR.min():.3f}/{np.median(AR):.3f}/{AR.max():.3f}")
    hist, edges = np.histogram(AR, bins=10)
    P("- aspect-ratio histogram: " + ", ".join(f"[{edges[i]:.2f},{edges[i+1]:.2f}): {hist[i]}" for i in range(10)))

    tot = Counter(); present = Counter(); ccs = defaultdict(list)
    for s in stats:
        for v, c in s["vals"].items():
            tot[v] += c; present[v] += 1
        for v in (85, 170, 255):
            if f"cc_{v}" in s:
                ccs[v].append(s[f"cc_{v}"])
    allpx = sum(tot.values())
    P("- mask values (value: pixels, % of all pixels, #masks containing it):")
    for v in sorted(tot):
        P(f"  - {v}: {tot[v]:,} px, {100*tot[v]/allpx:.2f}%, in {present[v]} masks")

    # sclera split into two patches?
    def frac_two(v, rel=0.10):
        n = 0
        for a in ccs[v]:
            if len(a) >= 2 and a[1] >= rel * a[0]:
                n += 1
        return n, len(ccs[v])
    for v, name in ((170, "value 170"), (85, "value 85")):
        n, k = frac_two(v)
        P(f"- {name}: {n}/{k} masks ({100*n/max(k,1):.1f}%) have a 2nd component >= 10% of the largest")

    # subjects
    subj = defaultdict(list)
    for s in stems:
        m = NAME_RE.match(s)
        if m:
            subj[m.group(1)].append(s)
    P(f"- subjects (prefix `C<id>`): {len(subj)}")
    P("- 15 example file stems -> subject: " + ", ".join(f"{s}->{NAME_RE.match(s).group(1)}" for s in stems[::len(stems)//15][:15]))
    per = np.array([len(v) for v in subj.values()])
    P(f"- images per subject min/median/max: {per.min()}/{int(np.median(per))}/{per.max()}")
    both = sum(1 for v in subj.values() if {NAME_RE.match(x).group(4) for x in v} == {"L", "R"})
    P(f"- subjects having both L and R files under the same ID: {both}/{len(subj)}")
    sess = Counter(NAME_RE.match(s).group(2) for s in stems)
    P(f"- sessions: {dict(sess)}")
    lr = Counter(NAME_RE.match(s).group(4) for s in stems)
    P(f"- L/R counts: {dict(lr)}")
    return stats, stems, imgs, masks


def audit_masd():
    P("\n## MASD (folder `MASD/Images/<id>` and `MASD/Masks/<id>`)")
    norm = lambda p: re.sub(r"\s+", "", p.stem)
    imgs = {}; masks = {}
    for p in (MASD / "Images").rglob("*"):
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            imgs[(p.parent.name, norm(p))] = p
    for p in (MASD / "Masks").rglob("*"):
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            masks[(p.parent.name, norm(p))] = p
    P(f"- image folders: {len({k[0] for k in imgs})}, mask folders: {len({k[0] for k in masks})}")
    P(f"- images: {len(imgs)}, masks: {len(masks)} (stems matched after removing whitespace: image `1  (1).jpg` <-> mask `1(1).png`)")
    ui = sorted(set(imgs) - set(masks)); um = sorted(set(masks) - set(imgs))
    P(f"- unpaired images: {len(ui)} {ui[:8]}; unpaired masks: {len(um)} {um[:8]}")
    keys = sorted(set(imgs) & set(masks))

    def one(k):
        im = cv2.imread(str(imgs[k])); m = cv2.imread(str(masks[k]), cv2.IMREAD_UNCHANGED)
        if im is None or m is None:
            return None
        if m.ndim == 3:
            m = m[..., 0]
        return k, im.shape[:2], m.shape[:2], np.unique(m).tolist()
    with ThreadPoolExecutor(12) as ex:
        res = list(ex.map(one, keys))
    bad = [k for k, r in zip(keys, res) if r is None]
    res = [r for r in res if r is not None]
    P(f"- unreadable: {len(bad)}")
    P(f"- size mismatches: {sum(r[1] != r[2] for r in res)}")
    vals = Counter(tuple(r[3]) for r in res)
    P(f"- unique-value sets in masks (set: #masks): {dict(list(vals.most_common(8)))}")
    binary = sum(1 for r in res if set(r[3]) <= {0, 255} or set(r[3]) <= {0, 1})
    P(f"- binary masks: {binary}/{len(res)}")
    H = np.array([r[1][0] for r in res]); W = np.array([r[1][1] for r in res])
    P(f"- height min/median/max {H.min()}/{int(np.median(H))}/{H.max()}, width {W.min()}/{int(np.median(W))}/{W.max()}, "
      f"aspect W/H median {np.median(W/H):.2f}")
    return [(imgs[r[0]], masks[r[0]]) for r in res]


def overlays(stems, imgs, masks, masd_pairs, n=20):
    rng = np.random.default_rng(0)
    pick = rng.choice(len(stems), n, replace=False)
    colors = {85: (0, 114, 230), 170: (230, 159, 0), 255: (167, 121, 204)}  # BGR: 85 orange, 170 blue, 255 pink
    cols = 4
    fig, axes = plt.subplots(n // cols + 1, cols, figsize=(cols * 5, (n // cols + 1) * 3.6))
    for ax, i in zip(axes.ravel(), pick):
        s = stems[i]
        im = cv2.imread(str(imgs[s])); m = cv2.imread(str(masks[s]), 0)
        o = im.copy()
        for v, c in colors.items():
            o[m == v] = (0.45 * o[m == v] + 0.55 * np.array(c)).astype(np.uint8)
        ax.imshow(cv2.cvtColor(o, cv2.COLOR_BGR2RGB)); ax.set_title(s, fontsize=9); ax.axis("off")
    rest = axes.ravel()[n:]
    for ax, (ip, mp) in zip(rest, [masd_pairs[j] for j in rng.choice(len(masd_pairs), len(rest), replace=False)]):
        im = cv2.imread(str(ip)); m = cv2.imread(str(mp), 0)
        o = im.copy(); o[m > 127] = (0.45 * o[m > 127] + 0.55 * np.array((230, 159, 0))).astype(np.uint8)
        ax.imshow(cv2.cvtColor(o, cv2.COLOR_BGR2RGB)); ax.set_title(f"MASD {ip.parent.name}/{ip.name}", fontsize=9); ax.axis("off")
    fig.suptitle("Audit overlays - UBIPr: 85 = iris (orange), 170 = sclera (blue), 255 = eyebrow (pink); last row: MASD binary mask (blue)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "audit_overlays.png", dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    P("# Data audit (generated by scripts/audit_data.py)\n")
    stats, stems, imgs, masks = audit_ubipr()
    masd_pairs = audit_masd()
    overlays(stems, imgs, masks, masd_pairs)
    P("\n- overlays: figures/audit_overlays.png")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "data_audit.md").write_text("\n".join(out) + "\n", encoding="utf-8")
