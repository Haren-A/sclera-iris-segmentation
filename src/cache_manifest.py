"""Provenance for newly built caches. Legacy caches require independent audit."""
import hashlib
import json
import warnings
from pathlib import Path

from src.preprocess import TRAIN_H, TRAIN_W, GLARE, CLAHE, UBIPR_VALUE_TO_CLASS

_warned = set()


def signature():
    spec = {"shape": [TRAIN_H, TRAIN_W], "glare": GLARE, "clahe": CLAHE,
            "mapping": UBIPR_VALUE_TO_CLASS,
            "source": hashlib.sha256(Path(__file__).with_name("preprocess.py").read_bytes()).hexdigest()}
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def stamp(path):
    stat = path.stat()
    return {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def write_manifest(paths, stage, sources=()):
    target = paths["stems"].with_suffix(".manifest.json")
    manifest = {} if stage == "raw" or not target.exists() else json.loads(target.read_text())
    keys = ("img", "mask", "stems") if stage == "raw" else ("prep", "glare")
    manifest[stage] = {"signature": signature(), "files": {k: stamp(paths[k]) for k in keys},
                       "stems_sha256": hashlib.sha256(paths["stems"].read_bytes()).hexdigest()}
    if stage == "raw":
        manifest["sources"] = {str(p.resolve()): stamp(p) for p in sources}
    target.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def validate_manifest(paths, preprocessed=False):
    target = paths["stems"].with_suffix(".manifest.json")
    if not target.exists():
        if target not in _warned:
            warnings.warn(f"Legacy cache has no build provenance: {target}. Audit or rebuild before new experiments.", RuntimeWarning)
            _warned.add(target)
        return
    manifest = json.loads(target.read_text())
    for stage in (["raw", "prep"] if preprocessed else ["raw"]):
        entry = manifest.get(stage)
        if not entry or entry["signature"] != signature():
            raise ValueError(f"Stale or incomplete {stage} cache: rebuild with scripts/prepare_data.py")
        if entry["stems_sha256"] != hashlib.sha256(paths["stems"].read_bytes()).hexdigest():
            raise ValueError("Cache stem order changed; rebuild the cache")
        for key, expected in entry["files"].items():
            if stamp(paths[key]) != expected:
                raise ValueError(f"Cache file changed: {paths[key]}")
    for source, expected in manifest.get("sources", {}).items():
        if stamp(Path(source)) != expected:
            raise ValueError(f"Dataset source changed: {source}; rebuild the cache")
