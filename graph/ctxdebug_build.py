"""Build the Relate store for the context-debugging demo from a release bundle.

    python -m graph.ctxdebug_build backend/artifacts/ctxdebug data/graphs/ctxdebug/ctxdebug-v1.rl
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from .ctxdebug_store import ingest
from .relate import query

METHODS = {"synapse_feature": "synapse", "lexical": "lexical", "attention": "attention", "grad_x_input_abs": "gradient"}


def verify(artifact: Path) -> str:
    sums = (artifact / "SHA256SUMS").read_text().splitlines()
    for line in sums:
        digest, name = line.split("  ", 1)
        if hashlib.sha256((artifact / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"{name} does not match SHA256SUMS")
    return hashlib.sha256("\n".join(sums).encode()).hexdigest()


def convs_from_bundle(bundle: dict) -> list[dict]:
    convs = []
    for c in bundle["conversations"]:
        scored = [t for t in c["turns"] if "scores" in t]
        diagnoses = {}
        for key, label in METHODS.items():
            ranked = sorted(scored, key=lambda t: -t["scores"][key])
            diagnoses[label] = [(t["idx"], t["scores"][key]) for t in ranked[:3]]
        oracle = max(scored, key=lambda t: t["oracle"])["idx"]
        convs.append({**{k: c[k] for k in ("id", "family", "split", "chosen", "old", "new", "margin")}, "traced": True,
                      "reply": c["replies"]["full"], "turns": [{**t, "group": t["group"]} for t in c["turns"]],
                      "oracle": oracle, "diagnoses": diagnoses,
                      "tried": {k: bool(v) if not isinstance(v, float) else v >= 0.5 for k, v in c["repairs"].items() if k != "baseline"}})
    return convs


def build(artifact: Path, path: Path, stamp: str | None = None):
    stamp = stamp or verify(artifact)
    if path.is_file():
        try:
            if query(path, "MATCH (s:Study) RETURN s.bundle") == [[stamp]]:
                print("store is current, keeping", path)
                return
        except RuntimeError:
            pass
        print("store does not match the bundle, rebuilding", path)
        path.unlink()
    bundle = json.loads((artifact / "bundle.json").read_text())
    study = {"id": bundle["study"]["id"], "model": bundle["study"]["model"], "bundle": stamp}
    ingest(study, convs_from_bundle(bundle), path)
    print("built", path, "from", artifact)


def main():
    build(Path(sys.argv[1]), Path(sys.argv[2]))


if __name__ == "__main__":
    main()
