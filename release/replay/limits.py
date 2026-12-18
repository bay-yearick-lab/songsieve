"""Descriptive outcomes outside the protected decisions (Supplementary Section S15).

1. Other annotated species of a clip: whether a species detected before processing (score >= 0.5 for the BirdNET
   releases, top-1 for Perch v2) stays detected in a rendering made for another proposed species. SongSieve counts
   every (clip, delivered rendering, other species) triple; fixed stationary gating gives one rendering per clip, so it
   counts each annotated species of a clip once.
2. ROC AUC of annotation-matched against annotation-unmatched proposals, before processing and in the delivered
   rendering, for verifier 1 (c3), verifier 2 (c24) and the largest Perch v2 logit (pl), with a paired cluster bootstrap
   of the change over files (10,000 replicates, one numpy generator with seed 7 per corpus, shared across the three
   scores in that order).

Run from the root of Supplementary Data S2:
  uv run --no-project --python 3.14 --with numpy==2.5.5 python -B release/replay/limits.py
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCES = {"Sapsucker Woods": "ext2/prospect_ssw.json", "Powdermill": "ext/prospect_powdermill.json"}
NON_SPECIES = {"unknown", "unidentified"}
REPLICATES = 10_000


def detected(scores, metric):
    """True/False for a score record, None if the class is unavailable."""
    if scores is None or scores.get(metric) is None:
        return None
    value = scores[metric]
    return bool(value) if metric == "p1" else round(1000 * value) >= 500


def survival(rows):
    result = {}
    for metric, name in (("c3", "verifier 1"), ("c24", "verifier 2"), ("p1", "Perch v2")):
        kept = {"SongSieve": [0, 0], "fixed stationary gating": [0, 0]}
        for row in rows:
            annotated = {s for s, overlap in (row.get("truth") or {}).items() if (overlap or 0) > 0 and s not in NON_SPECIES}
            plain, gate = row.get("plain") or {}, row.get("gate") or {}
            before = {o for o in annotated if o in plain and detected(plain[o], metric)}
            for target in row.get("candidates") or []:
                delivered = (row.get("delivered") or {}).get(target)
                for other in before - {target}:
                    kept["SongSieve"][1] += 1
                    kept["SongSieve"][0] += bool(detected(delivered["scores"].get(other), metric))
            for other in before:
                kept["fixed stationary gating"][1] += 1
                kept["fixed stationary gating"][0] += bool(detected(gate.get(other), metric))
        result[name] = {arm: dict(kept=k, of=n, percent=round(100 * k / n, 1)) for arm, (k, n) in kept.items()}
    return result


def auc(pos, neg):
    """Mann-Whitney AUC with average ranks for ties."""
    if not len(pos) or not len(neg):
        return float("nan")
    values = np.concatenate([pos, neg])
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2.0)[inverse]
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def separation(rows):
    proposals = []
    for row in rows:
        truth = {s for s, overlap in (row.get("truth") or {}).items() if s != "unidentified" and (overlap or 0) > 0}
        for target in row.get("candidates") or []:
            before = (row.get("plain") or {}).get(target)
            after = (((row.get("delivered") or {}).get(target) or {}).get("scores") or {}).get(target)
            if not before or not after:
                continue
            proposals.append(dict(file=f"{row['rec']}_{row['seg']}", matched=target in truth,
                                  **{f"b_{q}": before.get(q) for q in ("c3", "c24", "pl")},
                                  **{f"a_{q}": after.get(q) for q in ("c3", "c24", "pl")}))
    files = sorted({p["file"] for p in proposals})
    by_file = defaultdict(list)
    for i, p in enumerate(proposals):
        by_file[p["file"]].append(i)
    rng = np.random.default_rng(7)
    result = dict(proposals=len(proposals), matched=sum(p["matched"] for p in proposals), files=len(files))
    for q, name in (("c3", "verifier 1"), ("c24", "verifier 2"), ("pl", "Perch v2 logit")):
        usable = [i for i, p in enumerate(proposals) if p[f"b_{q}"] is not None and p[f"a_{q}"] is not None]
        m = np.array([proposals[i]["matched"] for i in usable])
        b = np.array([proposals[i][f"b_{q}"] for i in usable], float)
        a = np.array([proposals[i][f"a_{q}"] for i in usable], float)
        position = {i: k for k, i in enumerate(usable)}
        groups = [[position[i] for i in by_file[f] if i in position] for f in files]
        diffs = []
        for _ in range(REPLICATES):
            idx = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))]).astype(int)
            mm = m[idx]
            diffs.append(auc(a[idx][mm], a[idx][~mm]) - auc(b[idx][mm], b[idx][~mm]))
        lo, hi = np.nanpercentile(np.array(diffs), [2.5, 97.5])
        before, after = auc(b[m], b[~m]), auc(a[m], a[~m])
        result[name] = dict(n=len(usable), unmatched=int((~m).sum()), auc_before=round(before, 4),
                            auc_after=round(after, 4), change=round(after - before, 4),
                            ci=[round(float(lo), 4), round(float(hi), 4)])
    return result


def main():
    out = {}
    for site, path in SOURCES.items():
        rows = json.loads((ROOT / "results" / path).read_text())
        out[site] = dict(other_species=survival(rows), roc_auc=separation(rows))
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main()
