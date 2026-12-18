"""Implemented matched-count tests for the three planned Sapsucker Woods comparisons.
The plan includes unmatched outcomes and treats the local equal-count comparison as descriptive.
Paired cluster bootstrap over the 24 one-hour files (10,000 replicates, seed 7); two-sided bootstrap p = 2 x min(share of
replicates <= 0, share >= 0) for the change (SongSieve minus unprocessed).
 1a verifier 1 at 0.8, annotation-matched detections (candidate rescoring)   1b annotation-unmatched (reported, not tested as benefit)
 2  Perch v2 top-1, net change in annotation-matched detections
 3  matched workload: SongSieve >= 0.8 vs unprocessed at the raw threshold giving the same detection count (descriptive;
    p for the difference in annotation-matched detections)
Portable replay; run via run.py."""
import json, collections
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
R = json.loads((HERE.parents[1] / "results/ext2/prospect_ssw.json").read_text()); NB = 10000; rng = np.random.default_rng(7)
P = []
for r in R:
    truth = {s for s, ov in r["truth"].items() if s not in ("unknown", "unidentified") and ov > 0}
    for sp in r.get("candidates") or []:
        b = (r.get("plain") or {}).get(sp); d = ((r.get("delivered") or {}).get(sp) or {}).get("scores", {}).get(sp)
        if not b or not d:
            raise ValueError(f"Missing paired score: {r['key']} {sp}")
        P.append(dict(f=r["rec"], m=sp in truth, b3=b["c3"], a3=d["c3"], bp=bool(b["p1"]), ap=bool(d["p1"])))
files = sorted({p["f"] for p in P}); idx = collections.defaultdict(list)
for i, p in enumerate(P): idx[p["f"]].append(i)
m = np.array([p["m"] for p in P]); b3 = np.array([p["b3"] for p in P]); a3 = np.array([p["a3"] for p in P]); bp = np.array([p["bp"] for p in P]); ap = np.array([p["ap"] for p in P])
nS = int((a3 >= 0.8).sum()); tr = np.sort(b3)[::-1][nS - 1]                     # raw threshold giving the same count
def stats(I):
    mm = m[I]
    e1 = int(((a3[I] >= 0.8) & mm).sum() - ((b3[I] >= 0.8) & mm).sum())
    e2 = int((ap[I] & mm).sum() - (bp[I] & mm).sum())
    e3 = int(((a3[I] >= 0.8) & mm).sum() - ((b3[I] >= tr) & mm).sum())
    return e1, e2, e3
obs = stats(np.arange(len(P))); B = []
for _ in range(NB):
    I = np.concatenate([idx[files[j]] for j in rng.integers(0, len(files), len(files))]); B.append(stats(I))
B = np.array(B); out = {}
names = ["1: verifier 1 >= 0.8, matched change", "2: Perch v2 top-1, matched net change", "3: SongSieve >= 0.8 minus raw threshold at equal count, matched"]
ps = []
for k in range(3):
    p = float(min(1.0, 2 * min((B[:, k] <= 0).mean(), (B[:, k] >= 0).mean()))); ps.append(p)
    out[names[k]] = dict(observed=obs[k], ci=[float(np.percentile(B[:, k], 2.5)), float(np.percentile(B[:, k], 97.5))], p_boot=p)
order = np.argsort(ps); adj = [None] * 3; run = 0.0
for rank, k in enumerate(order):
    run = max(run, min(1.0, (3 - rank) * ps[k])); adj[k] = run
for k in range(3): out[names[k]]["p_holm"] = adj[k]; print(f"{names[k]:70s} observed {obs[k]:+d}  CI {out[names[k]]['ci']}  p_boot {ps[k]:.4g}  Holm {adj[k]:.4g}")
print("raw threshold at equal count:", round(float(tr), 3), "| proposals", len(P), "files", len(files))
(HERE / "outputs/primary_ssw.json").write_text(json.dumps(dict(raw_threshold=float(tr), endpoints=out), indent=1))
