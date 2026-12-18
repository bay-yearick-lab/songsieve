"""Replay of the acceptance rule at the level of the verifiers' analysis windows (BirdNET+ v3.0: 5 s every 2.5 s; BirdNET v2.4:
3 s every 1.5 s), from candidate tables that store per-window confidences (cand.py with CAND_WIN=1).
  clip      the rule on the clip maximum: >= max(ref - 0.07, thresholds the reference met)
  window    the clip rule AND, in every window, every operating threshold that window met is still met
  window+   the clip rule AND, in every window with reference >= 0.25: >= max(ref_w - 0.07, thresholds that window met)
Powdermill excerpts only. Run via run.py."""
import json, collections
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
KEEP = 0.07; HOLD = (0.25, 0.5, 0.8)
LAD = ["S1", "S2", "S3", "S1_floor-30", "S4", "S1_floor-24", "S1_floor-18", "S1_floor-12", "S1_floor-6", "hum"]
BG = {"bench": "down_db", "ext": "tbi_db", "station": "floor_db"}; Q = (("conf", "win3"), ("conf24", "win24"))
need = lambda ref: round(max([ref - KEEP] + [h for h in HOLD if ref >= h]), 3)


def ok(r, p, say, rule):
    for q, w in say:
        if (r.get(q) or 0) < need(p[q]): return False
        if rule == "clip": continue
        a, b = np.array(p[w]), np.array(r[w])
        if rule == "window" and any(((a >= h) & (b < h)).any() for h in HOLD): return False
        if rule == "window+" and any(b[i] < need(a[i]) for i in range(len(a)) if a[i] >= 0.25): return False
    return True


res = {}
def replay(ds, rows_):
    by = collections.defaultdict(dict)
    for r in rows_:
        if r["method"] in by[r["key"]]:
            raise ValueError(f"Duplicate candidate {r['method']} for excerpt {r['key']}")
        by[r["key"]][r["method"]] = r
    for key, candidates in by.items():
        if not set(LAD + ["plain"]).issubset(candidates):
            raise ValueError(f"Missing candidates for excerpt {key}")
    el = [k for k, c in by.items() if (c["plain"]["conf"] or 0) >= 0.25]; res[ds] = {}
    print(f"=== {ds}: {len(el)} eligible clips")
    for rule in ("clip", "window", "window+"):
        sel = {}
        for k in el:
            c = by[k]; p = c["plain"]; say = [(q, w) for q, w in Q if (p.get(q) or 0) >= 0.25]
            sel[k] = next((nm for nm in LAD if ok(c[nm], p, say, rule)), "plain")
        D = {k: by[k][sel[k]] for k in el}; P = {k: by[k]["plain"] for k in el}; o = dict(settings=dict(collections.Counter(sel.values()).most_common()))
        o["enhanced"] = sum(v not in ("hum", "plain") for v in sel.values()); o["line_removed"] = sum(v == "hum" for v in sel.values()); o["unprocessed"] = sum(v == "plain" for v in sel.values())
        v = [D[k][BG[ds]] for k in el if D[k].get(BG[ds]) is not None]; e = [D[k][BG[ds]] for k in el if D[k].get(BG[ds]) is not None and sel[k] not in ("hum", "plain")]
        o["background_db_median"] = round(float(np.median(v)), 1); o["background_db_median_enhanced"] = round(float(np.median(e)), 1) if e else None
        pb = [k for k in el if P[k].get("perch_top1")]; o["perch"] = dict(before=len(pb), kept=sum(bool(D[k].get("perch_top1")) for k in pb), gained=sum(bool(D[k].get("perch_top1")) for k in el if not P[k].get("perch_top1")))
        for q, w in Q:
            for th in HOLD:
                S = [k for k in el if (P[k].get(q) or 0) >= 0.25 or q == "conf"]
                b = [k for k in el if (P[k].get(q) or 0) >= th]; o[f"{q}_clip_{th}"] = dict(before=len(b), kept=sum((D[k].get(q) or 0) >= th for k in b), gained=sum((D[k].get(q) or 0) >= th for k in el if (P[k].get(q) or 0) < th))
                ww = [(np.array(P[k][w]), np.array(D[k][w])) for k in el if P[k].get(w)]
                o[f"{w}_{th}"] = dict(before=int(sum((a >= th).sum() for a, b_ in ww)), kept=int(sum(((a >= th) & (b_ >= th)).sum() for a, b_ in ww)), gained=int(sum(((a < th) & (b_ >= th)).sum() for a, b_ in ww)))
        res[ds][rule] = o
        print(f"  {rule:8s} enhanced {o['enhanced']} ({100 * o['enhanced'] / len(el):.1f}%), line-removed {o['line_removed']}, unprocessed {o['unprocessed']} | background {o['background_db_median']} dB (enhanced {o['background_db_median_enhanced']}) | Perch {o['perch']['before']} -> kept {o['perch']['kept']} +{o['perch']['gained']}")
        print("           windows v1: " + "; ".join(f">={th}: {o[f'win3_{th}']['before']} kept {o[f'win3_{th}']['kept']} +{o[f'win3_{th}']['gained']}" for th in HOLD) + " | windows v2: " + "; ".join(f">={th}: {o[f'win24_{th}']['before']} kept {o[f'win24_{th}']['kept']} +{o[f'win24_{th}']['gained']}" for th in HOLD))
        print("           clips v1 gained: " + "/".join(str(o[f'conf_clip_{th}']['gained']) for th in HOLD) + " | clips v2 gained: " + "/".join(str(o[f'conf24_clip_{th}']['gained']) for th in HOLD) + f" | {o['settings']}")
if __name__ == "__main__":
    replay("ext", json.loads((HERE.parents[1] / "results/ext/cand_win_ext.json").read_text()))
    (HERE / "outputs/win_replay.json").write_text(json.dumps(res, indent=1))
