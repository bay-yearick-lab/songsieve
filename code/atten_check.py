"""STFT-consistency check: is the output attenuation-only once it is re-analyzed? A masked STFT is not, in general, the
STFT of the signal it synthesizes, so re-analysis can show cells above the input. For S1, S4 and the floor candidates
(divided by 1 + g, the largest gain they can apply), before loudness leveling: share of time-frequency cells whose
re-analyzed magnitude exceeds the line-removed input's by more than 0.1 / 1 / 3 dB, the share of output energy in such
cells, and the largest excess among cells within 40 dB of the clip's strongest cell. CPU only, no classifier.

Inputs (not distributed): the controlled mixtures (sets.pkl) and the Powdermill excerpts (clips_ext.json and
powdermill/clips/NNNN.npy) under SONGSIEVE_DATA. Output: atten_check.json there; the archived result is
analysis/outputs/atten_check.json (80 seeded mixtures and 80 seeded excerpts, seed 7).
usage: SONGSIEVE_DATA=<dir> python code/atten_check.py"""
import sys, os, json, pickle, random
os.environ.setdefault("OMP_NUM_THREADS", "2"); os.environ.setdefault("SONGSIEVE_CLEAN_THREADS", "2")
CODE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [CODE + "/hx", CODE, CODE + "/frozen"]
DATA = os.environ.get("SONGSIEVE_DATA", ".")
import numpy as np


def job(a):
    import hclean as H, hclean2 as H2, hum
    ds, k = a
    if ds == "bench": it = ITEMS[k]; sci = it["sci"]; x = it["mix"].astype(np.float64)
    else: m = EXT[k]; sci = m["sci"]; x = np.load(f"{DATA}/powdermill/clips/{m['clip']:04d}.npy").astype(np.float64)
    x -= x.mean(); xd = hum.deline(x); xd = xd[0] if isinstance(xd, tuple) else xd; Z = H.stft(xd); full, _ = H.gains(Z, sci); A = np.abs(Z); out = []
    loud = A >= A.max() * 1e-2
    for name, y, g in [("S1", H2.raw(Z, full, sci, len(x), 0), 0.0), ("S4", H2.raw(Z, full, sci, len(x), 3), 0.0)] + [(f"S1_floor{L}", H2.raw(Z, full, sci, len(x), 0) + 10 ** (L / 20) * xd, 10 ** (L / 20)) for L in (-30, -18, -6)]:
        Y = np.abs(H.stft(y / (1 + g))); ex = 20 * np.log10((Y + 1e-12) / (A + 1e-12)); E = Y ** 2
        out.append(dict(ds=ds, key=k, method=name, **{f"cells_over_{t}dB_pct": round(100 * float((ex > t).mean()), 3) for t in (0.1, 1, 3)}, **{f"energy_over_{t}dB_pct": round(100 * float(E[ex > t].sum() / E.sum()), 4) for t in (0.1, 1, 3)},
                        max_excess_loud_db=round(float(ex[loud].max()), 2), loud_cells_over_1dB_pct=round(100 * float((ex[loud] > 1).mean()), 3)))
    return out


if __name__ == "__main__":
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    mp.set_start_method("fork"); ITEMS = pickle.load(open(f"{DATA}/sets.pkl", "rb")); EXT = json.load(open(f"{DATA}/clips_ext.json")); rnd = random.Random(7)
    todo = [("bench", k) for k in sorted(rnd.sample(range(len(ITEMS)), 80))] + [("ext", k) for k in sorted(rnd.sample(range(len(EXT)), 80))]
    with ProcessPoolExecutor(max_workers=3) as ex: res = [r for rs in ex.map(job, todo, chunksize=2) for r in rs]
    json.dump(res, open(f"{DATA}/atten_check.json", "w")); import collections
    by = collections.defaultdict(list)
    for r in res: by[(r["ds"], r["method"])].append(r)
    for (ds, m), rs in by.items(): print(f"{ds:6s} {m:12s} n={len(rs)} | cells over input by >0.1 / 1 / 3 dB: " + " / ".join(f"{np.median([r[f'cells_over_{t}dB_pct'] for r in rs]):.2f}%" for t in (0.1, 1, 3)) + " | output energy in such cells: " + " / ".join(f"{np.median([r[f'energy_over_{t}dB_pct'] for r in rs]):.3f}%" for t in (0.1, 1, 3)) + f" | max excess among loud cells: median {np.median([r['max_excess_loud_db'] for r in rs]):.2f} dB, worst {max(r['max_excess_loud_db'] for r in rs):.2f} dB")
