"""Other generators inside the SAME decision-constrained selection on the field proposals (reviewer round 4, M6/M3):
for each window and each BirdNET+ V3.0 proposal already processed by SongSieve in prospect_<ds>.json, run
  generator g in {nr_stat (stationary spectral gating), nr_ns (non-stationary)}: candidates exactly as in the mixture
  comparison (cand.py, mix_stats.py): g's output, g's output + the unprocessed clip at -30, -24, -18, -12, -6 dB, then the
  line-removed clip, then the unprocessed clip; accepted by the final rule of hclean2.clean3 (same participation, same
  bound: rounded score >= max(ref - 0.07, every protected threshold met), same operating-range branch: proposals that no
  verifier detects are passed through or self-labeled exactly as SongSieve did, and are copied from the SongSieve row).
The accepted clip is scored by BirdNET+ V3.0, BirdNET v2.4 and Perch v2 for every species of the window, as prospect.py.
Same windows, same seeds, same proposals, same scoring code (prospect.job's helpers).
usage (from research/): PROSPECT_GPU_WORKERS=2 python prospect_gen.py ssw|pm [workers]"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import prospect as P

GENS = ("nr_stat", "nr_ns"); FLOORS = (-30, -24, -18, -12, -6)


def job(m):
    import hclean as H, hclean2 as H2, hum, bench as B24, perch as PC, noisereduce as nr
    back = {v: q for q, v in H.RENAME.items()}
    x = P.ssw_audio(m) if "flac" in m else P.pm_audio(m); x = x - x.mean()
    animals = H2._animals()

    def idx(sci):
        PC.ALT[sci] = back.get(sci) or H.RENAME.get(sci)
        return H.referee_index(sci), B24.IDX.get(sci, B24.IDX.get(back.get(sci, ""), B24.IDX.get(H.RENAME.get(sci, "")))), PC.index(sci)

    def score_all(y):
        y = np.asarray(y, np.float64)
        return H2.scores(y), B24.conf(B24.logits(y.astype(np.float32))[0]).max(0), PC.logits(y)

    def pick(S, U):
        a, c, Lg = S; out = {}; top = Lg.argmax(1)
        for sci in U:
            i, j, k = idx(sci)
            out[sci] = dict(c3=None if i is None else round(float(a[i]), 3), c24=None if j is None else round(float(c[j]), 3),
                            pl=None if k is None else round(float(Lg[:, k].max()), 3), p1=None if k is None else bool((top == k).any()))
        return out

    src = _Z["rows"][m["key"]]; U = sorted(src["plain"].keys()); x0 = np.asarray(x, np.float64); plain = H.level(x0.copy())
    xd = hum.deline(x0); xd = xd[0] if isinstance(xd, tuple) else xd
    base = {"nr_stat": nr.reduce_noise(y=x0, sr=P.SR, stationary=True, prop_decrease=1.0, n_fft=1024),
            "nr_ns": nr.reduce_noise(y=x0, sr=P.SR, stationary=False, prop_decrease=1.0, n_fft=1024)}
    cand = {g: [(f"{g}_fixed", H.level(np.asarray(b, np.float64)[:len(x0)].copy()))] + [(f"{g}_mix{L}", H.level(np.asarray(b, np.float64)[:len(x0)] + 10 ** (L / 20) * x0)) for L in FLOORS]
            for g, b in base.items()}
    cand_scores = {}
    row = dict(key=m["key"], gen={g: {} for g in GENS})
    for sci, d in (src.get("delivered") or {}).items():
        if d.get("mode") != "verified":                        # outside the operating range: identical to SongSieve (pass-through / self-labeled)
            for g in GENS: row["gen"][g][sci] = dict(mode=d.get("mode"), setting=d.get("setting"), scores=d.get("scores"), copied=True)
            continue
        J = H2.jury_for(sci, ("v3", "v24")); ref = {q: round(f(plain), 3) for q, f in J.items()}; say = [q for q in J if ref[q] >= H.BLIND]
        need = {q: round(max([ref[q] - H.KEEP] + [h for h in H2.HOLD if ref[q] >= h]), 3) for q in say}
        for g in GENS:
            chosen = None
            for name, y in cand[g] + [("line-removed", H.level(xd.copy()))]:
                cf = {q: round(J[q](y), 3) for q in say}
                if all(cf[q] >= need[q] for q in say): chosen = (name, y); break
            if chosen is None: chosen = ("unprocessed", plain)
            name, y = chosen
            if name not in cand_scores: cand_scores[name] = pick(score_all(y), U)
            row["gen"][g][sci] = dict(mode="verified", setting=name, scores=cand_scores[name])
    return m["key"], row


_Z = P._Z

if __name__ == "__main__":
    import multiprocessing as mp, random
    from concurrent.futures import ProcessPoolExecutor
    ds = sys.argv[1]; nw = int(sys.argv[2]) if len(sys.argv) > 2 else 6; mp.set_start_method("fork"); os.chdir(P.R)
    W, B = {"ssw": P.ssw_index, "sne": P.sne_index}.get(ds, P.pm_index)(); random.Random(7).shuffle(W); sub = {"ssw": "ext2", "sne": "ext3"}.get(ds, "ext")
    _Z["rows"] = {r["key"]: r for r in json.load(open(P.R + f"/{sub}/prospect_{ds}.json"))}
    W = [m for m in W if m["key"] in _Z["rows"]]
    if os.environ.get("PROSPECT_N"): W = W[:int(os.environ["PROSPECT_N"])]
    dst = P.R + f"/{sub}/prospect_gen_{ds}.json" if not os.environ.get("PROSPECT_N") else P.R + f"/{sub}/prospect_gen_{ds}_trial.json"; part = dst + ".partial.jsonl"; done = {}
    if os.path.exists(part):
        for l in open(part):
            try: k, r = json.loads(l); done[k] = r
            except Exception: pass
    todo = [m for m in W if m["key"] not in done]; print(ds, len(W), "windows,", len(done), "done,", len(todo), "to run,", nw, "workers", flush=True)
    _Z["boxes"] = B
    cnt = mp.Value("i", 0)
    with ProcessPoolExecutor(max_workers=nw, initializer=P.init, initargs=(cnt, int(os.environ.get("PROSPECT_GPU_WORKERS", "0")))) as ex, open(part, "a") as f:
        for n, (k, r) in enumerate(ex.map(job, todo, chunksize=1)):
            f.write(json.dumps([k, r]) + "\n"); f.flush(); done[k] = r
            if n % 50 == 0: print(n, "of", len(todo), time.strftime("%H:%M"), flush=True)
    json.dump([done[m["key"]] for m in W if m["key"] in done], open(dst, "w")); print(len(done), "windows ->", dst)
