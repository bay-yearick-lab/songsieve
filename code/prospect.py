"""Prospective, annotation-independent emulation of the monitoring pipeline on fully annotated soundscape recordings.

Nothing here uses the annotations to choose what is processed. Every recording is cut into consecutive 15 s windows.
For each window:
  1. the detector (BirdNET+ v3.0, the station's regional model) scores the UNPROCESSED window; every animal label at or
     above 0.25 (at most MAXC, highest first) becomes a candidate detection;
  2. SongSieve (hclean2.clean3, final rule) is run once per candidate with the detector's own label, exactly as the
     station does for a detection; the delivered clip is scored by the three classifiers;
  3. for contrast, stationary spectral gating is applied once to the window and scored.
Only afterwards the expert annotations decide which candidate detections were correct (the species has an annotation
box overlapping the window) and which were false. Scores are stored for every candidate species and every annotated
species of the window, before and after, so that precision, recall, false positives, confidence inflation of false
detections and the effect on the other species of the window can all be computed (paper/figures/src/prospect_stats.py).

usage: uv run ... python -I prospect.py powdermill [workers]     -> ext/prospect_powdermill.json (resumable .partial.jsonl)
       PROSPECT_N=200 limits to a seeded random subset of windows (the windows are processed in seeded random order).
"""
import sys, os, json, io, zipfile, random, time
os.environ.setdefault("OMP_NUM_THREADS", "2")
ROOT = os.environ.get("SONGSIEVE_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("SONGSIEVE_MODELS", os.path.join(ROOT, "model"))
os.environ.setdefault("SONGSIEVE_CLEAN_THREADS", "2")
R = os.environ.get("SONGSIEVE_DATA", os.path.join(ROOT, "results"))
sys.path[:0] = [os.path.join(ROOT, "code", "hx"), os.path.join(ROOT, "code", "frozen"), os.path.join(ROOT, "code")]
import numpy as np
SR = 48000; WIN_S = 15.0; MAXC = 6; PROPOSE = 0.25
_Z = {}


def pm_index():
    """Powdermill: list of windows (rec, seg, w) and the annotation boxes of each five-minute segment file."""
    import ext_bench as E
    ann, segs, off = E.annotations(); c2s = E.codes(); W = []; B = {}
    for (rec, seg), s in sorted(segs.items()):
        n = int(s["frames"] / E.FS // WIN_S)
        for w in range(n): W.append(dict(key=f"{rec}_{seg}_{w}", rec=rec, seg=seg, w=w, wav=s["wav"]))
    for a in ann: B.setdefault((a["rec"], a["seg"]), []).append((a["b"], a["e"], a["lo"], a["hi"], c2s[a["code"]]))
    return W, B


def pm_audio(m):
    import ext_bench as E, soundfile as sf
    from scipy.signal import resample_poly
    if _Z.get("wav") != m["wav"]:
        if "zw" not in _Z: _Z["zw"] = zipfile.ZipFile(E.DL + "/wav_Files.zip")
        with _Z["zw"].open(m["wav"]) as f: x, sr = sf.read(io.BytesIO(f.read()), dtype="float32", always_2d=True)
        _Z["wav"] = m["wav"]; _Z["x"] = x[:, 0]; assert sr == E.FS
    a = int(round(m["w"] * WIN_S * E.FS)); y = resample_poly(_Z["x"][a:a + int(WIN_S * E.FS)].astype(np.float64), 160, 147)
    return y[:int(WIN_S * SR)]


def ssw_index():
    """Sapsucker Woods (Kahl et al. 2022, Zenodo 7079380): the 24 one-hour files of ssw_fetch.py (label-independent choice);
    of each file a seeded random 60 of the 240 consecutive 15 s windows. Boxes of unidentified birds (code ????) are kept
    under the name "unidentified" so that windows containing them can be set aside when false detections are counted."""
    import csv, soundfile as sf
    D = R + "/ext2/ssw/dl"; files = [l.strip() for l in open(R + "/ext2/ssw/files.txt") if l.strip()]; W = []; B = {}
    c2s = {r["Species eBird Code"]: r["Scientific Name"] for r in csv.DictReader(open(D + "/species.csv"))}
    for f in files:
        if not os.path.exists(f"{D}/{f}"): continue
        i = sf.info(f"{D}/{f}"); assert i.samplerate == 32000, i.samplerate; n = int(i.frames / i.samplerate // WIN_S); rec = f[:-5]
        for w in sorted(random.Random("ssw" + f).sample(range(n), 60)): W.append(dict(key=f"{rec}_{w}", rec=rec, seg=0, w=w, flac=f"{D}/{f}"))
    for r in csv.DictReader(open(D + "/annotations.csv")):
        if r["Filename"] in files:
            B.setdefault((r["Filename"][:-5], 0), []).append((float(r["Start Time (s)"]), float(r["End Time (s)"]), float(r["Low Freq (Hz)"]), float(r["High Freq (Hz)"]), c2s.get(r["Species eBird Code"], "unidentified")))
    return W, B


def sne_index():
    """Western US / Sierra Nevada (Kahl et al. 2022, Zenodo 7050014; third corpus, never processed before the plan in
    ext3/FROZEN.txt was written): every one of the 33 files; of each, a seeded random 60 consecutive 15-s windows, as for
    Sapsucker Woods. Boxes of unidentified birds are kept as "unidentified"."""
    import csv, soundfile as sf
    D = R + "/ext3/sne/dl/audio"; A = R + "/ext3/sne/dl"; W = []; B = {}
    files = sorted({r["Filename"] for r in csv.DictReader(open(A + "/annotations.csv"))} | {f for f in os.listdir(D) if f.endswith(".flac")})
    c2s = {r["Species eBird Code"]: r["Scientific Name"] for r in csv.DictReader(open(A + "/species.csv"))}
    for f in files:
        if not os.path.exists(f"{D}/{f}"): continue
        i = sf.info(f"{D}/{f}"); assert i.samplerate == 32000, i.samplerate; n = int(i.frames / i.samplerate // WIN_S); rec = f[:-5]
        for w in sorted(random.Random("sne" + f).sample(range(n), min(60, n))): W.append(dict(key=f"{rec}_{w}", rec=rec, seg=0, w=w, flac=f"{D}/{f}"))
    for r in csv.DictReader(open(A + "/annotations.csv")):
        B.setdefault((r["Filename"][:-5], 0), []).append((float(r["Start Time (s)"]), float(r["End Time (s)"]), float(r["Low Freq (Hz)"]), float(r["High Freq (Hz)"]), c2s.get(r["Species eBird Code"], "unidentified")))
    return W, B


def ssw_audio(m):
    import soundfile as sf
    from scipy.signal import resample_poly
    a0, nfr = int(round(m["w"] * WIN_S * 32000)), int(WIN_S * 32000)
    try:
        x, sr = sf.read(m["flac"], start=a0, frames=nfr, dtype="float32", always_2d=True); x = x[:, 0]
    except Exception:          # 5 of the 24 published files stop libsndfile part-way (byte-identical to the Zenodo archive, CRC checked);
        if _Z.get("flac_path") != m["flac"]:   # FFmpeg decodes them completely, and is sample-identical wherever libsndfile succeeds (checked 16 Dec 19:40)
            import av
            with av.open(m["flac"]) as c: _Z["flac_pcm"] = np.concatenate([fr.to_ndarray().reshape(-1) for fr in c.decode(audio=0)])
            _Z["flac_path"] = m["flac"]
        x = _Z["flac_pcm"][a0:a0 + nfr].astype(np.float32) / 32768.0
    return resample_poly(x.astype(np.float64), 3, 2)[:int(WIN_S * SR)]


def job(m):
    import hclean as H, hclean2 as H2, hum, bench as B24, perch as PC, noisereduce as nr
    back = {v: q for q, v in H.RENAME.items()}
    if "deline" not in _Z:                                   # the line remover is the same for every candidate of a window: compute it once
        _Z["deline"] = hum.deline; memo = {}
        def deline(x, *a, **k):
            h = (hash(np.asarray(x).tobytes()), a, tuple(sorted(k.items())))
            if h not in memo: memo.clear(); memo[h] = _Z["deline"](x, *a, **k)
            r = memo[h]; return (r[0].copy(),) + tuple(r[1:]) if isinstance(r, tuple) else r.copy()
        hum.deline = deline
    x = ssw_audio(m) if "flac" in m else pm_audio(m); x = x - x.mean(); t0 = float(m["w"] * WIN_S)
    truth = {}
    for b, e, lo, hi, sci in _Z["boxes"].get((m["rec"], m["seg"]), []):
        d = min(e, t0 + WIN_S) - max(b, t0)
        if d > 0: truth[sci] = round(truth.get(sci, 0.0) + d, 3)
    animals = H2._animals(); name3 = {k: n for k, n in animals}

    def idx(sci):
        PC.ALT[sci] = back.get(sci) or H.RENAME.get(sci)
        return H.verifier_index(sci), B24.IDX.get(sci, B24.IDX.get(back.get(sci, ""), B24.IDX.get(H.RENAME.get(sci, "")))), PC.index(sci)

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

    plain = H.level(x.copy()); S0 = score_all(plain); a0 = S0[0]
    cands = sorted(((float(a0[k]), n) for k, n in animals if a0[k] >= PROPOSE), reverse=True); n_all = len(cands); cands = cands[:MAXC]
    U = sorted((set(truth) - {"unidentified"}) | {n for _, n in cands})
    row = dict(key=m["key"], rec=m["rec"], seg=m["seg"], w=m["w"], truth=truth, n_candidates_all=n_all, candidates=[n for _, n in cands], plain=pick(S0, U))
    row["gate"] = pick(score_all(H.level(nr.reduce_noise(y=x, sr=SR, stationary=True, prop_decrease=1.0, n_fft=1024))), U)
    row["delivered"] = {}
    for _, sci in cands:
        t = time.time(); y, info = H2.clean3(x, sci); dt = time.time() - t
        row["delivered"][sci] = dict(mode=info.get("mode"), setting=info.get("setting"), say=info.get("say"), ref=info.get("ref"), n_tried=len(info.get("tried") or {}),
                                     seconds=round(dt, 2), scores=pick(score_all(y), U))
    return m["key"], row


def init(counter, n_gpu):
    """the first n_gpu workers score on the graphics card (TF32 off, equal to the CPU to 1e-5), the others on the CPU"""
    with counter.get_lock(): k = counter.value; counter.value += 1
    os.environ["SONGSIEVE_GPU"] = "v3.onnx,perch,sep_h.onnx" if k < n_gpu else ""


if __name__ == "__main__":
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    ds = sys.argv[1]; nw = int(sys.argv[2]) if len(sys.argv) > 2 else 6; mp.set_start_method("fork"); os.chdir(R)
    W, B = {"ssw": ssw_index, "sne": sne_index}.get(ds, pm_index)(); random.Random(7).shuffle(W); sub = {"ssw": "ext2", "sne": "ext3"}.get(ds, "ext")
    if os.environ.get("PROSPECT_N"): W = W[:int(os.environ["PROSPECT_N"])]
    dst = R + f"/{sub}/prospect_{ds}.json" if not os.environ.get("PROSPECT_N") else R + f"/{sub}/prospect_{ds}_trial.json"; part = dst + ".partial.jsonl"; done = {}
    if os.path.exists(part):
        for l in open(part):
            try: k, r = json.loads(l); done[k] = r
            except Exception: pass
    todo = [m for m in W if m["key"] not in done]; print(ds, len(W), "windows,", len(done), "done,", len(todo), "to run,", nw, "workers", flush=True)
    _Z["boxes"] = B
    cnt = mp.Value("i", 0)
    with ProcessPoolExecutor(max_workers=nw, initializer=init, initargs=(cnt, int(os.environ.get("PROSPECT_GPU_WORKERS", "0")))) as ex, open(part, "a") as f:
        for n, (k, r) in enumerate(ex.map(job, todo, chunksize=1)):
            f.write(json.dumps([k, r]) + "\n"); f.flush(); done[k] = r
            if n % 50 == 0: print(n, "of", len(todo), flush=True)
    json.dump([done[m["key"]] for m in W if m["key"] in done], open(dst, "w")); print(len(done), "windows ->", dst)
