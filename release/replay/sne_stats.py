"""Pre-specified statistics of the frozen field runs, one corpus at a time: research/ext3/FROZEN.txt (third corpus, Western
US / Sierra Nevada, Kahl et al. 2022, Zenodo 7050014), written BEFORE that corpus's outputs existed and validated on the two
corpora that already had them (Sapsucker Woods 'ssw', Powdermill 'pm').

Input  : research/<sub>/prospect_<ds>.json (prospect.py: unprocessed and SongSieve-delivered scores of every BirdNET+ V3.0
         proposal >= 0.25, at most 6 per 15-s window) and research/<sub>/prospect_gen_<ds>.json (prospect_gen.py: the same
         proposals with stationary ('nr_stat') and non-stationary ('nr_ns') spectral gating inside the identical rule).
Portable replay: inputs under results/, output under release/replay/outputs/.
Unit   : a proposal = (15-s window, BirdNET+ V3.0 species >= 0.25 on the unprocessed window); annotation-matched if the corpus
         has a box of that species (exact name) overlapping the window by > 0 s (as prospect_stats.py). Inference unit: the
         recording file (ssw, sne: one-hour file; pm: five-minute file). Dates from the file name (ssw, sne) or the recording
         number (pm).
Scores : c3 = BirdNET+ V3.0 (verifier 1), c24 = BirdNET v2.4 (verifier 2), p1 = Perch v2 ranks the proposed species top-1
         among all its classes in at least one 5-s window, pl = its largest logit. Thresholds compared in integer thousandths.

PRIMARY (FROZEN.txt; Holm over P1-P3, alpha 0.05):
  P1 Perch v2 annotation-matched top-1 detections, SongSieve minus stationary gating (in the loop), paired
  P2 the same, SongSieve minus non-stationary gating
  P3 Perch v2 annotation-matched net change, SongSieve minus unprocessed
  Two-sided paired file-cluster bootstrap (10,000 replicates, seed 7; a fresh generator per endpoint, one call of
  integers(0, K, K) per replicate, as in primary_ssw.py); p = 2 x min(share <= 0, share >= 0) = primary p.
  File-level sign-flip test beside it (exact if <= 16 files, else 200,000 Monte Carlo sign vectors, seed 7); two-sided
  p = share of |T*| >= |T_obs|. Date level (descriptive): dates ahead / behind / tied, exact date sign-flip p, leave-one-date-out.
GUARANTEE CHECK (deterministic): proposals whose unprocessed score met 0.25 / 0.5 / 0.8 and whose delivered score falls below
  it, for BirdNET+ V3.0 and BirdNET v2.4, SongSieve and both in-loop gating arms (expected 0); fixed stationary gating of the
  window (prospect.py 'gate', not in the loop) as the contrast.
SECONDARY (reported whatever their direction):
  S1 BirdNET+ V3.0 >= 0.8 matched / unmatched, all arms; unprocessed scores over the threshold grid 0.75 ... 0.80; the raw
     threshold equal in unmatched count to SongSieve and the raw threshold equal in total count (annotation-free); thresholds
     transported unchanged from the other corpora (0.78 for sne, as FROZEN.txt; for ssw / pm the other corpus's values);
     paired file bootstrap of SongSieve >= 0.8 minus each raw comparator; operating curves (best matched at a fixed
     unmatched budget, each arm sweeping its own threshold).
  S1b two-stage system: V3.0 proposal at threshold t, confirmed when Perch v2 ranks the proposed species top-1,
     both on the same audio; unprocessed at 0.8, at the re-tuned raw thresholds and at the raw threshold giving SongSieve's
     confirmed-unmatched count; SongSieve and both gating arms at 0.8; paired file bootstrap and date counts; what no raw
     threshold can produce (confirmations Perch gives only on the delivered clip).
  S2 presence records: species-by-file and species-by-date records (matched = species annotated in the sampled windows of
     that file / date), V3.0 >= 0.8, Perch top-1 and the two-stage rule, all arms; species gaining / losing records; rare
     species (<= 5 annotated windows in the sample).
  S3 newly promoted precision; unmatched detections per hour; bird-only sensitivity (taxon class from research/ds/taxonomy.csv;
     frogs, insects, mammals, fish and sound labels excluded) of P1-P3 and S1.
  S4 per-species concentration of the Perch change (species up / down / unchanged; top-3 share; leave-top-3-out), for
     SongSieve minus unprocessed and minus each gating arm.
  Diagnostics: annotation names absent from the V3.0 labels; synonym-aware matching sensitivity.
Portable replay; run via run.py. The original script is preserved under code/frozen/."""
import sys, os, re, json, csv, collections, math
from pathlib import Path
import numpy as np

DS = sys.argv[1] if __name__ == "__main__" else "ssw"
assert DS in ("ssw", "pm", "sne"), DS
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
R = str(ROOT / "results") + "/"
SRC = {"ssw": ("ext2/prospect_ssw.json", "ext2/prospect_gen_ssw.json"), "pm": ("ext/prospect_powdermill.json", "ext/prospect_gen_pm.json"),
       "sne": ("ext3/prospect_sne.json", "ext3/prospect_gen_sne.json")}
OUT = str(HERE / "outputs" / f"stats_{DS}")
NB = 10000; NFLIP = 200000; SEED = 7
ARMS = ("unprocessed", "SongSieve", "nr_stat", "nr_ns")              # in-loop arms + unprocessed; 'gate_fixed' only in the guarantee check
GRID = (750, 770, 775, 777, 780, 790, 800)                            # threshold grid, thousandths
TRANSPORT_SNE = 780                                                   # FROZEN.txt: 0.78 raw threshold transported unchanged
SYN = {"Accipiter cooperii": "Astur cooperii", "Accipiter gentilis": "Astur atricapillus", "Dryobates villosus": "Leuconotopicus villosus",
       "Larus argentatus": "Larus smithsonianus", "Setophaga petechia": "Setophaga aestiva"}   # annotation name -> V3.0 name
NONSP = {"unknown", "unidentified"}
LINES = []


def P(*a):
    s = " ".join(str(x) for x in a); print(s); LINES.append(s)


fp = lambda p: "unresolved (0 of 10,000 replicates)" if p == 0 else f"= {p:.3g}"
milli = lambda v: None if v is None else int(round(1000 * v))
TAX = {r["sci_name"]: r["class_name"] for r in csv.DictReader(open(R + "ds/taxonomy.csv"))}
EXTRA_BIRDS = {"Icterus bullockiorum", "Nannus hiemalis"}             # V3.0 bird labels absent from taxonomy.csv under these names
is_bird = lambda s: TAX.get(s) == "aves" or s in EXTRA_BIRDS


def load(ds, synonyms=False):
    """proposal table of corpus ds: one dict per proposal with every arm's scores; plus window-level annotation sets"""
    s_path, g_path = (R + p for p in SRC[ds])
    rows = json.load(open(s_path)); gates = json.load(open(g_path))
    G = {r["key"]: r for r in gates}
    if len(G) != len(gates) or len(rows) != len(G) or {r["key"] for r in rows} != G.keys():
        raise ValueError(f"{ds}: duplicate or unpaired clips")
    props, wins, missing = [], [], 0
    for r in rows:
        if r.get("skip"): raise ValueError(f"{ds}: skipped clip {r['key']}")
        f = r["rec"] if ds != "pm" else f"{r['rec']}_{r['seg']}"
        day = re.search(r"(20\d{6})", str(r["rec"])).group(1) if ds != "pm" else str(r["rec"])
        ann = {s for s, t in (r.get("truth") or {}).items() if (t or 0) > 0 and s not in NONSP}
        if synonyms: ann = {SYN.get(s, s) for s in ann}
        wins.append(dict(key=r["key"], f=f, day=day, ann=ann))
        gr = G.get(r["key"])
        for sp in r.get("candidates") or []:
            b = (r.get("plain") or {}).get(sp); d = (r.get("delivered") or {}).get(sp)
            if not b or not d or sp not in gr["gen"]["nr_stat"] or sp not in gr["gen"]["nr_ns"]:
                raise ValueError(f"{ds}: missing arm for {r['key']} {sp}")
            sc = {"unprocessed": b, "SongSieve": d["scores"][sp], "nr_stat": gr["gen"]["nr_stat"][sp]["scores"][sp], "nr_ns": gr["gen"]["nr_ns"][sp]["scores"][sp],
                  "gate_fixed": (r.get("gate") or {}).get(sp) or {}}
            for arm in ARMS:
                for metric in ("c3", "c24", "p1"):
                    if metric not in sc[arm] or (sc[arm][metric] is None and (metric == "c3" or b[metric] is not None)):
                        raise ValueError(f"{ds}: missing {metric} in {arm} for {r['key']} {sp}")
            st = {"SongSieve": d.get("setting"), "nr_stat": gr["gen"]["nr_stat"][sp].get("setting"), "nr_ns": gr["gen"]["nr_ns"][sp].get("setting")}
            props.append(dict(key=r["key"], f=f, day=day, sp=sp, m=sp in ann, bird=is_bird(sp), mode=d.get("mode"), setting=st,
                              c3={a: milli(sc[a].get("c3")) for a in sc}, c24={a: milli(sc[a].get("c24")) for a in sc},
                              p1={a: bool(sc[a].get("p1")) for a in sc}, pl={a: sc[a].get("pl") for a in sc}))
    return props, wins, missing


def arrays(props):
    A = dict(m=np.array([p["m"] for p in props]), bird=np.array([p["bird"] for p in props]))
    for a in ARMS + ("gate_fixed",):
        A["c3_" + a] = np.array([p["c3"][a] if p["c3"][a] is not None else -1 for p in props])
        A["c24_" + a] = np.array([p["c24"][a] if p["c24"][a] is not None else -1 for p in props])
        A["p1_" + a] = np.array([p["p1"][a] for p in props])
    return A


ALLKEYS = {}                                                          # every file / date of the window sample (a file without proposals is a cluster with 0)


def clusters(props, unit):
    keys = sorted(set(ALLKEYS.get(unit, ())) | {p[unit] for p in props}); ix = {k: i for i, k in enumerate(keys)}
    return keys, np.array([ix[p[unit]] for p in props])


def boot(per_item, cid, K, nb=NB, seed=SEED):
    """paired cluster bootstrap of sum(per_item): cluster totals, fresh generator, one integers(0,K,K) call per replicate"""
    Dc = np.bincount(cid, weights=per_item.astype(float), minlength=K); rng = np.random.default_rng(seed)
    B = np.array([Dc[rng.integers(0, K, K)].sum() for _ in range(nb)])
    return dict(est=int(round(Dc.sum())), ci=[float(np.percentile(B, 2.5)), float(np.percentile(B, 97.5))],
                p=float(min(1.0, 2 * min((B <= 0).mean(), (B >= 0).mean()))), clusters=K, replicates=nb)


def signflip(per_item, cid, K, seed=SEED):
    Dc = np.bincount(cid, weights=per_item.astype(float), minlength=K); obs = Dc.sum()
    if K <= 16: S = ((np.arange(2 ** K)[:, None] >> np.arange(K)) & 1) * 2 - 1; exact = True
    else: S = np.random.default_rng(seed).choice([-1, 1], size=(NFLIP, K)); exact = False
    T = S @ Dc
    return dict(p=float((np.abs(T) >= abs(obs) - 1e-9).mean()), exact=exact, clusters=K, positive=int((Dc > 0).sum()), negative=int((Dc < 0).sum()), zero=int((Dc == 0).sum()))


def date_level(per_item, props):
    keys, cid = clusters(props, "day"); K = len(keys); Dd = np.bincount(cid, weights=per_item.astype(float), minlength=K); obs = Dd.sum()
    sf = signflip(per_item, cid, K)
    return dict(dates=K, ahead=int((Dd > 0).sum()), behind=int((Dd < 0).sum()), tied=int((Dd == 0).sum()), per_date={k: int(v) for k, v in zip(keys, Dd)},
                signflip_p=sf["p"], signflip_exact=sf["exact"], smallest_possible_p=float(2.0 / 2 ** K) if K <= 16 else None,
                leave_one_date_out=[int(obs - Dd.max()), int(obs - Dd.min())])


def holm(ps):
    order = np.argsort(ps); adj = [None] * len(ps); run = 0.0
    for rank, k in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[k])); adj[k] = run
    return adj


def primaries(props, A, label):
    fk, fid = clusters(props, "f"); K = len(fk); m = A["m"]
    E = {"P1 Perch matched, SongSieve minus stationary gating (in the loop)": (A["p1_SongSieve"].astype(int) - A["p1_nr_stat"].astype(int)) * m,
         "P2 Perch matched, SongSieve minus non-stationary gating (in the loop)": (A["p1_SongSieve"].astype(int) - A["p1_nr_ns"].astype(int)) * m,
         "P3 Perch matched net change, SongSieve minus unprocessed": (A["p1_SongSieve"].astype(int) - A["p1_unprocessed"].astype(int)) * m}
    out = {}
    for n, e in E.items():
        out[n] = dict(bootstrap_file=boot(e, fid, K), signflip_file=signflip(e, fid, K), date_level=date_level(e, props))
    adj = holm([o["bootstrap_file"]["p"] for o in out.values()])
    for (n, o), h in zip(out.items(), adj): o["p_holm"] = h
    P(f"PRIMARY ENDPOINTS ({label}; {len(props)} proposals, {int(m.sum())} matched, {K} files)")
    for n, o in out.items():
        b, s, d = o["bootstrap_file"], o["signflip_file"], o["date_level"]
        P(f"  {n}: {b['est']:+d}  file-bootstrap 95% CI [{b['ci'][0]:.0f}, {b['ci'][1]:.0f}]  p {fp(b['p'])}  Holm p {fp(o['p_holm'])} | file sign-flip p = {s['p']:.4g}{' (none of 200,000 at least as extreme)' if s['p'] == 0 else ''} "
          f"({'exact' if s['exact'] else 'Monte Carlo'}; files +{s['positive']}/-{s['negative']}/0:{s['zero']}) | dates ahead {d['ahead']}, behind {d['behind']}, tied {d['tied']} of {d['dates']}; "
          f"exact date sign-flip p = {d['signflip_p']:.4g} (smallest possible {d['smallest_possible_p']}); leave-one-date-out {d['leave_one_date_out']}")
    return out


def counts(A, sel, det):
    m = A["m"][sel]; d = det[sel]
    return dict(matched=int((d & m).sum()), unmatched=int((d & ~m).sum()))


def det_v1(A, arm, t): return A["c3_" + arm] >= t


def thresholds(A):
    """equal-unmatched and equal-count raw V3.0 thresholds against SongSieve >= 0.8 (prospect_stats.py definitions)"""
    m = A["m"]; raw = A["c3_unprocessed"]; ss = A["c3_SongSieve"] >= 800
    nS = int(ss.sum()); fpS = int((ss & ~m).sum())
    t_count = int(np.sort(raw)[::-1][nS - 1]) if 0 < nS <= len(raw) else 1000
    vals = sorted(set(raw.tolist()), reverse=True)
    t_unm = min([t for t in vals if int(((raw >= t) & ~m).sum()) <= fpS] or [1000])
    return dict(equal_unmatched=t_unm, equal_count=t_count, songsieve_detections=nS, songsieve_unmatched=fpS)


def best_at_budget(score, m, extra, budget):
    """best matched count with unmatched <= budget over thresholds t on `score` (detection = score >= t & extra)"""
    vals = sorted(set(score[extra].tolist()), reverse=True); best = (0, 0, None)
    for t in vals:
        d = (score >= t) & extra; u = int((d & ~m).sum())
        if u > budget: break
        mm = int((d & m).sum())
        if mm >= best[0]: best = (mm, u, t)
    return dict(matched=best[0], unmatched=best[1], threshold=best[2], budget=budget)


def fast_curve(score, extra, m, budgets):
    """best matched count with unmatched <= b for each budget b (same result as best_at_budget, vectorized)"""
    s = score[extra]; mm = m[extra]
    if len(s) == 0: return np.zeros(len(budgets))
    o = np.argsort(-s, kind="stable"); s = s[o]; mm = mm[o]
    last = np.r_[s[1:] != s[:-1], True]; M = np.cumsum(mm)[last]; U = np.cumsum(~mm)[last]
    k = np.searchsorted(U, np.asarray(budgets), side="right") - 1
    return np.where(k >= 0, M[np.maximum(k, 0)], 0)


def curve_boot(props, A, extra_of, score_of, budgets, at, nb=NB, seed=SEED):
    """paired file-cluster bootstrap of the operating-curve difference SongSieve minus comparator (each arm re-optimizes its
    own threshold in every replicate): mean difference over the budget range, and the difference at budget `at`"""
    fk, fid = clusters(props, "f"); K = len(fk); members = [np.where(fid == j)[0] for j in range(K)]; rng = np.random.default_rng(seed)
    budgets = np.asarray(list(budgets)); ia = int(np.where(budgets == at)[0][0]) if at in budgets else None; out = {}
    reps = {b_: [] for b_ in ("unprocessed", "nr_stat", "nr_ns")}
    def curves(I):
        sub = {k_: v[I] for k_, v in A.items()}
        return {a: fast_curve(score_of(sub, a), extra_of(sub, a), sub["m"], budgets) for a in ARMS}
    c0 = curves(np.arange(len(props)))
    for _ in range(nb):
        I = np.concatenate([members[j] for j in rng.integers(0, K, K)]); c = curves(I)
        for b_ in reps: d = c["SongSieve"] - c[b_]; reps[b_].append((d.mean(), d[ia] if ia is not None else np.nan))
    for b_, v in reps.items():
        v = np.array(v); d0 = c0["SongSieve"] - c0[b_]
        out[f"SongSieve minus {b_}"] = dict(mean_over_budgets=float(d0.mean()), mean_ci=[float(np.percentile(v[:, 0], 2.5)), float(np.percentile(v[:, 0], 97.5))],
                                            mean_p=float(min(1, 2 * min((v[:, 0] <= 0).mean(), (v[:, 0] >= 0).mean()))),
                                            at_budget=at, at_budget_diff=float(d0[ia]) if ia is not None else None,
                                            at_budget_ci=[float(np.nanpercentile(v[:, 1], 2.5)), float(np.nanpercentile(v[:, 1], 97.5))] if ia is not None else None,
                                            at_budget_p=float(min(1, 2 * min((v[:, 1] <= 0).mean(), (v[:, 1] >= 0).mean()))) if ia is not None else None)
    return out


def budget_sweep(A, extra_of, score_of, budgets):
    """best matched count at each unmatched budget, every arm sweeping its own threshold; and how often SongSieve is ahead"""
    m = A["m"]; o = {a: [best_at_budget(score_of(a), m, extra_of(a), b)["matched"] for b in budgets] for a in ARMS}
    cmp_ = {}
    for b_ in ("unprocessed", "nr_stat", "nr_ns"):
        d = np.array(o["SongSieve"]) - np.array(o[b_]); cmp_[f"SongSieve vs {b_}"] = dict(ahead=int((d > 0).sum()), tied=int((d == 0).sum()), behind=int((d < 0).sum()), median_difference=float(np.median(d)))
    return dict(budgets=list(budgets), matched=o, comparison=cmp_)


def threshold_comparators(A, props, hours, transported):
    """S1 / R6-T: grid, comparators, transported thresholds, curves"""
    m = A["m"]; fk, fid = clusters(props, "f"); K = len(fk); o = dict(grid={}, arms_at_0_8={}, comparators={}, transported={}, paired={}, curves={})
    for t in GRID: o["grid"][f"{t / 1000:.3f}"] = counts(A, slice(None), det_v1(A, "unprocessed", t))
    for a in ARMS: o["arms_at_0_8"][a] = counts(A, slice(None), det_v1(A, a, 800)); o["arms_at_0_8"][a]["unmatched_per_hour"] = round(o["arms_at_0_8"][a]["unmatched"] / hours, 2)
    th = thresholds(A); o["thresholds"] = th
    for nm, t in (("equal_unmatched", th["equal_unmatched"]), ("equal_count_annotation_free", th["equal_count"])):
        c = counts(A, slice(None), det_v1(A, "unprocessed", t)); c["threshold"] = t / 1000; o["comparators"][nm] = c
    for nm, t in transported.items():
        c = counts(A, slice(None), det_v1(A, "unprocessed", t)); c["threshold"] = t / 1000; o["transported"][nm] = c
    ss = det_v1(A, "SongSieve", 800)
    comps = {"raw 0.8": 800, f"raw equal-unmatched {th['equal_unmatched'] / 1000:.3f}": th["equal_unmatched"], f"raw equal-count {th['equal_count'] / 1000:.3f}": th["equal_count"]}
    comps.update({f"raw transported {k} {t / 1000:.3f}": t for k, t in transported.items()})
    for nm, t in comps.items():
        r = det_v1(A, "unprocessed", t)
        o["paired"][f"SongSieve 0.8 minus {nm}"] = dict(matched=boot((ss.astype(int) - r.astype(int)) * m, fid, K), unmatched=boot((ss.astype(int) - r.astype(int)) * ~m, fid, K))
    for a in ("nr_stat", "nr_ns"):
        g = det_v1(A, a, 800)
        o["paired"][f"SongSieve 0.8 minus {a} 0.8"] = dict(matched=boot((ss.astype(int) - g.astype(int)) * m, fid, K), unmatched=boot((ss.astype(int) - g.astype(int)) * ~m, fid, K))
    allp = np.ones(len(m), bool)
    for budget_name, budget in (("SongSieve 0.8 unmatched", th["songsieve_unmatched"]), ("unprocessed 0.8 unmatched", o["arms_at_0_8"]["unprocessed"]["unmatched"])):
        o["curves"][budget_name] = {a: best_at_budget(A["c3_" + a], m, allp, budget) for a in ARMS}
    hi = max(3 * th["songsieve_unmatched"], 10); o["budget_sweep"] = budget_sweep(A, lambda a: allp, lambda a: A["c3_" + a], range(1, hi + 1))
    P(f"S1 / R6-T  BirdNET+ V3.0 (matched / unmatched); {hours} h")
    P("  unprocessed grid: " + "; ".join(f"{k}: {v['matched']} / {v['unmatched']}" for k, v in o["grid"].items()))
    P("  arms at 0.8: " + "; ".join(f"{a}: {v['matched']} / {v['unmatched']} ({v['unmatched_per_hour']}/h)" for a, v in o["arms_at_0_8"].items()))
    P(f"  raw at equal unmatched (t = {th['equal_unmatched'] / 1000:.3f}): {o['comparators']['equal_unmatched']['matched']} / {o['comparators']['equal_unmatched']['unmatched']}; "
      f"raw at equal total count, annotation-free (t = {th['equal_count'] / 1000:.3f}; inclusive of ties): {o['comparators']['equal_count_annotation_free']['matched']} / {o['comparators']['equal_count_annotation_free']['unmatched']} "
      f"(SongSieve {th['songsieve_detections']} detections)")
    P("  transported unchanged: " + "; ".join(f"{k} (t = {v['threshold']:.3f}): {v['matched']} / {v['unmatched']}" for k, v in o["transported"].items()))
    for k, v in o["paired"].items():
        P(f"  paired {k}: matched {v['matched']['est']:+d} [{v['matched']['ci'][0]:.0f}, {v['matched']['ci'][1]:.0f}] p {fp(v['matched']['p'])}; unmatched {v['unmatched']['est']:+d} [{v['unmatched']['ci'][0]:.0f}, {v['unmatched']['ci'][1]:.0f}]")
    for b, v in o["curves"].items():
        P(f"  operating curve, best matched with unmatched <= {b} ({v['unprocessed']['budget']}), each arm at its own best threshold: " + "; ".join(f"{a} {x['matched']} (t = {x['threshold'] / 1000 if x['threshold'] is not None else None})" for a, x in v.items()))
    o["curve_bootstrap"] = curve_boot(props, A, lambda S, a: np.ones(len(S["m"]), bool), lambda S, a: S["c3_" + a], range(1, hi + 1), th["songsieve_unmatched"])
    for k, v in o["curve_bootstrap"].items():
        P(f"  operating-curve bootstrap {k}: mean difference over budgets 1..{hi} {v['mean_over_budgets']:+.1f} [{v['mean_ci'][0]:.1f}, {v['mean_ci'][1]:.1f}] p {fp(v['mean_p'])}; at budget {v['at_budget']}: " + (f"{v['at_budget_diff']:+.0f} [{v['at_budget_ci'][0]:.0f}, {v['at_budget_ci'][1]:.0f}] p {fp(v['at_budget_p'])}" if v['at_budget_diff'] is not None else "n/a"))
    P(f"  operating-curve sweep over unmatched budgets 1..{hi}: " + "; ".join(f"{k}: ahead {v['ahead']}, tied {v['tied']}, behind {v['behind']} (median difference {v['median_difference']:+.1f})" for k, v in o["budget_sweep"]["comparison"].items()))
    return o


def two_stage_system(A, props, transported, th):
    """S1b / R6-2S: two-stage system, V3.0 proposal >= t confirmed by Perch v2 top-1 on the same audio"""
    m = A["m"]; fk, fid = clusters(props, "f"); K = len(fk)
    conf = lambda arm, t: (A["c3_" + arm] >= t) & A["p1_" + arm]
    sys_ = {"(b) unprocessed 0.8": conf("unprocessed", 800), f"(a1) unprocessed re-tuned equal-count {th['equal_count'] / 1000:.3f}": conf("unprocessed", th["equal_count"]),
            f"(a2) unprocessed re-tuned equal-unmatched {th['equal_unmatched'] / 1000:.3f}": conf("unprocessed", th["equal_unmatched"])}
    for k, t in transported.items(): sys_[f"(a3) unprocessed transported {k} {t / 1000:.3f}"] = conf("unprocessed", t)
    sys_["(c) SongSieve 0.8"] = conf("SongSieve", 800); sys_["(d1) stationary gating 0.8"] = conf("nr_stat", 800); sys_["(d2) non-stationary gating 0.8"] = conf("nr_ns", 800)
    o = dict(systems={k: counts(A, slice(None), v) for k, v in sys_.items()})
    c = sys_["(c) SongSieve 0.8"]; cU = int((c & ~m).sum())
    # raw threshold equalizing CONFIRMED unmatched with (c)
    raw = A["c3_unprocessed"]; vals = sorted(set(raw.tolist()), reverse=True); pts = []
    for t in vals:
        d = (raw >= t) & A["p1_unprocessed"]; pts.append((t, int((d & m).sum()), int((d & ~m).sum())))
    eq = [p for p in pts if p[2] == cU]
    if eq: t_eq = min(p[0] for p in eq); o["raw_at_equal_confirmed_unmatched"] = dict(attainable=True, threshold=t_eq / 1000, matched=max(p[1] for p in eq if p[0] == t_eq), unmatched=cU)
    else:
        lo = max([p for p in pts if p[2] < cU], key=lambda p: p[2], default=None); hi = min([p for p in pts if p[2] > cU], key=lambda p: p[2], default=None)
        o["raw_at_equal_confirmed_unmatched"] = dict(attainable=False, below=lo, above=hi)
    if eq: sys_[f"(a4) unprocessed at equal confirmed unmatched {t_eq / 1000:.3f}"] = conf("unprocessed", t_eq); o["systems"][f"(a4) unprocessed at equal confirmed unmatched {t_eq / 1000:.3f}"] = counts(A, slice(None), sys_[f"(a4) unprocessed at equal confirmed unmatched {t_eq / 1000:.3f}"])
    # paired file bootstrap (c) minus each other system; date counts
    o["paired"] = {}
    for k, v in sys_.items():
        if k == "(c) SongSieve 0.8": continue
        dm = (c.astype(int) - v.astype(int)) * m; du = (c.astype(int) - v.astype(int)) * ~m
        o["paired"][f"(c) minus {k}"] = dict(matched=boot(dm, fid, K), unmatched=boot(du, fid, K), matched_date_level=date_level(dm, props), matched_signflip_file=signflip(dm, fid, K))
    # what a threshold cannot change: Perch on the unprocessed audio does not depend on any BirdNET threshold
    o["ceiling_raw_any_threshold"] = counts(A, slice(None), (raw >= 250) & A["p1_unprocessed"])
    o["confirmed_only_on_delivered_clip"] = {a: dict(matched=int((conf(a, 800) & ~A["p1_unprocessed"] & m).sum()), unmatched=int((conf(a, 800) & ~A["p1_unprocessed"] & ~m).sum()),
                                                     of_matched=int((conf(a, 800) & m).sum())) for a in ("SongSieve", "nr_stat", "nr_ns")}
    o["confirmed_on_raw_lost_on_delivered_proposal_level"] = {a: dict(matched=int((A["p1_unprocessed"] & ~A["p1_" + a] & m).sum()), unmatched=int((A["p1_unprocessed"] & ~A["p1_" + a] & ~m).sum())) for a in ("SongSieve", "nr_stat", "nr_ns")}
    # operating curves of the two-stage system: best confirmed matched at a fixed confirmed-unmatched budget, each arm sweeping its own V3.0 threshold
    allp = np.ones(len(m), bool); o["curves"] = {}
    for bn, budget in (("(c) confirmed unmatched", cU), ("(b) confirmed unmatched", int((sys_["(b) unprocessed 0.8"] & ~m).sum()))):
        o["curves"][bn] = {a: best_at_budget(np.where(A["p1_" + a], A["c3_" + a], -1), m, A["p1_" + a], budget) for a in ARMS}
    hi = max(3 * cU, 10); o["budget_sweep"] = budget_sweep(A, lambda a: A["p1_" + a], lambda a: np.where(A["p1_" + a], A["c3_" + a], -1), range(1, hi + 1))
    P("S1b / R6-2S  two-stage: BirdNET+ V3.0 >= t AND Perch v2 top-1 for the proposed species, same audio (confirmed matched / unmatched)")
    for k, v in o["systems"].items(): P(f"  {k}: {v['matched']} / {v['unmatched']}")
    P(f"  raw threshold at (c)'s confirmed-unmatched count ({cU}): {o['raw_at_equal_confirmed_unmatched']}")
    for k, v in o["paired"].items():
        d = v["matched_date_level"]
        P(f"  paired {k}: matched {v['matched']['est']:+d} [{v['matched']['ci'][0]:.0f}, {v['matched']['ci'][1]:.0f}] p {fp(v['matched']['p'])} (file sign-flip p = {v['matched_signflip_file']['p']:.3g}); "
          f"unmatched {v['unmatched']['est']:+d} [{v['unmatched']['ci'][0]:.0f}, {v['unmatched']['ci'][1]:.0f}]; dates ahead {d['ahead']} / behind {d['behind']} / tied {d['tied']} (exact date p = {d['signflip_p']:.3g}; LODO {d['leave_one_date_out']})")
    P(f"  ceiling for ANY raw BirdNET threshold (all proposals >= 0.25, Perch top-1 on unprocessed audio): {o['ceiling_raw_any_threshold']}")
    P(f"  confirmed at 0.8 on the delivered clip but NOT by Perch on the unprocessed audio (no raw threshold can produce these): {o['confirmed_only_on_delivered_clip']}")
    P(f"  proposals confirmed by Perch on unprocessed audio but not on the delivered clip (any V3.0 score): {o['confirmed_on_raw_lost_on_delivered_proposal_level']}")
    for b, v in o["curves"].items():
        P(f"  two-stage operating curve, best confirmed matched with confirmed unmatched <= {b} ({v['unprocessed']['budget']}): " + "; ".join(f"{a} {x['matched']} (t = {x['threshold'] / 1000 if x['threshold'] is not None else None})" for a, x in v.items()))
    o["curve_bootstrap"] = curve_boot(props, A, lambda S, a: S["p1_" + a], lambda S, a: np.where(S["p1_" + a], S["c3_" + a], -1), range(1, hi + 1), cU)
    for k, v in o["curve_bootstrap"].items():
        P(f"  two-stage operating-curve bootstrap {k}: mean difference over budgets 1..{hi} {v['mean_over_budgets']:+.1f} [{v['mean_ci'][0]:.1f}, {v['mean_ci'][1]:.1f}] p {fp(v['mean_p'])}; at budget {v['at_budget']}: " + (f"{v['at_budget_diff']:+.0f} [{v['at_budget_ci'][0]:.0f}, {v['at_budget_ci'][1]:.0f}] p {fp(v['at_budget_p'])}" if v['at_budget_diff'] is not None else "n/a"))
    P(f"  two-stage operating-curve sweep over confirmed-unmatched budgets 1..{hi}: " + "; ".join(f"{k}: ahead {v['ahead']}, tied {v['tied']}, behind {v['behind']} (median difference {v['median_difference']:+.1f})" for k, v in o["budget_sweep"]["comparison"].items()))
    return o


def presence_records(A, props, wins, eq_count_t):
    """S2 / R6-P: presence records by file and by date"""
    annwin = collections.Counter(s for w in wins for s in w["ann"])
    rare = {s for s, n in annwin.items() if n <= 5}
    ann_unit = {u: collections.defaultdict(set) for u in ("f", "day")}
    for w in wins:
        for u in ("f", "day"): ann_unit[u][w[u]] |= w["ann"]
    rules = {"V3.0 >= 0.8": lambda a: A["c3_" + a] >= 800, "Perch top-1": lambda a: A["p1_" + a], "two-stage (V3.0 >= 0.8 and Perch top-1)": lambda a: (A["c3_" + a] >= 800) & A["p1_" + a]}
    o = dict(annotated_species=len(annwin), rare_species=sorted(rare), rare_definition="<= 5 annotated windows in the sample", by={})
    fk, fid = clusters(props, "f"); K = len(fk)
    for u in ("f", "day"):
        ou = o["by"][{"f": "file", "day": "date"}[u]] = dict(annotated_records=sum(len(v) for v in ann_unit[u].values()), rules={})
        for rn, rule in rules.items():
            arms = {a: rule(a) for a in ARMS}
            if rn == "V3.0 >= 0.8": arms[f"unprocessed equal-count {eq_count_t / 1000:.3f}"] = A["c3_unprocessed"] >= eq_count_t
            if rn.startswith("two-stage"): arms[f"unprocessed equal-count {eq_count_t / 1000:.3f}"] = (A["c3_unprocessed"] >= eq_count_t) & A["p1_unprocessed"]
            rec = {}
            for a, d in arms.items():
                R_ = {(props[i][u], props[i]["sp"]) for i in np.where(d)[0]}
                mt = {x for x in R_ if x[1] in ann_unit[u][x[0]]}; um = R_ - mt
                rec[a] = dict(matched=len(mt), unmatched=len(um), species_matched=len({x[1] for x in mt}), species_unmatched_only=len({x[1] for x in um} - {x[1] for x in mt}),
                              rare_matched=len({x for x in mt if x[1] in rare}), rare_species_with_record=sorted({x[1] for x in mt if x[1] in rare}), _set=mt, _um=um)
            base = rec["unprocessed"]
            for a, v in rec.items():
                if a == "unprocessed": continue
                gain = collections.Counter(s for _, s in v["_set"] - base["_set"]); loss = collections.Counter(s for _, s in base["_set"] - v["_set"])
                v["vs_unprocessed"] = dict(records_gained=sum(gain.values()), records_lost=sum(loss.values()),
                                           species_gaining=dict(sorted(((s, gain[s] - loss[s]) for s in set(gain) | set(loss) if gain[s] > loss[s]), key=lambda x: -x[1])),
                                           species_losing=dict(sorted(((s, gain[s] - loss[s]) for s in set(gain) | set(loss) if gain[s] < loss[s]), key=lambda x: x[1])),
                                           unmatched_gained=len(v["_um"] - base["_um"]), unmatched_lost=len(base["_um"] - v["_um"]))
            if u == "f":                                                           # file-cluster bootstrap of record differences
                def per_file(a): return np.bincount([fk.index(x[0]) for x in rec[a]["_set"]], minlength=K).astype(float)
                for a, bname in (("SongSieve", "unprocessed"), ("SongSieve", "nr_stat"), ("SongSieve", "nr_ns")):
                    Dc = per_file(a) - per_file(bname); rng = np.random.default_rng(SEED); B = np.array([Dc[rng.integers(0, K, K)].sum() for _ in range(NB)])
                    rec[a][f"matched_records_minus_{bname}"] = dict(est=int(Dc.sum()), ci=[float(np.percentile(B, 2.5)), float(np.percentile(B, 97.5))], p=float(min(1, 2 * min((B <= 0).mean(), (B >= 0).mean()))))
            for v in rec.values(): v.pop("_set"); v.pop("_um")
            ou["rules"][rn] = rec
    P(f"S2 / R6-P  presence records (matched = species annotated in the sampled windows of that file / date); {o['annotated_species']} annotated species, {len(rare)} rare (<= 5 annotated windows)")
    for un, ou in o["by"].items():
        P(f"  species-by-{un} ({ou['annotated_records']} annotated records):")
        for rn, rec in ou["rules"].items():
            P(f"    {rn}: " + "; ".join(f"{a} {v['matched']} matched / {v['unmatched']} unmatched (rare {v['rare_matched']})" for a, v in rec.items()))
            for a, v in rec.items():
                if "vs_unprocessed" in v:
                    w = v["vs_unprocessed"]
                    P(f"      {a} vs unprocessed: +{w['records_gained']} / -{w['records_lost']} matched records; unmatched +{w['unmatched_gained']} / -{w['unmatched_lost']}; species gaining {w['species_gaining']}; losing {w['species_losing']}"
                      + "".join(f"; {k} {x['est']:+d} [{x['ci'][0]:.0f}, {x['ci'][1]:.0f}] p = {x['p']:.3g}" for k, x in v.items() if k.startswith("matched_records_minus")))
    return o


def s3(A, props, hours):
    m = A["m"]; o = {}
    for a in ("SongSieve", "nr_stat", "nr_ns"):
        g = (A["c3_" + a] >= 800) & (A["c3_unprocessed"] < 800)
        o[a] = dict(newly_promoted=int(g.sum()), newly_promoted_matched=int((g & m).sum()), precision_pct=round(100 * float((g & m).sum()) / max(1, int(g.sum())), 1))
    o["unmatched_per_hour_v1_0_8"] = {a: round(int(((A["c3_" + a] >= 800) & ~m).sum()) / hours, 2) for a in ARMS}
    P("S3  newly promoted V3.0 >= 0.8 detections (precision = annotation-matched share): " + "; ".join(f"{a} {v['newly_promoted_matched']}/{v['newly_promoted']} = {v['precision_pct']}%" for a, v in o.items() if isinstance(v, dict) and "newly_promoted" in v))
    P(f"    unmatched V3.0 >= 0.8 per hour: {o['unmatched_per_hour_v1_0_8']}")
    return o


def s4(A, props):
    m = A["m"]; o = {}
    for b in ("unprocessed", "nr_stat", "nr_ns"):
        d = (A["p1_SongSieve"].astype(int) - A["p1_" + b].astype(int)) * m; per = collections.Counter()
        sps = sorted({props[i]["sp"] for i in np.where(m)[0]})
        for i in np.where(m)[0]: per[props[i]["sp"]] += int(d[i])
        tot = int(d.sum()); top = sorted(per.items(), key=lambda x: -x[1])[:3]; t3 = sum(v for _, v in top)
        o[f"SongSieve minus {b}"] = dict(total=tot, species_with_matched_proposals=len(sps), up=sum(per[s] > 0 for s in sps), down=sum(per[s] < 0 for s in sps), unchanged=sum(per[s] == 0 for s in sps),
                                         top3=dict(top), top3_share_pct=round(100 * t3 / tot, 1) if tot else None, leave_top3_out=tot - t3,
                                         per_species={s: per[s] for s in sorted(sps, key=lambda s: -per[s])})
        v = o[f"SongSieve minus {b}"]
        P(f"S4  Perch matched, SongSieve minus {b}: {tot:+d} over {len(sps)} species (up {v['up']}, down {v['down']}, unchanged {v['unchanged']}); top 3 {v['top3']} = {v['top3_share_pct']}%; without them {v['leave_top3_out']:+d}")
    return o


def guarantee(A):
    o = {}
    for q, nm in (("c3", "BirdNET+ V3.0"), ("c24", "BirdNET v2.4")):
        for a in ("SongSieve", "nr_stat", "nr_ns", "gate_fixed"):
            o[f"{nm} | {a}"] = {f"{h / 1000:.2f}": int(((A[f"{q}_unprocessed"] >= h) & (A[f"{q}_{a}"] < h)).sum()) for h in (250, 500, 800)}
            o[f"{nm} | {a} | detected before"] = {f"{h / 1000:.2f}": int((A[f"{q}_unprocessed"] >= h).sum()) for h in (250, 500, 800)}
    P("GUARANTEE CHECK (proposals detected on the unprocessed clip at 0.25 / 0.5 / 0.8 and below that threshold after; in-loop arms expected 0; 'gate_fixed' = fixed stationary gating, not in the loop):")
    for k, v in o.items():
        if "detected before" in k: continue
        P(f"  {k}: lost {v['0.25']} / {v['0.50']} / {v['0.80']} of {o[k + ' | detected before']['0.25']} / {o[k + ' | detected before']['0.50']} / {o[k + ' | detected before']['0.80']}")
    return o


def overview(props, A, wins, missing):
    enh = {a: sum(p["setting"][a] not in ("unprocessed", "line-removed", "plain", "hum", None) for p in props) for a in ("SongSieve", "nr_stat", "nr_ns")}
    o = dict(windows=len(wins), hours=round(len(wins) * 15 / 3600, 2), files=len({w["f"] for w in wins}), dates=len({w["day"] for w in wins}), proposals=len(props),
             matched=int(A["m"].sum()), unmatched=int((~A["m"]).sum()), bird_proposals=int(A["bird"].sum()), proposals_missing_an_arm=missing,
             annotated_pairs=sum(len(w["ann"]) for w in wins), generator_output_delivered=enh,
             perch={a: counts(A, slice(None), A["p1_" + a]) for a in ARMS}, v2_0_8={a: counts(A, slice(None), A["c24_" + a] >= 800) for a in ARMS})
    P(f"=== {DS}: {o['windows']} windows = {o['hours']} h, {o['files']} files, {o['dates']} dates; {o['proposals']} proposals ({o['matched']} matched, {o['unmatched']} unmatched; {o['bird_proposals']} bird); "
      f"{missing} proposals lacking an arm (excluded); annotated (window, species) pairs {o['annotated_pairs']}; generator output delivered {enh}")
    P("  Perch v2 top-1 (matched / unmatched): " + "; ".join(f"{a} {v['matched']} / {v['unmatched']}" for a, v in o["perch"].items()))
    P("  BirdNET v2.4 >= 0.8: " + "; ".join(f"{a} {v['matched']} / {v['unmatched']}" for a, v in o["v2_0_8"].items()))
    return o


def transported_for(ds):
    """thresholds carried unchanged from the other corpora (their own equal-count and equal-unmatched values); sne: 0.78 (FROZEN.txt) + both"""
    t = {}
    others = {"ssw": ("pm",), "pm": ("ssw",), "sne": ("ssw", "pm")}[ds]
    for o_ in others:
        pr, _, _ = load(o_); th = thresholds(arrays(pr))
        t[f"from {o_} equal-count"] = th["equal_count"]; t[f"from {o_} equal-unmatched"] = th["equal_unmatched"]
    if ds == "sne": t["0.78 (FROZEN.txt)"] = TRANSPORT_SNE
    return t


if __name__ == "__main__":
    props, wins, missing = load(DS); A = arrays(props)
    ALLKEYS.update(f={w["f"] for w in wins}, day={w["day"] for w in wins})
    out = dict(corpus=DS, script="release/replay/sne_stats.py", overview=overview(props, A, wins, missing))
    hours = out["overview"]["hours"]
    out["primary"] = primaries(props, A, "all proposals, exact names (pre-specified)")
    out["guarantee"] = guarantee(A)
    tr = transported_for(DS); out["transported_thresholds"] = {k: v / 1000 for k, v in tr.items()}
    out["S1_thresholds"] = threshold_comparators(A, props, hours, tr)
    th = out["S1_thresholds"]["thresholds"]
    out["S1b_two_stage"] = two_stage_system(A, props, tr, th)
    out["S2_presence"] = presence_records(A, props, wins, th["equal_count"])
    out["S3"] = s3(A, props, hours)
    sel = np.where(A["bird"])[0]; pb = [props[i] for i in sel]; Ab = arrays(pb)
    P("S3  BIRD-ONLY SENSITIVITY (non-bird proposals removed):")
    out["S3"]["bird_only"] = dict(proposals=len(pb), primary=primaries(pb, Ab, "bird proposals only"), v1_0_8={a: counts(Ab, slice(None), Ab["c3_" + a] >= 800) for a in ARMS})
    P("  bird-only V3.0 >= 0.8: " + "; ".join(f"{a} {v['matched']} / {v['unmatched']}" for a, v in out["S3"]["bird_only"]["v1_0_8"].items()))
    out["S4"] = s4(A, props)
    # diagnostics: annotation names absent from the V3.0 labels; synonym-aware matching sensitivity
    V3 = {l.strip().split("_")[0] for l in open(ROOT / "model/v3_labels.txt")}
    annc = collections.Counter(s for w in wins for s in w["ann"])
    out["diagnostics"] = dict(annotation_names_not_in_v3_labels={s: annc[s] for s in sorted(annc) if s not in V3})
    P(f"DIAGNOSTIC annotation names absent from the V3.0 labels (annotated windows): {out['diagnostics']['annotation_names_not_in_v3_labels']}")
    ps, ws, _ = load(DS, synonyms=True); As = arrays(ps)
    P("DIAGNOSTIC synonym-aware matching:")
    out["diagnostics"]["synonym_aware"] = dict(primary=primaries(ps, As, "synonym-aware matching"), v1_0_8={a: counts(As, slice(None), As["c3_" + a] >= 800) for a in ARMS})
    P("  synonym-aware V3.0 >= 0.8: " + "; ".join(f"{a} {v['matched']} / {v['unmatched']}" for a, v in out["diagnostics"]["synonym_aware"]["v1_0_8"].items()))
    json.dump(out, open(OUT + ".json", "w"), indent=1); open(OUT + ".txt", "w").write("\n".join(LINES) + "\n")
    P(f"-> {OUT}.json / .txt")
