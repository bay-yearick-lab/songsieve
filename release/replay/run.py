"""Reproduce the planned analyses, then the exploratory workflow diagnostics."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

import sne_stats as field
import followup
import grid
import high_sierra
import acoustic
import window_tradeoff

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
ARCHIVE = field.ROOT / "analysis/outputs"


def reproduce(script, result, *args):
    with (OUT / f"{result}.log").open("w") as log:
        subprocess.run([sys.executable, "-I", HERE / script, *args], stdout=log, check=True)
    observed = json.loads((OUT / f"{result}.json").read_text())
    expected = json.loads((ARCHIVE / f"{result}.json").read_text())
    if result == "win_replay":
        expected = {"ext": expected["ext"]}
    if observed != expected:
        raise ValueError(f"{result}: replay differs from archived results")
    print(f"{result}: matches archive", flush=True)


def sensitivity(raw, delivered, matched, file_id, nfiles):
    members = [np.flatnonzero(file_id == j) for j in range(nfiles)]
    rng = np.random.default_rng(field.SEED)
    differences = []
    for _ in range(field.NB):
        i = np.concatenate([members[j] for j in rng.integers(0, nfiles, nfiles)])
        n = delivered[i].sum()
        scores = raw[i]
        threshold = np.partition(scores, -n)[-n] if n else 1001
        differences.append(int((delivered[i] & matched[i]).sum() - ((scores >= threshold) & matched[i]).sum()))
    return np.percentile(differences, [2.5, 97.5]).tolist()


def new_records(rows, windows, props, added):
    """Require a same-clip annotation match before aggregating detections."""
    units = {w["key"]: w for w in windows}
    out = {}
    for unit in ("f", "day"):
        raw = {(units[r["key"]][unit], s) for r in rows for s, t in r["truth"].items()
               if s not in field.NONSP and t > 0 and r["plain"][s]["p1"]}
        incremental = {(p[unit], p["sp"]) for p, keep in zip(props, added, strict=True) if keep}
        novel = sorted(incremental - raw)
        out[unit] = dict(raw=len(raw), added=len(novel), records=novel)
    return out


def workflows(ds):
    props, windows, _ = field.load(ds)
    field.ALLKEYS.update(f={w["f"] for w in windows}, day={w["day"] for w in windows})
    files, ids = field.clusters(props, "f")
    a = field.arrays(props)
    m = a["m"]
    raw = a["c3_unprocessed"]
    high = raw >= 800
    verified = a["c3_SongSieve"] >= 800
    p = a["p1_unprocessed"]
    checks = 0
    for v in ("c3", "c24"):
        ref = a[f"{v}_unprocessed"]
        participates = ref >= 250
        lower = np.maximum(ref - 70, np.select([ref >= 800, ref >= 500], [800, 500], 250))
        for arm in field.ARMS[1:]:
            if np.any(participates & (a[f"{v}_{arm}"] < lower)):
                raise ValueError(f"{ds}: {v} bound violated in {arm}")
            checks += int(participates.sum())

    rows = json.loads((field.ROOT / "results" / field.SRC[ds][0]).read_text())
    pairs = [(r, s, t) for r in rows for s, t in r["truth"].items() if s not in field.NONSP and t > 0]
    all_raw = [(r, s) for r, s, _ in pairs if r["plain"][s]["p1"]]
    outside = [s for r, s in all_raw if s not in r["candidates"]]
    labels = {line.split("_")[0] for line in (field.ROOT / "model/v3_labels.txt").read_text().splitlines()}
    if len(all_raw) - len(outside) != int((m & p).sum()):
        raise ValueError(f"{ds}: inconsistent proposal universe")
    result = dict(checks=checks, identified=len(pairs), overlap_half=sum(t >= .5 for _, _, t in pairs),
                  overlap_one=sum(t >= 1 for _, _, t in pairs), raw_all=len(all_raw), outside=len(outside),
                  outside_labels=sum(s not in labels for s in outside), arms={})
    for arm in field.ARMS:
        y = a[f"p1_{arm}"]
        accepted = a[f"c3_{arm}"] >= 800
        added = ~p & y & accepted
        net = y.astype(int) - p.astype(int)
        result["arms"][arm] = dict(
            corroborated=new_records(rows, windows, props, added & m),
            matched=int((m & y).sum()), unmatched=int((~m & y).sum()),
            gained=int((m & y & ~p).sum()), lost=int((m & ~y & p).sum()),
            station=int((m & high & y).sum()), below=int(net[m & ~high].sum()),
            station_unmatched=int((~m & high & y).sum()),
            added_matched=int((m & added).sum()), added_unmatched=int((~m & added).sum()),
            two_stage=int((m & y & accepted).sum()), two_stage_unmatched=int((~m & y & accepted).sum()),
            v1=int((m & accepted).sum()), v1_unmatched=int((~m & accepted).sum()))
    result["reselected_ci"] = sensitivity(raw, verified, m, ids, len(files))
    return result


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    reproduce("primary_ssw.py", "primary_ssw")
    reproduce("win_replay.py", "win_replay")
    reproduce("sne_stats.py", "stats_sne", "sne")
    for name, report in (("workflows", {ds: workflows(ds) for ds in field.SRC}),
                         ("followup", followup.analyze()), ("grid", grid.analyze()),
                         ("high_sierra", high_sierra.analyze()), ("acoustic", acoustic.analyze()),
                         ("window_tradeoff", window_tradeoff.replay())):
        path = OUT / f"{name}.json"
        path.write_text(json.dumps(report, indent=2) + "\n")
        expected = field.ROOT / "expected"
        if expected.is_dir() and json.loads(path.read_text()) != json.loads((expected / path.name).read_text()):
            raise ValueError(f"{name}: replay differs from distributed results")
        print(f"{name}: {path}")
