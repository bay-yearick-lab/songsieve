"""Recompute Table 2 yields and the conservative source-exclusion analysis."""
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import median

from followup import EXP
import win_replay as rules

ROOT = EXP.parents[1]
ARMS = ("SongSieve", "nr_stat", "nr_ns", "specsub", "biodenoising", "mixit4_best")


def sources():
    s1 = EXP.parent / "submission/supplementary_data_S1_recordings.csv"
    if not s1.is_file():
        s1 = ROOT.parent / "submission/supplementary_data_S1_recordings.csv"
    with s1.open(newline="") as src:
        rows = list(csv.DictReader(src))
    ledger = {}
    for r in rows:
        key = r["inaturalist_observation_id"] + "_" + r["inaturalist_sound_id"]
        clarity = float(r["main_clarity_db"]) if r["main_clarity_db"] else None
        for name, cutoff in (("fitting_audio", 22), ("profile_input", 15)):
            if int(r[name]) != int(clarity is not None and clarity >= cutoff):
                raise ValueError(f"Inconsistent role: {key}, {name}")
        if key in ledger:
            raise ValueError(f"Duplicate source: {key}")
        ledger[key] = r
    excluded = set(json.loads((ROOT / "analysis/outputs/leaked_segs.json").read_text()))
    scores = json.loads((ROOT / "results/gen/cand_win_bench.json").read_text())
    plain = {r["key"]: r for r in scores if r["method"] == "plain" and r["seg"] not in excluded}
    pool = {key for key, r in ledger.items() if "pool" in r["use"]}
    kept = {key for key, r in ledger.items() if int(r["benchmark_after_screen"])}
    ids = {k: "_".join(r["seg"].split("_")[-3:-1]) for k, r in plain.items()}
    if len(ledger) != 1029 or len(plain) != 302 or set(ids.values()) != kept:
        raise ValueError("Source ledger disagrees with retained mixtures")
    overlap = kept & pool
    roles = {}
    for name in ("fitting_audio", "profile_input"):
        keys = {key for key, r in ledger.items() if int(r[name])}
        roles[name] = dict(n=len(keys), species=len({ledger[k]["scientific_name"] for k in keys}),
                           overlap=sorted(kept & keys))
    eligible = {k: r for k, r in plain.items() if r["conf"] >= .25}
    roles.update(pool=len(pool), shared=sorted(overlap), retained=sum(k in overlap for k in ids.values()))
    return roles, eligible, {k for k in eligible if ids[k] in overlap}


def measures(rows):
    valid, improved, drops, gains, changes = [], [], [], [], []
    historical = []
    for row in rows:
        if not all(0 <= float(row[q]) <= 1 for q in ("raw_v1", "raw_v2", "v1", "v2")):
            raise ValueError(f"Invalid score: {row['key']}")
        passed = all(float(row[f"raw_{q}"]) < .25 or float(row[q]) >= rules.need(float(row[f"raw_{q}"]))
                     for q in ("v1", "v2"))
        if row["mode"] == "loop" and not passed:
            raise ValueError(f"Failed constraint: {row['key']}, {row['generator']}")
        valid.append(passed)
        gain, delta = float(row["in_call_gain_db"]), float(row["call_band_change_db"])
        drop = float(row["between_call_drop_db"])
        if not all(math.isfinite(v) for v in (gain, delta, drop)):
            raise ValueError(f"Invalid acoustic measures: {row['key']}")
        drops.append(drop)
        gains.append(gain)
        changes.append(delta)
        improved.append(passed and gain >= 3 and delta >= -6)
        # Historical comparator summaries gave no in-call credit to a line-only fallback.
        if row["generator"] != "SongSieve" and row["setting"] == "hum":
            gain = delta = 0
        historical.append((gain, delta, passed and gain >= 3 and delta >= -6))
    old_gain, old_delta, old_pass = zip(*historical)
    return dict(n=len(rows), sources=len({r["source"] for r in rows}),
                outputs=sum(r["setting"] not in ("plain", "hum") for r in rows),
                passed=sum(valid), gain_db=median(gains), change_db=median(changes),
                suppression_db=median(drops), verified=sum(improved),
                yield_pct=round(100 * sum(improved) / len(rows), 1),
                historical=dict(gain_db=median(old_gain), change_db=median(old_delta), verified=sum(old_pass)))


def analyze():
    roles, eligible, remove = sources()
    groups = defaultdict(dict)
    with (EXP / "table2.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            key = int(row["key"])
            ref = eligible[key]
            group = (row["generator"], row["mode"])
            if (key in groups[group] or row["source"] != ref["seg"].rsplit("_", 1)[0]
                    or (float(row["raw_v1"]), float(row["raw_v2"])) != (ref["conf"], ref["conf24"])):
                raise ValueError(f"Duplicate or inconsistent Table 2 row: {key}, {group}")
            groups[group][key] = row
    if set(groups) != {(a, m) for a in ARMS for m in ("fixed", "loop")}:
        raise ValueError("Unexpected Table 2 generator set")
    report = dict(ledger=roles, excluded=sorted(remove), full={}, restricted={})
    for (arm, mode), group in groups.items():
        if group.keys() != eligible.keys():
            raise ValueError(f"Incomplete arm: {arm}, {mode}")
        report["full"][arm + ":" + mode] = measures(list(group.values()))
        report["restricted"][arm + ":" + mode] = measures([v for k, v in group.items() if k not in remove])
    return report
