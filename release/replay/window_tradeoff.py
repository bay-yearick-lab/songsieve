"""Independent post hoc replay of Table S25. Run via run.py or directly on the S2 ZIP."""
from collections import defaultdict
from hashlib import sha256
from itertools import chain
import json
from pathlib import Path
from random import Random
from statistics import median
import sys
from zipfile import ZipFile

INPUTS = (
    "results/ext/cand_win_ext.json", "results/ext/clips_ext.json",
    "results/gen/cand_win_bench.json", "analysis/outputs/leaked_segs.json",
    "release/experiment/timing.json", "expected/grid.json",
)
ORDER = ("S1", "S2", "S3", "S1_floor-30", "S4", "S1_floor-24",
         "S1_floor-18", "S1_floor-12", "S1_floor-6", "hum", "plain")
MASKS = ORDER[:9]


def table(rows):
    grouped = defaultdict(dict)
    for r in rows:
        k, name = r["key"], r["method"]
        if name in grouped[k]:
            raise ValueError(f"Duplicate candidate {k}, {name}")
        grouped[k][name] = r
    return [g for g in grouped.values() if g["plain"]["conf"] >= .25]


def milli(x):
    y = round(x * 1000)
    if not (0 <= y <= 1000 and abs(y - x * 1000) < 1e-7):
        raise ValueError("Not a valid three-decimal score")
    return y


def windows(r):
    v1, v2 = tuple(map(milli, r["win3"])), tuple(map(milli, r["win24"]))
    assert (len(v1), len(v2), max(v1), max(v2)) == (5, 9, milli(r["conf"]), milli(r["conf24"]))
    return v1 + v2


def floor(x):
    if x < 250:
        return 0
    return max(x - 70, 800 if x >= 800 else 500 if x >= 500 else 250)


def select(group, acoustic):
    assert set(group) == set(ORDER)
    raw = windows(group["plain"])
    assert max(raw[:5]) >= 250
    need = floor(max(raw[:5])), floor(max(raw[5:]))
    eligible = {}
    for name in ORDER:
        w = windows(group[name])
        if max(w[:5]) < need[0] or max(w[5:]) < need[1]:
            continue
        if any((x >= 800) != (y >= 800) for x, y in zip(raw, w)):
            continue
        lost = {(t, j) for j, (x, y) in enumerate(zip(raw, w)) for t in (250, 500) if x >= t > y}
        added = {(t, j) for j, (x, y) in enumerate(zip(raw, w)) for t in (250, 500) if y >= t > x}
        eligible[name] = (lost, added)
    strict = next(n for n, (lost, _) in eligible.items() if not lost)
    first = next(iter(eligible))
    masks = [n for n in MASKS if n in eligible]
    # When no mask qualifies, compare the original exact-only fallback with
    # the identical lossless fallback for both ranking methods.
    common = masks[0] if masks else strict
    best = min(masks, key=lambda n: len(eligible[n][0])) if masks else strict
    nested = [n for n in masks if eligible[n][0] <= eligible[common][0]]
    safe = min(nested, key=lambda n: len(eligible[n][0])) if masks else strict
    assert not eligible[strict][0] and len(eligible[best][0]) <= len(eligible[safe][0]) <= len(eligible[common][0])
    out = {}
    for policy, name in (("combined", strict), ("exact_first", first), ("common_first", common),
                         ("min_loss", best), ("subset_min_loss", safe)):
        lost, added = eligible[name]
        # Stop at the first zero-loss mask, else score the remaining masks.
        cost = min(ORDER.index(name) + 1, 10)
        if policy in ("min_loss", "subset_min_loss") and lost:
            cost = 9
        out[policy] = dict(name=name, lost=lost, added=added, cost=cost,
                           db=group[name][acoustic] if acoustic else None)
    assert all((out[k]["name"] in MASKS) == bool(masks) for k in out if k != "combined")
    assert len({v["db"] is None for v in out.values()}) == 1
    # At maximal mask coverage, a loss is unavoidable exactly when the
    # combined rule has no acceptable mask on a clip with a 0.8-exact mask.
    assert bool(out["min_loss"]["lost"]) == (bool(masks) and strict not in MASKS)
    if not out["min_loss"]["lost"]:
        assert out["min_loss"]["name"] == strict
    return out


def summary(rows):
    db = [r["db"] for r in rows if r["db"] is not None]
    lost = list(chain.from_iterable(r["lost"] for r in rows))
    return dict(masks=sum(r["name"] in MASKS for r in rows),
                line_only=sum(r["name"] == "hum" for r in rows),
                lost=len(lost), lost_025=sum(t == 250 for t, j in lost),
                lost_050=sum(t == 500 for t, j in lost),
                clips_with_loss=sum(bool(r["lost"]) for r in rows),
                lower_gains=sum(len(r["added"]) for r in rows),
                candidate_checks=sum(r["cost"] for r in rows),
                measurable=len(db), median_db=median(db) if db else None,
                at_least_3=sum(x >= 3 for x in db) if db else None,
                acoustic_sensitivity={f"ge{t}":sum(x >= t for x in db) for t in (6, 10, 20)} if db else None)


def interval(values):
    a = sorted(values)
    def percentile(p):
        x = (len(a) - 1) * p
        i = int(x)
        return round(a[i] + (x - i) * (a[i + 1] - a[i]), 2)
    return [percentile(.025), percentile(.975)]


def paired(data, base, test):
    clusters = defaultdict(lambda: [0] * 4)
    deltas = []
    changed = both = dropped = crossed = displaced = restored = moved = 0
    new_gains = removed_gains = 0
    for cluster, outputs in data:
        a, b = outputs[base], outputs[test]
        c = clusters[cluster]
        c[0] += len(a["lost"])
        c[1] += len(b["lost"])
        displaced += len(b["lost"] - a["lost"])
        restored += len(a["lost"] - b["lost"])
        new_gains += len(b["added"] - a["added"])
        removed_gains += len(a["added"] - b["added"])
        moved += int(bool(b["lost"] - a["lost"]))
        changed += int(a["name"] != b["name"])
        if a["db"] is None:
            continue
        if a["name"] != b["name"]:
            deltas.append(b["db"] - a["db"])
        before, after = a["db"] >= 3, b["db"] >= 3
        both += int(before and after)
        crossed += int(after and not before)
        dropped += int(before and not after)
        c[2] += 1
        c[3] += int(after) - int(before)
    stats = dict(switched=changed, measurable_switches=len(deltas),
                 median_paired_db_on_switches=round(median(deltas), 3) if deltas else None,
                 losses_restored=restored, newly_lost=displaced, clips_with_new_losses=moved,
                 new_lower_gains=new_gains, removed_lower_gains=removed_gains)
    blocks = list(clusters.values())
    if sum(r[2] for r in blocks):
        stats.update(both_ge3=both, dropped_below3=dropped, newly_ge3=crossed)
    if base == "common_first" and test == "min_loss":
        rng = Random(7)
        saved, acoustic = [], []
        for _ in range(10000):
            x, y, n, d = map(sum, zip(*rng.choices(blocks, k=len(blocks))))
            if x:
                saved.append(100 * (x - y) / x)
            if n:
                acoustic.append(100 * d / n)
        stats.update(loss_reduction_pct_ci=interval(saved), undefined_loss_draws=10000-len(saved),
                     ge3_difference_pp_ci=interval(acoustic) if acoustic else None,
                     clusters_fewer_losses=sum(a > b for a, b, _, _ in blocks))
    return stats


def analyze(groups, metric):
    data = [(cluster, select(g, metric)) for cluster, g in groups]
    return dict(n=len(data), clusters=len(set(c for c, _ in data)), exact_08_checks=len(data)*14,
                min_loss_and_subset_different=sum(r["min_loss"]["name"] != r["subset_min_loss"]["name"]
                                                  for _, r in data),
                arms={p:summary([r[p] for c, r in data]) for p in data[0][1]},
                pairs={a+"_to_"+b:paired(data, a, b) for a,b in (
                    ("exact_first","common_first"), ("common_first","min_loss"),
                    ("combined","min_loss"), ("common_first","subset_min_loss"))})


def report(inputs):
    pm, files, mix, leaks, dates, expected = [json.loads(b) for b in inputs.values()]
    metadata = {r["clip"]:(r["rec"],r["seg"]) for r in files}
    new = [(name.split("_")[2],g) for name, f in dates.items() for g in f["selected"].values()]
    assert len(dates) == 17 and len(new) == 204
    results = dict(
        powdermill=analyze([(metadata[g["plain"]["clip"]],g) for g in table(pm)], "tbi_db"),
        mixtures=analyze([(g["plain"]["seg"].rsplit("_",1)[0],g) for g in table(mix)
                          if g["plain"]["seg"] not in leaks], "down_db"),
        transfer=analyze(new, None),
        triggers=analyze([(d,g) for d,g in new if g["plain"]["conf"] >= .8], None))
    # Compare against the paper only after the independent selections are complete.
    for k in ("powdermill","mixtures","transfer"):
        for policy, label in (("combined","lock_08"), ("exact_first","exact_only")):
            a = results[k]["arms"][policy]
            b = expected[k]["rules"][label]
            assert (a["masks"],a["candidate_checks"]) == (b["enhanced"],b["scored"])
            if k != "transfer":
                assert a["measurable"] == b["background_n"] and a["median_db"] == b["median_db"]
                assert a["lost"] == sum(v[t][0] for v in b["lost_gained"] for t in range(2))
    results["sha256"] = {k:sha256(b).hexdigest() for k,b in inputs.items()}
    return results


def replay():
    here = Path(__file__).resolve().parent
    root = here.parents[1]
    paths = {k:root / k for k in INPUTS}
    paths["release/experiment/timing.json"] = here.parent / "experiment/timing.json"
    if not (root / "expected").is_dir():
        paths["expected/grid.json"] = here / "outputs/grid.json"
    return report({k:p.read_bytes() for k,p in paths.items()})


if __name__ == "__main__":
    with ZipFile(sys.argv[1]) as z:
        print(json.dumps(report({k:z.read(k) for k in INPUTS}), indent=2, allow_nan=False))
