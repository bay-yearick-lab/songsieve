"""Replay timing policies on development samples and new Sapsucker Woods dates."""
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

import win_replay as rules
from selection import POLICIES, choose, edits, validate
from followup import read, EXP

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "results/ext"


def exact_only(choices):
    """Post hoc: keep the original clip bounds but lock windows only at 0.8."""
    ref = choices["plain"]
    say = [(q, w) for q, w in rules.Q if ref[q] >= .25]
    for calls, name in enumerate(rules.LAD, 1):
        row = choices[name]
        validate(row)
        if rules.ok(row, ref, say, "clip") and not edits(row, ref):
            return name, calls
    return "plain", len(rules.LAD)


def paired_db(pairs):
    a, b = np.asarray(pairs).T
    return dict(n=len(pairs), clip=float(np.median(a)), refine=float(np.median(b)),
                paired_change=round(float(np.median(b - a)), 4), at_least_3=int((b >= 3).sum()))


def evaluate(rows, metadata, background, expected):
    samples = defaultdict(dict)
    for r in rows:
        if r["method"] in samples[r["key"]]:
            raise ValueError(f"Duplicate candidate: {r['key']} {r['method']}")
        samples[r["key"]][r["method"]] = r
    counts = {name: [] for name in (*POLICIES, "exact_only")}
    changes = {name: np.zeros((2, 3, 2), dtype=int) for name in counts}
    affected = []
    effort, acoustic, n_edits, perch = (defaultdict(list) for _ in range(4))
    files, positive = [], []
    for key, choices in sorted(samples.items()):
        if choices.keys() != set(rules.LAD + ["plain"]):
            raise ValueError(f"Incomplete candidate set for {key}")
        ref = choices["plain"]
        if ref["conf"] < .25:
            continue
        files.append(metadata[key])
        positive.append(any(max(ref[w]) >= .8 for _, w in rules.Q))
        selected = []
        for policy in counts:
            method, calls = exact_only(choices) if policy == "exact_only" else choose(ref, choices.__getitem__, policy)
            row = choices[method]
            changed = edits(row, ref)
            if policy == "clip":
                original = changed
                base_db = row[background]
            if policy == "lock_08":
                combined = method
            if policy == "refine":
                if not changed <= original:
                    raise ValueError(f"New timing error for excerpt {key}")
                if changed < original and base_db is not None and row[background] is not None:
                    affected.append((base_db, row[background]))
            elif policy == "exact_only":
                order = rules.LAD + ["plain"]
                if changed or order.index(method) > order.index(combined):
                    raise ValueError(f"Invalid single-threshold replay: {key}")
            else:
                selected.append((rules.LAD + ["plain"]).index(method))
            effort[policy].append(calls)
            n_edits[policy].append(len(changed))
            perch[policy].append(row["perch_top1"])
            if row[background] is not None:
                acoustic[policy].append(row[background])
            counts[policy].append(method not in ("hum", "plain"))
            for j, (_, w) in enumerate(rules.Q):
                for t, h in enumerate(rules.HOLD):
                    a, b = np.array(ref[w]) >= h, np.array(choices[method][w]) >= h
                    changes[policy][j, t] += [(a & ~b).sum(), (~a & b).sum()]
        if selected != sorted(selected):
            raise ValueError(f"Non-nested selection for excerpt {key}")
    if len(files) != expected or counts["clip"] != counts["refine"]:
        raise ValueError("Sample or enhancement coverage changed")
    groups, cid = np.unique(files, axis=0, return_inverse=True)
    ids = np.random.default_rng(7).integers(0, len(groups), (10000, len(groups)))
    total = np.bincount(cid)[ids].sum(1)
    enabled = np.asarray(positive)
    outputs = {}
    for name, flags in counts.items():
        enhanced = np.array(flags)
        draws = np.bincount(cid, weights=enhanced)[ids].sum(1) / total
        outputs[name] = dict(enhanced=int(enhanced.sum()), positive_enhanced=int((enabled & enhanced).sum()),
                             coverage_ci=np.percentile(100 * draws, [2.5, 97.5]).tolist(),
                             background_n=len(acoustic[name]), median_db=float(np.median(acoustic[name])),
                             perch=sum(perch[name]), scored=sum(effort[name]), edits=sum(n_edits[name]),
                             lost_gained=changes[name].tolist())
    if changes["lock_all"].any() or changes["lock_08"][:, 2].any():
        raise ValueError("An exact grid changed")
    before, after = (np.array(n_edits[k]) for k in ("clip", "refine"))
    baseline = np.bincount(cid, weights=before)[ids].sum(1)
    saved = np.bincount(cid, weights=before - after)[ids].sum(1)
    return dict(excerpts=len(files), files=len(groups), positive=int(enabled.sum()), rules=outputs,
                improved=int((before > after).sum()), affected_db=paired_db(affected),
                reduction_ci=np.percentile(100 * saved / baseline, [2.5, 97.5]).tolist())


def timing():
    files = read("timing.json")
    days = sorted({name.split("_")[2] for name in files})
    prior = (DATA.parent / "ext2/ssw_files.txt").read_text().splitlines()
    manifest = (EXP / "timing_files.txt").read_text().splitlines()
    if (len(files) != 17 or files.keys() != set(manifest) or len(days) != 9
            or set(days) & {f.split("_")[2] for f in prior}):
        raise ValueError("Invalid new-date sample")
    daily = {d: dict(screened=0, eligible=0, improved=0, clip=0, refine=0) for d in days}
    stats = {k: dict(lost=0, gained=0, enhanced=0, scored=0) for k in (*POLICIES, "exact_only")}
    triggers = dict(clips=0, clip=0, refine=0, mask=0)
    for name, record in files.items():
        day = daily[name.split("_")[2]]
        tests, n = record["tested"], record["windows"]
        order = random.Random("timing8" + name).sample(range(n), n)
        expected = [str(i) for i, _, peak in tests if peak >= .25]
        if ([v[0] for v in tests] != order[:len(tests)] or n < 1 or len(expected) > 12
                or (len(tests) < n and (len(expected) != 12 or tests[-1][2] < .25))
                or record["selected"].keys() != set(expected)):
            raise ValueError(f"Invalid screening or stopping rule: {name}")
        day["screened"] += len(tests)
        for index, _, peak in tests:
            if peak < .25:
                continue
            choices = record["selected"][str(index)]
            ref = choices["plain"]
            if choices.keys() != set(rules.LAD + ["plain"]) or ref["conf"] != peak:
                raise ValueError(f"Incomplete ladder for {name} {index}")
            day["eligible"] += 1
            for policy in stats:
                method, calls = exact_only(choices) if policy == "exact_only" else choose(ref, choices.__getitem__, policy)
                row = choices[method]
                for q, _ in rules.Q:
                    if ref[q] >= .25 and row[q] < rules.need(ref[q]):
                        raise ValueError(f"Broken clip constraint: {name} {index}")
                diff = edits(row, ref)
                lost = sum(ref[w][j] >= .8 for w, j in diff)
                enhanced = method not in ("hum", "plain")
                if policy == "clip":
                    baseline, mask = diff, enhanced
                    day["clip"] += len(diff)
                elif policy == "refine":
                    if not diff <= baseline or enhanced != mask:
                        raise ValueError(f"Invalid refinement: {name} {index}")
                    day["refine"] += len(diff)
                    day["improved"] += int(diff < baseline)
                    if peak >= .8:
                        triggers["clips"] += 1
                        triggers["clip"] += len(baseline)
                        triggers["refine"] += len(diff)
                        triggers["mask"] += int(mask)
                elif lost or (policy != "positive" and diff):
                    raise ValueError(f"Window constraint failed: {name} {index}")
                stats[policy]["lost"] += lost
                stats[policy]["gained"] += len(diff) - lost
                stats[policy]["enhanced"] += int(enhanced)
                stats[policy]["scored"] += calls
    values = np.array([[d["clip"], d["refine"]] for d in daily.values()])
    ids = np.random.default_rng(7).integers(0, len(days), (10000, len(days)))
    a, b = values[ids].sum(1).T
    valid = a > 0
    interval = np.percentile(100 * (a[valid] - b[valid]) / a[valid], [2.5, 97.5]) if valid.any() else None
    return dict(dates=daily, rules=stats, trigger_subset=triggers, undefined=int((~valid).sum()),
                reduction_ci=interval.tolist() if interval is not None else None)


def analyze():
    meta = {r["clip"]: (r["rec"], r["seg"]) for r in json.loads((DATA/"clips_ext.json").read_text())}
    excluded = set(json.loads((DATA.parents[1]/"analysis/outputs/leaked_segs.json").read_text()))
    bench = [r for r in json.loads((DATA.parent/"gen/cand_win_bench.json").read_text()) if r["seg"] not in excluded]
    source = {r["key"]: r["seg"].rsplit("_", 1)[0] for r in bench}
    return dict(transfer=timing(),
                powdermill=evaluate(json.loads((DATA/"cand_win_ext.json").read_text()), meta, "tbi_db", 429),
                mixtures=evaluate(bench, source, "down_db", 289))


if __name__ == "__main__":
    result = analyze()
    (HERE / "outputs/grid.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)
