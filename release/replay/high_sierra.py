"""Verify complete High Sierra first-pass paths, then estimate within-export contrasts."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import sne_stats as field

EXP = Path(__file__).resolve().parents[1] / "experiment"
DAYS = [f"201507{d:02}" for d in range(8, 13)]
REGIONS = ("v3", "west")
CONTROLS = ("raw", "nr_stat", "nr_ns")
ARMS = ("song", *CONTROLS)
SONG = ("S1", "S2", "S3", "S1_floor-30", "S4", "S1_floor-24", "S1_floor-18", "S1_floor-12", "S1_floor-6")
GATE = ("p100", "p80", "p60", "line-30", "p40", "line-24", "line-18", "line-12", "line-6")
FALLBACK = ("line-removed", "unprocessed")


def thousandths(v):
    if type(v) not in (int, float) or not 0 <= v <= 1 or v != round(v, 3):
        raise ValueError(f"Invalid rounded score: {v}")
    return round(1000 * v)


def passes(ref, pair):
    low = False
    for before, after in zip(ref, pair, strict=True):
        if before is None:
            if after is not None:
                raise ValueError("Unexpected verifier score")
            continue
        r = thousandths(before)
        if after is None:
            if not low:
                raise ValueError("Missing score before a rejection")
            continue
        c = thousandths(after)
        if r >= 250 and (r - c > 70 or any(c < t <= r for t in (250, 500, 800))):
            low = True
    return not low


def audit(scores):
    if set(scores) != set(ARMS):
        raise ValueError("Incomplete treatment set")
    a, b, hit = scores["raw"]
    if thousandths(a) < 250 or (hit is not None and type(hit) is not bool):
        raise ValueError("Invalid reference")
    count = 1 + int(b is not None and thousandths(b) >= 250)
    for arm in ("song", "nr_stat", "nr_ns"):
        choice, c, d, flag, trials = scores[arm]
        order = (SONG if arm == "song" else GATE) + FALLBACK
        if order.index(choice) != len(trials) or any(passes((a, b), pair) for pair in trials):
            raise ValueError("Missing or incorrectly rejected earlier candidate")
        if not passes((a, b), (c, d)) or (b is None) != (d is None) or type(hit) is not type(flag):
            raise ValueError(f"Invalid delivered scores: {arm}")
        if choice == "unprocessed" and [c, d, flag] != scores["raw"]:
            raise ValueError("Invalid raw fallback")
    return 3 * count


def summarize(data):
    files, coverage, clips = data["samples"], data["covered"], data["clips"]
    if (Counter(files.values()) != {19200000: 82, 19104086: 17, 19072171: 1}
            or Counter(k.split("_")[2] for k in files) != dict(zip(DAYS, [3, 21, 20, 30, 26]))
            or set(clips) != {f"{k}_{i}" for k, n in files.items() for i in range(n // 480000)}):
        raise ValueError("Incomplete sampling frame")
    if len(set(coverage["west"])) != 21 or len(set(coverage["v3"])) != 16 or not set(coverage["v3"]) < set(coverage["west"]):
        raise ValueError("Unexpected regional coverage")
    truth = set()
    props = {r: {} for r in REGIONS}
    for k, (labels, row) in clips.items():
        if (set(row) != set(REGIONS) or len(set(labels)) != len(labels)
                or not set(labels) <= set(coverage["west"])):
            raise ValueError(f"Invalid region or annotation: {k}")
        truth.update((k, s) for s in labels)
        for r in REGIONS:
            if len(row[r]) > 6:
                raise ValueError(f"Proposal cap exceeded: {k}")
            for name, scores in row[r].items():
                props[r][k, name] = scores
    shared = props["v3"].keys() & props["west"].keys()
    for key in shared:
        if props["v3"][key]["raw"][1:] != props["west"][key]["raw"][1:]:
            raise ValueError(f"Conflicting common reference: {key}")
    identical = sum(all(props["v3"][k][a][:4] == props["west"][k][a][:4] for a in ARMS) for k in shared)
    report = dict(clips=len(clips), identified=len(truth), shared=len(shared),
                  shared_matched=len(shared & truth), shared_identical=identical, dates=DAYS)
    for region, rows in props.items():
        checks = sum(audit(record) for record in rows.values())
        matched = rows.keys() & truth
        by_name = Counter(s for k, s in matched)
        result = dict(proposals=len(rows), matched=len(matched), checks=checks,
                      eligible=sum(s in coverage[region] for k, s in truth),
                      empty=len(clips) - len({k for k, s in rows}),
                      missing24=sum(r["raw"][1] is None for r in rows.values()),
                      missing_perch=sum(r["raw"][2] is None for r in rows.values()),
                      matched_missing=sum(rows[p]["raw"][2] is None for p in matched),
                      species=dict(sorted(by_name.items())), arms={}, contrasts={})
        if result["matched_missing"]:
            raise ValueError("Matched endpoint not fully covered by Perch")
        hits = {}
        for arm in ARMS:
            scores = {p: r[arm] if arm == "raw" else r[arm][1:4] for p, r in rows.items()}
            high = {p for p, (a, b, flag) in scores.items() if a >= .8}
            hits[arm] = {p for p, (a, b, flag) in scores.items() if flag is True}
            enhanced = sum(arm != "raw" and r[arm][0] not in FALLBACK for r in rows.values())
            result["arms"][arm] = dict(enhanced=enhanced, fraction=enhanced / len(rows),
                                       bird=[len(high & truth), len(high - truth)],
                                       perch=[len(hits[arm] & truth), len(hits[arm] - truth)],
                                       corroborated_files=len({(k.rsplit("_", 1)[0], s) for k, s in hits[arm] & truth}),
                                       corroborated_dates=len({(k.split("_")[2], s) for k, s in hits[arm] & truth}))
        for arm in CONTROLS:
            gained = (hits["song"] - hits[arm]) & truth
            lost = (hits[arm] - hits["song"]) & truth
            diff = np.array([sum(k.split("_")[2] == day for k, s in gained)
                             - sum(k.split("_")[2] == day for k, s in lost) for day in DAYS])
            ids = np.arange(len(DAYS))
            interval = field.boot(diff, ids, len(ids))
            flip = field.signflip(diff, ids, len(ids))
            if interval["est"] != len(gained) - len(lost) or not flip["exact"]:
                raise ValueError("Date aggregation failure")
            result["contrasts"][arm] = dict(
                est=interval["est"], ci=interval["ci"], dates=diff.tolist(), p=flip["p"],
                omit=[int(diff.sum() - diff.max()), int(diff.sum() - diff.min())],
                gained=len(gained), lost=len(lost), common=len(gained & shared) - len(lost & shared),
                excluding_split=sum(s != "Setophaga petechia" for k, s in gained)
                                - sum(s != "Setophaga petechia" for k, s in lost),
                other=sum(s != "Zonotrichia leucophrys" for k, s in gained)
                      - sum(s != "Zonotrichia leucophrys" for k, s in lost))
        report[region] = result
    return report


def keep_raw(clips, stream):
    names, winners = stream["lookup"], stream["winners"]
    if clips.keys() != winners.keys() or any(len(seq) != 5 or not all(seq) for seq in winners.values()):
        raise ValueError("Incomplete raw winners")
    raw = {(k, s) for k, (labels, row) in clips.items() for s in labels if names[s] in winners[k]}
    predicted = sum(len(set(v)) for v in winners.values())
    report = dict(matched=len(raw), unmatched=predicted - len(raw))
    for region in REGIONS:
        added = {arm: set() for arm in ARMS if arm != "raw"}
        verified = 0
        for k, (labels, row) in clips.items():
            for s, record in row[region].items():
                expected = None if names[s] is None else names[s] in winners[k]
                if record["raw"][2] is not expected:
                    raise ValueError(f"Raw Perch disagreement: {k}, {s}")
                if expected is not None:
                    verified += 1
                if expected is False:
                    for arm in added:
                        if record[arm][1] >= .8 and record[arm][3]:
                            added[arm].add((k, s))
        report[region] = dict(verified=verified)
        for arm, pairs in added.items():
            hits = {(k, s) for k, s in pairs if s in clips[k][0]}
            out = dict(matched=len(hits), unmatched=len(pairs - hits))
            for unit, key in (("file", lambda k: k.rsplit("_", 1)[0]), ("day", lambda k: k.split("_")[2])):
                before = {(key(k), s) for k, s in raw}
                out[unit] = sorted({(key(k), s) for k, s in hits} - before)
            report[region][arm] = out
    return report


def analyze():
    for line in (EXP / "hsn_frozen.sha256").read_text().splitlines():
        digest, file = line.split()
        if sha256((EXP / file).read_bytes()).hexdigest() != digest:
            raise ValueError(f"HSN fingerprint mismatch: {file}")
    data = json.loads((EXP / "hsn.json").read_text())
    report = summarize(data)
    report["keep_raw"] = keep_raw(data["clips"], json.loads((EXP / "hsn_stream.json").read_text()))
    return report


if __name__ == "__main__":
    print(json.dumps(analyze(), indent=2))
