"""Audit and analyze paired nine-slot comparisons and unrestricted Perch winners."""
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

import sne_stats as field

EXP = Path(__file__).resolve().parents[1] / "experiment"
GATES = ("nr_stat", "nr_ns")


def unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("Duplicate JSON key in follow-up data")
    return result


def read(name):
    return json.loads((EXP / name).read_text(), object_pairs_hook=unique)


def audit_sources(rows, gates, stream):
    if len(rows) != 3420 or rows.keys() != stream.keys():
        raise ValueError("Incomplete all-window stream")
    expected = {k for k, r in rows.items() if r["candidates"]}
    if len(expected) != 2517 or expected != gates.keys():
        raise ValueError("Incomplete or unexpected gate clips")
    for key, arms in gates.items():
        if set(arms) != set(GATES):
            raise ValueError(f"Wrong gate set for {key}")
        r = rows[key]
        for gate, species in arms.items():
            if len(species) != len(r["candidates"]) or species.keys() != set(r["candidates"]):
                raise ValueError(f"Incomplete {gate} pairing for {key}")
            for sp, variants in species.items():
                if set(variants) != {"raw", "line"}:
                    raise ValueError(f"Incomplete controls for {key} {sp}")
                for source, value in variants.items():
                    if value == "original" or (value == "unprocessed" and source == "line"):
                        continue
                    setting, a, b, top = value
                    ref = r["plain"][sp]
                    if ((source == "raw" and setting not in ("p80", "p60", "p40"))
                            or (b is None) != (ref["c24"] is None)
                            or (top is None) != (ref["p1"] is None)
                            or (top is not None and not isinstance(top, bool))
                            or a is None or any(not 0 <= v <= 1 or round(v, 3) != v
                                               for v in (a, b) if v is not None)):
                        raise ValueError(f"Unexpected score or coverage for {key} {sp}")
    calibration = (EXP / "calibration.jsonl").read_text().splitlines()
    pilot = unique([json.loads(line, object_pairs_hook=unique) for line in calibration])
    n = 0
    for key, arms in pilot.items():
        for arm in ("plain", "gate"):
            for sp in rows[key]["candidates"]:
                ref = rows[key][arm][sp]
                if arms[arm][sp] != [ref["c3"], ref["c24"], ref["p1"]]:
                    raise ValueError(f"Pilot disagreement for {key} {sp}")
                n += 1
    if len(pilot) != 12 or n != 42:
        raise ValueError("Incomplete calibration")


def paired_counts(rows, props, wins, gate, source):
    selected = []
    checks = 0
    for p in props:
        item = rows[p["key"]][gate][p["sp"]][source]
        if item in ("original", "unprocessed"):
            arm = gate if item == "original" else item
            setting = p["setting"][gate] if arm == gate else arm
            c3, c24, top = (p[k][arm] for k in ("c3", "c24", "p1"))
        else:
            setting, a, b, top = item
            c3, c24 = field.milli(a), field.milli(b)
            if setting not in ("p80", "p60", "p40", "line-30", "line-24", "line-18",
                               "line-12", "line-6", "line-removed"):
                raise ValueError(f"Unknown candidate {setting}")
        for metric, value in (("c3", c3), ("c24", c24)):
            ref = p[metric]["unprocessed"]
            if ref is None or ref < 250:
                continue
            bound = max(ref - 70, 800 if ref >= 800 else 500 if ref >= 500 else 250)
            if value is None or not bound <= value <= 1000:
                raise ValueError(f"Violation: {p['key']} {p['sp']} {gate} {source} {metric}")
            checks += 1
        selected.append((setting, c3 >= 800, bool(top)))

    gold = np.array([p["m"] for p in props])
    song = np.array([p["p1"]["SongSieve"] for p in props])
    settings, v1, perch = zip(*selected)
    delta = (gold & song).astype(int) - (gold & perch).astype(int)
    field.ALLKEYS.update(f={w["f"] for w in wins}, day={w["day"] for w in wins})
    files, cid = field.clusters(props, "f")
    interval = field.boot(delta, cid, len(files))
    dates = field.date_level(delta, props)
    summary = dict(checks=checks, enhanced=sum(x not in ("line-removed", "unprocessed") for x in settings),
                   matched=int((gold & perch).sum()), unmatched=int((~gold & perch).sum()),
                   v1=int((gold & v1).sum()), v1_unmatched=int((~gold & v1).sum()),
                   difference=interval["est"], ci=interval["ci"], dates=dates)
    return summary, settings


def coverage(rows, winners, props, wins, labelset):
    aliases = {k: v for k, v in field.SYN.items() if k != "Setophaga petechia"}
    aliases.update({v: k for k, v in aliases.items()})

    def label(s):
        return s if s in labelset else aliases.get(s, s)

    raw = set()
    gold = set()
    assignments = {w["key"]: w for w in wins}
    audited = 0
    differences = []
    for r in rows:
        key = r["key"]
        top = winners[key]
        if len(top) != 5 or not set(top) <= labelset:
            raise ValueError(f"Invalid Perch winners for {key}")
        raw.update((key, t) for t in top)
        gold.update((key, label(s)) for s in assignments[key]["ann"])
        for s, result in r["plain"].items():
            if result["p1"] is None:
                continue
            audited += 1
            if result["p1"] != (label(s) in top):
                differences.append((key, s))
    checklist = {s for _, s in gold}
    additions = {}
    for arm in field.ARMS[1:]:
        extra = {(p["key"], label(p["sp"])) for p in props
                 if p["p1"][arm] and p["c3"][arm] >= 800} - raw
        novel = {}
        for u in ("f", "day"):
            existing = {(assignments[k][u], s) for k, s in raw}
            new = {(assignments[k][u], s) for k, s in extra} - existing
            annotated = {(assignments[k][u], s) for k, s in gold}
            novel[u] = [len(new & annotated), len(new - annotated)]
        additions[arm] = dict(matched=len(extra & gold), unmatched=len(extra - gold), novel=novel)
    return dict(audited=audited, differences=differences, matched=len(raw & gold), unmatched=len(raw - gold),
                checklist_unmatched=sum(s in checklist for _, s in raw - gold), additions=additions)


def analyze():
    for plan in EXP.glob("*plan.sha256"):
        for line in plan.read_text().splitlines():
            digest, path = line.split()
            if sha256((EXP / path).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Changed plan or selector: {path}")
    gates = read("gate.json")
    stream = read("stream.json")
    labelset = set((EXP / "perch_labels.txt").read_text().splitlines())
    records = {ds: json.loads((field.ROOT / "results" / field.SRC[ds][0]).read_text())
               for ds in ("ssw", "sne")}
    audit_sources(unique([(r["key"], r) for rows in records.values() for r in rows]), gates, stream)
    out = {}
    for ds, count in (("ssw", 2669), ("sne", 2581)):
        props, wins, _ = field.load(ds)
        if len(props) != count or len({(p["key"], p["sp"]) for p in props}) != count:
            raise ValueError(f"Unexpected proposal sample for {ds}")
        rows = records[ds]
        table = {}
        for gate in GATES:
            original = [p["setting"][gate] for p in props]
            raw, s1 = paired_counts(gates, props, wins, gate, "raw")
            line, s2 = paired_counts(gates, props, wins, gate, "line")
            raw["changed"] = sum(a != b for a, b in zip(original, s1, strict=True))
            line["changed"] = sum(a != b for a, b in zip(s1, s2, strict=True))
            if any(gates[p["key"]][gate][p["sp"]]["line"] == "original"
                   and p["setting"][gate] != gate + "_fixed" for p in props):
                raise ValueError(f"Unexpected reuse of a raw add-back: {gate}")
            files, cid = field.clusters(props, "f")
            diff = np.array([int(p["m"]) * (int(p["p1"]["SongSieve"]) - int(p["p1"][gate]))
                             for p in props])
            first = field.boot(diff, cid, len(files))
            table[gate] = dict(original=dict(difference=first["est"], ci=first["ci"]), raw=raw, line=line)
        out[ds] = dict(comparisons=table, stream=coverage(rows, stream, props, wins, labelset))
        if out[ds]["stream"]["differences"]:
            raise ValueError(f"Raw flags disagree: {out[ds]['stream']['differences'][:5]}")
    return out


if __name__ == "__main__":
    results = analyze()
    (field.HERE / "outputs/followup.json").write_text(json.dumps(results, indent=2) + "\n")
    for ds, result in results.items():
        for gate, levels in result["comparisons"].items():
            print(ds, gate, [(k, v["difference"], v["ci"])
                             for k, v in levels.items()])
        st = result["stream"]
        print(ds, "raw winners:", st["matched"], st["unmatched"], "flag differences:", len(st["differences"]))
