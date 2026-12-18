"""Selection on rounded verifier scores, shared by live inference and replay."""
import math

from win_replay import HOLD, LAD, Q, ok

POLICIES = ("clip", "refine", "positive", "lock_08", "lock_all")


def validate(row):
    for (q, w), n in zip(Q, (5, 9), strict=True):
        a = row[w]
        if len(a) != n or any(not math.isfinite(x) or not 0 <= x <= 1 for x in a) or max(a) != row[q]:
            raise ValueError(f"Inconsistent {w} scores")


def edits(row, ref, threshold=.8):
    return {(w, i) for _, w in Q for i, (a, b) in enumerate(zip(row[w], ref[w], strict=True))
            if (a >= threshold) != (b >= threshold)}


def choose(ref, score, policy):
    """Return the setting and number of non-reference waveforms scored."""
    validate(ref)
    if policy not in POLICIES or ref["conf"] < .25:
        raise ValueError("Expected a known policy and a BirdNET+ proposal at or above 0.25")
    say = [(q, w) for q, w in Q if ref[q] >= .25]
    rule = "clip" if policy in ("clip", "refine") else "window"
    locks = {"lock_08": (.8,), "lock_all": HOLD}.get(policy, ())
    best = allowed = None
    for count, name in enumerate(LAD, 1):
        if name == "hum" and best is not None:
            return best, count - 1
        row = score(name)
        validate(row)
        if not ok(row, ref, say, rule) or any(edits(row, ref, t) for t in locks):
            continue
        if policy != "refine" or name == "hum":
            return name, count
        changed = edits(row, ref)
        if not changed:
            return name, count
        if allowed is None:
            allowed = changed
            best, size = name, len(changed)
        elif changed <= allowed and len(changed) < size:
            best, size = name, len(changed)
    return "plain", len(LAD)
