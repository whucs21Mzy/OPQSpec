"""Acceptance counts, verification windows, and throughput."""

import math


def accepted_prefix(proposals, predictions):
    if len(predictions) != len(proposals) + 1:
        raise ValueError("Verification needs one prediction per proposal plus a bonus")
    accepted = next(
        (i for i, (d, t) in enumerate(zip(proposals, predictions)) if d != t), len(proposals)
    )
    return accepted, list(proposals[:accepted]) + [predictions[accepted]]


def window_from_counts(counts, gamma):
    if gamma < 2 or not counts or any(type(x) is not int or not 0 <= x <= gamma for x in counts):
        raise ValueError("Expected accepted-draft counts in [0, gamma]")
    mean = sum(counts) / len(counts)
    return {"mean_accepted_length": mean, "PV": min(gamma - 1, max(1, math.floor(mean)))}


def summarize(rows):
    if not rows or any(r["seconds"] <= 0 or r["output_tokens"] <= 0 for r in rows):
        raise ValueError("Each measured row needs positive time and output tokens")
    seconds = sum(r["seconds"] for r in rows)
    tokens = sum(r["output_tokens"] for r in rows)
    cycles = sum(r["cycles"] for r in rows)
    accepted = sum(r["accepted_tokens"] for r in rows)
    return {
        "seconds": seconds,
        "output_tokens": tokens,
        "tokens_per_second": tokens / seconds,
        "accepted_tokens": accepted,
        "cycles": cycles,
        "MAT": accepted / cycles if cycles else None,
        "target_calls": sum(r["target_calls"] for r in rows),
    }
