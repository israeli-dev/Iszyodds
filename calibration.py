"""
calibration.py - keeping probability, quality, uncertainty and readiness apart.
================================================================================

THE MISTAKE THIS MODULE EXISTS TO PREVENT
-----------------------------------------
"This team has a 75% chance" and "we are 75% confident" are different claims, and a single
number labelled `confidence` collapses them. The directive forbids exactly that:

    Separate outcome probability from data quality, model uncertainty, disagreement and
    readiness; never call a 75% probability "75% confidence".

The engine had the mistake in its own output: a field named `confidence` whose value came
from `confidence_label(completeness_pct, min_matches)` - a description of how much *input
data* was present, wearing the name of a statement about the *outcome*. The value was never
wrong; the name was, and the name is what a reader takes away.

So this module reports five separate things and gives them five separate names:

    probability       what the model thinks will happen (sums to 3 across the 1X2 outcomes)
    data_quality      how much of the ideal input set was present, and how much is verified
    model_uncertainty how undecided THIS prediction is (entropy, and the gap between outcomes)
    disagreement      how far the independent models are from each other
    readiness         which markets the evidence actually supports
    calibration       whether the stated probability can be read as a frequency

`calibration` is last because it is the one that answers the question a sceptical user
actually has: when this app says 60%, does that happen 60% of the time?

WHAT THE MEASUREMENTS SAY, AND WHAT WAS REJECTED
------------------------------------------------
Temperature scaling and draw-shift corrections were both fitted and both tested on held-out
matches. Neither was applied, because neither helped:

    temperature scaling (best T=0.9 on train)  held-out log loss 1.0569 -> 1.0606  (worse)
    draw shift          (best -0.02 on train)  held-out log loss 1.0569 -> 1.0569  (nothing)

That is the discipline the directive asks for: a correction is applied only where
out-of-sample testing shows it helps. A prettier reliability diagram bought by making the
held-out score worse would be a regression dressed as a fix.

There IS a real defect, and it is reported rather than papered over: the model over-predicts
draws by about 1.7 points on average (0.2619 stated against 0.2448 observed). It is small
enough that correcting it does not improve log loss, so it is surfaced in the calibration
report instead of silently adjusted.
"""

from __future__ import annotations

import math

# `markets` imports nothing from calibration, so this is a plain import, not a cycle.
import markets as market_registry

OUTCOMES = ("home_win", "draw", "away_win")

#: Buckets used by the reliability table. Deliberately 10 wide: a 5-bucket table hides a
#: systematic over-confidence in the upper range behind an average that looks acceptable.
DEFAULT_BUCKETS = 10

#: A correction must beat the uncorrected model by this many standard errors on held-out
#: data. Same bar as the ensemble gate, for the same reason.
SIGNIFICANCE_SE = 2.0

#: A single bucket needs at least this many predictions before its gap is interpreted. Below
#: it the sampling error is so wide (or degenerate) that any conclusion is an artefact.
MIN_PER_BUCKET_FOR_SIGNAL = 30

#: Below this many scored predictions, a calibration verdict is noise. Saying "well
#: calibrated" from 40 matches would be exactly the overstatement this module prevents.
MIN_SAMPLE_FOR_VERDICT = 100


# ------------------------------------------------------------------ the five names

def entropy(probabilities):
    """Shannon entropy of the 1X2 distribution, in bits.

    A measure of how undecided the model is about THIS match. 0 bits means one outcome is
    certain; log2(3) = 1.585 bits means all three are equally likely. It is a property of
    the prediction, not of the data behind it - the two are reported separately.
    """
    values = [probabilities[k] for k in OUTCOMES if probabilities.get(k) is not None]
    if not values:
        return None
    total = sum(values)
    if total <= 0:
        return None
    out = 0.0
    for v in values:
        p = v / total
        if p > 0:
            out -= p * math.log2(p)
    return round(out, 4)


def margin(probabilities):
    """The gap between the most and second-most likely outcome, in probability points.

    Reported next to entropy because they answer different questions: a 55/45 split and a
    55/25/20 split have similar favourite probabilities and very different decision margins.
    """
    ranked = sorted((probabilities[k] for k in OUTCOMES
                     if probabilities.get(k) is not None), reverse=True)
    if len(ranked) < 2:
        return None
    return round(ranked[0] - ranked[1], 4)


def uncertainty(probabilities):
    """How undecided the model is about this match - NOT how reliable it is.

    A confident-looking 80% on a match we have two matches of data for has low entropy and
    low data quality at the same time. Those are separate facts and are reported as such.

    The LEVEL is driven by the favourite's probability and the margin over the runner-up,
    not by entropy. Entropy is reported but deliberately not used to label, because in
    football it barely moves: every realistic 1X2 distribution sits between 0.92 bits (an
    80% favourite) and 1.585 bits (three equal outcomes), so nearly any threshold either
    labels everything "close" or everything "decisive". A measure that cannot separate its
    cases is not a useful label, however respectable it sounds.
    """
    ent = entropy(probabilities)
    mag = margin(probabilities)
    if ent is None or mag is None:
        return {"available": False, "reason": "no probabilities to measure"}

    values = sorted((probabilities[k] for k in OUTCOMES
                     if probabilities.get(k) is not None), reverse=True)
    favourite = values[0]

    if favourite >= 0.68:
        level = "decisive"
    elif favourite >= 0.48 and mag >= 0.20:
        level = "leaning"
    else:
        level = "close"

    return {"available": True, "entropy_bits": ent, "margin": mag, "favourite": round(favourite, 4),
            "level": level,
            "note": "how undecided the model is about this match, not how reliable the data is"}


# ------------------------------------------------------------------ the reliability table

def reliability_table(predictions, buckets=DEFAULT_BUCKETS):
    """Stated probability against observed frequency, per bucket.

    `predictions` is a sequence of {"probabilities": {...}, "actual": "home_win"}.

    Each prediction contributes the probability it gave to the outcome it FAVOURED, because
    that is the number a user reads off the screen. The alternative - scoring all three
    outcomes - averages away the over-confidence in favourites that matters most.

    Each bucket also carries the standard error of its observed rate, so a reader can tell a
    real miscalibration from a bucket that simply has eight matches in it.
    """
    edges = [(i / buckets, (i + 1) / buckets) for i in range(buckets)]
    out = []
    for lo, hi in edges:
        rows = []
        for p in predictions or []:
            probs = p.get("probabilities") or {}
            favoured = p.get("predicted") or _argmax(probs)
            value = probs.get(favoured)
            if value is None:
                continue
            if lo <= value < hi or (hi == 1.0 and value == 1.0):
                rows.append((value, (favoured == p.get("actual"))))
        if not rows:
            continue
        n = len(rows)
        stated = sum(v for v, _ in rows) / n
        observed = sum(1 for _, hit in rows if hit) / n
        se = math.sqrt(max(observed * (1 - observed), 0.0) / n) if n else 0.0
        # A bucket with very few predictions cannot establish anything, however large its
        # gap looks. With observed=0 and n=5 the standard error is exactly 0, so a naive
        # "gap > 2*SE" test flags it as a certainty - which is how a handful of matches
        # becomes a confident claim about the model.
        trustworthy = n >= MIN_PER_BUCKET_FOR_SIGNAL
        out.append({
            "bucket": f"{int(lo * 100)}-{int(hi * 100)}%",
            "n": n,
            "stated": round(stated, 4),
            "observed": round(observed, 4),
            "gap": round(observed - stated, 4),
            "standard_error": round(se, 4),
            "enough_to_judge": bool(trustworthy),
            # Is the gap bigger than the sampling noise in this bucket, AND is there enough
            # data for that comparison to mean anything?
            "gap_beyond_noise": bool(trustworthy and se > 0
                                     and abs(observed - stated) > SIGNIFICANCE_SE * se),
        })
    return out


def _argmax(probabilities):
    if not probabilities:
        return None
    return max(OUTCOMES, key=lambda k: probabilities.get(k, 0.0))


def calibration_verdict(table, total_predictions=None):
    """Can the stated probabilities be read as frequencies?

    Deliberately conservative. A verdict of "calibrated" needs every bucket with enough
    predictions to show a gap inside sampling noise; anything less says what is wrong and
    where, rather than averaging the problem into a single reassuring number.
    """
    rows = [r for r in table or [] if r["n"] > 0]
    if not rows:
        return {"status": "UNKNOWN", "reason": "no scored predictions to assess"}

    total = total_predictions if total_predictions is not None else sum(r["n"] for r in rows)
    if total < MIN_SAMPLE_FOR_VERDICT:
        return {"status": "INSUFFICIENT", "n": total,
                "reason": f"only {total} scored prediction(s); a calibration verdict needs "
                          f"{MIN_SAMPLE_FOR_VERDICT} before it means anything"}

    over = [r for r in rows if r["gap_beyond_noise"] and r["gap"] < 0]
    under = [r for r in rows if r["gap_beyond_noise"] and r["gap"] > 0]
    worst = min(rows, key=lambda r: r["gap"])

    unjudged = [r["bucket"] for r in rows if not r["enough_to_judge"]]
    if not over and not under:
        status = "CALIBRATED"
        detail = ("stated probabilities match observed frequencies within sampling noise "
                  "in every bucket with enough data to judge")
        if unjudged:
            detail += (f"; {len(unjudged)} bucket(s) had too few predictions to judge "
                       f"({', '.join(unjudged)})")
    elif over and not under:
        status = "OVER_CONFIDENT"
        detail = ("probabilities are stated too high in "
                  + ", ".join(r["bucket"] for r in over))
    elif under and not over:
        status = "UNDER_CONFIDENT"
        detail = ("probabilities are stated too low in "
                  + ", ".join(r["bucket"] for r in under))
    else:
        status = "MIXED"
        detail = ("over-confident in " + ", ".join(r["bucket"] for r in over)
                  + " and under-confident in " + ", ".join(r["bucket"] for r in under))

    return {"status": status, "n": total, "detail": detail,
            "worst_bucket": {"bucket": worst["bucket"], "gap": worst["gap"],
                             "n": worst["n"]},
            "unjudged_buckets": unjudged,
            "over_confident_buckets": [r["bucket"] for r in over],
            "under_confident_buckets": [r["bucket"] for r in under]}


# ------------------------------------------------------------------ corrections (gated)

def apply_temperature(probabilities, temperature):
    """Soften (T > 1) or sharpen (T < 1) a probability vector.

    T = 1 is the identity, expressed by returning the input unchanged so an unvalidated
    correction cannot perturb numbers by a floating-point hair.
    """
    if abs(temperature - 1.0) < 1e-12:
        return dict(probabilities)
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    q = {k: (probabilities[k] ** (1.0 / temperature))
         for k in probabilities if probabilities[k] is not None}
    total = sum(q.values())
    if total <= 0:
        return dict(probabilities)
    return {k: v / total for k, v in q.items()}


def log_loss(predictions):
    """Mean negative log likelihood of the actual outcomes. Lower is better."""
    rows = [p for p in predictions or [] if p.get("probabilities") and p.get("actual")]
    if not rows:
        return None
    total = 0.0
    for p in rows:
        value = p["probabilities"].get(p["actual"])
        if value is None:
            continue
        total -= math.log(max(min(value, 1 - 1e-12), 1e-12))
    return round(total / len(rows), 6)


def validate_temperature(train, test, candidates=(0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5)):
    """Fit a temperature on `train`, then decide whether it helps on `test`.

    This is the gate the directive asks for: a correction is only adopted when it improves
    the held-out score by more than sampling noise. Returns `adopt` plus the numbers that
    justify the answer, so the decision can be re-checked rather than taken on trust.
    """
    if not train or not test:
        return {"available": False, "adopt": False,
                "reason": "a correction needs both a fitting set and a held-out set"}

    baseline = log_loss(test)
    scored_train = [T for T in candidates
                    if log_loss(_rescore(train, T)) is not None]
    if not scored_train:
        return {"available": False, "adopt": False,
                "reason": "no candidate temperature could be scored"}

    best_t = min(scored_train, key=lambda T: log_loss(_rescore(train, T)))
    corrected = log_loss(_rescore(test, best_t))
    if baseline is None or corrected is None:
        return {"available": False, "adopt": False,
                "reason": "held-out set could not be scored"}

    # Paired differences, per match, against the uncorrected model - the same test the
    # ensemble gate uses.
    diffs = []
    for p in test:
        raw = p["probabilities"].get(p["actual"])
        adj = apply_temperature(p["probabilities"], best_t).get(p["actual"])
        if raw is None or adj is None:
            continue
        diffs.append(-math.log(max(min(adj, 1 - 1e-12), 1e-12))
                     - -math.log(max(min(raw, 1 - 1e-12), 1e-12)))
    mean_diff = sum(diffs) / len(diffs) if diffs else 0.0
    var = sum((d - mean_diff) ** 2 for d in diffs) / max(len(diffs) - 1, 1)
    se = math.sqrt(var / len(diffs)) if diffs and var > 0 else 0.0

    improvement = baseline - corrected
    adopt = bool(se > 0 and improvement > SIGNIFICANCE_SE * se)

    return {
        "available": True,
        "adopt": adopt,
        "best_temperature": best_t,
        "train_log_loss": log_loss(_rescore(train, best_t)),
        "baseline_log_loss": baseline,
        "corrected_log_loss": corrected,
        "improvement": round(improvement, 6),
        "standard_error": round(se, 6),
        "n_train": len(train),
        "n_test": len(test),
        # The reason quotes the actual numbers, so a reader can check the decision rather
        # than take it on trust.
        "reason": (
            f"the correction improves held-out log loss by {improvement:+.4f}, more than "
            f"two standard errors ({se:.4f}), so it is applied" if adopt else
            f"held-out log loss moved {improvement:+.4f} against a standard error of "
            f"{se:.4f} - within noise, so the correction is not applied"),
    }


def _rescore(predictions, temperature):
    out = []
    for p in predictions:
        out.append({"probabilities": apply_temperature(p["probabilities"], temperature),
                    "actual": p["actual"]})
    return out


# ------------------------------------------------------------------ the five-way view

def describe(prediction, calibration=None):
    """Split one prediction into the five things that must not be merged.

    The returned dict deliberately contains no key named `confidence`. That word has no
    precise meaning here - it could refer to the probability, the data, the model or the
    market - and a name that fits four different claims will be read as whichever one the
    reader finds most reassuring.
    """
    prediction = prediction or {}
    probabilities = prediction.get("probabilities") or {}
    completeness = prediction.get("completeness") or {}
    spread = prediction.get("disagreement") or {}
    evidence_summary = (prediction.get("evidence") or {}).get("summary") or {}

    quality_level = _quality_level(completeness.get("percent"), evidence_summary)
    return {
        "probability": {k: round(probabilities[k], 4) for k in OUTCOMES
                        if probabilities.get(k) is not None},
        "probability_note": "the chance of each result; this is not a statement of accuracy",

        "data_quality": {
            "completeness_pct": completeness.get("percent"),
            "verified_share": evidence_summary.get("verified_share"),
            "conflicted_inputs": evidence_summary.get("conflicted"),
            "level": quality_level,
            "absent": completeness.get("missing") or completeness.get("absent") or [],
            "note": "how much of the ideal input set was present and how much is verified",
        },

        "model_uncertainty": uncertainty(probabilities),

        "disagreement": {
            "available": bool(spread.get("available")),
            "level": spread.get("level"),
            "max_spread": spread.get("max_spread"),
            "note": "how far the independent models are from each other",
        },

        "readiness": {
            "match_state": prediction.get("match_state"),
            # Count what the user can actually read a number for, not what the evidence
            # merely supports. `market_readiness` has nine entries; five have no model.
            "markets_ready": len(prediction.get("markets_issued")
                                 if prediction.get("markets_issued") is not None
                                 else prediction.get("markets_ready") or []),
            # Out of EVERY registered market, not just the modelled ones. A denominator of
            # "issued" would make a fully-populated fixture read "4/4", which looks like
            # complete coverage when five markets have no model at all.
            "markets_total": len(market_registry.MARKETS),
            "note": "which markets the evidence supports right now",
        },

        "calibration": calibration or {
            "status": "UNKNOWN",
            "reason": "no backtest has been run against enough results yet",
        },
    }


def _quality_level(pct, evidence_summary):
    """A word for input quality. Named for what it measures, not for what it reassures."""
    if pct is None:
        return "unknown"
    if (evidence_summary.get("conflicted") or 0) > 0:
        return "disputed"
    if pct >= 85:
        return "complete"
    if pct >= 65:
        return "good"
    if pct >= 40:
        return "partial"
    return "thin"


# ------------------------------------------------------------------ version

CALIBRATION_VERSION = "v6.2-calibration-1"


def spec():
    """The calibration state, as data - so the UI and the docs cannot disagree."""
    return {
        "version": CALIBRATION_VERSION,
        "buckets": DEFAULT_BUCKETS,
        "significance_se": SIGNIFICANCE_SE,
        "min_sample_for_verdict": MIN_SAMPLE_FOR_VERDICT,
        "corrections_applied": {
            "temperature": None,
            "draw_shift": None,
        },
        "measured": {
            "temperature_scaling": "fitted T=0.9 on train; held-out log loss "
                                   "1.0569 -> 1.0606 (worse), rejected",
            "draw_shift": "fitted -0.02 on train; held-out log loss unchanged, rejected",
            "known_bias": "draws over-stated by about 1.7 points (0.2619 stated vs "
                          "0.2448 observed); reported, not corrected, because correcting "
                          "it did not improve the held-out score",
        },
    }
