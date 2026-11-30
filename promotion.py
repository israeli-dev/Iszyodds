"""
promotion.py - champion/challenger model selection with a rollback that works.
=============================================================================

THE PROBLEM
-----------
Changing a model is easy. Deciding whether the change was an improvement is not, and the
usual failure is not "we picked a worse model" - it is "we cannot tell, so we keep the
change because it felt better".

This module makes the decision mechanical:

    champion      the model currently serving predictions
    challenger    a candidate that may replace it
    promote       only when the challenger wins on held-out matches by more than noise
    roll back     always possible, because the previous champion is still recorded

WHAT "BETTER" MEANS, AND WHY IT IS NOT ACCURACY
-----------------------------------------------
Accuracy is the wrong yardstick for a probability model. A model that says 51% about
everything can have the same accuracy as a well-calibrated one that says 80% when it is
sure, and only one of them is useful. Promotion is decided on **log loss** (how much
probability the model gave to what actually happened), because that is the quantity a
forecast is actually judged on and it punishes confident wrongness.

The gate is the same one used by the ensemble and the calibration correction: the
challenger must beat the champion by more than two standard errors on held-out matches.
Without that bar, a model that is lucky on 40 matches gets promoted, and the promoted model
is the one that was lucky rather than the one that was right.

WHY ROLLBACK IS THE POINT
-------------------------
A promotion process that cannot be reversed is not a process, it is a commitment. Every
promotion writes the state it replaced, so `rollback()` restores the previous champion with
the reason recorded. The history is append-only (files, not overwrites) so an audit can see
what was champion when, and why it changed.
"""

from __future__ import annotations

import json
import math
import os
import pathlib

#: The bar a challenger must clear, in standard errors. Same value as the ensemble and
#: calibration gates - one number to explain, not three.
SIGNIFICANCE_SE = 2.0

#: Below this many held-out matches a comparison cannot decide anything.
MIN_COMPARISON_MATCHES = 100

PROMOTION_LOG = "promotion_history.jsonl"


def _log_path(directory=None):
    base = pathlib.Path(directory) if directory else pathlib.Path(".")
    return base / PROMOTION_LOG


def log_loss(predictions):
    """Mean negative log likelihood. `predictions` is [{probabilities, actual}]."""
    rows = [p for p in predictions or []
            if p.get("probabilities") and p.get("actual")]
    if not rows:
        return None
    total = 0.0
    for p in rows:
        value = p["probabilities"].get(p["actual"])
        if value is None:
            return None
        total -= math.log(max(min(value, 1 - 1e-12), 1e-12))
    return round(total / len(rows), 6)


def compare(champion_predictions, challenger_predictions,
            min_matches=MIN_COMPARISON_MATCHES):
    """Paired comparison of two models on the same matches.

    Both lists must cover the same fixtures - the pairing is what makes the comparison
    meaningful. Matching on `fixture_id` where available, otherwise by position, and the
    result says which was used so a reader is not guessing.
    """
    if not champion_predictions or not challenger_predictions:
        return {"decidable": False,
                "reason": "a comparison needs predictions from both models",
                "recommendation": "KEEP_CHAMPION"}

    champion_by_id = {p.get("fixture_id"): p for p in champion_predictions
                      if p.get("fixture_id") is not None}
    challenger_by_id = {p.get("fixture_id"): p for p in challenger_predictions
                        if p.get("fixture_id") is not None}

    if champion_by_id and challenger_by_id:
        shared = sorted(set(champion_by_id) & set(challenger_by_id))
        paired = [(champion_by_id[k], challenger_by_id[k]) for k in shared]
        pairing = "fixture_id"
    else:
        paired = list(zip(champion_predictions, challenger_predictions))
        pairing = "position"

    if len(paired) < min_matches:
        return {"decidable": False,
                "paired": len(paired),
                "pairing": pairing,
                "reason": f"only {len(paired)} matched fixture(s); a promotion decision "
                          f"needs {min_matches}",
                "recommendation": "KEEP_CHAMPION"}

    diffs = []
    skipped = 0
    for champ, chall in paired:
        actual = champ.get("actual")
        if actual is None or chall.get("actual") != actual:
            skipped += 1
            continue
        pc = champ["probabilities"].get(actual)
        pl = chall["probabilities"].get(actual)
        if pc is None or pl is None:
            skipped += 1
            continue
        diffs.append(-math.log(max(min(pl, 1 - 1e-12), 1e-12))
                     - -math.log(max(min(pc, 1 - 1e-12), 1e-12)))

    if not diffs:
        return {"decidable": False, "reason": "no pairable outcomes",
                "recommendation": "KEEP_CHAMPION"}

    champion_ll = log_loss([p for p, _ in paired])
    challenger_ll = log_loss([q for _, q in paired])
    if champion_ll is None or challenger_ll is None:
        return {"decidable": False, "reason": "a model could not be scored",
                "recommendation": "KEEP_CHAMPION"}

    mean_diff = sum(diffs) / len(diffs)
    var = sum((d - mean_diff) ** 2 for d in diffs) / max(len(diffs) - 1, 1)
    se = math.sqrt(var / len(diffs)) if var > 0 else 0.0

    # Negative mean_diff means the challenger gave MORE probability to what happened.
    improvement = -mean_diff
    promote = bool(se > 0 and improvement > SIGNIFICANCE_SE * se)

    if promote:
        recommendation = "PROMOTE"
        reason = (f"the challenger improves held-out log loss by {improvement:+.4f}, more "
                  f"than two standard errors ({se:.4f})")
    elif improvement > 0:
        recommendation = "KEEP_CHAMPION"
        reason = (f"the challenger improves log loss by only {improvement:+.4f} against a "
                  f"standard error of {se:.4f} - within noise, so the champion is kept")
    else:
        recommendation = "KEEP_CHAMPION"
        reason = (f"the challenger is worse: log loss moved {improvement:+.4f} against a "
                  f"standard error of {se:.4f}")

    return {
        "decidable": True,
        "paired": len(paired),
        "skipped": skipped,
        "pairing": pairing,
        "champion_log_loss": champion_ll,
        "challenger_log_loss": challenger_ll,
        "improvement": round(improvement, 6),
        "standard_error": round(se, 6),
        "significant": promote,
        "recommendation": recommendation,
        "reason": reason,
    }


# ------------------------------------------------------------------ the records

def _append(record, directory=None):
    path = _log_path(directory)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")
    return path


def history(directory=None):
    """Every promotion event, oldest first. Append-only; nothing is ever rewritten."""
    path = _log_path(directory)
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue
    return out


def current_champion(directory=None):
    """The champion in force right now, or None if nothing has been promoted."""
    for record in reversed(history(directory)):
        if record.get("event") in ("promote", "rollback"):
            return record.get("to")
    return None


def promote(challenger, comparison, champion=None, directory=None, note=""):
    """Record a promotion. Refuses unless the comparison actually recommends it.

    The refusal is the important part: this function will not promote on a comparison that
    did not clear the bar, so a caller cannot decide to promote "because it looks better".
    """
    if not comparison.get("decidable"):
        return {"ok": False, "reason": comparison.get("reason", "no comparison")}
    if comparison.get("recommendation") != "PROMOTE":
        return {"ok": False, "reason": comparison.get("reason",
                                                      "the comparison did not recommend it")}

    previous = champion if champion is not None else current_champion(directory)
    record = {
        "event": "promote",
        "from": previous,
        "to": challenger,
        "champion_log_loss": comparison.get("champion_log_loss"),
        "challenger_log_loss": comparison.get("challenger_log_loss"),
        "improvement": comparison.get("improvement"),
        "standard_error": comparison.get("standard_error"),
        "paired": comparison.get("paired"),
        "note": note,
    }
    _append(record, directory)
    return {"ok": True, "champion": challenger, "previous": previous, "record": record}


def rollback(directory=None, reason="", to=None):
    """Restore the previous champion.

    `to` names a specific version; without it, the champion before the most recent
    promotion is restored. Refuses when there is nothing to go back to, rather than
    pretending it succeeded.
    """
    events = history(directory)
    promotions = [e for e in events if e.get("event") == "promote"]
    if not promotions:
        return {"ok": False, "reason": "no promotion has been recorded, so there is "
                                       "nothing to roll back to"}

    if to is None:
        target = promotions[-1].get("from")
        if target is None:
            return {"ok": False,
                    "reason": "the most recent promotion replaced no earlier champion"}
    else:
        target = to

    record = {"event": "rollback", "from": promotions[-1].get("to"), "to": target,
              "reason": reason or "rolled back by operator"}
    _append(record, directory)
    return {"ok": True, "champion": target, "record": record}


def spec():
    """The promotion contract, as data."""
    return {
        "significance_se": SIGNIFICANCE_SE,
        "min_comparison_matches": MIN_COMPARISON_MATCHES,
        "metric": "log loss on held-out matches",
        "why_not_accuracy": ("accuracy cannot distinguish a well-calibrated model from one "
                             "that always says 51%"),
        "log_file": PROMOTION_LOG,
        # Named explicitly: a reader of the spec should not have to infer that undoing a
        # promotion is possible, because the usual answer in such systems is that it is not.
        "rollback": "a rollback restores the previous champion whenever one is recorded",
    }
