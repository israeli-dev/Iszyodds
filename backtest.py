"""
backtest.py - honest evaluation of the prediction engine.
========================================================

WHY THIS FILE EXISTS
--------------------
The old README claimed "85% accuracy" and it was not reproducible, so it was deleted. The
rule this project now follows: a performance number may only be stated when this script
produced it, on matches the model had not seen.

WHAT IT MEASURES
----------------
For each finished match, chronologically:

    1. build features using ONLY matches before that kickoff (the store enforces it);
    2. predict;
    3. compare with the actual result.

Metrics (all standard, all defined so you can check them by hand):

    accuracy        share of correct 1X2 picks
    log loss        -mean(ln p(outcome)); punishes confident mistakes hardest.
                    A coin-flip on 3 outcomes scores 1.0986. LOWER IS BETTER.
    Brier score     mean squared error of the three probabilities. LOWER IS BETTER.
    calibration     of all matches predicted 50-60% for the home win, how often did the
                    home side actually win? If those disagree by a lot, the model is
                    over- or under-confident.

Chronological train/test separation is inherent here rather than bolted on: the model has
no training step at all (it is a formula), and features are always cut at the kickoff, so
a match cannot see its own future. The first `warmup` matches are skipped so predictions
are not made from a nearly empty store.

WHAT IT DOES NOT DO
-------------------
It does not compute ROI. ROI needs real historical odds, and inventing them would repeat
exactly the dishonesty this refactor is meant to remove.
"""

from __future__ import annotations

import math
from datetime import datetime

import canonical
import features
import predictor


def _outcome(home_goals, away_goals):
    if home_goals > away_goals:
        return "home_win"
    if home_goals == away_goals:
        return "draw"
    return "away_win"


def run(league_id=None, season=None, window=5, limit=300, warmup=5, db_path=None,
        min_kickoff=None, max_kickoff=None):
    """Evaluate the engine over stored finished matches. Returns a report dict.

    `warmup` is the number of finished matches (per league) ignored before scoring starts,
    because predicting from an empty database would measure the scheduler, not the model.
    """
    with canonical.connect(db_path) as conn:
        sql = ("SELECT * FROM fixtures WHERE status='finished' "
               "AND home_goals IS NOT NULL AND away_goals IS NOT NULL")
        params = []
        if league_id is not None:
            sql += " AND league_id=?"
            params.append(int(league_id))
        if season is not None:
            sql += " AND season=?"
            params.append(int(season))
        if min_kickoff:
            sql += " AND kickoff_utc >= ?"
            params.append(str(min_kickoff))
        if max_kickoff:
            sql += " AND kickoff_utc <= ?"
            params.append(str(max_kickoff))
        sql += " ORDER BY kickoff_utc ASC"
        rows = [dict(r) for r in conn.execute(sql, params).fetchall()]

    predictions = []
    skipped = {"no_features": 0, "insufficient": 0}
    for index, fixture in enumerate(rows):
        if index < warmup:
            continue
        feature_set, reason = features.build_feature_set(fixture, window=window, db_path=db_path)
        if feature_set is None:
            skipped["no_features"] += 1
            continue
        feature_set["fixture"] = fixture
        result = predictor.predict(feature_set, window=window)
        if not result.get("available"):
            skipped["insufficient"] += 1
            continue

        probs = result["probabilities"]
        actual = _outcome(fixture["home_goals"], fixture["away_goals"])
        predicted = max(("home_win", "draw", "away_win"), key=lambda k: probs[k])
        p_actual = max(min(probs[actual], 1 - 1e-12), 1e-12)   # clamp: ln(0) is -inf

        predictions.append({
            "fixture_id": fixture["provider_fixture_id"],
            "kickoff_utc": fixture["kickoff_utc"],
            "actual": actual,
            "predicted": predicted,
            "p_actual": p_actual,
            "probabilities": {k: probs[k] for k in ("home_win", "draw", "away_win")},
            "correct": predicted == actual,
            "brier": sum((probs[k] - (1.0 if k == actual else 0.0)) ** 2
                         for k in ("home_win", "draw", "away_win")),
        })

    report = {
        "model_version": predictor.MODEL_VERSION,
        "window": window,
        "matches_considered": len(rows),
        "predictions": len(predictions),
        "skipped": skipped,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }

    if not predictions:
        # Say WHY, because the two causes need completely different fixes.
        if not rows:
            reason = ("no finished matches with results in the store yet - "
                      "the backtest scores real results, so it needs some first")
        elif report["skipped"]["insufficient"] >= len(rows) - warmup:
            reason = (f"{report['skipped']['insufficient']} match(es) refused because neither "
                      f"side had {predictor.MIN_MATCHES_PER_SIDE}+ prior matches. The engine will "
                      f"not score a prediction it would not have made, so more history is needed.")
        else:
            reason = "no scoreable predictions - store too small"
        report.update({"available": False, "reason": reason})
        return report

    n = len(predictions)
    report.update({
        "available": True,
        "accuracy": round(sum(p["correct"] for p in predictions) / n, 4),
        "log_loss": round(-sum(math.log(p["p_actual"]) for p in predictions) / n, 4),
        "brier": round(sum(p["brier"] for p in predictions) / n, 4),
        "baseline_log_loss": round(math.log(3), 4),   # uniform guess, for comparison
        "calibration": _calibration(predictions),
        "by_outcome": _by_outcome(predictions),
    })
    return report


def _calibration(predictions, buckets=5):
    """Compare predicted probability with observed frequency, per bucket.

    A well-calibrated model has predicted ≈ observed in every row. The `gap` column is what
    matters: a large gap means the probabilities cannot be read as frequencies.
    """
    edges = [(i / buckets, (i + 1) / buckets) for i in range(buckets)]
    out = []
    for lo, hi in edges:
        # Every prediction contributes its probability for the outcome it favoured; that is
        # the number a user actually reads off the screen.
        rows = [p for p in predictions
                if lo <= p["probabilities"][p["predicted"]] < hi or
                (hi == 1.0 and p["probabilities"][p["predicted"]] == 1.0)]
        if not rows:
            continue
        predicted_avg = sum(p["probabilities"][p["predicted"]] for p in rows) / len(rows)
        observed = sum(p["correct"] for p in rows) / len(rows)
        out.append({
            "bucket": f"{int(lo * 100)}-{int(hi * 100)}%",
            "n": len(rows),
            "predicted": round(predicted_avg, 4),
            "observed": round(observed, 4),
            "gap": round(observed - predicted_avg, 4),
        })
    return out


def _by_outcome(predictions):
    """Accuracy split by what actually happened - shows which outcome is hardest."""
    out = {}
    for key in ("home_win", "draw", "away_win"):
        rows = [p for p in predictions if p["actual"] == key]
        if rows:
            out[key] = {
                "n": len(rows),
                "predicted_correctly": sum(p["correct"] for p in rows),
                "mean_prob_for_actual": round(sum(p["p_actual"] for p in rows) / len(rows), 4),
            }
    return out


def format_report(report):
    """Render a report as plain text (used by the CLI and the Audit tab)."""
    lines = [f"Backtest - {report.get('model_version')} (window {report.get('window')})"]
    if not report.get("available"):
        lines.append(f"  no report: {report.get('reason')}")
        return "\n".join(lines)

    lines += [
        f"  matches considered : {report['matches_considered']}",
        f"  predictions scored : {report['predictions']}",
        f"  skipped            : {report['skipped']}",
        f"  accuracy           : {report['accuracy'] * 100:.1f}%",
        f"  log loss           : {report['log_loss']:.4f}"
        f"   (uniform guess = {report['baseline_log_loss']})",
        f"  Brier score        : {report['brier']:.4f}",
        "",
        "  calibration (predicted vs observed, for the pick shown to a user):",
    ]
    for row in report["calibration"]:
        lines.append(f"    {row['bucket']:>8}  n={row['n']:<4} predicted {row['predicted'] * 100:5.1f}%"
                     f"  observed {row['observed'] * 100:5.1f}%  gap {row['gap'] * 100:+5.1f}%")
    lines.append("")
    lines.append("  by actual outcome:")
    for key, row in report["by_outcome"].items():
        lines.append(f"    {key:<10} n={row['n']:<4} correct {row['predicted_correctly']:<3}"
                     f" mean probability {row['mean_prob_for_actual'] * 100:.1f}%")
    return "\n".join(lines)


if __name__ == "__main__":
    print(format_report(run()))
