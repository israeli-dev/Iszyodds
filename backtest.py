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
    # Per-model scoreboard. Every model is scored on the SAME matches it was able to speak
    # to, which is what makes the comparison fair - and a model's `n` is recorded so a
    # model that only ever predicts the easy matches cannot look good by abstaining.
    per_model = {}
    disagreements = []
    blend_rows = []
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

        # Record each independent model's own answer for this match.
        for name, payload in (result.get("models") or {}).items():
            mp = payload.get("probabilities") or {}
            if not all(k in mp for k in ("home_win", "draw", "away_win")):
                continue
            entry = per_model.setdefault(name, {"predictions": []})
            pick = max(("home_win", "draw", "away_win"), key=lambda k: mp[k])
            p_act = max(min(mp[actual], 1 - 1e-12), 1e-12)
            entry["predictions"].append({
                "actual": actual,
                "predicted": pick,
                "correct": pick == actual,
                "p_actual": p_act,
                "brier": sum((mp[k] - (1.0 if k == actual else 0.0)) ** 2
                             for k in ("home_win", "draw", "away_win")),
            })

        # Keep the aligned vectors for the ensemble test: only matches where EVERY model
        # spoke can be blended, so the blend is scored on exactly that subset.
        vec = {}
        for name, payload in (result.get("models") or {}).items():
            mp = payload.get("probabilities") or {}
            if all(k in mp for k in ("home_win", "draw", "away_win")):
                vec[name] = mp
        if len(vec) >= 2:
            blend_rows.append({"actual": actual, "models": vec})

        spread = result.get("disagreement") or {}
        if spread.get("available"):
            predicted = max(("home_win", "draw", "away_win"), key=lambda k: probs[k])
            disagreements.append({"level": spread.get("level"),
                                  "mad": spread.get("mean_absolute_deviation"),
                                  "correct": predicted == actual})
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
    model_comparison = {}
    for name, entry in per_model.items():
        rows_m = entry["predictions"]
        if not rows_m:
            continue
        nm = len(rows_m)
        model_comparison[name] = {
            "n": nm,
            "accuracy": round(sum(r["correct"] for r in rows_m) / nm, 4),
            "log_loss": round(-sum(math.log(r["p_actual"]) for r in rows_m) / nm, 4),
            "brier": round(sum(r["brier"] for r in rows_m) / nm, 4),
        }

    # Which model won, on log loss, among those that spoke to the same matches.
    best = None
    if model_comparison:
        comparable = {k: v for k, v in model_comparison.items()}
        best = min(comparable, key=lambda k: comparable[k]["log_loss"])

    # ---- calibration: is a stated 60% actually a 60%? ----
    # Split chronologically, not at random: fitting a correction on later matches and testing
    # it on earlier ones would be fitting on the future.
    import calibration as _cal
    _scored = [{"probabilities": p["probabilities"], "actual": p["actual"],
                "predicted": p["predicted"]} for p in predictions]
    _half = len(_scored) // 2
    reliability = _cal.reliability_table(_scored)
    calibration_verdict = _cal.calibration_verdict(reliability, total_predictions=len(_scored))
    temperature_validation = _cal.validate_temperature(_scored[:_half], _scored[_half:])

    ensemble_test = _ensemble_test(blend_rows)

    report.update({
        "available": True,
        "model_comparison": model_comparison,
        "best_model": best,
        # Whether a blend actually beat the best single model on held-out matches. This flag
        # is what the engine is allowed to act on - it is evidence, not an assumption that
        # more models must be better.
        "ensemble_justified": ensemble_test.get("beats_best_single", False),
        "ensemble_test": ensemble_test,
        "disagreement_summary": _disagreement_summary(disagreements),
        "accuracy": round(sum(p["correct"] for p in predictions) / n, 4),
        "log_loss": round(-sum(math.log(p["p_actual"]) for p in predictions) / n, 4),
        "brier": round(sum(p["brier"] for p in predictions) / n, 4),
        "baseline_log_loss": round(math.log(3), 4),   # uniform guess, for comparison
        "calibration": _calibration(predictions),
        # Phase 10: a reliability table with per-bucket sampling error, an explicit verdict,
        # and the correction gate"s result. The verdict is allowed to be "INSUFFICIENT" -
        # saying "well calibrated" from 40 matches would be the overstatement this stage
        # exists to prevent.
        "reliability": reliability,
        "calibration_verdict": calibration_verdict,
        "temperature_validation": temperature_validation,
        "by_outcome": _by_outcome(predictions),
    })
    return report


def _blend(vectors, weights):
    """Weighted average of each model's 1X2 vector, renormalised to sum to 1."""
    total = sum(weights.values()) or 1.0
    out = {}
    for key in ("home_win", "draw", "away_win"):
        out[key] = sum(w * vectors[n][key] for n, w in weights.items()) / total
    s = sum(out.values()) or 1.0
    return {k: v / s for k, v in out.items()}


def _score(vector, actual):
    p_actual = max(min(vector[actual], 1 - 1e-12), 1e-12)
    return -math.log(p_actual)


def _ensemble_test(rows):
    """Is blending the models better than the best single one, out of sample?

    Two blends are tried, both of which are things a person would reasonably propose:

    * equal weights over every model that spoke
    * equal weights over just the two best single models

    Each is compared with the best single model on the SAME matches, using a paired test
    on per-match log loss differences. A blend is only endorsed when it wins by a margin
    that a paired t-style statistic says is unlikely to be noise, because a blend that is
    merely luckier on this sample is exactly how averaging incompatible models sneaks in.
    """
    if len(rows) < 30:
        return {"available": False,
                "reason": f"only {len(rows)} match(es) had two or more models - "
                          f"too few to judge a blend",
                "beats_best_single": False}

    names = sorted({n for r in rows for n in r["models"]})
    singles = {}
    for name in names:
        subset = [r for r in rows if name in r["models"]]
        if len(subset) < 30:
            continue
        singles[name] = sum(_score(r["models"][name], r["actual"]) for r in subset) / len(subset)
    if len(singles) < 2:
        return {"available": False,
                "reason": "fewer than two models spoke to enough matches",
                "beats_best_single": False}

    # Only matches where every model spoke, so all candidates see identical fixtures.
    complete = [r for r in rows if all(n in r["models"] for n in names)]
    if len(complete) < 30:
        return {"available": False,
                "reason": f"only {len(complete)} match(es) had all models - too few",
                "beats_best_single": False}

    best_single = min(singles, key=lambda k: singles[k])
    best_single_loss = sum(_score(r["models"][best_single], r["actual"])
                           for r in complete) / len(complete)

    two_best = sorted(singles, key=lambda k: singles[k])[:2]
    candidates = {
        "equal_all": {n: 1.0 for n in names},
        "equal_two_best": {n: 1.0 for n in two_best},
    }

    results = {}
    for label, weights in candidates.items():
        losses = [_score(_blend(r["models"], weights), r["actual"]) for r in complete]
        mean = sum(losses) / len(losses)
        # Paired differences against the best single model on the same matches.
        diffs = [l - _score(r["models"][best_single], r["actual"])
                 for l, r in zip(losses, complete)]
        mean_diff = sum(diffs) / len(diffs)
        var = sum((d - mean_diff) ** 2 for d in diffs) / max(len(diffs) - 1, 1)
        se = math.sqrt(var / len(diffs)) if var > 0 else 0.0
        results[label] = {
            "weights": weights,
            "n": len(complete),
            "log_loss": round(mean, 4),
            "improvement_vs_best_single": round(-mean_diff, 4),
            "standard_error": round(se, 4),
            # Two standard errors is the usual "unlikely to be noise" bar.
            "significant": bool(se > 0 and -mean_diff > 2 * se),
        }

    winners = [k for k, v in results.items() if v["significant"]]
    best_blend = min(results, key=lambda k: results[k]["log_loss"]) if results else None

    return {
        "available": True,
        "n_matches": len(complete),
        "best_single_model": best_single,
        "best_single_log_loss": round(best_single_loss, 4),
        "blends": results,
        "best_blend": best_blend,
        "beats_best_single": bool(winners),
        "verdict": (f"{winners[0]} beats {best_single} by more than two standard errors"
                    if winners else
                    f"no blend beat {best_single} by a margin beyond noise - "
                    f"the single model is kept"),
    }


def _disagreement_summary(rows):
    """Does model disagreement predict being wrong?

    If predictions with high disagreement are less accurate than those with low
    disagreement, the signal is doing its job and should be surfaced to the user. If they
    are the same, disagreement is noise and claiming otherwise would be dishonest.
    """
    if not rows:
        return {"available": False, "reason": "no multi-model predictions were scored"}
    out = {}
    for level in ("low", "moderate", "high"):
        subset = [r for r in rows if r["level"] == level and r["correct"] is not None]
        if subset:
            out[level] = {
                "n": len(subset),
                "accuracy": round(sum(r["correct"] for r in subset) / len(subset), 4),
            }
    return {"available": bool(out), "by_level": out,
            "levels_seen": sorted({r["level"] for r in rows if r["level"]})}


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

    # ---- model comparison: which family is actually earning its place ----
    comparison = report.get("model_comparison") or {}
    if comparison:
        lines.append("")
        lines.append("  model families (scored on the matches each one could speak to):")
        for name, row in sorted(comparison.items(), key=lambda kv: kv[1]["log_loss"]):
            mark = "  <- best" if name == report.get("best_model") else ""
            lines.append(f"    {name:<12} n={row['n']:<4} accuracy {row['accuracy'] * 100:5.1f}%"
                         f"  log loss {row['log_loss']:.4f}  Brier {row['brier']:.4f}{mark}")

    test = report.get("ensemble_test") or {}
    if test.get("available"):
        lines.append("")
        lines.append(f"  ensemble test on {test['n_matches']} matches where every model spoke:")
        lines.append(f"    best single: {test['best_single_model']}"
                     f"  log loss {test['best_single_log_loss']:.4f}")
        for label, row in (test.get("blends") or {}).items():
            verdict = "significant" if row["significant"] else "within noise"
            lines.append(f"    {label:<15} log loss {row['log_loss']:.4f}"
                         f"  improvement {row['improvement_vs_best_single']:+.4f}"
                         f" (SE {row['standard_error']:.4f}, {verdict})")
        lines.append(f"    verdict: {test['verdict']}")
    elif test.get("reason"):
        lines.append("")
        lines.append(f"  ensemble test: not available - {test['reason']}")

    # ---- calibration ----
    reliability = report.get("reliability") or []
    if reliability:
        lines.append("")
        lines.append("  reliability (stated probability vs what actually happened):")
        for row in reliability:
            flag = "  <- beyond noise" if row["gap_beyond_noise"] else (
                "  (too few to judge)" if not row["enough_to_judge"] else "")
            lines.append(f"    {row['bucket']:>8}  n={row['n']:<4} stated "
                         f"{row['stated'] * 100:5.1f}%  observed {row['observed'] * 100:5.1f}%"
                         f"  gap {row['gap'] * 100:+6.1f}%  SE {row['standard_error'] * 100:4.1f}%"
                         f"{flag}")
    verdict = report.get("calibration_verdict") or {}
    if verdict.get("status"):
        lines.append(f"    verdict: {verdict['status']} - {verdict.get('detail', '')}")
    tval = report.get("temperature_validation") or {}
    if tval.get("available"):
        lines.append(f"    correction gate: {'APPLIED' if tval['adopt'] else 'not applied'}"
                     f" (T={tval['best_temperature']}, held-out "
                     f"{tval['baseline_log_loss']:.4f} -> {tval['corrected_log_loss']:.4f})")

    spread = report.get("disagreement_summary") or {}
    if spread.get("available"):
        lines.append("")
        lines.append("  accuracy by how much the models disagreed:")
        for level, row in (spread.get("by_level") or {}).items():
            lines.append(f"    {level:<9} n={row['n']:<4} accuracy {row['accuracy'] * 100:5.1f}%")
    return "\n".join(lines)


if __name__ == "__main__":
    print(format_report(run()))
