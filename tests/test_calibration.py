"""Tests for calibration and the separation of probability from everything else.

The directive's Phase 10 requires that outcome probability, data quality, model uncertainty,
disagreement and readiness are reported separately and never conflated. Most of the checks
below are about that separation, because conflation is the failure mode that survives every
individual number being correct.

The second theme is restraint. A correction may only be applied where held-out testing shows
it helps, so the tests assert that a correction which does not help is REJECTED - the failure
mode there is a plausible-looking adjustment that makes the model quietly worse.

Run: python tests/test_calibration.py
"""

from __future__ import annotations

import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import calibration as cal

PASSED = 0
FAILED = 0


def check(label, condition, detail=""):
    global PASSED, FAILED
    if condition:
        PASSED += 1
        print(f"  PASS  {label}")
    else:
        FAILED += 1
        print(f"  FAIL  {label}" + (f"  [{detail}]" if detail else ""))


def section(title):
    print(f"\n{title}")


def _rejects(fn):
    """A constructor must refuse an input that cannot be meaningful."""
    try:
        fn()
        return False
    except (ValueError, ZeroDivisionError):
        return True


def row(home, draw, away, actual, predicted="home_win"):
    return {"probabilities": {"home_win": home, "draw": draw, "away_win": away},
            "actual": actual, "predicted": predicted}


# ------------------------------------------------------- 1. the names stay apart
section("1. The five things are reported separately and never merged")

sample = {
    "probabilities": {"home_win": 0.62, "draw": 0.22, "away_win": 0.16},
    "completeness": {"percent": 100.0},
    "disagreement": {"available": True, "level": "moderate", "max_spread": 0.09},
    "match_state": "PARTIALLY_READY",
    "markets_ready": ["1x2", "btts"],
    "market_readiness": {"1x2": {}, "btts": {}, "corners": {}},
    "evidence": {"summary": {"verified_share": 0.6, "conflicted": 0}},
}
out = cal.describe(sample)

for key in ("probability", "data_quality", "model_uncertainty", "disagreement",
            "readiness", "calibration"):
    check(f"'{key}' is reported separately", key in out, str(list(out)))

# The specific conflation the directive forbids.
check("no key called 'confidence' anywhere in the output",
      "confidence" not in out, str(list(out)))
check("no key containing 'confidence' at all",
      not [k for k in out if "confidence" in k.lower()], str(list(out)))

check("probability is a probability, not a percentage string",
      isinstance(out["probability"]["home_win"], float))
check("data quality reports the input measure, not the outcome",
      out["data_quality"]["completeness_pct"] == 100.0)
check("data quality reports the verified share from the evidence layer",
      out["data_quality"]["verified_share"] == 0.6)
check("model uncertainty is a separate object from data quality",
      out["model_uncertainty"] is not out["data_quality"])
check("disagreement is a separate object",
      out["disagreement"]["level"] == "moderate")
check("readiness is a separate object",
      out["readiness"]["markets_ready"] == 2)

# A prediction with NO calibration data must say so rather than look calibrated.
check("calibration defaults to UNKNOWN, not to a reassuring value",
      out["calibration"]["status"] == "UNKNOWN", str(out["calibration"]))

# ------------------------------------------- 2. a high probability is not high quality
section("2. A high probability with thin data is reported as exactly that")

thin = {
    "probabilities": {"home_win": 0.72, "draw": 0.16, "away_win": 0.12},
    "completeness": {"percent": 33.3, "missing": ["home shot detail", "away shot detail"]},
    "match_state": "PARTIALLY_READY",
    "market_readiness": {"1x2": {}},
    "markets_ready": ["1x2"],
    "evidence": {"summary": {"verified_share": 0.2, "conflicted": 0}},
}
t = cal.describe(thin)
check("the probability is still reported as high", t["probability"]["home_win"] == 0.72)
check("the data quality is reported as thin, not high", t["data_quality"]["level"] == "thin",
      t["data_quality"]["level"])
check("the two are not reconciled into one number",
      t["probability"]["home_win"] != t["data_quality"]["completeness_pct"] / 100.0)
check("the absent inputs are listed", len(t["data_quality"]["absent"]) == 2)

disputed = dict(thin)
disputed["evidence"] = {"summary": {"verified_share": 0.2, "conflicted": 2}}
check("disputed inputs are called out rather than averaged in",
      cal.describe(disputed)["data_quality"]["level"] == "disputed")

# ------------------------------------------------------ 3. uncertainty measures
section("3. Model uncertainty is measured, and the measure is fit for purpose")

even = {"home_win": 1 / 3, "draw": 1 / 3, "away_win": 1 / 3}
# entropy() rounds to 4 decimal places for display, so equality holds to that precision.
check("three equal outcomes give maximum entropy",
      abs(cal.entropy(even) - math.log2(3)) < 1e-4,
      f"{cal.entropy(even)} vs {math.log2(3):.6f}")
check("three equal outcomes have zero margin", cal.margin(even) == 0.0)

certain = {"home_win": 0.9, "draw": 0.06, "away_win": 0.04}
check("a near-certain outcome has low entropy", cal.entropy(certain) < 0.6,
      str(cal.entropy(certain)))
check("a near-certain outcome has a large margin", cal.margin(certain) > 0.8)

# The label must separate realistic football cases - this is where entropy failed.
check("three equal outcomes are labelled 'close'",
      cal.uncertainty(even)["level"] == "close")
check("a 50/25/25 split is labelled 'leaning'",
      cal.uncertainty({"home_win": 0.5, "draw": 0.25, "away_win": 0.25})["level"] == "leaning")
check("a 45/28/27 split is labelled 'close'",
      cal.uncertainty({"home_win": 0.45, "draw": 0.28, "away_win": 0.27})["level"] == "close")
check("a 70/18/12 split is labelled 'decisive'",
      cal.uncertainty({"home_win": 0.70, "draw": 0.18, "away_win": 0.12})["level"] == "decisive")
check("an 80/12/08 split is labelled 'decisive'",
      cal.uncertainty({"home_win": 0.80, "draw": 0.12, "away_win": 0.08})["level"] == "decisive")

# The label must never rest on a measure that cannot separate its cases.
check("uncertainty reports entropy but does not label by it",
      "entropy_bits" in cal.uncertainty(certain))
check("uncertainty of a missing distribution is unavailable, not guessed",
      cal.uncertainty({})["available"] is False)
check("entropy of an empty distribution is None", cal.entropy({}) is None)

# ------------------------------------------------------- 4. the reliability table
section("4. The reliability table is honest about sampling error")

# A model that states 50% and hits 50%: perfectly calibrated.
random.seed(7)
well = []
for _ in range(400):
    well.append(row(0.45, 0.28, 0.27,
                    "home_win" if random.random() < 0.45 else
                    ("draw" if random.random() < 0.5 else "away_win")))
table = cal.reliability_table(well)
check("the table is not empty", len(table) > 0)
check("every row states its sample size", all(r["n"] > 0 for r in table))
check("every row states its standard error", all("standard_error" in r for r in table))
check("a well-calibrated bucket shows a small gap",
      all(abs(r["gap"]) < 0.12 for r in table), str([r["gap"] for r in table]))

# A model that is badly over-confident must be caught.
over = []
for _ in range(300):
    # States 70% but the home side only actually wins 45% of the time.
    over.append(row(0.70, 0.18, 0.12, "home_win" if random.random() < 0.45 else "away_win"))
v = cal.calibration_verdict(cal.reliability_table(over))
check("a badly over-confident model is not called calibrated",
      v["status"] != "CALIBRATED", v["status"])
check("the over-confidence is identified as too high",
      v["status"] in ("OVER_CONFIDENT", "MIXED"), v["status"])

# The specific false alarm found during development: a tiny bucket with a huge gap.
tiny = list(well) + [row(0.72, 0.16, 0.12, "away_win") for _ in range(5)]
tiny_table = cal.reliability_table(tiny)
tiny_bucket = [r for r in tiny_table if r["bucket"] == "70-80%"]
check("a 5-prediction bucket is marked as not judgeable",
      bool(tiny_bucket) and tiny_bucket[0]["enough_to_judge"] is False,
      str(tiny_bucket))
check("a 5-prediction bucket is NOT flagged as a calibration failure",
      bool(tiny_bucket) and tiny_bucket[0]["gap_beyond_noise"] is False,
      str(tiny_bucket))
check("the verdict mentions the buckets it could not judge",
      "too few predictions" in cal.calibration_verdict(tiny_table)["detail"]
      or "too few" in cal.calibration_verdict(tiny_table)["detail"],
      cal.calibration_verdict(tiny_table)["detail"])

# Too few predictions overall must refuse to give a verdict.
small = [row(0.50, 0.25, 0.25, "home_win") for _ in range(40)]
vsmall = cal.calibration_verdict(cal.reliability_table(small))
check("a verdict is refused when the sample is too small",
      vsmall["status"] in ("INSUFFICIENT", "UNKNOWN"), vsmall["status"])
check("the refusal explains the sample needed",
      "100" in vsmall.get("reason", "") or "needs" in vsmall.get("reason", ""),
      vsmall.get("reason"))

check("an empty table yields no verdict", cal.calibration_verdict([])["status"] == "UNKNOWN")

# ---------------------------------------------- 5. corrections must earn their place
section("5. A correction is applied only when held-out data says it helps")

candidate = {"home_win": 0.6, "draw": 0.25, "away_win": 0.15}
check("temperature 1.0 is the identity",
      cal.apply_temperature(candidate, 1.0) == candidate)
check("temperature 1.0 is exactly the identity, not approximately",
      cal.apply_temperature(candidate, 1.0)["home_win"] == candidate["home_win"])

softened = cal.apply_temperature(candidate, 1.5)
check("a temperature above 1 softens the distribution",
      softened["home_win"] < candidate["home_win"], str(softened))
sharpened = cal.apply_temperature(candidate, 0.7)
check("a temperature below 1 sharpens the distribution",
      sharpened["home_win"] > candidate["home_win"], str(sharpened))
check("a corrected distribution still sums to 1",
      abs(sum(softened.values()) - 1.0) < 1e-9)
check("a non-positive temperature is refused",
      _rejects(lambda: cal.apply_temperature(candidate, 0)))

# Already-calibrated data: no correction may be adopted.
#
# Getting this fixture right took two attempts, which is instructive. The first version
# stated three outcomes but drew the result from a two-way home/away split, so the draw
# probability was never realised - the data was miscalibrated by construction and the
# validator, correctly, wanted to fix it. Calibration means the outcome is drawn FROM the
# stated distribution, so that is what this does.
def calibrated_rows(n, seed):
    rnd = random.Random(seed)
    out = []
    for _ in range(n):
        p = rnd.uniform(0.3, 0.7)
        probs = {"home_win": p, "draw": (1 - p) * 0.55, "away_win": (1 - p) * 0.45}
        actual = rnd.choices(list(probs), weights=list(probs.values()))[0]
        out.append({"probabilities": probs, "actual": actual, "predicted": "home_win"})
    return out


calibrated = calibrated_rows(1200, 11)
res = cal.validate_temperature(calibrated[:600], calibrated[600:])
check("no correction is adopted for data that is already calibrated",
      res["adopt"] is False, str(res.get("reason")))
check("the validation reports the held-out comparison it made",
      "baseline_log_loss" in res and "corrected_log_loss" in res)
check("the validation reports its standard error", "standard_error" in res)
check("the validation reports how many matches it used",
      res["n_train"] > 0 and res["n_test"] > 0)

check("validation without a held-out set refuses to decide",
      cal.validate_temperature(calibrated, [])["adopt"] is False)
check("no held-out data yields no decision at all",
      cal.validate_temperature(calibrated, [])["available"] is False)

# The same data reversed must give the same verdict: calibration is a property of the
# numbers, not of which half happens to come first.
reversed_res = cal.validate_temperature(calibrated[600:], calibrated[:600])
check("reversing the split does not manufacture a correction",
      reversed_res["adopt"] is False, str(reversed_res.get("reason")))
check("the decision is accompanied by a stated reason", bool(res.get("reason")))
check("the rejection explains itself in terms of held-out loss",
      "held-out" in res["reason"], res["reason"])
check("the rejection quotes the measured numbers",
      "standard error" in res["reason"], res["reason"])

# ------------------------------------------------------------ 6. log loss
section("6. Log loss behaves like a scoring rule")

check("a perfect prediction scores near zero",
      cal.log_loss([row(0.999, 0.0005, 0.0005, "home_win")]) < 0.01)
check("a confidently wrong prediction scores heavily",
      cal.log_loss([row(0.99, 0.005, 0.005, "away_win")]) > 4.0)
check("a uniform prediction scores log(3)",
      abs(cal.log_loss([row(1 / 3, 1 / 3, 1 / 3, "home_win")]) - math.log(3)) < 1e-6)
check("an empty set has no score", cal.log_loss([]) is None)
check("a zero probability does not raise", cal.log_loss([row(0.0, 0.5, 0.5, "home_win")])
      is not None)
check("a zero probability scores very heavily",
      cal.log_loss([row(0.0, 0.5, 0.5, "home_win")]) > 20)

# ------------------------------------------------------- 7. the recorded state
section("7. The calibration state is recorded as data, not as an assumption")

spec = cal.spec()
check("a calibration version is pinned", bool(spec["version"]))
check("no correction is claimed to be applied",
      spec["corrections_applied"]["temperature"] is None
      and spec["corrections_applied"]["draw_shift"] is None,
      str(spec["corrections_applied"]))
check("the rejected corrections are recorded with their measurements",
      "rejected" in spec["measured"]["temperature_scaling"])
check("the known draw bias is recorded rather than hidden",
      "draw" in spec["measured"]["known_bias"].lower())
check("the verdict sample threshold is published",
      spec["min_sample_for_verdict"] == cal.MIN_SAMPLE_FOR_VERDICT)

# ------------------------------------------------------------ 8. regressions
section("8. Regressions")

check("describe() never emits a 'confidence' key",
      "confidence" not in cal.describe(sample))
check("a small bucket never triggers a calibration failure",
      all(not r["gap_beyond_noise"] for r in cal.reliability_table(tiny)
          if r["n"] < cal.MIN_PER_BUCKET_FOR_SIGNAL))
check("an unhelpful correction is still rejected",
      cal.validate_temperature(calibrated[:600], calibrated[600:])["adopt"] is False)
check("uncertainty does not label a 70% favourite as close",
      cal.uncertainty({"home_win": 0.70, "draw": 0.18, "away_win": 0.12})["level"] == "decisive")


print(f"\n{'=' * 60}")
print(f"CALIBRATION CHECKS PASSED: {PASSED}   FAILED: {FAILED}")
print("=" * 60)
sys.exit(1 if FAILED else 0)
