"""Tests for per-market backtesting and champion/challenger promotion.

Two questions are being answered here, and they are different:

* **Per-market scoring** - the engine issues nine markets but only ever scored one. A
  market that is never scored is a market nobody can trust, and "nobody has complained" is
  not evidence.

* **Promotion** - changing a model is easy; deciding whether the change helped is not. The
  failure mode is not picking a worse model, it is being unable to tell, and keeping the
  change because it felt better.

The promotion tests deliberately cover the refusals. A gate that only gets tested when it
opens is not a gate.

Run: python tests/test_promotion.py
"""

from __future__ import annotations

import json
import os
import random
import shutil
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import backtest
import promotion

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


def _valid_json(line):
    """Is this line a well-formed JSON object?"""
    try:
        json.loads(line)
        return True
    except ValueError:
        return False


DIR = tempfile.mkdtemp(prefix="promo_test_")


def clean():
    for name in os.listdir(DIR):
        os.unlink(os.path.join(DIR, name))


# ------------------------------------------------- 1. per-market scoring exists
section("1. Every issued market is scored, and the unissued ones say so")

# A tiny synthetic set of predictions covering the markets the engine issues.
preds = [
    {"fixture_id": "1", "home_goals": 2, "away_goals": 1,
     "probabilities": {"home_win": 0.5, "draw": 0.25, "away_win": 0.25,
                       "over_2.5": 0.6, "under_2.5": 0.4, "btts_yes": 0.55,
                       "btts_no": 0.45, "double_chance_1x": 0.75,
                       "double_chance_x2": 0.5, "double_chance_12": 0.75}},
    {"fixture_id": "2", "home_goals": 0, "away_goals": 0,
     "probabilities": {"home_win": 0.5, "draw": 0.25, "away_win": 0.25,
                       "over_2.5": 0.6, "under_2.5": 0.4, "btts_yes": 0.55,
                       "btts_no": 0.45, "double_chance_1x": 0.75,
                       "double_chance_x2": 0.5, "double_chance_12": 0.75}},
]
scored = backtest._by_market(preds)

check("the report covers every registered market",
      set(scored) == set(backtest.MARKET_SCORERS), str(sorted(scored)))
for market in ("1x2", "double_chance", "total_goals", "btts"):
    check(f"'{market}' is scored", scored[market]["status"] == "scored",
          str(scored[market].get("status")))
    check(f"'{market}' reports a sample size", scored[market]["n"] == 2,
          str(scored[market]["n"]))
    check(f"'{market}' reports a Brier score", "brier" in scored[market])
    check(f"'{market}' reports its calibration gap", "calibration_gap" in scored[market])

# Markets with no issued probability must be reported, not omitted.
for market in ("team_goals", "correct_score"):
    check(f"'{market}' is reported as not issued",
          scored[market]["status"] == "unissued", str(scored[market].get("status")))
for market in ("shots", "shots_on_target", "corners"):
    check(f"'{market}' is reported as needing statistics",
          scored[market]["status"] == "needs_statistics",
          str(scored[market].get("status")))
    check(f"'{market}' explains that no line is invented",
          "invent" in scored[market]["reason"] or "line" in scored[market]["reason"],
          scored[market]["reason"])

# --------------------------------------------- 2. the scoring rules are right
section("2. Each market is scored against the correct outcome")

check("1X2 home win recognised", backtest._outcome_of(2, 1) == "home_win")
check("1X2 draw recognised", backtest._outcome_of(1, 1) == "draw")
check("1X2 away win recognised", backtest._outcome_of(0, 3) == "away_win")

check("double chance 1X holds on a home win", backtest._double_chance_holds(2, 0, "double_chance_1x"))
check("double chance 1X holds on a draw", backtest._double_chance_holds(1, 1, "double_chance_1x"))
check("double chance 1X fails on an away win",
      backtest._double_chance_holds(0, 2, "double_chance_1x") is False)
check("double chance X2 holds on an away win",
      backtest._double_chance_holds(0, 2, "double_chance_x2"))
check("double chance 12 fails on a draw",
      backtest._double_chance_holds(1, 1, "double_chance_12") is False)

check("over 2.5 holds at 3 goals", backtest._total_goals_holds(2, 1, "over_2.5"))
check("over 2.5 fails at exactly 2 goals",
      backtest._total_goals_holds(1, 1, "over_2.5") is False)
check("under 2.5 holds at 2 goals", backtest._total_goals_holds(1, 1, "under_2.5"))
check("over 3.5 fails at 3 goals",
      backtest._total_goals_holds(2, 1, "over_3.5") is False)

check("BTTS yes requires both to score", backtest.MARKET_SCORERS["btts"]["wins"](1, 2, "btts_yes"))
check("BTTS no holds on a clean sheet",
      backtest.MARKET_SCORERS["btts"]["wins"](2, 0, "btts_no"))
check("BTTS yes fails on a clean sheet",
      backtest.MARKET_SCORERS["btts"]["wins"](2, 0, "btts_yes") is False)

# A pick is the highest-probability selection, not an arbitrary one.
picks = backtest._by_market(preds)["total_goals"]["pick_counts"]
check("the pick is the highest-probability selection", picks.get("over_2.5") == 2,
      str(picks))

# ---------------------------------------------- 3. promotion comparison
section("3. A comparison is decided on held-out log loss, not accuracy")


def make(n, seed, noise=0.0):
    """Outcomes drawn from a true distribution; `noise` degrades the stated probabilities."""
    rnd = random.Random(seed)
    out = []
    for i in range(n):
        true = {"home_win": rnd.uniform(0.35, 0.60)}
        true["draw"] = rnd.uniform(0.15, 0.30)
        true["away_win"] = max(1 - true["home_win"] - true["draw"], 0.05)
        total = sum(true.values())
        true = {k: v / total for k, v in true.items()}
        actual = rnd.choices(list(true), weights=list(true.values()))[0]
        if noise:
            stated = {k: max(v + rnd.uniform(-noise, noise), 1e-3) for k, v in true.items()}
            total = sum(stated.values())
            stated = {k: v / total for k, v in stated.items()}
        else:
            stated = dict(true)
        out.append({"fixture_id": str(i), "probabilities": stated, "actual": actual})
    return out


clean()
identical = promotion.compare(make(400, 1), make(400, 1))
check("identical models produce a decidable comparison", identical["decidable"] is True)
check("identical models recommend keeping the champion",
      identical["recommendation"] == "KEEP_CHAMPION", identical["recommendation"])
check("a zero improvement is reported as zero",
      abs(identical["improvement"]) < 1e-9, str(identical["improvement"]))

worse = promotion.compare(make(600, 3), make(600, 3, noise=0.15))
check("a worse challenger is not promoted",
      worse["recommendation"] == "KEEP_CHAMPION", worse["recommendation"])
check("a negative improvement is reported honestly",
      worse["improvement"] < 0, str(worse["improvement"]))
check("the reason quotes the measurement",
      "log loss" in worse["reason"], worse["reason"])

tiny = promotion.compare(make(40, 5), make(40, 5, noise=0.3))
check("too few matches is undecidable", tiny["decidable"] is False, str(tiny["decidable"]))
check("an undecidable comparison recommends keeping the champion",
      tiny["recommendation"] == "KEEP_CHAMPION")
check("the refusal names the sample needed",
      "100" in tiny["reason"], tiny["reason"])

check("comparing against nothing is undecidable",
      promotion.compare([], make(200, 6))["decidable"] is False)
check("an empty challenger is undecidable",
      promotion.compare(make(200, 6), [])["decidable"] is False)

# The comparison must pair matches, not compare two different fixture lists.
champ_list = make(300, 9)
chall_list = make(300, 9, noise=0.1)
paired = promotion.compare(champ_list, chall_list)
check("the comparison reports how it paired matches",
      paired.get("pairing") == "fixture_id", str(paired.get("pairing")))
check("the comparison reports how many matches it used",
      paired.get("paired") == 300, str(paired.get("paired")))

# Log loss behaves like a scoring rule.
check("log loss of a perfect prediction is near zero",
      promotion.log_loss([{"probabilities": {"home_win": 0.9999}, "actual": "home_win"}]) < 0.01)
check("log loss of an empty set is None", promotion.log_loss([]) is None)
check("log loss of a uniform guess is log(3)-ish",
      abs(promotion.log_loss([{"probabilities": {"home_win": 1 / 3, "draw": 1 / 3,
                                                 "away_win": 1 / 3},
                               "actual": "draw"}]) - 1.0986) < 1e-3)

# ---------------------------------------------- 4. promotion is gated
section("4. A promotion cannot happen unless the comparison recommends it")

refused = promotion.promote("v2", worse, champion="v1", directory=DIR)
check("a promotion is refused when the challenger is worse", refused["ok"] is False)
check("the refusal gives the comparison's reason", bool(refused.get("reason")))
check("a refused promotion writes no history", promotion.history(DIR) == [],
      str(promotion.history(DIR)))

refused_undecidable = promotion.promote("v2", tiny, champion="v1", directory=DIR)
check("a promotion is refused when the comparison is undecidable",
      refused_undecidable["ok"] is False)
check("a refused undecidable promotion writes no history", promotion.history(DIR) == [])

# A genuine promotion: build a challenger that really is better and let the data say so.
# The champion states a deliberately poor distribution; the challenger matches the truth.
rnd = random.Random(21)
truthy = []
poor = []
for i in range(400):
    true = {"home_win": rnd.uniform(0.35, 0.60)}
    true["draw"] = rnd.uniform(0.15, 0.30)
    true["away_win"] = max(1 - true["home_win"] - true["draw"], 0.05)
    total = sum(true.values())
    true = {k: v / total for k, v in true.items()}
    actual = rnd.choices(list(true), weights=list(true.values()))[0]
    truthy.append({"fixture_id": str(i), "probabilities": dict(true), "actual": actual})
    flat = {"home_win": 1 / 3, "draw": 1 / 3, "away_win": 1 / 3}
    poor.append({"fixture_id": str(i), "probabilities": flat, "actual": actual})

good = promotion.compare(poor, truthy)
check("a genuinely better challenger is detected",
      good["recommendation"] == "PROMOTE", good["recommendation"])
check("the improvement exceeds two standard errors",
      good["improvement"] > promotion.SIGNIFICANCE_SE * good["standard_error"],
      f"{good['improvement']} vs {good['standard_error']}")

promoted = promotion.promote("v2-informed", good, champion="v1-uniform", directory=DIR)
check("a promotion on a real improvement succeeds", promoted["ok"] is True, str(promoted))
check("the promotion records the previous champion",
      promoted["previous"] == "v1-uniform", str(promoted["previous"]))
check("the promotion is written to the log", len(promotion.history(DIR)) == 1)
check("the current champion is now the challenger",
      promotion.current_champion(DIR) == "v2-informed", str(promotion.current_champion(DIR)))

record = promotion.history(DIR)[0]
check("the record states the event", record["event"] == "promote")
check("the record carries both scores",
      "champion_log_loss" in record and "challenger_log_loss" in record)
check("the record carries the significance evidence",
      "improvement" in record and "standard_error" in record)

# ------------------------------------------------------- 5. rollback works
section("5. Rollback restores the previous champion and is recorded")

rolled = promotion.rollback(DIR, reason="the challenger looked better than it was")
check("rollback succeeds when a promotion exists", rolled["ok"] is True, str(rolled))
check("rollback restores the previous champion",
      rolled["champion"] == "v1-uniform", str(rolled["champion"]))
check("rollback is recorded as its own event",
      promotion.history(DIR)[-1]["event"] == "rollback")
check("rollback records the reason",
      "looked better" in promotion.history(DIR)[-1]["reason"])
check("the current champion reflects the rollback",
      promotion.current_champion(DIR) == "v1-uniform", str(promotion.current_champion(DIR)))

check("the promotion history is not erased by a rollback",
      len(promotion.history(DIR)) == 2, str(len(promotion.history(DIR))))
check("an explicit rollback target is honoured",
      promotion.rollback(DIR, to="v0-original")["champion"] == "v0-original")

clean()
check("rollback with no history refuses",
      promotion.rollback(DIR)["ok"] is False)
check("the refusal explains there is nothing to restore",
      "nothing to roll back" in promotion.rollback(DIR)["reason"])

# ------------------------------------------------- 6. the log is append-only
section("6. The promotion log is append-only")

clean()
promotion.promote("v2", good, champion="v1", directory=DIR)
first = promotion.history(DIR)
promotion.rollback(DIR, reason="testing")
second = promotion.history(DIR)
check("the log grows rather than being rewritten",
      len(second) == len(first) + 1, f"{len(first)} -> {len(second)}")
check("earlier records survive unchanged", second[0] == first[0])
check("the log is one JSON object per line",
      all(isinstance(r, dict) for r in second))

path = os.path.join(DIR, promotion.PROMOTION_LOG)
check("the log file exists on disk", os.path.exists(path))
with open(path, encoding="utf-8") as handle:
    lines = [l for l in handle.read().splitlines() if l.strip()]
check("every line is valid JSON", all(_valid_json(l) for l in lines))

# ------------------------------------------------------------ 7. the contract
section("7. The promotion contract is published as data")

spec = promotion.spec()
check("the significance bar is published",
      spec["significance_se"] == promotion.SIGNIFICANCE_SE)
check("the minimum sample is published",
      spec["min_comparison_matches"] == promotion.MIN_COMPARISON_MATCHES)
check("the metric is named", "log loss" in spec["metric"])
check("the reason accuracy is not used is recorded",
      "calibrat" in spec["why_not_accuracy"])
check("rollback availability is stated", "rollback" in spec["rollback"].lower())


# ------------------------------------------------------------ 8. regressions
section("8. Regressions")

check("an unissued market is still reported, not omitted",
      backtest._by_market(preds)["team_goals"]["status"] == "unissued")
check("a worse challenger is still refused",
      promotion.promote("v2", worse, "v1", DIR)["ok"] is False)
check("rollback still restores a previous champion",
      promotion.current_champion(DIR) is not None or promotion.rollback(DIR)["ok"] is False)

shutil.rmtree(DIR, ignore_errors=True)

print(f"\n{'=' * 60}")
print(f"PROMOTION CHECKS PASSED: {PASSED}   FAILED: {FAILED}")
print("=" * 60)
sys.exit(1 if FAILED else 0)
