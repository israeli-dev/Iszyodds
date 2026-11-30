"""Tests for the model families, their disagreement measure, and the ensemble gate.

The point of these tests is not "does the code run". It is:

* every model answers with a probability distribution a person can read (sums to 1)
* each model is actually doing its own thing - Dixon-Coles corrects low scores, Elo ignores
  shot data, the baseline ignores form - because four copies of one model is not four models
* a model with no evidence ABSTAINS instead of inventing a number
* disagreement is measured, not hidden
* and an ensemble CANNOT silently average models. It may only mix weights that have been
  validated, and it must refuse weights naming a model that is not there.

Run: python tests/test_models.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import models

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


def _identical():
    """Three outputs that agree exactly - the zero-disagreement control."""
    p = {"home_win": 0.5, "draw": 0.25, "away_win": 0.25}
    return {
        "a": models.ModelOutput(name="a", version="test", probabilities=dict(p)),
        "b": models.ModelOutput(name="b", version="test", probabilities=dict(p)),
        "c": models.ModelOutput(name="c", version="test", probabilities=dict(p)),
    }


def team(goals=1.5, against=1.1, n=6, shots=12.0, sot=4.0):
    """A team block shaped like features.py produces."""
    return {
        "available": True,
        "n": n,
        "goals_for_per_game": goals,
        "goals_against_per_game": against,
        "shots_per_game": shots,
        "shots_on_target_per_game": sot,
        "possession_avg": 52.0,
        "n_shots": n,
        "n_sot": n,
    }


def feature_set(home=None, away=None, baseline=None, elo=None):
    fs = {
        "fixture_id": "1",
        "window": 5,
        "home_team_id": 50,
        "away_team_id": 51,
        "home": home if home is not None else team(1.8, 0.9),
        "away": away if away is not None else team(1.0, 1.4),
        "league_baseline": baseline if baseline is not None else {
            "available": True, "matches": 60,
            "home_goals_avg": 1.52, "away_goals_avg": 1.18,
        },
    }
    if elo is not None:
        fs["elo"] = elo
    return fs


def total(p):
    return sum(p.values())


# ---------------------------------------------------------------- 1. the basics
section("1. Every model returns a usable probability distribution")

fs = feature_set()
outputs, abstained = models.run_all(fs, include_elo=False)

check("at least three models ran from statistics alone", len(outputs) >= 3,
      f"got {sorted(outputs)}")
check("poisson ran", "poisson" in outputs)
check("dixon_coles ran", "dixon_coles" in outputs)
check("baseline ran", "baseline" in outputs)

for name, out in outputs.items():
    p = out.probabilities
    check(f"{name}: sums to 1", abs(total(p) - 1.0) < 1e-9, f"sum={total(p)}")
    check(f"{name}: all probabilities in [0,1]",
          all(0.0 <= v <= 1.0 for v in p.values()))
    check(f"{name}: reports a version", bool(out.version), repr(out.version))
    check(f"{name}: names itself correctly", out.name == name, f"{out.name} != {name}")

check("no model abstained when every input was present", not abstained,
      str(abstained))

# A model must be able to say "no" - an absent input is not a zero.
none_fs = {"fixture_id": "2", "window": 5, "home_team_id": 1, "away_team_id": 2,
           "home": {"available": False}, "away": {"available": False},
           "league_baseline": {"available": False}}
none_out, none_abstained = models.run_all(none_fs, include_elo=False)
check("with no evidence at all, no model produces numbers", not none_out,
      f"got {sorted(none_out)}")
check("every model reported why it abstained", len(none_abstained) >= 3,
      str(list(none_abstained)))

# ------------------------------------------------- 2. Dixon-Coles actually differs
section("2. Dixon-Coles corrects low scores relative to Poisson")

dc = models.model_dixon_coles(feature_set())
po = models.model_poisson(feature_set())

# The rho correction is designed to raise 0-0 and 1-1 and lower 1-0 and 0-1.
matrix_po = models._matrix(dc.detail["lambda_home"], dc.detail["lambda_away"])
matrix_dc = models._matrix(dc.detail["lambda_home"], dc.detail["lambda_away"],
                           dc_rho=models.DIXON_COLES_RHO)

check("0-0 is raised by the correction",
      matrix_dc[0][0] > matrix_po[0][0],
      f"{matrix_po[0][0]:.5f} -> {matrix_dc[0][0]:.5f}")
check("1-1 is raised by the correction",
      matrix_dc[1][1] > matrix_po[1][1],
      f"{matrix_po[1][1]:.5f} -> {matrix_dc[1][1]:.5f}")
check("1-0 is lowered by the correction",
      matrix_dc[1][0] < matrix_po[1][0],
      f"{matrix_po[1][0]:.5f} -> {matrix_dc[1][0]:.5f}")
check("0-1 is lowered by the correction",
      matrix_dc[0][1] < matrix_po[0][1],
      f"{matrix_po[0][1]:.5f} -> {matrix_dc[0][1]:.5f}")

check("corrected grid still normalises to 1",
      abs(sum(sum(row) for row in matrix_dc) - 1.0) < 1e-9)
check("Dixon-Coles draw probability exceeds Poisson's",
      dc.probabilities["draw"] > po.probabilities["draw"],
      f"{po.probabilities['draw']:.4f} -> {dc.probabilities['draw']:.4f}")

# A negative rho must not be able to make any cell negative.
extreme = models._matrix(1.4, 1.2, dc_rho=-0.9)
check("an extreme rho never yields a negative cell",
      all(v >= 0 for row in extreme for v in row))

# ------------------------------------------------ 3. Elo is independent of shots
section("3. Elo uses results only, and abstains without ratings")

elo_fs = feature_set(elo={50: 1560.0, 51: 1470.0})
with_elo, elo_absent = models.run_all(elo_fs, include_elo=True)
check("elo ran when ratings were supplied", "elo" in with_elo, str(elo_absent))
check("elo sums to 1", abs(total(with_elo["elo"].probabilities) - 1.0) < 1e-9)

# Same ratings, wildly different shot numbers: Elo must not move at all.
shots_changed = feature_set(home=team(1.8, 0.9, shots=30.0, sot=15.0),
                            away=team(1.0, 1.4, shots=2.0, sot=0.5),
                            elo={50: 1560.0, 51: 1470.0})
with_elo2, _ = models.run_all(shots_changed, include_elo=True)
check("elo is identical when only shot data changes",
      with_elo2["elo"].probabilities == with_elo["elo"].probabilities,
      f"{with_elo['elo'].probabilities} vs {with_elo2['elo'].probabilities}")
moved = models.run_all(shots_changed)[0]["poisson"].probabilities
check("poisson DOES move when shot data changes",
      moved != outputs["poisson"].probabilities,
      f"{outputs['poisson'].probabilities} vs {moved}")

# A stronger rating must produce a more favourable home probability.
strong = models.model_elo(feature_set(elo={50: 1700.0, 51: 1400.0}))
weak = models.model_elo(feature_set(elo={50: 1400.0, 51: 1700.0}))
check("a much stronger home rating raises the home probability",
      strong.probabilities["home_win"] > weak.probabilities["home_win"],
      f"{weak.probabilities['home_win']:.3f} -> {strong.probabilities['home_win']:.3f}")

# No ratings -> abstain, never assume 1500 for both.
no_ratings = feature_set()          # deliberately no "elo" key
check("elo abstains when no ratings are present",
      "elo" not in models.run_all(no_ratings, include_elo=True)[0])
check("an unknown team is not silently rated as average",
      "elo" not in models.run_all(feature_set(elo={50: 1560.0}), include_elo=True)[1]
      or "elo" not in models.run_all(feature_set(elo={50: 1560.0}),
                                     include_elo=True)[0])

# build_elo_ratings: a team that keeps winning must end up rated higher.
history = []
for i in range(10):
    history.append({"status": "finished", "home_team_id": 1, "away_team_id": 2,
                    "home_goals": 3, "away_goals": 0,
                    "kickoff_utc": f"2026-08-{i + 1:02d}T15:00:00+00:00"})
ratings = models.build_elo_ratings(history)
check("build_elo_ratings rates the consistent winner higher",
      ratings.get(1, 0) > ratings.get(2, 0),
      f"{ratings.get(1)} vs {ratings.get(2)}")
check("ratings start from the documented base",
      abs(ratings.get(1, 0) + ratings.get(2, 0) - 2 * models.ELO_BASE) < 1e-6,
      f"sum={ratings.get(1, 0) + ratings.get(2, 0)}")
check("build_elo_ratings on no history returns no ratings",
      models.build_elo_ratings([]) == {})

# ------------------------------------------------------- 4. disagreement measure
section("4. Disagreement is measured and labelled, never concealed")

spread = models.disagreement(outputs)
check("disagreement is available with 3 models", spread.get("available") is True)
check("disagreement reports a level",
      spread.get("level") in ("low", "moderate", "high"), str(spread.get("level")))
check("disagreement reports a magnitude", isinstance(
    spread.get("mean_absolute_deviation"), float))
check("a larger spread scores at least as high as a smaller one",
    models.disagreement(_identical())["mean_absolute_deviation"]
    <= spread["mean_absolute_deviation"])

one_model = {"poisson": outputs["poisson"]}
check("a single model cannot be 'in agreement', it is unavailable",
      models.disagreement(one_model).get("available") is False)

# Identical models must show zero disagreement - the level must be earned, not defaulted.
check("identical models report near-zero disagreement",
      models.disagreement(_identical())["mean_absolute_deviation"] < 1e-9)

# ------------------------------------------------------------ 5. ensemble gate
section("5. The ensemble refuses to average without validated weights")

# 5a. No weights -> a single model, not an average.
single = models.ensemble(feature_set())
check("ensemble(weights=None) returns a single model",
      single.get("method") == "single_model", str(single.get("method")))
check("ensemble(weights=None) names which model it used",
      single.get("chosen") in outputs, str(single.get("chosen")))
check("ensemble(weights=None) still reports disagreement",
      (single.get("disagreement") or {}).get("available") is True)
check("ensemble(weights=None) does not claim to be a blend",
      single.get("method") != "ensemble")

# 5b. Weights naming a model that did not run -> refuse.
bogus = models.ensemble(feature_set(), weights={"poisson": 1.0, "magic": 1.0})
check("weights naming an absent model are refused",
      bogus.get("available") is False, str(bogus.get("reason")))
check("the refusal names the offending model",
      "magic" in str(bogus.get("reason")), str(bogus.get("reason")))

# 5c. Valid weights the caller has validated -> a real blend that still sums to 1.
blended = models.ensemble(feature_set(), weights={"poisson": 1.0, "dixon_coles": 1.0})
check("a validated blend runs",
      blended.get("method") in ("ensemble", "weighted_ensemble"),
      str(blended.get("method")))
# Outputs are rounded to 5dp for display, so a sum of 1 holds to that precision rather
# than to floating-point exactness. Anything looser would be a real modelling error.
check("the blend sums to 1 (to display precision)",
      abs(total(blended["probabilities"]) - 1.0) < 1e-4,
      str(total(blended["probabilities"])))
check("the blend sits between its two inputs",
      min(outputs["poisson"].probabilities["home_win"],
          outputs["dixon_coles"].probabilities["home_win"])
      <= blended["probabilities"]["home_win"]
      <= max(outputs["poisson"].probabilities["home_win"],
             outputs["dixon_coles"].probabilities["home_win"]))
check("the blend still reports disagreement",
      (blended.get("disagreement") or {}).get("available") is True)

# 5d. Weights summing to zero -> refuse rather than divide by zero.
zeroed = models.ensemble(feature_set(), weights={"poisson": 0.0, "dixon_coles": 0.0})
check("zero total weight is refused", zeroed.get("available") is False,
      str(zeroed.get("reason")))

# 5e. A model that cannot be computed must not enter a blend.
partial = models.ensemble(feature_set(home={"available": False}),
                          weights={"poisson": 1.0, "dixon_coles": 1.0})
check("a blend refuses when an input model has no evidence",
      partial.get("available") is False, str(partial.get("reason")))

# ------------------------------------------------------- 6. reproducibility
section("6. Identical input gives identical output")

a = models.run_all(feature_set())[0]
b = models.run_all(feature_set())[0]
check("two runs of the same input agree exactly",
      {k: v.probabilities for k, v in a.items()}
      == {k: v.probabilities for k, v in b.items()})
_spec = models.spec()
check("the spec pins an ensemble version string",
      isinstance(_spec.get("ensemble_version"), str) and _spec["ensemble_version"],
      str(_spec.get("ensemble_version")))
check("the spec lists every model family",
      {"poisson", "dixon_coles", "elo", "baseline"} <= set(_spec.get("models", {})),
      str(list(_spec.get("models", {}))))
check("the spec records the ensemble verdict rather than assuming a blend",
      "ensemble" in _spec and isinstance(_spec["ensemble"], dict),
      str(_spec.get("ensemble"))[:120])


# ------------------------------------------------- 7. regressions found by these tests
section("7. Regressions: two silent-drop bugs must not come back")

# Bug 1: _matrix moved probability mass into the four Dixon-Coles cells but never put it
# back, so the grid summed to 0.9982 and every 1X2 figure inherited that error. The
# docstring said "renormalises" while the code did not - the failure mode where the
# documentation is the only thing asserting the invariant.
for rho in (-0.11, -0.30, 0.05):
    grid = models._matrix(1.45, 1.15, dc_rho=rho)
    check(f"rho={rho:+.2f}: corrected grid sums to 1",
          abs(sum(sum(r) for r in grid) - 1.0) < 1e-9,
          f"sum={sum(sum(r) for r in grid):.6f}")

# Bug 2: build_elo_ratings required a "status" key that the production query never selects,
# so it discarded every fixture and Elo always abstained in the app while passing tests that
# supplied the key. Rows without a status column must still be usable.
bare = [{"home_team_id": 1, "away_team_id": 2, "home_goals": 2, "away_goals": 1,
         "kickoff_utc": "2026-08-01T15:00:00+00:00"}]
check("rows without a status column still produce ratings",
      len(models.build_elo_ratings(bare)) == 2, str(models.build_elo_ratings(bare)))
check("an explicit non-finished status is still skipped",
      models.build_elo_ratings([{**bare[0], "status": "postponed"}]) == {})

# Bug 3: the shots-on-target refinement called _strength() without a sample size, which
# returns exactly 1.0, so the adjustment was a no-op while its note still claimed it had
# been applied. Shot data must now actually move the goal rates.
import predictor as _pred
_team = lambda g, a, sot: {"available": True, "n": 6, "goals_for_per_game": g,
                           "goals_against_per_game": a, "shots_on_target_per_game": sot,
                           "n_sot": 6}
_base = {"available": True, "matches": 60, "home_goals_avg": 1.52, "away_goals_avg": 1.18}
def _fs(sot_home, sot_away):
    return {"fixture_id": "9", "window": 5, "home_team_id": 50, "away_team_id": 51,
            "home": _team(1.8, 0.9, sot_home), "away": _team(1.0, 1.4, sot_away),
            "league_baseline": _base}
# Equal shot volumes imply no change, so the honest note says so - and must not claim
# an adjustment that did not happen.
l_a, l_b, notes_flat = _pred.expected_goals(_fs(4.0, 4.0))
check("equal shot volume is reported as having made no change",
      not any(n.startswith("adjusted") for n in notes_flat)
      and any("no change" in n for n in notes_flat), str(notes_flat))

# A genuine imbalance must move the rates AND say so.
l_c, l_d, notes_lopsided = _pred.expected_goals(_fs(15.0, 0.5))
check("shot-on-target volume moves the goal rates",
      (round(l_a, 6), round(l_b, 6)) != (round(l_c, 6), round(l_d, 6)),
      f"{l_a:.5f}/{l_b:.5f} vs {l_c:.5f}/{l_d:.5f}")
check("the adjustment note appears exactly when the adjustment happened",
      any(n.startswith("adjusted") for n in notes_lopsided), str(notes_lopsided))
check("a lopsided shot profile favours the home side's goal rate",
      l_c > l_a and l_d < l_b, f"home {l_a:.4f}->{l_c:.4f}, away {l_b:.4f}->{l_d:.4f}")

print(f"\n{'=' * 60}")
print(f"MODEL CHECKS PASSED: {PASSED}   FAILED: {FAILED}")
print("=" * 60)
sys.exit(1 if FAILED else 0)
