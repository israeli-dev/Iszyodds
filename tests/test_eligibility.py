"""Tests for the fairness rules: pairing, missing-vs-zero, and sample size.

The directive's Phase 7 is mandatory, and the three rules are the kind that pass review by
looking reasonable while being wrong in the mirrored case. So the assertions here are
deliberately symmetric: whatever happens when the HOME team lacks a feature must also happen
when the AWAY team lacks it, and neither team may gain an advantage from being better
documented.

Run: python tests/test_eligibility.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import eligibility as el
import markets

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


def _kwarg(feature):
    """Which keyword of block() carries this feature, so a test can remove exactly one."""
    return {el.SHOTS: "shots", el.SHOTS_ON_TARGET: "sot", el.POSSESSION: "possession",
            el.CORNERS: "corners", el.GOALS: "goals"}.get(feature, "shots")


def block(n=6, goals=1.5, against=1.1, shots=12.0, sot=4.0, possession=52.0,
          corners=5.0, available=True):
    """A team block with every feature present unless a caller removes one."""
    b = {"available": available, "n": n}
    if goals is not None:
        b["goals_for_per_game"] = goals
        b["goals_against_per_game"] = against
    if shots is not None:
        b["shots_per_game"] = shots
        b["n_shots"] = n
    if sot is not None:
        b["shots_on_target_per_game"] = sot
        b["n_sot"] = n
    if possession is not None:
        b["possession_avg"] = possession
        b["n_possession"] = n
    if corners is not None:
        b["corners_per_game"] = corners
        b["n_corners"] = n
    return b


BASELINE = {"available": True, "matches": 60, "home_goals_avg": 1.52, "away_goals_avg": 1.18}


# ------------------------------------------------------- 1. missing is not zero
section("1. Missing is not zero, and the difference is nameable")

missing = block(corners=None)
zero = block(corners=0.0)

check("an absent value is not present", el.has_feature(missing, el.CORNERS) is False)
check("a measured zero IS present", el.has_feature(zero, el.CORNERS) is True)
check("a missing value is not a zero", el.is_zero(missing, el.CORNERS) is False)
check("a measured zero is a zero", el.is_zero(zero, el.CORNERS) is True)
check("missing and zero are distinguishable",
      el.has_feature(missing, el.CORNERS) != el.has_feature(zero, el.CORNERS))

unavailable_block = block()
unavailable_block["available"] = False
check("a team with no history has no features",
      el.has_feature(unavailable_block, el.GOALS) is False)
check("a team with no history is not a team with zero goals",
      el.is_zero(unavailable_block, el.GOALS) is False)

# ------------------------------------------------------ 2. pairing, symmetrically
section("2. A paired feature is both-or-neither, in both directions")

both = el.pair_status(block(), block(), el.SHOTS)
check("both sides present -> usable", both["usable"] is True)
check("both sides present -> no reason given", both["reason"] == "")

# Named for the side that LACKS the data - the same convention the message uses.
home_only = el.pair_status(block(shots=None), block(), el.SHOTS)   # home lacks shots
away_only = el.pair_status(block(), block(shots=None), el.SHOTS)   # away lacks shots
neither = el.pair_status(block(shots=None), block(shots=None), el.SHOTS)

check("home has it, away does not -> NOT usable", home_only["usable"] is False)
check("away has it, home does not -> NOT usable", away_only["usable"] is False)
check("neither has it -> NOT usable", neither["usable"] is False)

# The mirrored case must refuse identically. Only the label may differ.
check("SYMMETRY: the decision is identical whichever side is missing",
      home_only["usable"] == away_only["usable"])
# The wording must say which side LACKS the data. "(away only)" read equally as "only the
# away side has it", which is the opposite meaning, so the message is asserted precisely.
check("the reason says the home side lacks it",
      "home team" in home_only["reason"] and "not published" in home_only["reason"],
      home_only["reason"])
check("the reason says the away side lacks it",
      "away team" in away_only["reason"] and "not published" in away_only["reason"],
      away_only["reason"])
check("the two mirrored refusals differ only in which side is named",
      home_only["reason"].replace("home", "SIDE") == away_only["reason"].replace("away", "SIDE"),
      f"{home_only['reason']} vs {away_only['reason']}")
check("the reason says so when neither side has it",
      "either team" in neither["reason"], neither["reason"])

# The fairness failure mode: a better-documented team must not gain an advantage.
section("2b. The better-documented team gains no advantage")

rich = block(shots=18.0, sot=8.0, n=15)
poor = block(shots=None, sot=None, n=3)
status = el.pair_status(rich, poor, el.SHOTS)
check("a rich home side against a poor away side cannot use the feature",
      status["usable"] is False)
check("the refusal is not softened because one side has plenty of data",
      "away team" in status["reason"], status["reason"])

mirrored = el.pair_status(poor, rich, el.SHOTS)
check("mirroring the fixture does not change the verdict",
      mirrored["usable"] == status["usable"])

# Every paired feature obeys the rule, not just shots.
for feature in el.PAIRED_FEATURES:
    only_home = el.pair_status(block(), block(**{_kwarg(feature): None}), feature)
    check(f"'{feature}' is refused when only the home side has it",
          only_home["usable"] is False, str(only_home))

check("the baseline is not treated as a paired feature",
      el.pair_status(block(), block(), el.BASELINE)["usable"] is False)
check("an unknown feature is refused rather than assumed usable",
      el.pair_status(block(), block(), "expected_threat")["usable"] is False)


# ------------------------------------------------------------- 3. sample size
section("3. Three matches are not fifteen")

check("sample_size reads the team's own count", el.sample_size(block(n=7)) == 7)
check("a missing block has a sample of zero", el.sample_size(None) == 0)
check("an unavailable block has a sample of zero",
      el.sample_size(block(available=False)) == 0)

# A feature's own count can be smaller than the window - that is the point.
partial = {"available": True, "n": 10, "shots_per_game": 11.0, "n_shots": 3}
check("a feature's sample uses its own count, not the window",
      el.sample_size(partial, el.SHOTS) == 3, str(el.sample_size(partial, el.SHOTS)))
check("the governing sample uses the feature's count too",
      el.governing_sample(partial, partial, el.SHOTS) == 3)

check("the smaller side governs",
      el.governing_sample(block(n=15), block(n=3)) == 3)
check("the smaller side governs, mirrored",
      el.governing_sample(block(n=3), block(n=15)) == 3)

verdict = el.sample_verdict(block(n=15), block(n=3), el.GOALS, 5)
check("a small sample fails a requirement of 5", verdict["sufficient"] is False)
check("the shortfall is stated", verdict["shortfall"] == 2, str(verdict["shortfall"]))
check("the sample quoted is the one that was tested", verdict["sample"] == 3)

ok = el.sample_verdict(block(n=15), block(n=6), el.GOALS, 5)
check("an adequate sample passes", ok["sufficient"] is True)
check("an adequate sample has no shortfall", ok["shortfall"] == 0)

check("the wording does not make a small sample sound substantial",
      "small sample" in el.describe_sample(3), el.describe_sample(3))
check("the wording for 15 makes no such caveat",
      "small sample" not in el.describe_sample(15), el.describe_sample(15))
check("no matches is described as such", el.describe_sample(0) == "no matches")

# ------------------------------------------------------- 4. the whole feature set
section("4. One pass assesses the fixture, not one pass per market")

full = {"home": block(), "away": block(), "league_baseline": BASELINE}
assessed = el.assess_feature_set(full)
check("a complete fixture is paired-ready", assessed["paired_ready"] is True)
check("all paired features are usable", len(assessed["usable_features"]) ==
      len(el.PAIRED_FEATURES), str(assessed["usable_features"]))
check("no unusable features are reported", assessed["unusable_features"] == {})
check("the baseline is reported usable", assessed["baseline_usable"] is True)

no_corners = {"home": block(corners=None), "away": block(corners=None),
              "league_baseline": BASELINE}
ac = el.assess_feature_set(no_corners)
check("a missing corners dataset removes only corners",
      set(ac["unusable_features"]) == {el.CORNERS}, str(ac["unusable_features"]))
check("paired readiness survives a missing non-core feature",
      ac["paired_ready"] is True)
check("a missing corners dataset does not disturb the baseline",
      ac["baseline_usable"] is True)

# A baseline that claims availability without the numbers must not be called usable.
hollow = {"home": block(), "away": block(),
          "league_baseline": {"available": True, "matches": 60}}
check("a baseline with no goal averages is NOT usable",
      el.baseline_is_usable(hollow["league_baseline"]) is False)
check("and the assessment says so", el.assess_feature_set(hollow)["baseline_usable"] is False)

check("an empty feature set is not paired-ready",
      el.assess_feature_set({})["paired_ready"] is False)
check("an empty feature set does not raise", el.assess_feature_set({}) is not None)
check("a None feature set does not raise", el.assess_feature_set(None) is not None)

one_side = {"home": block(), "away": block(available=False), "league_baseline": BASELINE}
os_ = el.assess_feature_set(one_side)
check("a fixture with one side missing is not paired-ready",
      os_["paired_ready"] is False)
check("the missing side makes every paired feature unusable",
      len(os_["unusable_features"]) == len(el.PAIRED_FEATURES),
      str(os_["unusable_features"]))

# ------------------------------------- 5. one implementation, not two copies
section("5. The rules exist once, and the market layer uses them")

check("markets re-exports the same feature names",
      (markets.GOALS, markets.SHOTS, markets.CORNERS, markets.BASELINE)
      == (el.GOALS, el.SHOTS, el.CORNERS, el.BASELINE))
check("markets' presence check IS eligibility's",
      markets._has(block(), el.SHOTS) == el.has_feature(block(), el.SHOTS))
check("markets' baseline check IS eligibility's",
      markets._baseline_usable(BASELINE) == el.baseline_is_usable(BASELINE))

# The decisive check: the market layer must agree with the eligibility layer on every
# feature, for a range of fixtures. If either grew its own copy, these diverge.
for label, fs in (
    ("full", {"home": block(), "away": block(), "league_baseline": BASELINE}),
    ("no shots", {"home": block(shots=None), "away": block(shots=None),
                  "league_baseline": BASELINE}),
    ("home only shots", {"home": block(), "away": block(shots=None),
                         "league_baseline": BASELINE}),
):
    agree = True
    for feature in el.PAIRED_FEATURES:
        expected = el.pair_status(fs["home"], fs["away"], feature)["usable"]
        actual = markets._has(fs["home"], feature) and markets._has(fs["away"], feature)
        if expected != actual:
            agree = False
    check(f"market layer agrees with eligibility layer: {label}", agree)

# End to end: the fairness rule must reach the actual market verdict.
no_shots = {"home": block(shots=None), "away": block(shots=None),
            "league_baseline": BASELINE}
shots_verdict = markets.assess_market("shots", no_shots)
check("the shots market is withheld when shots are missing",
      shots_verdict["state"] in (markets.NOT_READY, markets.ABSTAIN),
      shots_verdict["state"])
check("the 1X2 market still proceeds without shots",
      markets.assess_market("1x2", no_shots)["state"]
      in (markets.READY, markets.READY_WITH_LIMITATIONS))

refused = markets.assess_market("shots", {"home": block(), "away": block(shots=None),
                                          "league_baseline": BASELINE})
check("one side missing shots withholds the shots market",
      refused["state"] in (markets.NOT_READY, markets.ABSTAIN), refused["state"])
check("the refusal explains which side is missing",
      "away team" in str(refused), refused["reason"])

# ------------------------------------------------------------- 6. regressions
section("6. Regressions")

check("an absent feature is never reported as a measured zero",
      el.is_zero(block(corners=None), el.CORNERS) is False)
check("the mirrored pairing case is still refused",
      el.pair_status(block(shots=None), block(), el.SHOTS)["usable"] is False)
check("a small sample never satisfies a larger requirement",
      el.sample_verdict(block(n=2), block(n=2), el.GOALS, 5)["sufficient"] is False)
check("a hollow baseline is never usable",
      el.baseline_is_usable({"available": True}) is False)

print(f"\n{'=' * 60}")
print(f"ELIGIBILITY CHECKS PASSED: {PASSED}   FAILED: {FAILED}")
print("=" * 60)
sys.exit(1 if FAILED else 0)
