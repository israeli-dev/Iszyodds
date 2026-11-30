"""
eligibility.py - which evidence may be used, on whose behalf, and on what grounds.
===============================================================================

WHY THIS IS A SEPARATE MODULE
-----------------------------
The fairness rules were correct but they lived inside `markets.py`, mixed into the market
definitions. That had two costs:

* the rules could only be read by reading market readiness code, so the same decision
  (may this paired feature be used?) was re-derived wherever someone needed it
* a second caller wanting the same answer - a features layer, an evidence panel, a future
  calibration stage - would have had to copy the logic, and two copies of a fairness rule
  drift. A drifted fairness rule is worse than a missing one, because it still looks fair.

So the rules live here once, and `markets.py` asks this module rather than deciding itself.

THE THREE RULES, AND WHAT EACH ONE PREVENTS
-------------------------------------------
1. **Paired features are both-or-neither.** A comparative feature is usable only when BOTH
   teams have it. Comparing a measured attack against an unmeasured defence is not a
   comparison; it is half a calculation wearing a comparison's clothes.

2. **Missing is not zero.** A field with no value is unavailable, not 0. This matters
   concretely: "0 corners" and "no corners data" are the same number to careless code, and
   one of them is a claim about a football match.

3. **Small samples are not large ones.** Three matches are not fifteen. A sample count
   travels with every feature, and the smaller side governs, because the weaker side is
   what the estimate is really limited by.

The asymmetry rule deserves its own note. If the home team has shots data and the away team
does not, the feature is refused for BOTH. It is not quietly used for the home side alone,
which would let the better-documented team gain an advantage purely by being better
documented. `tests/test_eligibility.py` asserts this symmetrically, because the mirrored
case is the one that gets forgotten.
"""

from __future__ import annotations

# ---------------------------------------------------------------- feature vocabulary
#
# The names the registry uses, mapped to the actual field they read. Keeping the mapping in
# one place means a field rename breaks in exactly one module.

GOALS = "goals"
SHOTS = "shots"
SHOTS_ON_TARGET = "shots_on_target"
POSSESSION = "possession"
CORNERS = "corners"
BASELINE = "league_baseline"

#: Paired features: comparatives that are meaningless with only one side measured.
PAIRED_FEATURES = (GOALS, SHOTS, SHOTS_ON_TARGET, POSSESSION, CORNERS)

FIELD_FOR = {
    GOALS: "goals_for_per_game",
    SHOTS: "shots_per_game",
    SHOTS_ON_TARGET: "shots_on_target_per_game",
    POSSESSION: "possession_avg",
    CORNERS: "corners_per_game",
}

#: The sample-size column that governs each feature. Shot-based features are only as good as
#: the number of matches that actually published shots, which is often fewer than the number
#: of matches played.
SAMPLE_FIELD_FOR = {
    GOALS: "n",
    SHOTS: "n_shots",
    SHOTS_ON_TARGET: "n_sot",
    POSSESSION: "n_possession",
    CORNERS: "n_corners",
}

#: Minimum sample before a feature is allowed to influence a prediction. Below this a rate is
#: noise, and the shrinkage in predictor.py cannot rescue a handful of matches.
MIN_SAMPLE_FOR = {
    GOALS: 1,          # a scoreline always counts; shrinkage handles the thin sample
    SHOTS: 1,
    SHOTS_ON_TARGET: 1,
    POSSESSION: 1,
    CORNERS: 1,
}


# ---------------------------------------------------------------- rule 2: presence

def has_feature(block, feature):
    """Does this team's feature block supply `feature` with a real value?

    A legitimate zero counts as present. `None` does not, and neither does a block that was
    never populated. The distinction is the whole reason this is a function rather than a
    truthiness test.
    """
    if not block or not block.get("available"):
        return False
    field_name = FIELD_FOR.get(feature)
    if field_name is None:
        return False
    return block.get(field_name) is not None


def is_zero(block, feature):
    """Is this a measured zero rather than a missing value?

    Exists so the difference is nameable at call sites. "0 shots" and "no shot data" must not
    be able to look the same in a log line, a test failure or a review.
    """
    if not has_feature(block, feature):
        return False
    return block.get(FIELD_FOR[feature]) == 0


# ---------------------------------------------------------------- rule 1: pairing

def pair_status(home_block, away_block, feature):
    """Can `feature` be used for BOTH sides?

    Returns a dict rather than a bare bool because the caller almost always needs to say why
    it declined, and reconstructing the reason at the call site is how the messages drift.
    """
    if feature == BASELINE:
        return {"feature": feature, "usable": False, "paired": False,
                "reason": "the league baseline is not a paired team feature"}
    if feature not in PAIRED_FEATURES:
        return {"feature": feature, "usable": False, "paired": False,
                "reason": f"unknown feature {feature!r}"}

    home_ok = has_feature(home_block, feature)
    away_ok = has_feature(away_block, feature)
    usable = home_ok and away_ok

    # The wording names the side that is LACKING, explicitly. An earlier version said
    # "(away only)", which is genuinely ambiguous - it reads equally as "only the away side
    # has it" and "only the away side is missing it", and those mean opposite things. A
    # fairness message that can be read backwards is not a fairness message.
    if usable:
        reason = ""
    elif not home_ok and not away_ok:
        reason = f"{feature} (not published for either team)"
    elif not home_ok:
        reason = f"{feature} (not published for the home team)"
    else:
        reason = f"{feature} (not published for the away team)"

    return {"feature": feature, "usable": usable, "paired": True,
            "home_has": home_ok, "away_has": away_ok, "reason": reason}


def paired_usable(home_block, away_block, feature):
    """Shorthand for the yes/no form of pair_status()."""
    return pair_status(home_block, away_block, feature)["usable"]


def unavailable_pairs(home_block, away_block, features):
    """The reasons every paired feature in `features` cannot be used, in registry order.

    The wording of each reason is produced by pair_status(), so the market layer, the UI and
    the tests cannot disagree about why a market was withheld.
    """
    out = []
    for feature in features:
        status = pair_status(home_block, away_block, feature)
        if not status["usable"]:
            out.append(status["reason"])
    return out


# ---------------------------------------------------------------- rule 3: sample size

def sample_size(block, feature=GOALS):
    """How many matches actually back this feature for this team.

    Uses the feature's own count, not the window length. A team with 5 matches in the window
    and shot data for 2 of them has a shots sample of 2, and describing that as a
    five-match sample is the overstatement the directive calls out.
    """
    if not block or not block.get("available"):
        # An unavailable block has no sample at all. Without this check a block that was
        # marked unavailable but retained its old counts would report a sample it does not
        # have - the presence-vs-usability mistake again, one layer down.
        return 0
    field_name = SAMPLE_FIELD_FOR.get(feature, "n")
    count = block.get(field_name)
    if count is None:
        count = block.get("n", 0)
    return int(count or 0)


def governing_sample(home_block, away_block, feature=GOALS):
    """The smaller of the two sides' samples - the number that actually limits the estimate."""
    return min(sample_size(home_block, feature), sample_size(away_block, feature))


def sample_verdict(home_block, away_block, feature, required):
    """Is the sample big enough for a market that requires `required` matches?

    Returns the governing count and whether it clears the bar, so a caller cannot report
    "enough data" while quoting a different number from the one it tested.
    """
    n = governing_sample(home_block, away_block, feature)
    return {"sample": n, "required": int(required), "sufficient": n >= int(required),
            "shortfall": max(0, int(required) - n)}


def describe_sample(n):
    """A sample count as a sentence a person can read, without overstating it."""
    if n <= 0:
        return "no matches"
    if n == 1:
        return "1 match"
    if n < 4:
        # Three matches is information but not evidence to be confident about; the wording
        # should not let it sound equivalent to fifteen.
        return f"{n} matches (a small sample)"
    return f"{n} matches"


# ---------------------------------------------------------------- the whole check

def assess_feature_set(feature_set):
    """Every paired feature's verdict for one fixture, in one pass.

    This is what the market layer consumes, so the fairness decision is made once per
    fixture rather than re-derived per market. Re-deriving it per market is how two markets
    end up disagreeing about whether the same feature was available.
    """
    fixture = feature_set or {}
    home = fixture.get("home") or {}
    away = fixture.get("away") or {}
    baseline = fixture.get("league_baseline") or {}

    features = {name: pair_status(home, away, name) for name in PAIRED_FEATURES}
    baseline_usable = baseline_is_usable(baseline)

    return {
        "home_available": bool(home.get("available")),
        "away_available": bool(away.get("available")),
        "features": features,
        "usable_features": sorted(n for n, s in features.items() if s["usable"]),
        "unusable_features": {n: s["reason"] for n, s in features.items()
                              if not s["usable"]},
        "sample": governing_sample(home, away),
        "baseline_usable": baseline_usable,
        "baseline_matches": baseline.get("matches", 0) if baseline_usable else 0,
        # The headline the UI and the readiness gate both read. A fixture with one side
        # missing is not "mostly fine"; it cannot support anything comparative.
        "paired_ready": bool(home.get("available") and away.get("available")
                             and features[GOALS]["usable"]),
    }


def baseline_is_usable(baseline):
    """A baseline is usable only when it carries the numbers the model actually divides by.

    A baseline with `available: True` and no goal averages looks present and is unusable.
    Readiness must mean usable, not present, or the UI promises a market the engine refuses.
    """
    return bool(baseline and baseline.get("available")
                and baseline.get("home_goals_avg") is not None
                and baseline.get("away_goals_avg") is not None)
