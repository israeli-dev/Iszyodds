"""
markets.py - what each prediction market actually needs, and whether it has it.
===============================================================================

THE PROBLEM THIS SOLVES
-----------------------
The engine had one switch: predict everything, or refuse everything. `predictor.predict()`
demanded both teams' history *and* a league baseline before returning any number at all. So
a match with solid goals data but no corners produced **nothing** - not even a 1X2 line,
which never needed corners in the first place.

That is the difference between "this match has no reliable pick" and "we know the 1X2
probability and cannot say anything about corners". They are different sentences, and the
user deserves the second one.

A market is therefore a small declaration:

    what data does it require?     -> REQUIRED_FEATURES
    what improves it if present?   -> OPTIONAL_FEATURES
    how much history is enough?    -> MIN_MATCHES
    what does its absence mean?    -> inline, in each entry

The readiness check then answers one question per market, independently.

THE FIVE STATES
---------------
READY                 every required input present, sample size adequate
READY_WITH_LIMITATIONS required inputs present, some optional ones missing
PARTIALLY_READY       (match-level only) some markets ready, others not
NOT_READY             required inputs missing, with the reason named
ABSTAIN               inputs present but the model declines (too small a sample, disagreement)

Note what readiness is NOT: it is not confidence in the outcome. A perfectly ready market
can still be a coin flip. Keeping those two ideas apart is the point of Phase 10.
"""

from __future__ import annotations

READY = "READY"
READY_WITH_LIMITATIONS = "READY_WITH_LIMITATIONS"
PARTIALLY_READY = "PARTIALLY_READY"
NOT_READY = "NOT_READY"
ABSTAIN = "ABSTAIN"

# Feature names used by the requirements below. They refer to keys produced by
# features.team_features(), so the registry and the feature layer cannot drift apart
# without a test noticing (see tests/test_markets.py).
GOALS = "goals"                       # goals_for_per_game / goals_against_per_game
SHOTS = "shots"                       # shots_per_game
SHOTS_ON_TARGET = "shots_on_target"   # shots_on_target_per_game
POSSESSION = "possession"
CORNERS = "corners"
BASELINE = "league_baseline"


#: Every market the engine can produce. `derives_from` documents that a market is a sum
#: over the scoreline matrix, which is why several of them share identical requirements -
#: if the matrix exists, all of them do.
MARKETS = {
    "1x2": {
        "label": "Match result (1X2)",
        "required": (GOALS, BASELINE),
        "optional": (SHOTS, SHOTS_ON_TARGET),
        "min_matches": 3,
        "why": "Home/draw/away probabilities from the scoreline matrix.",
    },
    "double_chance": {
        "label": "Double chance",
        "required": (GOALS, BASELINE),
        "optional": (SHOTS,),
        "min_matches": 3,
        "why": "Two of the three 1X2 regions; free once 1X2 is available.",
    },
    "total_goals": {
        "label": "Over/Under goals (1.5, 2.5, 3.5)",
        "required": (GOALS, BASELINE),
        "optional": (SHOTS_ON_TARGET,),
        "min_matches": 3,
        "why": "Sum over the goal-total axis of the same matrix.",
    },
    "btts": {
        "label": "Both teams to score",
        "required": (GOALS, BASELINE),
        "optional": (SHOTS_ON_TARGET,),
        "min_matches": 3,
        "why": "Cells where both sides score; same matrix.",
    },
    "correct_score": {
        "label": "Correct score",
        "required": (GOALS, BASELINE),
        "optional": (),
        "min_matches": 3,
        "why": "The ranked cells. Needs the largest sample to be meaningful, because a "
               "single scoreline is a low-probability event by construction.",
    },
    "team_goals": {
        "label": "Team goals (over 0.5 / 1.5)",
        "required": (GOALS, BASELINE),
        "optional": (SHOTS_ON_TARGET,),
        "min_matches": 3,
        "why": "Marginal of the matrix for one side.",
    },
    "shots": {
        "label": "Total shots",
        "required": (SHOTS,),
        "optional": (BASELINE,),
        "min_matches": 5,
        # Higher threshold than goals on purpose: shot counts are noisier match to match
        # than goals, so they need a larger sample before an average stabilises.
        "why": "Requires published shot counts. Many providers do not supply them for "
               "lower divisions, so this market is expected to be unavailable there.",
    },
    "shots_on_target": {
        "label": "Shots on target",
        "required": (SHOTS_ON_TARGET,),
        "optional": (SHOTS,),
        "min_matches": 5,
        "why": "Requires published on-target counts; noisier still than total shots.",
    },
    "corners": {
        "label": "Corners",
        "required": (CORNERS,),
        "optional": (),
        "min_matches": 5,
        "why": "Requires published corner counts. Deliberately independent of 1X2: a "
               "missing corners dataset must not suppress a supported result prediction.",
    },
}


def market_names():
    return tuple(MARKETS)


def _has(feat_block, feature):
    """Does one team's feature block supply `feature` with a real value?

    `None` means "not available", never zero. A legitimate zero (a team that genuinely took
    no shots) is present as 0 and counts as available - the distinction the whole feature
    layer is built around.
    """
    if not feat_block or not feat_block.get("available"):
        return False
    if feature == GOALS:
        return feat_block.get("goals_for_per_game") is not None
    if feature == SHOTS:
        return feat_block.get("shots_per_game") is not None
    if feature == SHOTS_ON_TARGET:
        return feat_block.get("shots_on_target_per_game") is not None
    if feature == POSSESSION:
        return feat_block.get("possession_avg") is not None
    if feature == CORNERS:
        return feat_block.get("corners_per_game") is not None
    return False


def _baseline_usable(baseline):
    """A baseline is usable only when it carries the numbers the model divides by."""
    return bool(baseline and baseline.get("available")
                and baseline.get("home_goals_avg") is not None
                and baseline.get("away_goals_avg") is not None)


def _sample(feat_block):
    """How many matches back one team's numbers."""
    if not feat_block:
        return 0
    if feat_block.get("n_shots") and feat_block.get("shots_per_game") is not None:
        return max(feat_block.get("n", 0), feat_block.get("n_shots", 0))
    return feat_block.get("n", 0)


def assess_market(name, feature_set):
    """Can this ONE market be produced from the available evidence?

    Returns a dict with a readiness state, a human reason, and the specific missing inputs -
    so the UI can say "corners need published corner counts, which this provider does not
    give for this competition" rather than a bare "unavailable".
    """
    spec = MARKETS.get(name)
    if spec is None:
        return {"market": name, "state": NOT_READY, "reason": "unknown market",
                "missing": [], "label": name}

    home = (feature_set or {}).get("home") or {}
    away = (feature_set or {}).get("away") or {}
    baseline = (feature_set or {}).get("league_baseline") or {}

    missing, optional_missing = [], []

    for feature in spec["required"]:
        if feature == BASELINE:
            # `available` alone is not enough. The Poisson model divides each team's scoring
            # rate by the league's, so a baseline without those averages cannot produce a
            # number - it looks available and is unusable. Readiness has to mean "usable",
            # not "present", or the UI promises a market the engine will then refuse.
            if not _baseline_usable(baseline):
                missing.append("league scoring baseline")
            continue
        # A paired comparative feature must be present for BOTH sides. One side alone is not
        # enough: comparing a measured attack against an unmeasured defence is not a
        # comparison, it is half a calculation. This is the team-fairness rule of Phase 7.
        home_ok, away_ok = _has(home, feature), _has(away, feature)
        if not (home_ok and away_ok):
            if not home_ok and not away_ok:
                missing.append(f"{feature} (neither team)")
            elif not home_ok:
                missing.append(f"{feature} (home only)")
            else:
                missing.append(f"{feature} (away only)")

    for feature in spec["optional"]:
        if feature == BASELINE:
            if not _baseline_usable(baseline):
                optional_missing.append("league scoring baseline")
            continue
        if not (_has(home, feature) and _has(away, feature)):
            optional_missing.append(feature)

    # Sample size: the smaller of the two sides governs, because the weaker side is what the
    # estimate is really limited by.
    n = min(_sample(home), _sample(away))
    if not (home.get("available") and away.get("available")):
        n = 0

    if missing:
        return {"market": name, "label": spec["label"], "state": NOT_READY,
                "reason": "missing required evidence: " + ", ".join(missing),
                "missing": missing, "sample": n}

    if n < spec["min_matches"]:
        return {"market": name, "label": spec["label"], "state": ABSTAIN,
                "reason": f"only {n} qualifying match(es); this market needs "
                          f"{spec['min_matches']}",
                "missing": [], "sample": n}

    if optional_missing:
        return {"market": name, "label": spec["label"], "state": READY_WITH_LIMITATIONS,
                "reason": "available, without: " + ", ".join(optional_missing),
                "missing": [], "optional_missing": optional_missing, "sample": n}

    return {"market": name, "label": spec["label"], "state": READY,
            "reason": spec["why"], "missing": [], "sample": n}


def assess_all(feature_set):
    """Assess every registered market. Returns (by_market, match_state).

    The match state is PARTIALLY_READY when some markets work and others do not - which is
    the normal case, and the one the old design could not express.
    """
    by_market = {name: assess_market(name, feature_set) for name in MARKETS}
    usable = [m for m in by_market.values() if m["state"] in (READY, READY_WITH_LIMITATIONS)]
    if not usable:
        match_state = NOT_READY
    elif len(usable) == len(by_market):
        match_state = READY
    else:
        match_state = PARTIALLY_READY
    return by_market, match_state


def ready_markets(feature_set):
    """Just the names of the markets that can currently be produced."""
    by_market, _ = assess_all(feature_set)
    return [name for name, m in by_market.items()
            if m["state"] in (READY, READY_WITH_LIMITATIONS)]
