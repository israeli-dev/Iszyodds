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

THE FOUR STATES
--------------
The assignment names four, and this module now speaks exactly those:

    READY              every required input present and adequate
    LIMITED            usable, but on incomplete inputs - some optional evidence is missing,
                       or the sample is thinner than the market wants
    INSUFFICIENT_DATA  the inputs exist but there are too few of them to be a rate
    UNAVAILABLE        the required evidence is not published at all, and no amount of
                       waiting will produce it

The distinction between the last two is the one worth having. `INSUFFICIENT_DATA` is a
statement about *how much* we have and it has an expiry: more matches will fix it.
`UNAVAILABLE` is a statement about *what exists* and it does not: a provider that never
publishes corner counts will never publish them for this competition. A user who reads
"not ready" cannot tell those apart, and will keep waiting for the second one to resolve.

Note what readiness is NOT: it is not confidence in the outcome. A perfectly ready market
can still be a coin flip. Keeping those two ideas apart is the point of Phase 10.

AND IT IS NOT ISSUANCE. A market can be READY - the evidence is there - while no probability
has ever been computed for it, because no model exists for it yet. `issued` is a separate
field on every assessment, and the UI shows the two columns apart. Merging them is how the
engine came to advertise nine markets while publishing four.

THESE ARE THE ONLY STATE NAMES
-----------------------------
`PARTIALLY_READY` is gone. It described the MATCH rather than a market, and it said nothing a
reader could act on: "some of this fixture can be predicted and some cannot" is true of almost
every real fixture, so it distinguished nothing. The match-level answer is now given by the
count of ready markets plus the issued list, which is the information the old state was
standing in for.
"""

from __future__ import annotations

import eligibility

READY = "READY"
LIMITED = "LIMITED"
INSUFFICIENT_DATA = "INSUFFICIENT_DATA"
UNAVAILABLE = "UNAVAILABLE"

#: The complete set, in the order a reader should think about them: best first, then
#: degrading. Anything outside this tuple is a bug, and `assess_market` is the only producer.
STATES = (READY, LIMITED, INSUFFICIENT_DATA, UNAVAILABLE)

#: States in which a probability could be shown if a model existed for the market. Named once
#: so the three places that used to spell out `(READY, READY_WITH_LIMITATIONS)` cannot drift.
USABLE_STATES = (READY, LIMITED)

# Feature names used by the requirements below. They refer to keys produced by
# features.team_features(), so the registry and the feature layer cannot drift apart
# without a test noticing (see tests/test_markets.py).
# The feature vocabulary and the fairness rules now live in eligibility.py, one home for
# both. Re-exported here so every existing caller and the drift-guard test keep working -
# a re-export is a name, not a second implementation.
GOALS = eligibility.GOALS
SHOTS = eligibility.SHOTS
SHOTS_ON_TARGET = eligibility.SHOTS_ON_TARGET
POSSESSION = eligibility.POSSESSION
CORNERS = eligibility.CORNERS
BASELINE = eligibility.BASELINE


#: Every market the engine can produce. `derives_from` documents that a market is a sum
#: over the scoreline matrix, which is why several of them share identical requirements -
#: if the matrix exists, all of them do.
#: Markets the engine publishes a probability for today. Everything else in MARKETS is
#: assessed for readiness but has NO model behind it yet - the evidence may be sufficient and
#: the number still does not exist. Keeping the two ideas separate is the whole point of this
#: set: before it existed, a fully-populated fixture reported "9/9 markets available" while
#: five of those markets had no probability anywhere in the prediction.
ISSUED = ("1x2", "double_chance", "total_goals", "btts")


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

    Delegates to eligibility.has_feature(). This wrapper exists only so the rest of this
    module keeps its local name; there is exactly one implementation of the rule.
    """
    return eligibility.has_feature(feat_block, feature)


def _baseline_usable(baseline):
    """A baseline is usable only when it carries the numbers the model divides by.

    Delegates to eligibility.baseline_is_usable() - one implementation, two callers.
    """
    return eligibility.baseline_is_usable(baseline)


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
        return {"market": name, "state": UNAVAILABLE, "reason": "unknown market",
                "missing": [], "label": name, "structural": True, "side_missing": []}

    home = (feature_set or {}).get("home") or {}
    away = (feature_set or {}).get("away") or {}
    baseline = (feature_set or {}).get("league_baseline") or {}

    missing, optional_missing = [], []
    #: Required features whose absence is structural rather than a sample-size problem. These
    #: make a market UNAVAILABLE rather than INSUFFICIENT_DATA.
    absent_from_provider = []
    #: Required features only ONE side is missing. "Nobody publishes corners" and "we hold no
    #: corners for the away team" are both absences, but only the first is unfixable, and the
    #: fixture-level state has to be able to tell them apart - see `assess_all`.
    half_paired = []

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
        # The reason text comes from eligibility.py so the two layers cannot describe the
        # same refusal differently.
        pair = eligibility.pair_status(home, away, feature)
        if not pair["usable"]:
            missing.append(pair["reason"])
            # "not published for either team" is a statement about the provider, not about
            # how much history we happen to hold. That is the difference between a market
            # that will never work here and one that needs another fortnight of matches.
            if "not published for either team" in pair["reason"]:
                absent_from_provider.append(feature)
            elif "not published for the" in pair["reason"]:
                half_paired.append(feature)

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
        # Required evidence the provider never publishes cannot be waited for. Saying
        # "insufficient data" there would tell the user to come back later, when nothing
        # will have changed.
        structural = bool(absent_from_provider) and len(absent_from_provider) == len(
            [f for f in spec["required"] if f != BASELINE])
        state = UNAVAILABLE if structural else INSUFFICIENT_DATA
        reason = ("required evidence is not published by the provider: "
                  if structural else "required evidence is missing: ") + ", ".join(missing)
        return {"market": name, "label": spec["label"], "state": state,
                "reason": reason, "missing": missing, "sample": n,
                "structural": structural, "side_missing": sorted(set(half_paired))}

    if n < spec["min_matches"]:
        # Inputs exist, there are just too few. This one HAS an expiry, and the reason says
        # how much is missing so the user can tell it apart from a structural absence.
        return {"market": name, "label": spec["label"], "state": INSUFFICIENT_DATA,
                "reason": f"only {n} qualifying match(es); this market needs "
                          f"{spec['min_matches']}",
                "missing": [], "sample": n, "structural": False,
                "side_missing": [], "needed": spec["min_matches"] - n}

    if optional_missing:
        return {"market": name, "label": spec["label"], "state": LIMITED,
                "reason": "available, without: " + ", ".join(optional_missing),
                "missing": [], "optional_missing": optional_missing, "sample": n,
                "structural": False, "side_missing": []}

    return {"market": name, "label": spec["label"], "state": READY,
            "reason": spec["why"], "missing": [], "sample": n, "structural": False,
            "side_missing": []}


def is_issued(name):
    """Does the engine publish an actual probability for this market?

    Readiness and existence are different questions. `corners` can be READY - the evidence is
    there - while no corners probability has ever been computed. A UI that shows only the
    readiness state will promise a market that does not exist.
    """
    return name in ISSUED


def assess_all(feature_set):
    """Assess every registered market. Returns (by_market, match_state).

    `match_state` is a single word summarising what the fixture can show, and it is one of the
    four market states so a UI can colour it with the same palette. It answers "can the user
    read a probability for this match at all", which is NOT the same question as "is the
    evidence sufficient":

        READY       at least one market is issued with full evidence
        LIMITED     at least one market is issued, but only on incomplete inputs
        INSUFFICIENT_DATA  nothing is issued and every gap could close on its own - either
                    more matches, or evidence we simply have not collected yet
        UNAVAILABLE nothing is issued and every blocked market is blocked for a reason no
                    amount of waiting changes: the provider does not publish the evidence

    The old single value was `PARTIALLY_READY`, which was true of nearly every fixture and
    therefore told a reader nothing. These four say what to do next: wait, look elsewhere, or
    nothing - it is working.

    The first draft of this rule said UNAVAILABLE whenever ANY market was structural, and it
    was wrong in a way worth recording. A fixture with two matches of form and no shot
    statistics has one gap the calendar will fix and one it never will; calling that fixture
    "unavailable" tells the reader the opposite of what is true. The fixture is only
    unavailable when waiting cannot help with ANY of it, and that is what the `any`/`all`
    below encode.
    """
    by_market = {name: assess_market(name, feature_set) for name in MARKETS}

    # Annotate each market with whether a number can actually be produced. Readiness alone
    # says the evidence suffices; only a usable state AND issued means the user sees a number.
    for name, entry in by_market.items():
        entry["issued"] = is_issued(name)
        if entry["state"] in USABLE_STATES and not entry["issued"]:
            entry["reason"] = ("evidence is sufficient, but no model computes this market "
                               "yet - so no number is published")

    usable = [m for m in by_market.values() if m["state"] in USABLE_STATES]
    issued = [m for m in usable if m["issued"]]

    if issued:
        match_state = READY if all(m["state"] == READY for m in issued) else LIMITED
    else:
        # Nothing is issued, so the question is only *why*, and the two states already carry
        # the answer: UNAVAILABLE means the provider does not publish the evidence, while
        # INSUFFICIENT_DATA means we are merely short of it - a thin sample, an unusable
        # baseline, or a feature we hold for one team but not the other. Those last ones are
        # fixable by acquisition, which is why `side_missing` is recorded per market and
        # surfaced in the reason: an absent away-team shot count is a different fact from a
        # provider that has never published shots, even though both block the same market.
        permanent = [m for m in by_market.values() if m["state"] == UNAVAILABLE]
        temporary = [m for m in by_market.values() if m["state"] == INSUFFICIENT_DATA]
        # Unavailable only when every blocked market is blocked forever. One fixable gap
        # makes the fixture insufficient rather than hopeless.
        match_state = UNAVAILABLE if permanent and not temporary else INSUFFICIENT_DATA
    return by_market, match_state


def ready_markets(feature_set):
    """Markets whose evidence is sufficient. Not the same as markets you can read a number
    for - use `issued_markets` for that."""
    by_market, _ = assess_all(feature_set)
    return [name for name, m in by_market.items() if m["state"] in USABLE_STATES]


def issued_markets(feature_set):
    """Markets that will actually produce a probability: supported AND modelled.

    This is the honest denominator for any "N of M markets" claim shown to a user.
    """
    by_market, _ = assess_all(feature_set)
    return [name for name, m in by_market.items()
            if m["state"] in USABLE_STATES and m.get("issued")]
