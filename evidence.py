"""
evidence.py - where every number came from, and how much it can be trusted.
==========================================================================

THE PROBLEM THIS SOLVES
-----------------------
The engine stored observations without being able to answer the question a sceptical user
asks first: *which provider said this, when, through which call, and was it checked?* A
number with no provenance is indistinguishable from a number that was invented, and the
directive forbids ever showing the second kind.

THE FIVE EVIDENCE CLASSES
-------------------------
Every observation carries exactly one of these. They are deliberately NOT a confidence
score, and the difference matters:

    VERIFIED_DIRECT    the provider published this value and we stored it unmodified
    VERIFIED_DERIVED   computed from verified values by a rule we can state and re-run
    ESTIMATED          a model or heuristic produced it; it is not a published fact
    UNAVAILABLE        the source does not have it; the value is absent, not zero
    CONFLICTED         two sources disagree and neither can be established as correct

Two rules follow from that list and are enforced in code rather than by convention:

1. **A conflict is never resolved by averaging.** Two providers disagreeing about a score
   does not mean the truth is halfway between them - one is wrong, or they are describing
   different matches. The value keeps both candidates and is marked CONFLICTED.

2. **A classification is never upgraded by an explanation.** A language model may describe
   why a number is ESTIMATED. It may not decide that it is VERIFIED. There is no function
   here that an LLM could call to change a class, which is the point: the guarantee is
   structural, not a prompt instruction.

WHY THE CLASSES ARE CHEAP TO CARRY
----------------------------------
A class is one short string that travels with the value. The alternative - a separate
provenance database keyed by field path - is more elegant and was rejected because it can
drift out of step with the data it describes, and drift in a provenance store is worse than
no provenance store, because it looks authoritative while being wrong.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict

# ---------------------------------------------------------------- classes

VERIFIED_DIRECT = "VERIFIED_DIRECT"
VERIFIED_DERIVED = "VERIFIED_DERIVED"
ESTIMATED = "ESTIMATED"
UNAVAILABLE = "UNAVAILABLE"
CONFLICTED = "CONFLICTED"

EVIDENCE_CLASSES = (
    VERIFIED_DIRECT,
    VERIFIED_DERIVED,
    ESTIMATED,
    UNAVAILABLE,
    CONFLICTED,
)

# Display order runs from most to least trustworthy. Anything that ranks evidence should
# use this rather than re-deriving an opinion about which names sound stronger.
TRUST_ORDER = {
    VERIFIED_DIRECT: 4,
    VERIFIED_DERIVED: 3,
    ESTIMATED: 2,
    CONFLICTED: 1,
    UNAVAILABLE: 0,
}

LABELS = {
    VERIFIED_DIRECT: "Verified (published)",
    VERIFIED_DERIVED: "Verified (calculated)",
    ESTIMATED: "Estimated",
    UNAVAILABLE: "Not available",
    CONFLICTED: "Conflicting sources",
}

# Classes that may be used as an input to a prediction. CONFLICTED is excluded on purpose:
# the engine must not quietly pick a side in a disagreement it cannot resolve.
USABLE = (VERIFIED_DIRECT, VERIFIED_DERIVED, ESTIMATED)


def is_usable(evidence_class):
    """Can a value with this class be fed to the model?"""
    return evidence_class in USABLE


def rank(evidence_class):
    """Numeric trust rank, for comparing two classes without an opinion."""
    return TRUST_ORDER.get(evidence_class, 0)


def weaker(a, b):
    """The less trustworthy of two classes.

    Used when combining values: a derived figure is only as good as its worst input, and
    a total that includes one unavailable field is unavailable, not derived.
    """
    return a if rank(a) <= rank(b) else b


# ---------------------------------------------------------------- the observation

@dataclass
class Observation:
    """One value, with everything needed to re-examine it later.

    `endpoint` is the exact provider call that produced it. Without it, "verified" only
    means "we believe we saw it", and a later reader cannot re-run the retrieval to check.
    """

    field: str
    value: object
    evidence_class: str
    provider: str = ""
    endpoint: str = ""
    observed_at: str = ""
    derived_from: tuple = ()      # field names this was computed from, for DERIVED
    candidates: tuple = ()        # every disagreeing value, for CONFLICTED
    note: str = ""

    def __post_init__(self):
        if self.evidence_class not in EVIDENCE_CLASSES:
            raise ValueError(
                f"unknown evidence class {self.evidence_class!r}; "
                f"expected one of {EVIDENCE_CLASSES}")
        # A class carries a claim. Reject the combinations where the claim cannot be true,
        # at construction, so a malformed observation can never reach the store.
        if self.evidence_class == CONFLICTED and len(self.candidates) < 2:
            raise ValueError(
                "a CONFLICTED observation needs at least two candidates - one value "
                "cannot conflict with itself")
        if self.evidence_class == UNAVAILABLE and self.value is not None:
            raise ValueError(
                "an UNAVAILABLE observation must carry no value; a missing number is "
                "missing, not zero")

    @property
    def usable(self):
        return is_usable(self.evidence_class)

    @property
    def label(self):
        return LABELS.get(self.evidence_class, self.evidence_class)

    def to_dict(self):
        d = asdict(self)
        d["derived_from"] = list(self.derived_from)
        d["candidates"] = [dict(c) if isinstance(c, dict) else c for c in self.candidates]
        return d


# ---------------------------------------------------------------- constructors
#
# Small named constructors instead of direct Observation() calls, because the call sites are
# where the classification actually gets decided, and a named function documents the reason.

def direct(field_name, value, provider="", endpoint="", observed_at="", note=""):
    """The provider published this and we stored it unchanged."""
    if value is None:
        # This is the most common misclassification in a data pipeline: a field that was
        # absent from the response being recorded as a published value of nothing.
        return unavailable(field_name, provider=provider, endpoint=endpoint,
                           observed_at=observed_at,
                           note=note or "field was absent from the provider response")
    return Observation(field=field_name, value=value, evidence_class=VERIFIED_DIRECT,
                       provider=provider, endpoint=endpoint, observed_at=observed_at,
                       note=note)


def derived(field_name, value, from_fields, provider="", endpoint="", observed_at="", note=""):
    """Computed from other verified values by a rule that can be re-run."""
    return Observation(field=field_name, value=value, evidence_class=VERIFIED_DERIVED,
                       provider=provider, endpoint=endpoint, observed_at=observed_at,
                       derived_from=tuple(from_fields), note=note)


def estimated(field_name, value, note="", provider="", endpoint="", observed_at=""):
    """A model or heuristic produced this. It is not a published fact."""
    return Observation(field=field_name, value=value, evidence_class=ESTIMATED,
                       provider=provider, endpoint=endpoint, observed_at=observed_at,
                       note=note)


def unavailable(field_name, provider="", endpoint="", observed_at="", note=""):
    """The source does not have this. The value is absent - never zero, never a default."""
    return Observation(field=field_name, value=None, evidence_class=UNAVAILABLE,
                       provider=provider, endpoint=endpoint, observed_at=observed_at,
                       note=note)


def conflicted(field_name, candidates, provider="", endpoint="", observed_at="", note=""):
    """Two or more sources disagree and neither can be established as correct.

    `candidates` is a sequence of {"value": ..., "provider": ..., "endpoint": ...} dicts.
    The stored value is None on purpose: presenting one candidate as "the" value is exactly
    the silent resolution the directive forbids.
    """
    candidates = tuple(candidates or ())
    if len(candidates) < 2:
        raise ValueError("a conflict needs at least two candidates")
    values = {_hashable(c.get("value") if isinstance(c, dict) else c) for c in candidates}
    if len(values) < 2:
        # Two sources that AGREE are a corroboration, not a conflict. Classifying agreeing
        # sources as conflicted would poison the data with false alarm.
        raise ValueError("candidates all hold the same value - that is corroboration, "
                         "not conflict")
    return Observation(field=field_name, value=None, evidence_class=CONFLICTED,
                       provider=provider, endpoint=endpoint, observed_at=observed_at,
                       candidates=candidates, note=note)


def _hashable(value):
    """Make a value safe to put in a set (lists and dicts are not hashable)."""
    if isinstance(value, (list, dict, set)):
        return repr(sorted(value) if isinstance(value, set) else value)
    return value


# ---------------------------------------------------------------- reconcile

def reconcile(field_name, observations, provider="", endpoint="", observed_at=""):
    """Combine several sources' view of ONE field into a single observation.

    The rules, in order:

    * nothing at all      -> UNAVAILABLE
    * any real disagreement -> CONFLICTED, with every candidate kept
    * all agree           -> one VERIFIED_DIRECT (corroboration is still just one value)

    Note what is deliberately absent: there is no "average them" branch and no
    "prefer the first provider" branch. Both would invent a value no source ever stated.
    """
    usable = [o for o in observations or () if o is not None]
    if not usable:
        return unavailable(field_name, provider=provider, endpoint=endpoint,
                           observed_at=observed_at, note="no source supplied this field")

    present = [o for o in usable if o.evidence_class != UNAVAILABLE]
    if not present:
        return unavailable(field_name, provider=provider, endpoint=endpoint,
                           observed_at=observed_at, note="every source lacked this field")

    values = {_hashable(o.value) for o in present}
    if len(values) > 1:
        candidates = tuple({"value": o.value, "provider": o.provider,
                            "endpoint": o.endpoint, "evidence_class": o.evidence_class}
                           for o in present)
        return conflicted(field_name, candidates, provider=provider, endpoint=endpoint,
                          observed_at=observed_at,
                          note=f"{len(present)} sources disagree; neither is preferred")

    # They agree. Describe the result by the best evidence any of them offered, so a value
    # seen directly is not downgraded just because a derived copy also matched.
    best = max(present, key=lambda o: rank(o.evidence_class))
    return Observation(field=field_name, value=best.value,
                       evidence_class=best.evidence_class,
                       provider=best.provider or provider,
                       endpoint=best.endpoint or endpoint,
                       observed_at=observed_at or best.observed_at,
                       note=("corroborated by " + str(len(present)) + " sources")
                       if len(present) > 1 else best.note)


# ---------------------------------------------------------------- record

@dataclass
class EvidenceRecord:
    """All the observations behind one fixture, plus the questions asked of them."""

    fixture_id: str = ""
    observations: dict = field(default_factory=dict)   # field name -> Observation

    def add(self, observation):
        self.observations[observation.field] = observation
        return observation

    def get(self, field_name):
        return self.observations.get(field_name)

    def value(self, field_name, default=None):
        """The value, but only if it is usable. A conflicted field yields the default."""
        obs = self.observations.get(field_name)
        if obs is None or not obs.usable:
            return default
        return obs.value

    def usable_fields(self):
        return sorted(k for k, v in self.observations.items() if v.usable)

    def by_class(self):
        """Group field names by evidence class - the basis of the UI summary."""
        out = {c: [] for c in EVIDENCE_CLASSES}
        for name, obs in self.observations.items():
            out[obs.evidence_class].append(name)
        return {k: sorted(v) for k, v in out.items() if v}

    def conflicts(self):
        """Every unresolved disagreement, in a shape a person can read."""
        return [{"field": name,
                 "candidates": [dict(c) if isinstance(c, dict) else c
                                for c in obs.candidates],
                 "note": obs.note}
                for name, obs in sorted(self.observations.items())
                if obs.evidence_class == CONFLICTED]

    def summary(self):
        """Counts per class, for the evidence panel and for readiness decisions."""
        counts = {c: 0 for c in EVIDENCE_CLASSES}
        for obs in self.observations.values():
            counts[obs.evidence_class] += 1
        total = sum(counts.values())
        verified = counts[VERIFIED_DIRECT] + counts[VERIFIED_DERIVED]
        return {
            "total": total,
            "counts": counts,
            "verified": verified,
            # Share of fields that are published or re-derived. Estimated fields are
            # deliberately NOT counted as verified, however good the estimate is.
            "verified_share": round(verified / total, 4) if total else 0.0,
            "conflicted": counts[CONFLICTED],
            "unavailable": counts[UNAVAILABLE],
            "has_conflict": counts[CONFLICTED] > 0,
        }

    def to_dict(self):
        return {"fixture_id": self.fixture_id,
                "observations": {k: v.to_dict() for k, v in self.observations.items()},
                "conflicts": self.conflicts(),
                "summary": self.summary()}


# ---------------------------------------------------------------- feature-set bridge

# Which evidence class each feature-level input is allowed to claim. This mapping is the
# anti-LLM-upgrade guarantee expressed as data: nothing in this dict can be raised at
# runtime, so an explanation layer has no route to reclassify a value.
FEATURE_EVIDENCE = {
    # Results are published facts about finished matches.
    "goals_for_per_game": VERIFIED_DERIVED,
    "goals_against_per_game": VERIFIED_DERIVED,
    "points_per_game": VERIFIED_DERIVED,
    "win_pct": VERIFIED_DERIVED,
    # Shot and possession counts are published, and averages of them are derived.
    "shots_per_game": VERIFIED_DERIVED,
    "shots_on_target_per_game": VERIFIED_DERIVED,
    "possession_avg": VERIFIED_DERIVED,
    "corners_per_game": VERIFIED_DERIVED,
    # The league baseline is aggregated from published results.
    "home_goals_avg": VERIFIED_DERIVED,
    "away_goals_avg": VERIFIED_DERIVED,
    # Elo is a rating WE computed. It is a defensible estimate, not a published number,
    # and calling it verified would overstate what a rating is.
    "elo": ESTIMATED,
}


def classify_feature(field_name):
    """The evidence class a named feature is entitled to claim."""
    return FEATURE_EVIDENCE.get(field_name, ESTIMATED)


def audit_feature_set(feature_set):
    """Build an EvidenceRecord from the feature set a prediction actually used.

    This does not re-derive the numbers. It records, for each input the model consumed,
    where it came from and how it should be described - so the user can see that the goals
    figures are published-and-aggregated while the Elo rating is our own estimate.

    Missing inputs become UNAVAILABLE rather than being omitted, because a field the reader
    expects to see and cannot find is indistinguishable from one that was never considered.
    """
    record = EvidenceRecord(fixture_id=str((feature_set or {}).get("fixture_id", "")))
    if not feature_set:
        return record

    baseline = feature_set.get("league_baseline") or {}
    for side in ("home", "away"):
        block = feature_set.get(side) or {}
        available = bool(block.get("available"))
        for name in ("goals_for_per_game", "goals_against_per_game", "points_per_game",
                     "win_pct", "shots_per_game", "shots_on_target_per_game",
                     "possession_avg", "corners_per_game"):
            key = f"{side}.{name}"
            value = block.get(name)
            if not available or value is None:
                record.add(unavailable(key, note=f"{side} side has no qualifying matches"
                                             if not available else "not published"))
            else:
                record.add(Observation(field=key, value=value,
                                       evidence_class=classify_feature(name),
                                       note=f"{block.get('n', 0)} match(es) in the window"))

    for name in ("home_goals_avg", "away_goals_avg"):
        value = baseline.get(name)
        if not baseline.get("available") or value is None:
            record.add(unavailable(f"baseline.{name}",
                                   note="league baseline not available"))
        else:
            record.add(Observation(field=f"baseline.{name}", value=value,
                                   evidence_class=classify_feature(name),
                                   note=f"{baseline.get('matches', 0)} league matches"))

    elo = feature_set.get("elo") or {}
    for side, team_key in (("home", "home_team_id"), ("away", "away_team_id")):
        team_id = feature_set.get(team_key)
        rating = elo.get(team_id) if isinstance(elo, dict) else None
        key = f"{side}.elo"
        if rating is None:
            record.add(unavailable(key, note="no rating history before this kickoff"))
        else:
            record.add(Observation(field=key, value=rating,
                                   evidence_class=FEATURE_EVIDENCE["elo"],
                                   note="rating built from prior results only"))
    return record
