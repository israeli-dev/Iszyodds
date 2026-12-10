"""data_schema.py - the one canonical contract, validated before anything is stored.
=============================================================================

WHY PYDNATIC, AND WHY IT IS AN EXCEPTION
----------------------------------------
This repository's stated principle is "the standard library, no unused weight" - numpy and
pandas were removed because a closed-form Poisson calculation over an 11x11 grid does not
need them. Adding a dependency here contradicts that principle, so the reason has to be
concrete rather than stylistic:

    hand-rolled validation has already produced two real defects in this codebase.

1. The home/away side-attribution bug. Provider statistics rows were filed by position
   rather than by team id, so a complete home row was written and the away row was silently
   left empty. Nothing raised; the away team's shot statistics simply vanished.
2. The missing-vs-zero bug. A team with no published corners data was indistinguishable from
   a team that took zero corners, and the model was fed zeros it should have refused.

Both are failures of the same kind: an unchecked dict crossing a boundary. Pydantic is a
library that does exactly this check, has been tested by far more people than will ever read
this file, and reports *which field* failed rather than raising `KeyError`. That is worth
one dependency. The exception is recorded here and in requirements.txt so a future reader
does not remove it as accidental bloat.

WHAT THIS MODULE IS NOT
-----------------------
It is not a second source of truth. `canonical.py` still owns the database schema; this
module owns the *shape and sanity* of a payload before it reaches it. Both gates run, in
order: forecast rejection (canonical) then structural validation (here).

THE DISTINCTION THE WHOLE FILE EXISTS FOR
-----------------------------------------
Phase 4 requires these to be different things, and collapsing any two of them is how the
original production bug happened:

    OBSERVED      the source said a number, and 0 is a number   -> value is 0
    MISSING       the source does not publish this field        -> value is None
    UNSUPPORTED   this source has no such field at all          -> value is None
    FAILED        the request for it failed                     -> value is None
    INVALID       the source sent something impossible          -> rejected

A genuine zero stays 0. Everything else stays None. **No code path in this module turns a
missing value into a zero**, and `test_data_schema.py` asserts that by name.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# ---------------------------------------------------------------------------
# The five states a statistic can be in
# ---------------------------------------------------------------------------

OBSERVED = "observed"
MISSING = "missing"
UNSUPPORTED = "unsupported"
FAILED = "failed"
INVALID = "invalid"

#: States that carry a usable number. Only OBSERVED does - 0 included, which is the point.
NUMERIC_STATES = frozenset({OBSERVED})

#: Why a statistic has no number. Kept as a tuple so a caller cannot invent a sixth reason
#: and have it silently accepted.
NO_VALUE_REASONS = (MISSING, UNSUPPORTED, FAILED, INVALID)


def classify(value, *, supported=True, retrieval_failed=False):
    """Classify one observed statistic into a state and a value.

    The value is returned unchanged when it is a genuine observation, and `None` otherwise.
    This function is the ONLY place the zero/absent distinction is made, so it can be
    tested once instead of trusted everywhere.
    """
    if retrieval_failed:
        return FAILED, None
    if not supported:
        return UNSUPPORTED, None
    if value is None:
        return MISSING, None
    if isinstance(value, bool):
        # `True` is a valid Python int and an invalid shot count.
        return INVALID, None
    if isinstance(value, (int, float)):
        if value != value:                       # NaN
            return INVALID, None
        return OBSERVED, value
    if isinstance(value, str):
        text = value.strip()
        if text in ("", "-", "N/A", "n/a", "null", "None"):
            return MISSING, None
        try:
            return OBSERVED, float(text)
        except ValueError:
            return INVALID, None
    return INVALID, None


# ---------------------------------------------------------------------------
# Field bounds
# ---------------------------------------------------------------------------

#: A count of anything in a football match. Generous enough for a freak result, tight
#: enough to catch a value that is really a percentage or a whole-season total.
MAX_COUNT = 100

#: Passing counts do not share the bound above, and applying it to them was a real defect.
#: A Premier League side completes roughly 400-600 passes in a match; a block carrying 420
#: is correct data, not a corrupted percentage. Under the single `MAX_COUNT` bound every
#: such block failed validation, and because one bad field fails the WHOLE block, matches
#: were stored with no statistics at all - silently, since `store_statistics()` returns 0
#: rather than raising. The shots and corners features then had nothing to read and the
#: engine refused matches it had data for.
#:
#: The upper bound is still tight enough to catch a season total (a side does not make
#: 20,000 passes in ninety minutes) or a percentage mislabelled as a count.
MAX_PASSES = 2000

#: Expected goals are a per-match quantity, usually below 4 for one side. A published xG of
#: 60 is not a large xG, it is a percentage from a different column - so it is rejected
#: rather than quietly feeding the model a number 15 times too big.
MAX_XG = 15.0

#: Percentages use the 0-100 convention throughout this project. Mixing in 0-1 is how a
#: 54% possession becomes 0.54 and then 0.54% - a bug that looks like a formatting issue
#: and behaves like a modelling one.
PERCENT_MIN, PERCENT_MAX = 0.0, 100.0

PERCENT_FIELDS = frozenset({"possession", "passes_pct"})

#: The smallest possession share a team can plausibly hold over a whole match.
#:
#: This is not a style rule - it is how a 0-1 value is caught. `0.54` sits comfortably inside
#: the 0-100 range, so a range check waves it through, and it then reads as 0.54% possession
#: for the rest of the pipeline. A team genuinely holding under 1% of the ball for ninety
#: minutes does not happen; a provider using the 0-1 convention does.
MIN_MATCH_POSSESSION = 1.0

#: When both sides report possession, the two must describe the same convention. Rounding
#: by a provider can put the sum at 99 or 101, so the band is generous - it is tuned to
#: catch a 0-1 value (sum ~1.0) and a doubled percentage (sum ~200), not to police rounding.
POSSESSION_SUM_RANGE = (90.0, 110.0)

#: Plausible bounds by statistic FAMILY, for the generic team-statistic record.
#:
#: `MatchStats` validates each field by name because it knows them all. `TeamStatRecord` does
#: not - a source may call a statistic anything - so without this table it would accept a
#: possession of 0.54 or a corners count of -3 and store it. That gap was found by the Stage 3
#: extraction tests, which is exactly what those tests are for: the contract was clean for the
#: fixtures it knew and silent for the ones it did not.
#:
#: Matching is on the statistic name with any `_per_game`/`_avg` suffix stripped, so
#: `corners`, `corners_per_game` and `corners_avg` share one rule.
STAT_BOUNDS = {
    "possession": (MIN_MATCH_POSSESSION, 100.0),
    "passes_pct": (0.0, 100.0),
    "shot_accuracy": (0.0, 100.0),
    "conversion": (0.0, 100.0),
    "goals_scored": (0.0, 10.0),
    "goals_conceded": (0.0, 10.0),
    "goals": (0.0, 10.0),
    "shots": (0.0, 50.0),
    "shots_on_target": (0.0, 30.0),
    "corners": (0.0, 30.0),
    "cards": (0.0, 15.0),
    "yellow_cards": (0.0, 15.0),
    "red_cards": (0.0, 5.0),
    "fouls": (0.0, 40.0),
    "offsides": (0.0, 20.0),
    "xg": (0.0, MAX_XG),
    "xga": (0.0, MAX_XG),
    "expected_goals": (0.0, MAX_XG),
    "expected_goals_against": (0.0, MAX_XG),
    "saves": (0.0, 25.0),
    "passes_total": (0.0, MAX_PASSES),
    "passes_accurate": (0.0, MAX_PASSES),
}

#: Suffixes that turn a total into a rate. Stripped before looking up STAT_BOUNDS.
_RATE_SUFFIXES = ("_per_game", "_per_match", "_avg", "_average", "_per90")




def _parse_utc(value):
    """Parse a timestamp and REQUIRE it to carry a timezone.

    A naive datetime in a football store is ambiguous by hours, and the anti-leakage filter
    compares kickoff times. An ambiguous cutoff either leaks future results into a backtest
    or discards valid history, and both fail silently.
    """
    if value is None:
        return None
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"not an ISO-8601 timestamp: {value!r}") from exc
    else:
        raise ValueError(f"a timestamp must be a string or datetime, got {type(value).__name__}")

    if parsed.tzinfo is None:
        raise ValueError(
            f"timestamp {value!r} has no timezone. Refusing it: an ambiguous kickoff time "
            f"makes the anti-leakage cutoff wrong, and wrong in whichever direction the "
            f"server happens to sit."
        )
    return parsed.astimezone(timezone.utc)


# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------

class Fixture(BaseModel):
    """One fixture, as stored. Mirrors canonical.FIXTURE_COLUMNS.

    Required: identity and kickoff. Everything a provider may omit is optional and stays
    None - never 0. A fixture with no score is not a 0-0.
    """

    model_config = ConfigDict(extra="forbid")

    provider: str = Field(min_length=1)
    provider_fixture_id: str
    league_id: Optional[int] = None
    league_name: Optional[str] = None
    league_country: Optional[str] = None
    league_round: Optional[str] = None
    season: Optional[int] = None
    home_team_id: Optional[int] = None
    home_team: Optional[str] = None
    away_team_id: Optional[int] = None
    away_team: Optional[str] = None
    kickoff_utc: Optional[str] = None
    status: Optional[str] = None
    status_short: Optional[str] = None
    elapsed: Optional[int] = None
    venue: Optional[str] = None
    home_goals: Optional[int] = None
    away_goals: Optional[int] = None
    home_goals_ht: Optional[int] = None
    away_goals_ht: Optional[int] = None

    #: Derived by the provider mapper, not a stored column. Accepted and ignored so the
    #: mapper's output can be validated without a translation step that could itself drift.
    finished: Optional[bool] = None

    @field_validator("provider_fixture_id", mode="before")
    @classmethod
    def _stringify_id(cls, value):
        """Provider fixture ids are integers in the API and TEXT in the store.

        Normalising here rather than at the call site means one rule instead of one per
        caller, and it is what stops `"3001"` and `3001` becoming two rows.
        """
        if value is None:
            raise ValueError("provider_fixture_id is required - a row without an id is not "
                             "storable and cannot be guessed")
        if isinstance(value, bool):
            raise ValueError(f"provider_fixture_id cannot be a boolean: {value!r}")
        text = str(value).strip()
        if not text:
            raise ValueError("provider_fixture_id is empty")
        return text

    @field_validator("kickoff_utc")
    @classmethod
    def _require_tz(cls, value):
        if value is None:
            return None
        parsed = _parse_utc(value)
        return parsed.isoformat()

    @field_validator("home_goals", "away_goals", "home_goals_ht", "away_goals_ht",
                     "elapsed")
    @classmethod
    def _non_negative(cls, value, info):
        if value is None:
            return None
        if value < 0:
            raise ValueError(f"{info.field_name} cannot be negative ({value}); "
                             f"a negative goal count is a parsing error, not a result")
        if info.field_name != "elapsed" and value > MAX_COUNT:
            raise ValueError(f"{info.field_name}={value} exceeds any plausible match total")
        return value

    @model_validator(mode="after")
    def _identity_consistent(self):
        """A fixture must name two different teams, or it is not a fixture.

        This is the guard the side-attribution bug needed: if both sides resolve to the same
        id, every downstream statistic is ambiguous and the honest response is to refuse the
        row rather than pick one.
        """
        if (self.home_team_id is not None and self.away_team_id is not None
                and self.home_team_id == self.away_team_id):
            raise ValueError(f"home and away are the same team ({self.home_team_id})")
        if self.home_goals is not None and self.status == "scheduled":
            raise ValueError("a scheduled fixture cannot already have a score")
        return self


# ---------------------------------------------------------------------------
# Per-match statistics
# ---------------------------------------------------------------------------

class MatchStats(BaseModel):
    """One side's published statistics for one match.

    `extra="forbid"` on purpose: a field this schema does not know about is either a typo
    (silently dropped, model starves) or a forecast that slipped past the earlier gate.
    Both should stop here.
    """

    model_config = ConfigDict(extra="forbid")

    shots_total: Optional[float] = None
    shots_on_target: Optional[float] = None
    shots_off_target: Optional[float] = None
    shots_inside_box: Optional[float] = None
    shots_outside_box: Optional[float] = None
    shots_blocked: Optional[float] = None
    possession: Optional[float] = None
    corners: Optional[float] = None
    fouls: Optional[float] = None
    offsides: Optional[float] = None
    yellow_cards: Optional[float] = None
    red_cards: Optional[float] = None
    saves: Optional[float] = None
    passes_total: Optional[float] = None
    passes_accurate: Optional[float] = None
    passes_pct: Optional[float] = None
    #: Expected goals, ONLY when the provider genuinely publishes them. These are never
    #: derived from shot counts here: a manufactured xG is a fabrication that looks like a
    #: measurement, and the whole point of preferring xG is that it is a *different*
    #: measurement from shots. NULL means not published.
    xg: Optional[float] = None
    xga: Optional[float] = None

    @field_validator("passes_total", "passes_accurate")
    @classmethod
    def _passing_count(cls, value, info):
        """Passing volume, judged against `MAX_PASSES` rather than the generic count bound.

        See the note on MAX_PASSES: 420 completed passes is a normal match, and rejecting
        it took the whole statistics block down with it.
        """
        if value is None:
            return None
        if value < 0 or value > MAX_PASSES:
            raise ValueError(
                f"{info.field_name}={value} is not a plausible per-match pass count "
                f"(0-{MAX_PASSES})")
        return value

    @field_validator("xg", "xga")
    @classmethod
    def _xg_within_range(cls, value, info):
        """A per-match xG of 60 is not a large xG, it is a percentage from another column."""
        if value is None:
            return None
        if value < 0 or value > MAX_XG:
            raise ValueError(
                f"{info.field_name}={value} is not a plausible per-match xG (0-{MAX_XG:g})")
        return value

    @field_validator("*")
    @classmethod
    def _sane(cls, value, info):
        if value is None:
            return None
        name = info.field_name
        if value != value:
            raise ValueError(f"{name} is NaN")
        if value < 0:
            raise ValueError(f"{name} cannot be negative ({value})")
        if name in PERCENT_FIELDS:
            if not (PERCENT_MIN <= value <= PERCENT_MAX):
                raise ValueError(
                    f"{name}={value} is outside 0-100. This project uses the 0-100 "
                    f"convention; a 0-1 value here becomes 100x too small downstream.")
            if name == "possession" and 0 < value < MIN_MATCH_POSSESSION:
                raise ValueError(
                    f"possession={value} looks like the 0-1 convention. It is inside the "
                    f"0-100 range, which is why a range check alone does not catch it, and "
                    f"a whole-match share below {MIN_MATCH_POSSESSION}% does not occur.")
        elif name in ("passes_total", "passes_accurate"):
            # Handled by the dedicated validator above; named here so this branch cannot
            # silently start applying MAX_COUNT to passing volume again.
            if value > MAX_PASSES:
                raise ValueError(f"{name}={value} is not a plausible per-match pass count")
        elif value > MAX_COUNT:
            raise ValueError(f"{name}={value} exceeds any plausible per-match count")
        return value

    @model_validator(mode="after")
    def _internally_consistent(self):
        """Shots on target cannot exceed total shots.

        A violation means the two numbers describe different matches (or different teams),
        which is exactly the failure mode of the side-attribution bug. Refusing is safer
        than storing a contradiction the model will happily average.
        """
        if (self.shots_total is not None and self.shots_on_target is not None
                and self.shots_on_target > self.shots_total):
            raise ValueError(
                f"shots_on_target ({self.shots_on_target}) exceeds shots_total "
                f"({self.shots_total}) - the two figures are not from the same team")
        if self.possession is not None and self.possession > 100:
            raise ValueError(f"possession={self.possession} is not a percentage")
        return self


def validate_stats(block):
    """Validate one {home: {...}, away: {...}} block. Returns (ok, models, errors)."""
    if not isinstance(block, dict):
        return False, {}, ["statistics block is not a dictionary"]
    models, errors = {}, []
    for side in ("home", "away"):
        row = block.get(side)
        # `row is None` (side not supplied) is different from `row == {}` (side supplied with
        # every statistic absent). The second is a real, common case - a provider that has
        # the match but no statistics for it - and must yield a record of Nones rather than
        # no record at all, or the caller cannot tell "no data" from "no match".
        if row is None:
            continue
        try:
            models[side] = MatchStats(**row)
        except Exception as exc:
            errors.append(f"{side}: {_first_error(exc)}")

    # Cross-side check. Possession is the one statistic that must add up across the two
    # sides, which makes the pair a self-checking measurement: two numbers that do not
    # approximately total the whole are not describing the same match, or not in the same
    # convention. There is no single-row version of this test.
    if not errors and "home" in models and "away" in models:
        home_p = models["home"].possession
        away_p = models["away"].possession
        if home_p is not None and away_p is not None:
            total = home_p + away_p
            low, high = POSSESSION_SUM_RANGE
            if not (low <= total <= high):
                errors.append(
                    f"possession totals {total:g}%, outside {low:g}-{high:g}%. The two "
                    f"sides use different conventions, or these are not the two sides of "
                    f"one match")
    return not errors, models, errors


# ---------------------------------------------------------------------------
# Historical match record (the shape features.py consumes, per Phase 4)
# ---------------------------------------------------------------------------

class MatchRecord(BaseModel):
    """One team's view of one finished match.

    This is the contract the assignment's "historical match record" describes, and it is
    validated on construction so a malformed record cannot reach `features.aggregate()`.
    """

    model_config = ConfigDict(extra="forbid")

    fixture_id: str
    team_id: int
    opponent_id: Optional[int] = None
    kickoff_utc: str
    home_or_away: str
    goals_scored: Optional[float] = None
    goals_conceded: Optional[float] = None
    shots: Optional[float] = None
    shots_on_target: Optional[float] = None
    corners: Optional[float] = None
    cards: Optional[float] = None
    xg: Optional[float] = None
    xga: Optional[float] = None
    # ---- the opponent's published detail, kept as the DEFENSIVE view ----
    #
    # These exist because a team's defensive strength is not "goals conceded" alone. Shots and
    # possession conceded are the same match from the other side, and dropping them here would
    # silently remove `shots_conceded_per_game` (which predictor.py reads) from every feature
    # set - a refactor that changes the model while looking like a rename.
    #
    # They are stored as the opponent's RAW count, not as a team-level total, so a caller can
    # never confuse one match's opposition output with a season aggregate.
    shots_conceded: Optional[float] = None
    shots_on_target_conceded: Optional[float] = None
    possession_opponent: Optional[float] = None
    possession: Optional[float] = None

    @field_validator("fixture_id", mode="before")
    @classmethod
    def _id(cls, value):
        if value is None:
            raise ValueError("fixture_id is required")
        return str(value)

    @field_validator("kickoff_utc")
    @classmethod
    def _tz(cls, value):
        return _parse_utc(value).isoformat()

    @field_validator("home_or_away")
    @classmethod
    def _side(cls, value):
        lowered = str(value).strip().lower()
        if lowered not in ("home", "away"):
            raise ValueError(f"home_or_away must be 'home' or 'away', got {value!r}")
        return lowered

    @field_validator("goals_scored", "goals_conceded", "shots", "shots_on_target",
                     "corners", "cards", "shots_conceded", "shots_on_target_conceded")
    @classmethod
    def _count(cls, value, info):
        if value is None:
            return None
        if value < 0 or value > MAX_COUNT:
            raise ValueError(f"{info.field_name}={value} is not a plausible match count")
        return value

    @field_validator("possession", "possession_opponent")
    @classmethod
    def _percent(cls, value, info):
        """Possession uses the 0-100 convention, and 0-1 is refused rather than rescaled.

        This mirrors MatchStats for the same reason: `0.54` sits inside 0-100, so a range
        check alone waves it through and it reads as 0.54% for the rest of the pipeline.
        """
        if value is None:
            return None
        if not (PERCENT_MIN <= value <= PERCENT_MAX):
            raise ValueError(
                f"{info.field_name}={value} is outside 0-100. This project uses the 0-100 "
                f"convention; a 0-1 value here becomes 100x too small downstream.")
        if 0 < value < MIN_MATCH_POSSESSION:
            raise ValueError(
                f"{info.field_name}={value} looks like the 0-1 convention. It is inside the "
                f"0-100 range, which is why a range check alone does not catch it, and a "
                f"whole-match share below {MIN_MATCH_POSSESSION}% does not occur.")
        return value

    @field_validator("xg", "xga")
    @classmethod
    def _xg(cls, value, info):
        if value is None:
            return None
        if value < 0 or value > MAX_XG:
            raise ValueError(f"{info.field_name}={value} is not a plausible per-match xG")
        return value

    @model_validator(mode="after")
    def _not_self(self):
        if self.opponent_id is not None and self.opponent_id == self.team_id:
            raise ValueError(f"a team cannot play itself (id {self.team_id})")
        return self

    def as_phase5(self):
        """The Phase-5 names, for code written against the assignment's wording.

        An alias view rather than a second schema: both names read the same stored value, so
        they cannot disagree, and there is still exactly one contract.
        """
        return {
            "fixture_id": self.fixture_id,
            "team_id": self.team_id,
            "opponent_id": self.opponent_id,
            "kickoff_utc": self.kickoff_utc,
            "home_or_away": self.home_or_away,
            "goals_scored": self.goals_scored,
            "goals_conceded": self.goals_conceded,
            "shots": self.shots,
            "shots_on_target": self.shots_on_target,
            "corners": self.corners,
            "cards": self.cards,
            "xg": self.xg,
            "xga": self.xga,
        }


# ---------------------------------------------------------------------------
# Team statistical record (Phase 4)
# ---------------------------------------------------------------------------

class TeamStatRecord(BaseModel):
    """One named statistic for one team, with the provenance the assignment requires."""

    model_config = ConfigDict(extra="forbid")

    team_id: int
    competition_id: Optional[int] = None
    season: Optional[int] = None
    statistic_name: str = Field(min_length=1)
    statistic_value: Optional[float] = None
    sample_size: Optional[int] = None
    source: str = Field(min_length=1)
    source_timestamp: Optional[str] = None
    retrieval_timestamp: Optional[str] = None
    state: str = OBSERVED

    @field_validator("source_timestamp", "retrieval_timestamp")
    @classmethod
    def _tz(cls, value):
        if value is None:
            return None
        return _parse_utc(value).isoformat()

    @field_validator("sample_size")
    @classmethod
    def _sample(cls, value):
        if value is None:
            return None
        if value < 0:
            raise ValueError(f"sample_size cannot be negative ({value})")
        return value

    @field_validator("state")
    @classmethod
    def _state(cls, value):
        allowed = (OBSERVED,) + NO_VALUE_REASONS
        if value not in allowed:
            raise ValueError(f"state must be one of {allowed}, got {value!r}")
        return value

    @field_validator("statistic_value")
    @classmethod
    def _plausible_for_its_name(cls, value, info):
        """Bound the value by what the statistic is, not just by being a number.

        Without this, the generic record accepted `possession: 0.54` and `corners: -3`,
        because it had no idea which statistic it was holding. A statistic family that is
        not in STAT_BOUNDS is left unbounded - the wrong response to an unfamiliar name is to
        invent a range for it.
        """
        if value is None:
            return None
        name = str((info.data or {}).get("statistic_name") or "").strip().lower()
        bounds = _bounds_for(name)
        if bounds is None:
            return value
        low, high = bounds
        if not (low <= value <= high):
            raise ValueError(
                f"{name}={value} is outside the plausible range {low:g}-{high:g} for that "
                f"statistic"
                + (" (possession uses the 0-100 convention; a value below "
                   f"{MIN_MATCH_POSSESSION:g} looks like 0-1)" if name.startswith("possession")
                   else ""))
        return value

    @model_validator(mode="after")
    def _value_matches_state(self):
        """The two must agree, in both directions.

        A record claiming OBSERVED with no value is a missing number pretending to be data.
        A record claiming MISSING with a value is a number whose provenance is confused.
        Either way the pair is contradictory and the honest response is to reject it.
        """
        if self.state == OBSERVED and self.statistic_value is None:
            raise ValueError(
                f"state is 'observed' but statistic_value is None for "
                f"'{self.statistic_name}' - a missing number cannot be observed data")
        if self.state in NO_VALUE_REASONS and self.statistic_value is not None:
            raise ValueError(
                f"state is '{self.state}' but statistic_value is "
                f"{self.statistic_value} - a number cannot be simultaneously absent")
        if self.statistic_value is not None and self.statistic_value != self.statistic_value:
            raise ValueError("statistic_value is NaN")
        return self


# ---------------------------------------------------------------------------
# Adapters used by the store
# ---------------------------------------------------------------------------

def _bounds_for(statistic_name):
    """(low, high) for a statistic name, or None when the name is not a known family."""
    name = (statistic_name or "").strip().lower()
    for suffix in _RATE_SUFFIXES:
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    return STAT_BOUNDS.get(name)


def _first_error(exc) -> str:
    """One readable line from a pydantic error, or a fallback for a plain exception."""
    errors = getattr(exc, "errors", None)
    if callable(errors):
        try:
            items = errors()
            if items:
                first = items[0]
                loc = ".".join(str(p) for p in first.get("loc", ()))
                msg = first.get("msg", "invalid")
                return f"{loc}: {msg}" if loc else msg
        except Exception:
            pass
    return str(exc).splitlines()[0] if str(exc) else type(exc).__name__


def validate_fixture(payload):
    """Validate one fixture row. Returns (ok, model_or_None, error_text)."""
    try:
        return True, Fixture(**payload), ""
    except Exception as exc:
        return False, None, _first_error(exc)


def validate_statistics(block):
    """Validate a statistics block. Returns (ok, models_or_None, error_text)."""
    ok, models, errors = validate_stats(block)
    return ok, (models if ok else None), "; ".join(errors)


def validate_match_record(payload):
    """Validate one historical match record. Returns (ok, model_or_None)."""
    try:
        return True, MatchRecord(**payload)
    except Exception:
        return False, None


def validate_team_stat(payload):
    """Validate one team statistical record. Returns (ok, model_or_None)."""
    try:
        return True, TeamStatRecord(**payload)
    except Exception:
        return False, None


def is_valid(payload, kind="fixture"):
    """Convenience predicate, used by tests and call sites that only need a verdict."""
    if kind == "fixture":
        return validate_fixture(payload)[0]
    if kind == "statistics":
        return validate_statistics(payload)[0]
    raise ValueError(f"unknown kind {kind!r}")


def spec():
    """The contract, as data, so tests and docs can assert against one object."""
    return {
        "fixtures": sorted(Fixture.model_fields),
        "fixture_required": ["provider", "provider_fixture_id"],
        "statistics": sorted(MatchStats.model_fields),
        "match_record": sorted(MatchRecord.model_fields),
        "team_stat": sorted(TeamStatRecord.model_fields),
        "states": (OBSERVED,) + NO_VALUE_REASONS,
        "numeric_states": sorted(NUMERIC_STATES),
        "percent_convention": f"{PERCENT_MIN:.0f}-{PERCENT_MAX:.0f}",
        "percent_fields": sorted(PERCENT_FIELDS),
        "max_count": MAX_COUNT,
        "statistic_bounds": {k: list(v) for k, v in sorted(STAT_BOUNDS.items())},
        "max_xg": MAX_XG,
        "timestamps": "timezone-aware, normalised to UTC",
        "missing_policy": "missing, unsupported, failed and invalid are None - never 0",
    }
