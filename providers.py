"""providers.py - statistical extraction from web sources, with forecasts refused.
==============================================================================

THE RULE THIS MODULE IS BUILT AROUND
------------------------------------
A football statistics site publishes two kinds of content on the same page, often in the same
table: **what happened** (results, goals, shots, corners) and **what it thinks will happen**
(predicted scores, 1X2 tips, probability percentages, confidence ratings).

Iszyodds takes the first and refuses the second. Not "downweights", not "uses only for
comparison" - refuses. A model that averages its own estimate with a bookmaker's opinion is
not a model, it is an aggregator with extra steps, and it can no longer be evaluated on its
own merit.

WHAT IS DELIBERATELY NOT HERE
-----------------------------
No HTTP client of its own. This module parses; fetching is somebody else's job, injected as
a `fetch` callable. Three reasons:

1. **Testability.** Every test in this repo runs without network access, and a module that
   opens sockets cannot be tested that way.
2. **Policy.** Whether a source may be fetched at all (terms, robots, rate limits) is a
   decision that belongs to the caller, not buried in a parser.
3. **Honesty about what is verified.** The extraction rules below were written against
   captured sample markup, not against a live page - this environment has no route to the
   site. The `fetch` seam is where a real implementation plugs in, and the parser does not
   need to change when it does.

THE HONEST LIMITATION
---------------------
`ForebetAdapter.parse()` is exercised against fixtures in `tests/fixtures/`. It has never
seen a live response. When it does, expect the selectors to need adjustment: a real page
carries advertising, cookie banners, lazy-loaded sections and a layout that changes between
competitions. The *policy* (what counts as a statistic, what is refused) is what this stage
establishes and tests; the *selectors* are provisional, and pretending otherwise would be
the kind of false confidence this project has spent nine stages avoiding.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import canonical
import data_schema

# ---------------------------------------------------------------------------
# What a source is allowed to give us
# ---------------------------------------------------------------------------

#: Statistical fields a source may supply, mapped to the canonical name. A source that
#: publishes something not in this list is not refused - it is simply not extracted, which
#: is the correct default: the contract is "here is what we understand", not "here is
#: everything, hope for the best".
STATISTIC_FIELDS = {
    "goals": "goals",
    "goal": "goals",
    "goals scored": "goals_scored",
    "goals conceded": "goals_conceded",
    "scored": "goals_scored",
    "conceded": "goals_conceded",
    "shots": "shots",
    "total shots": "shots",
    "shots on target": "shots_on_target",
    "on target": "shots_on_target",
    "shots on goal": "shots_on_target",
    "corners": "corners",
    "corner kicks": "corners",
    "cards": "cards",
    "yellow cards": "yellow_cards",
    "red cards": "red_cards",
    "possession": "possession",
    "possession %": "possession",
    "xg": "xg",
    "expected goals": "xg",
    "xga": "xga",
    "expected goals against": "xga",
    "fouls": "fouls",
    "offsides": "offsides",
}

#: Column headings that identify a HISTORICAL RESULT. A value under one of these is a fact.
RESULT_HEADINGS = frozenset({
    "result", "results", "score", "final score", "ft", "full time", "full-time",
    "home score", "away score", "match score",
})

#: Column headings that identify a PREDICTION. A value under one of these is an opinion.
PREDICTION_HEADINGS = frozenset({
    "prediction", "predicted score", "forecast", "forecast score", "tip", "tips",
    "expert tip", "advice", "our prediction", "predicted result",
})

#: Fields that name a forecast. `canonical.is_forecast_field` is the authority; this set
#: exists so the refusal can be *reported* by name rather than only blocked.
FORECAST_LABELS = (
    "prediction", "predicted score", "forecast", "tip", "advice", "1x2", "1 x 2",
    "probability", "probabilities", "chance", "confidence", "btts prediction",
    "over/under prediction", "correct score prediction", "winner", "value bet", "odds",
)


def _classify_heading(heading):
    """Is this column of numbers a RESULT, a PREDICTION, or unclear?

    Returns "result", "prediction" or "ambiguous".

    This function exists because a predicted scoreline and a historical result are
    **indistinguishable by shape**: both are "2-1". Only the heading separates them, so a
    parser that keys on the value trains on other people's forecasts whenever the heading is
    missing. Given an unclear heading the answer is "ambiguous", and an ambiguous column is
    refused - not guessed at. A missing statistic costs one data point; a misread prediction
    corrupts the model in a way no test will notice, because the number looks plausible.
    """
    text = (heading or "").strip().lower()
    if not text:
        return "ambiguous"
    if text in PREDICTION_HEADINGS:
        return "prediction"
    if text in RESULT_HEADINGS:
        return "result"
    if looks_like_forecast(text):
        return "prediction"
    return "ambiguous"


def looks_like_forecast(label):
    """Should this column/label be refused as a forecast?

    Delegates to `canonical.is_forecast_field` so there is ONE vocabulary in the system.
    A second list here would drift, and the drift would be silent - one module refusing a
    field the other accepts.
    """
    return canonical.is_forecast_field(label)


# ---------------------------------------------------------------------------
# Result of an extraction
# ---------------------------------------------------------------------------

@dataclass
class Extraction:
    """What came out of one page, and what was refused.

    `refused` is not diagnostic decoration. A caller needs to know that fourteen columns
    were dropped, because a page that is 90% forecast and 10% statistics should not be
    treated the same as a page that is all statistics with two tips in a sidebar.
    """

    source: str
    statistics: list = field(default_factory=list)
    refused: list = field(default_factory=list)
    #: Columns whose numbers might be results and might be forecasts. Recorded separately
    #: from `refused` because the two need different human responses: a refused forecast is
    #: working as intended, an ambiguous column means the parser has met markup it was not
    #: written for.
    ambiguous: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    ok: bool = True
    reason: str = ""

    @property
    def usable(self):
        return self.ok and bool(self.statistics)

    def summary(self):
        parts = [f"{len(self.statistics)} statistic(s)",
                 f"{len(self.refused)} forecast field(s) refused"]
        if self.ambiguous:
            parts.append(f"{len(self.ambiguous)} ambiguous column(s) skipped")
        return ", ".join(parts)


# ---------------------------------------------------------------------------
# Parsing helpers - deliberately tolerant of the two representations that appear in the
# wild: a plain table, and definition-list style "Shots on target: 5" text.
# ---------------------------------------------------------------------------

_CELL_RE = re.compile(r"<t[dh][^>]*>(.*?)</t[dh]>", re.IGNORECASE | re.DOTALL)
_ROW_RE = re.compile(r"<tr[^>]*>(.*?)</tr>", re.IGNORECASE | re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _text(html):
    """Visible text of a fragment, with entities collapsed and whitespace normalised."""
    cleaned = _TAG_RE.sub(" ", html or "")
    cleaned = (cleaned.replace("&nbsp;", " ").replace("&amp;", "&")
               .replace("&lt;", "<").replace("&gt;", ">").replace("&#37;", "%"))
    return " ".join(cleaned.split())


def _number(text):
    """First number in a string, or None. '54%' -> 54.0, '-' -> None."""
    match = _NUMBER_RE.search(text or "")
    if not match:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def _rows(html):
    """Every table row's cells as plain text."""
    out = []
    for row_html in _ROW_RE.findall(html or ""):
        cells = [_text(c) for c in _CELL_RE.findall(row_html)]
        if cells:
            out.append(cells)
    return out


# ---------------------------------------------------------------------------
# The adapter
# ---------------------------------------------------------------------------

class StatisticalSource:
    """Base class. A source supplies statistics; it never supplies a prediction."""

    name = ""
    #: Documented access policy. `True` only when the source's terms and robots policy have
    #: been checked and permit automated reading. Defaults to False, so a new adapter is
    #: refused rather than silently enabled - the safe direction for a default to fail in.
    access_checked = False
    access_permitted = False

    def may_fetch(self):
        """May this source be fetched at all?

        Returns (bool, reason). Refusing is the default. A source added without an explicit
        access decision does not get fetched "just to see", because that is how a project
        ends up scraping something it was never allowed to.
        """
        if not self.access_checked:
            return False, ("access policy for {} has not been established; refusing to "
                           "fetch until terms and robots have been checked".format(self.name))
        if not self.access_permitted:
            return False, ("{} does not permit automated reading under its current terms"
                           .format(self.name))
        return True, ""

    def parse(self, html, **context):
        raise NotImplementedError


class ForebetAdapter(StatisticalSource):
    """Forebet: statistics only.

    Forebet's pages carry results and form alongside explicit predictions - a predicted
    scoreline, 1X2 tips, BTTS and over/under calls, and probability percentages. Every one
    of those is refused here.

    The critical confusion this guards against: **a predicted scoreline and a historical
    result look identical in markup.** Both are "2-1". The difference is the column heading,
    and a parser that keys on the shape of the value rather than the heading would quietly
    train the model on other people's forecasts. That is why `parse()` refuses a whole block
    when it cannot establish whether the heading is a result or a prediction, instead of
    guessing - see `_classify_heading`.
    """

    name = "forebet"
    #: Not checked: this environment cannot reach the site. Recorded as False so `may_fetch`
    #: refuses, which is the honest state and the safe default.
    access_checked = False
    access_permitted = False

    BASE = "https://www.forebet.com"

    def parse(self, html, fixture_id=None, team_id=None, competition=None, season=None,
              retrieval_timestamp=None):
        """Extract statistics from a captured page. Returns an `Extraction`."""
        result = Extraction(source=self.name)
        if not html or not html.strip():
            result.ok = False
            result.reason = "empty page"
            return result

        rows = _rows(html)
        if not rows:
            result.warnings.append("no table rows found; the page layout may have changed "
                                   "(this parser has never run against a live page)")
            result.ok = False
            result.reason = "no parseable table structure"
            return result

        for cells in rows:
            label = cells[0].strip()
            if not label:
                continue

            if looks_like_forecast(label):
                # Refused, and recorded. Not silently skipped: a caller reading
                # `extraction.refused` learns that this source's page is partly opinion,
                # which is worth knowing before trusting its statistics.
                result.refused.append(label)
                continue

            # A score-shaped value under an unclear heading is the dangerous case: it may be
            # a result or it may be somebody's forecast, and the two are the same three
            # characters. Refuse it, and say which column was unclear so a human can look.
            values_here = [_number(c) for c in cells[1:]]
            values_here = [v for v in values_here if v is not None]
            if values_here and all(float(v).is_integer() and 0 <= v <= 12
                                   for v in values_here):
                heading_verdict = _classify_heading(label)
                if heading_verdict == "prediction":
                    result.refused.append(label)
                    continue
                if heading_verdict == "ambiguous" and self._looks_like_score(cells[1:]):
                    result.ambiguous.append(label)
                    continue

            field_name = STATISTIC_FIELDS.get(label.lower())
            if field_name is None:
                continue                      # not a statistic we understand; ignore

            values = [_number(c) for c in cells[1:]]
            values = [v for v in values if v is not None]
            if not values:
                result.warnings.append(f"row '{label}' carried no number")
                continue

            # A row with two numbers is home/away for one match; one number is an average.
            sides = (("home", values[0]), ("away", values[1])) if len(values) >= 2 \
                else (("home", values[0]),)
            for side, value in sides:
                record = self._record(field_name, value, side, fixture_id, team_id,
                                      competition, season, retrieval_timestamp)
                if record is None:
                    result.warnings.append(
                        f"'{label}' value {value} was rejected by the data contract")
                    continue
                result.statistics.append(record)

        if not result.statistics:
            result.ok = False
            result.reason = ("nothing extractable: every recognised field was refused or "
                             "empty")
        return result

    @staticmethod
    def _looks_like_score(cells):
        """Do these cells hold a scoreline ('2-1'), as opposed to an average ('1.9')?"""
        for cell in cells:
            if re.search(r"\d+\s*[-:]\s*\d+", cell or ""):
                return True
        return False

    def _record(self, name, value, side, fixture_id, team_id, competition, season,
                retrieval_timestamp):
        """Validate one extracted number through the canonical contract.

        The contract is applied here rather than at storage so a malformed extraction is
        caught while the source is still identifiable - a 0.54 possession from this parser
        is a different problem from one arriving via API-Football.
        """
        payload = {
            "team_id": team_id if team_id is not None else 0,
            "competition_id": competition,
            "season": season,
            "statistic_name": name,
            "statistic_value": value,
            "sample_size": None,
            "source": self.name,
            "source_timestamp": None,
            "retrieval_timestamp": retrieval_timestamp,
            "state": data_schema.OBSERVED,
        }
        ok, model = data_schema.validate_team_stat(payload)
        if not ok:
            return None
        record = model.model_dump()
        # Side and fixture are extraction CONTEXT, not part of the statistical record: a
        # team's goals-per-game does not have a venue, a team's home goals-per-game does. They
        # are carried alongside so the caller can attribute the number, and kept under one
        # key so the record itself still validates against the contract unchanged.
        record["context"] = {"home_or_away": side, "fixture_id": fixture_id}
        return record


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

#: Every source the system knows about. Adding one here does NOT enable it: `may_fetch()`
#: must also pass, and that defaults to refusing.
SOURCES = {
    "forebet": ForebetAdapter,
}


def get_source(name):
    cls = SOURCES.get(name)
    return cls() if cls else None


def fetchable_sources():
    """Names of sources that may currently be fetched. Expected to be empty."""
    out = []
    for name, cls in SOURCES.items():
        allowed, _reason = cls().may_fetch()
        if allowed:
            out.append(name)
    return out


def spec():
    """The extraction contract, as data."""
    return {
        "sources": sorted(SOURCES),
        "fetchable": fetchable_sources(),
        "statistic_fields": sorted(set(STATISTIC_FIELDS.values())),
        "policy": ("statistics only; every forecast-shaped field is refused and recorded"),
        "default_access": "refused until terms and robots are checked",
        "verified_against": "captured fixtures only - never a live page",
    }
