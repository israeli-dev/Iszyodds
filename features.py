"""
features.py - deterministic feature engineering.
================================================

WHY THIS FILE EXISTS
--------------------
A prediction is only as honest as the inputs it was computed from. This module turns
stored fixtures and statistics into the numbers the model consumes, and it has exactly one
rule about honesty:

    A MISSING VALUE STAYS NULL. IT IS NEVER REPLACED BY ZERO, BY ONE, OR BY A GUESS.

That matters more than it sounds. "0 shots on target" is a real, meaningful observation
about a team. "We do not have their shots on target" is a completely different statement,
and feeding it in as 0 would make a good attacking side look toothless. Every aggregate
here therefore ALSO reports how many observations it was computed from, so a caller can
tell "average of 5 games" from "average of 1 game".

WHAT IT CALCULATES
------------------
Per team, per venue (home games only for the home side, away games only for the away side,
because a team is not the same team on the road):

    form        points per game, win %, clean-sheet %, failed-to-score %
    attack      goals scored, shots, shots on target, conversion rate
    defence     goals conceded, shots conceded, shots on target conceded
    discipline  corners, cards (when the provider published them)

Plus league baselines (average goals per match in that competition), which the Poisson
model needs to know what "normal" looks like for La Liga versus the Premier League.

ANTI-LEAKAGE
------------
Every window is bounded by `before` (the kickoff being predicted) and the cutoff is applied
inside canonical.team_recent()'s SQL - not here, where it could be forgotten. The match
being predicted is excluded explicitly by id.
"""

from __future__ import annotations

import math
import statistics
from datetime import datetime

import canonical

# The windows the spec asks for. A window is only computed when enough matches exist.
SUPPORTED_WINDOWS = (5, 6, 10, 15)
DEFAULT_WINDOW = 5

# Recency weighting: the most recent match counts most. A simple linear decay (1.0, 0.8,
# 0.6...) is used rather than half-life decay, because it is easy to explain and to test.
RECENCY_MIN_WEIGHT = 0.4


def _weighted_mean(values, weights):
    """Weighted mean that IGNORES missing values entirely (returns None if none remain).

    This is the function that enforces the missing-data rule. `None` entries are dropped
    before dividing, and if nothing is left the answer is None - never 0.
    """
    pairs = [(v, w) for v, w in zip(values, weights) if v is not None]
    if not pairs:
        return None
    total_w = sum(w for _v, w in pairs)
    if total_w <= 0:
        return None
    return sum(v * w for v, w in pairs) / total_w


def _weights(n):
    """Linear recency weights for n observations, newest first."""
    if n <= 1:
        return [1.0] * n
    step = (1.0 - RECENCY_MIN_WEIGHT) / (n - 1)
    return [1.0 - step * i for i in range(n)]


def _rate(numerator, denominator):
    """numerator/denominator, or None when that would divide by zero.

    Returning None (rather than 0) keeps "no data" distinguishable from "measured zero".
    """
    if numerator is None or not denominator:
        return None
    return numerator / denominator


def _pct(numerator, denominator):
    r = _rate(numerator, denominator)
    return None if r is None else r * 100.0


# ---------- one match, one team ----------

def match_record(fixture, team_id, stats_by_side=None):
    """Extract one team's contribution from one finished fixture.

    Returns a dict of raw per-match numbers (None where unpublished). `stats_by_side` is
    optional: results work without statistics, which is what lets the app still compute
    form (goals/results) when a provider has no shot data for an older match.
    """
    is_home = fixture.get("home_team_id") == team_id
    gf = fixture.get("home_goals") if is_home else fixture.get("away_goals")
    ga = fixture.get("away_goals") if is_home else fixture.get("home_goals")
    if gf is None or ga is None:
        return None                      # not a scoreable match

    side = "home" if is_home else "away"
    stats = (stats_by_side or {}).get(side) or {}
    opp_stats = (stats_by_side or {}).get("away" if is_home else "home") or {}

    return {
        "fixture_id": fixture.get("provider_fixture_id"),
        "kickoff_utc": fixture.get("kickoff_utc"),
        "venue": side,
        "goals_for": gf,
        "goals_against": ga,
        "points": 3 if gf > ga else (1 if gf == ga else 0),
        "win": gf > ga,
        "draw": gf == ga,
        "loss": gf < ga,
        "clean_sheet": ga == 0,
        "failed_to_score": gf == 0,
        # ---- attacking detail (None when the provider published nothing) ----
        "shots": stats.get("shots_total"),
        "shots_on_target": stats.get("shots_on_target"),
        "possession": stats.get("possession"),
        "corners": stats.get("corners"),
        # ---- what the OPPONENT produced against them (defensive view) ----
        "shots_conceded": opp_stats.get("shots_total"),
        "shots_on_target_conceded": opp_stats.get("shots_on_target"),
        "possession_conceded": opp_stats.get("possession"),
        "cards": _sum_optional(stats.get("yellow_cards"), stats.get("red_cards")),
    }


def _sum_optional(*values):
    present = [v for v in values if v is not None]
    return sum(present) if present else None


# ---------- aggregates ----------

def aggregate(records, label=""):
    """Turn a list of match records into the feature block the model consumes.

    Every numeric feature carries its own `n_*` sample count, plus `is_rel*`_available`
    booleans, so downstream code can decide whether a feature is trustworthy instead of
    discovering later that it was built from one match.
    """
    n = len(records)
    if n == 0:
        return {"n": 0, "window": label, "available": False}

    w = _weights(n)
    goals_for = [r["goals_for"] for r in records]
    goals_against = [r["goals_against"] for r in records]
    points = [r["points"] for r in records]
    shots = [r["shots"] for r in records]
    sot = [r["shots_on_target"] for r in records]
    shots_conceded = [r["shots_conceded"] for r in records]
    sot_conceded = [r["shots_on_target_conceded"] for r in records]
    possession = [r["possession"] for r in records]
    corners = [r["corners"] for r in records]

    # A metric's own sample count - not the window size. Without this, "shots per game"
    # computed from 2 of 5 matches would be presented as if it covered the whole window.
    def count(values):
        return sum(1 for v in values if v is not None)

    total_goals = sum(goals_for)
    total_shots = sum(v for v in shots if v is not None) if count(shots) else None
    total_sot = sum(v for v in sot if v is not None) if count(sot) else None

    return {
        "n": n,
        "window": label,
        "available": True,

        # ---- results (always available: a finished match has a score) ----
        "points_per_game": round(sum(points) / n, 3),
        "win_pct": round(100.0 * sum(1 for r in records if r["win"]) / n, 1),
        "draw_pct": round(100.0 * sum(1 for r in records if r["draw"]) / n, 1),
        "loss_pct": round(100.0 * sum(1 for r in records if r["loss"]) / n, 1),
        "clean_sheet_pct": round(100.0 * sum(1 for r in records if r["clean_sheet"]) / n, 1),
        "failed_to_score_pct": round(100.0 * sum(1 for r in records if r["failed_to_score"]) / n, 1),

        # ---- goals (recency-weighted, so recent form matters more) ----
        "goals_for_per_game": round(_weighted_mean(goals_for, w), 3),
        "goals_against_per_game": round(_weighted_mean(goals_against, w), 3),

        # ---- attacking detail ----
        "shots_per_game": _rounded(_weighted_mean(shots, w)),
        "shots_on_target_per_game": _rounded(_weighted_mean(sot, w)),
        "possession_avg": _rounded(_weighted_mean(possession, w)),
        "corners_per_game": _rounded(_weighted_mean(corners, w)),
        # Conversion rates need BOTH totals present, and a non-zero denominator.
        "goals_per_shot": _rounded(_rate(total_goals, total_shots)),
        "goals_per_shot_on_target": _rounded(_rate(total_goals, total_sot)),
        "conversion_pct": _rounded(_pct(total_goals, total_shots)),

        # ---- defensive detail (what opponents did) ----
        "shots_conceded_per_game": _rounded(_weighted_mean(shots_conceded, w)),
        "shots_on_target_conceded_per_game": _rounded(_weighted_mean(sot_conceded, w)),

        # ---- sample sizes per metric group ----
        "n_shots": count(shots),
        "n_sot": count(sot),
        "n_shots_conceded": count(shots_conceded),
        "n_possession": count(possession),
        "n_corners": count(corners),

        # ---- explicit availability flags ----
        "has_shots": count(shots) > 0,
        "has_sot": count(sot) > 0,
        "has_possession": count(possession) > 0,
        "has_defensive_detail": count(shots_conceded) > 0,
    }


def _rounded(value):
    return None if value is None else round(value, 3)


def form_string(records, n=5):
    """A readable W/D/L run, newest first - the thing a human expects to see."""
    seq = []
    for r in records[:n]:
        seq.append("W" if r["win"] else ("D" if r["draw"] else "L"))
    return "".join(seq) if seq else None


# ---------- the two-team feature set ----------

def team_features(team_id, venue, before, window=DEFAULT_WINDOW, league_id=None,
                  exclude_fixture=None, db_path=None, with_stats=True):
    """Features for one team in one venue, as of `before` (exclusive).

    `window` may be any of SUPPORTED_WINDOWS. The function returns what the data supports:
    asking for 15 when only 6 matches exist gives `n=6` and a note, rather than pretending
    the window was full or padding it with invented matches.
    """
    if window not in SUPPORTED_WINDOWS:
        raise ValueError(f"window must be one of {SUPPORTED_WINDOWS}, got {window!r}")

    fixtures = canonical.team_recent(
        team_id, before, limit=window, venue=venue, league_id=league_id,
        exclude_fixture=exclude_fixture, db_path=db_path,
    )
    records = []
    for fx in fixtures:
        stats = canonical.stats_for(fx["provider_fixture_id"], db_path=db_path) if with_stats else {}
        rec = match_record(fx, team_id, stats)
        if rec:
            records.append(rec)

    block = aggregate(records, label=f"last_{window}_{venue}")
    block.update({
        "team_id": team_id,
        "venue": venue,
        "requested_window": window,
        "form": form_string(records, n=5),
        "matches": [{"fixture_id": r["fixture_id"], "date": (r["kickoff_utc"] or "")[:10],
                     "score": f"{r['goals_for']}-{r['goals_against']}"} for r in records],
        # Minimum sample the Poisson model will accept. Below this we still return the
        # numbers (they are real), but mark them insufficient so the caller can say so.
        "sufficient_sample": len(records) >= 3,
        "notes": [] if len(records) >= window else
                 [f"only {len(records)} of {window} requested matches available"],
    })
    return block


def league_baseline(league_id, season, db_path=None, sample_limit=400):
    """Average goals per match in a competition, for the Poisson baseline.

    Returns {"matches": n, "home_goals_avg": x, "away_goals_avg": y} or a dict with
    `available: False` when the sample is too small to mean anything.
    """
    with canonical.connect(db_path) as conn:
        rows = conn.execute(
            "SELECT home_goals, away_goals FROM fixtures "
            "WHERE status='finished' AND league_id=? AND season=? "
            "AND home_goals IS NOT NULL AND away_goals IS NOT NULL "
            "ORDER BY kickoff_utc DESC LIMIT ?",
            (int(league_id) if league_id is not None else None,
             int(season) if season is not None else None, int(sample_limit)),
        ).fetchall()

    if not rows:
        return {"available": False, "matches": 0, "reason": "no finished matches stored"}

    home = [r["home_goals"] for r in rows]
    away = [r["away_goals"] for r in rows]
    n = len(rows)
    if n < 20:
        return {"available": False, "matches": n,
                "reason": f"only {n} matches in the sample (need 20)"}

    return {
        "available": True,
        "matches": n,
        "home_goals_avg": round(statistics.fmean(home), 3),
        "away_goals_avg": round(statistics.fmean(away), 3),
        "total_goals_avg": round(statistics.fmean([h + a for h, a in zip(home, away)]), 3),
    }


def elo_ratings_for(fixture, db_path=None, limit=4000):
    """Elo ratings for the two teams, built only from matches before this kickoff.

    The cutoff is applied in SQL, exactly like team_recent(), because an Elo rating computed
    from a later match would be a prediction from the future - the one error in this codebase
    that produces no exception and no wrong-looking number, just a quietly excellent backtest.

    Only the two teams' ratings are needed, but they must come from the same rating pool to be
    comparable, so the whole history is walked and just the pair returned. The rating maths
    itself lives in models.build_elo_ratings and is NOT repeated here: two copies of a rating
    formula drift apart, and the drift would show up as the models "disagreeing" when in fact
    the disagreement was manufactured by the duplication.

    Returns {} when there is no history, which makes the Elo model abstain rather than
    assume an average rating for a newcomer.
    """
    home_id, away_id = fixture.get("home_team_id"), fixture.get("away_team_id")
    if home_id is None or away_id is None or not fixture.get("kickoff_utc"):
        return {}

    with canonical.connect(db_path) as conn:
        rows = conn.execute(
            "SELECT home_team_id, away_team_id, home_goals, away_goals, kickoff_utc "
            "FROM fixtures WHERE status='finished' AND kickoff_utc < ? "
            "AND home_goals IS NOT NULL AND away_goals IS NOT NULL "
            "ORDER BY kickoff_utc ASC LIMIT ?",
            (str(fixture["kickoff_utc"])[:10], int(limit)),
        ).fetchall()

    if not rows:
        return {}

    import models as _models     # lazy: models imports predictor, and eager import cycles
    ratings = _models.build_elo_ratings([dict(r) for r in rows])
    if ratings.get(home_id) is None or ratings.get(away_id) is None:
        return {}
    return {int(home_id): ratings[home_id], int(away_id): ratings[away_id]}


def build_feature_set(fixture, window=DEFAULT_WINDOW, db_path=None):
    """Everything the predictor needs for ONE fixture, or a reason it cannot be built.

    Returns (features, reason). A missing side is reported as missing - the caller decides
    what to do about it, and the ONE thing it may never do is invent the other side.
    """
    if not fixture.get("kickoff_utc"):
        return None, "fixture has no kickoff time"
    if fixture.get("status") == "postponed":
        return None, "fixture is postponed - no pre-match prediction is valid"
    if fixture.get("status") == "cancelled":
        return None, "fixture is cancelled"

    before = fixture["kickoff_utc"]
    home = team_features(fixture["home_team_id"], "home", before, window=window,
                         league_id=fixture.get("league_id"),
                         exclude_fixture=fixture.get("provider_fixture_id"), db_path=db_path)
    away = team_features(fixture["away_team_id"], "away", before, window=window,
                         league_id=fixture.get("league_id"),
                         exclude_fixture=fixture.get("provider_fixture_id"), db_path=db_path)
    baseline = league_baseline(fixture.get("league_id"), fixture.get("season"), db_path=db_path)

    features = {
        "fixture_id": fixture.get("provider_fixture_id"),
        "league_id": fixture.get("league_id"),
        "season": fixture.get("season"),
        "kickoff_utc": before,
        "home": home,
        "away": away,
        "league_baseline": baseline,
        "window": window,
        "as_of": datetime.now().isoformat(timespec="seconds"),
        # The two team ids are carried explicitly so models that work on identity rather
        # than statistics (Elo) can find their ratings without re-parsing the fixture.
        "home_team_id": fixture.get("home_team_id"),
        "away_team_id": fixture.get("away_team_id"),
        "elo": elo_ratings_for(fixture, db_path=db_path),
    }

    # ---- completeness, stated once and used everywhere ----
    missing = []
    if not home.get("available"):
        missing.append(f"{fixture.get('home_team') or 'home team'}: no qualifying matches")
    if not away.get("available"):
        missing.append(f"{fixture.get('away_team') or 'away team'}: no qualifying matches")
    if not baseline.get("available"):
        missing.append("league baseline too small")
    features["missing"] = missing
    features["complete"] = not missing
    return features, ("" if not missing else "; ".join(missing))
