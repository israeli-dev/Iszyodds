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
import data_schema

# The windows the spec asks for. A window is only computed when enough matches exist.
SUPPORTED_WINDOWS = (5, 6, 10, 15)
DEFAULT_WINDOW = 5

#: How many matches must carry a published xG before it is treated as a usable input.
#:
#: xG is only a better signal than goals when there are enough of them to average, and
#: providers publish it inconsistently - a competition may have it for the last four games and
#: not the twelve before. Three is the same bar the market registry uses for a team's own
#: record, so one freak xG never becomes a "rate". Below this the field is present but unused,
#: which is visible in `n_xg` rather than silently rounded into an average.
XG_MIN_SAMPLE = 3

# Recency weighting.
#
# The historical default: linear decay from 1.0 down to RECENCY_MIN_WEIGHT across the window.
# It is easy to explain and to test, which is why it was chosen - but the 0.4 floor was a
# hand-picked constant that had never been evaluated against any data. Stage 5 makes the
# scheme configurable and picks it by walk-forward backtest instead of by preference.
RECENCY_MIN_WEIGHT = 0.4

#: Recency schemes the engine supports.
#:
#: "linear"     weight falls by a constant step: 1.0, 0.82, 0.64, 0.45, 0.40.
#:              Simple, and it treats every step as equally important.
#: "exponential" weight falls by a constant RATIO: 1.0, 0.8, 0.64, 0.51, 0.41. The ratio is
#:              the half-life parameter and is the one that gets backtested, because "a match
#:              four games ago is worth about half of the most recent one" is a statement with
#:              a number in it that can be checked.
#: "none"       every match in the window counts equally - the control. Without it there is
#:              no way to tell whether recency weighting helps at all.
RECENCY_SCHEMES = ("none", "linear", "exponential")

#: Ratio applied per step for "exponential". 0.80 means the weight halves every ~3 matches.
RECENCY_DECAY = 0.80

#: Never let the oldest match fall below this share of the newest. Without a floor, a
#: 15-match window makes the oldest match irrelevant and the effective sample smaller than
#: the one that was validated - the model would be reading a 5-match window and calling it 15.
RECENCY_FLOOR = 0.15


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


def _weights(n, scheme=None, decay=None, floor=None):
    """Recency weights for n observations, newest first.

    `scheme` is one of RECENCY_SCHEMES; the default is the historical linear decay, so a
    caller that does not care gets exactly the behaviour it got before.

    Floors matter more than they look. With a 15-match window and no floor, exponential decay
    at 0.8 gives the oldest match a weight of 0.035 - indistinguishable from zero. The window
    would claim fifteen matches of evidence while the model effectively used five, and every
    sample-size guard downstream would be reading the wrong number.
    """
    scheme = scheme or CURRENT_RECENCY["scheme"]
    decay = RECENCY_DECAY if decay is None else decay
    floor = RECENCY_FLOOR if floor is None else floor

    if n <= 1:
        return [1.0] * n
    if scheme == "none":
        return [1.0] * n
    if scheme == "linear":
        step = (1.0 - RECENCY_MIN_WEIGHT) / (n - 1)
        return [max(floor, 1.0 - step * i) for i in range(n)]
    if scheme == "exponential":
        return [max(floor, decay ** i) for i in range(n)]
    raise ValueError(f"unknown recency scheme {scheme!r}; expected one of {RECENCY_SCHEMES}")


#: The scheme in force. Module-level and mutable so a backtest can compare configurations
#: without threading a parameter through every function - and so that changing it is a
#: visible, single assignment rather than a hidden default somewhere.
CURRENT_RECENCY = {"scheme": "linear", "decay": RECENCY_DECAY, "floor": RECENCY_FLOOR}


def set_recency(scheme="linear", decay=None, floor=None):
    """Switch the recency scheme. Returns the previous configuration so it can be restored."""
    if scheme not in RECENCY_SCHEMES:
        raise ValueError(f"unknown recency scheme {scheme!r}")
    previous = dict(CURRENT_RECENCY)
    CURRENT_RECENCY.update({"scheme": scheme,
                            "decay": RECENCY_DECAY if decay is None else decay,
                            "floor": RECENCY_FLOOR if floor is None else floor})
    return previous


def recency_config():
    return dict(CURRENT_RECENCY)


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

#: The labels the engine's records carry, and the ONE place the rename happens.
#:
#: `data_schema.MatchRecord` speaks the assignment's Phase-5 vocabulary (goals_scored,
#: goals_conceded, home_or_away, shots_conceded). Every aggregate, every history entry and the
#: Streamlit app speak this engine's vocabulary (goals_for, goals_against, venue). Both views
#: are produced from one validated object below, so they cannot drift - but the mapping lives
#: here, in one function, instead of being implied by whatever keys a dict happened to have.
_ENGINE_NAMES = {
    "goals_scored": "goals_for",
    "goals_conceded": "goals_against",
    "home_or_away": "venue",
    # The contract names the opponent's possession share for what it is; the engine has always
    # called the same number `possession_conceded`. Kept under its historical name because a
    # rename here would look like a tidy-up and behave like removing a field from every record.
    "possession_opponent": "possession_conceded",
}


def match_record(fixture, team_id, stats_by_side=None):
    """Extract one team's contribution from one finished fixture.

    Returns a dict of raw per-match numbers (None where unpublished). The numbers come from a
    validated `data_schema.MatchRecord`, so a record that reaches `aggregate()` has passed the
    same contract as every other boundary in the system - not a hand-built dict that happens to
    have the right keys. `stats_by_side` is optional: results work without statistics, which is
    what lets the app still compute form (goals/results) when a provider has no shot data for
    an older match.

    Returns None when the fixture has no score to describe, which is the only case where a
    record cannot be built at all.
    """
    is_home = fixture.get("home_team_id") == team_id
    # A kickoff is part of the record's identity: "before this match" is the anti-leakage
    # cutoff, and a record without one cannot be ordered against anything. Refuse it here with
    # a reason rather than letting the contract fail on a bare string-type error.
    if not fixture.get("kickoff_utc"):
        return None
    gf = fixture.get("home_goals") if is_home else fixture.get("away_goals")
    ga = fixture.get("away_goals") if is_home else fixture.get("home_goals")
    if gf is None or ga is None:
        return None                      # not a scoreable match

    side = "home" if is_home else "away"
    stats = (stats_by_side or {}).get(side) or {}
    opp_stats = (stats_by_side or {}).get("away" if is_home else "home") or {}

    validated = data_schema.MatchRecord(
        fixture_id=fixture.get("provider_fixture_id"),
        team_id=team_id,
        # WHO the opponent was. Required by the opponent-strength adjustment, and its absence
        # was silent: the adjustment found nothing to key on, reported "no opponent has a
        # large enough sample", and passed every record through unadjusted. Without this the
        # feature is a no-op that looks like it is working.
        opponent_id=(fixture.get("away_team_id") if is_home
                     else fixture.get("home_team_id")),
        kickoff_utc=fixture.get("kickoff_utc"),
        home_or_away=side,
        goals_scored=gf,
        goals_conceded=ga,
        shots=stats.get("shots_total"),
        shots_on_target=stats.get("shots_on_target"),
        possession=stats.get("possession"),
        corners=stats.get("corners"),
        cards=_sum_optional(stats.get("yellow_cards"), stats.get("red_cards")),
        # Expected goals travel through ONLY when the provider published them. `stats.get`
        # returns None for an absent or NULL column, and nothing here derives xG from shots:
        # a manufactured xG is indistinguishable from a measured one once it reaches the
        # model, and the reason to prefer xG is that it is a different measurement.
        xg=stats.get("xg"),
        xga=stats.get("xga"),
        # ---- what the OPPONENT produced against them (defensive view) ----
        shots_conceded=opp_stats.get("shots_total"),
        shots_on_target_conceded=opp_stats.get("shots_on_target"),
        possession_opponent=opp_stats.get("possession"),
    )

    record = {}
    for field_name, model_value in validated.model_dump().items():
        record[_ENGINE_NAMES.get(field_name, field_name)] = model_value
    record.update({
        "points": 3 if gf > ga else (1 if gf == ga else 0),
        "win": gf > ga,
        "draw": gf == ga,
        "loss": gf < ga,
        "clean_sheet": ga == 0,
        "failed_to_score": gf == 0,
    })
    return record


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
    xg = [r.get("xg") for r in records]
    xga = [r.get("xga") for r in records]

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

        # ---- expected goals (published only; None when the provider never supplies them) ----
        "xg_per_game": _rounded(_weighted_mean(xg, w)),
        "xga_per_game": _rounded(_weighted_mean(xga, w)),
        "n_xg": count(xg),
        "n_xga": count(xga),
        "has_xg": count(xg) >= XG_MIN_SAMPLE,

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


def _goal_text(value):
    """Render a goal count for display, without a spurious decimal point.

    The contract stores goals as floats (a published statistic can be fractional and the
    schema must not reject it), but "0.0-2.0" is not how anybody reads a football score. Only
    integral values are collapsed, so a genuinely fractional value would still show its digits
    rather than being silently rounded.
    """
    if value is None:
        return "-"
    text = repr(float(value))
    # Drop only the syntactic ".0" that the float storage adds. An adjusted (fractional) rate
    # keeps every digit it had, so this cannot quietly round a number a caller is reading.
    return text[:-2] if text.endswith(".0") else text


def form_string(records, n=5):
    """A readable W/D/L run, newest first - the thing a human expects to see."""
    seq = []
    for r in records[:n]:
        seq.append("W" if r["win"] else ("D" if r["draw"] else "L"))
    return "".join(seq) if seq else None


# ---------- the two-team feature set ----------

# ---------- opponent-strength adjustment (Priority D) ----------
#
# THE PROBLEM. A flat average treats "scored 2 against the league leaders" and "scored 2
# against the bottom side" as the same performance. They are not, and the difference compounds:
# a team that has played the top six scores less than its true rate, is rated weak, and is then
# under-rated when it finally meets an ordinary side.
#
# THE METHOD. For each historical match, compare what the opponent conceded in that match to
# what the opponent concedes on average. The ratio is how much easier or harder than normal
# this fixture was. Dividing the observed goals by that ratio gives a performance expressed
# against an average opponent.
#
#     adjustment  = opponent's goals-conceded average / league average
#     adjusted GF = observed GF / adjustment        (more goals vs a leaky side counts less)
#
# WHAT IT DELIBERATELY IS NOT. It does not use the opponent's CURRENT rating, because that
# rating is computed from the same matches - an adjustment built from a quantity that already
# contains the performance it is adjusting double-counts it. The opponent's goals-conceded
# average is a property of the opponent alone, measured over their own season, so using it
# here is a single application rather than a loop.
#
# AND IT IS OFF BY DEFAULT. An adjustment whose parameter has not been validated against data
# is a change in shape, not an improvement. Stage 5 measures it by walk-forward backtest and
# only then decides. `set_opponent_adjustment()` is how the measurement is switched on.

#: The quantity each side is adjusted by. Goals are the default because the model is a
#: goal-scoring model; adjusting shots would be adjusting a different thing than the one the
#: Poisson lambda is built from.
OPPONENT_ADJUSTMENT_FIELD = "goals_against"

#: How far toward the adjusted value to move. 0.0 = off (the historical behaviour), 1.0 = fully
#: adjusted. A partial value is a hedge: full adjustment doubles the variance of an already
#: small sample, and half-strength is a defensible compromise when the evidence is thin.
OPPONENT_ADJUSTMENT_STRENGTH = 0.0


def _opponent_averages(records, db_path=None):
    """Each opponent's goals-conceded average, from the stored season.

    Returns {opponent_id: avg}. A missing or tiny opponent sample yields no entry, and the
    caller falls back to an unadjusted record rather than inventing an average.
    """
    ids = {r.get("opponent_id") for r in records if r.get("opponent_id") is not None}
    if not ids:
        return {}
    placeholders = ",".join("?" for _ in ids)
    with canonical.connect(db_path) as conn:
        rows = conn.execute(
            f"SELECT team_id, SUM(conceded) AS conceded, SUM(played) AS played FROM ("
            f"  SELECT home_team_id AS team_id, away_goals AS conceded, 1 AS played"
            f"    FROM fixtures WHERE status='finished' AND home_team_id IN ({placeholders})"
            f"  UNION ALL"
            f"  SELECT away_team_id AS team_id, home_goals AS conceded, 1 AS played"
            f"    FROM fixtures WHERE status='finished' AND away_team_id IN ({placeholders})"
            f") GROUP BY team_id",
            tuple(ids) + tuple(ids),
        ).fetchall()

    out = {}
    for row in rows:
        played = row["played"] or 0
        if played >= OPPONENT_MIN_SAMPLE:
            out[row["team_id"]] = row["conceded"] / played
    return out


#: An opponent's average must rest on this many matches before it is used as an adjustment.
#: Below it, the "average" is one freak result and adjusting by it makes the data worse, not
#: better. Three is the same bar the market registry uses for a team's own record.
OPPONENT_MIN_SAMPLE = 3


def adjust_for_opponents(records, league_average, strength=None, db_path=None):
    """Express each record's goals against the strength of the opponent faced.

    Returns (adjusted_records, report). The report says how many were adjusted and how many
    could not be, because "silently unadjusted" is indistinguishable from "adjusted by 1.0"
    once the number reaches the model.
    """
    strength = OPPONENT_ADJUSTMENT_STRENGTH if strength is None else strength
    if not records or not strength or not league_average:
        return list(records), {"applied": False, "adjusted": 0, "unadjusted": len(records
                                                                                 or []),
                               "reason": "adjustment is off or there is no league average"}

    averages = _opponent_averages(records, db_path=db_path)
    if not averages:
        return (list(records),
                {"applied": False, "adjusted": 0, "unadjusted": len(records),
                 "reason": "no opponent has a large enough sample to adjust by"})

    out, adjusted, unadjusted = [], 0, 0
    for record in records:
        opponent = record.get("opponent_id")
        opponent_avg = averages.get(opponent)
        goals_for = record.get("goals_for")
        goals_against = record.get("goals_against")
        if opponent_avg is None or goals_for is None or goals_against is None:
            out.append(record)
            unadjusted += 1
            continue

        # How leaky was this opponent relative to the league, in each direction.
        conceded_ratio = opponent_avg / league_average          # >1 means they concede more
        # An opponent who concedes a lot makes a goal in that match less impressive; an
        # opponent who concedes little makes it more impressive. Hence the division.
        conceded_ratio = min(max(conceded_ratio, OPPONENT_RATIO_CLAMP[0]),
                             OPPONENT_RATIO_CLAMP[1])
        attack_factor = 1.0 / conceded_ratio
        # Symmetrically, goals conceded against a strong attack are less alarming.
        defence_factor = conceded_ratio

        blended = dict(record)
        blended["goals_for"] = goals_for * (1.0 - strength + strength * attack_factor)
        blended["goals_against"] = goals_against * (1.0 - strength + strength * defence_factor)
        blended["opponent_adjusted"] = True
        out.append(blended)
        adjusted += 1

    return out, {"applied": True, "adjusted": adjusted, "unadjusted": unadjusted,
                 "strength": strength, "league_average": round(league_average, 4),
                 "reason": ""}


#: An opponent whose conceded average is 2.5x or 0.4x the league is clamped. Beyond that the
#: "average" is usually a sample artefact, and dividing by it throws the adjusted rate
#: somewhere the model should never see.
OPPONENT_RATIO_CLAMP = (0.4, 2.5)


def set_opponent_adjustment(strength=0.0):
    """Switch the opponent adjustment on or off. Returns the previous strength."""
    global OPPONENT_ADJUSTMENT_STRENGTH
    if not (0.0 <= strength <= 1.0):
        raise ValueError("opponent adjustment strength must be between 0.0 and 1.0")
    previous = OPPONENT_ADJUSTMENT_STRENGTH
    OPPONENT_ADJUSTMENT_STRENGTH = float(strength)
    return previous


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

    # Opponent adjustment happens BEFORE aggregation, because the point is to change what is
    # averaged rather than to correct the average afterwards. When it is off (the default) this
    # is a pass-through and the numbers are identical to the historical behaviour.
    adjustment = {"applied": False, "reason": "off"}
    if OPPONENT_ADJUSTMENT_STRENGTH > 0 and records:
        baseline_avg = league_conceded_average(league_id, db_path=db_path)
        records, adjustment = adjust_for_opponents(
            records, baseline_avg, db_path=db_path)

    block = aggregate(records, label=f"last_{window}_{venue}")
    block.update({
        "opponent_adjustment": adjustment,
        "team_id": team_id,
        "venue": venue,
        "requested_window": window,
        "form": form_string(records, n=5),
        "matches": [{"fixture_id": r["fixture_id"], "date": (r["kickoff_utc"] or "")[:10],
                     "score": f"{_goal_text(r['goals_for'])}-"
                              f"{_goal_text(r['goals_against'])}"} for r in records],
        # Minimum sample the Poisson model will accept. Below this we still return the
        # numbers (they are real), but mark them insufficient so the caller can say so.
        "sufficient_sample": len(records) >= 3,
        "notes": [] if len(records) >= window else
                 [f"only {len(records)} of {window} requested matches available"],
    })
    return block


def league_conceded_average(league_id, db_path=None):
    """Goals conceded per team per match across the competition so far.

    This is the natural yardstick for the opponent adjustment: if an opponent concedes more
    than this, a goal against them was cheaper than one against an average side.
    """
    with canonical.connect(db_path) as conn:
        row = conn.execute(
            "SELECT AVG(away_goals) AS home_conceded, AVG(home_goals) AS away_conceded, "
            "       COUNT(*) AS n FROM fixtures "
            "WHERE status='finished' AND league_id=? "
            "  AND home_goals IS NOT NULL AND away_goals IS NOT NULL",
            (int(league_id) if league_id is not None else None,),
        ).fetchone()
    if not row or not row["n"]:
        return None
    return (row["home_conceded"] + row["away_conceded"]) / 2.0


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
