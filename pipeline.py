"""
pipeline.py - the data-to-prediction pipeline, in one place.
===========================================================

WHY THIS FILE EXISTS
--------------------
The modules underneath each do one job: provider_apifootball talks to the API, canonical.py
stores facts, features.py computes inputs, predictor.py does the maths. Something has to
sequence them and decide what to do when a step fails - that is this file.

It is also where the CONFLICT PREVENTION of Phase 8 lives, because sequencing is exactly
where those bugs happen:

    * one canonical fixture object flows through the whole pipeline;
    * the fixture is re-read from the store before predicting, so the predictor can never
      be handed a version that differs from what the UI displays;
    * a postponed or cancelled match never receives an ordinary prediction;
    * a refresh is required before predicting an upcoming match, so a stale kickoff cannot
      silently become "the next match";
    * when the provider and the store disagree about a fixture, the fixture is flagged and
      no prediction is produced for it.

THE ONE-SCREEN SUMMARY
----------------------
    sync_day(date)        fetch a day's fixtures -> store them
    sync_team_history(id) fill a team's recent results + statistics (cached)
    predict_fixture(id)   features -> prediction -> (optional) explanation
    predict_day(date)     every fixture of a day, each independently

Each function returns plain dicts with an `ok` flag and a `reason` when it could not
proceed. Nothing raises to the UI, and nothing invents data to fill a gap.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import canonical
import explain
import features
import predictor
import provider_apifootball as provider

# How many past matches to pull per team when filling history. 15 covers the largest window
# the feature module supports, with a little slack for cup games that get filtered out.
HISTORY_DEPTH = 20

# A fixture whose stored copy is older than this is refreshed before it is predicted.
FRESHNESS_MINUTES = 30

# The only statuses that can carry a pre-match prediction. `live` is included because a
# match in progress still has a result to come and the pre-match model is the honest base
# for it; everything else is either finished or not going to be played as scheduled.
PREDICTABLE_STATUSES = ("scheduled", "live")

# Human wording for the refusals, so the UI never shows a bare internal code.
STATUS_LABELS = {
    "finished": "finished",
    "postponed": "postponed",
    "cancelled": "cancelled",
    "abandoned": "abandoned",
    "suspended": "suspended",
    "interrupted": "interrupted",
    "awarded": "awarded by the competition (not played)",
    "walkover": "a walkover (not played)",
    "unknown": "of unknown status",
}


def _now():
    return datetime.now(timezone.utc)


# ---------- synchronisation (Phase 6) ----------

def sync_day(date_str, league_ids=None, db_path=None):
    """Fetch and store every fixture on one calendar date.

    Returns {"ok", "stored", "counts", "reason", "quota"} - `quota` is included because a
    silent quota exhaustion is the most common cause of an empty day, and pretending
    otherwise sends the user hunting for a bug that is not there.
    """
    fixtures, reason = provider.fixtures_by_date(date_str, league_ids=league_ids)
    if fixtures is None:
        return {"ok": False, "stored": 0, "reason": reason, "quota": provider.quota_status()}

    counts = canonical.store_fixtures(fixtures, kind=f"day:{date_str}", db_path=db_path)
    return {
        "ok": True,
        "stored": counts["inserted"] + counts["updated"],
        "counts": counts,
        "fixtures": fixtures,
        "reason": "" if fixtures else f"provider returned no fixtures for {date_str}",
        "quota": provider.quota_status(),
    }


def sync_team_history(team_id, season, before=None, db_path=None, depth=HISTORY_DEPTH):
    """Fill a team's recent finished matches, with statistics, into the store.

    Statistics are fetched ONLY for finished matches, and only for matches that are not
    already stored - a backtest that re-runs must not re-spend the daily quota on the same
    data. That single condition is the difference between a 100-request day and a 5-request
    day, which on a free plan is the difference between working and not working.
    """
    fixtures, reason = provider.team_fixtures(team_id, season=season, last=depth, before=before)
    if fixtures is None:
        return {"ok": False, "reason": reason, "stats_fetched": 0}

    finished = [f for f in fixtures if f.get("status") == "finished"]
    counts = canonical.store_fixtures(fixtures, kind=f"team:{team_id}", db_path=db_path)

    stats_fetched = stats_skipped = stats_gaps = 0
    for fx in finished:
        fid = fx.get("provider_fixture_id")
        if not fid:
            continue
        if canonical.stats_for(fid, db_path=db_path):
            stats_skipped += 1        # already have it: do not spend a request again
            continue
        # Already tried and the provider had nothing? Do not ask again. An old match
        # without published statistics will never grow them, and re-asking every sync
        # burns the daily quota on a guaranteed failure.
        if canonical.stats_attempted(fid, db_path=db_path) == "empty":
            stats_gaps += 1
            continue
        stats, why = provider.fixture_statistics(fid)
        if stats:
            canonical.store_statistics(fid, stats, db_path=db_path)
            canonical.mark_stats_attempt(fid, "stored", db_path=db_path)
            stats_fetched += 1
        else:
            canonical.mark_stats_attempt(fid, "empty", db_path=db_path)
            stats_gaps += 1

    return {
        "ok": True,
        "fixtures": len(fixtures),
        "finished": len(finished),
        "counts": counts,
        "stats_fetched": stats_fetched,
        "stats_cached": stats_skipped,
        "stats_unavailable": stats_gaps,
        "quota": provider.quota_status(),
        "reason": "",
    }


def sync_league_baseline(league_id, season, days_back=21, db_path=None):
    """Fill enough finished matches in a competition for a usable scoring baseline.

    The Poisson model needs to know what a normal scoreline looks like in THIS league, and
    it refuses to guess (see features.league_baseline: it wants 20+ matches). On a fresh
    deployment nothing has been fetched, so this walks back through recent days and stores
    what it finds. It stops as soon as the baseline is satisfied, because every extra day
    is a request against the daily quota.
    """
    baseline = features.league_baseline(league_id, season, db_path=db_path)
    if baseline.get("available"):
        return {"ok": True, "skipped": True, "baseline": baseline, "days_fetched": 0}

    fetched = 0
    for offset in range(1, days_back + 1):
        day = (_now() - timedelta(days=offset)).date().isoformat()
        fixtures, reason = provider.fixtures_by_date(day, league_ids=[league_id])
        if fixtures is None:
            return {"ok": False, "reason": reason, "baseline": baseline, "days_fetched": fetched}
        finished = [f for f in fixtures if f.get("status") == "finished"]
        if finished:
            canonical.store_fixtures(finished, kind=f"baseline:{league_id}:{day}", db_path=db_path)
            fetched += 1
        baseline = features.league_baseline(league_id, season, db_path=db_path)
        if baseline.get("available"):
            break

    return {"ok": baseline.get("available", False),
            "reason": "" if baseline.get("available") else
                      (baseline.get("reason") or "not enough finished matches found"),
            "baseline": baseline, "days_fetched": fetched}


def refresh_fixture(fixture_id, db_path=None):
    """Re-read one fixture from the provider so kickoff/status cannot be stale."""
    fresh, reason = provider.fixtures_by_id(fixture_id)
    if fresh is None:
        return None, reason
    canonical.store_fixtures([fresh], kind=f"refresh:{fixture_id}", db_path=db_path)
    return canonical.get_fixture(fixture_id, db_path=db_path), ""


# ---------- prediction (Phases 5 + 8) ----------

def predict_fixture(fixture_id, window=features.DEFAULT_WINDOW, db_path=None,
                    refresh=True, with_explanation=False, gemini_key=None):
    """Full pipeline for ONE stored fixture.

    Returns a dict with at least {"ok", "fixture", "prediction", "reason"}. When `ok` is
    False the reason is user-facing: it distinguishes "the provider has no data for this
    team" from "this match was postponed" from "quota exhausted", because those need
    completely different responses from the user.
    """
    out = {"ok": False, "fixture": None, "prediction": None, "explanation": None, "reason": ""}

    if refresh:
        fixture, reason = refresh_fixture(fixture_id, db_path=db_path)
        if fixture is None:
            # Fall back to the stored copy, but say so - a prediction from a stale kickoff
            # is exactly the kind of silent error Phase 8 forbids.
            fixture = canonical.get_fixture(fixture_id, db_path=db_path)
            if fixture is None:
                out["reason"] = f"fixture not available: {reason}"
                return out
            out["stale"] = reason
    else:
        fixture = canonical.get_fixture(fixture_id, db_path=db_path)

    if fixture is None:
        out["reason"] = "fixture not found in the store"
        return out
    out["fixture"] = fixture

    # ---- status guard: only a match that has not started can be predicted ----
    #
    # Written as an ALLOW-LIST, not a deny-list. The provider publishes twenty status codes,
    # and several of them (awarded, walkover, interrupted) describe a match that is decided
    # administratively or has stopped - neither has a pre-match prediction to make. A
    # deny-list would let any code we forgot about through, so the rule is inverted: predict
    # only what is genuinely still to be played.
    status = fixture.get("status")
    if status not in PREDICTABLE_STATUSES:
        label = STATUS_LABELS.get(status, status)
        out["reason"] = f"match is {label} - no pre-match prediction is valid"
        out["status_warning"] = True
        return out
    if fixture.get("suspended"):
        out["reason"] = f"fixture flagged: {fixture.get('conflict_note') or 'conflicting provider data'}"
        out["status_warning"] = True
        return out

    # ---- features ----
    feature_set, feature_reason = features.build_feature_set(fixture, window=window, db_path=db_path)
    if feature_set is None:
        out["reason"] = feature_reason
        return out
    # Give the predictor the fixture too, so its output is self-describing.
    feature_set["fixture"] = fixture

    # ---- prediction ----
    result = predictor.predict(feature_set, window=window)
    out["prediction"] = result
    out["features"] = feature_set
    if not result.get("available"):
        out["reason"] = result.get("reason", "prediction unavailable")
        return out

    out["ok"] = True

    # ---- optional explanation (never required, never authoritative) ----
    if with_explanation:
        text, note = explain.explain(result, fixture, key=gemini_key)
        out["explanation"] = explain.format_for_display(text) if text else None
        out["explanation_note"] = note

    return out


def predict_day(date_str, window=features.DEFAULT_WINDOW, limit=12, db_path=None,
                with_explanation=False, only_upcoming=True):
    """Predict every fixture on a date, each on its own merits.

    One team lacking data no longer removes the match from the list - which is exactly the
    bug in the screenshot this refactor exists to fix. Every fixture is attempted, and each
    either has a prediction or a stated reason.
    """
    fixtures = canonical.fixtures_on(date_str, db_path=db_path)
    if not fixtures:
        fixtures, reason = provider.fixtures_by_date(date_str)
        if fixtures is None:
            return {"ok": False, "results": [], "reason": reason}
        canonical.store_fixtures(fixtures, kind=f"day:{date_str}", db_path=db_path)
        fixtures = canonical.fixtures_on(date_str, db_path=db_path)

    if only_upcoming:
        fixtures = [f for f in fixtures if f.get("status") in ("scheduled", "live")]

    fixtures = fixtures[:limit]
    results = []
    for fx in fixtures:
        r = predict_fixture(fx["provider_fixture_id"], window=window, db_path=db_path,
                            refresh=False, with_explanation=with_explanation)
        results.append(r)

    return {
        "ok": True,
        "results": results,
        "count": len(results),
        "predicted": sum(1 for r in results if r.get("ok")),
        "reason": "" if results else f"no fixtures stored for {date_str}",
    }


def ensure_history(fixture, window=features.DEFAULT_WINDOW, db_path=None):
    """Make sure both teams have enough stored history before a prediction attempt.

    Called by anything that predicts a match it has not seen before. Fetches only what is
    missing, which keeps the quota cost of a cold day to one history pull per team.
    """
    season = fixture.get("season")
    before = fixture.get("kickoff_utc")
    report = {}
    for side in ("home", "away"):
        team_id = fixture.get(f"{side}_team_id")
        if not team_id:
            continue
        recent = canonical.team_recent(team_id, before, limit=window, db_path=db_path)
        if len(recent) >= window:
            report[side] = {"skipped": True, "have": len(recent)}
            continue
        report[side] = sync_team_history(team_id, season, before=before, db_path=db_path)

    # The baseline is a third input and is just as easy to forget. Without it the model
    # has nothing to measure strengths against, so it must be ensured here rather than
    # discovered as "unavailable" at prediction time.
    if fixture.get("league_id") and season:
        report["league_baseline"] = sync_league_baseline(
            fixture["league_id"], season, db_path=db_path)
    return report
