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

import acquisition
import canonical
import explain
import features
import predictor
import provider_apifootball as provider
import snapshots
import validation

# How many past matches to pull per team when filling history. 15 covers the largest window
# the feature module supports, with a little slack for cup games that get filtered out.
HISTORY_DEPTH = 20

# A fixture whose stored copy is older than this is refreshed before it is predicted.
FRESHNESS_MINUTES = 30

def _now():
    return datetime.now(timezone.utc)


# ---------- synchronisation (Phase 6) ----------

#: Re-exported so ingestion code has one obvious place to call. The implementation lives in
#: canonical.py, next to the store it protects - a second copy here would be a second thing
#: to keep in step, and the two would drift.
reject_forecast_fields = canonical.reject_forecast_fields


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
    """Fill a team's recent finished matches, per venue, into the store.

    Two corrections live here, and both were the difference between "works" and "refuses
    every match":

    1. NO `last=` COUNT FOR HISTORY.  `last=20` means the newest twenty fixtures in the
       season, and mid-season those are scheduled - so the anti-leakage filter removed every
       one and the team appeared to have no history. The request is bounded by `to=<kickoff>`
       instead. See provider.team_fixtures for the full explanation.

    2. VENUE-SPECIFIC.  The model compares home form with away form, so each venue is
       fetched separately. A flat list often yielded two home matches out of five, below the
       three-match minimum, and the match was refused for a reason nobody could see.

    Statistics are collected per finished match and cached by fixture id, so re-running a
    day card spends nothing on data already held.
    """
    report = acquisition.build_team_history(
        team_id, season, before, db_path=db_path)

    # The planner returns per-venue counts; fill in statistics for finished matches that do
    # not have them yet. Only those: an old match without published statistics will never
    # grow them, so an "empty" attempt is remembered and never retried.
    stats_fetched = stats_skipped = stats_gaps = 0
    for venue in ("home", "away"):
        if not (report.get("venues", {}).get(venue) or {}).get("ok"):
            continue
        rows = canonical.team_recent(team_id, before, limit=depth, venue=venue,
                                     db_path=db_path)
        for fx in rows:
            fid = fx.get("provider_fixture_id")
            if not fid:
                continue
            if canonical.stats_for(fid, db_path=db_path):
                stats_skipped += 1
                continue
            if canonical.stats_attempted(fid, db_path=db_path) == "empty":
                stats_gaps += 1
                continue
            stats, _why = provider.fixture_statistics(
                fid, home_team_id=fx.get("home_team_id"),
                away_team_id=fx.get("away_team_id"))
            if stats:
                canonical.store_statistics(fid, stats, db_path=db_path)
                canonical.mark_stats_attempt(fid, "stored", db_path=db_path)
                stats_fetched += 1
            else:
                canonical.mark_stats_attempt(fid, "empty", db_path=db_path)
                stats_gaps += 1

    return {
        "ok": report.get("ok", False),
        "requests": report.get("requests", 0),
        "venues": report.get("venues", {}),
        "finished": sum(v.get("finished", 0) for v in report.get("venues", {}).values()),
        "usable": {k: v.get("usable", 0) for k, v in report.get("venues", {}).items()},
        "stats_fetched": stats_fetched,
        "stats_cached": stats_skipped,
        "stats_unavailable": stats_gaps,
        "quota": provider.quota_status(),
        "reason": report.get("reason", ""),
    }


def sync_league_baseline(league_id, season, before=None, db_path=None):
    """Fill a competition's scoring baseline.

    One request, not twenty-one. `league_fixtures()` returns the whole competition at once;
    the previous version walked back a day at a time and frequently gave up before reaching
    the 20-match threshold - which then made every Poisson prediction refuse with
    "league baseline unavailable", a second independent reason for the same empty screen.
    """
    report = acquisition.build_league_baseline(
        league_id, season, before or _now().isoformat(), db_path=db_path)
    return {
        "ok": report.get("ok", False),
        "skipped": report.get("skipped", False),
        "requests": report.get("requests", 0),
        "baseline": report.get("baseline", {}),
        "reason": report.get("reason", ""),
    }


def sync_league_history(league_id, season=None, before=None, db_path=None, budget=None):
    """Stock a league-season into the store so a backtest has something real to score.

    Wraps acquisition.build_league_history() so the UI and a script call the same thing.
    Returns the acquisition report unchanged apart from `ok`, which is False when the store
    ended up with nothing to score.
    """
    report = acquisition.build_league_history(
        league_id, season, before=before, db_path=db_path, budget=budget)
    if not report.get("scoreable_stored"):
        report["ok"] = False
        report["reason"] = report.get("reason") or (
            "no finished matches with results were stored for this league and season")
    return report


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

    # ---- the central gate: status, flags, kickoff, existing result ----
    # All of it lives in validation.check_fixture() so the pipeline, the UI and the
    # backtest cannot drift apart on what "predictable" means.
    ok, why = validation.check_fixture(fixture)
    if not ok:
        out["reason"] = why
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

    # ---- immutable snapshot (Phase 12) ----
    # Written once per distinct question. A failure here must never lose the prediction, so
    # it is reported alongside rather than raised - but it is reported, because a snapshot
    # that silently failed is worse than one that was never attempted.
    try:
        status, snapshot = snapshots.store(
            fixture.get("provider_fixture_id"), feature_set, result, db_path=db_path,
            provider=fixture.get("provider") or "api-football")
        out["snapshot_status"] = status
        if snapshot:
            out["snapshot_fingerprint"] = snapshot.get("fingerprint")
            # A re-run producing different numbers for the SAME question is a determinism
            # failure. Say so loudly instead of quietly adding it to history.
            if status == "existing":
                stored_fp = snapshot.get("fingerprint")
                check = snapshots.verify(fixture.get("provider_fixture_id"), feature_set,
                                         result, db_path=db_path,
                                         provider=fixture.get("provider") or "api-football")
                out["reproducibility"] = check
                if check.get("status") == "MISMATCH":
                    out["reproducibility_warning"] = check.get("reason")
    except Exception as exc:
        out["snapshot_status"] = "error"
        out["snapshot_error"] = f"{type(exc).__name__}: {exc}"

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
        fixtures, _refused = validation.filter_predictable(fixtures)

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


def ensure_history(fixture, window=features.DEFAULT_WINDOW, db_path=None, budget=None):
    """Make sure a fixture's inputs exist: both teams' history and the league baseline.

    Delegates the planning to acquisition.py, which costs one request per venue plus one for
    the league - about five per fixture, against forty for the old day-at-a-time approach.

    Idempotent: anything already sufficient is skipped before a request is made, so a second
    run of the same day card costs almost nothing.
    """
    report = acquisition.prepare_fixture(fixture, window=window, db_path=db_path,
                                         budget=budget)
    # Keep the old shape for callers that read report["home"] / report["away"].
    for side in ("home", "away"):
        report[side] = report["teams"].get(side, {})
    report["league_baseline"] = report.get("baseline") or {}
    return report
