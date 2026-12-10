"""
acquisition.py - the layer that decides WHAT to fetch, and how much it will cost.
================================================================================

WHY THIS EXISTS
---------------
`pipeline.py` knows how to sequence work; `provider_apifootball.py` knows how to make one
request. Neither should decide whether a request is worth its share of a 100-a-day quota.

That decision is this module's entire job, and it is where the previous version went wrong:
it asked for a team's 20 *newest* fixtures, got a wall of future matches, filtered them all
out and concluded the team had no history. The fix is not a different parameter value - it is
asking for the right *question*:

    "what did this team play before this date, at this venue?"
        -> team_fixtures(team, to=date, venue=home)

and for the league:

    "what has this competition played so far?"
        -> league_fixtures(league, season, to=date)     ONE request for the whole league

COST MODEL
----------
Every function here returns how many provider requests it expects to spend, and a caller can
pass a `budget` to cap it. On a free plan the failure mode is not an error - it is a quiet
HTTP 429 halfway through a day card - so the cost is made explicit rather than discovered.

    build_team_history()     1 request (2 if both venues are needed)
    build_league_baseline()  1 request

Roughly ten requests per day card, not forty.
"""

from __future__ import annotations

import canonical
import features
import provider_apifootball

# Read the provider through the module, not a module-level alias.
#
# `import provider_apifootball as provider` binds the module object once, at import. Tests
# substitute a fake by assigning `provider_apifootball.team_fixtures = fake`, which a local
# alias captures a stale copy of - so the fake was silently ignored and the code fell back
# to the real HTTP client, failing with "API_FOOTBALL_KEY is not configured". Reaching
# through the module on every call keeps one binding point for the whole system.
provider = provider_apifootball

# Enough played matches per venue to fill the largest window (15) with room for cup games
# that get filtered out, without asking for a whole season.
HISTORY_PULL = 30

# The provider accepts at most 20 ids per `fixtures?ids=` request.
BATCH_SIZE = 20

# A league baseline needs this many finished matches before it means anything. Imported
# from features so the threshold is defined once.
BASELINE_MIN_MATCHES = 20


def _requests_left():
    """Remaining daily quota, or None when the provider has not told us yet."""
    return provider.quota_status().get("requests_remaining")


def ensure_statistics(fixture_ids, db_path=None, budget=None):
    """Fetch and store statistics for fixtures that do not have them yet, in batches.

    Per-match fetching costs one request per match: sixteen matches to give two teams a
    usable history, which is a sixth of a 100/day budget for a single fixture. The provider
    returns statistics inline for `fixtures?ids=` (up to 20 per call), so the same data
    costs one or two requests.

    Fixtures whose statistics were already attempted and came back empty are skipped. An old
    match will not grow statistics it never had, and re-asking every sync spends quota on a
    guaranteed failure.
    """
    wanted = []
    skipped_cached = skipped_empty = 0
    for fid in fixture_ids:
        if not fid:
            continue
        if canonical.stats_for(fid, db_path=db_path):
            skipped_cached += 1
            continue
        if canonical.stats_attempted(fid, db_path=db_path) == "empty":
            skipped_empty += 1
            continue
        wanted.append(str(fid))

    report = {"requested": len(wanted), "requests": 0, "stored": 0, "refused": 0,
              "cached": skipped_cached, "known_unavailable": skipped_empty, "ok": True,
              "refusals": []}

    for start in range(0, len(wanted), BATCH_SIZE):
        if budget is not None and report["requests"] >= budget:
            # Stopping here is the honest option: the caller asked for a cap, and a partial
            # backfill is worth more than an exhausted quota halfway through a measurement.
            report["truncated"] = len(wanted) - start
            break
        batch = wanted[start:start + BATCH_SIZE]
        fixtures, reason = provider.fixtures_by_ids(batch, with_stats=True)
        report["requests"] += 1
        if fixtures is None:
            report["ok"] = False
            report["reason"] = reason
            continue
        for fx in fixtures:
            fid = fx.get("provider_fixture_id")
            stats = fx.get("statistics")
            if not (stats and (stats.get("home") or stats.get("away"))):
                canonical.mark_stats_attempt(fid, "empty", db_path=db_path)
                continue
            # `store_statistics()` returns how many sides it stored, and 0 when the contract
            # refused the block. Counting that as a success was how a schema bug could empty
            # the statistics table while every report said "stored": 300 matches fetched,
            # 300 reported stored, zero rows held. A refusal is now counted, recorded, and
            # NOT marked "empty" - the provider did publish these figures, so a later run
            # must be allowed to try again once the contract is fixed.
            stored = canonical.store_statistics(fid, stats, db_path=db_path)
            if stored:
                canonical.mark_stats_attempt(fid, "stored", db_path=db_path)
                report["stored"] += 1
            else:
                canonical.mark_stats_attempt(fid, "refused", db_path=db_path)
                report["refused"] += 1
                if len(report["refusals"]) < 5:
                    report["refusals"].append(str(fid))
    if report["refused"]:
        report["ok"] = False
        report["reason"] = (f"{report['refused']} statistics block(s) were refused by the "
                            f"data contract and NOT stored")
    return report


def build_league_history(league_id, season, before=None, db_path=None, budget=None,
                         with_stats=True):
    """Stock the store with one competition's finished season, cheaply and idempotently.

    WHY THIS IS NOT A LOOP OF DAY CARDS
    -----------------------------------
    `backtest.run()` reads the store and never calls the provider, so a backtest is only ever
    as good as what has been stored. The only way to stock a season used to be `sync_day()`
    per calendar date: 380 matches over ~250 dates costs hundreds of requests against a
    100/day plan. That is why the backtest has only ever run on simulated data.

    `league_fixtures()` answers the whole competition in one logical read (paged, and the
    provider returns 100 rows per page, so a complete Premier League season is 4 pages). One
    season therefore costs 1-4 requests for the fixtures plus one per 20-match batch for the
    statistics - about 24 in total.

    WHAT IT DOES NOT DO
    -------------------
    It does not predict, and it does not decide whether the result is trustworthy. It also
    does not paper over a partial read: if the season spans more pages than may be read, the
    report says so and `complete` is False. A backtest run on a silent third of a season
    would look complete and would not be.

    Bounded by `budget` (provider requests) and re-runnable: fixtures already stored are
    updated in place and statistics already fetched are skipped, so a second run costs one
    request and changes nothing.
    """
    report = {
        "league_id": league_id, "season": season, "requests": 0, "ok": True,
        "complete": False, "already_stored": 0, "fixtures_stored": 0, "finished": 0,
        "stats": {}, "baseline": None, "scoreable_stored": 0, "reason": "", "notes": [],
    }
    if not league_id or not season:
        report.update(ok=False, reason="a league id and a season are required")
        return report

    season = int(season)
    before = str(before)[:10] if before else None

    # Finished fixtures carrying both team ids are what the feature layer needs. Counting
    # any other kind would let a store full of scheduled fixtures look like data.
    with canonical.connect(db_path) as conn:
        report["already_stored"] = conn.execute(
            "SELECT COUNT(*) AS n FROM fixtures WHERE status='finished' AND league_id=? "
            "AND season=? AND home_team_id IS NOT NULL AND away_team_id IS NOT NULL",
            (int(league_id), season)).fetchone()["n"]

    fixtures, reason = provider.league_fixtures(
        league_id, season, before=before, only_finished=True)
    report["requests"] += 1
    if fixtures is None:
        report.update(ok=False, reason=reason or "provider returned no league fixtures")
        report["baseline"] = features.league_baseline(league_id, season, db_path=db_path)
        return report
    # A non-empty reason here means the paging bound was hit or a page failed: what we hold
    # is a subset, and the report must not imply otherwise.
    if reason:
        report["notes"].append(f"partial read: {reason}")
        report["reason"] = reason
    else:
        report["complete"] = True

    finished = [f for f in fixtures if f.get("status") == "finished"]
    report["finished"] = len(finished)
    if finished:
        counts = canonical.store_fixtures(finished, kind=f"league:{league_id}:{season}",
                                          db_path=db_path)
        report["fixtures_stored"] = counts["inserted"] + counts["updated"]

    if with_stats and finished:
        remaining = None if budget is None else max(budget - report["requests"], 0)
        stats = ensure_statistics([f.get("provider_fixture_id") for f in finished],
                                  db_path=db_path, budget=remaining)
        report["stats"] = stats
        report["requests"] += stats.get("requests", 0)
        if stats.get("truncated"):
            report["notes"].append(
                f"{stats['truncated']} fixture(s) still lack statistics - re-run to "
                f"continue; already-fetched matches are not fetched again")
    elif with_stats:
        report["stats"] = {"requested": 0, "requests": 0, "stored": 0}

    baseline = features.league_baseline(league_id, season, db_path=db_path)
    report["baseline"] = baseline
    if not baseline.get("available"):
        report["notes"].append(
            f"league baseline not yet usable: {baseline.get('reason', 'too few matches')}")

    with canonical.connect(db_path) as conn:
        report["scoreable_stored"] = conn.execute(
            "SELECT COUNT(*) AS n FROM fixtures WHERE status='finished' AND league_id=? "
            "AND season=? AND home_goals IS NOT NULL AND away_goals IS NOT NULL",
            (int(league_id), season)).fetchone()["n"]
    return report


def build_team_history(team_id, season, before, venues=("home", "away"),
                       db_path=None, budget=None):
    """Fetch and store the finished matches a team needs before `before`.

    ONE REQUEST PER TEAM, SPLIT LOCALLY
    -----------------------------------
    The model needs the last N *home* matches and the last N *away* matches separately. The
    obvious implementation asks the provider twice, once per venue - which doubles the cost
    of the most common operation in the app.

    The provider's `to=` parameter already returns everything up to a date, in one response.
    Splitting that locally is free. So this makes a single request and partitions it, and
    the venue distinction stays where it belongs: in the feature layer that needs it.

    Cost: one request per team, plus one batched statistics request. A ten-match card is
    roughly 25 requests rather than 73.
    """
    report = {"team_id": team_id, "requests": 0, "venues": {}, "ok": True, "reason": ""}
    if not team_id:
        report.update(ok=False, reason="no team id")
        return report

    if budget is not None and budget <= 0:
        report.update(ok=False, reason="request budget exhausted")
        return report

    fixtures, reason = provider.team_fixtures(
        team_id, season=season, before=before, last=HISTORY_PULL)
    report["requests"] += 1

    if fixtures is None:
        report.update(ok=False, reason=reason)
        for venue in venues:
            report["venues"][venue] = {"ok": False, "reason": reason}
        return report

    finished = [f for f in fixtures if f.get("status") == "finished"]
    if finished:
        canonical.store_fixtures(finished, kind=f"history:{team_id}", db_path=db_path)

    # Statistics for anything newly stored: goals alone give form, but shots, possession and
    # corners are what the attacking and defensive features need.
    stats = ensure_statistics([f.get("provider_fixture_id") for f in finished],
                              db_path=db_path)
    report["requests"] += stats["requests"]
    report["stats"] = stats

    for venue in venues:
        usable = canonical.team_recent(team_id, before, limit=15, venue=venue, db_path=db_path)
        with_stats = [m for m in usable
                      if canonical.stats_for(m["provider_fixture_id"], db_path=db_path)]
        report["venues"][venue] = {
            "ok": True,
            "returned": len(fixtures),
            "finished": len(finished),
            "usable": len(usable),
            "usable_with_stats": len(with_stats),
            "sufficient": len(usable) >= 3,
        }
    return report


def build_league_baseline(league_id, season, before, db_path=None):
    """Fill a competition's scoring baseline with one request.

    `league_fixtures()` returns the whole league in a single call, so this costs one request
    no matter how many matches are needed. The previous implementation walked back day by
    day, spending a request per day and often still failing to reach the 20-match threshold.
    """
    report = {"league_id": league_id, "season": season, "requests": 1, "ok": True, "reason": ""}

    existing = features.league_baseline(league_id, season, db_path=db_path)
    if existing.get("available"):
        # Already good enough. Re-fetching would spend a request to learn nothing.
        report.update(requests=0, skipped=True, baseline=existing)
        return report

    fixtures, reason = provider.league_fixtures(
        league_id, season, before=before, only_finished=True)
    if fixtures is None:
        report.update(ok=False, reason=reason, baseline=existing)
        return report

    if fixtures:
        canonical.store_fixtures(fixtures, kind=f"baseline:{league_id}:{season}", db_path=db_path)

    baseline = features.league_baseline(league_id, season, db_path=db_path)
    report["baseline"] = baseline
    report["stored"] = len(fixtures)
    if not baseline.get("available"):
        report["ok"] = False
        report["reason"] = baseline.get("reason") or "baseline still too small"
        if reason:
            report["reason"] += f" ({reason})"
    return report


#: Teams already prepared in this process, so a day card covering 20 teams makes 20 history
#: requests rather than one per fixture (which would be 40).
_PREPARED_TEAMS: set = set()


def reset_session_memo():
    """Forget which teams were prepared. Called between independent runs and by tests."""
    _PREPARED_TEAMS.clear()


def prepare_fixture(fixture, window=features.DEFAULT_WINDOW, db_path=None, budget=None):
    """Make one fixture predictable: both teams' history plus the league baseline.

    Idempotent and cheap on a second run - anything already stored well enough is skipped
    before a request is made, so re-running a day card costs almost nothing.

    Returns a report whose `ready` flag says whether the inputs now exist. It does NOT
    predict: deciding what the evidence supports is the eligibility layer's job, and keeping
    acquisition free of that judgement means this module can be tested on its own.
    """
    report = {"fixture_id": fixture.get("provider_fixture_id"), "requests": 0,
              "teams": {}, "baseline": None, "ready": False, "notes": []}

    season = fixture.get("season")
    before = fixture.get("kickoff_utc")

    for side in ("home", "away"):
        team_id = fixture.get(f"{side}_team_id")
        if not team_id:
            report["teams"][side] = {"ok": False, "reason": "fixture has no team id"}
            continue

        # Already sufficient - IN BOTH VENUES AND WITH STATISTICS? Then spend nothing.
        #
        # Checking the venue counts alone is not enough: the store can hold five home
        # matches with no statistics, in which case form is computable but the attacking and
        # defensive features are not, and the prediction comes back as a poor one rather
        # than a refused one. That is the more dangerous failure, so the check includes the
        # statistics it is about to rely on.
        existing = {}
        for venue in ("home", "away"):
            rows_have = canonical.team_recent(team_id, before, limit=window, venue=venue,
                                              db_path=db_path)
            existing[venue] = {
                "matches": len(rows_have),
                "with_stats": sum(1 for m in rows_have
                                  if canonical.stats_for(m["provider_fixture_id"],
                                                         db_path=db_path)),
            }
        if all(v["matches"] >= window and v["with_stats"] >= window
               for v in existing.values()):
            report["teams"][side] = {"ok": True, "skipped": True, "usable": existing}
            continue

        memo_key = (int(team_id), str(before)[:10])
        if memo_key in _PREPARED_TEAMS:
            sub = build_team_history(team_id, season, before, db_path=db_path, budget=0)
            sub.update(requests=0, memoised=True)
            report["teams"][side] = sub
            continue

        remaining = None if budget is None else max(budget - report["requests"], 0)
        sub = build_team_history(team_id, season, before, db_path=db_path, budget=remaining)
        report["requests"] += sub["requests"]
        if sub.get("ok"):
            _PREPARED_TEAMS.add(memo_key)
        report["teams"][side] = sub

    if fixture.get("league_id") and season:
        remaining = None if budget is None else max(budget - report["requests"], 0)
        if remaining == 0:
            report["baseline"] = {"ok": False, "reason": "request budget exhausted"}
        else:
            report["baseline"] = build_league_baseline(
                fixture["league_id"], season, before, db_path=db_path)
            report["requests"] += report["baseline"].get("requests", 0)

    # Ready means: both teams have usable history AND the baseline exists. This is the
    # minimum for the Poisson model; anything less and it would be inventing a reference
    # point, which is exactly what this project must not do.
    def side_ok(side):
        entry = report["teams"].get(side) or {}
        if entry.get("skipped"):
            return True
        venues = entry.get("venues") or {}
        if not venues:
            return False
        # Both venues matter: the model compares home form with away form.
        return all(v.get("sufficient") for v in venues.values())

    home_ok, away_ok = side_ok("home"), side_ok("away")
    baseline_ok = bool((report.get("baseline") or {}).get("baseline", {}).get("available"))
    report["ready"] = bool(home_ok and away_ok and baseline_ok)

    if not home_ok or not away_ok:
        report["notes"].append("at least one team still lacks usable history")
    if not baseline_ok:
        report["notes"].append("league baseline unavailable")
    return report
