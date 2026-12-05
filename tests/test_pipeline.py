"""
tests/test_pipeline.py - the whole data-to-prediction pipeline, with a simulated provider.
=========================================================================================

WHAT THIS PROVES
----------------
The refactor's acceptance criterion is not "the UI renders". It is:

    real provider responses -> canonical fixtures -> deterministic features
    -> mathematical prediction, with no LLM anywhere in the data path.

The sandbox has no outbound network, so this suite stands in for API-Football with a
faithful fake: same JSON shape, same status codes, same `errors` object, same quota
headers, same absence of fields the provider does not publish. That is enough to exercise
every real code path - parsing, storage, deduplication, feature maths, the Poisson engine -
and it lets us simulate the exact failure from the user's screenshot.

Checks are grouped by the phase they come from, and each one asserts a RULE, not a value,
so a refactor that keeps the rule keeps the test.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import canonical
import explain
import features
import pipeline
import predictor
import provider_apifootball as provider

FAILED: list[str] = []


def check(cond: bool, msg: str) -> None:
    if cond:
        print(f"PASS  {msg}")
    else:
        print(f"FAIL  {msg}")
        FAILED.append(msg)


# ---------------------------------------------------------------- simulated provider

def _fixture(fid, home_id, away_id, home, away, kickoff, status="FT",
             hg=None, ag=None, league_id=140, season=2026):
    """One API-Football fixture in the provider's real JSON shape."""
    short = {"FT": "FT", "NS": "NS", "PST": "PST", "CANC": "CANC"}[status]
    return {
        "fixture": {"id": fid, "date": kickoff, "status": {"short": short, "elapsed": 90},
                    "venue": {"name": "RCDE Stadium"}},
        "league": {"id": league_id, "name": "La Liga", "country": "Spain",
                   "season": season, "round": "Round 15"},
        "teams": {"home": {"id": home_id, "name": home},
                  "away": {"id": away_id, "name": away}},
        "goals": {"home": hg, "away": ag},
        "score": {"halftime": {"home": None, "away": None}},
    }


class FakeProvider:
    """A faithful stand-in for the API-Football client.

    `stats_missing_for` deliberately omits statistics for some fixtures: the provider does
    NOT publish shot data for every old match, and the app must cope with that rather than
    filling the gap.
    """

    def __init__(self):
        self.calls = 0
        self.stat_calls = 0
        self.fail_next = False
        self.rate_limited = False
        self.stats_missing_for = {9001}      # one historical match with no statistics
        self.fixtures = {}

    def add(self, row):
        self.fixtures[row["fixture"]["id"]] = row

    # --- client surface used by pipeline.py ---
    def fixtures_by_date(self, date_str, league_ids=None, **_):
        self.calls += 1
        if self.rate_limited:
            return None, "daily request quota exhausted (HTTP 429)"
        if self.fail_next:
            self.fail_next = False
            return None, "network error: simulated timeout"
        rows = [provider.map_fixture(r) for r in self.fixtures.values()
                if r["fixture"]["date"][:10] == date_str]
        return rows, ""

    def fixtures_by_id(self, fixture_id):
        self.calls += 1
        row = self.fixtures.get(int(fixture_id))
        return (provider.map_fixture(row), "") if row else (None, "fixture not found")

    def team_fixtures(self, team_id, last=None, season=None, before=None, league_id=None,
                      venue=None, with_stats=False):
        self.calls += 1
        rows = sorted((r for r in self.fixtures.values()
                       if team_id in (r["teams"]["home"]["id"], r["teams"]["away"]["id"])),
                      key=lambda r: r["fixture"]["date"], reverse=True)
        # `last` truncates at the QUERY, before any filtering - this is the behaviour that
        # made history retrieval return nothing but future fixtures.
        if last:
            rows = rows[:last]
        out = []
        for row in rows:
            mapped = provider.map_fixture(row)
            if venue == "home" and mapped["home_team_id"] != int(team_id):
                continue
            if venue == "away" and mapped["away_team_id"] != int(team_id):
                continue
            if before and (mapped["kickoff_utc"] or "")[:10] >= str(before)[:10]:
                continue                      # anti-leakage, exactly like the real client
            out.append(mapped)
        out.sort(key=lambda f: f["kickoff_utc"], reverse=True)
        return out, ""

    def league_fixtures(self, league_id, season, before=None, after=None, only_finished=False):
        self.calls += 1
        self.league_calls = getattr(self, "league_calls", 0) + 1
        out = [provider.map_fixture(r) for r in self.fixtures.values()
               if r["league"]["id"] == int(league_id)]
        if before:
            out = [f for f in out if (f["kickoff_utc"] or "")[:10] < str(before)[:10]]
        if only_finished:
            out = [f for f in out if f["status"] == "finished"]
        out.sort(key=lambda f: f["kickoff_utc"] or "", reverse=True)
        return out, ""

    def fixtures_by_ids(self, fixture_ids, with_stats=True):
        self.calls += 1
        self.batch_calls = getattr(self, "batch_calls", 0) + 1
        wanted = {str(i) for i in fixture_ids}
        out = []
        for row in self.fixtures.values():
            if str(row["fixture"]["id"]) not in wanted:
                continue
            fx = provider.map_fixture(row)
            if with_stats and fx["status"] == "finished":
                out_stats, _ = self.fixture_statistics(fx["provider_fixture_id"])
                if out_stats:
                    fx["statistics"] = out_stats
            out.append(fx)
        return out, ""

    def fixture_statistics(self, fixture_id, home_team_id=None, away_team_id=None):
        self.stat_calls += 1
        fid = int(fixture_id)
        if fid in self.stats_missing_for:
            return None, "no statistics published for this fixture"
        row = self.fixtures.get(fid)
        if not row or row["goals"]["home"] is None:
            return None, "match not finished"
        # Deterministic pseudo-statistics derived from the fixture id.
        base = fid % 7
        return {
            "home": {"shots_total": 10 + base, "shots_on_target": 4 + base // 2,
                     "possession": 50 + base},
            "away": {"shots_total": 8 + (base // 2), "shots_on_target": 3,
                     "possession": 50 - base},
        }, ""

    def quota_status(self):
        return {"requests_today": self.calls, "limit_day": 100}


def install_fake(fake):
    """Point every module that talks to the provider at the fake.

    Each of these modules holds a module-level reference to the provider. Patching only one
    of them is not enough: acquisition.py is where history and baselines are fetched, so a
    fake installed solely on pipeline.py leaves the most important calls going to the real
    HTTP client - which then fails with a missing-key error that looks like a test bug.
    """
    import acquisition
    pipeline.provider = fake
    acquisition.provider = fake
    return fake


def seed_league(fake, home_id, away_id, home_name, away_name):
    """Five finished home matches for the home side, five away for the away side, plus a
    few league matches so the baseline is real."""
    day = [f"2026-10-{d:02d}T20:00:00+00:00" for d in (1, 5, 10, 15, 20)]
    results = [(2, 0), (1, 1), (3, 1), (0, 2), (2, 1)]
    fid = 9000
    for d, (hg, ag) in zip(day, results):
        fid += 1
        fake.add(_fixture(fid, home_id, 7001, home_name, "Filler FC", d, "FT", hg, ag))
    for d, (hg, ag) in zip(day, [(0, 1), (1, 1), (0, 3), (2, 0), (1, 2)]):
        fid += 1
        fake.add(_fixture(fid, 7002, away_id, "Filler United", away_name, d, "FT", hg, ag))
    # League baseline sample: 20 matches is the minimum the feature module accepts.
    #
    # These are added as ORDINARY fixtures, dated in the past, and found by
    # `league_fixtures()` - which is what `acquisition.build_league_baseline()` actually
    # calls. This block previously did two harmful things:
    #
    #   1. It dated them relative to `datetime.now()`. Once the wall clock reached
    #      2026-12-01, one "past" day collided with the date the test syncs, and the
    #      baseline fixtures were returned as that day's fixtures. The suite passed or
    #      failed depending on the calendar.
    #   2. It registered those dates in `fixtures_by_date`'s `baseline_days` hook, a
    #      day-walking shortcut that no longer exists - the baseline is one
    #      `league_fixtures` request now. Dead code that still changed behaviour.
    #
    # Fixed dates, in the past, no date hook: the test can no longer depend on today.
    for i in range(20):
        fid += 1
        fake.add(_fixture(fid, 7300 + i, 7400 + i, f"L{i}", f"M{i}",
                          f"2026-09-{i + 1:02d}T18:00:00+00:00", "FT",
                          1 + i % 3, i % 2))
    return fid


def main() -> int:
    db = tempfile.mktemp(suffix=".db")

    print("=== 1. provider response parsing (Phase 2/3) ===")
    fake = FakeProvider()
    install_fake(fake)
    seed_league(fake, 541, 536, "Espanyol", "Getafe")
    fake.add(_fixture(8001, 541, 536, "Espanyol", "Getafe", "2026-12-01T20:00:00+00:00", "NS"))

    day = pipeline.sync_day("2026-12-01", db_path=db)
    check(day["ok"] and day["stored"] == 1, f"day sync stored the fixture ({day['stored']})")
    stored = canonical.get_fixture(8001, db_path=db)
    check(stored["home_team"] == "Espanyol" and stored["away_team"] == "Getafe",
          "teams stored from provider ids, not guessed from names")
    check(stored["kickoff_utc"].endswith("+00:00"), f"kickoff stored in UTC ({stored['kickoff_utc']})")
    check(stored["status"] == "scheduled", f"canonical status ({stored['status']})")

    print("\n=== 2. idempotent sync / no duplicates (Phase 3) ===")
    again = pipeline.sync_day("2026-12-01", db_path=db)
    check(again["counts"]["unchanged"] == 1 and again["counts"]["inserted"] == 0,
          f"second sync changed nothing ({again['counts']})")
    check(len(canonical.fixtures_on("2026-12-01", db_path=db)) == 1, "still exactly one row")

    print("\n=== 3. history fill is quota-conscious (Phase 6) ===")
    h1 = pipeline.sync_team_history(541, 2026, before="2026-12-01", db_path=db)
    total_after_first = fake.calls
    check(h1["ok"], f"home history fetched ({h1['finished']} finished)")
    # The seeded side only ever played at home, so away form is genuinely unavailable and
    # must be reported as such rather than silently borrowed from the home record.
    check(h1["usable"].get("home", 0) >= 5, f"home venue has {h1['usable'].get('home', 0)} usable")
    check(h1["usable"].get("away", 0) == 0,
          f"away venue correctly reported as empty ({h1['usable'].get('away', 0)})")

    h2 = pipeline.sync_team_history(541, 2026, before="2026-12-01", db_path=db)
    check(fake.calls - total_after_first <= 2,
          f"second run fetched almost nothing ({fake.calls - total_after_first} calls: "
          f"the fixture list is not cached, the statistics are)")

    print("\n=== 3b. venue-specific history is what makes a prediction possible ===")
    # THE SCREENSHOT BUG, as a test. A team mid-season has a long run-in; asking for its
    # newest N fixtures returns scheduled matches, which the anti-leakage filter removes.
    # History must be requested with an upper date bound, per venue.
    bug_fake = FakeProvider()
    install_fake(bug_fake)
    day = [f"2026-10-{d:02d}T20:00:00+00:00" for d in (1, 5, 10, 15, 20)]
    fid = 9400
    # six played (alternating venue) then twelve upcoming for the same team
    for i, d in enumerate(day):
        fid += 1
        bug_fake.add(_fixture(fid, 541 if i % 2 == 0 else 7001,
                              7001 if i % 2 == 0 else 541, "Espanyol", "Filler", d, "FT", 2, i % 2))
    # Enough upcoming fixtures that `last=20` is entirely consumed by them.
    for i in range(20):
        fid += 1
        bug_fake.add(_fixture(fid, 541 if i % 2 == 0 else 7001,
                              7001 if i % 2 == 0 else 541, "Espanyol", "Filler",
                              f"2027-{1 + i // 28:02d}-{i % 28 + 1:02d}T20:00:00+00:00", "NS"))
    newest20, _ = bug_fake.team_fixtures(541, season=2026, last=20, before="2026-12-01")
    check(len([f for f in newest20 if f["status"] == "finished"]) == 0,
          "reproduced: last=20 yields only future fixtures, all removed by the cutoff")
    bounded, _ = bug_fake.team_fixtures(541, season=2026, before="2026-12-01",
                                        venue="home", last=30)
    check(len([f for f in bounded if f["status"] == "finished"]) >= 3,
          f"fixed: a date-bounded, venue-specific request returns "
          f"{len([f for f in bounded if f['status'] == 'finished'])} finished matches")
    install_fake(fake)          # restore the seeded provider for the rest of the suite

    print("\n=== 4. missing statistics stay missing (Phase 4) ===")
    feat = features.team_features(541, "home", "2026-12-01T00:00:00+00:00", window=5, db_path=db)
    check(feat["n"] == 5, f"five matches found ({feat['n']})")
    check(feat["goals_for_per_game"] is not None, "goals per game computed from real scores")
    check(feat["n_shots"] <= 5, f"shot sample counted honestly ({feat['n_shots']} of 5)")
    if feat["n_shots"] < 5:
        check(feat["shots_per_game"] is not None,
              "shot average uses only matches that have shot data")

    print("\n=== 4b. league baseline in ONE request (Phase 5 input) ===")
    baseline = pipeline.sync_league_baseline(
        140, 2026, before="2026-12-01T20:00:00+00:00", db_path=db)
    check(baseline["ok"], f"baseline filled in {baseline['requests']} request(s)")
    check(baseline["baseline"]["available"],
          f"baseline usable with {baseline['baseline'].get('matches')} matches")
    check(baseline["requests"] <= 1,
          f"the whole league was read in {baseline['requests']} request, not one per day")
    again_b = pipeline.sync_league_baseline(
        140, 2026, before="2026-12-01T20:00:00+00:00", db_path=db)
    check(again_b.get("skipped") and again_b["requests"] == 0,
          "second call skips the network entirely (already sufficient)")

    print("\n=== 5. deterministic prediction (Phase 5) ===")
    r1 = pipeline.predict_fixture(8001, db_path=db, refresh=False)
    check(r1["ok"], f"prediction produced ({r1.get('reason') or 'ok'})")
    if r1["ok"]:
        p1 = r1["prediction"]["probabilities"]
        check(predictor.normalised(p1), f"1X2 sums to 1 ({sum(p1[k] for k in ('home_win','draw','away_win')):.6f})")
        check(abs(p1["over_2.5"] + p1["under_2.5"] - 1) < 1e-4, "over/under 2.5 are complementary")
        check(abs(p1["btts_yes"] + p1["btts_no"] - 1) < 1e-4, "BTTS yes/no are complementary")
        check(r1["prediction"]["expected_goals"]["home"] > 0, "expected goals are positive")
        check(r1["prediction"]["model_version"].startswith("v6"), "model version reported")

    r2 = pipeline.predict_fixture(8001, db_path=db, refresh=False)
    check(r1["prediction"]["probabilities"] == r2["prediction"]["probabilities"],
          "same inputs -> identical probabilities (deterministic)")

    print("\n=== 6. no future-data leakage (Phase 4/9) ===")
    home_before = features.team_features(541, "home", "2026-10-16T00:00:00+00:00", window=15, db_path=db)
    check(home_before["n"] <= 4, f"cutoff honoured: {home_before['n']} matches before 2026-10-16")
    dates = [m["date"] for m in home_before.get("matches", [])]
    check(all(d < "2026-10-16" for d in dates), f"every match is before the cutoff ({dates})")

    print("\n=== 7. the screenshot bug: one side without data (Phase 8) ===")
    fake.add(_fixture(8002, 9999, 536, "Unknown FC", "Getafe", "2026-12-01T17:00:00+00:00", "NS"))
    canonical.store_fixtures([provider.map_fixture(fake.fixtures[8002])], db_path=db)
    r3 = pipeline.predict_fixture(8002, db_path=db, refresh=False)
    check(not r3["ok"], "match with no history is refused, not guessed")
    check("no qualifying matches" in r3["reason"], f"reason names the missing side ({r3['reason']})")
    day2 = pipeline.predict_day("2026-12-01", db_path=db, only_upcoming=True)
    check(day2["count"] == 2, f"both fixtures attempted ({day2['count']})")
    check(day2["predicted"] >= 1, f"the healthy match still predicts ({day2['predicted']} of {day2['count']})")
    check(any(not r["ok"] for r in day2["results"]), "the unhealthy one is reported, not hidden")

    print("\n=== 8. status guards (Phase 8) ===")
    fake.add(_fixture(8003, 541, 536, "Espanyol", "Getafe", "2026-12-02T20:00:00+00:00", "PST"))
    canonical.store_fixtures([provider.map_fixture(fake.fixtures[8003])], db_path=db)
    rp = pipeline.predict_fixture(8003, db_path=db, refresh=False)
    check(not rp["ok"] and "postponed" in rp["reason"], f"postponed refused ({rp['reason']})")

    print("\n=== 9. provider failure never becomes fabricated data (Phase 6) ===")
    fake.fail_next = True
    bad = pipeline.sync_day("2026-12-03", db_path=db)
    check(not bad["ok"] and "timeout" in bad["reason"], f"network error surfaced ({bad['reason']})")
    check(canonical.fixtures_on("2026-12-03", db_path=db) == [], "nothing was invented for that day")
    fake.rate_limited = True
    limited = pipeline.sync_day("2026-12-03", db_path=db)
    check(not limited["ok"] and "quota" in limited["reason"], f"429 reported honestly ({limited['reason']})")
    fake.rate_limited = False

    print("\n=== 10. conflicting provider data is flagged, not overwritten (Phase 3/8) ===")
    conflicting = provider.map_fixture(_fixture(8001, 777, 536, "Wrong FC", "Getafe",
                                                "2026-12-01T20:00:00+00:00", "NS"))
    outcome = canonical.store_fixtures([conflicting], db_path=db)
    check(outcome["conflict"] == 1, f"conflict counted ({outcome})")
    still = canonical.get_fixture(8001, db_path=db)
    check(still["home_team"] == "Espanyol", "original record preserved")
    check(still["suspended"] == 1, "and flagged for review")
    blocked = pipeline.predict_fixture(8001, db_path=db, refresh=False)
    check(not blocked["ok"] and "flagged" in blocked["reason"],
          f"flagged fixture does not produce a prediction ({blocked['reason']})")

    print("\n=== 11. rescheduled fixture keeps its history (Phase 3) ===")
    moved = provider.map_fixture(_fixture(8003, 541, 536, "Espanyol", "Getafe",
                                          "2026-12-05T20:00:00+00:00", "NS"))
    canonical.store_fixtures([moved], db_path=db)
    hist = canonical.change_history(8003, db_path=db)
    check(any(h["field"] == "kickoff_utc" for h in hist),
          f"kickoff change recorded ({[h['field'] for h in hist]})")

    print("\n=== 12. the LLM cannot touch the numbers (Phase 7) ===")
    if r1["ok"]:
        payload = explain._payload(r1["prediction"], r1["fixture"])
        invented = "Espanyol have kept 7 clean sheets and average 64 percent possession."
        ok, why = explain.validate_explanation(invented, payload)
        check(not ok, f"fabricated numbers rejected ({why})")
        truthful = ("The model gives Espanyol a %.1f percent chance, with an expected %.1f goals "
                    "against %.1f for Getafe." % (
                        r1["prediction"]["probabilities"]["home_win"] * 100,
                        r1["prediction"]["expected_goals"]["home"],
                        r1["prediction"]["expected_goals"]["away"]))
        ok2, why2 = explain.validate_explanation(truthful, payload)
        check(ok2, f"faithful prose accepted ({why2 or 'clean'})")
        check(explain.explain(r1["prediction"], r1["fixture"], key=None)[0] is None,
              "no key -> no explanation, prediction unaffected")

    print("\n=== 12b. statistics are attributed to the right team (regression) ===")
    # A silent data-loss bug: the side-detection guard was always truthy, so every provider
    # row was filed as the HOME team and the away side came back empty. Nothing raised, and
    # the store wrote a complete-looking record with half the data missing. The rows carry a
    # team id, so they must be matched by id and not by their order in the response.
    doc_rows = [
        {"team": {"id": 463}, "statistics": [{"type": "Total Shots", "value": 9},
                                             {"type": "Ball Possession", "value": "32%"}]},
        {"team": {"id": 464}, "statistics": [{"type": "Total Shots", "value": 18},
                                             {"type": "Ball Possession", "value": "68%"}]},
    ]
    stats = provider.fixture_statistics.__module__  # placeholder to keep the name in scope
    import provider_apifootball as real_provider
    original_get = real_provider._get
    real_provider._get = lambda *a, **k: ({"response": doc_rows}, "")
    real_provider._CACHE.clear()
    try:
        # home is 464 and appears SECOND: order-based matching would swap the sides
        parsed, _ = real_provider.fixture_statistics(1, home_team_id=464, away_team_id=463)
        check(parsed["home"]["shots_total"] == 18,
              f"home statistics follow the team id, not the row order ({parsed['home']['shots_total']})")
        check(parsed["away"]["shots_total"] == 9,
              f"away statistics are populated, not left empty ({parsed['away'].get('shots_total')})")
        check(not parsed.get("_sides_inferred"), "id-matched rows are marked as certain")

        # with no ids the documented order is used, and the record is flagged as inferred
        inferred, _ = real_provider.fixture_statistics(1)
        check(inferred.get("_sides_inferred") is True,
              "positional matching is flagged so a caller does not trust it blindly")
    finally:
        real_provider._get = original_get
        real_provider._CACHE.clear()

    print("\n=== 13. the legacy engine is preserved untouched (Phase 1) ===")
    legacy = ROOT / "legacy" / "prediction_engine_v4_legacy.py"
    check(legacy.exists(), "legacy prediction engine kept as a reference")
    check((ROOT / "legacy" / "data_fetcher_v5_llm_legacy.py").exists(),
          "legacy LLM data fetcher kept as a reference")

    try:
        os.unlink(db)
    except OSError:
        pass

    print()
    if FAILED:
        print(f"{len(FAILED)} CHECK(S) FAILED")
        return 1
    print("ALL PIPELINE CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
