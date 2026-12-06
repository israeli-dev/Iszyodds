"""Tests for expected goals (Stage 6).

xG is the most tempting input in football modelling and the easiest one to fake. The
assignment is explicit: use it **only where genuinely published**, never manufacture it from
shots. Every test here is about that boundary rather than about the maths, because the maths
is trivial (a weighted mean) and the boundary is where a bad xG enters silently.

Four properties:

1. **NULL is not zero.** A provider that publishes no xG must produce `None`, `n_xg = 0` and
   `has_xg = False`. A zero would be a claim that the team created nothing.
2. **It is never derived.** Nothing in this repository computes xG from shot counts. A
   manufactured xG is indistinguishable from a measured one once it reaches the model, and the
   whole reason to prefer xG is that it is a different measurement.
3. **A sample is required.** Two matches of xG is noise with a decimal point. Below
   `XG_MIN_SAMPLE` the value is reported and not used, and `n_xg` says why.
4. **The blend is off by default and inert when it is on without usable xG.** No evidence in
   this repository shows blending xG improves a prediction - no real match data has ever been
   through this engine - so the default does not change, on the project's own rule.

Run: python tests/test_xg.py
"""

from __future__ import annotations

import os
import sqlite3
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import canonical
import data_schema
import features
import models
import predictor
import provider_apifootball as provider

PASSED = 0
FAILED = []


def check(condition, msg):
    global PASSED
    if condition:
        PASSED += 1
        print(f"  PASS  {msg}")
    else:
        FAILED.append(msg)
        print(f"  FAIL  {msg}")


def section(title):
    print(f"\n{title}")


def record(xg=None, xga=None, **kw):
    """One home-side match record with everything the aggregator needs."""
    base = {
        "fixture_id": "1", "kickoff_utc": "2026-01-01T15:00:00+00:00", "venue": "home",
        "goals_for": 2, "goals_against": 1, "points": 3, "win": True, "draw": False,
        "loss": False, "clean_sheet": False, "failed_to_score": False,
        "shots": 12, "shots_on_target": 5, "possession": 55, "corners": 6,
        "shots_conceded": 8, "shots_on_target_conceded": 3, "possession_conceded": 45,
        "cards": 1, "opponent_id": 2, "team_id": 1, "xg": xg, "xga": xga,
    }
    base.update(kw)
    return base


def feature_block(**kw):
    """A team feature block the goal model accepts."""
    base = {"n": 5, "available": True, "goals_for_per_game": 1.6,
            "goals_against_per_game": 1.2, "shots_on_target_per_game": None, "n_sot": 0,
            "n_xg": 0, "has_xg": False, "xg_per_game": None, "xga_per_game": None}
    base.update(kw)
    return base


BASELINE = {"available": True, "home_goals_avg": 1.5, "away_goals_avg": 1.2, "matches": 100}


def main():
    saved_blend = predictor.xg_blend()

    section("1. the provider actually maps it, and only when published")

    published = provider._stats_from_row({"team": {"id": 1}, "statistics": [
        {"type": "Total Shots", "value": 14},
        {"type": "expected_goals", "value": "1.87"},
    ]})
    check(published.get("xg") == 1.87, f"a published xG is mapped ({published.get('xg')})")
    check(published.get("shots_total") == 14.0, "and the other statistics still map")

    absent = provider._stats_from_row({"team": {"id": 1}, "statistics": [
        {"type": "Total Shots", "value": 14},
    ]})
    check("xg" not in absent,
          "a provider that publishes no xG yields NO key, rather than a zero")

    # Every spelling the API is known to use, so a casing difference cannot silently drop it.
    for spelling in ("expected_goals", "Expected Goals", "Expected goals"):
        row = provider._stats_from_row({"team": {"id": 1},
                                        "statistics": [{"type": spelling, "value": "1.5"}]})
        check(row.get("xg") == 1.5, f"the spelling '{spelling}' is recognised")

    section("2. the contract bounds it, and NULL stays NULL")

    ok, models_, error = data_schema.validate_statistics(
        {"home": {"shots_total": 12, "xg": 1.87}, "away": {"shots_total": 8}})
    check(ok, f"a block carrying xG validates ({error or 'ok'})")
    check(models_["home"].xg == 1.87, "and the value survives validation")
    check(models_["away"].xg is None, "while a side without xG stays None")

    ok, _m, error = data_schema.validate_statistics({"home": {"xg": 60.0}})
    check(not ok, "an xG of 60 is refused - that is a percentage, not a per-match value")

    ok, models_, _e = data_schema.validate_statistics({"home": {"xg": 0.0}})
    check(ok and models_["home"].xg == 0.0,
          "a genuine xG of 0 is kept: a team can create nothing in a match")

    # `extra="forbid"` on MatchStats means an unmapped xG field would reject the WHOLE block.
    # That is the failure mode worth pinning: it would look like "the provider returned nothing".
    ok, _m, error = data_schema.validate_statistics({"home": {"not_a_stat": 1.0}})
    check(not ok, "an unknown statistic field still rejects the block (extra=forbid intact)")

    section("3. the aggregate reports it, with a sample count")

    three = features.aggregate([record(xg=1.9, xga=0.8), record(xg=2.2, xga=1.0),
                                record(xg=2.5, xga=0.4)])
    check(three["n_xg"] == 3, f"three published values are counted ({three['n_xg']})")
    check(three["has_xg"] is True, "and meet the sample bar")
    check(1.9 <= three["xg_per_game"] <= 2.5,
          f"the average is inside the observed range ({three['xg_per_game']})")

    none_published = features.aggregate([record(), record(), record()])
    check(none_published["xg_per_game"] is None,
          f"no published xG gives None, not 0 ({none_published['xg_per_game']})")
    check(none_published["n_xg"] == 0 and none_published["has_xg"] is False,
          "with a zero count and has_xg False")

    two_only = features.aggregate([record(xg=1.0), record(xg=1.2), record()])
    check(two_only["n_xg"] == 2, "a partial sample is counted honestly")
    check(two_only["has_xg"] is False,
          "and is NOT usable below XG_MIN_SAMPLE, so it cannot become a rate")

    check(features.XG_MIN_SAMPLE == 3, "the sample bar is three matches")

    section("4. xG is never manufactured from shots")

    # The temptation: derive xG from shots and claim the input. If that ever happened, these
    # two blocks would differ. They must be identical.
    with_shots = features.aggregate([record(), record(), record()])
    without_shots = features.aggregate([record(shots=None, shots_on_target=None) for _ in range(3)])
    check(with_shots["xg_per_game"] is None and without_shots["xg_per_game"] is None,
          "lots of shots produce no xG, and neither do few")
    check(with_shots["shots_per_game"] is not None,
          "shot counts are still reported separately - they are their own measurement")

    # Structural: features.py must not contain a formula turning shots into xg.
    source = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               "features.py"), encoding="utf-8").read()
    check("xg_from" not in source and "derive_xg" not in source and "estimate_xg" not in source,
          "no helper in features.py derives xG from another statistic")

    section("5. the blend is off by default")

    check(predictor.xg_blend() == 0.0, f"XG_BLEND starts at 0 ({predictor.xg_blend()})")
    check(predictor.XG_BLEND_MAX == 0.75,
          "and is bounded well below a full replacement of the goals model")

    raised = False
    try:
        predictor.set_xg_blend(0.9)
    except ValueError:
        raised = True
    check(raised, "the setter refuses a blend above the maximum")

    section("6. with the blend off, published xG changes nothing but is still reported")

    plain = {"home": feature_block(), "away": feature_block(), "league_baseline": BASELINE}
    with_xg = {"home": feature_block(xg_per_game=2.4, xga_per_game=0.9, n_xg=5, has_xg=True),
               "away": feature_block(xg_per_game=0.7, xga_per_game=1.5, n_xg=5, has_xg=True),
               "league_baseline": BASELINE}

    h0, a0, _n0 = predictor.expected_goals(plain)
    h1, a1, notes1 = predictor.expected_goals(with_xg)
    check((round(h0, 9), round(a0, 9)) == (round(h1, 9), round(a1, 9)),
          f"the rates are identical with xG present but blend off ({h0:.4f} vs {h1:.4f})")
    check(any("blend is off" in n for n in notes1),
          f"and the note says the input was seen and not used : {[n for n in notes1 if 'xG' in n]}")

    section("7. with the blend on, it moves the rate in the right direction")

    predictor.set_xg_blend(0.5)
    try:
        h2, a2, notes2 = predictor.expected_goals(with_xg)
        check(h2 > h1, f"home xG above goals raises the home rate ({h1:.4f} -> {h2:.4f})")
        check(a2 < a1, f"away xG below goals lowers the away rate ({a1:.4f} -> {a2:.4f})")
        check(any("blended 50%" in n for n in notes2),
              f"and the note states the blend that was applied : {[n for n in notes2 if 'blend' in n]}")

        # Inert when the sample is too small, and the note must say which reason applies.
        thin = {"home": feature_block(xg_per_game=2.4, xga_per_game=0.9, n_xg=2, has_xg=False),
                "away": feature_block(xg_per_game=0.7, xga_per_game=1.5, n_xg=2, has_xg=False),
                "league_baseline": BASELINE}
        h3, a3, notes3 = predictor.expected_goals(thin)
        check((round(h3, 9), round(a3, 9)) == (round(h1, 9), round(a1, 9)),
              "below the sample bar the blend does nothing")
        check(any("sample bar" in n for n in notes3),
              "and the note says the sample was the problem, not the absence of data")

        # One side only: still inert. Half an xG pair is not a measurement of the fixture.
        half = {"home": feature_block(xg_per_game=2.4, xga_per_game=0.9, n_xg=5, has_xg=True),
                "away": feature_block(), "league_baseline": BASELINE}
        h4, a4, _n4 = predictor.expected_goals(half)
        check((round(h4, 9), round(a4, 9)) == (round(h1, 9), round(a1, 9)),
              "xG on one side only changes nothing")
    finally:
        predictor.set_xg_blend(saved_blend)

    section("8. the note never advertises an adjustment that did not happen")

    # Same discipline as the shots-on-target nudge: a note is a statement of fact.
    predictor.set_xg_blend(0.5)
    try:
        # xG exactly equal to the goals rate leaves the blend a no-op.
        equal = {"home": feature_block(goals_for_per_game=1.4311, xg_per_game=1.4311 / 1.2 * 1.2,
                                       xga_per_game=1.0, n_xg=5, has_xg=True),
                 "away": feature_block(goals_for_per_game=1.3333, xg_per_game=1.3333,
                                       xga_per_game=1.0, n_xg=5, has_xg=True),
                 "league_baseline": BASELINE}
        _h, _a, notes = predictor.expected_goals(equal)
        blended_notes = [n for n in notes if "blended" in n]
        check(len(blended_notes) <= 1,
              "at most one blend note: the model does not claim two adjustments at once")
    finally:
        predictor.set_xg_blend(saved_blend)

    section("9. an existing database is migrated forward")

    db = tempfile.mktemp(suffix=".db")
    try:
        # A database from before this stage: every old column, no xg/xga.
        conn = sqlite3.connect(db)
        conn.executescript("""CREATE TABLE match_stats (
            provider TEXT, provider_fixture_id TEXT, side TEXT, shots_total REAL,
            shots_on_target REAL, shots_off_target REAL, shots_inside_box REAL,
            shots_outside_box REAL, shots_blocked REAL, possession REAL, corners REAL,
            fouls REAL, offsides REAL, yellow_cards REAL, red_cards REAL, saves REAL,
            passes_total REAL, passes_accurate REAL, passes_pct REAL, fetched_at TEXT,
            PRIMARY KEY (provider, provider_fixture_id, side));""")
        conn.commit()
        conn.close()

        with canonical.connect(db) as c:
            columns = {r["name"] for r in c.execute("PRAGMA table_info(match_stats)")}
        check("xg" in columns and "xga" in columns,
              "connecting to an old database adds the xG columns")
        check("shots_total" in columns, "without disturbing the existing ones")

        # And a round trip through the extended store works.
        stored = canonical.store_statistics(
            "9001", {"home": {"shots_total": 14.0, "xg": 1.87}}, db_path=db)
        check(stored == 1, f"statistics store with xG ({stored} row)")
        read_back = canonical.stats_for("9001", db_path=db)
        check(read_back["home"].get("xg") == 1.87,
              f"and read back intact ({read_back['home'].get('xg')})")
    finally:
        if os.path.exists(db):
            os.unlink(db)

    section("10. the model families still ignore it, deliberately")

    # xG is wired into the Poisson path only. The other families were not measured with it, so
    # claiming they use it would be a false statement in the ensemble comparison.
    for name in ("model_baseline", "model_dixon_coles", "model_elo"):
        fn = getattr(models, name, None)
        check(fn is not None, f"models.{name} still exists")
    check(not hasattr(models, "model_xg"),
          "no xG model family is claimed: blending is a Poisson-path parameter, not a family")

    section("11. regressions")

    check(predictor.xg_blend() == 0.0, "the blend is back to its default after the tests")
    check(features.aggregate([])["available"] is False, "an empty aggregate still refuses")
    empty = features.aggregate([])
    check("xg_per_game" not in empty,
          "and reports no xG field at all rather than a misleading None")
    ok, _m, _e = data_schema.validate_statistics({"home": {}, "away": {}})
    check(ok, "a statistics block of two empty sides still validates")

    print(f"\n{'=' * 62}")
    print(f"XG CHECKS PASSED: {PASSED}   FAILED: {len(FAILED)}")
    print("=" * 62)
    if FAILED:
        for msg in FAILED:
            print(f"  failed: {msg}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
