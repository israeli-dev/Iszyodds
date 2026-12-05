"""Tests for the canonical data contract (data_schema.py).

The contract exists to make one class of defect impossible: **an unchecked dictionary
crossing a boundary**. Two such defects have already happened in this project -

  * provider statistics were filed by row position rather than team id, so a complete home
    row was written and the away row was silently empty;
  * a team with no published corners was indistinguishable from a team that took none.

Both are tested here by name, because a contract that is not tested against the defects that
motivated it is a contract nobody checked.

The single most important assertion in this file is that a **genuine zero stays zero** while
everything else stays absent. Collapsing those two is the original production bug.

Run: python tests/test_data_schema.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import canonical
import data_schema as ds
import provider_apifootball as provider
import fake_provider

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


BASE = {"provider": "api-football", "provider_fixture_id": 3001,
        "league_id": 39, "season": 2026, "home_team_id": 1, "away_team_id": 2,
        "home_team": "Alpha", "away_team": "Beta",
        "kickoff_utc": "2026-08-01T15:00:00+00:00", "status": "scheduled"}


def main():
    section("1. the contract accepts what the real provider mapper produces")
    # This is the test that stops the schema from being a fiction. Every row the actual
    # mapper emits must validate, or the schema would reject real matches in production and
    # the engine would refuse fixtures it has full evidence for.
    rows, _target = fake_provider.build_league(team_count=20, matchdays=6, seed=11)
    accepted = rejected = 0
    failures = []
    for row in rows:
        mapped = provider.map_fixture(row)
        ok, _model, error = ds.validate_fixture(mapped)
        if ok:
            accepted += 1
        else:
            rejected += 1
            failures.append(error)
    check(rejected == 0,
          f"every real mapper row validates ({accepted} accepted, {rejected} rejected)"
          + (f" - first failure: {failures[0]}" if failures else ""))
    check(accepted == len(rows), "no row was skipped rather than validated")

    real_stats = {"home": {"shots_total": 12, "shots_on_target": 5, "shots_off_target": 4,
                          "possession": 54, "corners": 6, "fouls": 10},
                  "away": {"shots_total": 9, "shots_on_target": 3, "shots_off_target": 3,
                           "possession": 46, "corners": 4, "fouls": 12}}
    ok, models, error = ds.validate_statistics(real_stats)
    check(ok, f"a real statistics block validates ({error})")
    check(models["home"].shots_total == 12, "the values survive validation unchanged")

    section("2. OBSERVED ZERO IS NOT MISSING")
    # The defect this section exists for. Four separate assertions, because "0 stays 0" is
    # easy to claim and easy to get wrong in a way only a named test catches.
    ok, models, _ = ds.validate_statistics({"home": {"corners": 0}})
    check(ok, "a genuine zero corners is accepted")
    check(models["home"].corners == 0, "a genuine zero is stored as 0")
    check(models["home"].corners is not None, "a genuine zero is NOT None")

    ok, models, _ = ds.validate_statistics({"home": {"corners": None}})
    check(ok, "absent corners is accepted")
    check(models["home"].corners is None, "absent corners stays None")

    ok, models, _ = ds.validate_statistics({"home": {}})
    check(models["home"].corners is None,
          "a field absent from the payload is None, not 0")

    state, value = ds.classify(0)
    check(state == ds.OBSERVED and value == 0, "classify(0) is OBSERVED with value 0")
    for label, input_value, expected in (("None", None, ds.MISSING),
                                         ("unsupported", 5, ds.UNSUPPORTED)):
        if label == "unsupported":
            state, value = ds.classify(input_value, supported=False)
        else:
            state, value = ds.classify(input_value)
        check(state == expected and value is None,
              f"classify({label}) is {expected} with no value")

    state, value = ds.classify(5, retrieval_failed=True)
    check(state == ds.FAILED and value is None, "a failed retrieval is FAILED, not zero")

    for junk in (float("nan"), True, "abc", {}, []):
        state, value = ds.classify(junk)
        check(state == ds.INVALID and value is None,
              f"classify({junk!r}) is INVALID with no value")
    state, value = ds.classify("-")
    check(state == ds.MISSING, "a dash placeholder is MISSING, not zero")

    section("3. a missing number cannot masquerade as observed data")
    ok, _ = ds.validate_team_stat({"team_id": 1, "statistic_name": "corners_per_game",
                                   "statistic_value": None, "source": "forebet",
                                   "state": ds.OBSERVED})
    check(ok is False, "state=observed with no value is rejected")
    ok, _ = ds.validate_team_stat({"team_id": 1, "statistic_name": "corners_per_game",
                                   "statistic_value": 5.2, "source": "forebet",
                                   "state": ds.MISSING})
    check(ok is False, "state=missing with a value is rejected")
    ok, _ = ds.validate_team_stat({"team_id": 1, "statistic_name": "corners_per_game",
                                   "statistic_value": 0, "source": "forebet",
                                   "state": ds.OBSERVED})
    check(ok is True, "an observed zero is a valid observation")
    ok, _ = ds.validate_team_stat({"team_id": 1, "statistic_name": "corners_per_game",
                                   "statistic_value": None, "source": "forebet",
                                   "state": ds.MISSING})
    check(ok is True, "an explicitly missing statistic is valid, and carries no number")

    section("4. timestamps must be timezone-aware")
    # Not pedantry: the anti-leakage filter compares kickoff times, so an ambiguous cutoff
    # either leaks future results into a backtest or discards valid history.
    bad = dict(BASE, kickoff_utc="2026-08-01T15:00:00")
    ok, _model, error = ds.validate_fixture(bad)
    check(ok is False, "a naive timestamp is rejected")
    check("timezone" in error.lower(), f"the rejection explains why ({error[:60]})")

    ok, model, _ = ds.validate_fixture(dict(BASE, kickoff_utc="2026-08-01T15:00:00Z"))
    check(ok, "a Z-suffixed timestamp is accepted")
    check(model.kickoff_utc.endswith("+00:00"), "it is normalised to UTC")

    ok, model, _ = ds.validate_fixture(
        dict(BASE, kickoff_utc="2026-08-01T17:00:00+02:00"))
    check(model.kickoff_utc.startswith("2026-08-01T15:00"),
          f"an offset timestamp is converted to UTC ({model.kickoff_utc})")

    section("5. impossible fixtures are refused")
    ok, _m, _e = ds.validate_fixture(dict(BASE, home_team_id=7, away_team_id=7))
    check(ok is False, "a team cannot play itself")
    ok, _m, _e = ds.validate_fixture({"provider": "api-football"})
    check(ok is False, "a fixture with no provider id is refused")
    ok, _m, _e = ds.validate_fixture(dict(BASE, provider_fixture_id=""))
    check(ok is False, "an empty provider id is refused")
    ok, _m, _e = ds.validate_fixture(dict(BASE, status="finished", home_goals=-2))
    check(ok is False, "a negative goal count is refused")
    ok, _m, _e = ds.validate_fixture(dict(BASE, home_goals=2))
    check(ok is False, "a scheduled fixture cannot already carry a score")
    ok, m, _e = ds.validate_fixture(dict(BASE, provider_fixture_id=3001))
    check(m.provider_fixture_id == "3001",
          "a numeric provider id is normalised to text, so one fixture is one row")

    section("6. statistics are internally consistent")
    ok, _m, error = ds.validate_statistics(
        {"home": {"shots_total": 5, "shots_on_target": 8}})
    check(ok is False, "shots on target exceeding total shots is refused")
    check("same team" in error, "the error names the likely cause, not just the symptom")
    ok, _m, _e = ds.validate_statistics({"home": {"shots_total": -3}})
    check(ok is False, "a negative count is refused")
    ok, _m, _e = ds.validate_statistics({"home": {"corners": float("nan")}})
    check(ok is False, "NaN is refused")
    ok, _m, error = ds.validate_statistics({"home": {"goals_percent": 54}})
    check(ok is False, "an unknown field is refused rather than silently dropped")
    check("extra" in error.lower() or "not permitted" in error.lower(),
          f"the unknown-field rejection says so ({error[:60]})")

    section("7. percentage convention is enforced in both directions")
    # A 0-1 value sits inside 0-100 and passes a range check, which is exactly why the
    # convention needs its own test against a plausible-but-wrong number.
    ok, _m, error = ds.validate_statistics({"home": {"possession": 0.54}})
    check(ok is False, "possession in the 0-1 convention is refused")
    check("convention" in error.lower(), f"the error names the convention ({error[:70]})")
    ok, _m, _e = ds.validate_statistics({"home": {"possession": 120}})
    check(ok is False, "possession above 100 is refused")
    ok, _m, _e = ds.validate_statistics({"home": {"possession": 54},
                                         "away": {"possession": 46}})
    check(ok is True, "a correct 0-100 pair is accepted")
    ok, _m, _e = ds.validate_statistics({"home": {"possession": 53},
                                         "away": {"possession": 46}})
    check(ok is True, "provider rounding (53+46) is tolerated")
    ok, _m, error = ds.validate_statistics({"home": {"possession": 54},
                                            "away": {"possession": 94}})
    check(ok is False, "two sides that do not total ~100% are refused")
    check("different conventions" in error or "not the two sides" in error,
          f"the error explains the cross-side failure ({error[:70]})")

    section("8. historical match records")
    record = {"fixture_id": 9001, "team_id": 1, "opponent_id": 2,
              "kickoff_utc": "2026-08-01T15:00:00+00:00", "home_or_away": "home",
              "goals_scored": 2, "goals_conceded": 1, "shots": 12,
              "shots_on_target": 5, "xg": 1.8, "xga": 0.9}
    ok, _ = ds.validate_match_record(record)
    check(ok is True, "a complete match record validates")
    ok, _ = ds.validate_match_record(dict(record, home_or_away="neutral"))
    check(ok is False, "home_or_away must be home or away")
    ok, _ = ds.validate_match_record(dict(record, team_id=2, opponent_id=2))
    check(ok is False, "a team cannot be its own opponent")
    ok, _ = ds.validate_match_record(dict(record, xg=60.0))
    check(ok is False, "an xG of 60 is a percentage from another column, and is refused")
    ok, model = ds.validate_match_record(dict(record, xg=None))
    check(model.xg is None, "absent xG is None and stays None")
    ok, model = ds.validate_match_record(dict(record, xg=0.0))
    check(model.xg == 0.0, "a measured xG of zero is not the same as absent")

    section("9. the store applies the contract, not just the module")
    import tempfile
    db = tempfile.mktemp(suffix=".db")
    good = dict(provider.map_fixture(fake_provider.fixture_row(
        7001, 1, 2, "2026-08-01T15:00:00+00:00", "NS")))
    counts = canonical.store_fixtures([good], kind="test", db_path=db)
    check(counts["inserted"] == 1, "a valid fixture is stored")
    check(counts["invalid"] == 0, "and is not counted as invalid")

    naive = dict(good, provider_fixture_id="7002", kickoff_utc="2026-08-02T15:00:00")
    counts = canonical.store_fixtures([naive], kind="test", db_path=db)
    check(counts["invalid"] == 1, "a naive timestamp is refused by the store")
    check(counts["inserted"] == 0, "and nothing is written")
    check(canonical.get_fixture("7002", db_path=db) is None,
          "the incoherent fixture is absent from the database")

    bad_stats = {"home": {"shots_total": 4, "shots_on_target": 9}, "away": {}}
    written = canonical.store_statistics("7001", bad_stats, db_path=db)
    check(written == 0, "contradictory statistics are refused by the store")

    ok_stats = {"home": {"shots_total": 12, "shots_on_target": 5}, "away": {}}
    written = canonical.store_statistics("7001", ok_stats, db_path=db)
    check(written > 0, "consistent statistics are stored")

    section("10. both gates run, in order")
    # A payload can be a forecast AND malformed. The forecast gate must answer first, so the
    # refusal names the policy reason rather than a field-shape reason.
    both = dict(good, provider_fixture_id="7003", prob_1=54,
                kickoff_utc="2026-08-03T15:00:00")
    counts = canonical.store_fixtures([both], kind="test", db_path=db)
    check(counts["forecast"] == 1, "a payload that is both is refused as a forecast")
    check(counts["invalid"] == 0, "the shape gate does not claim the refusal")

    os.unlink(db) if os.path.exists(db) else None

    section("11. the contract is published as data")
    spec = ds.spec()
    check("provider_fixture_id" in spec["fixtures"], "the fixture fields are enumerated")
    check(spec["missing_policy"].startswith("missing"), "the missing policy is stated")
    check("0-100" in spec["percent_convention"], "the percentage convention is stated")
    check(ds.OBSERVED in spec["states"] and ds.MISSING in spec["states"],
          "every state is published")
    check(spec["numeric_states"] == [ds.OBSERVED],
          "only an observed value is a number")

    section("12. freshness and age are two different functions, and both work")
    # An earlier audit note claimed these were duplicates. They are not: one answers a
    # boolean question with a threshold, the other formats an age for a human. Merging them
    # would put a 30-minute policy into a label. Pinned here so a future tidy-up does not.
    import tempfile as _tf
    db2 = _tf.mktemp(suffix=".db")
    row = dict(provider.map_fixture(fake_provider.fixture_row(
        9301, 1, 2, "2026-08-01T15:00:00+00:00", "NS")))
    canonical.store_fixtures([row], kind="test", db_path=db2)
    stored = canonical.get_fixture(9301, db_path=db2)
    check(bool(stored.get("last_synced")), "storing a fixture records when it was synced")
    ok_fresh, message = canonical.freshness(9301, db_path=db2)
    check(ok_fresh is True, f"a just-stored fixture is fresh ({message})")
    ok_old, _m = canonical.freshness(9301, max_age_minutes=0, db_path=db2)
    check(ok_old is False, "the same fixture is stale at a zero-minute threshold")
    check(canonical.freshness(999999, db_path=db2)[0] is False,
          "an unknown fixture is not fresh")
    os.unlink(db2) if os.path.exists(db2) else None

    section("13. regressions")
    ok, models, _ = ds.validate_statistics({"home": {"corners": 0}})
    check(models["home"].corners == 0, "a genuine zero is still a zero")
    ok, _m, _e = ds.validate_statistics({"home": {"possession": 0.54}})
    check(ok is False, "the 0-1 possession value is still refused")
    ok, _m, _e = ds.validate_fixture(dict(BASE, kickoff_utc="2026-08-01T15:00:00"))
    check(ok is False, "a naive timestamp is still refused")

    print(f"\n{'=' * 62}")
    print(f"DATA CONTRACT CHECKS PASSED: {PASSED}   FAILED: {len(FAILED)}")
    print("=" * 62)
    if FAILED:
        for msg in FAILED:
            print(f"  failed: {msg}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
