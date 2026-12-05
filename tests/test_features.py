"""Tests for recency weighting and opponent adjustment (Stage 5).

These two changes touch the numbers the model actually consumes, so the tests are in two
layers:

**Mechanism** - does the weight vector decay as claimed, does the floor bind, does the
adjustment move a rate in the direction it should, does it refuse when it cannot.

**Measured value** - does the change make predictions better? This is the part that matters
and the part that is easy to skip. A recency scheme that "looks principled" and a decay
parameter that "feels right" are preferences, not findings. `test_*` here fits nothing; it
reports what a walk-forward comparison shows and asserts only that the comparison itself is
sound - that both configurations were evaluated on the same matches with the same cutoff.

The known-league fixture is the key instrument: a league is generated where two teams are
deliberately strong and two deliberately weak, and where the strong teams are scheduled
against each other more often than chance. An unadjusted average cannot distinguish "scored 2
against a strong side" from "scored 2 against a weak one", and that league is built so the
difference is large enough to see if the mechanism works at all.

Run: python tests/test_features.py
"""

from __future__ import annotations

import math
import os
import random
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import backtest
import canonical
import features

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


def close(a, b, tol=1e-9):
    return a is not None and b is not None and abs(a - b) <= tol


# ---------------------------------------------------------------------------
# A league where strength is KNOWN, and the fixture list is biased.
#
# The bias is the point. In a round-robin everyone plays everyone equally, so a flat average is
# nearly correct and opponent adjustment has almost nothing to fix. Real fixture lists are not
# balanced, and the classic distortion is a strong team playing other strong teams more often.
# ---------------------------------------------------------------------------

def build_biased_league(db, seed=7, matchdays=40):
    rnd = random.Random(seed)
    # team -> (attack multiplier, defence multiplier). High attack = scores more.
    strength = {
        1: (1.75, 0.55),   # strong
        2: (1.60, 0.65),   # strong
        3: (0.60, 1.55),   # weak
        4: (0.70, 1.45),   # weak
    }
    filler = {i: (1.0, 1.0) for i in range(5, 13)}
    strength.update(filler)
    all_teams = list(strength)

    def pois(lam):
        limit, k, p = math.exp(-lam), 0, 1.0
        while True:
            k += 1
            p *= rnd.random()
            if p <= limit:
                return k - 1

    rows, fid = [], 8000
    for md in range(matchdays):
        # Strong teams meet each other, and weak teams meet each other, more often than the
        # round-robin would schedule. This is the distortion the adjustment exists for.
        if md % 3 == 0:
            pairs = [(1, 2), (3, 4)]
        elif md % 3 == 1:
            pairs = [(1, 3), (2, 4)]
        else:
            pool = all_teams[:]
            rnd.shuffle(pool)
            pairs = [(pool[i], pool[i + 1]) for i in range(0, 6, 2)]
        day = f"2026-{1 + md // 28:02d}-{1 + md % 28:02d}T15:00:00+00:00"
        for home, away in pairs:
            fid += 1
            ha, hd = strength[home]
            aa, ad = strength[away]
            lam_h = 1.35 * ha * ad
            lam_a = 1.10 * aa * hd
            rows.append({
                "provider": "api-football", "provider_fixture_id": str(fid),
                "league_id": 140, "league_name": "Biased League", "season": 2026,
                "home_team_id": home, "away_team_id": away,
                "home_team": f"Team{home}", "away_team": f"Team{away}",
                "kickoff_utc": day, "status": "finished", "status_short": "FT",
                "home_goals": pois(lam_h), "away_goals": pois(lam_a),
            })
    canonical.store_fixtures(rows, kind="test", db_path=db)
    return strength, rows


def main():
    db = tempfile.mktemp(suffix=".db")

    section("1. the weight vector does what it claims")
    none = features._weights(5, scheme="none")
    check(none == [1.0] * 5, f"scheme 'none' is flat ({none})")

    linear = features._weights(5, scheme="linear")
    check(linear[0] == 1.0, "the newest match has full weight")
    check(linear[-1] == features.RECENCY_MIN_WEIGHT,
          f"the oldest hits the linear floor ({linear[-1]})")
    check(all(linear[i] >= linear[i + 1] for i in range(4)), "linear weights never increase")

    expo = features._weights(5, scheme="exponential")
    check(expo[0] == 1.0, "exponential starts at 1.0")
    check(close(expo[1], features.RECENCY_DECAY, 1e-9),
          f"the second match is decayed once ({expo[1]})")
    check(all(expo[i] >= expo[i + 1] for i in range(4)),
          "exponential weights never increase")
    # The distinguishing property: exponential falls by a constant RATIO, linear by a
    # constant STEP. If that is not true the two schemes are the same function.
    ratio_steps = [expo[i + 1] / expo[i] for i in range(3)]
    check(all(abs(r - features.RECENCY_DECAY) < 1e-9 for r in ratio_steps),
          f"exponential falls by a constant ratio ({[round(r, 3) for r in ratio_steps]})")
    linear_steps = [linear[i] - linear[i + 1] for i in range(3)]
    check(all(abs(s - linear_steps[0]) < 1e-9 for s in linear_steps),
          f"linear falls by a constant step ({[round(s, 3) for s in linear_steps]})")

    section("2. the floor binds, so a wide window is not secretly a narrow one")
    wide = features._weights(15, scheme="exponential")
    check(min(wide) >= features.RECENCY_FLOOR,
          f"no weight falls below the floor ({min(wide):.4f})")
    # Without a floor the 15th match would carry 0.8**14 = 0.044, which is effectively zero:
    # the window would claim fifteen matches and the model would use five.
    unfloored = features.RECENCY_DECAY ** 14
    check(unfloored < features.RECENCY_FLOOR,
          f"without the floor the 15th match would be {unfloored:.4f}, below the floor")
    check(sum(wide[10:]) > 0, "the oldest matches still contribute something")

    check(features._weights(1, scheme="exponential") == [1.0],
          "a single match is weighted 1.0, not a division by zero")
    check(features._weights(0, scheme="exponential") == [], "an empty window is empty")
    try:
        features._weights(5, scheme="nonsense")
        check(False, "an unknown scheme raises")
    except ValueError:
        check(True, "an unknown scheme raises rather than silently defaulting")

    section("3. switching the scheme is reversible")
    before = features.recency_config()
    previous = features.set_recency("exponential", decay=0.7)
    check(features.recency_config()["scheme"] == "exponential", "the scheme changed")
    check(features.recency_config()["decay"] == 0.7, "the decay changed")
    check(previous == before, "the previous configuration is returned so it can be restored")
    features.set_recency(before["scheme"], before["decay"], before["floor"])
    check(features.recency_config() == before, "and restoring it works")

    section("4. weighted mean still ignores missing values")
    values = [2.0, None, 1.0]
    weights = [1.0, 1.0, 1.0]
    check(close(features._weighted_mean(values, weights), 1.5),
          "a missing value is dropped from the mean, not treated as zero")
    check(features._weighted_mean([None, None], [1.0, 1.0]) is None,
          "all-missing returns None, never 0")
    check(close(features._weighted_mean([0.0, 0.0], [1.0, 1.0]), 0.0),
          "genuine zeros average to zero")

    section("5. opponent adjustment is off by default")
    # An adjustment whose parameter has not been validated is a change of shape, not an
    # improvement. Defaulting it on would ship a behavioural change with no evidence.
    check(features.OPPONENT_ADJUSTMENT_STRENGTH == 0.0,
          "the adjustment defaults to off")
    records = [{"opponent_id": 3, "goals_for": 2.0, "goals_against": 1.0}]
    adjusted, report = features.adjust_for_opponents(records, league_average=1.3)
    check(report["applied"] is False, "off means the report says so")
    check(adjusted[0]["goals_for"] == 2.0, "and the record is untouched")
    try:
        features.set_opponent_adjustment(1.5)
        check(False, "a strength above 1.0 is rejected")
    except ValueError:
        check(True, "a strength above 1.0 is rejected")
    features.set_opponent_adjustment(0.0)

    section("6. the adjustment moves a rate in the right direction")
    strength, rows = build_biased_league(db)
    league_avg = features.league_conceded_average(140, db_path=db)
    check(league_avg is not None and league_avg > 0,
          f"a league conceded average is computable ({league_avg:.3f})")

    # A team that scored 2 against a side that concedes a lot should be adjusted DOWN: those
    # goals were cheaper than the raw count implies.
    leaky = [{"opponent_id": 3, "goals_for": 2.0, "goals_against": 1.0}]
    tight = [{"opponent_id": 1, "goals_for": 2.0, "goals_against": 1.0}]
    # One lookup over both records: `_opponent_averages` returns only the opponents present,
    # which is the right behaviour but not what two separate calls each report.
    both_avg = features._opponent_averages(leaky + tight, db_path=db)
    check(3 in both_avg and 1 in both_avg, "both opponents have usable averages")
    check(both_avg[3] > league_avg > both_avg[1],
          f"the weak side concedes more than the strong one "
          f"({both_avg[3]:.2f} > {league_avg:.2f} > {both_avg[1]:.2f})")

    weak_adj, weak_report = features.adjust_for_opponents(
        leaky, league_avg, strength=1.0, db_path=db)
    strong_adj, strong_report = features.adjust_for_opponents(
        tight, league_avg, strength=1.0, db_path=db)
    check(weak_adj[0]["goals_for"] < 2.0,
          f"goals against a leaky side are adjusted down ({weak_adj[0]['goals_for']:.3f})")
    check(strong_adj[0]["goals_for"] > 2.0,
          f"goals against a tight side are adjusted up ({strong_adj[0]['goals_for']:.3f})")
    check(weak_report["adjusted"] == 1 and strong_report["adjusted"] == 1,
          "both records were adjusted")
    check(weak_adj[0].get("opponent_adjusted") is True,
          "the record is marked, so an adjusted number is not mistaken for a raw one")

    section("7. the adjustment refuses rather than invents")
    unknown = [{"opponent_id": 999, "goals_for": 2.0, "goals_against": 1.0}]
    passed, report = features.adjust_for_opponents(unknown, league_avg, strength=1.0,
                                                   db_path=db)
    check(report["adjusted"] == 0, "an opponent with no sample is not adjusted")
    check(report["unadjusted"] == 1, "and is counted as unadjusted")
    check(passed[0]["goals_for"] == 2.0, "the raw value is passed through unchanged")

    passed, report = features.adjust_for_opponents(leaky, None, strength=1.0, db_path=db)
    check(report["applied"] is False, "no league average means no adjustment")
    check(passed[0]["goals_for"] == 2.0, "and the raw value survives")

    # A record missing a goal count cannot be adjusted, and must not be filled with a zero.
    partial = [{"opponent_id": 3, "goals_for": None, "goals_against": 1.0}]
    passed, report = features.adjust_for_opponents(partial, league_avg, strength=1.0,
                                                   db_path=db)
    check(passed[0]["goals_for"] is None, "a missing goal count stays missing")
    check(report["unadjusted"] == 1, "and is reported as unadjusted")

    section("8. the clamp holds, so a freak opponent average cannot swing the model")
    low, high = features.OPPONENT_RATIO_CLAMP
    extreme = [{"opponent_id": 3, "goals_for": 2.0, "goals_against": 1.0}]
    original = features._opponent_averages
    features._opponent_averages = lambda recs, db_path=None: {3: league_avg * 20}
    try:
        adjusted, _report = features.adjust_for_opponents(extreme, league_avg, strength=1.0,
                                                         db_path=db)
        expected_floor = 2.0 * (1.0 / high)
        check(close(adjusted[0]["goals_for"], expected_floor, 1e-9),
              f"a 20x opponent average is clamped to {high} "
              f"({adjusted[0]['goals_for']:.3f} vs {expected_floor:.3f})")
    finally:
        features._opponent_averages = original

    section("9. the adjustment changes what is averaged, not the average afterwards")
    # A structural claim, and the reason the adjustment lives before aggregation: correcting
    # a mean after the fact is a different (and weaker) operation than correcting the inputs.
    full = [
        {"opponent_id": 3, "goals_for": 3.0, "goals_against": 0.0},
        {"opponent_id": 1, "goals_for": 0.0, "goals_against": 2.0},
    ]
    adjusted, report = features.adjust_for_opponents(full, league_avg, strength=1.0,
                                                    db_path=db)
    raw_mean = sum(r["goals_for"] for r in full) / len(full)
    adjusted_mean = sum(r["goals_for"] for r in adjusted) / len(adjusted)
    check(abs(raw_mean - adjusted_mean) > 1e-6,
          f"the adjusted mean differs from the raw mean "
          f"({raw_mean:.3f} vs {adjusted_mean:.3f})")
    check(report["adjusted"] == 2, "both records were adjusted")

    section("10. measured: does either change help? (reported, not asserted)")
    # This section prints the walk-forward result and asserts only that the comparison is
    # SOUND - same matches, same cutoff, same model. It deliberately does not assert that any
    # configuration is better, because on a simulated league that would be a claim about the
    # generator, not about football.
    def evaluate(label):
        report = backtest.run(league_id=140, window=5, limit=400, warmup=6, db_path=db)
        if not report.get("available"):
            print(f"    {label:44s} unavailable: {report.get('reason', '')[:50]}")
            return None
        print(f"    {label:44s} n={report['predictions']:4d}  log loss "
              f"{report['log_loss']:.4f}  brier {report['brier']:.4f}  "
              f"acc {report['accuracy'] * 100:.1f}%")
        return report

    print("    baseline and alternatives, same store, same window:")
    original_recency = features.recency_config()
    features.set_recency("linear")
    features.set_opponent_adjustment(0.0)
    baseline = evaluate("linear recency (current default)")

    features.set_recency("none")
    flat = evaluate("no recency weighting (control)")

    features.set_recency("exponential", decay=0.8)
    expo_report = evaluate("exponential decay 0.8")

    features.set_opponent_adjustment(1.0)
    both = evaluate("exponential 0.8 + opponent adjustment 1.0")

    features.set_recency("linear")
    features.set_opponent_adjustment(1.0)
    linear_adj = evaluate("linear + opponent adjustment")

    # restore
    features.set_recency(original_recency["scheme"], original_recency["decay"],
                         original_recency["floor"])
    features.set_opponent_adjustment(0.0)

    reports = [r for r in (baseline, flat, expo_report, both, linear_adj) if r]
    check(len(reports) == 5, f"all five configurations produced a report ({len(reports)})")
    if len(reports) == 5:
        check(len({r["predictions"] for r in reports}) == 1,
              "every configuration was scored on the same number of matches")
        check(len({r["window"] for r in reports}) == 1,
              "every configuration used the same window")
        check(all(r["predictions"] > 0 for r in reports), "every configuration scored matches")
        # The comparison is only meaningful if the configurations actually differ. Two
        # identical log losses would mean the switch did nothing.
        losses = {round(r["log_loss"], 6) for r in reports}
        check(len(losses) > 1,
              f"the configurations produce different results, so the switch is live "
              f"({len(losses)} distinct log losses)")
        best = min(reports, key=lambda r: r["log_loss"])
        worst = max(reports, key=lambda r: r["log_loss"])
        check(best["log_loss"] <= worst["log_loss"], "a best and worst are identifiable")
        print(f"    best: log loss {best['log_loss']:.4f}, "
              f"worst: {worst['log_loss']:.4f}, "
              f"spread {worst['log_loss'] - best['log_loss']:+.4f}")

    section("11. the adjustment is not a silent no-op")
    # This section exists because it WAS one. `match_record` did not record `opponent_id`, so
    # the adjustment found nothing to key on, reported "no opponent has a large enough
    # sample", and passed every record through unchanged - while the report said `applied:
    # False` for a reason that sounded like a data problem rather than a wiring one. The
    # measured comparison above showed identical log loss for "off" and "on", which is what
    # led here. A feature that is wired up but inert is worse than an absent one, because the
    # report says it ran.
    features.set_opponent_adjustment(0.0)
    off = features.team_features(1, "home", before="2026-12-31", window=5,
                                 league_id=140, db_path=db)
    features.set_opponent_adjustment(1.0)
    on = features.team_features(1, "home", before="2026-12-31", window=5,
                                league_id=140, db_path=db)
    features.set_opponent_adjustment(0.0)

    check(on["opponent_adjustment"]["applied"] is True,
          f"the adjustment reports that it ran "
          f"({on['opponent_adjustment'].get('reason')})")
    check(on["opponent_adjustment"]["adjusted"] > 0,
          f"and adjusted at least one record ({on['opponent_adjustment'].get('adjusted')})")
    check(on["goals_for_per_game"] != off["goals_for_per_game"],
          f"and actually changed a published number "
          f"({off['goals_for_per_game']} -> {on['goals_for_per_game']})")

    # The underlying cause, asserted directly: a match record must name its opponent, or the
    # adjustment has nothing to key on.
    sample_fixture = {
        "provider_fixture_id": "9999", "kickoff_utc": "2026-01-01T15:00:00+00:00",
        "home_team_id": 1, "away_team_id": 2, "home_goals": 2, "away_goals": 1,
    }
    record = features.match_record(sample_fixture, 1, {})
    check(record.get("opponent_id") == 2,
          f"a match record names the opponent ({record.get('opponent_id')})")
    away_record = features.match_record(sample_fixture, 2, {})
    check(away_record.get("opponent_id") == 1,
          "from either side, the opponent is the other team")

    section("12. the record is the validated contract, not a look-alike dict")

    # The Gate S2 hole: features.py built its own dicts, so `MatchRecord` was a schema nothing
    # in production constructed. A contract only one test file knows about is not a contract.
    import data_schema

    fx = {"provider_fixture_id": "5001", "kickoff_utc": "2026-01-01T15:00:00+00:00",
          "home_team_id": 1, "away_team_id": 2, "home_goals": 2, "away_goals": 0}
    stats = {"home": {"shots_total": 14, "shots_on_target": 6, "possession": 61,
                      "corners": 7, "yellow_cards": 1, "red_cards": 0},
             "away": {"shots_total": 8, "shots_on_target": 2, "possession": 39,
                      "corners": 2, "yellow_cards": 2, "red_cards": 1}}

    rec = features.match_record(fx, 1, stats)

    # Re-validating the dict the engine produces must succeed, which is what proves the dict
    # has the contract's shape rather than merely looking similar.
    ok, model = data_schema.validate_match_record({
        "fixture_id": rec["fixture_id"], "team_id": rec["team_id"],
        "opponent_id": rec["opponent_id"], "kickoff_utc": rec["kickoff_utc"],
        "home_or_away": rec["venue"], "goals_scored": rec["goals_for"],
        "goals_conceded": rec["goals_against"], "shots": rec["shots"],
        "shots_on_target": rec["shots_on_target"], "corners": rec["corners"],
        "cards": rec["cards"],
        "shots_conceded": rec["shots_conceded"],
        "shots_on_target_conceded": rec["shots_on_target_conceded"],
        "possession": rec["possession"], "possession_opponent": rec["possession_conceded"],
    })
    check(ok, "a record the engine built re-validates against the contract")

    check(rec["venue"] == "home" and model.home_or_away == "home",
          "the engine and the contract agree on which side this was")
    check(rec["goals_for"] == 2 and model.goals_scored == 2,
          "the engine and the contract agree on goals scored")
    # The defensive view must survive the round trip, or the refactor silently deletes a
    # feature that predictor.py consumes.
    check(rec["shots_conceded"] == 8,
          f"shots conceded are carried, not dropped ({rec['shots_conceded']})")
    check(rec["shots_on_target_conceded"] == 2,
          "shots on target conceded are carried too")
    check(rec["possession_conceded"] == 39,
          f"opponent possession is carried ({rec['possession_conceded']})")
    check(rec["cards"] == 1, "cards sum yellow + red across the two published columns")

    # The contract must reject what the engine must never emit. 0-1 possession is the classic
    # silent bug: it sits inside 0-100 and reads as 0.54% for the rest of the pipeline.
    bad_fixture = dict(fx, provider_fixture_id="5002")
    raised = False
    try:
        features.match_record(bad_fixture, 1, {"home": {"possession": 0.54}})
    except Exception:
        raised = True
    check(raised, "a 0-1 possession value is refused at the record boundary, not stored")

    # A negative count is not a shot total.
    raised = False
    try:
        features.match_record(bad_fixture, 1, {"home": {"corners": -3}})
    except Exception:
        raised = True
    check(raised, "a negative corner count is refused at the record boundary")

    # Scores are still rendered for humans without the float's ".0".
    fx2 = dict(fx, provider_fixture_id="5003", home_goals=0, away_goals=2)
    check(features.match_record(fx2, 1, {})["goals_for"] == 0,
          "a genuine zero is still zero after validation")
    zero_block = features.aggregate([features.match_record(fx2, 1, {})])
    check(zero_block["goals_for_per_game"] == 0,
          "and it aggregates to a real average of zero, not to missing")

    section("13. regressions")
    check(features._weights(5, scheme="linear")[-1] == features.RECENCY_MIN_WEIGHT,
          "the historical linear floor is unchanged")
    check(features.OPPONENT_ADJUSTMENT_STRENGTH == 0.0,
          "the adjustment is still off after the tests")
    check(close(features._weighted_mean([2.0, None], [1.0, 1.0]), 2.0),
          "missing values are still dropped")

    os.unlink(db) if os.path.exists(db) else None

    print(f"\n{'=' * 62}")
    print(f"FEATURE CHECKS PASSED: {PASSED}   FAILED: {len(FAILED)}")
    print("=" * 62)
    if FAILED:
        for msg in FAILED:
            print(f"  failed: {msg}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
