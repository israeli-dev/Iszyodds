"""
tests/test_market_states.py - the four state names, and nothing else.
=============================================================

WHAT THIS PROTECTS
------------------
Stage 7 renamed the readiness vocabulary to the four names the assignment asks for:

    READY / LIMITED / INSUFFICIENT_DATA / UNAVAILABLE

A rename is easy; keeping the four names MEANING four different things is the work. The
failure mode this suite exists for is drift in either direction: a fifth state creeping back
in (the old `PARTIALLY_READY` described the fixture, not a market, and told nobody anything),
or two of the four collapsing into one because the condition that separates them was never
really implemented.

The pair that matters most is INSUFFICIENT_DATA against UNAVAILABLE. Both mean "no number
for you", and they call for opposite responses:

    INSUFFICIENT_DATA  wait. More matches, or evidence we have not collected yet.
    UNAVAILABLE        do not wait. The provider does not publish this, for anybody.

Telling a user to come back later for corner statistics their provider never records is a
worse answer than saying nothing. Section 2 onward is about keeping those apart.

Run:  python tests/test_market_states.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import markets
import predictor

FAILED: list[str] = []


def check(cond: bool, msg: str) -> None:
    print(("PASS  " if cond else "FAIL  ") + msg)
    if not cond:
        FAILED.append(msg)


BASELINE = {"available": True, "matches": 40, "home_goals_avg": 1.52,
            "away_goals_avg": 1.18, "total_goals_avg": 2.70}


def block(n=6, goals=1.35, against=1.10, shots=None, sot=None, corners=None,
          possession=None):
    """One team's feature block. `None` means unpublished - never zero."""
    return {
        "available": n > 0,
        "n": n,
        "goals_for_per_game": goals if n else None,
        "goals_against_per_game": against if n else None,
        "shots_per_game": shots,
        "shots_on_target_per_game": sot,
        "corners_per_game": corners,
        "possession_avg": possession,
        "n_shots": n if shots is not None else 0,
        "n_sot": n if sot is not None else 0,
    }


def feature_set(home=None, away=None, baseline=None):
    """Default fixture: goals AND shots for both sides, but no corners.

    Full evidence for everything the ISSUED markets ask for, deliberately missing corners -
    so "READY" here means ready, and the one absence in the fixture is the one the tests
    below are about.
    """
    return {"fixture_id": "1", "window": 5,
            "home": home if home is not None else block(shots=12.0, sot=4.0),
            "away": away if away is not None else block(shots=11.0, sot=4.0),
            "league_baseline": BASELINE if baseline is None else baseline}


def main() -> int:
    print("=== 1. the vocabulary is exactly four words, and no fifth ===")
    check(markets.STATES == ("READY", "LIMITED", "INSUFFICIENT_DATA", "UNAVAILABLE"),
          f"STATES is the four names the assignment asks for ({markets.STATES})")
    check(len(markets.STATES) == 4, "there are four of them, not three and not five")
    check(markets.USABLE_STATES == (markets.READY, markets.LIMITED),
          "the usable pair is READY and LIMITED")
    for gone in ("PARTIALLY_READY", "NOT_READY", "ABSTAIN", "READY_WITH_LIMITATIONS"):
        check(not hasattr(markets, gone), f"{gone} is gone, not merely aliased")
    # A module-level alias would have passed `hasattr` but failed here; a leftover string in
    # the code is caught by the grep in test_deploy. This is the runtime guarantee.
    emitted = set()
    for fs in (feature_set(), feature_set(baseline={}), {},
               feature_set(home=block(2), away=block(2)),
               feature_set(home=block(6, corners=5.0), away=block(6, corners=5.0))):
        by, state = markets.assess_all(fs)
        emitted.add(state)
        emitted.update(m["state"] for m in by.values())
    check(emitted <= set(markets.STATES),
          f"every state the module can emit is one of the four ({sorted(emitted)})")

    print("\n=== 2. structural absence is UNAVAILABLE, and it says why ===")
    # No corners for either side: the provider does not publish them for this competition.
    by, _ = markets.assess_all(feature_set())
    corners = by["corners"]
    check(corners["state"] == markets.UNAVAILABLE, f"corners is UNAVAILABLE ({corners['state']})")
    check(corners["structural"] is True, "and the absence is marked structural")
    check("not published" in corners["reason"], f"the reason names the provider ({corners['reason']})")
    check("only" not in corners["reason"],
          "it does not pretend the sample is merely small")

    empty = markets.assess_all({})[0]
    check(empty["1x2"]["state"] == markets.UNAVAILABLE,
          "with no data at all for either side, even 1X2 is UNAVAILABLE")
    check(all(m["structural"] for m in empty.values()),
          "every market agrees, because none of them is waiting on the calendar")

    print("\n=== 3. a thin sample is INSUFFICIENT_DATA, and it says how thin ===")
    by, _ = markets.assess_all(feature_set(home=block(2), away=block(2)))
    one_x_two = by["1x2"]
    check(one_x_two["state"] == markets.INSUFFICIENT_DATA,
          f"1X2 with two matches is INSUFFICIENT_DATA ({one_x_two['state']})")
    check(one_x_two["structural"] is False, "and NOT structural - the calendar will fix it")
    check(one_x_two.get("needed") == 1,
          f"it states that one more match resolves it ({one_x_two.get('needed')})")
    check(one_x_two["sample"] == 2, "the sample it is reporting is the real one")
    check("needs 3" in one_x_two["reason"], f"the reason carries the threshold ({one_x_two['reason']})")
    # The same market, the same provider, a longer history: only the sample changed.
    by_later, _ = markets.assess_all(feature_set(home=block(6), away=block(6)))
    check(by_later["1x2"]["state"] in markets.USABLE_STATES,
          "the SAME market becomes usable once the sample exists - which is the whole "
          "difference from UNAVAILABLE")

    print("\n=== 4. the two are not interchangeable, in either direction ===")
    # A market that is short of data must not be called structural: that would tell a user to
    # stop waiting for data that is one fortnight away.
    thin = markets.assess_market("1x2", feature_set(home=block(2), away=block(2)))
    absent = markets.assess_market("corners", feature_set())
    check(thin["state"] != absent["state"], "thin data and absent data are different states")
    check("needed" in thin and "needed" not in absent,
          "only the fixable one promises a number of matches")
    check(absent["structural"] and not thin["structural"],
          "only the unfixable one carries structural=True")

    print("\n=== 5. half a comparison is our gap, not the provider's ===")
    # One side has shots, the other does not. The provider DOES publish shots - we hold them
    # for one team, so acquisition can close this. Calling it structural would be a lie of
    # the same kind, in the opposite direction.
    half = feature_set(home=block(6, shots=12.0), away=block(6, shots=None))
    by, _ = markets.assess_all(half)
    shots = by["shots"]
    check(shots["state"] == markets.INSUFFICIENT_DATA,
          f"one-sided shots are INSUFFICIENT_DATA, not UNAVAILABLE ({shots['state']})")
    check(shots["structural"] is False, "and not structural")
    check("away team" in shots["reason"], f"the reason names the missing side ({shots['reason']})")
    check(shots.get("side_missing") == ["shots"],
          f"the market records WHICH feature was one-sided ({shots.get('side_missing')})")
    flipped = markets.assess_all(feature_set(home=block(6, shots=None),
                                             away=block(6, shots=12.0)))[0]
    check(flipped["shots"]["state"] == shots["state"],
          "the verdict does not depend on which side is the better-documented one")
    check("home team" in flipped["shots"]["reason"],
          f"and the reason flips with it ({flipped['shots']['reason']})")

    print("\n=== 6. an unusable baseline is a data gap, not an absence ===")
    by, _ = markets.assess_all(feature_set(baseline={"available": True, "matches": 40}))
    check(by["1x2"]["state"] == markets.INSUFFICIENT_DATA,
          f"a baseline with no averages leaves 1X2 insufficient, not unavailable "
          f"({by['1x2']['state']})")
    check(by["1x2"]["structural"] is False,
          "the numbers are missing from a row we have, which is fixable")

    print("\n=== 7. LIMITED means usable on partial inputs ===")
    by, _ = markets.assess_all(feature_set(home=block(6), away=block(6)))
    check(by["1x2"]["state"] == markets.LIMITED,
          f"1X2 on goals alone is LIMITED - shots are optional ({by['1x2']['state']})")
    check(by["1x2"]["optional_missing"] == ["shots", "shots_on_target"],
          f"and it names what it is doing without ({by['1x2'].get('optional_missing')})")
    check(by["1x2"]["issued"] is True, "LIMITED is still a usable state")
    full = markets.assess_all(feature_set(home=block(6, shots=12.0, sot=4.0),
                                          away=block(6, shots=11.0, sot=4.0)))[0]
    check(full["1x2"]["state"] == markets.READY,
          f"with every optional input present it is READY ({full['1x2']['state']})")
    check(not full["1x2"].get("optional_missing"), "and nothing is listed as missing")

    print("\n=== 8. the fixture state: what the whole match can show ===")
    # READY: something issued on complete evidence.
    _, state = markets.assess_all(feature_set())
    check(state == markets.READY, f"issued 1X2 with full evidence -> READY ({state})")

    # LIMITED: something issued, but only on partial inputs.
    _, state = markets.assess_all(feature_set(home=block(6), away=block(6)))
    check(state == markets.LIMITED,
          f"issued 1X2 on goals alone -> LIMITED, matching the market ({state})")

    # INSUFFICIENT_DATA: nothing issued, but the gaps are all fixable.
    _, state = markets.assess_all(feature_set(home=block(2), away=block(2)))
    check(state == markets.INSUFFICIENT_DATA,
          f"two matches of form -> INSUFFICIENT_DATA ({state})")
    _, state = markets.assess_all(feature_set(baseline={}))
    check(state == markets.INSUFFICIENT_DATA,
          f"no usable baseline -> INSUFFICIENT_DATA ({state})")
    _, state = markets.assess_all(feature_set(home=block(2), away=block(2),
                                              baseline={}))
    check(state == markets.INSUFFICIENT_DATA,
          f"two matches and no baseline -> INSUFFICIENT_DATA ({state})")

    # UNAVAILABLE: nothing issued AND nothing waiting would change.
    _, state = markets.assess_all({})
    check(state == markets.UNAVAILABLE, f"no data at all -> UNAVAILABLE ({state})")

    check(state in markets.STATES, "the fixture state uses the same four words")

    print("\n=== 9. a fixture is not 'unavailable' while waiting still helps ===")
    # The bug the first draft of this rule had: it said UNAVAILABLE whenever ANY market was
    # structural. Here the shot statistics are genuinely unpublishable, but the 1X2 gap is
    # one match away from closing. Telling this user "unavailable" would be false.
    mixed = feature_set(home=block(2), away=block(2))          # thin form, no shots
    by, state = markets.assess_all(mixed)
    check(by["1x2"]["state"] == markets.INSUFFICIENT_DATA, "the 1X2 gap is fixable")
    check(by["corners"]["state"] == markets.UNAVAILABLE, "the corners gap is not")
    check(state == markets.INSUFFICIENT_DATA,
          f"so the fixture is INSUFFICIENT_DATA - not hopeless ({state})")

    print("\n=== 10. readiness is not issuance ===")
    # Every statistic a market could want, present. Corners is READY. No corners probability
    # exists in this engine, so nothing is published for it - and the report says both.
    everything = feature_set(home=block(6, shots=13.0, sot=5.0, corners=6.0),
                             away=block(6, shots=11.0, sot=4.0, corners=5.0))
    by, _ = markets.assess_all(everything)
    check(by["corners"]["state"] == markets.READY,
          f"corners is READY with full corner data ({by['corners']['state']})")
    check(by["corners"]["issued"] is False,
          "and is still NOT issued - no model computes it")
    check("no model" in by["corners"]["reason"],
          f"the reason says so rather than claiming a number ({by['corners']['reason']})")
    published = markets.issued_markets(everything)
    ready = markets.ready_markets(everything)
    check(sorted(published) == sorted(markets.ISSUED),
          f"issued markets are exactly the modelled ones ({sorted(published)})")
    check(len(ready) > len(published),
          f"more markets are READY than are issued ({len(ready)} vs {len(published)})")
    check(set(published) <= set(ready), "nothing is issued that is not also ready")

    print("\n=== 11. the engine refuses coherently, and a refusal is not an exception ===")
    refused = predictor.predict(feature_set(home=block(2), away=block(2)), window=5)
    check(refused["available"] is False, "two matches of form produce no prediction")
    check(refused.get("match_state") in markets.STATES,
          f"the refusal carries a state from the same four ({refused.get('match_state')})")
    check(refused["match_state"] == markets.INSUFFICIENT_DATA,
          "and it is the fixable one, matching the assessment above")
    ok = predictor.predict(feature_set(), window=5)
    check(ok["available"] is True, "a usable fixture still predicts despite no corner data")
    check(ok.get("match_state") in markets.STATES,
          f"the successful prediction carries a state too ({ok.get('match_state')})")
    check("corners" in ok["markets_unavailable"], "and names what it could not do")

    print()
    if FAILED:
        print(f"{len(FAILED)} CHECK(S) FAILED")
        for msg in FAILED:
            print("  - " + msg)
        return 1
    print("MARKET STATE CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
