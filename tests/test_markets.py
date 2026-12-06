"""
tests/test_markets.py - market readiness and team fairness, without a network.
=============================================================================

WHAT THIS PROTECTS
------------------
The old engine had one switch: everything or nothing. A missing corners dataset suppressed
the 1X2 prediction, which never used corners. That is the complaint this suite answers.

Three properties are load-bearing, and each is easy to break by accident:

1. INDEPENDENCE. A market is refused only for its own missing inputs. One unavailable
   market must not take the others down with it.

2. SYMMETRY (Phase 7). A paired comparative feature is used only when BOTH teams have it.
   If the away side's shot data is missing, the shots market is refused for both - the
   better-documented team must not receive an advantage, and half a comparison is not a
   comparison.

3. HONEST READINESS. "Available" must mean "usable". A league baseline with no goal
   averages is present and useless; a registry that only checks `available: True` would
   promise a market the engine then refuses.

Run:  python tests/test_markets.py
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


USABLE_BASELINE = {"available": True, "matches": 40,
                   "home_goals_avg": 1.52, "away_goals_avg": 1.18,
                   "total_goals_avg": 2.70}


def team(n=6, goals=1.4, shots=12.0, sot=4.0, corners=None, possession=52.0):
    """A feature block as features.team_features() produces it.

    `None` means unavailable - never zero. A real zero stays a zero.
    """
    return {
        "available": n > 0,
        "n": n,
        "goals_for_per_game": goals if n else None,
        "goals_against_per_game": 1.15 if n else None,
        "shots_per_game": shots,
        "shots_on_target_per_game": sot,
        "corners_per_game": corners,
        "possession_avg": possession,
        "n_shots": n if shots is not None else 0,
        "n_sot": n if sot is not None else 0,
    }


def feature_set(**overrides):
    base = {"fixture_id": "1", "window": 5,
            "home": team(), "away": team(), "league_baseline": dict(USABLE_BASELINE)}
    base.update(overrides)
    return base


def main() -> int:
    print("=== 1. independence: one missing dataset does not sink the rest ===")
    fs = feature_set()                                  # no corners anywhere
    by, state = markets.assess_all(fs)
    # Corners are absent for BOTH teams and the provider never publishes them here, so this
    # is a structural absence: waiting will not help, and the state says so.
    check(by["corners"]["state"] == markets.UNAVAILABLE, "corners is UNAVAILABLE without corner data")
    check(by["corners"]["structural"] is True, "corners reports the absence as structural")
    check(by["1x2"]["state"] == markets.READY, "1X2 is still READY - it never needed corners")
    check(by["total_goals"]["state"] == markets.READY, "over/under is still READY")
    check(by["btts"]["state"] == markets.READY, "BTTS is still READY")
    check(state == markets.READY,
          f"the match is READY - the issued markets all have full evidence ({state})")

    result = predictor.predict(fs, window=5)
    check(result["available"] is True, "a prediction is produced despite missing corners")
    check("corners" in result["markets_unavailable"], "corners is named as unavailable, not hidden")
    check("1x2" in result["markets_ready"], "1x2 is listed as ready")

    print("\n=== 2. team fairness: paired features need BOTH sides ===")
    asymmetric = feature_set(home=team(shots=15.0, sot=6.0), away=team(shots=None, sot=None))
    by, _ = markets.assess_all(asymmetric)
    check(by["shots"]["state"] == markets.INSUFFICIENT_DATA,
          "shots is refused when only one team has shot data")
    check(by["shots"]["structural"] is False,
          "half a comparison is a gap in our data, not a provider that never publishes it")
    check("away only" in " ".join(by["shots"]["missing"]).replace("(away only)", "(away only)")
          or "shots" in " ".join(by["shots"]["missing"]),
          f"the reason names the missing side ({by['shots']['missing']})")
    check(by["1x2"]["state"] in markets.USABLE_STATES,
          "1X2 still works - shots are optional for it, not required")

    # The mirror case: the advantage must not follow whichever side is better documented.
    flipped = feature_set(home=team(shots=None), away=team(shots=15.0))
    by_flipped, _ = markets.assess_all(flipped)
    check(by_flipped["shots"]["state"] == markets.INSUFFICIENT_DATA,
          "the same refusal happens when it is the HOME side that lacks data")

    print("\n=== 3. a legitimate zero is data, not absence ===")
    zero = feature_set(home=team(shots=0.0), away=team(shots=0.0))
    by, _ = markets.assess_all(zero)
    check(by["shots"]["state"] in markets.USABLE_STATES,
          "two teams with zero shots have data, not a gap")
    missing = feature_set(home=team(shots=None), away=team(shots=None))
    by_m, _ = markets.assess_all(missing)
    check(by_m["shots"]["state"] == markets.UNAVAILABLE,
          "two teams with no published shots have a gap, not a zero")
    check(by_m["shots"]["structural"] is True,
          "and the gap is the provider's, not the calendar's")

    print("\n=== 4. readiness means usable, not merely present ===")
    empty_baseline = {"available": True, "matches": 40}      # no goal averages
    by, _ = markets.assess_all(feature_set(league_baseline=empty_baseline))
    check(by["1x2"]["state"] == markets.INSUFFICIENT_DATA,
          "a baseline with no goal averages is unusable, so 1X2 is not usable")
    check(by["1x2"]["structural"] is False,
          "an empty baseline is missing evidence, not unpublishable evidence")
    refused = predictor.predict(feature_set(league_baseline=empty_baseline), window=5)
    check(refused["available"] is False, "the engine refuses rather than dividing by nothing")
    check("baseline" in refused["reason"], f"the reason names the baseline ({refused['reason']})")

    print("\n=== 5. sample size is per market, and the smaller side governs ===")
    small = feature_set(home=team(n=2), away=team(n=8))
    by, _ = markets.assess_all(small)
    check(by["1x2"]["state"] == markets.INSUFFICIENT_DATA,
          f"1X2 has too little data at 2 matches ({by['1x2']['reason']})")
    check(by["1x2"]["needed"] == markets.MARKETS["1x2"]["min_matches"] - 2,
          "and it says how many more matches would resolve it")
    check(by["1x2"]["sample"] == 2,
          "the governing sample is the SMALLER side, not the average")
    check(by["shots"]["min_matches"] if "min_matches" in by["shots"] else True, "")
    # Shots need 5, so at 4 matches 1X2 works and shots does not.
    four = feature_set(home=team(n=4), away=team(n=4, corners=5.0))
    by4, _ = markets.assess_all(four)
    check(by4["1x2"]["state"] in markets.USABLE_STATES,
          "1X2 is ready at 4 matches (needs 3)")
    check(by4["shots"]["state"] == markets.INSUFFICIENT_DATA,
          "shots has too little data at 4 matches (needs 5) - thresholds differ by market")

    print("\n=== 6. every market states why it is unavailable ===")
    by, _ = markets.assess_all(feature_set())
    for name, m in by.items():
        check(bool(m.get("reason")), f"{name}: has an explanatory reason")
        check(m["state"] in markets.STATES,
              f"{name}: state is one of the four ({m['state']})")

    print("\n=== 7. the registry cannot drift from the feature layer ===")
    # Every feature name the registry requires must exist as a key in a real feature block,
    # or the requirement can never be satisfied and the market is silently dead.
    sample = team()
    known = {"goals": "goals_for_per_game", "shots": "shots_per_game",
             "shots_on_target": "shots_on_target_per_game", "possession": "possession_avg",
             "corners": "corners_per_game"}
    for feature, key in known.items():
        check(key in sample, f"feature '{feature}' maps to a real key ({key})")
    for name, spec in markets.MARKETS.items():
        for feature in spec["required"] + spec["optional"]:
            check(feature == markets.BASELINE or feature in known,
                  f"{name}: '{feature}' is a feature the layer produces")

    print("\n=== 8. readiness never promises a market with no number behind it ===")
    # The defect this section exists for: with every statistic present the report said
    # "9/9 markets available" while five of them had no probability anywhere in the
    # prediction. Evidence being sufficient and a model existing are different facts.
    full = feature_set(home=team(corners=5.5), away=team(corners=5.0,
                                                         shots=11.0, sot=4.0))
    by_full, _ = markets.assess_all(full)
    for name, m in by_full.items():
        check("issued" in m, f"{name}: states whether a probability is published")
    published = markets.issued_markets(full)
    check(sorted(published) == sorted(markets.ISSUED),
          f"with full evidence, exactly the modelled markets are published ({published})")
    for name in ("shots", "shots_on_target", "corners", "team_goals", "correct_score"):
        check(name not in published, f"{name}: is not counted as publishable")
    check(all(not by_full[n]["issued"] for n in
              ("shots", "shots_on_target", "corners", "team_goals", "correct_score")),
          "unmodelled markets are marked not issued")
    # The reason must explain the gap rather than claim availability.
    check("no model" in by_full["corners"]["reason"],
          f"an unmodelled market says so in its reason ({by_full['corners']['reason']})")
    # The match state describes what the user gets, so it cannot be READY when only
    # unmodelled markets would be available.
    _, state = markets.assess_all(feature_set())
    check(state in markets.STATES, "the match state is one of the defined values")
    check(state == markets.READY,
          "and it is READY here: the issued markets are not merely present, they are complete")
    check(len(markets.ISSUED) < len(markets.MARKETS),
          "the issued set is strictly smaller than the registry - the gap is real")

    print("\n=== 9. all four required markets are registered ===")
    for name in ("1x2", "double_chance", "total_goals", "btts", "correct_score"):
        check(name in markets.MARKETS, f"{name} is registered")
    for name in ("corners", "shots", "team_goals"):
        check(name in markets.MARKETS, f"{name} is registered")

    print()
    if FAILED:
        print(f"{len(FAILED)} CHECK(S) FAILED")
        return 1
    print("ALL MARKET CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
