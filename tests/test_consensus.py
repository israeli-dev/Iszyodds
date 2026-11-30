"""
tests/test_consensus.py - the v5.0.0 trust ladder, proven without a network
===========================================================================

WHAT THIS PROTECTS
------------------
The whole value of v5.0.0 rests on one promise: a number is only called "verified"
when independent sources agree, and anything weaker is labelled and capped. A refactor
could quietly turn "sources disagree" into "take the average" and every test of the
*numerics* would still pass.

So these checks test the EVIDENCE RULES, not the maths:

    1. two independent models that agree          -> consensus-checked
    2. models that also match the open-data anchor -> consensus-verified
    3. models that disagree with the anchor        -> the game is DROPPED (a recorded score
                                                      is not a vote)
    4. models that disagree with each other,
       with no anchor                             -> KEPT as consensus-disputed (v5.1.0),
                                                      majority answer, lowest trust, capped
    5. one model only                              -> consensus-single
   5b. an anchor date no model recalled            -> consensus-verified, no model call needed
    6. impossible values (SOT > shots, goals with
       no shots)                                   -> rejected, never merged
    7. detail fields nobody agrees on stay None     -> never defaulted
    8. the as-of cutoff is respected                -> no future data

NO NETWORK. Every HTTP call in sources.py is monkeypatched, because the sandbox has no
outbound access and, more importantly, a test that needs the internet is not a test -
it is a weather report.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import consensus  # noqa: E402
import sources  # noqa: E402

FAILED: list[str] = []


def check(cond: bool, msg: str) -> None:
    if cond:
        print(f"PASS  {msg}")
    else:
        print(f"FAIL  {msg}")
        FAILED.append(msg)


def game(date, venue, goals, **detail):
    """A minimal recalled game, shaped like normalize_game_lenient()'s output."""
    g = {"date": date, "venue": venue, "opponent": "Somebody", "goals": goals,
         "shots": None, "sot": None, "xg": None, "poss": None,
         "opponent_elo": None, "rest_days": None}
    g.update(detail)
    return g


def real_game(date, venue, goals, shots=12, sot=5, poss=52, xg=1.4, elo=1700, rest=4):
    return game(date, venue, goals, shots=shots, sot=sot, xg=xg, poss=poss,
                opponent_elo=elo, rest_days=rest)


def main() -> int:
    print("=== 1. two independent models that agree -> consensus-checked ===")
    games, report = consensus.merge_sources({
        "ollama": [real_game("2026-11-01", "home", 2)],
        "cloud-llm": [real_game("2026-11-01", "home", 2, shots=14, sot=6)],
    })
    check(len(games) == 1, f"one game merged (got {len(games)})")
    if games:
        check(games[0]["source"] == consensus.CONSENSUS_CHECKED,
              f"labelled {games[0]['source']} (expected consensus-checked)")
        check(set(games[0]["contributors"]) == {"ollama", "cloud-llm"},
              f"both models credited ({games[0]['contributors']})")

    print("\n=== 2. agreement + matching open-data anchor -> consensus-verified ===")
    games, report = consensus.merge_sources(
        {"ollama": [real_game("2026-11-02", "home", 1)],
         "cloud-llm": [real_game("2026-11-02", "home", 1)]},
        anchor_goals={"2026-11-02": 1},
    )
    check(len(games) == 1 and games[0]["source"] == consensus.CONSENSUS_VERIFIED,
          f"labelled {games[0]['source'] if games else 'nothing'} (expected consensus-verified)")
    if games:
        check(games[0]["verify_note"] == "result matches open data",
              f"verify_note explains why: {games[0]['verify_note']}")

    print("\n=== 3. models disagree with the anchor -> game DROPPED, not averaged ===")
    games, report = consensus.merge_sources(
        {"ollama": [real_game("2026-11-03", "home", 3)],
         "cloud-llm": [real_game("2026-11-03", "home", 3)]},
        anchor_goals={"2026-11-03": 0},
    )
    check(games == [], f"game dropped (got {len(games)} games)")
    check(any("open data says" in line for line in report),
          "report names the disagreement so it is visible in the UI")

    print("\n=== 4. models disagree with each other, no anchor -> KEPT as disputed ===")
    # v5.1.0: hiding the match made the app show nothing at all, which is less useful and
    # no more honest. The disagreement is now LABELLED - weakest tier, never verified.
    games, report = consensus.merge_sources({
        "ollama": [real_game("2026-11-04", "home", 2)],
        "cloud-llm": [real_game("2026-11-04", "home", 0)],
    })
    check(len(games) == 1, f"game kept, not hidden (got {len(games)})")
    if games:
        g = games[0]
        check(g["source"] == consensus.CONSENSUS_DISPUTED,
              f"labelled {g['source']} (expected consensus-disputed)")
        check(g["confidence"] == "very low", f"confidence is very low ({g['confidence']})")
        check(g["goals"] in (0, 2), f"a recalled answer is used, not an invention ({g['goals']})")
        check(g["goals_votes"], f"the split is recorded for the UI ({g['goals_votes']})")
    check(any("disagree" in line for line in report), "report names the disagreement")
    check(consensus.sources_disagreed(report), "sources_disagreed() detects it")

    print("\n=== 4b. a clear majority is cross-checked, not disputed ===")
    games, _ = consensus.merge_sources({
        "ollama": [real_game("2026-11-11", "home", 2)],
        "cloud-llm": [real_game("2026-11-11", "home", 2)],
        "third": [real_game("2026-11-11", "home", 0)],
    })
    check(len(games) == 1 and games[0]["source"] == consensus.CONSENSUS_CHECKED,
          f"2 of 3 -> {games[0]['source'] if games else 'nothing'}")
    check(games and games[0]["goals"] == 2, f"the majority answer wins ({games[0]['goals'] if games else None})")

    print("\n=== 4c. three-way disagreement -> disputed, median answer ===")
    games, _ = consensus.merge_sources({
        "a": [real_game("2026-11-12", "home", 0)],
        "b": [real_game("2026-11-12", "home", 1)],
        "c": [real_game("2026-11-12", "home", 3)],
    })
    check(len(games) == 1 and games[0]["source"] == consensus.CONSENSUS_DISPUTED,
          f"all different -> {games[0]['source'] if games else 'nothing'}")
    check(games and games[0]["goals"] == 1, f"median of the votes ({games[0]['goals'] if games else None})")

    print("\n=== 4d. disputed data may never take a full stake ===")
    import v3_logic
    disputed_games = [dict(real_game(f"2026-10-{d:02d}", "home", g),
                           source=consensus.CONSENSUS_DISPUTED)
                      for d, g in ([("x", 0)] and [(2, 3), (9, 2), (16, 3), (23, 2), (25, 3)])]
    verified_games = [dict(real_game(f"2026-10-{d:02d}", "home", 0),
                           source=consensus.CONSENSUS_VERIFIED) for d in (2, 9, 16, 23, 25)]
    check(v3_logic.data_confidence(disputed_games) == "disputed", "data_confidence() says disputed")
    _p, status, _d, _n, _u = v3_logic.predict_v4_3(disputed_games, verified_games, "A", "B", 1000,
                                                   lenient=True)
    stake, label = v3_logic.calculate_bankroll_stake_v4_3(status, 1000)
    check("0.5%" in status and "2%" not in status, f"the SURE status is capped: {status.split('|')[0].strip()}")
    check(stake <= 5.0, f"stake capped at 0.5% ({stake})")

    print("\n=== 5. one model only -> consensus-single (never 'verified') ===")
    games, report = consensus.merge_sources({"ollama": [real_game("2026-11-05", "away", 1)]})
    check(len(games) == 1 and games[0]["source"] == consensus.CONSENSUS_SINGLE,
          f"labelled {games[0]['source'] if games else 'nothing'} (expected consensus-single)")
    if games:
        check(games[0]["confidence"] == "low", f"confidence is low ({games[0]['confidence']})")

    print("\n=== 6. impossible values are rejected, never merged ===")
    impossible = [
        ("sot > shots", game("2026-11-06", "home", 1, shots=3, sot=9)),
        ("goals with zero shots", game("2026-11-07", "home", 2, shots=0, sot=0)),
        ("possession of 250%", game("2026-11-08", "home", 1, shots=9, sot=3, poss=250)),
    ]
    for label, bad in impossible:
        games, report = consensus.merge_sources({"ollama": [bad], "cloud-llm": [bad]})
        check(games == [], f"rejected: {label}")

    print("\n=== 7. detail nobody confirms is flagged, detail nobody has stays None ===")
    # Source A reports the result plus detail; source B reports only the result. The result
    # is confirmed (two sources agree) but the detail is NOT - one model said it, nothing
    # checked it. That difference must stay visible instead of becoming a silent average.
    games, _ = consensus.merge_sources({
        "ollama": [real_game("2026-11-09", "home", 2)],
        "cloud-llm": [game("2026-11-09", "home", 2)],  # same result, no detail at all
    })
    check(len(games) == 1, "the result still merges (it is the part both sources agree on)")
    if games:
        g = games[0]
        check(g.get("shots") == 12, f"the value itself is kept, not thrown away ({g.get('shots')})")
        for f in ("shots", "sot", "xg", "poss"):
            check(f in g["unconfirmed_fields"], f"{f} listed as unconfirmed (checked: <2 sources)")
        check(not any(f in g["missing_fields"] for f in ("shots", "sot", "xg")),
              "fields a source did provide are not also listed as missing")

    games, _ = consensus.merge_sources({
        "ollama": [game("2026-11-10", "home", 1)],      # no detail from anyone
        "cloud-llm": [game("2026-11-10", "home", 1)],
    })
    if games:
        g = games[0]
        check(g.get("shots") is None, "detail no source has stays None (never defaulted)")
        check("shots" in g["missing_fields"],
              f"missing_fields records what nobody knew ({g['missing_fields'][:3]})")

    print("\n=== 8. the open-data anchor honours the as-of cutoff ===")
    # Stub the HTTP layer: TheSportsDB answers with two events, one BEFORE the cutoff and
    # one AFTER it. Only the earlier one may become an anchor.
    def fake_tsdb(date_str):
        return ([{"fixture_id": "tsdb-1", "kickoff": f"{date_str}T12:00:00", "league": "L",
                  "country": "C", "date": f"{date_str} 12:00", "status": "FT",
                  "home": "Arsenal", "away": "Chelsea", "home_id": None, "away_id": None,
                  "home_goals": 2, "away_goals": 0, "source": "thesportsdb"}], "stub")

    original = (sources._tsdb_events, sources._fd_fixtures, sources._tsdb_team_matches)
    sources._tsdb_events = fake_tsdb                      # type: ignore[assignment]
    sources._fd_fixtures = lambda s, e: (None, "stub: no key")  # type: ignore[assignment]
    # The team-history fallback is stubbed too: this check is about the CUTOFF, not about
    # which provider answered. Two matches, one either side of the 2026-11-10 boundary.
    def fake_team_matches(team, before=None, limit=20):
        rows = {"2026-11-09": (2, 0, "home"), "2026-11-12": (1, 1, "home"),
                "2026-10-20": (0, 3, "away")}
        return {d: v for d, v in rows.items() if not before or d < str(before)[:10]}
    sources._tsdb_team_matches = fake_team_matches        # type: ignore[assignment]
    sources._CACHE.clear()
    try:
        anchor = sources.result_anchor("Arsenal", "home", before="2026-11-10T00:00:00", n=5)
        check(all(d < "2026-11-10" for d in anchor),
              f"only pre-cutoff dates anchored ({sorted(anchor)})")
        check(anchor.get("2026-11-09") == 2,
              f"the pre-cutoff match is present with its goals ({sorted(anchor)})")
        check("2026-10-20" not in anchor, "away games are excluded from home form")
        later = sources.result_anchor("Arsenal", "home", before="2026-10-01T00:00:00", n=5)
        check(later == {}, f"an earlier cutoff yields no anchor ({sorted(later)})")
    finally:
        (sources._tsdb_events, sources._fd_fixtures,
         sources._tsdb_team_matches) = original
        sources._CACHE.clear()

    print("\n=== 9. with no FOOTBALL_DATA_KEY the anchor falls back to TheSportsDB ===")
    # This is the difference between "no anchor configured" and "no anchor exists": a user
    # with no free token must still get real anchoring, or every pick silently degrades.
    calls = {"search": 0, "events": 0}
    def fake_tsdb_get(path):
        if path.startswith("searchteams"):
            calls["search"] += 1
            return {"teams": [{"idTeam": "133604"}]}, ""
        if path.startswith("eventslast"):
            calls["events"] += 1
            return {"results": [
                {"dateEvent": "2026-11-05", "intHomeScore": "3", "intAwayScore": "1",
                 "strHomeTeam": "Arsenal", "strAwayTeam": "Chelsea"},
                {"dateEvent": "2026-10-28", "intHomeScore": "0", "intAwayScore": "0",
                 "strHomeTeam": "Everton", "strAwayTeam": "Arsenal"},
                {"dateEvent": "2026-11-20", "intHomeScore": None, "intAwayScore": None,
                 "strHomeTeam": "Arsenal", "strAwayTeam": "Spurs"},
            ]}, ""
        return None, "stub: unexpected path"
    original_get = sources._tsdb_get
    sources._tsdb_get = fake_tsdb_get                     # type: ignore[assignment]
    sources._CACHE.clear()
    try:
        anchor = sources.result_anchor("Arsenal", "home", before="2026-11-10T00:00:00", n=5)
        check(anchor.get("2026-11-05") == 3, f"home win anchored from TheSportsDB ({anchor})")
        check("2026-10-28" not in anchor, "away draw excluded from home form")
        check("2026-11-20" not in anchor, "unfinished event excluded (no score published)")
        check(calls["search"] == 1 and calls["events"] == 1,
              f"one lookup + one history call ({calls})")
    finally:
        sources._tsdb_get = original_get                 # type: ignore[assignment]
        sources._CACHE.clear()

    print("\n=== 10. a form list is only as strong as its WEAKEST game ===")
    # Regression: an earlier version compared the whole set of labels to each level at once,
    # so [verified, checked] matched no branch and was reported as "partial" / tier 3 - i.e.
    # good data was silently thrown away. Weakest-game semantics is the honest rule.
    import v3_logic
    import data_fetcher_v4_3_2 as fetcher
    pairs = [
        (["consensus-verified"], "verified", 0),
        (["consensus-verified", "consensus-checked"], "cross-checked", 1),
        (["consensus-verified", "consensus-single"], "single source", 2),
        (["consensus-checked", "consensus-single"], "single source", 2),
        (["consensus-verified", "synthetic-fallback"], "fabricated", 3),
    ]
    for labels, want_conf, want_tier in pairs:
        games = [{"source": s} for s in labels]
        got_conf = v3_logic.data_confidence(games)
        got_tier = fetcher._data_tier(games)
        check(got_conf == want_conf and got_tier == want_tier,
              f"{labels} -> {got_conf}/tier {got_tier} (expected {want_conf}/tier {want_tier})")

    print()
    if FAILED:
        print(f"{len(FAILED)} CHECK(S) FAILED")
        return 1
    print("ALL CONSENSUS CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
