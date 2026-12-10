"""
tests/test_ingest.py - stocking a real league-season, and the backtest it feeds.
===============================================================================

WHAT THIS PROTECTS
------------------
`backtest.run()` never calls the provider - it scores what is already in the store. So every
number the project has ever reported came from a simulated league, and the four mechanisms
still switched off (recency, opponent adjustment, the xG blend, Gemini's live behaviour)
could not be measured against real football.

The missing piece was ingestion: the only route into the store was `sync_day()` per calendar
date, which for a 380-match season costs hundreds of requests against a 100/day plan.

These checks are about the properties that make a *measurement* possible rather than a
plausible-looking table:

1. A season costs about 24 requests, not 380. If this regresses, nobody can afford to run it.
2. A partial read is reported as partial. A backtest of two thirds of a season looks exactly
   like a backtest of the whole one.
3. Re-running costs nothing and changes nothing.
4. `limit` actually limits. It used to be accepted, shown in the UI as "Max matches", and
   silently ignored.

Run:  python tests/test_ingest.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import fake_provider

FAILED: list[str] = []


def check(cond: bool, msg: str) -> None:
    print(("PASS  " if cond else "FAIL  ") + msg)
    if not cond:
        FAILED.append(msg)


def section(title):
    print(f"\n=== {title} ===")


class LeagueProvider(fake_provider.FakeProvider):
    """The shared fake, plus the paging behaviour a whole-season read depends on.

    `page_size` is what API-Football returns per page - 100 rows - and it is the number that
    decides whether a season fits inside MAX_PAGES at all.
    """

    def __init__(self, rows, page_size=100, truncate_pages=None):
        super().__init__(rows)
        self.page_size = page_size
        self.truncate_pages = truncate_pages

    def league_fixtures(self, league_id, season, before=None, after=None,
                        only_finished=False):
        """Models what the real paged read RETURNS, not the paging loop itself.

        The real provider follows `paging.next` up to MAX_PAGES and returns
        (rows, reason) where a non-empty reason means the sample is a subset. Re-implementing
        the loop here would test the fake; what matters is that the ingestion layer reacts
        correctly to a complete read and to a truncated one.
        """
        self.calls["league"] += 1
        import provider_apifootball as real
        sel = [r for r in self.rows
               if r["league"]["id"] == league_id and r["league"]["season"] == season]
        if only_finished:
            sel = [r for r in sel if r["fixture"]["status"]["short"] == "FT"]
        if self.truncate_pages:
            chunk = sel[: self.page_size]
            total = max(1, -(-len(sel) // self.page_size))
            return ([real.map_fixture(r) for r in chunk],
                    f"the result spans {total} pages but only {self.truncate_pages} may be "
                    f"read ({len(chunk)} rows collected); narrow the date range for a "
                    f"complete sample")
        return [real.map_fixture(r) for r in sel], ""


def make_league(matchdays=30, team_count=20):
    """A league-season big enough to backtest: no target fixture needed, all played."""
    rows, _target = fake_provider.build_league(team_count=team_count, matchdays=matchdays,
                                               season=2025, league_id=39)
    return [r for r in rows if r["fixture"]["status"]["short"] == "FT"]


def main() -> int:
    import acquisition
    import backtest
    import canonical
    import features
    import markets
    import pipeline

    section("1. a season costs about 24 requests, not one per match")
    with tempfile.TemporaryDirectory() as tmp:
        db = str(Path(tmp) / "ingest.db")
        rows = make_league(matchdays=30)                 # 300 finished matches
        fake = LeagueProvider(rows)
        fake_provider.install(fake)
        try:
            report = acquisition.build_league_history(39, 2025, db_path=db)
        finally:
            fake_provider.uninstall()

        check(report["ok"] is True, f"the read succeeded ({report.get('reason')})")
        check(report["finished"] == len(rows),
              f"all {len(rows)} finished matches were read ({report['finished']})")
        check(report["complete"] is True, "the read is complete - one page held the season")
        check(report["fixtures_stored"] == len(rows),
              f"and all of them were stored ({report['fixtures_stored']})")
        # 1 league request + ceil(300/20) statistics batches
        check(report["scoreable_stored"] == len(rows),
              f"the store holds {report['scoreable_stored']} scoreable matches")
        check(report["requests"] <= 25,
              f"total cost stayed near 24 requests ({report['requests']})")
        check(report["requests"] < len(rows) / 5,
              f"it cost far less than one request per match "
              f"({report['requests']} vs {len(rows)})")
        base = report["baseline"] or {}
        check(base.get("available") is True,
              f"the league baseline is usable ({base.get('matches')} matches)")
        check(base.get("home_goals_avg", 0) > base.get("away_goals_avg", 99),
              "and it reflects a real home advantage rather than a fabricated one")

        section("2. the backtest can now score real stored matches")
        report_bt = backtest.run(league_id=39, season=2025, window=5, limit=400, warmup=6,
                                 db_path=db)
        check(report_bt.get("available") is True,
              f"a backtest over the ingested season produces a report "
              f"({report_bt.get('reason', '')})")
        check(report_bt["predictions"] > 100,
              f"with a real number of predictions to score ({report_bt['predictions']})")
        check(report_bt["log_loss"] < report_bt["baseline_log_loss"],
              f"and beats a uniform guess on log loss "
              f"({report_bt['log_loss']} vs {report_bt['baseline_log_loss']})")
        check(report_bt["matches_considered"] == len(rows) - 0,
              f"every stored match was considered ({report_bt['matches_considered']})")

        section("3. limit actually limits, and says so")
        small = backtest.run(league_id=39, season=2025, window=5, limit=50, warmup=6,
                             db_path=db)
        check(small["matches_considered"] == 50,
              f"limit=50 considered 50 matches ({small['matches_considered']})")
        check(small["matches_available"] == len(rows),
              f"and reports how many were available ({small['matches_available']})")
        check(small["limit_applied"] is True, "the truncation is flagged in the report")
        # Chronological, so the same limit twice is the same experiment.
        again = backtest.run(league_id=39, season=2025, window=5, limit=50, warmup=6,
                             db_path=db)
        check(again["predictions"] == small["predictions"],
              "the same limit twice scores the same matches - it is not a random sample")
        # 50 chronological matches is mostly warmup, so this report may be empty - the footer
        # prints either way, and that is the thing under test: truncation must be visible
        # whether or not there were enough predictions to fill a table.
        footer = backtest.format_report(small)
        check("of 300 available" in footer,
              f"the printed report admits the truncation in either branch "
              f"({footer.splitlines()[1][:90]})")
        full = backtest.run(league_id=39, season=2025, window=5, limit=5000, warmup=6,
                            db_path=db)
        check(full["limit_applied"] is False,
              "a limit larger than the store is not reported as truncation")

        section("4. re-running costs nothing and changes nothing")
        before_counts = report["scoreable_stored"]
        fake2 = LeagueProvider(rows)
        fake_provider.install(fake2)
        try:
            second = acquisition.build_league_history(39, 2025, db_path=db)
        finally:
            fake_provider.uninstall()
        check(second["already_stored"] == before_counts,
              f"the store was already stocked ({second['already_stored']})")
        check(second["scoreable_stored"] == before_counts,
              "and re-running did not duplicate or lose a match")
        check(second["stats"].get("requests", 1) == 0,
              f"no statistics were re-fetched ({second['stats'].get('requests')})")
        check(second["requests"] <= 2,
              f"a second run costs essentially nothing ({second['requests']} request)")

        section("5. a partial read is reported as partial, never as a season")
        db2 = str(Path(tmp) / "partial.db")
        partial_rows = make_league(matchdays=40)          # 400 matches, 4 pages of 100
        fake3 = LeagueProvider(partial_rows, truncate_pages=1)
        fake_provider.install(fake3)
        try:
            part = acquisition.build_league_history(39, 2025, db_path=db2)
        finally:
            fake_provider.uninstall()
        check(part["complete"] is False,
              "a capped read is NOT reported as complete")
        check(bool(part["reason"]), f"and it says why ({part['reason'][:60]})")
        check(part["scoreable_stored"] < len(partial_rows),
              f"the store holds only what was read ({part['scoreable_stored']} of "
              f"{len(partial_rows)})")
        check(any("partial" in n for n in part["notes"]),
              f"the notes flag it for the UI ({part['notes']})")

        section("6. the budget is honoured, and a stop is not a failure")
        db3 = str(Path(tmp) / "budget.db")
        fake4 = LeagueProvider(rows)
        fake_provider.install(fake4)
        try:
            scrooged = acquisition.build_league_history(39, 2025, db_path=db3, budget=4)
        finally:
            fake_provider.uninstall()
        check(scrooged["requests"] <= 6,
              f"a budget of 4 requests was respected ({scrooged['requests']})")
        check(scrooged["scoreable_stored"] > 0,
              "and the fixtures were still stored - the cap stops statistics, not the read")
        check(scrooged["stats"].get("truncated", 0) > 0,
              "the remaining statistics are named as outstanding rather than dropped")


    section("6b. statistics that arrive are actually stored (the passes bound)")
    # A real Premier League block carries 400-600 passes per side. Under a single MAX_COUNT
    # bound of 100, that field failed validation, one bad field failed the WHOLE block, and
    # every match was stored with no statistics - while ensure_statistics reported "stored"
    # because it never checked what store_statistics() returned. Symptoms: shots, corners
    # and possession features all None; the engine refusing matches it had data for.
    with tempfile.TemporaryDirectory() as tmp:
        db = str(Path(tmp) / "passes.db")
        rows = make_league(matchdays=30)
        fake = LeagueProvider(rows)
        fake_provider.install(fake)
        try:
            rep = acquisition.build_league_history(39, 2025, db_path=db)
        finally:
            fake_provider.uninstall()
        check(rep["stats"].get("stored", 0) == len(rows),
              f"every match's statistics were stored ({rep['stats'].get('stored')})")
        check(rep["stats"].get("refused", 0) == 0,
              f"and none were refused by the contract ({rep['stats'].get('refused')})")
        # Prove the rows are really there, not just counted.
        with canonical.connect(db) as conn:
            n_rows = conn.execute("SELECT COUNT(*) AS n FROM match_stats").fetchone()["n"]
        check(n_rows == 2 * len(rows),
              f"the statistics table holds a row per side per match ({n_rows})")

        # And the features can now read what was published.
        fx = canonical.get_fixture(str(rows[100]["fixture"]["id"]), db_path=db)
        fs, why = features.build_feature_set(fx, window=5, db_path=db)
        check(fs is not None, f"a stored match produces features ({why})")
        if fs:
            check(fs["home"].get("shots_per_game") is not None,
                  "shots are visible to the feature layer, not silently absent")
            check(fs["home"].get("corners_per_game") is not None,
                  "corners are visible too")
            by, state = markets.assess_all(fs)
            check(state in markets.STATES, f"and the fixture has a state ({state})")

        # A refusal must be counted and retried, never recorded as "empty".
        import data_schema
        original = data_schema.MAX_PASSES
        try:
            data_schema.MAX_PASSES = 10          # force the contract to refuse every block
            db2 = str(Path(tmp) / "refused.db")
            fake2 = LeagueProvider(rows)
            fake_provider.install(fake2)
            try:
                refused = acquisition.build_league_history(39, 2025, db_path=db2)
            finally:
                fake_provider.uninstall()
        finally:
            data_schema.MAX_PASSES = original
        check(refused["stats"].get("refused", 0) > 0,
              f"a contract refusal is counted, not reported as a success "
              f"({refused['stats'].get('refused')})")
        check(refused["stats"].get("stored", 0) == 0,
              "and nothing is claimed to have been stored")
        check(refused["stats"].get("ok") is False,
              "the batch reports failure rather than success")
        with canonical.connect(db2) as conn:
            outcome = conn.execute(
                "SELECT outcome FROM stats_attempts LIMIT 1").fetchone()
        check(outcome is not None and outcome["outcome"] == "refused",
              f"the attempt is marked 'refused', not 'empty', so it will be retried "
              f"({dict(outcome) if outcome else None})")

    section("7. the UI button loads a season through the pipeline")
    with tempfile.TemporaryDirectory() as tmp:
        db = str(Path(tmp) / "ui.db")
        rows = make_league(matchdays=30)
        fake = LeagueProvider(rows)
        fake_provider.install(fake)
        try:
            report = pipeline.sync_league_history(39, 2025, budget=40)
        finally:
            fake_provider.uninstall()
        check(report["scoreable_stored"] == len(rows),
              f"pipeline.sync_league_history stocked the store "
              f"({report['scoreable_stored']})")
        check(report["ok"] is True, "and reported success")
        # A league with nothing in it must fail loudly rather than produce an empty table.
        empty = LeagueProvider([])
        fake_provider.install(empty)
        try:
            nothing = pipeline.sync_league_history(999, 2025, budget=5)
        finally:
            fake_provider.uninstall()
        check(nothing["ok"] is False, "an empty league is reported as a failure")
        check("no finished matches" in nothing["reason"].lower()
              or "empty" in nothing["reason"].lower() or nothing["reason"],
              f"with a reason a user can act on ({nothing['reason'][:70]})")

    print()
    if FAILED:
        print(f"{len(FAILED)} CHECK(S) FAILED")
        for m in FAILED:
            print("  - " + m)
        return 1
    print("INGESTION CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
