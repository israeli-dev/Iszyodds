"""A faithful API-Football fake, shared by the tests and the reproduction scripts.

Why a fake at all: the sandbox has no outbound HTTP, so no test may depend on the live API.
This fake mirrors the provider's real behaviour closely enough that a bug in how the engine
*calls* the provider still shows up - most importantly the `last` truncation semantics that
caused a real production bug (see the note on team_fixtures).
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import provider_apifootball as real



def fixture_row(fid, h, a, date, short, hg=None, ag=None, lg=39,
                lgname="Premier League", season=2026):
    return {"fixture":{"id":fid,"date":date,"status":{"short":short,"elapsed":90 if short=="FT" else None},
                       "venue":{"name":"Stadium"}},
            "league":{"id":lg,"name":lgname,"country":"England","season":season,"round":"R15"},
            "teams":{"home":{"id":h,"name":f"Team{h}"},"away":{"id":a,"name":f"Team{a}"}},
            "goals":{"home":hg,"away":ag},"score":{"halftime":{"home":None,"away":None}}}

class FakeProvider:
    """Mirrors API-Football semantics, including the `last` truncation that caused the bug."""
    def __init__(self, rows):
        self.rows = sorted(rows, key=lambda r: r["fixture"]["date"], reverse=True)
        self.calls = {"team":0, "league":0, "stats":0, "by_date":0, "by_id":0}
        self.stats_available = True

    def team_fixtures(self, team_id, last=None, season=None, before=None, league_id=None,
                      venue=None, with_stats=False):
        self.calls["team"] += 1
        sel = [r for r in self.rows
               if team_id in (r["teams"]["home"]["id"], r["teams"]["away"]["id"])]
        # `last=N` must truncate BEFORE filtering, newest first: that is what the real API
        # does, and modelling it the convenient way (filter, then take N) hides the exact
        # bug that made the engine predict from stale history.
        if last:
            sel = sel[:last]
        out = [real.map_fixture(r) for r in sel]
        if venue == "home":
            out = [f for f in out if f["home_team_id"] == int(team_id)]
        elif venue == "away":
            out = [f for f in out if f["away_team_id"] == int(team_id)]
        if before:
            out = [f for f in out if (f["kickoff_utc"] or "")[:10] < str(before)[:10]]
        out.sort(key=lambda f: f["kickoff_utc"] or "", reverse=True)
        return out, ""

    def league_fixtures(self, league_id, season, before=None, after=None,
                        only_finished=False):
        self.calls["league"] += 1
        out = [real.map_fixture(r) for r in self.rows if r["league"]["id"] == int(league_id)]
        if before:
            out = [f for f in out if (f["kickoff_utc"] or "")[:10] < str(before)[:10]]
        if only_finished:
            out = [f for f in out if f["status"] == "finished"]
        out.sort(key=lambda f: f["kickoff_utc"] or "", reverse=True)
        return out, ""

    def fixture_statistics(self, fixture_id, home_team_id=None, away_team_id=None):
        self.calls["stats"] += 1
        if not self.stats_available:
            return None, "no statistics published"
        return {"home":{"shots_total":12,"shots_on_target":5,"shots_off_target":4,
                        "possession":54,"corners":6,"fouls":10},
                "away":{"shots_total":9,"shots_on_target":3,"shots_off_target":3,
                        "possession":46,"corners":4,"fouls":12}}, ""

    def fixtures_by_date(self, date_str, league_ids=None, **k):
        self.calls["by_date"] += 1
        out = [real.map_fixture(r) for r in self.rows if r["fixture"]["date"][:10] == date_str]
        # Honour the league filter. The real client sends `league=` and the API applies it,
        # so a fake that silently ignored it would hide a caller that never filters - and
        # would return other competitions' fixtures as if they were this league's.
        if league_ids:
            wanted = {str(i) for i in league_ids}
            out = [f for f in out if str(f.get("league_id")) in wanted]
        return out, ""

    def fixtures_by_id(self, fid):
        self.calls["by_id"] += 1
        for r in self.rows:
            if str(r["fixture"]["id"]) == str(fid):
                return real.map_fixture(r), ""
        return None, "fixture not found"

    def fixtures_by_ids(self, fixture_ids, with_stats=True):
        self.calls.setdefault("by_ids", 0)
        self.calls["by_ids"] += 1
        wanted = {str(i) for i in fixture_ids}
        out = []
        for r in self.rows:
            if str(r["fixture"]["id"]) in wanted:
                fx = real.map_fixture(r)
                if with_stats and fx["status"] == "finished":
                    h, a = fx["home_team_id"], fx["away_team_id"]
                    fx["statistics"] = {
                        "home": {"shots_total":12 + (h % 5),"shots_on_target":5,"shots_off_target":4,
                                 "possession":54,"corners":6,"fouls":10,"shots_blocked":2,
                                 "offsides":2,"yellow_cards":1,"red_cards":0,"saves":3,
                                 "passes_total":420,"passes_accurate":350,"passes_pct":83.0},
                        "away": {"shots_total":9 + (a % 4),"shots_on_target":3,"shots_off_target":3,
                                 "possession":46,"corners":4,"fouls":12,"shots_blocked":1,
                                 "offsides":1,"yellow_cards":2,"red_cards":0,"saves":5,
                                 "passes_total":360,"passes_accurate":280,"passes_pct":78.0}}
                out.append(fx)
        return out, ""

    def quota_status(self):
        return {"requests_today": sum(self.calls.values()), "limit_day": 100,
                "requests_remaining": 100 - sum(self.calls.values())}


def build_league(team_count=20, matchdays=12, season=2026, league_id=39, seed=11):
    """A realistic league: N teams, M matchdays played, one round still to come."""
    import random
    rnd = random.Random(seed)
    teams = list(range(1, team_count + 1))
    rows, fid = [], 3000
    for md in range(matchdays):
        rnd.shuffle(teams)
        for i in range(0, team_count, 2):
            fid += 1
            rows.append(fixture_row(fid, teams[i], teams[i+1],
                                    f"2026-{8 + md // 26:02d}-{md + 1:02d}T15:00:00+00:00", "FT",
                                    rnd.choices([0,1,2,3], weights=[28,34,26,12])[0],
                                    rnd.choices([0,1,2,3], weights=[38,34,20,8])[0],
                                    lg=league_id, season=season))
    fid += 1
    target = fixture_row(fid, 1, 2, "2026-12-01T15:00:00+00:00", "NS", lg=league_id, season=season)
    rows.append(target)
    for i in range(2, team_count, 2):
        fid += 1
        rows.append(fixture_row(fid, teams[i], teams[i+1], "2026-12-01T15:00:00+00:00", "NS",
                                lg=league_id, season=season))
    return rows, target


# ---------------------------------------------------------------- test helpers

PROVIDER_CONSUMERS = ("pipeline", "acquisition")


def install(fake, stats_available=True):
    """Point every module that imported the provider at `fake`.

    `import provider_apifootball as provider` binds the module at import time, so patching
    only one consumer leaves the others talking to the real API - or, in a test, to nothing.
    This patches every consumer in the known list and returns the names it patched.
    """
    import importlib
    fake.stats_available = stats_available
    patched = []
    for name in PROVIDER_CONSUMERS:
        try:
            mod = importlib.import_module(name)
        except Exception:
            continue
        if hasattr(mod, "provider"):
            mod.provider = fake
            patched.append(name)
    return patched


def uninstall():
    """Restore the real provider module everywhere it was replaced."""
    import importlib
    for name in PROVIDER_CONSUMERS:
        try:
            mod = importlib.import_module(name)
        except Exception:
            continue
        if hasattr(mod, "provider"):
            mod.provider = real
