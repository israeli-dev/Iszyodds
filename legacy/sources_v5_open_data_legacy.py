"""
sources.py - the data layer after removing API-Football (v5.0.0).
=================================================================

WHAT CHANGED AND WHY
--------------------
API-Football is gone from this project: no key, no client, no quota, no subscription.
Two kinds of source replace it, and the design is built around one rule:

    a number is only "verified" when TWO INDEPENDENT SOURCES AGREE on it.

1. OPEN-DATA PROVIDERS (this file) - free, JSON, no subscription:
     * football-data.org  (free tier, needs a free token)
     * TheSportsDB        (free public key "3" for the classic endpoints)
   They are reliable for FIXTURES and RESULTS (who played whom, what the score was).
   They are weak on per-match detail (shots, possession, xG), so they anchor results.

2. LLM RECALL (data_fetcher) - the hosted models (Groq and Google Gemini, queried as two
   separate sources) recall match detail.
   Different model families answering the same question independently is a real
   cross-check: agreement is evidence, disagreement means "do not use this number".

So the trust ladder is:
    anchored:  LLM recall  ==  open-data result      -> verified
    consensus: 2+ different model families agree      -> cross-checked
    single:    one model only, no anchor              -> unverified, capped stake
    none:      nothing usable                          -> no prediction

HONEST LIMITS (read this before trusting a pick)
------------------------------------------------
* An open-data anchor verifies the RESULT (goals), not the performance detail (xG, shots).
  A recalled xG with no anchor stays unverified - it is labelled, never claimed as fact.
* Two models can be confidently wrong in the same way. Consensus raises confidence; it
  does not create truth. Treat `cross-checked` as weaker evidence than `verified`.
* These providers are rate-limited (football-data.org free tier: 10 requests/minute).
  Responses are cached to stay inside that.

CONFIGURATION (env vars or .streamlit/secrets.toml)
----------------------------------------------------
    FOOTBALL_DATA_KEY   free token from football-data.org
    THESPORTSDB_KEY     defaults to "3" (the free public key)
No key at all is fine: the app then runs on LLM consensus alone, with weaker labels.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
from datetime import date, datetime, timedelta, timezone

import requests

# ---------- configuration ----------

FOOTBALL_DATA_BASE = "https://api.football-data.org/v4"
THESPORTSDB_BASE = "https://www.thesportsdb.com/api/v1/json"

API_TIMEOUT = 20          # seconds - these are small JSON responses
CACHE_TTL = 600           # 10 minutes: fixtures do not change mid-session

# Requests are cached in memory so repeated tab switches never re-hit a provider.
_CACHE: dict[str, tuple[datetime, object]] = {}

# Codes returned by football-data.org that mean "this match is decided".
FINISHED = {"FINISHED", "AWARDED"}
UPCOMING = {"SCHEDULED", "TIMED", "IN_PLAY", "PAUSED", "LIVE"}


def _secrets():
    """Read provider keys from Streamlit secrets, then env, then secrets.toml text."""
    keys = {}
    try:
        import streamlit as st
        keys["football_data"] = st.secrets.get("FOOTBALL_DATA_KEY")
        keys["thesportsdb"] = st.secrets.get("THESPORTSDB_KEY")
    except Exception:
        pass
    keys["football_data"] = keys.get("football_data") or os.getenv("FOOTBALL_DATA_KEY")
    keys["thesportsdb"] = keys.get("thesportsdb") or os.getenv("THESPORTSDB_KEY")
    if not keys.get("football_data") or not keys.get("thesportsdb"):
        try:
            p = pathlib.Path(".streamlit/secrets.toml")
            if p.exists():
                txt = p.read_text()
                if not keys.get("football_data"):
                    m = re.search(r'FOOTBALL_DATA_KEY\s*=\s*"([^"]+)"', txt)
                    if m:
                        keys["football_data"] = m.group(1)
                if not keys.get("thesportsdb"):
                    m = re.search(r'THESPORTSDB_KEY\s*=\s*"([^"]+)"', txt)
                    if m:
                        keys["thesportsdb"] = m.group(1)
        except Exception:
            pass
    # TheSportsDB's classic endpoints work with the public key "3"; use it when unset.
    keys["thesportsdb"] = keys.get("thesportsdb") or "3"
    return keys


def providers_status():
    """Which providers are usable right now - shown in the UI so nothing is hidden."""
    k = _secrets()
    return {
        "football-data": {
            "name": "football-data.org",
            "configured": bool(k.get("football_data")),
            "good_for": "fixtures + results (free tier, 10 req/min)",
            "env": "FOOTBALL_DATA_KEY",
        },
        "thesportsdb": {
            "name": "TheSportsDB",
            "configured": bool(k.get("thesportsdb")),
            "good_for": "fixtures + results (free public key)",
            "env": "THESPORTSDB_KEY",
        },
    }


def test_provider(provider):
    """Actually CALL a provider and report whether the key works.

    "Configured" is not the same as "working": a token can be mistyped, not yet active,
    or have hit its daily limit, and every one of those looks identical in the sidebar
    until something silently degrades to weaker labels. This makes one tiny request and
    returns a plain sentence the UI can show, so setting up a key is verifiable rather
    than hopeful.

    Deliberately bypasses the cache - a cached "not configured" must not survive fixing
    the key.
    """
    if provider == "football-data":
        key = _secrets().get("football_data")
        if not key:
            return False, ("No FOOTBALL_DATA_KEY found. Put it in .streamlit/secrets.toml "
                           "or set the environment variable, then press the test again.")
        try:
            r = requests.get(f"{FOOTBALL_DATA_BASE}/competitions",
                             headers={"X-Auth-Token": key}, timeout=API_TIMEOUT)
        except Exception as e:
            return False, f"Could not reach football-data.org: {e}"
        if r.status_code == 200:
            n = len((r.json() or {}).get("competitions") or [])
            return True, f"football-data.org key works ({n} competitions visible)."
        if r.status_code in (401, 403):
            return False, (f"football-data.org rejected the key (HTTP {r.status_code}). "
                           "Copy the token again from football-data.org/client/admin - "
                           "no spaces, no quotes inside the value.")
        if r.status_code == 429:
            return False, "Rate limited (HTTP 429): the free tier allows 10 requests/minute."
        return False, f"football-data.org answered HTTP {r.status_code}."

    if provider == "thesportsdb":
        try:
            r = requests.get(f"{THESPORTSDB_BASE}/3/all_leagues.php", timeout=API_TIMEOUT)
        except Exception as e:
            return False, f"Could not reach TheSportsDB: {e}"
        if r.status_code == 200:
            n = len((r.json() or {}).get("leagues") or [])
            return True, f"TheSportsDB answers with the public key ({n} leagues visible)."
        return False, f"TheSportsDB answered HTTP {r.status_code}."

    return False, f"Unknown provider {provider!r}"


# ---------- small helpers ----------

def _cached(key, producer):
    """Return a cached value, else call `producer` and cache it (TTL = CACHE_TTL)."""
    hit = _CACHE.get(key)
    if hit and (datetime.now() - hit[0]).total_seconds() < CACHE_TTL:
        return hit[1]
    value = producer()
    _CACHE[key] = (datetime.now(), value)
    return value


def _norm_fixture(*, fixture_id, kickoff, league, country, status, home, away,
                  home_goals=None, away_goals=None, source=""):
    """Build the ONE fixture shape the rest of the app understands.

    Every provider is mapped onto this dict so the UI, the log and the backtester never
    need to know which provider answered.
    """
    kickoff = (kickoff or "").strip()
    return {
        "fixture_id": fixture_id,
        "kickoff": kickoff,
        "league": league or "?",
        "league_id": None,
        "country": country or "",
        "date": kickoff[:16].replace("T", " "),
        "status": status or "NS",
        "home": home or "?", "away": away or "?",
        "home_id": None, "away_id": None,
        "home_goals": home_goals, "away_goals": away_goals,
        "source": source,
    }


# ---------- provider 1: football-data.org ----------

def _fd_get(path, params=None):
    key = _secrets().get("football_data")
    if not key:
        return None, "football-data.org: no FOOTBALL_DATA_KEY configured"
    try:
        r = requests.get(f"{FOOTBALL_DATA_BASE}{path}", params=params,
                         headers={"X-Auth-Token": key}, timeout=API_TIMEOUT)
    except Exception as e:
        return None, f"football-data.org error: {e}"
    if r.status_code == 429:
        return None, "football-data.org: rate limit (10 req/min on the free tier) - try again shortly"
    if r.status_code in (401, 403):
        return None, f"football-data.org: key rejected (HTTP {r.status_code})"
    if r.status_code != 200:
        return None, f"football-data.org HTTP {r.status_code}"
    try:
        return r.json(), ""
    except Exception as e:
        return None, f"football-data.org: bad JSON ({e})"


def _fd_map(match):
    """Map one football-data.org match onto the normalised fixture dict."""
    score = (match.get("score") or {}).get("fullTime") or {}
    status = match.get("status") or "SCHEDULED"
    return _norm_fixture(
        fixture_id=("fd-%s" % match.get("id")) if match.get("id") is not None else None,
        kickoff=match.get("utcDate") or "",
        league=(match.get("competition") or {}).get("name"),
        country=(match.get("area") or {}).get("name", ""),
        status="FT" if status in FINISHED else ("NS" if status in UPCOMING else status),
        home=(match.get("homeTeam") or {}).get("name"),
        away=(match.get("awayTeam") or {}).get("name"),
        home_goals=score.get("home"), away_goals=score.get("away"),
        source="football-data",
    )


def _fd_fixtures(start, end):
    data, msg = _fd_get("/matches", {"dateFrom": start, "dateTo": end})
    if data is None:
        return None, msg
    out = [_fd_map(m) for m in (data.get("matches") or [])]
    return out, f"football-data.org: {len(out)} fixtures {start}..{end}"


# ---------- provider 2: TheSportsDB ----------

def _tsdb_get(path):
    key = _secrets().get("thesportsdb") or "3"
    try:
        r = requests.get(f"{THESPORTSDB_BASE}/{key}/{path}", timeout=API_TIMEOUT)
    except Exception as e:
        return None, f"TheSportsDB error: {e}"
    if r.status_code != 200:
        return None, f"TheSportsDB HTTP {r.status_code}"
    try:
        return r.json(), ""
    except Exception as e:
        return None, f"TheSportsDB: bad JSON ({e})"


def _tsdb_events(date_str):
    data, msg = _tsdb_get(f"eventsday.php?d={date_str}&s=Soccer")
    if data is None:
        return None, msg
    out = []
    for e in (data.get("events") or []):
        # TheSportsDB keeps date and time apart; recombine into one ISO-ish stamp.
        stamp = (e.get("strTimestamp") or f"{e.get('dateEvent','')}T{e.get('strTime','00:00:00')}")
        out.append(_norm_fixture(
            fixture_id=("tsdb-%s" % e.get("idEvent")) if e.get("idEvent") else None,
            kickoff=stamp,
            league=e.get("strLeague"), country=e.get("strCountry", ""),
            status="FT" if str(e.get("intHomeScore") or "").strip().isdigit() else "NS",
            home=e.get("strHomeTeam"), away=e.get("strAwayTeam"),
            home_goals=int(e["intHomeScore"]) if str(e.get("intHomeScore") or "").isdigit() else None,
            away_goals=int(e["intAwayScore"]) if str(e.get("intAwayScore") or "").isdigit() else None,
            source="thesportsdb",
        ))
    return out, f"TheSportsDB: {len(out)} fixtures on {date_str}"


# ---------- public fixture API (replaces API-Football's fixture endpoints) ----------

def fetch_fixtures_date(date_str, league_hint=None):
    """Fixtures for one date. Returns (fixtures, message) - never raises.

    Tries football-data.org first (cleaner data), then TheSportsDB. An empty list with a
    message is a valid answer: callers must not invent fixtures to fill it.
    """
    def produce():
        fd, fd_msg = _fd_fixtures(date_str, date_str)
        if fd:
            return fd, fd_msg
        ts, ts_msg = _tsdb_events(date_str)
        if ts:
            return ts, ts_msg
        return [], f"{fd_msg or 'football-data.org: no data'}; {ts_msg or 'TheSportsDB: no data'}"
    return _cached(f"date:{date_str}", produce)


def fetch_fixtures_range(start, end):
    """Fixtures between two dates (inclusive). Returns (fixtures, message)."""
    def produce():
        fd, fd_msg = _fd_fixtures(start, end)
        if fd:
            return fd, fd_msg
        # TheSportsDB has no free range endpoint -> walk the days (max 7 to stay polite).
        days = (datetime.fromisoformat(end).date() - datetime.fromisoformat(start).date()).days
        out, notes = [], []
        for i in range(min(days, 6) + 1):
            d = (datetime.fromisoformat(start).date() + timedelta(days=i)).isoformat()
            fixtures, msg = _tsdb_events(d)
            if fixtures:
                out.extend(fixtures)
            notes.append(msg)
        return out, f"TheSportsDB: {len(out)} fixtures {start}..{end} ({'; '.join(notes[:2])})"
    return _cached(f"range:{start}:{end}", produce)


def fetch_fixture_result(fixture_id):
    """Look up one finished fixture by our normalised id ("fd-123" / "tsdb-456")."""
    if not fixture_id:
        return None, "no fixture id"
    sid = str(fixture_id)
    if sid.startswith("fd-"):
        data, msg = _fd_get(f"/matches/{sid[3:]}")
        if data and data.get("match"):
            return _fd_map(data["match"]), "football-data.org"
        return None, msg or "football-data.org: match not found"
    if sid.startswith("tsdb-"):
        data, msg = _tsdb_get(f"lookupevent.php?id={sid[5:]}")
        if data and data.get("events"):
            e = data["events"][0]
            return _norm_fixture(
                fixture_id=sid, kickoff=e.get("strTimestamp") or e.get("dateEvent", ""),
                league=e.get("strLeague"), country=e.get("strCountry", ""),
                status="FT", home=e.get("strHomeTeam"), away=e.get("strAwayTeam"),
                home_goals=int(e["intHomeScore"]) if str(e.get("intHomeScore") or "").isdigit() else None,
                away_goals=int(e["intAwayScore"]) if str(e.get("intAwayScore") or "").isdigit() else None,
                source="thesportsdb",
            ), "TheSportsDB"
        return None, msg or "TheSportsDB: event not found"
    return None, f"unknown fixture id format: {fixture_id}"


# ---------- the anchor: real results from open data ----------

def _tsdb_team_matches(team, before=None, limit=20):
    """TheSportsDB fallback for _team_matches: {date: (goals_for, goals_against, venue)}.

    Two free steps, both on the public key: search the team name, then list that team's
    last events. Only finished events with a real score are kept - a 0-0 is a score, an
    empty string is not.
    """
    out: dict[str, tuple] = {}
    data, _msg = _tsdb_get(f"searchteams.php?t={requests.utils.quote(team)}")
    teams = (data or {}).get("teams") or []
    if not teams:
        return out
    team_id = teams[0].get("idTeam")
    if not team_id:
        return out
    ev, _msg2 = _tsdb_get(f"eventslast.php?id={team_id}")
    for e in (ev or {}).get("results") or []:
        kick = (e.get("dateEvent") or "")[:10]
        hs, as_ = str(e.get("intHomeScore") or ""), str(e.get("intAwayScore") or "")
        if not kick or not hs.isdigit() or not as_.isdigit():
            continue                      # not finished, or no score published
        if before and kick >= str(before)[:10]:
            continue                      # anti-leakage: nothing at/after the cutoff
        is_home = (e.get("strHomeTeam") or "").lower() == team.lower()
        gf, ga = (int(hs), int(as_)) if is_home else (int(as_), int(hs))
        out[kick] = (gf, ga, "home" if is_home else "away")
        if len(out) >= limit:
            break
    return out


def _team_matches(team, before=None, limit=20):
    """Finished matches for a team, newest first, as {date: (goals_for, goals_against, venue)}.

    `venue` is derived from which side the team appeared on. This is the anchor the LLM
    recall is checked against - the model's job is to agree with it, not to override it.
    """
    def produce():
        # football-data.org: /teams/{id}/matches needs an id, so search by name first.
        key = ("team", team, before or "")
        hit = _CACHE.get(key)
        if hit and (datetime.now() - hit[0]).total_seconds() < CACHE_TTL:
            return hit[1]
        out = {}
        data, _msg = _fd_get("/teams", {"name": team})
        team_id = None
        if data and data.get("teams"):
            team_id = data["teams"][0].get("id")
        if team_id:
            params = {"status": "FINISHED", "limit": limit}
            if before:
                params["dateTo"] = str(before)[:10]
            md, _m = _fd_get(f"/teams/{team_id}/matches", params)
            for m in (md or {}).get("matches", []):
                score = (m.get("score") or {}).get("fullTime") or {}
                kick = (m.get("utcDate") or "")[:10]
                if not kick or score.get("home") is None:
                    continue
                home_name = (m.get("homeTeam") or {}).get("name", "")
                is_home = home_name.lower() == team.lower()
                gf = score.get("home") if is_home else score.get("away")
                ga = score.get("away") if is_home else score.get("home")
                out[kick] = (gf, ga, "home" if is_home else "away")

        # FALLBACK (v5.0.0): football-data.org needs a free token, TheSportsDB does not.
        # Without this, a user with no key would have NO anchor at all - the app would work
        # but every result would sit at "cross-checked" forever, which is a silent downgrade.
        # So when football-data returned nothing, look the team up on TheSportsDB instead.
        if not out:
            out = _tsdb_team_matches(team, before=before, limit=limit)

        _CACHE[key] = (datetime.now(), out)
        return out
    return _cached(f"tm:{team}:{before}", produce)


def result_anchor(team, venue, before=None, n=5):
    """Return {date: goals_for_team} for the last `n` venue matches, from open data.

    Empty dict means "no anchor available" - callers must then treat LLM recall as
    unverified rather than assuming it is correct.
    """
    matches = _team_matches(team, before=before)
    if not matches:
        return {}
    rows = [(d, v) for d, v in matches.items()
            if v[2] == venue and (not before or d < str(before)[:10])]
    rows.sort(reverse=True)
    return {d: v[0] for d, v in rows[:n]}


def provider_summary():
    """One-line description of where fixture data came from, for the UI."""
    st = providers_status()
    ready = [v["name"] for v in st.values() if v["configured"]]
    return ("Open-data providers: " + ", ".join(ready)) if ready else "No open-data provider configured"
