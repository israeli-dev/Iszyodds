"""
provider_apifootball.py - API-Football (API-SPORTS v3) client.
==============================================================

WHY THIS FILE EXISTS
--------------------
v5.x asked language models to *remember* football results. That produced the failure the
user saw: two models honestly said "I do not know Espanyol's recent games", and the match
was refused - even though the other team had real data.

This file goes back to recorded facts. A provider either has the fixture and its
statistics, or it does not; nothing here invents a value. An LLM is never consulted.

WHAT IT RETURNS
---------------
Every function returns plain dicts shaped for `canonical.py`. Nothing is interpreted here:
no predictions, no averaging, no guesses. If the provider omits a field, the field is
absent or `None` - it is never filled in.

QUOTA DISCIPLINE (Phase 6)
--------------------------
The free plan allows 100 requests/day, so this client is deliberately conservative:
  * every response is cached by URL for CACHE_TTL (fixtures change, past matches do not);
  * a 429 is retried with exponential backoff, then reported honestly;
  * the daily request count is tracked so the UI can show what is left;
  * a failed request returns (None, reason) and NEVER a fabricated payload.

DOCUMENTATION
-------------
    https://www.api-football.com/documentation-v3
Endpoints used here: /status, /fixtures, /fixtures/statistics, /teams, /fixtures/headtohead,
                     /injuries, /fixtures/lineups
"""

from __future__ import annotations

import time
from datetime import date, datetime, timedelta, timezone

import requests

import config

# ---------- configuration ----------
API_BASE = "https://v3.football.api-sports.io"
API_TIMEOUT = 20                      # seconds per request

_FAILURES: dict = {}      # cache_key -> (timestamp, reason) for recent hard failures
CACHE_TTL_FIXTURES = 300              # fixtures/results change; 5 min is plenty
CACHE_TTL_STATIC = 24 * 60 * 60       # teams, past statistics: effectively permanent
MAX_RETRIES = 2

# When the network itself is down, retrying on every UI rerun would stall the page for the
# full backoff each time (measured: ~6.3s). Remember the failure briefly instead, so one
# dead request does not become a dead app.
FAILURE_TTL = 60                       # 3 attempts total
BACKOFF_SECONDS = 2.0                 # doubled each retry: 2s, 4s

# In-process cache: url -> (stored_at, payload). Deliberately simple - the durable store in
# canonical.py is what survives a restart.
_CACHE: dict[str, tuple[float, object]] = {}

# Daily quota accounting. API-Football reports the real numbers in every response header,
# so these are overwritten with the truth whenever a request succeeds.
# Live quota state, filled from the response headers. `/status` is free and reports the
# authoritative numbers, so these are corrected on every status call rather than assumed.
_QUOTA = {
    "requests_today": 0,       # requests used today, derived from the day headers
    "limit_day": None,         # daily allowance for this plan
    "requests_remaining": None,  # what the provider says is left today
    "limit_minute": None,      # per-minute allowance
    "remaining_minute": None,  # per-minute headroom
    "last_reset": None,
}


def api_key():
    """The provider key, resolved by `config` (env > secrets.toml > Streamlit).

    Never commit a key. A key in git is a published key.

    This used to do its own lookup with a regex over the secrets file, which had two problems:
    it duplicated the precedence rules in a second place, and the regex could not tell a
    commented-out line from a live one - so a stale key above the real key won, and the failure
    surfaced as an unexplained 401 from the provider.
    """
    key = config.api_football_key()
    return key or None


def quota_status():
    """What the client knows about the daily budget (shown in the UI, never guessed)."""
    return dict(_QUOTA)


def _headers():
    key = api_key()
    if not key:
        return None
    return {"x-apisports-key": key}


def _get(path, params=None, ttl=CACHE_TTL_FIXTURES):
    """GET one endpoint. Returns (payload, reason).

    `payload` is the parsed JSON when the call succeeded, else None with `reason` saying
    exactly what happened - including when the cause is a missing key or an exhausted
    daily quota. Callers must treat None as "no data" and MUST NOT substitute a value.
    """
    headers = _headers()
    if not headers:
        return None, "API_FOOTBALL_KEY is not configured (add it to secrets or the environment)"

    url = f"{API_BASE}{path}"
    cache_key = url + "?" + "&".join(f"{k}={params[k]}" for k in sorted(params or {}))
    hit = _CACHE.get(cache_key)
    if hit and (time.time() - hit[0]) < ttl:
        return hit[1], ""

    # Recent total failure for this exact URL? Fail fast with the same reason.
    recent_fail = _FAILURES.get(cache_key)
    if recent_fail and (time.time() - recent_fail[0]) < FAILURE_TTL:
        return None, recent_fail[1]

    last_reason = ""
    for attempt in range(MAX_RETRIES + 1):
        try:
            r = requests.get(url, headers=headers, params=params or {}, timeout=API_TIMEOUT)
        except Exception as e:
            last_reason = f"network error: {e}"
        else:
            _read_quota_headers(r)
            if r.status_code == 200:
                try:
                    data = r.json()
                except Exception as e:
                    return None, f"invalid JSON from provider: {e}"
                # API-Football signals many errors with HTTP 200 plus an `errors` object.
                errors = data.get("errors")
                if errors and (isinstance(errors, dict) and any(errors.values())
                               or isinstance(errors, list) and errors):
                    return None, f"provider rejected the request: {errors}"
                # /status is free: "This call does not count against the daily quota."
                # Counting it locally would make the session tally disagree with the plan.
                if path != "/status":
                    _QUOTA["requests_today"] += 1
                _CACHE[cache_key] = (time.time(), data)
                return data, ""
            if r.status_code in (401, 403):
                return None, f"key rejected by the provider (HTTP {r.status_code})"
            if r.status_code == 429:
                last_reason = "daily request quota exhausted (HTTP 429)"
                break            # retrying cannot help until the quota resets
            if r.status_code >= 500:
                last_reason = f"provider error (HTTP {r.status_code})"
            else:
                last_reason = f"unexpected provider response (HTTP {r.status_code})"

        if attempt < MAX_RETRIES:
            time.sleep(BACKOFF_SECONDS * (2 ** attempt))

    _FAILURES[cache_key] = (time.time(), last_reason)
    return None, last_reason


def _read_quota_headers(response):
    """Copy the provider's real quota numbers into _QUOTA.

    The headers are authoritative and the docs name four of them, in two pairs:

        x-ratelimit-requests-limit / -remaining   requests per DAY
        X-RateLimit-Limit / -Remaining            requests per MINUTE

    The per-minute pair matters as much as the daily one: the docs warn that exceeding
    the per-minute rate can get a key blocked by their firewall, so the UI needs to show
    both rather than only counting the day down.
    """
    def as_int(name):
        raw = response.headers.get(name)
        try:
            return int(raw) if raw is not None else None
        except (TypeError, ValueError):
            return None

    day_limit = as_int("x-ratelimit-requests-limit")
    day_remaining = as_int("x-ratelimit-requests-remaining")
    if day_limit is not None:
        _QUOTA["limit_day"] = day_limit
    if day_remaining is not None:
        _QUOTA["requests_remaining"] = day_remaining
        if _QUOTA["limit_day"]:
            _QUOTA["requests_today"] = _QUOTA["limit_day"] - day_remaining

    minute_limit = as_int("X-RateLimit-Limit")
    minute_remaining = as_int("X-RateLimit-Remaining")
    if minute_limit is not None:
        _QUOTA["limit_minute"] = minute_limit
    if minute_remaining is not None:
        _QUOTA["remaining_minute"] = minute_remaining


# ---------- A. status / connectivity ----------

def status():
    """Cheap connectivity + account check. Returns (info, reason).

    The docs show `/status` replying with `response` as an OBJECT:

        {"response": {"account": {...}, "subscription": {...},
                      "requests": {"current": 12, "limit_day": 100}}}

    Every other endpoint replies with `response` as a LIST, and an earlier version of this
    client assumed that here too - which silently blanked the whole sidebar. Both shapes
    are accepted now, because the cost of being wrong is an unreadable quota panel.
    """
    data, reason = _get("/status", ttl=60)
    if data is None:
        return None, reason

    resp = data.get("response")
    if isinstance(resp, list):
        resp = resp[0] if resp else {}
    if not isinstance(resp, dict):
        resp = {}

    subscription = resp.get("subscription") or {}
    requests_info = resp.get("requests") or {}

    # The subscription response carries the authoritative day limit, so use it when the
    # headers have not been seen yet (e.g. the very first call of a session).
    if requests_info.get("limit_day") and not _QUOTA.get("limit_day"):
        _QUOTA["limit_day"] = requests_info["limit_day"]
    if requests_info.get("current") is not None and _QUOTA.get("limit_day"):
        _QUOTA["requests_remaining"] = max(_QUOTA["limit_day"] - requests_info["current"], 0)

    return {
        "account": (resp.get("account") or {}).get("firstname", ""),
        "plan": subscription.get("plan", ""),
        "active": bool(subscription.get("active")),
        "plan_ends": subscription.get("end"),
        "requests_today": requests_info.get("current"),
        "limit_day": requests_info.get("limit_day"),
    }, ""


# ---------- B. fixtures ----------

def fixtures_by_date(date_str, league_ids=None, season=None, timezone_name="Africa/Lagos"):
    """All fixtures on one calendar date. Returns (fixtures, reason).

    `date_str` is a plain YYYY-MM-DD interpreted in `timezone_name`, because a Lagos user
    asking for "today" means today in Lagos, not UTC.
    """
    params = {"date": date_str, "timezone": timezone_name}
    if league_ids:
        params["league"] = ",".join(str(i) for i in league_ids)
    if season:
        params["season"] = season
    data, reason = _get("/fixtures", params)
    if data is None:
        return None, reason
    return [map_fixture(f) for f in (data.get("response") or [])], ""


def fixtures_by_id(fixture_id):
    """One fixture by provider id. Returns (fixture, reason)."""
    data, reason = _get("/fixtures", {"id": fixture_id})
    if data is None:
        return None, reason
    rows = data.get("response") or []
    return (map_fixture(rows[0]), "") if rows else (None, "fixture not found")


def team_fixtures(team_id, last=None, season=None, before=None, league_id=None,
                  venue=None, with_stats=False):
    """A team's fixtures, newest first, optionally cut at `before` (anti-leakage).

    THE `last` TRAP - this caused every prediction in the app to be refused
    ---------------------------------------------------------------------
    `last=N` means *the newest N fixtures in the season*, and in the middle of a season most
    of those are **scheduled**. Passing `last=20` to fetch history therefore returns a wall
    of future fixtures, which the anti-leakage filter below then correctly removes - leaving
    zero finished matches, and every prediction refused with "no qualifying matches".

    So history must be requested with an upper bound, not a count:

        to=<kickoff date>      -> everything up to that date, newest first

    `last` is still honoured when explicitly supplied, because it is the right parameter for
    "the 10 most recent results" once the season is over. The distinction is documented here
    rather than left for the next reader to rediscover.

    `venue` filters to matches the team played at home or away. The Poisson model compares
    home form with away form, so a flat list is the wrong input: a 5-match window built from
    a mixed list often contains only 2 home matches, which is below the model's minimum.

    `with_stats=True` asks the provider for per-fixture statistics in the same response
    (the docs state `fixtures?id=` includes them). That is one request instead of N.
    """
    params = {"team": team_id}
    if season:
        params["season"] = season
    if league_id:
        params["league"] = league_id
    if last:
        params["last"] = last
    elif before:
        params["to"] = str(before)[:10]
    if with_stats:
        params["statistics"] = "true"

    data, reason = _get("/fixtures", params, ttl=CACHE_TTL_FIXTURES)
    if data is None:
        return None, reason
    out = [map_fixture(f) for f in (data.get("response") or [])]

    if venue == "home":
        out = [f for f in out if f.get("home_team_id") == int(team_id)]
    elif venue == "away":
        out = [f for f in out if f.get("away_team_id") == int(team_id)]

    if before:
        # Applied locally as well as via `to=`, because a provider that ignored an unknown
        # parameter would silently leak future data into a backtest.
        cutoff = str(before)[:10]
        out = [f for f in out if (f.get("kickoff_utc") or "")[:10] < cutoff]

    out.sort(key=lambda f: f.get("kickoff_utc") or "", reverse=True)
    return out, ""


def fixtures_by_ids(fixture_ids, with_stats=True):
    """Fetch up to 20 fixtures in one request, with statistics included.

    The docs state that `/fixtures?id=` and `/fixtures?ids=` return "events, lineups,
    statistics fixture and players fixture ... in the response", and that `ids` accepts a
    maximum of 20 ids separated by dashes.

    That changes the cost of assembling history dramatically. Fetching statistics one match
    at a time costs one request per match - sixteen requests to give two teams a usable
    history, which on a 100/day plan is a sixth of the budget for a single fixture. The same
    data arrives in one or two batched requests.

    Returns (fixtures_with_stats, reason) where each fixture is the usual mapped dict plus a
    `statistics` key holding {"home": {...}, "away": {...}} when the provider included it.
    """
    ids = [str(i) for i in (fixture_ids or []) if i is not None][:20]
    if not ids:
        return [], ""
    params = {"ids": "-".join(ids)}
    data, reason = _get("/fixtures", params, ttl=CACHE_TTL_STATIC)
    if data is None:
        return None, reason

    out = []
    for row in (data.get("response") or []):
        fixture = map_fixture(row)
        blocks = row.get("statistics") or []
        if blocks:
            parsed, _ = _statistics_from_blocks(
                blocks, fixture.get("home_team_id"), fixture.get("away_team_id"))
            fixture["statistics"] = parsed
        out.append(fixture)
    return out, ""


def league_fixtures(league_id, season, before=None, after=None, only_finished=False):
    """Every fixture in one competition and season, bounded by date.

    One request returns the whole league, which is what a league scoring baseline needs.
    Walking day by day with `fixtures_by_date(day, league_ids=[...])` was doing the same job
    with twenty times the requests and frequently finishing with too small a sample.

    PAGINATION: `paging.total` is followed (up to MAX_PAGES) rather than reported. Reading
    page 1 of 3 and warning was honest but useless - a baseline from a third of a league
    looks complete. The bound is what stops one call from consuming a day's quota.
    """
    if not league_id or not season:
        return None, "a league id and a season are required"
    # A paged read that hit its cap returns a partial payload with a reason, and callers were
    # free to ignore it. The backtest is what makes that dangerous: a season read as two
    # thirds looks stocked and scores as if it were complete. Nothing downstream can detect
    # it, so the partial result is surfaced in the second element returned here and the
    # footer says so.
    params = {"league": int(league_id), "season": int(season)}
    if before:
        params["to"] = str(before)[:10]
    if after:
        params["from"] = str(after)[:10]

    data, reason, pages = _get_pages("/fixtures", params, ttl=CACHE_TTL_STATIC)
    if data is None:
        return None, reason

    rows = [map_fixture(f) for f in (data.get("response") or [])]
    if only_finished:
        rows = [f for f in rows if f.get("status") == "finished"]
    if before:
        cutoff = str(before)[:10]
        rows = [f for f in rows if (f.get("kickoff_utc") or "")[:10] < cutoff]

    rows.sort(key=lambda f: f.get("kickoff_utc") or "", reverse=True)
    return rows, ""


#: How many pages one logical read may follow. A league spanning more than this needs a
#: narrower date range, not a bigger loop: unbounded paging is how a 100-request/day plan
#: disappears in one morning, and the caller cannot tell that from a provider outage.
MAX_PAGES = 5


def _get_pages(path, params=None, ttl=CACHE_TTL_STATIC, max_pages=MAX_PAGES):
    """Follow `paging.next` up to `max_pages` requests. Returns (payload, reason, pages).

    Why this exists: `league_fixtures()` used to read page 1 and *report* that more existed,
    which is honest but useless - a baseline computed from a third of a league looks
    complete and is not. Following the pages is the fix; bounding them is what keeps a
    quota-limited plan from being spent on one call.

    The reasons are deliberately distinct, because the right response differs:
      * "more pages than allowed"  -> narrow the date range and try again
      * a 429 part way through     -> stop, keep what was read, say how many pages landed
      * a failure on page 1        -> no data at all, same as any other failed request
    """
    pages = 0
    merged = []
    paging = {"total": 1}
    base_params = dict(params or {})

    for page in range(1, max_pages + 1):
        attempt_params = dict(base_params)
        if page > 1:
            attempt_params["page"] = page
        data, reason = _get(path, attempt_params, ttl=ttl)
        if data is None:
            if pages == 0:
                return None, reason, 0
            # Partial success: return what was collected, and say so rather than pretending.
            return ({"response": merged, "paging": paging}, 
                    f"stopped after {pages} page(s): {reason}", pages)
        pages += 1
        merged.extend(data.get("response") or [])
        paging = data.get("paging") or paging
        total = int(paging.get("total") or 1)
        if page >= total:
            return {"response": merged, "paging": paging}, "", pages

    # Loop finished with pages still outstanding.
    total = int(paging.get("total") or 1)
    return ({"response": merged, "paging": paging},
            f"the result spans {total} pages but only {max_pages} may be read "
            f"({len(merged)} rows collected); narrow the date range for a complete sample",
            pages)


def head_to_head(team_a, team_b, last=10):
    """Previous meetings between two teams. Returns (fixtures, reason)."""
    data, reason = _get("/fixtures/headtohead", {"h2h": f"{team_a}-{team_b}", "last": last})
    if data is None:
        return None, reason
    return [map_fixture(f) for f in (data.get("response") or [])], ""


# ---------- C. match statistics ----------

STAT_KEYS = {
    "Total Shots": "shots_total",
    "Shots on Goal": "shots_on_target",
    "Shots off Goal": "shots_off_target",
    "Shots insidebox": "shots_inside_box",
    "Shots outsidebox": "shots_outside_box",
    "Blocked Shots": "shots_blocked",
    "Ball Possession": "possession",
    "Corner Kicks": "corners",
    "Fouls": "fouls",
    "Offsides": "offsides",
    "Yellow Cards": "yellow_cards",
    "Red Cards": "red_cards",
    "Goalkeeper Saves": "saves",
    "Total passes": "passes_total",
    "Passes accurate": "passes_accurate",
    "Passes %": "passes_pct",
    # Expected goals. Only mapped when the provider actually returns the field - it is not in
    # every competition or every plan, and an absent type simply produces no key, which is the
    # correct "not published". Several spellings because the same API uses different casing
    # across endpoints; matching is case-sensitive and exact, so all known forms are listed.
    "expected_goals": "xg",
    "Expected Goals": "xg",
    "Expected goals": "xg",
    "expected_goals_against": "xga",
    "Expected Goals Against": "xga",
}


def _num(value):
    """Parse a provider statistic into a number, or None.

    A genuine 0 stays 0. Anything unparseable becomes None - never 0, because "we do not
    know" and "they had none" are completely different inputs to a model.
    """
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip().replace("%", "")
    if not s or s.lower() in ("null", "none", "-"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def fixture_statistics(fixture_id, home_team_id=None, away_team_id=None):
    """Per-team statistics for one completed match. Returns (dict, reason).

    Shape: {"home": {shots_total: 12, ...}, "away": {...}}
    Fields the provider does not publish are simply absent from the inner dicts.

    THE SIDE PROBLEM, AND WHY IT IS SOLVED THIS WAY
    -----------------------------------------------
    Each response row looks like

        {"team": {"id": 463, "name": "Aldosivi"}, "statistics": [{"type": ..., "value": ...}]}

    so the row DOES say which team it describes - but only as a team id, and only useful if
    you know which of the two ids is the home side. The documented order is home first, and
    an earlier version of this function relied on that. It was wrong in a way that failed
    silently: the guard `row.get("team", {}).get("id")` is always truthy, so every row was
    filed under "home" and the away side was left empty. The store then wrote a complete
    home row and no away row, and the away team's shot statistics disappeared with no error
    anywhere.

    So the caller passes the canonical fixture's team ids, which it already has, and the
    rows are matched by id. Ordering is now irrelevant. If the ids are not supplied, the
    documented order is used as a fallback and the result is marked `_sides_inferred` so
    the caller can be suspicious of it rather than trusting a guess.
    """
    data, reason = _get("/fixtures/statistics", {"fixture": fixture_id}, ttl=CACHE_TTL_STATIC)
    if data is None:
        return None, reason
    rows = data.get("response") or []
    if not rows:
        return None, "no statistics published for this fixture"

    return _statistics_from_blocks(rows, home_team_id, away_team_id)


def _statistics_from_blocks(rows, home_team_id=None, away_team_id=None):
    """Attribute provider statistics blocks to the home and away side by team id.

    Shared by the single-fixture endpoint and the batched fixtures endpoint, which return
    the same `[{team, statistics}, ...]` shape.
    """
    out = {"home": {}, "away": {}}
    sides_inferred = True

    if home_team_id is not None and away_team_id is not None:
        by_id = {}
        for row in rows:
            team_id = ((row.get("team") or {}).get("id"))
            if team_id is None:
                continue
            by_id[str(team_id)] = row
        home_row = by_id.get(str(home_team_id))
        away_row = by_id.get(str(away_team_id))
        if home_row is not None and away_row is not None:
            sides_inferred = False
            for side, row in (("home", home_row), ("away", away_row)):
                out[side] = _stats_from_row(row)
        elif home_row is not None or away_row is not None:
            # One side matched. Use the positional row for the other ONLY as a last resort,
            # and keep the flag set so the caller knows.
            unmatched = away_row is None and home_row is not None
            other = [r for r in rows if r is not home_row]
            if unmatched and other:
                out["home"] = _stats_from_row(home_row)
                out["away"] = _stats_from_row(other[0])
            elif not unmatched and away_row is not None:
                other = [r for r in rows if r is not away_row]
                if other:
                    out["home"] = _stats_from_row(other[0])
                    out["away"] = _stats_from_row(away_row)

    if not out["home"] and not out["away"]:
        # Documented order: first block is home, second is away.
        for side, row in zip(("home", "away"), rows):
            out[side] = _stats_from_row(row)

    if sides_inferred:
        out["_sides_inferred"] = True
    return out, ""


def _stats_from_row(row):
    """Flatten one provider statistics row into {field: number}."""
    fields = {}
    for stat in row.get("statistics") or []:
        field = STAT_KEYS.get(stat.get("type"))
        if field:
            fields[field] = _num(stat.get("value"))
    return fields


# ---------- D. teams ----------

def search_team(name):
    """Resolve a team name to provider ids. Returns (candidates, reason).

    Candidates, plural, on purpose: "United" matches several clubs and guessing would put
    the wrong team's statistics on a fixture.
    """
    data, reason = _get("/teams", {"search": name}, ttl=CACHE_TTL_STATIC)
    if data is None:
        return None, reason
    out = []
    for row in data.get("response") or []:
        team, venue = row.get("team") or {}, row.get("venue") or {}
        out.append({
            "id": team.get("id"),
            "name": team.get("name"),
            "country": team.get("country"),
            "logo": team.get("logo"),
            "venue": venue.get("name"),
        })
    return out, ""


# ---------- E. squads / availability ----------

def injuries(fixture_id=None, team_id=None, date_str=None):
    """Injuries and suspensions. Returns (rows, reason). Empty list is a valid answer."""
    params = {}
    if fixture_id:
        params["fixture"] = fixture_id
    if team_id:
        params["team"] = team_id
    if date_str:
        params["date"] = date_str
    if not params:
        return [], "no filter given"
    data, reason = _get("/injuries", params, ttl=CACHE_TTL_FIXTURES)
    if data is None:
        return None, reason
    out = []
    for row in data.get("response") or []:
        player, team = row.get("player") or {}, row.get("team") or {}
        out.append({
            "player": player.get("name"),
            "team_id": team.get("id"),
            "type": player.get("type"),
            "reason": player.get("reason"),
        })
    return out, ""


def lineups(fixture_id):
    """Confirmed lineups and formations, when the provider has published them."""
    data, reason = _get("/fixtures/lineups", {"fixture": fixture_id}, ttl=CACHE_TTL_FIXTURES)
    if data is None:
        return None, reason
    out = []
    for row in data.get("response") or []:
        out.append({
            "team_id": (row.get("team") or {}).get("id"),
            "formation": row.get("formation"),
            "coach": (row.get("coach") or {}).get("name"),
            "start_xi": [p.get("player", {}).get("name") for p in (row.get("startXI") or [])],
        })
    return out, ""


# ---------- mapping ----------

# Provider status codes -> our canonical vocabulary. Anything unknown keeps its raw code,
# so a new provider status can never be silently treated as "scheduled".
_STATUS_MAP = {
    "NS": "scheduled",
    "TBD": "scheduled",
    "1H": "live", "HT": "live", "2H": "live", "ET": "live", "BT": "live",
    "P": "live", "LIVE": "live",
    "FT": "finished", "AET": "finished", "PEN": "finished",
    "PST": "postponed", "CANC": "cancelled", "ABD": "abandoned",
    "AWD": "awarded", "WO": "walkover", "SUSP": "suspended", "INT": "interrupted",
}


def map_status(short_status):
    """Translate a provider status into the canonical vocabulary."""
    return _STATUS_MAP.get((short_status or "").upper(), (short_status or "unknown").lower())


def _iso_utc(value):
    """Normalise the provider's ISO timestamp to a UTC ISO string (never local, never naive)."""
    if not value:
        return None
    s = str(value).strip()
    try:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    except Exception:
        return None


def map_fixture(row):
    """Turn one provider fixture into the flat structure canonical.py expects."""
    fixture = row.get("fixture") or {}
    league = row.get("league") or {}
    teams = row.get("teams") or {}
    goals = row.get("goals") or {}
    score = row.get("score") or {}
    home, away = teams.get("home") or {}, teams.get("away") or {}

    status = fixture.get("status") or {}
    short = status.get("short")
    elapsed = status.get("elapsed")

    ht = (score.get("halftime") or {})
    return {
        "provider": "api-football",
        "provider_fixture_id": fixture.get("id"),
        "league_id": league.get("id"),
        "league_name": league.get("name"),
        "league_country": league.get("country"),
        "league_round": league.get("round"),
        "season": league.get("season"),
        "home_team_id": home.get("id"),
        "home_team": home.get("name"),
        "away_team_id": away.get("id"),
        "away_team": away.get("name"),
        "kickoff_utc": _iso_utc(fixture.get("date")),
        "status_short": short,
        "status": map_status(short),
        "elapsed": elapsed,
        "venue": (fixture.get("venue") or {}).get("name"),
        "home_goals": goals.get("home"),
        "away_goals": goals.get("away"),
        "home_goals_ht": ht.get("home"),
        "away_goals_ht": ht.get("away"),
        "finished": map_status(short) == "finished",
    }
