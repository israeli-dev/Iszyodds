"""
v3_logic.py - the "brain" of Iszyodds: turns raw match statistics into a prediction.
=====================================================================================

WHAT THIS FILE DOES (in one paragraph)
--------------------------------------
The app fetches a team's recent results (see data_fetcher_v4_3_2.py). This file takes
those results ("games") and answers three questions:

    1. Which side looks stronger?          ->  a single number called `diff`
    2. How confident are we?               ->  a `status` string (SURE / Double / LEAN / AVOID)
    3. How much money should we stake?      ->  calculate_bankroll_stake_v4_3()

It also contains small text helpers that understand what the user typed in the
"Ask" tab, for example "predict Arsenal vs Chelsea?" or "top 5 games tomorrow".

HOW TO READ THIS FILE
---------------------
Read it top to bottom. Functions are grouped in the order the app uses them:

    1. MODEL_VERSION + text parsing helpers   (parse_match_query, parse_day_query, ...)
    2. Safety checks                          (form collapse, volatility, possession trap)
    3. Averaging                              (_avg_stats)
    4. The engine itself                      (predict_v4_3)  <- the heart
    5. Stake sizing                           (calculate_bankroll_stake_v4_3)

GLOSSARY OF FOOTBALL/STATS TERMS USED BELOW
-------------------------------------------
* form game      = one recent finished match of a team.
* venue-specific = "home" games and "away" games are kept apart. A team's HOME form is
                   judged only on games it played at home; its AWAY form only on away games.
                   This is central to the model (it never mixes the two).
* diff           = the final "edge" number, computed by predict_v4_3. Positive means the
                   HOME team is favoured, negative means the AWAY team is favoured, and
                   values near 0 mean "no clear edge". Larger |diff| = more confidence.
* xG             = "expected goals", an estimate of how many goals a team *should* have
                   scored based on chance quality. goals > xG = lucky/over-performing.
* SOT            = "shots on target".
* Elo            = a rating number for a team's strength (like chess ratings).
                   Here it is the *opponent's* Elo, used to judge how hard the games were.
* rest_days      = days between a team's last match and the next one (fatigue signal).
* lenient mode   = "AI-mode": estimated (LLM/synthetic) data may be used. It never blocks
                   a prediction; it downgrades it instead.
* strict mode    = only data audited by consensus (and, where possible, an open-data anchor)
                   is trusted. If that is missing, the app refuses to predict.
"""

import math
import re
from datetime import datetime, timedelta

# The version string is shown in the UI and stored in every logged prediction, so you can
# tell which model produced a historical row. Bump it whenever the engine changes.
# v4.4.1 = "last 3 games" now means the genuinely most recent three (it previously read the
#          three OLDEST, which inverted form warnings); fabricated data cannot trigger checks.
# v4.5.0 = LLM-as-verifier: the model RECALLS real matches (it may abstain) and the verifier
#          audits them; recalled picks carry a visible evidence badge and a capped stake.
#          Fabricated random data is no longer part of the prediction chain at all.
# v4.5.1 = pinned the free-tier LLM models (Gemini gemini-3.8-flash -> gemini-3.5-flash-lite);
#          a retired model ID now fails loudly by name instead of silently.
MODEL_VERSION = "v5.2.0"


class DataQualityError(ValueError):
    """Raised when a *verified* prediction cannot be produced from the data supplied.

    Safety checks (form collapse, possession trap, ...) used to return "AVOID" as a normal
    result. That let fabricated data masquerade as a judgement. Now a failed check raises
    this error, so the only way to get output from `predict_v4_3(strict=True)` is verified
    data - and callers must handle "no verified prediction" explicitly.
    """


# Every game dict carries a "source" label. These two are FABRICATED: no real match behind
# them, so no statistic derived from them is evidence. Safety checks are skipped for them.
FABRICATED_SOURCES = frozenset({"synthetic-fallback", "synthetic"})
# v5.0.0: "solid" now means "audited by consensus", not "returned by one website API".
#   consensus-verified -> models and the open-data anchor agree on the result
#   consensus-checked  -> two independent model families agree, no anchor for that league
# The legacy api-football-* labels are kept in the set so old log rows still parse.
SOLID_SOURCES = frozenset({
    "consensus-verified", "consensus-checked",
    "api-football-verified", "api-football-partial",
})

# The one label that may be presented to the user as "verified". Kept as a named constant so
# the rule lives in exactly one place.
VERIFIED_SOURCE_LABELS = frozenset({"consensus-verified", "api-football-verified"})

# Model-recalled games (audited by consensus.merge_sources). They are evidence, but
# NOT facts: "llm-corroborated" agreed with an independent anchor, "llm-recall" did not.
LLM_SOURCES = frozenset({"llm-recall", "llm-corroborated"})


def data_confidence(games):
    """Describe how solid a form list is, in words the UI can show.

    The v5.1.0 ladder, strongest first:

        "verified"              models agree AND the open-data anchor confirms the result
        "cross-checked"         independent model families agree; no anchor for that league
        "single source"         one source only - recorded, never presented as verified
        "disputed"              sources disagreed; majority answer, weakest evidence (v5.1.0)
        "fabricated"            random/synthetic placeholder data (AI-mode only)

    "none" is returned for an empty list. Legacy labels (api-football-verified,
    llm-corroborated) still map onto the same three levels so old logs stay readable.
    """
    srcs = {str(g.get("source", "")) for g in (games or [])}
    if not srcs:
        return "none"
    if srcs & {"consensus-disputed"}:
        # Disputed data is kept so the match is visible at all, but it is the weakest rung
        # and it is reported as such - never rounded up to "cross-checked".
        return "disputed"
    if srcs & {"synthetic-fallback", "synthetic"}:
        return "fabricated"
    # A form list is only as strong as its WEAKEST game: 4 verified games + 1 unconfirmed
    # game is not "verified". Map each game to a rank and report the weakest one, which also
    # handles a mixed list (an earlier version compared the whole set to each level at once,
    # so a list holding two different good labels matched nothing and returned "partial").
    rank = {}
    for s in srcs:
        if s in ("consensus-verified", "api-football-verified"):
            rank[s] = 0
        elif s in ("consensus-checked", "llm-corroborated"):
            rank[s] = 1
        elif s in ({"consensus-single"} | LLM_SOURCES):
            rank[s] = 2
        elif s == "consensus-disputed":
            rank[s] = 3
        else:
            rank[s] = 3
    weakest = max(rank.values())
    return {0: "verified", 1: "cross-checked", 2: "single source"}.get(weakest, "partial")


def _is_fabricated(games):
    """True when ANY game in the list was invented rather than measured.

    Conservative on purpose: one fabricated game is enough to disqualify the whole list,
    because "5 games" made of 4 real + 1 random is still not evidence.
    """
    return any(str(g.get("source", "")) in FABRICATED_SOURCES for g in (games or []))


# Words that are not part of a team name when parsing natural-language requests.
# Example: for "predict Arsenal vs Chelsea today", a naive split on "vs" gives
# "predict Arsenal" and "Chelsea today". These filler words are removed from each side.
_FILLER_WORDS = {
    "predict", "prediction", "predicting", "bet", "betting", "match", "game", "games",
    "today", "tomorrow", "yesterday", "tonight", "please", "the", "a", "an", "on", "in",
    "for", "about", "tell", "me", "what", "who", "will", "win", "wins", "winner", "worth",
    "good", "pick", "give", "show", "analyse", "analyze", "analysis", "vs", "v", "v.",
    "versus", "against", "last", "home", "away", "form", "how", "is", "are", "do", "does",
    "should", "i", "my", "think", "feel", "between", "of", "to", "and", "or", "score",
}


def _clean_team_name(s):
    """Strip punctuation and filler words from one side of a 'X vs Y' split.

    Example:  "predict Arsenal?  "  ->  "Arsenal"
    Returns None when nothing is left (so the caller knows the parse failed).
    """
    # Remove surrounding whitespace and any trailing "?" ".", "!" etc. (team names never
    # contain these), then drop every word found in _FILLER_WORDS and rebuild the name.
    s = (s or "").strip().strip("?.!,:;\"'()")
    words = [w for w in s.split() if w.lower().strip("?.!,:;\"'()") not in _FILLER_WORDS]
    # `" ".join(...) or None` -> an empty result becomes None instead of an empty string.
    return " ".join(words).strip() or None


def parse_match_query(query, known_teams=None):
    """Extract (home, away) from a natural-language request.

    Handles: 'Newcastle vs Everton', 'predict Arsenal vs Chelsea?', 'X versus Y',
    'who wins Real Madrid vs Barcelona today', 'bet on Newcastle against Everton',
    'Real Madrid last 5 home form vs Barcelona away'.
    Returns None when two teams cannot be identified.
    """
    q = (query or "").strip()
    if not q:
        return None

    # --- Strategy 1 (most robust): look for two KNOWN team names, in order of appearance ---
    # We only try this when the caller passes its team cache/list, because a known list lets
    # us match exact names ("Real Madrid") instead of guessing where the name ends.
    if known_teams:
        low = q.lower()  # case-insensitive search
        hits = []
        # Sort longest-first so "Manchester United" is matched before a shorter name that
        # happens to be contained inside it. set(...) removes duplicates first.
        for t in sorted(set(known_teams), key=len, reverse=True):
            # \b-style boundaries done manually: the characters around the name must not be
            # letters/digits, so "Inter" does not match inside "Intercity".
            m = re.search(r"(?<![a-z0-9])" + re.escape(t.lower()) + r"(?![a-z0-9])", low)
            if m:
                hits.append((m.start(), t))  # remember WHERE it was found
        hits.sort(key=lambda x: x[0])        # put them in the order they appear in the text
        if len(hits) >= 2:
            # First name mentioned = home team (a convention of this app), second = away.
            return hits[0][1], hits[1][1]

    # --- Strategy 2 (fallback): split on vs / v / versus / against, then clean each side ---
    # (.+?)\s+(?:vs\.?|v\.?|versus|against)\s+(.+)   means:
    #   anything, a space, one of the connectors, a space, the rest.
    m = re.search(r"(.+?)\s+(?:vs\.?|v\.?|versus|against)\s+(.+)", q, re.IGNORECASE)
    if m:
        home, away = _clean_team_name(m.group(1)), _clean_team_name(m.group(2))
        if home and away:      # both sides must survive the cleanup
            return home, away
    return None                # we could not find two teams


def parse_day_query(query):
    """Return an ISO date string if the query asks about a specific day, else None.
    Handles 'today', 'tonight', 'tomorrow', 'yesterday' and explicit YYYY-MM-DD."""
    q = (query or "").lower()
    today = datetime.now().date()
    # Simple keyword checks. Note: the order matters - a query containing "tomorrow"
    # but not "today" is checked after "today", which is fine because the words differ.
    if "today" in q or "tonight" in q or "now" in q:
        return today.isoformat()                       # e.g. "2026-11-28"
    if "tomorrow" in q:
        return (today + timedelta(days=1)).isoformat()  # add one day
    if "yesterday" in q:
        return (today - timedelta(days=1)).isoformat()  # subtract one day
    # Explicit date written by the user, e.g. "matches on 2026-11-05".
    m = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", q)
    if m:
        return m.group(1)
    return None


def parse_count(query, default=3):
    """Extract how many matches the user wants predicted: 'any 3 matches', 'top 5 games', etc."""
    # \b(\d{1,2})\s*(?:matches?|games?|...) matches a 1-2 digit number followed by one of
    # those nouns. The `s?` makes it accept both singular and plural.
    m = re.search(r"\b(\d{1,2})\s*(?:matches?|games?|fixtures?|picks?|bets?)", (query or "").lower())
    if m:
        # Clamp to a sane range, 1..20, so nobody can ask the app to predict 99 matches and
        # burn through the whole API quota.
        return max(1, min(20, int(m.group(1))))
    return default


def wants_prediction(query):
    """True if the query asks for predictions/forecasts rather than just a fixture list."""
    q = (query or "").lower()
    # Either the user named a number of games ("3 matches") ...
    return bool(re.search(r"\b\d{1,2}\s*(?:matches?|games?|fixtures?)", q)) or any(
        # ... or used one of these intent keywords.
        k in q for k in ("predict", "forecast", "safest", "best", "top", "bet", "who will win", "winner"))


def pick_from_pred(pred, home_team, away_team):
    """Derive the picked side ('H' / 'D' / 'A') from a prediction string (used by backtests).

    The engine returns a human-readable sentence, so the backtest needs to turn that
    sentence back into a machine-checkable pick (Home win / Draw / Away win).
    """
    p = pred or ""

    # Pattern used by the engine: "FINAL: <Team> WIN SURE ..." or "FINAL: <Team> WIN - Double..."
    # We capture the team name between "FINAL:" and "WIN"/"slight lean".
    m = re.search(r"FINAL:\s*(.+?)\s+(?:WIN|slight lean)", p, re.IGNORECASE)
    if m:
        team = m.group(1).strip().lower()
        if team == home_team.lower():
            return "H"
        if team == away_team.lower():
            return "A"

    # No team extracted: a "DRAW" mention is treated as a draw pick.
    if "DRAW" in p.upper():
        return "D"

    # Last resort: whichever team name appears first in the text is the pick.
    hi = p.lower().find(home_team.lower())
    ai = p.lower().find(away_team.lower())
    if hi != -1 and (ai == -1 or hi < ai):
        return "H"
    if ai != -1:
        return "A"
    return "D"


def blend_stats_early(season_stats, last5_stats, n_games):
    """80/20 blend + form weight (kept for compatibility).

    For every statistic key, take 80% of the season average and 20% of the recent
    (last-5) average. This is the model's core idea: season form is the stable baseline,
    recent form is a nudge. NOTE: the live engine blends inside predict_v4_3; this
    helper is kept so older imports keep working.
    """
    blended = {}
    for k in season_stats:
        blended[k] = season_stats.get(k, 0) * 0.8 + last5_stats.get(k, 0) * 0.2
    return blended


def _recent(games, n=3):
    """Return the n MOST RECENT games from a form list, regardless of its order.

    Why this exists (bug fixed in V4.4.1): the form list is newest-first everywhere in
    this app (the API is sorted reverse=True and the LLM/synthetic prompts say
    "most recent first"). The old code used `games[-3:]`, which is the three OLDEST items
    of a newest-first list - so "last 3 games" actually meant "the 3 oldest games", and a
    team in GOOD form (e.g. 2, 1, 2 goals recently, with 0s months earlier) was wrongly
    flagged as "form collapse". Sorting by date makes the result independent of input order.

    Games without a usable date keep their relative position, so callers that pass
    already-ordered lists behave exactly as before.
    """
    def _key(item):
        idx, g = item
        return (str(g.get("date") or ""), -idx)   # most recent date first; stable on ties

    ordered = [g for _, g in sorted(enumerate(games or []), key=_key, reverse=True)]
    return ordered[:n]


def calculate_form_collapse(games):
    """If 0 goals in 2 of the last 3 games -> collapse.

    A team that failed to score in two of its last three games is in bad shape,
    so strict mode refuses to back it and lenient mode applies a penalty.

    NOTE: only trust this on real/verified data - fabricated (synthetic) games carry no
    signal, so predict_v4_3 skips this check entirely for them (see `_is_fabricated`).
    """
    if len(games) < 3:
        return False  # not enough evidence to call it a collapse
    recent = _recent(games, 3)
    # Count how many of those three games ended with 0 goals. .get(...,0) avoids a KeyError
    # when a game dict has no "goals" key.
    zero_goals = sum(1 for g in recent if g.get("goals", 0) == 0)
    return zero_goals >= 2


def calculate_volatility_penalty(games):
    """If std >1.5 -> volatile.

    Returns the standard deviation ("spread") of goals scored. High spread means the
    team is unpredictable (sometimes 3 goals, sometimes 0), which is risky to bet on.
    Standard deviation = square root of the average squared distance from the mean.
    """
    # Only use games where goals are actually known (not None) - never guess a value.
    goals = [g.get("goals", 0) for g in games if g.get("goals") is not None]
    if len(goals) < 3:
        return 0                     # too few samples: no penalty
    mean = sum(goals) / len(goals)
    var = sum((x - mean) ** 2 for x in goals) / len(goals)   # variance
    return math.sqrt(var)                                    # -> standard deviation


def calculate_possession_trap(poss, shots):
    """60%+ poss + <12 shots = trap.

    A "possession trap" is a team that dominates the ball but creates few chances: the
    possession number looks impressive, yet the team is not actually dangerous. Backing
    such a favourite is a classic betting mistake.
    """
    if poss is None or shots is None:
        return False  # we do not know -> do not accuse anyone
    return poss >= 60 and shots < 12


def _avg_stats(games):
    """Average of each stat, IGNORING missing (None) values - never fabricates.

    Why this matters: the API sometimes does not return a field (e.g. expected goals for
    lower leagues). Treating a missing value as 0 would silently distort the average, so
    we simply skip it and average over whatever real values exist. If a field has no
    values at all, it is omitted from the result and later reads fall back to 0 via
    `.get(key, 0)` at the point of use.
    """
    keys = ["shots", "sot", "goals", "xg", "poss", "opponent_elo", "rest_days"]
    out = {}
    for k in keys:
        vals = [g[k] for g in games if g.get(k) is not None]  # only real values
        if vals:
            out[k] = sum(vals) / len(vals)                    # mean of the real values
    return out


def predict_v4_3(home_games, away_games, home_team, away_team, bankroll=1000, lenient=False,
                 home_season=None, away_season=None):
    """V4.4 prediction engine.

    - Data integrity: averages ignore missing (None) fields; missing fields are reported
      as notes on the status. A side counts as VERIFIED only when every game is sourced
      'consensus-verified' - i.e. independent model recall that the free open-data anchor
      confirms. Anything weaker (cross-checked, single source) is not called verified.
    - 80/20 blend, VENUE-SPECIFIC: the home team's "last 5" = its last 5 HOME games only;
      the away team's "last 5" = its last 5 AWAY games only (never mixed). When season form
      (last 15 games at the same venue) is supplied, each side's averages are blended
      80% season + 20% last-5. Otherwise last-5 only.
    - lenient=True: never blocks. Safety checks become diff penalties + notes and the
      no-edge branch becomes a small 'lean' prediction. Estimates are always labelled
      AI-mode (never presented as verified).
    - lenient=False (verified mode): a FAILED safety check raises DataQualityError instead
      of returning "AVOID". Why: returning AVOID made a guess look like a judgement. Now
      the only way to get a prediction is verified data that also passes every check.
    - Fabricated data (source 'synthetic-fallback'/'synthetic') is never evidence, so the
      safety checks are skipped for it entirely - inventing a *risk* is worse than
      inventing a number. The output is still labelled AI-mode.

    ARGUMENTS
        home_games / away_games : lists of game dicts for the home and away team.
                                  Each dict has keys like shots, sot, goals, xg, poss,
                                  opponent_elo, rest_days and "source".
        home_team / away_team   : names, used only for the human-readable text.
        bankroll                : total money; only affects the stake elsewhere, not diff.
        lenient                 : see above (AI-mode).
        home_season/away_season : optional longer samples (last 15 venue games).

    RETURNS a 5-tuple:
        (prediction_text, status_text, diff, diff_enhanced, is_unverified)
        diff_enhanced is currently the same number as diff (kept for API compatibility).
    """
    notes = []  # human-readable warnings appended to the status string at the end

    # ---------- Guard: we need at least some games on both sides ----------
    if not home_games or not away_games:
        if lenient:
            # Lenient mode never blocks. Replace the missing side with a neutral "average
            # team" template so the maths can still run. It is explicitly marked as
            # synthetic so the result can never be shown as verified.
            default_game = {"shots": 13, "sot": 4, "goals": 1, "xg": 1.2, "poss": 52,
                            "opponent_elo": 1600, "rest_days": 4, "source": "synthetic-fallback",
                            "missing_fields": ["shots", "sot", "goals", "xg", "poss"]}
            # `home_games or [...]`: keep real games if present, else use 5 copies of the
            # template. dict(...) makes a fresh copy per game so they can be mutated safely.
            home_games = home_games or [dict(default_game) for _ in range(5)]
            away_games = away_games or [dict(default_game) for _ in range(5)]
            notes.append("missing side replaced with neutral defaults")
        else:
            # Verified mode: no genuine data = no prediction. This is the app's headline
            # promise ("no genuine data, no prediction") - enforced by raising, not by
            # returning a fake-looking AVOID verdict.
            raise DataQualityError("no genuine data for one or both sides")

    # Are these numbers real? If any game was invented, every safety check below would be
    # judging random noise, so they are all skipped (the output is still labelled AI-mode).
    fabricated = _is_fabricated(home_games) or _is_fabricated(away_games)

    # ---------- Safety check 1: form collapse ----------
    # In strict mode a collapse is a hard stop (AVOID). In lenient mode we soften it into
    # a penalty on `diff`. Note the sign: a collapse hurts the home side (-2.0) but is
    # actually good news for the away side (+2.0).
    form_penalty = 0.0
    if fabricated:
        notes.append("safety checks skipped: fabricated data (no real matches behind it)")
    else:
        home_collapse = calculate_form_collapse(home_games)
        away_collapse = calculate_form_collapse(away_games)
        if home_collapse:
            if lenient:
                notes.append(f"{home_team} form-collapse risk (0 goals in 2 of last 3)")
                form_penalty -= 2.0
            else:
                raise DataQualityError(f"{home_team} form collapse (0 goals in 2 of last 3)")
        if away_collapse:
            if lenient:
                notes.append(f"{away_team} form-collapse risk (0 goals in 2 of last 3)")
                form_penalty += 2.0
            else:
                raise DataQualityError(f"{away_team} form collapse (0 goals in 2 of last 3)")

    # ---------- Averages (missing fields ignored) + genuine 80/20 season/form blend ----------
    hs = _avg_stats(home_games)   # home-side averages from recent venue games
    aw = _avg_stats(away_games)   # away-side averages
    if home_season:
        # Blend per statistic: 80% season average + 20% recent average.
        # set(hs) | set(ss) = every key present in either dict (union), so a stat that only
        # exists in one of the two samples still gets a blended value.
        ss = _avg_stats(home_season)
        hs = {k: 0.8 * ss.get(k, hs.get(k, 0)) + 0.2 * hs.get(k, 0) for k in set(hs) | set(ss)}
    if away_season:
        ss = _avg_stats(away_season)
        aw = {k: 0.8 * ss.get(k, aw.get(k, 0)) + 0.2 * aw.get(k, 0) for k in set(aw) | set(ss)}

    # ---------- Make missing fields visible (data integrity) ----------
    # Every audited game carries missing_fields, filled in by consensus.merge_sources: the
    # names of detail fields (xG, shots, possession) that NO agreeing source could provide.
    # They stay None in the maths - surfacing them is how "we did not know this" stays visible.
    missing = sorted({f for g in (home_games + away_games)
                      if str(g.get("source", "")).startswith(("consensus", "api-football"))
                      for f in (g.get("missing_fields") or [])})
    if missing:
        notes.append("missing fields: " + ", ".join(missing))

    # Fields exactly ONE source supplied. They are used (throwing away real numbers would be
    # wasteful) but they are announced, because "one model remembered this" is weaker evidence
    # than "two models agreed" - and the user deserves to know which one they are looking at.
    unconfirmed = sorted({f for g in (home_games + away_games)
                          for f in (g.get("unconfirmed_fields") or [])})
    if unconfirmed:
        notes.append("single-source fields: " + ", ".join(unconfirmed))

    # ---------- Safety check 2: volatility ----------
    # Unpredictable goal output (std > 1.5) costs a flat 1.0 of confidence.
    volatility_penalty = 0
    if not fabricated and (calculate_volatility_penalty(home_games) > 1.5
                           or calculate_volatility_penalty(away_games) > 1.5):
        volatility_penalty = 1.0
        if lenient:
            notes.append("high goal volatility")

    # ---------- Safety check 3: possession trap (home side only) ----------
    # Only runs when both poss & shots are actually known - we never punish unknown data.
    poss_penalty = 0.0
    if not fabricated and calculate_possession_trap(hs.get("poss"), hs.get("shots")):
        if lenient:
            notes.append(f"{home_team} possession-trap pattern ({hs['poss']:.0f}% poss, {hs['shots']:.0f} shots)")
            poss_penalty -= 1.5
        else:
            raise DataQualityError(f"{home_team} possession trap ({hs['poss']:.0f}% poss, {hs['shots']:.0f} shots)")

    # ---------- The core number: base_diff ----------
    # Compare the two teams' averages, weighting each stat by how predictive it is:
    #   goals   x 2.0  <- the most direct signal
    #   xG      x 1.5  <- underlying quality of chances
    #   SOT     x 0.3  <- small nudge for shot accuracy
    # Missing keys contribute 0 thanks to .get(key, 0), so `diff` still works on thinner data.
    base_diff = ((hs.get("goals", 0) - aw.get("goals", 0)) * 2.0
                 + (hs.get("xg", 0) - aw.get("xg", 0)) * 1.5
                 + (hs.get("sot", 0) - aw.get("sot", 0)) * 0.3)

    # ---------- Opponent strength adjustment (+9% weight) ----------
    # Beating strong opponents means more than beating weak ones. We look at the average
    # Elo of the OPPONENTS each side faced: a higher number means harder fixtures.
    # Dividing by 100 converts Elo points into a small coefficient.
    elo_diff = ((hs.get("opponent_elo", 1500) - aw.get("opponent_elo", 1500)) / 100.0) * 0.09

    # ---------- Rest days / travel (+5% weight) ----------
    # More rest than the opponent is a small advantage (freshness). One day = 0.05.
    rest_diff = (hs.get("rest_days", 4) - aw.get("rest_days", 4)) * 0.05

    # ---------- Home advantage ----------
    # A constant bonus for the home side, roughly worth +0.30 goals (crowd, referee
    # tendencies, no travel). It is added AFTER the differences above.
    home_bonus = 1.5

    # Combine everything into the final edge. Positive = home favoured.
    diff = base_diff - elo_diff + rest_diff + home_bonus - volatility_penalty + form_penalty + poss_penalty

    # ---------- xG overperformance penalty (+7%) ----------
    # If a team scored much more than its xG (more than one extra goal on average), its
    # goal numbers are probably flattered by luck and likely to fall back to earth: shave
    # 0.7 off home side's edge, or add 0.7 when it is the away side that got lucky.
    # Guarded with `in` checks so we only apply it when xG is genuinely known.
    if "xg" in hs and "goals" in hs and hs["goals"] > hs["xg"] + 1.0:
        diff -= 0.7
    if "xg" in aw and "goals" in aw and aw["goals"] > aw["xg"] + 1.0:
        diff += 0.7

    # ---------- Verified or not? ----------
    # "Verified" has one meaning: every game on both sides is consensus-verified (models and
    # the open-data anchor agree). `any(...)` is True if even ONE game is weaker - and a form
    # list is only as strong as its weakest game. Legacy labels stay in the set so historical
    # log rows keep scoring the same way.
    is_unverified = any(str(g.get("source", "")) not in VERIFIED_SOURCE_LABELS
                        for g in (home_games + away_games))

    # ---------- Turn the number into a decision ----------
    # The thresholds are the model's confidence bands. |diff| >= 5 is a strong (SURE)
    # edge, >= 3 is a moderate (Double Chance) edge, otherwise no edge.
    if diff >= 5.0:
        pred = f"FINAL: {home_team} WIN SURE - SURE BET {MODEL_VERSION} (diff {diff:.1f})"
        status = "🟢 SURE - 2% Bankroll"
    elif diff >= 3.0:
        pred = f"FINAL: {home_team} WIN - Double Chance (diff {diff:.1f})"
        status = "🟡 Double - 1% Bankroll"
    elif diff <= -5.0:
        pred = f"FINAL: {away_team} WIN SURE - SURE BET {MODEL_VERSION} (diff {diff:.1f})"
        status = "🟢 SURE - 2% Bankroll"
    elif diff <= -3.0:
        pred = f"FINAL: {away_team} WIN - Double Chance (diff {diff:.1f})"
        status = "🟡 Double - 1% Bankroll"
    elif lenient:
        # No clear edge, but lenient mode is not allowed to say AVOID: give a weak "lean"
        # towards whoever is slightly ahead and cap the stake at 0.5%.
        lean = home_team if diff >= 0 else away_team
        pred = f"FINAL: {lean} slight lean / DRAW risk (diff {diff:.1f}) - LENIENT MODE"
        status = "🟡 LEAN - 0.5% max" + (" (AI-mode)" if is_unverified else " (verified, weak edge)")
    else:
        # Strict mode: no edge = no bet. This is what protects the bankroll.
        pred = f"FINAL: DRAW or AVOID - No edge (diff {diff:.1f})"
        status = "🔴 AVOID - 0% Stake"

    # ---------- stake caps: one place, so the sentence reads properly ----------
    # Two separate reasons can cap a stake, and a pick can hit both:
    #   * the data is estimated (is_unverified) -> 0.5%, never the full 2%;
    #   * the data is DISPUTED (sources disagreed, v5.1.0) -> 0.5% as well. Keeping the
    #     match visible is a courtesy to the user, not a reason to bet more on it.
    # Replacing the "N% Bankroll" clause (rather than the bare number) keeps the string
    # readable: "🟢 SURE - 0.5% Bankroll (disputed data ...)".
    confidence = data_confidence(home_games + away_games)
    disputed = (confidence == "disputed"
                or any(str(g.get("source", "")) == "consensus-disputed"
                       for g in (home_games + away_games)))
    cap_note = None
    if disputed:
        cap_note = "disputed data - sources disagree, treat as weak"
    elif is_unverified and "SURE" in status:
        cap_note = "AI-mode - estimates are never shown as verified"
    elif confidence in ("recalled (unverified)", "recalled+cross-checked"):
        # State the evidence level in the status itself: an LLM-only pick must never look
        # identical to a verified one, even though both may say "SURE".
        status = status + f" | 🧠 data: {confidence}"
    if cap_note:
        status = re.sub(r"\d+(?:\.\d+)?% Bankroll", "0.5% Bankroll", status)
        status = status + f" | ⚖️ {cap_note}" if disputed else status + f" | 🧠 {cap_note}"
    # Attach every note collected above so nothing is hidden from the user.
    if notes:
        status = status + " | ⚠️ " + "; ".join(notes)

    # diff is returned twice (the second slot is the "enhanced" diff used by the UI/logs).
    return pred, status, diff, diff, is_unverified


def calculate_bankroll_stake_v4_3(status, bankroll):
    """Convert a status string into (stake_amount, stake_label).

    The status string is the single source of truth for risk, so we simply look for the
    percentage marker inside it:
        0%      -> no bet (FLAGGED / AVOID)
        0.5%    -> capped: estimated (AI-mode) OR disputed data
        1%      -> Double Chance pick
        2%      -> fully verified SURE pick
    Returns a tuple: (money to stake, short label for the UI).
    """
    # No bet cases come first: FLAGGED, AVOID, or any explicit "0%".
    if "FLAGGED" in status or "AVOID" in status or "0%" in status:
        return 0, "0% - AVOID"
    if "0.5%" in status:
        return bankroll * 0.005, "0.5% - capped (estimated or disputed data)"
    if "1%" in status:
        return bankroll * 0.01, "1% - Double"
    if "2%" in status:
        return bankroll * 0.02, "2% - SURE VERIFIED"
    # Unknown status: be safe and stake nothing.
    return 0, "0%"
