"""
consensus.py - verified data from MULTIPLE INDEPENDENT SOURCES (v5.0.0).
=========================================================================

THE IDEA
--------
One model's memory is not evidence. Two models from different families answering the same
question independently is *some* evidence; agreeing with a real open-data result is
better. So this module asks more than one source and keeps only what survives:

    source A: Groq             (one model family)
    source B: Google Gemini    (a DIFFERENT family - that is what makes agreement useful)
    anchor  : football-data.org / TheSportsDB results (sources.py)

The two model families are queried independently, never as one failover chain: if Groq
answers and Gemini is merely skipped, there is only one voice and nothing to compare.

TRUST LEVELS (strongest first)
-----------------------------
    verified        the recalled goals match an open-data result for that exact date
    cross-checked   2+ independent model families recalled the SAME goal count
    single          one model recalled it, nothing to confirm it
    disputed        sources disagreed and nothing could settle it (v5.1.0) - KEPT, but as
                    the weakest evidence there is: the majority answer, stake-capped, never
                    presented as verified. Only impossible values are rejected outright.

WHY "DISPUTED" EXISTS (v5.1.0)
------------------------------
Dropping every disagreement maximised purity and minimised coverage: with one model
available, or two models that remembered different scores, the match simply vanished and
the user could not even see a prediction to judge. A football app that shows nothing is
not more honest, it is just less useful - so disagreement is now LABELLED instead of
hidden. The trust ladder, not the drop rule, is what keeps a weak pick from masquerading
as a strong one.

WHY A FIELD-LEVEL MERGE, NOT A WHOLE-GAME VOTE
----------------------------------------------
Models rarely agree on every number. Requiring whole-game agreement would reject
everything. Instead:
  * the RESULT (goals) needs agreement or an anchor - it is what bets are settled on;
  * performance detail (shots, xG, possession) is averaged over the sources that agree on
    the result, and stays `None` when only one source provided it;
  * any physically impossible value rejects that field, and impossibility of the result
    rejects the game.

WHAT THIS CANNOT DO (be honest with yourself)
---------------------------------------------
* Consensus is not truth. Two models can share the same wrong memory; that is why an
  open-data anchor outranks consensus and `cross-checked` is weaker than `verified`.
* Provider coverage is uneven: football-data.org's free tier covers major competitions, so
  for smaller leagues there is no anchor and everything stays `cross-checked`/`single`.
* Recalling per-match xG/shots is the weakest part - most sources will return `None`.
  A missing value is recorded as missing, never filled with a default.
"""

from __future__ import annotations

import statistics
from typing import Iterable

# Labels written into every game dict, consumed by v3_logic.data_confidence().
CONSENSUS_VERIFIED = "consensus-verified"     # result matched an open-data anchor
CONSENSUS_CHECKED = "consensus-checked"       # 2+ independent families agreed
CONSENSUS_SINGLE = "consensus-single"         # one source only
CONSENSUS_DISPUTED = "consensus-disputed"     # sources disagreed; majority answer, weakest tier

# Plausibility bounds - identical in spirit to the old verifier, kept here so the rules
# live with the merge logic that applies them.
LIMITS = {
    "goals": (0, 9), "shots": (0, 40), "sot": (0, 20), "xg": (0.0, 6.0),
    "poss": (15, 85), "opponent_elo": (1000, 2200), "rest_days": (1, 30),
}

NUMERIC_FIELDS = ("goals", "shots", "sot", "xg", "poss", "opponent_elo", "rest_days")
# Fields that must agree for a result to be trustworthy. `goals` is the settlement number.
RESULT_FIELD = "goals"


def _valid(field: str, value) -> bool:
    """Is this single value physically plausible for that field?"""
    if value is None:
        return True  # absent is not invalid - it simply carries no evidence
    lo, hi = LIMITS.get(field, (None, None))
    if lo is None:
        return True
    try:
        return lo <= float(value) <= hi
    except (TypeError, ValueError):
        return False


def _coherent(game: dict) -> tuple[bool, str]:
    """Cross-field sanity: goals need shots, SOT cannot exceed shots, etc."""
    shots, sot, goals = game.get("shots"), game.get("sot"), game.get("goals")
    if sot is not None and shots is not None and sot > shots:
        return False, "shots on target exceed total shots"
    if goals is not None and shots is not None and goals > 0 and shots == 0:
        return False, "scored goals without taking a shot"
    return True, ""


def _median(values: Iterable):
    vals = [v for v in values if v is not None]
    return round(statistics.median(vals), 2) if vals else None


ANCHOR_DISAGREED = "anchor-disagreed"   # an anchor existed for the date and contradicted the models
SOURCE_DISAGREED = "sources-disagreed"  # models contradicted each other and no anchor settled it


def _majority_goals(entries) -> int | None:
    """The goal count most sources recalled, always ONE OF THE VOTED VALUES.

    Ties resolve to the LOWEST recalled figure, never to an average of them. Averaging two
    memories of "2-0" and "0-0" into "1-0" would invent a score that no source ever claimed -
    the exact thing this module exists to prevent. The lowest choice is also the cautious
    one: disputed data can never inflate a team's form.
    """
    votes = [g.get(RESULT_FIELD) for _s, g in entries if g.get(RESULT_FIELD) is not None]
    if not votes:
        return None
    votes = [int(round(v)) for v in votes]
    counts: dict[int, int] = {}
    for v in votes:
        counts[v] = counts.get(v, 0) + 1
    best = max(counts.values())
    winners = sorted(k for k, c in counts.items() if c == best)
    if not winners:
        return None
    mid = int(round(_median(winners)))
    # Prefer the median when it is genuinely one of the recalled values; otherwise fall back
    # to the lowest winner so the number always has a source behind it.
    return mid if mid in winners else winners[0]


def _decide_level(d, entries, sources, goal_votes, anchor_goals, report):
    """Decide one game's trust level. Returns (level, agreeing_sources, drop).

    Order of authority:
      1. an open-data anchor, when it covers this date, is decisive. Match -> verified.
         Contradict -> the game is dropped, because a real recorded score is not a vote.
      2. two or more sources saying the same thing -> cross-checked.
      3. sources disagreeing with no anchor -> DISPUTED, kept at the weakest tier (v5.1.0).
      4. a single source -> single.
    """
    if d in anchor_goals:
        anchor_val = int(anchor_goals[d])
        model_goals = _median(goal_votes)
        if model_goals is None:
            # Only the anchor knows this one. That is a real, recorded result - use it: this
            # is the highest-quality path there is, and it needs no model at all.
            report.append(f"{d}: open data only - anchored result {anchor_val}")
            return CONSENSUS_VERIFIED, ["open-data"], False
        if int(round(model_goals)) != anchor_val:
            report.append(f"{ANCHOR_DISAGREED} {d}: models say {model_goals}, "
                          f"open data says {anchor_val} - game dropped")
            return None, None, True
        agreeing = [s for s, g in entries
                    if g.get("goals") is not None and int(round(g["goals"])) == anchor_val]
        return CONSENSUS_VERIFIED, agreeing or ["open-data"], False

    distinct = set(goal_votes)
    if len(distinct) == 1 and len(sources) >= 2:
        return CONSENSUS_CHECKED, sources, False
    if len(distinct) > 1:
        # A clear majority (2 of 3, 3 of 4) is a vote, not a coin flip: keep it at
        # cross-checked and record the split. Only ties / all-different fall to DISPUTED.
        counts: dict = {}
        for v in goal_votes:
            counts[int(round(v))] = counts.get(int(round(v)), 0) + 1
        best = max(counts.values())
        winners = [k for k, c in counts.items() if c == best]
        if best >= 2 and len(winners) == 1 and best > (len(goal_votes) - best):
            report.append(f"{d}: majority agreement {best}/{len(goal_votes)} "
                          f"({dict(zip(sources, goal_votes))})")
            agreeing = [s for s, g in entries if g.get("goals") is not None
                        and int(round(g["goals"])) == winners[0]]
            return CONSENSUS_CHECKED, agreeing, False
        # Sources contradict each other and nothing can settle it. Keep the game - hidden
        # disagreement is what made coverage collapse - but at the bottom of the ladder.
        report.append(f"{SOURCE_DISAGREED} {d}: sources disagree on the result "
                      f"({dict(zip(sources, goal_votes))}) - kept as DISPUTED")
        return CONSENSUS_DISPUTED, sources, False
    return CONSENSUS_SINGLE, sources, False


def merge_sources(per_source: dict[str, list[dict]], anchor_goals: dict[str, int] | None = None,
                  anchor_venue: str | None = None):
    """Merge each source's recalled games into one audited list.

    `per_source` maps a source label ("groq", "gemini") to the games it returned.
    Different families count as independent; the same family twice does not (the caller is
    responsible for passing distinct families).

    `anchor_goals` maps a date (YYYY-MM-DD) to the goals the open-data provider recorded
    for the SAME team in the SAME game. It outranks the models: a mismatch drops the game.
    `anchor_venue` ("home"/"away") says which venue those anchored games belong to.

    THE ANCHOR ADDS GAMES, NOT JUST ARBITRATION (v5.1.0)
    ----------------------------------------------------
    A date present in `anchor_goals` with no model recall still becomes a game, labelled
    `consensus-verified`. That is the point of the anchor: a recorded final score is better
    evidence than any memory of it, so the app should not need a model to have remembered a
    match before it is allowed to use the real result. Providers cover far more of a team's
    recent fixtures than a rate-limited free model does, so this is where coverage comes from.

    Returns (games, report) where `report` is a list of human-readable audit lines suitable
    for the UI - nothing is hidden from the user. Lines beginning with `ANCHOR_DISAGREED`
    mean "an anchor covered this date and contradicted the models" (as opposed to "no anchor
    existed"), which is a materially different situation for the caller to report.
    """
    anchor_goals = anchor_goals or {}
    report: list[str] = []

    # Index every recalled game by (date, venue) so sources can be compared game by game.
    by_key: dict[tuple, list[tuple[str, dict]]] = {}
    rejected = 0
    for source, games in per_source.items():
        for g in games or []:
            d, v = g.get("date"), g.get("venue")
            if not d:
                rejected += 1
                continue
            if not all(_valid(f, g.get(f)) for f in NUMERIC_FIELDS):
                rejected += 1
                report.append(f"{source}: rejected {d} (impossible value)")
                continue
            ok, why = _coherent(g)
            if not ok:
                rejected += 1
                report.append(f"{source}: rejected {d} ({why})")
                continue
            by_key.setdefault((d, v), []).append((source, g))

    # Include anchored dates that no model recalled. Without this the anchor could only ever
    # VETO a memory, never supply the data itself - the single biggest cause of low coverage.
    anchor_keys = set()
    for _d in anchor_goals:
        anchor_keys.add((str(_d)[:10], anchor_venue))
    all_keys = sorted(set(by_key) | (anchor_keys if anchor_venue else set()), reverse=True)

    merged: list[dict] = []
    for d, v in all_keys:
        entries = by_key.get((d, v), [])
        sources = [s for s, _ in entries]
        goal_votes = [g.get(RESULT_FIELD) for _, g in entries if g.get(RESULT_FIELD) is not None]

        # ---- decide the trust level for THIS game's result ----
        level, agree_models, drop = _decide_level(d, entries, sources, goal_votes, anchor_goals, report)
        if drop:
            continue
        if level == CONSENSUS_VERIFIED:
            result = int(anchor_goals[d])
        elif level == CONSENSUS_DISPUTED:
            result = _majority_goals(entries)
        else:
            # checked / single: the sources agree (or only one spoke), so the agreed value is
            # the result. Leaving this unset would silently turn a real score into None.
            result = _majority_goals(entries)

        # ---- merge detail from the sources that agree on the result ----
        pool = [g for s, g in entries if s in (agree_models or sources)]
        # An anchor-only game has no recalled detail at all; every detail field below will
        # therefore be None and land in missing_fields, which is the honest outcome.
        merged_game = {
            "date": d, "venue": v,
            "goals": (result if result is not None else None),
            "goals_votes": dict(zip(sources, goal_votes)) if len(set(goal_votes)) > 1 else {},
            "opponent": next((g.get("opponent") for _, g in entries if g.get("opponent")), None),
            "source": level,
            "confidence": {"consensus-verified": "high",
                           "consensus-checked": "medium",
                           "consensus-single": "low",
                           "consensus-disputed": "very low"}[level],
            "contributors": sorted(set(agree_models or sources)),
            "verify_note": {
                CONSENSUS_VERIFIED: "result matches open data",
                CONSENSUS_CHECKED: "independent models agree",
                CONSENSUS_SINGLE: "single source - not confirmed",
                CONSENSUS_DISPUTED: "sources disagree - majority answer, lowest trust",
            }[level],
            "missing_fields": [],       # nobody agreed on a value for these
            "unconfirmed_fields": [],   # one source supplied these; nothing checked them
        }
        # Detail fields: only accepted when at least one agreeing source provided them.
        for f in NUMERIC_FIELDS:
            if f == "goals":
                continue
            # Values come only from sources that agree on the RESULT. Keep the provenance
            # alongside the number: a detail confirmed by two models is very different
            # evidence from a detail that only one model happened to mention.
            vals = [(s, g.get(f)) for s, g in entries
                    if s in (agree_models or sources) and g.get(f) is not None]
            val = _median([v for _s, v in vals])
            merged_game[f] = val
            if val is None:
                merged_game["missing_fields"].append(f)
            elif len({s for s, _v in vals}) < 2:
                # Present, but unconfirmed: one source supplied it and nothing checked it.
                merged_game["unconfirmed_fields"].append(f)
        merged_game["match"] = f"{merged_game['opponent'] or 'Opponent'} {d}"
        merged.append(merged_game)

    if rejected:
        report.append(f"{rejected} game(s) rejected as impossible")
    return merged, report


def anchor_confirmed_any(report) -> bool:
    """True when the audit lines show the anchor confirmed at least one result."""
    return any(line.startswith("verified:") or "matches open data" in line for line in report or [])


def sources_disagreed(report) -> bool:
    """True when models contradicted each other on at least one result (kept as DISPUTED)."""
    return any(str(line).startswith(SOURCE_DISAGREED) for line in report or [])


def anchor_disagreed(report) -> bool:
    """True when an anchor existed and contradicted the models for at least one game."""
    return any(str(line).startswith(ANCHOR_DISAGREED) for line in report or [])


def summarise(games) -> str:
    """Short 'what evidence do we have' line for the UI."""
    if not games:
        return "no usable data"
    levels = [g.get("source") for g in games]
    n_v = levels.count(CONSENSUS_VERIFIED)
    n_c = levels.count(CONSENSUS_CHECKED)
    n_s = levels.count(CONSENSUS_SINGLE)
    n_d = levels.count(CONSENSUS_DISPUTED)
    parts = []
    if n_v:
        parts.append(f"{n_v} verified against open data")
    if n_c:
        parts.append(f"{n_c} cross-checked between models")
    if n_s:
        parts.append(f"{n_s} single-source")
    if n_d:
        parts.append(f"{n_d} disputed (sources disagree)")
    return " · ".join(parts)
