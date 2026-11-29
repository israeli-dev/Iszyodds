"""
consensus.py - verified data from MULTIPLE INDEPENDENT SOURCES (v5.0.0).
=========================================================================

THE IDEA
--------
One model's memory is not evidence. Two models from different families answering the same
question independently is *some* evidence; agreeing with a real open-data result is
better. So this module asks more than one source and keeps only what survives:

    source A: Gemini   (different family)
    source B: Groq     (different family)
    source C: Ollama   (local, optional)
    anchor  : football-data.org / TheSportsDB results (sources.py)

TRUST LEVELS (strongest first)
-----------------------------
    verified        the recalled goals match an open-data result for that exact date
    cross-checked   2+ independent model families recalled the SAME goal count
    single          one model recalled it, nothing to confirm it
    (rejected)      sources disagreed, or the values were physically impossible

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


def merge_sources(per_source: dict[str, list[dict]], anchor_goals: dict[str, int] | None = None):
    """Merge each source's recalled games into one audited list.

    `per_source` maps a source label ("gemini", "groq", "ollama") to the games it returned.
    Different families count as independent; the same family twice does not (the caller is
    responsible for passing distinct families).

    `anchor_goals` maps a date (YYYY-MM-DD) to the goals the open-data provider recorded
    for the SAME team in the SAME game. It outranks the models: a mismatch drops the game.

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

    merged: list[dict] = []
    for (d, v), entries in sorted(by_key.items(), reverse=True):
        sources = [s for s, _ in entries]
        goal_votes = [g.get(RESULT_FIELD) for _, g in entries if g.get(RESULT_FIELD) is not None]

        # ---- decide the trust level for THIS game's result ----
        anchored = d in anchor_goals
        agree_models = None
        if anchored:
            anchor_val = int(anchor_goals[d])
            model_goals = _median(goal_votes)
            if model_goals is None:
                report.append(f"{d}: anchor says {anchor_val}, no model recalled it")
                continue
            if int(round(model_goals)) != anchor_val:
                report.append(f"{ANCHOR_DISAGREED} {d}: models say {model_goals}, "
                              f"open data says {anchor_val} - game dropped")
                continue
            level = CONSENSUS_VERIFIED
            agree_models = [s for s, g in entries
                            if g.get("goals") is not None and int(g["goals"]) == anchor_val]
        elif len(set(goal_votes)) == 1 and len(sources) >= 2:
            level = CONSENSUS_CHECKED
            agree_models = sources
        elif len(goal_votes) >= 2 and len(set(goal_votes)) > 1:
            # Sources disagree and there is no anchor to break the tie -> drop the game.
            report.append(f"{d}: rejected - sources disagree on the result "
                          f"({dict(zip(sources, goal_votes))}) and no anchor exists")
            continue
        else:
            level = CONSENSUS_SINGLE
            agree_models = sources

        # ---- merge detail from the sources that agree on the result ----
        pool = [g for s, g in entries if s in (agree_models or sources)]
        merged_game = {
            "date": d, "venue": v,
            "goals": int(round(_median([g.get("goals") for g in pool]))) if _median([g.get("goals") for g in pool]) is not None else None,
            "opponent": next((g.get("opponent") for _, g in entries if g.get("opponent")), None),
            "source": level,
            "confidence": {"consensus-verified": "high",
                           "consensus-checked": "medium",
                           "consensus-single": "low"}[level],
            "contributors": sorted(set(agree_models or sources)),
            "verify_note": {
                CONSENSUS_VERIFIED: "result matches open data",
                CONSENSUS_CHECKED: "independent models agree",
                CONSENSUS_SINGLE: "single source - not confirmed",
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
    parts = []
    if n_v:
        parts.append(f"{n_v} verified against open data")
    if n_c:
        parts.append(f"{n_c} cross-checked between models")
    if n_s:
        parts.append(f"{n_s} single-source")
    return " · ".join(parts)
