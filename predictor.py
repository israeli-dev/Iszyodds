"""
predictor.py - the deterministic prediction engine.
===================================================

WHY THIS FILE EXISTS
--------------------
This is the part the whole refactor is for. A prediction here is a NUMBER COMPUTED FROM
RECORDED FACTS - not an opinion a language model produced. Given the same features it
returns the same answer, every time, and you can check the arithmetic by hand.

THE MODEL (Phase 5)
-------------------
Poisson goal model, the standard approach for football:

    goals ~ Poisson(lambda)

    lambda_home = league_home_baseline
                  x (home attack strength / league average)
                  x (away defence weakness / league average)
                  x home advantage

    lambda_away = league_away_baseline
                  x (away attack strength)
                  x (home defence weakness)

Attack/defence strengths are ratios, so 1.0 means "average for this league" and 1.4 means
"40% better than average". That is what makes the numbers comparable between a team used
to scoring 3 a game in a weak league and one scoring 1 a game in a strong one.

From the two Poisson distributions we compute the full score matrix up to 10 goals each
side, then READ OFF every market from that one matrix:

    home / draw / away, over & under 1.5 / 2.5 / 3.5, both teams to score,
    double chance, most probable scorelines, expected goals per side.

Doing it this way matters: the markets are mutually consistent by construction, so the app
can never show "60% home win" next to markets that imply something else.

WHAT THIS MODULE REFUSES TO DO
------------------------------
* It never predicts when a side has insufficient data. It returns `available: False` and
  the reason, and the UI says so. (This is the Espanyol bug from the screenshot, fixed
  properly: not by asking a model, but by declining.)
* It never treats model confidence as a win probability. `probability` and `confidence`
  are separate fields and mean different things.
* It never adjusts a probability after the fact.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone

import markets as market_registry

MODEL_VERSION = "v6.0.0-poisson"

# Goals beyond 10 each are negligible (probability < 1e-8 for realistic lambdas), so the
# matrix is truncated there. Keeping it finite makes the markets exactly summable.
MAX_GOALS = 10

# Minimum matches per side before a prediction is allowed at all. Below this a Poisson
# rate estimate is noise, and presenting noise as a probability would be dishonest.
MIN_MATCHES_PER_SIDE = 3

# How far a single match may move a strength estimate. A team that scored 8 in one game
# should not be modelled as scoring 8 a game; the clamp keeps one freak result from
# dominating a five-match window.
STRENGTH_CLAMP = (0.35, 2.75)

# SHRINKAGE - the single most important correction in this model.
#
# Attack strength multiplies defence weakness, so two modest over-estimates compound:
# a side scoring 1.67/game facing one conceding 1.67/game produced a 91% home-win
# probability from THREE matches. The backtest measured that over-confidence directly
# (predicted 91%, observed 33%).
#
# The fix is standard in football modelling: pull each estimate toward the league average
# (1.0) in proportion to how little evidence supports it. With a full 15-match window the
# raw estimate is used almost unchanged; with 3 matches it is treated as mostly noise.
#
#   k = n / (n + PRIOR_MATCHES)      strength = 1 + k * (raw - 1)
#
# n = 3,  prior = 10  -> k = 0.23  (a wild early estimate barely moves the answer)
# n = 15, prior = 10  -> k = 0.60
PRIOR_MATCHES = 10.0

#: How far to move the expected-goal rates toward published xG. 0.0 = off, which is the
#: default and the historical behaviour.
#:
#: Off is not timidity, it is the project's own rule: a model that has not demonstrated an
#: improvement does not replace the champion, and no real match data has ever been through this
#: engine. `set_xg_blend()` exists so the value can be measured by walk-forward backtest, which
#: is the only thing that should ever change it.
XG_BLEND = 0.0
XG_BLEND_MAX = 0.75

#: Same bar as `features.XG_MIN_SAMPLE`, referenced rather than repeated so the two cannot drift.
XG_MIN_SAMPLE = 3

# Markets computed from the same score matrix.
MARKETS = ("home_win", "draw", "away_win",
           "over_1.5", "over_2.5", "over_3.5",
           "under_1.5", "under_2.5", "under_3.5",
           "btts_yes", "btts_no",
           "double_chance_1x", "double_chance_x2", "double_chance_12")


def _clamp(value, bounds):
    return max(bounds[0], min(bounds[1], value))


def _poisson_pmf(k, lam):
    """P(X = k) for X ~ Poisson(lam). Computed directly, so it is readable and testable."""
    if lam <= 0:
        return 1.0 if k == 0 else 0.0
    return math.exp(-lam) * (lam ** k) / math.factorial(k)


def _strength(rate, baseline, n=0, prior=PRIOR_MATCHES):
    """Attack/defence multiplier relative to the league, clamped AND shrunk toward 1.0.

    Returns None when either input is missing - the caller then has no defensible number
    to use, and will decline to predict rather than substitute 1.0.

    `n` is the sample size behind `rate`. It is required, not optional, because a ratio
    built from 3 matches must not carry the same weight as one built from 15: that is what
    produced the over-confident predictions the backtest caught.
    """
    if rate is None or not baseline:
        return None
    raw = _clamp(rate / baseline, STRENGTH_CLAMP)
    if n <= 0:
        return 1.0                     # no evidence at all -> exactly average
    weight = n / (n + prior)
    return 1.0 + weight * (raw - 1.0)


def league_expected_goals(features):
    """Per-side expected goals from the league baseline, or None if the sample is too small."""
    baseline = features.get("league_baseline") or {}
    if not baseline.get("available"):
        return None, None
    return baseline.get("home_goals_avg"), baseline.get("away_goals_avg")


def set_xg_blend(value=0.0):
    """Set how far to move the rates toward published xG. Returns the previous value.

    Exists so the blend can be measured by walk-forward backtest rather than argued about.
    Bounded, because a blend above `XG_BLEND_MAX` stops being a blend and becomes a
    replacement of the goals model by a differently-measured one - a much larger claim than
    "xG adds information", and not one any evidence here supports.
    """
    global XG_BLEND
    if not (0.0 <= value <= XG_BLEND_MAX):
        raise ValueError(f"xG blend must be between 0.0 and {XG_BLEND_MAX}")
    previous = XG_BLEND
    XG_BLEND = float(value)
    return previous


def xg_blend():
    """The current blend, so a report can state what actually ran."""
    return XG_BLEND


def expected_goals(features):
    """The two Poisson rates for this fixture. Returns (lambda_home, lambda_away, notes).

    A note is appended for every input that had to be left out, so the UI can explain the
    calculation instead of hiding it.
    """
    notes = []
    league_home, league_away = league_expected_goals(features)
    if league_home is None:
        return None, None, ["league baseline unavailable"]

    home, away = features.get("home") or {}, features.get("away") or {}

    # Attack = goals scored per game / league average for that side.
    home_n, away_n = home.get("n", 0), away.get("n", 0)

    home_attack = _strength(home.get("goals_for_per_game"), league_home, home_n)
    away_attack = _strength(away.get("goals_for_per_game"), league_away, away_n)

    # Defence = goals conceded per game / league average CONCEDED by that side, which is the
    # opponent's scoring baseline. A lower number means a tighter defence.
    away_defence = _strength(away.get("goals_against_per_game"), league_home, away_n)
    home_defence = _strength(home.get("goals_against_per_game"), league_away, home_n)

    if home_attack is None or away_defence is None:
        return None, None, ["home side lacks a goals sample"]
    if away_attack is None or home_defence is None:
        return None, None, ["away side lacks a goals sample"]

    lambda_home = league_home * home_attack * away_defence
    lambda_away = league_away * away_attack * home_defence

    # Shots on target refinement: when BOTH sides have real shot data, nudge the rates
    # toward what the shot volume implies. Only a nudge - the goals-based estimate stays
    # dominant, because finishing quality varies far more than shot volume.
    hs, as_ = home.get("shots_on_target_per_game"), away.get("shots_on_target_per_game")
    if hs is not None and as_ is not None and home.get("n_sot", 0) >= 3 and away.get("n_sot", 0) >= 3:
        league_sot = (hs + as_) / 2.0
        if league_sot > 0:
            # n_sot MUST be passed. _strength() returns exactly 1.0 when the sample size
            # is 0, so calling it without a count made this refinement a silent no-op while
            # the note still claimed the rates had been adjusted - a dead branch that
            # advertised itself as live. Measured on a simulated league where shots carry
            # more signal than goals: log loss 1.0781 inert vs 1.0780 active, i.e. no
            # established gain. It is enabled because the note must be true, not because the
            # gain is proven.
            sot_home = _strength(hs, league_sot, home.get("n_sot", 0))
            sot_away = _strength(as_, league_sot, away.get("n_sot", 0))
            new_home = 0.85 * lambda_home + 0.15 * (lambda_home * sot_home)
            new_away = 0.85 * lambda_away + 0.15 * (lambda_away * sot_away)
            # Only claim the adjustment when a number actually moved. A note is a statement
            # of fact about what happened, not a description of intent.
            if (round(new_home, 9), round(new_away, 9)) != (round(lambda_home, 9),
                                                            round(lambda_away, 9)):
                lambda_home, lambda_away = new_home, new_away
                notes.append("adjusted 15% toward shots-on-target volume")
            else:
                notes.append("shot volume implies no change from the goals-based rates")
    else:
        notes.append("shot data incomplete - rates based on goals only")

    # ---- expected goals (xG), when and only when the provider genuinely published enough ----
    #
    # xG is a better predictor of future goals than goals themselves, because it measures the
    # chances created rather than the ones that happened to go in. The attraction is exactly
    # why it needs care here:
    #
    #   * It must be PUBLISHED. Nothing in this file manufactures xG from shot counts: a
    #     derived xG is indistinguishable from a measured one once it reaches the model, and
    #     the entire reason to prefer xG is that it is a different measurement.
    #   * It must rest on a SAMPLE. Two matches of xG is noise with a decimal point, so below
    #     `features.XG_MIN_SAMPLE` observations the field is reported and not used.
    #   * It must be OFF by default. There is no evidence in this repository that blending xG
    #     improves a prediction - no real match data has ever been through this engine - and a
    #     change that has not been measured does not get to replace the champion.
    # A note is a statement of fact about what happened, not a description of intent - so the
    # xG state is reported whether or not the blend is switched on. A model that silently
    # ignores a published input is indistinguishable from one that never received it.
    home_xg, away_xg = home.get("xg_per_game"), away.get("xg_per_game")
    xg_usable = bool(home.get("has_xg") and away.get("has_xg")
                     and home_xg is not None and away_xg is not None)

    if XG_BLEND <= 0:
        if xg_usable:
            notes.append(f"published xG available ({home.get('n_xg')} and "
                         f"{away.get('n_xg')} matches) but the blend is off - "
                         f"rates based on goals")
        elif home.get("n_xg") or away.get("n_xg"):
            notes.append("xG published but below the sample bar "
                         f"({XG_MIN_SAMPLE} matches) - rates based on goals")
        else:
            notes.append("no published xG - rates based on goals only")
    elif xg_usable:
        # Blend the RATE, not the strength ratio: xG and goals are on the same scale
        # (goals per game), so this stays a statement about how many goals to expect.
        blended_home = (1.0 - XG_BLEND) * lambda_home + XG_BLEND * home_xg * away_defence
        blended_away = (1.0 - XG_BLEND) * lambda_away + XG_BLEND * away_xg * home_defence
        if (round(blended_home, 9), round(blended_away, 9)) != (round(lambda_home, 9),
                                                               round(lambda_away, 9)):
            lambda_home, lambda_away = blended_home, blended_away
            notes.append(f"blended {XG_BLEND:.0%} toward published xG "
                         f"({home.get('n_xg')} and {away.get('n_xg')} matches)")
        else:
            notes.append("published xG implies no change from the goals-based rates")
    elif home.get("n_xg") or away.get("n_xg"):
        notes.append("xG published but below the sample bar "
                     f"({XG_MIN_SAMPLE} matches) - rates based on goals")
    else:
        notes.append("no published xG - rates based on goals only")

    notes.append(f"estimates shrunk toward the league average "
                 f"(k = {home_n}/{home_n + PRIOR_MATCHES:.0f}, {away_n}/{away_n + PRIOR_MATCHES:.0f})")

    # Floor: a Poisson rate must be positive. 0.15 goals is the practical minimum for a
    # side that is still expected to score occasionally; below that the model is asserting
    # certainty, which no amount of data justifies.
    return max(0.15, lambda_home), max(0.15, lambda_away), notes


def score_matrix(lambda_home, lambda_away):
    """P(home goals = i, away goals = j) for i, j in 0..MAX_GOALS."""
    home_pmf = [_poisson_pmf(i, lambda_home) for i in range(MAX_GOALS + 1)]
    away_pmf = [_poisson_pmf(j, lambda_away) for j in range(MAX_GOALS + 1)]
    return [[home_pmf[i] * away_pmf[j] for j in range(MAX_GOALS + 1)]
            for i in range(MAX_GOALS + 1)]


def markets_from_matrix(matrix):
    """Read every market off one score matrix, then normalise.

    Normalising by the matrix total matters: truncating at 10 goals drops a tiny amount of
    mass, and leaving it out would produce probabilities that do not sum to 1.
    """
    total = sum(sum(row) for row in matrix)
    if total <= 0:
        return None

    p_home = p_draw = p_away = 0.0
    over = {1.5: 0.0, 2.5: 0.0, 3.5: 0.0}
    btts = 0.0

    for i, row in enumerate(matrix):
        for j, p in enumerate(row):
            if i > j:
                p_home += p
            elif i == j:
                p_draw += p
            else:
                p_away += p
            goals = i + j
            for line in over:
                if goals > line:
                    over[line] += p
            if i > 0 and j > 0:
                btts += p

    scale = 1.0 / total
    out = {
        "home_win": p_home * scale,
        "draw": p_draw * scale,
        "away_win": p_away * scale,
        "over_1.5": over[1.5] * scale, "under_1.5": (total - over[1.5]) * scale,
        "over_2.5": over[2.5] * scale, "under_2.5": (total - over[2.5]) * scale,
        "over_3.5": over[3.5] * scale, "under_3.5": (total - over[3.5]) * scale,
        "btts_yes": btts * scale, "btts_no": (total - btts) * scale,
    }
    out["double_chance_1x"] = out["home_win"] + out["draw"]
    out["double_chance_x2"] = out["draw"] + out["away_win"]
    out["double_chance_12"] = out["home_win"] + out["away_win"]
    return {k: round(v, 5) for k, v in out.items()}


def top_scorelines(matrix, n=5):
    """The n most likely exact scores, with their probabilities."""
    cells = []
    for i, row in enumerate(matrix):
        for j, p in enumerate(row):
            cells.append((p, i, j))
    cells.sort(reverse=True)
    total = sum(c[0] for c in cells)
    return [{"score": f"{i}-{j}", "home_goals": i, "away_goals": j,
             "probability": round(p / total, 5)} for p, i, j in cells[:n]]


def data_completeness(features):
    """How much of the ideal input set is actually present, 0-100.

    Deliberately counts what is MISSING rather than what is present, so the number can
    never look better than the data deserves.
    """
    checks = []
    home, away = features.get("home") or {}, features.get("away") or {}

    checks.append(("league baseline", bool((features.get("league_baseline") or {}).get("available"))))
    for label, side in (("home goals", home), ("away goals", away)):
        checks.append((f"{label} sample", side.get("n", 0) >= MIN_MATCHES_PER_SIDE))
    checks.append(("home shot detail", bool(home.get("has_shots"))))
    checks.append(("away shot detail", bool(away.get("has_shots"))))
    checks.append(("home SOT detail", bool(home.get("has_sot"))))
    checks.append(("away SOT detail", bool(away.get("has_sot"))))
    checks.append(("home defensive detail", bool(home.get("has_defensive_detail"))))
    checks.append(("away defensive detail", bool(away.get("has_defensive_detail"))))

    present = sum(1 for _l, ok in checks if ok)
    pct = round(100.0 * present / len(checks), 1)
    return {
        "percent": pct,
        "present": [l for l, ok in checks if ok],
        "absent": [l for l, ok in checks if not ok],
    }


def confidence_label(completeness_pct, min_matches):
    """A word for how much to trust the *inputs*. NOT the probability of winning.

    The spec is explicit about this distinction, and it matters: a 45% home-win probability
    from complete data is more trustworthy than the same 45% from two matches and no shots.
    """
    if completeness_pct >= 85 and min_matches >= 10:
        return "high"
    if completeness_pct >= 65 and min_matches >= 5:
        return "medium"
    if completeness_pct >= 40:
        return "low"
    return "very low"


def predict(features, window=None):
    """Produce a structured prediction, or a structured refusal.

    Returns a dict that always contains `available`, `model_version` and `generated_at`.
    When `available` is False, `reason` explains what was missing - the caller shows that
    instead of inventing a pick.
    """
    generated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    base = {
        "model_version": MODEL_VERSION,
        "generated_at": generated_at,
        "fixture_id": (features or {}).get("fixture_id"),
        "available": False,
    }

    if not features:
        return {**base, "reason": "no features supplied"}

    home, away = features.get("home") or {}, features.get("away") or {}

    # ------------------------------------------------------------------
    # Readiness is assessed PER MARKET, not for the match as a whole.
    #
    # The old code refused everything unless both teams and the baseline were complete, so a
    # missing corners dataset suppressed the 1X2 line - which never needed corners. Each
    # market now states its own requirements and gets its own verdict, and the caller shows
    # the ones that are ready while naming the ones that are not.
    # ------------------------------------------------------------------
    by_market, match_state = market_registry.assess_all(features)
    usable = {name: m for name, m in by_market.items()
              if m["state"] in (market_registry.READY,
                                market_registry.READY_WITH_LIMITATIONS)}
    blocked = {name: m for name, m in by_market.items() if name not in usable}
    base["market_readiness"] = by_market
    base["match_state"] = match_state
    base["markets_ready"] = sorted(usable)
    # The list a user can actually read a number for. Every "N of M markets" surfaced in the
    # UI must be built from this, not from `markets_ready`, or it counts markets that have no
    # model behind them.
    base["markets_issued"] = sorted(m for m in usable if by_market[m].get("issued"))
    base["markets_unavailable"] = {k: v["reason"] for k, v in blocked.items()}

    # 1X2 and everything derived from the scoreline matrix share the same inputs: both
    # teams' goal records and a league baseline. If those are missing there is no matrix to
    # compute, and the reason is taken from the market registry so it names the exact gap.
    core = ("1x2", "total_goals", "btts", "correct_score")
    if not any(by_market[m]["state"] in (market_registry.READY,
                                         market_registry.READY_WITH_LIMITATIONS)
               for m in core):
        reasons = [by_market[m]["reason"] for m in core]
        # Prefer the most specific: a missing baseline is a different problem from a
        # missing team record, and the user should be told which one it is.
        reason = next((r for r in reasons if "baseline" in r), reasons[0])
        missing_sides = []
        if not home.get("available"):
            missing_sides.append("home team has no qualifying matches")
        if not away.get("available"):
            missing_sides.append("away team has no qualifying matches")
        return {**base,
                "reason": "; ".join(missing_sides) or reason,
                "insufficient": "market_evidence"}

    lambda_home, lambda_away, notes = expected_goals(features)
    if lambda_home is None:
        return {**base, "reason": "; ".join(notes) or "cannot compute expected goals",
                "insufficient": "league_baseline"}

    matrix = score_matrix(lambda_home, lambda_away)
    probabilities = markets_from_matrix(matrix)
    if not probabilities:
        return {**base, "reason": "score matrix collapsed to zero mass", "insufficient": "degenerate"}

    completeness = data_completeness(features)
    min_matches = min(home.get("n", 0), away.get("n", 0))

    # Build the provenance record for the inputs this prediction consumes.
    try:
        import evidence as _evidence
        evidence_record = _evidence.audit_feature_set(features).to_dict()
    except Exception as exc:                      # provenance must never break a prediction
        evidence_record = {"summary": {"has_conflict": False},
                           "error": f"{type(exc).__name__}: {exc}"}

    # Split the five things that must not be merged. Built after the numbers above so it
    # describes what was actually produced rather than what was intended.
    try:
        import calibration as _calibration
        outlook = _calibration.describe({
            "probabilities": probabilities,
            "completeness": completeness,
            "disagreement": None,      # filled in below, once the models have run
            "match_state": match_state,
            "market_readiness": by_market,
            "markets_ready": sorted(usable),
            "markets_issued": sorted(m for m in usable if by_market[m].get("issued")),
            "evidence": evidence_record,
        })
    except Exception as exc:
        outlook = {"error": f"{type(exc).__name__}: {exc}"}

    # Run the independent model families. Imported here rather than at module scope because
    # models.py imports predictor.py for the shared maths - a cycle that Python tolerates
    # only if one side imports lazily.
    try:
        import models as _models
        outputs, abstained = _models.run_all(features, include_elo=bool(features.get("elo")))
        models_out = {k: {"probabilities": {kk: round(vv, 5)
                                            for kk, vv in o.probabilities.items()},
                          "version": o.version, "detail": o.detail, "note": o.note}
                      for k, o in outputs.items()}
        models_abstained = abstained
        disagreement_info = _models.disagreement(outputs)
    except Exception as exc:                      # never let comparison break a prediction
        models_out, models_abstained = {}, {"_error": f"{type(exc).__name__}: {exc}"}
        disagreement_info = {"available": False, "reason": "model comparison failed"}

    if isinstance(outlook, dict) and "disagreement" in outlook:
        outlook["disagreement"] = {
            "available": bool(disagreement_info.get("available")),
            "level": disagreement_info.get("level"),
            "max_spread": disagreement_info.get("max_spread"),
            "note": "how far the independent models are from each other",
        }

    return {
        **base,
        "available": True,
        "window": window or features.get("window"),
        "home_team": (features.get("fixture") or {}).get("home_team"),
        "away_team": (features.get("fixture") or {}).get("away_team"),
        "expected_goals": {
            "home": round(lambda_home, 3),
            "away": round(lambda_away, 3),
            "total": round(lambda_home + lambda_away, 3),
        },
        "probabilities": probabilities,
        "scorelines": top_scorelines(matrix),
        # Named for what it MEASURES. This value has always described how much input data
        # was present; calling it "confidence" invited reading it as a statement about the
        # outcome, which is the conflation the directive forbids. The old key is kept as an
        # alias for one release so external readers do not break, but nothing in this
        # codebase reads it, and it is not shown in the interface.
        "data_quality_level": confidence_label(completeness["percent"], min_matches),
        "confidence": confidence_label(completeness["percent"], min_matches),
        "match_state": match_state,
        "market_readiness": by_market,
        "markets_ready": sorted(usable),
        "markets_issued": sorted(m for m in usable if by_market[m].get("issued")),
        "markets_unavailable": {k: v["reason"] for k, v in blocked.items()},
        "completeness": completeness,
        "sample": {"home_matches": home.get("n", 0), "away_matches": away.get("n", 0)},
        "calculation_notes": notes,
        # Phase 4: where each input came from and how it should be described. The user must
        # be able to see that the goals figures are published-and-aggregated while the Elo
        # rating is our own estimate - a single "confidence" number cannot say that.
        "evidence": evidence_record,
        # Phase 10: probability, data quality, model uncertainty, disagreement and readiness
        # reported separately. There is deliberately no single "confidence" figure in here -
        # one number cannot carry four different claims.
        "outlook": outlook,
        # The reported probabilities above remain the incumbent Poisson model when no
        # validated ensemble exists - the comparison is shown, not silently averaged in.
        "models": models_out,
        "models_abstained": models_abstained,
        "disagreement": disagreement_info,
        "feature_snapshot": {
            "window": features.get("window"),
            "home_form": home.get("form"),
            "away_form": away.get("form"),
            "home_goals_for_per_game": home.get("goals_for_per_game"),
            "away_goals_for_per_game": away.get("goals_for_per_game"),
            "home_goals_against_per_game": home.get("goals_against_per_game"),
            "away_goals_against_per_game": away.get("goals_against_per_game"),
            "league_baseline": features.get("league_baseline"),
        },
    }


def normalised(probabilities):
    """Helper for tests/UI: the three-way market must sum to 1 (within rounding)."""
    if not probabilities:
        return False
    total = probabilities["home_win"] + probabilities["draw"] + probabilities["away_win"]
    return abs(total - 1.0) < 1e-4
