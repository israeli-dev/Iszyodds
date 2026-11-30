"""
models.py - independent model families and the ensemble that may combine them.
============================================================================

WHY MORE THAN ONE MODEL
-----------------------
A single model can be wrong in a way it cannot detect. It has no second opinion, so
"model disagreement" - one of the directive's required signals - is undefined. Two models
built on different assumptions can disagree, and that disagreement is itself information:
it usually means the match is genuinely uncertain, or that one model is being fooled by
something the other is not.

The directive is equally clear about the trap on the other side:

    "Do not assume that adding more models automatically improves accuracy."
    "Do not average probabilities from incompatible or poorly calibrated models."

So the ensemble is not a default. It is *earned*: it is used only where out-of-sample
testing shows it beats the best single model, and otherwise the best single model stands
alone. `backtest.py` measures exactly that, and `spec()["ensemble"]` here records the
current verdict rather than a hope.

THE FOUR FAMILIES
-----------------
Each answers the same question - what is the chance of each result - from a different
direction, and each is implemented independently so a bug in one cannot silently agree
with a bug in another.

  poisson      Goal-scoring rates, home/away strengths, shrunk toward the league mean.
               (predictor.py - the incumbent.)

  dixon_coles  The same two Poisson rates, but corrected for the well-documented defect in
               independent Poisson models: they under-rate 0-0 and 1-1 and over-rate 1-0
               and 0-1. This is a real, measurable bias in football, not a refinement.

  elo          Results only - no shot data, no goal margins. Teams carry a rating that
               updates after each match with a margin-of-victory multiplier and home
               advantage. It is deliberately the crudest model, which is why it is a useful
               independent check: it cannot be fooled by a statistical quirk in the
               features the other two rely on.

  baseline     League frequencies, ignoring the teams entirely. It is the floor: a model
               that cannot beat "the home side wins about 44% of matches in this league"
               has not learned anything about the teams.

EVERY MODEL OBEYS THE SAME CONTRACT
-----------------------------------
    fit(feature_set) -> ModelOutput | None

`None` means "this model cannot speak to this match" - never a guess. A model that cannot
compute its inputs abstains, and the ensemble skips it rather than substituting a default.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone

import predictor

#: Identifies the set of models and their parameters. Bumped whenever a model's behaviour
#: changes, because a stored snapshot references this string and must be interpretable.
ENSEMBLE_VERSION = "v6.1-models-1"

#: How many goals to model in each direction. Matches predictor.MAX_GOALS so the matrices
#: are comparable when disagreement is measured.
MAX_GOALS = predictor.MAX_GOALS

#: Dixon-Coles low-score dependence parameter. Negative values raise the probability of the
#: 0-0 and 1-1 draws relative to independent Poisson, which is what the literature and our
#: own league data both show. The default is the value from the original paper; it is
#: deliberately a constant rather than fitted, because fitting it requires a large corpus we
#: do not have and an unfitted correction is more honest than a spuriously tuned one.
DIXON_COLES_RHO = -0.11

#: Elo parameters. K controls how fast ratings move, HOME_ADVANTAGE is in rating points
#: (a common football estimate is around 60-100 Elo), and the margin multiplier makes a
#: 3-0 win count for more than a 1-0. These are standard starting values, not fitted here.
ELO_K = 20.0
ELO_HOME_ADVANTAGE = 70.0
ELO_BASE = 1500.0
ELO_MARGIN_FACTOR = 1.0


@dataclass
class ModelOutput:
    """One model's answer, with everything needed to audit or reproduce it."""
    name: str
    version: str
    probabilities: dict            # 1X2: {"home_win", "draw", "away_win"}
    detail: dict = field(default_factory=dict)   # model-specific internals
    note: str = ""

    def normalised(self):
        return predictor.normalised(self.probabilities)

    def to_dict(self):
        return asdict(self)


# ---------------------------------------------------------------- helpers

def _one_x_two_from_matrix(matrix):
    """Home/draw/away from a score matrix, normalised by its total mass."""
    total = sum(sum(row) for row in matrix)
    if total <= 0:
        return None
    home = draw = away = 0.0
    for i, row in enumerate(matrix):
        for j, p in enumerate(row):
            if i > j:
                home += p
            elif i == j:
                draw += p
            else:
                away += p
    return {"home_win": home / total, "draw": draw / total, "away_win": away / total}


def _poisson_pmf(k, lam):
    if lam <= 0:
        return 1.0 if k == 0 else 0.0
    return math.exp(-lam) * lam ** k / math.factorial(k)


def _matrix(lambda_home, lambda_away, dc_rho=None):
    """Score matrix, optionally with the Dixon-Coles low-score correction applied.

    The correction multiplies four specific cells and renormalises:

        0-0: 1 - lambda_home * rho
        0-1: 1 + lambda_home * rho
        1-0: 1 + lambda_away * rho
        1-1: 1 - rho

    With rho negative this lifts 0-0 and 1-1 (draws) and lowers 1-0 and 0-1, which is the
    measured direction of the bias in independent-Poisson football models.
    """
    matrix = [[_poisson_pmf(i, lambda_home) * _poisson_pmf(j, lambda_away)
               for j in range(MAX_GOALS + 1)] for i in range(MAX_GOALS + 1)]

    if dc_rho:
        tau = {
            (0, 0): 1 - lambda_home * dc_rho,
            (0, 1): 1 + lambda_home * dc_rho,
            (1, 0): 1 + lambda_away * dc_rho,
            (1, 1): 1 - dc_rho,
        }
        for (i, j), factor in tau.items():
            # A factor can go negative for extreme lambdas; clamping at zero keeps the
            # matrix a valid distribution rather than producing negative probabilities.
            matrix[i][j] *= max(factor, 0.0)

        # The correction moves mass around, so the grid no longer sums to 1. It has to be
        # put back: without this the truncated grid is short by ~0.2% at rho=-0.11 and the
        # 1X2 split inherits that error. Measured draw shift unnormalised 26.04% -> 28.59%,
        # normalised 26.04% -> 28.64%, both in the right direction but only one of them is
        # a probability distribution.
        total = sum(sum(row) for row in matrix)
        if total > 0:
            matrix = [[v / total for v in row] for row in matrix]
    return matrix


# ---------------------------------------------------------------- model 1: Poisson

def model_poisson(feature_set):
    """The incumbent: shrunk Poisson strengths. Delegates to predictor.py.

    Kept as a thin wrapper so there is exactly one implementation of this maths. If the
    ensemble used a copy, the two would drift and the "disagreement" signal would partly be
    measuring that drift rather than a genuine difference of opinion.
    """
    lambda_home, lambda_away, notes = predictor.expected_goals(feature_set)
    if lambda_home is None:
        return None
    matrix = predictor.score_matrix(lambda_home, lambda_away)
    probs = _one_x_two_from_matrix(matrix)
    if probs is None:
        return None
    return ModelOutput(
        name="poisson",
        version=predictor.MODEL_VERSION,
        probabilities=probs,
        detail={"lambda_home": round(lambda_home, 3), "lambda_away": round(lambda_away, 3)},
        note="; ".join(n for n in notes if n) if notes else "",
    )


# ---------------------------------------------------------------- model 2: Dixon-Coles

def model_dixon_coles(feature_set, rho=DIXON_COLES_RHO):
    """Poisson rates with the low-score dependence correction.

    Same inputs as Poisson on purpose. The point of this model is not different data - it
    is a different *assumption about how the scores relate*, so any disagreement between
    the two isolates that assumption rather than confounding it with different features.
    """
    lambda_home, lambda_away, _notes = predictor.expected_goals(feature_set)
    if lambda_home is None:
        return None
    matrix = _matrix(lambda_home, lambda_away, dc_rho=rho)
    probs = _one_x_two_from_matrix(matrix)
    if probs is None:
        return None
    return ModelOutput(
        name="dixon_coles",
        version=f"{ENSEMBLE_VERSION}-dc{rho}",
        probabilities=probs,
        detail={"lambda_home": round(lambda_home, 3), "lambda_away": round(lambda_away, 3),
                "rho": rho},
        note="corrects the independent-Poisson bias against 0-0 and 1-1",
    )


# ---------------------------------------------------------------- model 3: Elo

def _elo_expected(rating_a, rating_b, home_advantage):
    """Standard Elo expectation, with home advantage added to the home rating."""
    diff = (rating_a + home_advantage) - rating_b
    return 1.0 / (1.0 + 10 ** (-diff / 400.0))


def _elo_update(rating_a, rating_b, score_a, k=ELO_K, margin=1.0):
    """Move both ratings after a result. `score_a` is 1, 0.5 or 0."""
    expected = _elo_expected(rating_a, rating_b, 0.0)
    change = k * margin * (score_a - expected)
    return rating_a + change, rating_b - change


def build_elo_ratings(fixtures, k=ELO_K):
    """Run the rating system over a fixture list in chronological order.

    `fixtures` must be stored canonical rows, oldest first. Only finished matches with a
    score update a rating, and matches are processed in date order - the same anti-leakage
    discipline the feature layer uses, for the same reason: a rating built from a later
    match would be a prediction from the future.

    Returns {team_id: rating}. Teams not present start at ELO_BASE when first seen, which is
    the honest default for a rating system - it is a relative scale, and a new entrant is
    assumed average until results say otherwise.
    """
    ratings = {}
    for fx in fixtures:
        # Only require a status when the caller supplied one. The canonical query in
        # features.elo_ratings_for already selects status='finished' and deliberately does
        # not select the column back, so an unconditional status check silently discarded
        # every row and Elo abstained on a database with 31 finished matches.
        if "status" in fx and fx["status"] != "finished":
            continue
        home, away = fx.get("home_team_id"), fx.get("away_team_id")
        hg, ag = fx.get("home_goals"), fx.get("away_goals")
        if home is None or away is None or hg is None or ag is None:
            continue
        ratings.setdefault(home, ELO_BASE)
        ratings.setdefault(away, ELO_BASE)

        score_home = 1.0 if hg > ag else (0.5 if hg == ag else 0.0)
        # Margin of victory: a two-goal win is more informative than a one-goal win, with
        # diminishing returns so a freak 6-0 does not dominate the rating.
        margin = 1.0 + ELO_MARGIN_FACTOR * math.log1p(abs(hg - ag))

        diff = (ratings[home] + ELO_HOME_ADVANTAGE) - ratings[away]
        expected_home = 1.0 / (1.0 + 10 ** (-diff / 400.0))
        change = k * margin * (score_home - expected_home)
        ratings[home] += change
        ratings[away] -= change
    return ratings


def model_elo(feature_set, ratings=None):
    """1X2 from relative Elo strength, with a draw band.

    Elo predicts an *expectation*, not a scoreline, so the three-way split needs a model of
    when the result is close. Draws are concentrated where the rating difference is small,
    so the draw probability is a Gaussian centred on a level match: widest when the sides
    are evenly matched, narrowing as the gap grows. This is the standard Elo-to-three-way
    conversion and is stated plainly because it is an approximation, not a law.
    """
    ratings = ratings or (feature_set or {}).get("elo") or {}
    home = (feature_set or {}).get("home_team_id")
    away = (feature_set or {}).get("away_team_id")
    if home is None or away is None:
        return None
    if home not in ratings or away not in ratings:
        # No rating history for one side means this model has nothing to say. It abstains
        # rather than assuming a newcomer is average, because that assumption would quietly
        # bias the ensemble toward the Poisson models.
        return None

    diff = (ratings[home] + ELO_HOME_ADVANTAGE) - ratings[away]
    p_home_or_draw = 1.0 / (1.0 + 10 ** (-diff / 400.0))   # includes half the draws

    # Draw share: highest at a level rating, decaying with the rating gap.
    draw = 0.28 * math.exp(-(diff / 320.0) ** 2)
    draw = min(max(draw, 0.05), 0.33)

    # Allocate the remainder by the Elo expectation.
    remaining = 1.0 - draw
    home_win = remaining * p_home_or_draw
    away_win = remaining * (1.0 - p_home_or_draw)

    return ModelOutput(
        name="elo",
        version=ENSEMBLE_VERSION,
        probabilities={"home_win": home_win, "draw": draw, "away_win": away_win},
        detail={"rating_home": round(ratings[home], 1), "rating_away": round(ratings[away], 1),
                "rating_diff": round(diff, 1)},
        note="results only - no shot data used",
    )


# ---------------------------------------------------------------- model 4: baseline

def model_baseline(feature_set):
    """League frequencies only, ignoring both teams.

    This is the benchmark every other model must beat. Including it in the ensemble is
    normally wrong - it knows nothing about the match - but it is essential for evaluation,
    because a model that cannot beat a constant has not learned anything.
    """
    baseline = (feature_set or {}).get("league_baseline") or {}
    if not predictor_market_registry_baseline_usable(baseline):
        return None
    home_avg = baseline["home_goals_avg"]
    away_avg = baseline["away_goals_avg"]
    matrix = _matrix(home_avg, away_avg)
    probs = _one_x_two_from_matrix(matrix)
    if probs is None:
        return None
    return ModelOutput(
        name="baseline",
        version=ENSEMBLE_VERSION,
        probabilities=probs,
        detail={"home_goals_avg": home_avg, "away_goals_avg": away_avg},
        note="league average only - does not look at either team",
    )


def predictor_market_registry_baseline_usable(baseline):
    import markets
    return markets._baseline_usable(baseline)


# ---------------------------------------------------------------- registry & ensemble

#: Which models are available for a given feature set. A model returning None abstains.
MODEL_FUNCS = {
    "poisson": model_poisson,
    "dixon_coles": model_dixon_coles,
    "baseline": model_baseline,
}


def run_all(feature_set, include_elo=False):
    """Run every applicable model. Returns {name: ModelOutput} for those that could speak.

    Models that abstain are recorded in the returned `abstained` dict by the caller, so an
    absence is visible rather than silently missing.
    """
    outputs, abstained = {}, {}
    for name, fn in MODEL_FUNCS.items():
        try:
            out = fn(feature_set)
        except Exception as exc:                       # a broken model must not stop the rest
            abstained[name] = f"{type(exc).__name__}: {exc}"
            continue
        if out is None:
            abstained[name] = "model could not compute from the available evidence"
        else:
            outputs[name] = out

    if include_elo:
        try:
            out = model_elo(feature_set)
        except Exception as exc:
            abstained["elo"] = f"{type(exc).__name__}: {exc}"
        else:
            if out is None:
                abstained["elo"] = "no rating history for one or both teams"
            else:
                outputs["elo"] = out
    return outputs, abstained


def disagreement(outputs):
    """How far apart the models are on the 1X2 outcome.

    Measured as the mean absolute difference between each model's probability and the mean
    probability, across the three outcomes. Zero means every model agrees exactly.

    This is reported, never "fixed" by averaging. The directive is explicit: do not conceal
    disagreement by automatically combining the models. Averaging first and reporting only
    the average destroys the very signal that says the prediction is unreliable.
    """
    usable = {k: v for k, v in outputs.items() if v is not None}
    if len(usable) < 2:
        return {"available": False, "reason": "fewer than two models spoke"}

    keys = ("home_win", "draw", "away_win")
    mean = {k: sum(v.probabilities[k] for v in usable.values()) / len(usable) for k in keys}
    spread = sum(abs(v.probabilities[k] - mean[k]) for v in usable.values() for k in keys)
    mad = spread / (len(usable) * len(keys))

    max_spread = max(
        max(v.probabilities[k] for v in usable.values()) - min(v.probabilities[k] for v in usable.values())
        for k in keys
    )

    # Thresholds are deliberately coarse. A fine-grained band would imply a precision this
    # measure does not have; what matters is whether the models tell materially different
    # stories about the same match.
    if mad < 0.02:
        level = "low"
    elif mad < 0.06:
        level = "moderate"
    else:
        level = "high"

    return {
        "available": True,
        "models": sorted(usable),
        "mean_absolute_deviation": round(mad, 4),
        "max_spread": round(max_spread, 4),
        "level": level,
        "mean": {k: round(mean[k], 4) for k in keys},
        "detail": {name: {k: round(v.probabilities[k], 4) for k in keys}
                   for name, v in usable.items()},
    }


def ensemble(feature_set, weights=None, include_elo=False):
    """Combine the models into one answer, or decline to.

    `weights=None` means "no validated ensemble exists" - and in that case the highest-
    evidence single model is returned unchanged rather than an unvalidated average. This is
    the directive's rule ("only combine models when out-of-sample testing demonstrates that
    combination improves performance") enforced in code instead of left to discipline.

    When weights ARE supplied, they must be a dict naming every model used. Unknown names
    are rejected rather than ignored, because a typo in a weight dict would otherwise
    silently change the answer.
    """
    outputs, abstained = run_all(feature_set, include_elo=include_elo)
    if not outputs:
        return {"available": False, "reason": "no model could compute from the evidence",
                "abstained": abstained}

    spread = disagreement(outputs)

    if weights is None:
        # Preference order: the most evidence-driven model that spoke. Poisson and
        # Dixon-Coles use the same inputs, so Poisson is preferred as the incumbent;
        # baseline is never preferred over a team-aware model.
        for name in ("poisson", "dixon_coles", "elo", "baseline"):
            if name in outputs:
                chosen = outputs[name]
                return {
                    "available": True,
                    "method": "single_model",
                    "chosen": name,
                    "probabilities": {k: round(v, 5) for k, v in chosen.probabilities.items()},
                    "models": {n: o.to_dict() for n, o in outputs.items()},
                    "abstained": abstained,
                    "disagreement": spread,
                    "ensemble_version": ENSEMBLE_VERSION,
                    "note": "no validated ensemble - the best single model is reported "
                            "unchanged, and disagreement is shown rather than averaged away",
                }
        return {"available": False, "reason": "no preferred model available",
                "models": {n: o.to_dict() for n, o in outputs.items()}, "abstained": abstained}

    unknown = set(weights) - set(outputs)
    if unknown:
        return {"available": False,
                "reason": f"weights name models that did not speak: {sorted(unknown)}",
                "models": {n: o.to_dict() for n, o in outputs.items()}, "abstained": abstained}

    total_weight = sum(weights.values())
    if total_weight <= 0:
        return {"available": False, "reason": "ensemble weights sum to zero"}

    keys = ("home_win", "draw", "away_win")
    combined = {k: sum(outputs[n].probabilities[k] * w for n, w in weights.items()) / total_weight
                for k in keys}
    total = sum(combined.values())
    combined = {k: v / total for k, v in combined.items()}

    return {
        "available": True,
        "method": "weighted_ensemble",
        "probabilities": {k: round(v, 5) for k, v in combined.items()},
        "weights": weights,
        "models": {n: o.to_dict() for n, o in outputs.items()},
        "abstained": abstained,
        "disagreement": spread,
        "ensemble_version": ENSEMBLE_VERSION,
        "note": "weights must come from out-of-sample validation (see backtest.py)",
    }


def spec():
    """The current model set, for the Method tab and for stored snapshots."""
    return {
        "ensemble_version": ENSEMBLE_VERSION,
        "models": {
            "poisson": {"uses": "goals, league baseline", "incumbent": True},
            "dixon_coles": {"uses": "same as poisson, low-score correction",
                            "rho": DIXON_COLES_RHO},
            "elo": {"uses": "results only", "k": ELO_K,
                    "home_advantage": ELO_HOME_ADVANTAGE},
            "baseline": {"uses": "league averages only", "benchmark": True},
        },
        "ensemble": {
            "active": False,
            "reason": "no weighted combination has yet been shown to beat the best single "
                      "model on out-of-sample data, so none is used",
        },
    }
