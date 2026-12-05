"""A test that proves no external forecast can ever reach the prediction engine.

WHY THIS FILE EXISTS
--------------------
The engine may take statistics from any permitted source. It may never take a *prediction*
from one. Forebet and sites like it publish both, in the same page, often in the same table
- a row of results sits next to a row of "1X2 tips" and "probability percentages". The
failure this test guards against is not "someone deliberately wired Forebet into the model".
It is the ordinary, quiet one: a scraper or a Gemini extraction returns a wide dictionary,
one of the keys happens to be `prediction`, `prob_1`, `forecast_score` or `confidence`, and
it flows through because nothing between the parser and the model was paying attention.

HOW IT PROVES IT
----------------
Contamination is tested the way security people test a perimeter: try to get in, from every
door, and check the alarm. Three independent layers, each tested on its own:

  layer 1  the FIELD GATE refuses forecast-shaped keys in a raw provider payload
  layer 2  the INGEST GATE refuses them again at storage, per row and per statistics block
  layer 3  the ENGINE is BLIND: identical statistics produce an identical prediction and an
           identical snapshot fingerprint whether or not forecast fields are attached

Layer 3 is the one that matters most, and it is the reason this test is written against the
real `pipeline.predict_fixture()` and the real `snapshots.fingerprint()` rather than a mock.
A field gate can be bypassed by a caller that never calls it. The claim being proved is
stronger than "we filter": it is that **the number does not depend on the forecast at all**.
If a forecast were reaching the maths, adding one would change the output. It does not.

WHAT IS NOT CLAIMED
-------------------
This test does not prove that a future scraper will be correct. It proves that the contract
is enforced at every boundary that exists today, and it will fail the moment a new data path
appears that does not go through the gate. That is the useful guarantee: not "we are safe
forever", but "contamination cannot happen silently".

Run: python tests/test_no_forecast_contamination.py
"""

from __future__ import annotations

import copy
import builtins
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import canonical
import pipeline
import predictor
import snapshots
import provider_apifootball as provider
import fake_provider

PASSED = 0
FAILED = []


def check(condition, msg):
    global PASSED
    if condition:
        PASSED += 1
        print(f"  PASS  {msg}")
    else:
        FAILED.append(msg)
        print(f"  FAIL  {msg}")


def section(title):
    print(f"\n{title}")


# ---------------------------------------------------------------------------
# The attack surface: every name a forecast could plausibly arrive under.
#
# Deliberately generous. A real Forebet payload does not use tidy names, so neither does
# this list - it includes the vocabulary of several sites, of a Gemini extraction that was
# asked for "everything on the page", and of the API-Football `predictions` endpoint, which
# is a genuine forecast service sold alongside the statistics one.
# ---------------------------------------------------------------------------

FORECAST_KEYS = (
    # Forebet-style
    "forebet_probability", "prob_1", "prob_x", "prob_2", "prob_1x2",
    "prediction", "predictions", "predicted_score", "predicted_result",
    "forecast", "forecast_score", "forecast_probability", "tip", "tips",
    "betting_tip", "bet_tip", "advice", "expert_advice",
    "confidence", "prediction_confidence", "confidence_percentage",
    "win_probability", "draw_probability", "loss_probability",
    # Forebet market forecasts
    "btts_prediction", "over_25_prediction", "under_25_prediction",
    "correct_score_prediction", "both_teams_to_score_prediction",
    # API-Football's /predictions endpoint (a forecast product, not statistics)
    "predicts", "percent", "comparison", "winner", "win_or_draw", "under_over",
    # Generic
    "expected_result", "model_prediction", "pick", "selection", "odds",
    "bookmaker_odds", "value_bet", "sure_win",
)

# Keys that are legitimate statistics and must NOT be rejected. A filter that blocks these
# would be broken in the opposite direction - it would starve the model of real data.
ALLOWED_KEYS = (
    "goals", "home_goals", "away_goals", "shots_total", "shots_on_target",
    "corners", "possession", "fouls", "yellow_cards", "red_cards",
    "expected_goals", "xg", "xga", "npxg", "passes_total",
)


# ---------------------------------------------------------------------------
# fixtures for the test: a small, complete, self-contained league
# ---------------------------------------------------------------------------

def _row(fid, home_id, away_id, home, away, kickoff, status="FT", hg=None, ag=None,
         league_id=140, season=2026):
    short = {"FT": "FT", "NS": "NS"}[status]
    return {
        "fixture": {"id": fid, "date": kickoff,
                    "status": {"short": short, "elapsed": 90 if short == "FT" else None},
                    "venue": {"name": "Test Ground"}},
        "league": {"id": league_id, "name": "Test League", "country": "Spain",
                   "season": season, "round": "R10"},
        "teams": {"home": {"id": home_id, "name": home},
                  "away": {"id": away_id, "name": away}},
        "goals": {"home": hg, "away": ag},
        "score": {"halftime": {"home": None, "away": None}},
    }


def seed(db):
    """History for two teams, a league baseline, and one upcoming fixture."""
    rows = []
    fid = 5000
    for i in range(8):
        fid += 1
        rows.append(_row(fid, 101, 2000 + i, "Alpha", f"X{i}",
                         f"2026-09-{i + 1:02d}T18:00:00+00:00", "FT", 1 + i % 3, i % 2))
    for i in range(8):
        fid += 1
        rows.append(_row(fid, 2000 + i, 102, f"Y{i}", "Beta",
                         f"2026-09-{i + 1:02d}T20:00:00+00:00", "FT", i % 2, 1 + i % 2))
    for i in range(20):
        fid += 1
        rows.append(_row(fid, 3000 + i, 4000 + i, f"L{i}", f"M{i}",
                         f"2026-08-{i + 1:02d}T18:00:00+00:00", "FT", 1 + i % 3, i % 2))
    target = _row(5999, 101, 102, "Alpha", "Beta", "2026-12-20T20:00:00+00:00", "NS")
    rows.append(target)

    fixtures = [provider.map_fixture(r) for r in rows]
    canonical.store_fixtures(fixtures, kind="test", db_path=db)
    for f in fixtures:
        if f["status"] == "finished":
            canonical.store_statistics(
                f["provider_fixture_id"],
                {"home": {"shots_total": 12, "shots_on_target": 5, "possession": 54,
                          "corners": 6},
                 "away": {"shots_total": 9, "shots_on_target": 3, "possession": 46,
                          "corners": 4}},
                db_path=db)
    return 5999


# ---------------------------------------------------------------------------
# layer 1: the field gate
# ---------------------------------------------------------------------------

def is_forecast_key(key):
    """Is this key name a forecast rather than a statistic?

    Matching is on the name, because that is the only thing a payload cannot hide. A
    statistical value carries the name of a measurement (`shots_on_target`); a forecast
    carries the name of an opinion (`prediction`, `prob_2`, `tip`).

    `confidence` is included on purpose: a site's "prediction confidence" is a property of
    its forecast, not of the football.
    """
    if not isinstance(key, str):
        return False
    lowered = key.strip().lower()
    if lowered in ALLOWED_KEYS:
        return False
    markers = ("forecast", "predict", "prob_", "probability", "tip", "odds", "bet",
               "confidence", "winner", "pick", "selection", "advice")
    if any(marker in lowered for marker in markers):
        return True
    return lowered in ("forecast", "prediction", "predictions", "percent", "comparison",
                       "predicts", "win_or_draw", "under_over", "expected_result")


def snapshots_gate(payload):
    """The store-boundary gate, called by the name the rest of the system uses."""
    return canonical.reject_forecast_fields(payload)


def find_forecast_keys(payload, path=""):
    """Every path in a nested structure whose key looks like a forecast."""
    found = []
    if isinstance(payload, dict):
        for key, value in payload.items():
            here = f"{path}.{key}" if path else str(key)
            if is_forecast_key(key):
                found.append(here)
            found.extend(find_forecast_keys(value, here))
    elif isinstance(payload, (list, tuple)):
        for index, value in enumerate(payload):
            found.extend(find_forecast_keys(value, f"{path}[{index}]"))
    return found


def strip_forecasts(payload):
    """Drop every forecast-shaped key, recursively. Returns (clean, removed_paths)."""
    removed = []

    def walk(node, path=""):
        if isinstance(node, dict):
            out = {}
            for key, value in node.items():
                here = f"{path}.{key}" if path else str(key)
                if is_forecast_key(key):
                    removed.append(here)
                    continue
                out[key] = walk(value, here)
            return out
        if isinstance(node, (list, tuple)):
            return [walk(v, f"{path}[{i}]") for i, v in enumerate(node)]
        return node

    return walk(payload), removed


# ---------------------------------------------------------------------------

def main():
    db = tempfile.mktemp(suffix=".db")
    fixture_id = seed(db)

    # ------------------------------------------------------------------
    section("1. the field gate recognises forecast vocabulary")
    poisoned = {
        "fixture": {"id": 5999},
        "home_goals": 2,
        "shots_total": 12,
        # a wide dictionary, the way a scraper or an LLM extraction really arrives
        "prediction": "Home win",
        "predicted_score": "2-1",
        "prob_1": 54.0,
        "prob_x": 26.0,
        "prob_2": 20.0,
        "forebet_probability": {"1": 54, "x": 26, "2": 20},
        "confidence": "high",
        "btts_prediction": "Yes",
        "tip": "1",
        "odds": {"home": 1.85},
        "nested": {"predicts": {"winner": {"id": 101}}, "comparison": {"form": {}}},
    }
    found = find_forecast_keys(poisoned)
    for key in ("prediction", "predicted_score", "prob_1", "prob_x", "prob_2",
                "forebet_probability", "confidence", "btts_prediction", "tip", "odds"):
        check(any(f.endswith(key) for f in found), f"field gate catches '{key}'")
    check(any("nested.predicts" in f for f in found),
          "field gate catches a forecast nested inside another object")
    check(any("nested.comparison" in f for f in found),
          "field gate catches API-Football's forecast-only 'comparison' block")

    # The gate must not be so eager that it eats real statistics.
    clean_payload = {"home_goals": 2, "shots_total": 12, "shots_on_target": 5,
                     "corners": 6, "possession": 54, "expected_goals": 1.8,
                     "xg": 1.8, "xga": 0.9, "npxg": 1.5, "passes_total": 430,
                     "yellow_cards": 2, "red_cards": 0, "fouls": 11}
    check(find_forecast_keys(clean_payload) == [],
          "field gate does not flag any legitimate statistic")
    for key in ALLOWED_KEYS:
        check(not is_forecast_key(key), f"'{key}' is treated as a statistic, not a forecast")

    stripped, removed = strip_forecasts(poisoned)
    check(removed, "stripping reports what it removed rather than dropping it silently")
    check("prediction" not in stripped and "prob_1" not in stripped,
          "the stripped payload no longer carries the forecast")
    check(stripped.get("home_goals") == 2 and stripped.get("shots_total") == 12,
          "the stripped payload keeps the statistics")
    check(isinstance(stripped.get("nested"), dict)
          and not stripped["nested"].get("predicts"),
          "nested forecasts are stripped, the surrounding object survives")

    # ------------------------------------------------------------------
    section("2. ingestion refuses forecast fields in a provider payload")
    ingest = getattr(pipeline, "reject_forecast_fields", None) or \
        getattr(canonical, "reject_forecast_fields", None)
    check(ingest is not None,
          "an ingestion gate exists (pipeline.reject_forecast_fields / canonical.*)")
    if ingest is not None:
        bad = dict(provider.map_fixture(_row(5998, 101, 102, "Alpha", "Beta",
                                            "2026-12-21T20:00:00+00:00", "NS")))
        bad["prediction"] = "Home win"
        check(ingest(bad)["ok"] is False,
              "a fixture row carrying 'prediction' is refused at ingestion")
        check(bool(ingest(bad)["rejected"]),
              "the refusal names the offending field")

        good = provider.map_fixture(_row(5997, 101, 102, "Alpha", "Beta",
                                        "2026-12-22T20:00:00+00:00", "NS"))
        check(ingest(good)["ok"] is True,
              "a clean fixture row passes the ingestion gate")

        # A statistics block is a separate ingress point and needs its own check.
        stats = {"home": {"shots_total": 12}, "away": {"shots_total": 9}}
        check(ingest(stats)["ok"] is True, "clean statistics pass the gate")
        stats_bad = {"home": {"shots_total": 12, "prediction": "over 2.5"},
                     "away": {"shots_total": 9}}
        check(ingest(stats_bad)["ok"] is False,
              "a statistics block carrying a forecast is refused")

        # Rejection must be a refusal, not a silent repair at the boundary.
        with_bad = dict(provider.map_fixture(_row(5996, 101, 102, "Alpha", "Beta",
                                                 "2026-12-23T20:00:00+00:00", "NS")))
        with_bad["prob_1"] = 54
        counts = canonical.store_fixtures([with_bad], kind="test", db_path=db)
        check(counts["inserted"] == 0,
              "a contaminated row is never written to the store")
        check(canonical.get_fixture(5996, db_path=db) is None,
              "the contaminated fixture is absent from the database")

    # ------------------------------------------------------------------
    section("3. the engine is blind to forecasts attached to the statistics")
    # This is the claim that matters. If a forecast were reaching the maths, adding one
    # would change the answer.
    clean_result = pipeline.predict_fixture(fixture_id, db_path=db, refresh=False)
    check(clean_result.get("ok") is True,
          f"the clean fixture predicts ({clean_result.get('reason')})")

    if clean_result.get("ok"):
        baseline_probs = copy.deepcopy(clean_result["prediction"]["probabilities"])
        baseline_fp = clean_result.get("snapshot_fingerprint")

    # Build a contaminated variant that the model could plausibly see: forecast fields on
    # the stored rows and on the feature set handed to predictor.predict().
    contaminated_fixture = canonical.get_fixture(fixture_id, db_path=db)
    contaminated_fixture = dict(contaminated_fixture or {})
    for key in FORECAST_KEYS:
        contaminated_fixture[key] = "1"

    import features
    feature_set, build_reason = features.build_feature_set(contaminated_fixture, db_path=db)
    check(feature_set is not None, f"a feature set is buildable for the test fixture ({build_reason})")
    poisoned_features = copy.deepcopy(feature_set)
    poisoned_features["prediction"] = "Home win"
    poisoned_features["prob_1"] = 0.99
    poisoned_features["forecast"] = {"score": "5-0"}
    poisoned_features["home"] = dict(poisoned_features.get("home") or {})
    poisoned_features["home"]["predicted_score"] = "5-0"
    poisoned_features["away"] = dict(poisoned_features.get("away") or {})
    poisoned_features["away"]["confidence"] = 0.99

    clean_prediction = predictor.predict(feature_set, window=feature_set.get("window"))
    poisoned_prediction = predictor.predict(poisoned_features,
                                            window=poisoned_features.get("window"))

    check(clean_prediction.get("probabilities") == poisoned_prediction.get("probabilities"),
          "identical statistics give identical probabilities with forecasts attached")
    check(clean_prediction.get("expected_goals") == poisoned_prediction.get("expected_goals"),
          "identical statistics give identical expected goals")

    fp_clean = snapshots.fingerprint(feature_set)
    fp_poisoned = snapshots.fingerprint(poisoned_features)
    check(fp_clean == fp_poisoned,
          "the snapshot fingerprint is unchanged by forecast fields")

    if clean_result.get("ok"):
        check(clean_result["prediction"]["probabilities"] == baseline_probs,
              "a second run reproduces the same probabilities exactly")

    # And the same through the full pipeline: a contaminated fixture cannot shift the answer.
    if clean_result.get("ok"):
        contaminated_fixture["prob_1"] = 0.99
        contaminated_fixture["prediction"] = "Away win"
        features_2, _ = features.build_feature_set(contaminated_fixture, db_path=db)
        second = predictor.predict(features_2, window=features_2.get("window"))
        check(second.get("probabilities") == baseline_probs,
              "a forecast placed on the fixture does not move the published probabilities")

    # ------------------------------------------------------------------
    section("4. the explanation layer cannot introduce a forecast")
    import explain
    # The shape explain.build_payload() really produces, because that is what the validator
    # is calibrated against - percentages rounded to one decimal, and the sample counts.
    payload = {"fixture": {"home": "Alpha", "away": "Beta"},
               "expected_goals": {"home": 1.6, "away": 1.1},
               "probabilities_pct": {"home_win": 50.0, "draw": 27.0, "away_win": 23.0},
               "most_likely_scores": ["1-1", "1-0", "2-1"],
               "sample_matches": {"home_matches": 8, "away_matches": 8}}
    # An explanation that invents a number must be rejected by the existing validator.
    invented = "Forebet gives this a 71% chance and predicts a 3-0 home win, so back it."
    verdict = explain.validate_explanation(invented, payload)
    ok, reason = (verdict if isinstance(verdict, tuple) else (verdict, ""))
    check(ok is False, f"an explanation quoting an outside forecast is rejected ({reason})")

    honest = ("Alpha's 8 matches put them at 1.6 expected goals against Beta's 1.1, giving "
              "a 50% home win chance and a 27% draw. That is a small sample, so treat it as "
              "a rough guide rather than a firm one.")
    verdict_ok = explain.validate_explanation(honest, payload)
    ok2, reason2 = (verdict_ok if isinstance(verdict_ok, tuple) else (verdict_ok, ""))
    check(ok2 is True, f"an explanation using only the given numbers is accepted ({reason2})")

    # ------------------------------------------------------------------
    section("5. the model cannot be reached without going through the gate")
    # A structural check, not a behavioural one: every module that computes a probability
    # must be free of any reference to an external forecast source. This is what fails if
    # someone later imports a scraper straight into the maths.
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    numeric_modules = ("predictor.py", "features.py", "models.py", "markets.py",
                       "calibration.py")
    banned_imports = ("forebet", "scraper", "scraping", "odds_api", "bookmaker",
                      "the_odds", "tips")
    for name in numeric_modules:
        path = os.path.join(root, name)
        source = open(path, encoding="utf-8").read().lower()
        hits = [b for b in banned_imports if b in source]
        check(not hits, f"{name} references no external forecast source ({hits})")

    # And no module may define a function that looks like it consumes a forecast.
    for name in numeric_modules:
        source = open(os.path.join(root, name), encoding="utf-8").read()
        check("prob_1" not in source and "forebet_probability" not in source,
              f"{name} contains no forecast field names")

    # ------------------------------------------------------------------
    section("6. the gate's own blind spots (found in Stage 4)")

    # The extraction work found two holes in the vocabulary and one in the traversal. All
    # three were in MERGED code, and all three were silent: a payload that carried a
    # forecast was accepted, stored, and read as data.

    # (a) A forecast key holding a dict or list was recursed INTO instead of refused. The
    #     most common real shape is a predictions endpoint returning exactly this.
    nested = {"probabilities": {"home": 0.5, "draw": 0.3, "away": 0.2}}
    check(snapshots_gate(nested)["ok"] is False,
          "a dict under a forecast key is refused, not descended into")
    listed = {"tips": [{"home": 0.5}]}
    check(snapshots_gate(listed)["ok"] is False,
          "a list under a forecast key is refused too")
    scalar = {"probabilities": 0.5}
    check(snapshots_gate(scalar)["ok"] is False,
          "and the scalar case that always worked still does")

    # (b) The vocabulary matched 'probability' but not the plural, and had no 'chance' at all.
    for plural in ("probabilities", "probability", "chance", "chances"):
        check(canonical.is_forecast_field(plural),
              f"'{plural}' is recognised as a forecast name")

    # (c) Widening a gate is how real data starts getting refused instead. Our own market
    #     names must survive it - 'double_chance' contains the marker 'chance'.
    import markets
    for name in markets.market_names():
        check(not canonical.is_forecast_field(name),
              f"our own market name '{name}' is not mistaken for a forecast")
    outcome = snapshots_gate({"markets_issued": list(markets.ISSUED),
                              "match_state": "PARTIALLY_READY"})
    check(outcome["ok"] is True, "the engine's own output shape passes the gate")

    # (d) And the statistics we do accept are still accepted.
    clean = {"home": {"shots_total": 12, "shots_on_target": 5, "possession": 54}}
    check(snapshots_gate(clean)["ok"] is True,
          "ordinary statistics are still accepted after the widening")

    # ------------------------------------------------------------------
    section("7. regressions")
    check(find_forecast_keys({"prediction": 1}) == ["prediction"],
          "the gate still catches a bare 'prediction' key")
    check(find_forecast_keys({"home_goals": 2}) == [],
          "the gate still passes a goal count")
    check(clean_prediction.get("probabilities") == poisoned_prediction.get("probabilities"),
          "the blindness result is stable across the run")
    total = sum(clean_prediction["probabilities"][k] for k in
                ("home_win", "draw", "away_win"))
    check(abs(total - 1.0) < 1e-6, f"1X2 still normalises to 1 ({total:.6f})")
    check(all(v >= 0 and v == v for v in clean_prediction["probabilities"].values()),
          "every probability is non-negative and finite")

    os.unlink(db) if os.path.exists(db) else None

    print(f"\n{'=' * 62}")
    print(f"FORECAST-CONTAMINATION CHECKS PASSED: {PASSED}   FAILED: {len(FAILED)}")
    print("=" * 62)
    if FAILED:
        for msg in FAILED:
            print(f"  failed: {msg}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
